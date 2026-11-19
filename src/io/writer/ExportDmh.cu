#include "ExportDmh.hpp"

#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "dmx_mesh_api.h"

#include "ExportDmhVtu.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace foundation {
namespace {

// Foundation Hex8 faces in local order. Boundary IDs follow xmin..zmax.
constexpr int kSideByBoundary[] = {4, 2, 1, 3, 0, 5};
constexpr unsigned kFaceCorners[6][4] = {
    {0, 2, 3, 1}, {0, 1, 5, 4}, {1, 3, 7, 5},
    {3, 2, 6, 7}, {2, 0, 4, 6}, {4, 5, 7, 6},
};
constexpr int kQuadPerms[8][4] = {
    {0, 1, 2, 3}, {0, 3, 2, 1}, {1, 2, 3, 0}, {1, 0, 3, 2},
    {2, 3, 0, 1}, {2, 1, 0, 3}, {3, 0, 1, 2}, {3, 2, 1, 0},
};

class DirectoryLock {
public:
    explicit DirectoryLock(const std::filesystem::path& directory) {
        fd_ = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (fd_ < 0) {
            throw std::system_error(errno, std::generic_category(), "open DMH output directory");
        }
        if (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            close(fd_);
            throw std::system_error(error, std::generic_category(), "lock DMH output directory");
        }
    }
    ~DirectoryLock() { close(fd_); }
    DirectoryLock(const DirectoryLock&) = delete;
    DirectoryLock& operator=(const DirectoryLock&) = delete;

private:
    int fd_;
};

void checkDmh(const char* operation) {
    const int code = dmxPeekAtLastError();
    if (code != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + dmxGetErrorMessage(code));
    }
}

void* requireHandle(void* handle, const char* operation) {
    if (handle == nullptr) {
        checkDmh(operation);
        throw std::runtime_error(std::string(operation) + " returned a null handle");
    }
    return handle;
}

using Coordinate = std::array<std::uint32_t, 3>;

Coordinate anchor(octree::MortonCode code) {
    Coordinate result;
    morton::decode(code, result[0], result[1], result[2]);
    return result;
}

// Use the shared VolumeMesh point IDs to choose the same face orientation
// on both sides. kFaceCorners uses Morton child bits, whereas connectivity
// uses VTK corner numbering.
int facePermutation(const mesh::VolumeData& volume, std::size_t cell, int side) {
    constexpr int vtkCorner[] = {0, 1, 3, 2, 4, 5, 7, 6};
    std::array<std::int32_t, 4> ids;
    for (int i = 0; i < 4; ++i) {
        ids[i] = volume.connectivity[8 * cell + vtkCorner[kFaceCorners[side][i]]];
    }
    const auto minimum = *std::min_element(ids.begin(), ids.end());
    for (int p = 0; p < 8; ++p) {
        const auto& perm = kQuadPerms[p];
        if (ids[perm[0]] == minimum && ids[perm[1]] < ids[perm[3]]) return p;
    }
    throw std::logic_error("invalid conformal face corner IDs");
}

std::size_t containingLeaf(const octree::OcTreeHostData& data,
                           const octree::GridGeometry& grid, const Coordinate& probe) {
    const auto code = morton::encode(probe[0], probe[1], probe[2]);
    const auto upper = std::upper_bound(data.codes.begin(), data.codes.end(), code);
    if (upper == data.codes.begin()) throw std::logic_error("missing DMH face neighbor");
    const auto i = static_cast<std::size_t>(upper - data.codes.begin() - 1);
    if (code > octree::lastDescendant(grid, data.codes[i], data.levels[i])) {
        throw std::logic_error("missing DMH face neighbor");
    }
    return i;
}

void assembleDmh(const std::filesystem::path& file, const octree::OcTreeData& tree,
                 const mesh::VolumeData& volume) {
    const auto data = tree.download();
    const auto& grid = tree.grid();
    const auto n = data.codes.size();
    const std::unique_ptr<void, decltype(&dmxDestroyMeshContext)> context(
        requireHandle(dmxCreateMeshContext(), "create DMH context"), dmxDestroyMeshContext);
    std::vector<DmxObjHandle> cells(n);
    for (int zone = 0; zone < mesh::kZoneCount; ++zone) {
        for (std::size_t i = 0; i < n; ++i) {
            if (data.zones[i] != zone) continue;
            const auto box = octree::cellBox(grid, data.codes[i], data.levels[i]);
            for (int axis = 0; axis < 3; ++axis) {
                const double extent = box.hi[axis] - box.lo[axis];
                if (!std::isfinite(extent) || extent <= 0.0) {
                    throw std::invalid_argument("Invalid world-space extent of octree leaf " + std::to_string(i));
                }
            }
            cells[i] = requireHandle(dmxAddMeshContextCuboidCell(context.get()), "add DMH cuboid");
            dmxSetCellZoneId(cells[i], zone + 1);
            dmxSetCuboidGeometry(cells[i], box.lo[0], box.hi[0], box.lo[1], box.hi[1], box.lo[2], box.hi[2]);
        }
    }
    checkDmh("populate DMH cells");

    for (std::size_t i = 0; i < n; ++i) {
        const auto lower = anchor(data.codes[i]);
        const auto size = octree::cellUnits(grid, data.levels[i]);
        for (int boundary = 0; boundary < 6; ++boundary) {
            const int axis = boundary / 2;
            const bool high = (boundary % 2) != 0;
            const int side = kSideByBoundary[boundary];
            const int otherSide = kSideByBoundary[boundary ^ 1];
            if (high ? lower[axis] + size == grid.unitCount[axis] : lower[axis] == 0) {
                const auto connection = requireHandle(dmxAddMeshContextBoundaryConnectivity(context.get()),
                                                      "add DMH boundary face");
                dmxSetBoundaryConnectivityParam(connection, cells[i], side, boundary + 1, boundary + 1);
                continue;
            }
            auto probe = lower;
            probe[axis] = high ? lower[axis] + size : lower[axis] - 1;
            const auto other = containingLeaf(data, grid, probe);
            if (data.levels[i] == data.levels[other]) {
                if (high) {
                    const auto connection = requireHandle(dmxAddMeshContextConformalConnectivity(context.get()),
                                                          "add DMH conformal face");
                    dmxSetConformalConnectivityParam(connection, cells[i], side, facePermutation(volume, i, side),
                        cells[other], otherSide, facePermutation(volume, other, otherSide));
                }
                continue;
            }
            if (std::abs(int(data.levels[i]) - int(data.levels[other])) != 1) {
                throw std::invalid_argument("DMH export requires face 2:1 balance");
            }
            if (data.levels[i] > data.levels[other]) continue;

            // Foundation position_id is the coarse face corner touched by
            // the fine face. Write all four records in position order.
            for (int position = 0; position < 4; ++position) {
                auto quadrant = probe;
                for (int a = 0; a < 3; ++a) {
                    if (a != axis) quadrant[a] += ((kFaceCorners[side][position] >> a) & 1u) * (size / 2);
                }
                const auto fine = containingLeaf(data, grid, quadrant);
                if (data.levels[fine] != data.levels[i] + 1) {
                    throw std::invalid_argument("DMH coarse face requires four level+1 neighbors");
                }
                const auto connection = requireHandle(dmxAddMeshContextNonConformalConnectivity(context.get()),
                                                      "add DMH nonconformal face");
                dmxSetNonConformalConnectivityParam(connection, cells[i], side, cells[fine], otherSide, position);
            }
        }
    }
    checkDmh("populate DMH face connections");
    const std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        requireHandle(dmxConvertMeshContextToMeshObject(context.get()), "convert DMH context"),
        dmxDestroyMeshObject);
    checkDmh("convert DMH context");
    dmxWriteMeshObjectToFile(object.get(), file.c_str());
    checkDmh("write DMH");
    const auto expectedBytes = dmxGetMeshObjectMemorySize(object.get());
    checkDmh("check DMH size");
    if (expectedBytes == 0 || std::filesystem::file_size(file) != expectedBytes) {
        throw std::runtime_error("Foundation produced an incomplete DMH");
    }
}

}  // namespace

void exportDmh(const std::filesystem::path& directory, const octree::OcTreeData& tree,
               const mesh::Geometry& geometry, bool writeNative) {
    if (tree.leafCount() == 0 || !tree.hasZones()) {
        throw std::invalid_argument("DMH export requires a classified octree");
    }
    if (dmxGetAPIVersion() != 9356) throw std::runtime_error("DMH export requires dmxMeshAPI 9356");
    namespace fs = std::filesystem;
    auto destination = fs::absolute(directory).lexically_normal();
    if (!destination.has_filename() && destination.has_relative_path()) {
        destination = destination.parent_path();
    }
    fs::create_directory(destination);
    const DirectoryLock lock(destination);
    if (!fs::is_empty(destination)) {
        throw std::invalid_argument("DMH output directory must be empty: " + directory.string());
    }
    // Stage beside the destination so publishing the complete set is one
    // rename on the same filesystem. A failed export leaves the target empty.
    std::string staging = (destination.parent_path() / ".meshrefine-dmh-XXXXXX").string();
    if (mkdtemp(staging.data()) == nullptr) {
        throw std::system_error(errno, std::generic_category(), "create DMH staging directory");
    }
    try {
        const auto volume = octree::toVolumeMesh(tree);
        if (writeNative) assembleDmh(fs::path(staging) / "mesh.dmh", tree, volume.data());
        writeAsciiParts(staging, volume, geometry);
        fs::rename(staging, destination);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(error.what()) + " (staging: " + staging + ")");
    }
}

}  // namespace foundation

#include "ExportDmhDat.cuh"
