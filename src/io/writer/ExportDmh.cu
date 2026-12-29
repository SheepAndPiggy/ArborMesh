#include "ExportDmh.hpp"
#include "FoundationAddon.hpp"

#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "Overset.hpp"
#include "VtuWriter.hpp"
#include "dmx_mesh_api.h"

#include "ExportDmhVtu.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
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

using Corners = std::array<std::uint32_t, 4>;
constexpr int kVtkCorner[] = {0, 1, 3, 2, 4, 5, 7, 6};

// Use shared point IDs to choose the same face orientation on both sides.
int quadPermutation(const Corners& ids) {
    const auto minimum = *std::min_element(ids.begin(), ids.end());
    for (int p = 0; p < 8; ++p) {
        const auto& perm = kQuadPerms[p];
        if (ids[perm[0]] == minimum && ids[perm[1]] < ids[perm[3]]) return p;
    }
    throw std::logic_error("invalid conformal face corner IDs");
}

int facePermutation(const mesh::VolumeData& volume, std::size_t cell, int side) {
    Corners ids;
    for (int i = 0; i < 4; ++i) {
        ids[i] = volume.connectivity[8 * cell + kVtkCorner[kFaceCorners[side][i]]];
    }
    return quadPermutation(ids);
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

using Context = std::unique_ptr<void, decltype(&dmxDestroyMeshContext)>;

Context makeContext() {
    return Context(requireHandle(dmxCreateMeshContext(), "create DMH context"), dmxDestroyMeshContext);
}

// The IBM path uses the full tree. OverSet retains the original tree for
// neighbor lookup, but point IDs and handles use the compact active index.
std::size_t addBackground(const Context& context, const octree::OcTreeData& tree,
                          const mesh::VolumeData& volume, std::vector<DmxObjHandle>& cells,
                          const overset::Background* bg, std::vector<overset::Face>& receivers) {
    std::size_t mixedFaces = 0;
    const std::vector<std::uint32_t> full;
    const auto& active = bg ? bg->leaves : full;
    const auto data = tree.download();
    const auto& grid = tree.grid();
    const auto n = volume.level.size();
    const auto missing = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> indices;
    if (!active.empty()) {
        indices.assign(data.codes.size(), missing);
        for (std::size_t c = 0; c < n; ++c) {
            if (active[c] >= indices.size() || (c && active[c] <= active[c - 1])) {
                throw std::invalid_argument("invalid active Morton leaf indices for DMH");
            }
            indices[active[c]] = c;
        }
    }
    const auto index = [&](std::size_t i) { return active.empty() ? std::uint32_t(i) : indices[i]; };
    cells.resize(n);
    const int zones = active.empty() ? mesh::kZoneCount : 1;
    for (int zone = 0; zone < zones; ++zone) {
        for (std::size_t c = 0; c < n; ++c) {
            const auto i = active.empty() ? c : active[c];
            if (active.empty() && data.zones[i] != zone) continue;
            const auto box = octree::cellBox(grid, data.codes[i], data.levels[i]);
            for (int axis = 0; axis < 3; ++axis) {
                const double extent = box.hi[axis] - box.lo[axis];
                if (!std::isfinite(extent) || extent <= 0.0) {
                    throw std::invalid_argument("Invalid world-space extent of octree leaf " + std::to_string(i));
                }
            }
            cells[c] = requireHandle(dmxAddMeshContextCuboidCell(context.get()), "add DMH cuboid");
            dmxSetCellZoneId(cells[c], zone + 1);
            dmxSetCuboidGeometry(cells[c], box.lo[0], box.hi[0], box.lo[1], box.hi[1], box.lo[2], box.hi[2]);
        }
    }
    checkDmh("populate DMH cells");

    for (std::size_t c = 0; c < n; ++c) {
        const auto i = active.empty() ? c : active[c];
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
                dmxSetBoundaryConnectivityParam(connection, cells[c], side, boundary + 1, boundary + 1);
                continue;
            }
            auto probe = lower;
            probe[axis] = high ? lower[axis] + size : lower[axis] - 1;
            const auto other = bg && !bg->faceNeighbors.empty()
                ? bg->faceNeighbors[c][boundary] : containingLeaf(data, grid, probe);
            if (other >= data.codes.size()) throw std::invalid_argument("invalid cached face neighbor");
            const auto neighbor = index(other);
            if (std::abs(int(data.levels[i]) - int(data.levels[other])) > 1) {
                throw std::invalid_argument("DMH export requires face 2:1 balance");
            }
            if (data.levels[i] >= data.levels[other] && neighbor == missing) {
                receivers.push_back({static_cast<std::uint32_t>(c), side});
                continue;
            }
            if (data.levels[i] == data.levels[other]) {
                if (high) {
                    const auto connection = requireHandle(dmxAddMeshContextConformalConnectivity(context.get()),
                                                          "add DMH conformal face");
                    dmxSetConformalConnectivityParam(connection, cells[c], side, facePermutation(volume, c, side),
                        cells[neighbor], otherSide, facePermutation(volume, neighbor, otherSide));
                }
                continue;
            }
            if (data.levels[i] > data.levels[other]) continue;

            // The coarse side owns registration for both sides. Inspect all
            // quadrants before writing anything: DMH requires a complete fan.
            std::array<std::uint32_t, 4> children;
            unsigned present = 0;
            for (int position = 0; position < 4; ++position) {
                auto quadrant = probe;
                for (int a = 0; a < 3; ++a) {
                    if (a != axis) quadrant[a] += ((kFaceCorners[side][position] >> a) & 1u) * (size / 2);
                }
                const auto fine = containingLeaf(data, grid, quadrant);
                if (data.levels[fine] != data.levels[i] + 1) {
                    throw std::invalid_argument("DMH coarse face requires four level+1 neighbors");
                }
                children[position] = index(fine);
                present += children[position] != missing;
            }
            if (present != 4) {
                receivers.push_back({static_cast<std::uint32_t>(c), side});
                if (present) ++mixedFaces;
                for (const auto child : children) {
                    if (child != missing) receivers.push_back({child, otherSide});
                }
                continue;
            }
            // Foundation position_id is the coarse corner touched by each fine face.
            for (int position = 0; position < 4; ++position) {
                const auto connection = requireHandle(dmxAddMeshContextNonConformalConnectivity(context.get()),
                                                      "add DMH nonconformal face");
                dmxSetNonConformalConnectivityParam(connection, cells[c], side, cells[children[position]],
                                                    otherSide, position);
            }
        }
    }
    checkDmh("populate DMH face connections");
    return mixedFaces;
}

void writeContext(const Context& context, const std::filesystem::path& file) {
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

template<class Writer>
void publishDirectory(const std::filesystem::path& directory, Writer write) {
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
    std::string staging = (destination.parent_path() / ".arbormesh-dmh-XXXXXX").string();
    if (mkdtemp(staging.data()) == nullptr) {
        throw std::system_error(errno, std::generic_category(), "create DMH staging directory");
    }
    try {
        write(fs::path(staging));
        fs::rename(staging, destination);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(error.what()) + " (staging: " + staging + ")");
    }
}

void exportDmh(const std::filesystem::path& directory, const octree::OcTreeData& tree,
               const mesh::Geometry& geometry, bool writeNative, bool ascii) {
    if (!ascii && !writeNative) throw std::invalid_argument("no requested IBM export");
    if (tree.leafCount() == 0 || !tree.hasZones()) {
        throw std::invalid_argument("DMH export requires a classified octree");
    }
    if (dmxGetAPIVersion() != 9356) throw std::runtime_error("DMH export requires dmxMeshAPI 9356");
    publishDirectory(directory, [&](const std::filesystem::path& staging) {
        const auto volume = octree::toVolumeMesh(tree);
        if (writeNative) {
            const auto context = makeContext();
            std::vector<DmxObjHandle> cells;
            std::vector<overset::Face> holes;
            addBackground(context, tree, volume.data(), cells, nullptr, holes);
            writeContext(context, staging / "mesh.dmh");
        }
        if (ascii) writeAsciiParts(staging, volume, geometry);
    });
}

}  // namespace foundation

#include "ExportDmhDat.cuh"
#include "ExportDmhOverset.cuh"

void overset::exportFoundation(const std::filesystem::path& directory,
                               const octree::OcTreeData& tree, const Background& bg,
                               const std::vector<Block>& blocks, bool native,
                               bool repairOverlap, Timings* timings, bool ascii) {
    exportFoundation(directory,tree,bg,blocks,native,
                     repairOverlap ? OverlapRepair::Block : OverlapRepair::None,timings,ascii);
}

void overset::exportFoundation(const std::filesystem::path& directory,
                               const octree::OcTreeData& tree, const Background& bg,
                               const std::vector<Block>& blocks, bool native,
                               OverlapRepair repair, Timings* timings, bool ascii) {
    if (!ascii && !native) throw std::invalid_argument("no requested OverSet export");
    if (repair==OverlapRepair::Local && !native)
        throw std::invalid_argument("local overlap repair requires native DMH");
    Timings scratch;
    auto& times = timings ? *timings : scratch;
    foundation::publishDirectory(directory, [&](const std::filesystem::path& staging) {
        std::vector<Block> repaired;
        std::vector<ParentLayout> parents(blocks.size());
        times.peakReceivers = 0;
        times.repairedBlocks = 0;
        while (native) {
            Marks next(blocks.size());
            const auto& current = repaired.empty() ? blocks : repaired;
            if (assemble(staging / "mesh.dmh",tree,bg,current,times,parents,repair,next)) break;

            StageClock retry;
            if (repaired.empty()) repaired = blocks;
            for (std::size_t b = 0; b < blocks.size(); ++b) {
                if (next[b].empty()) continue;
                auto& layout=parents[b];
                if (layout.top.empty()) ++times.repairedBlocks;
                std::span<const std::uint8_t> marks;
                if (repair==OverlapRepair::Local) {
                    layout.original=&blocks[b];
                    marks=next[b];
                } else layout.top=std::move(next[b]);
                repaired[b].volume=refineBlock(repaired[b].volume,marks,layout.first);
            }
            retry.record(times.topology);
        }
        if (!ascii) return;
        StageClock clock;
        writeVtu(staging / "FluidZone.vtu", bg, repaired.empty() ? blocks : repaired, true);
        for (int face = 0; face < mesh::kDomainBoundaryCount; ++face) {
            const auto patch = bg.mesh.extractBoundary(static_cast<mesh::DomainBoundary>(face));
            foundation::ascii_vtu_detail::writeFlatPart(
                staging / (patch.name + ".vtu"), patch.points, patch.quads, 4, 9);
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto suffix = blocks.size() == 1 ? "" : "_" + std::to_string(i + 1);
            mesh::writeVtu((staging / ("geom" + suffix + ".vtu")).string(), blocks[i].wall);
            mesh::writeVtu((staging / ("top" + suffix + ".vtu")).string(), blocks[i].top);
        }
        clock.record(times.vtu);
    });
}

// The CLI loads this matched-build adapter only on explicit request.
extern "C" foundation::IbmWriter arborIbmWriterV1() { return &foundation::exportDmh; }
extern "C" foundation::OversetWriter arborOversetWriterV1() { return &overset::exportFoundation; }
extern "C" foundation::OversetWriterV2 arborOversetWriterV2() { return &overset::exportFoundation; }
