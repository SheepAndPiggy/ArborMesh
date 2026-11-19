#pragma once

#include "SurfaceData.hpp"
#include "WallDistance.hpp"
#include "dmx_mesh_api.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace foundation {
namespace dat_detail {

constexpr int kApiVersion = 9356;
constexpr int kVariableCount = 6;
constexpr int kEquationDataCount = 1;
constexpr int kCuboidType = 10;
constexpr long long kBatchPoints = 65536;

void checkDatStorage(const std::filesystem::path& directory, std::uintmax_t bytes) {
    if (std::filesystem::space(directory).available < bytes) {
        throw std::runtime_error("Insufficient disk space for Foundation DAT (requires " +
                                 std::to_string(bytes) + " bytes)");
    }
    // The SDK allocates the complete DAT in host memory. GPU batching only
    // bounds the working set used to calculate the distances.
    std::ifstream memory("/proc/meminfo");
    std::string name;
    std::uintmax_t availableKiB;
    while (memory >> name >> availableKiB) {
        memory.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        if (name == "MemAvailable:") {
            if (bytes / 1024 >= availableKiB) {
                throw std::runtime_error("Insufficient available host RAM for Foundation DAT (requires " +
                                         std::to_string(bytes) + " bytes)");
            }
            break;
        }
    }
}

void checkDmx(const char* operation) {
    const int error = dmxPeekAtLastError();
    if (error != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + dmxGetErrorMessage(error));
    }
}

// API 9356 pads float point arrays to 32 entries and aligns the DAT header,
// names and cell records to 4096-byte sections. dmhGetDataSizeInByte returns
// the scalar size, so check the full record arithmetic before calling the allocator.
std::uintmax_t datFileSize(long long cells, int pointsPerCell) {
    constexpr std::uintmax_t page = 4096;
    constexpr std::uintmax_t headerBytes = 2 * page;
    constexpr std::uintmax_t allocationPadding = 136;
    constexpr std::uintmax_t maxBytes = std::min({
        std::uintmax_t{std::numeric_limits<std::size_t>::max()},
        static_cast<std::uintmax_t>(std::numeric_limits<std::ptrdiff_t>::max()),
        static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())
    });
    const auto capacity = (static_cast<std::uintmax_t>(pointsPerCell) + 31) / 32 * 32;
    const auto recordBytes = sizeof(DMHCellData) + capacity * sizeof(float) *
        (kVariableCount + kEquationDataCount);
    if (static_cast<std::uintmax_t>(cells) >
        (maxBytes - headerBytes - allocationPadding - (page - 1)) / recordBytes) {
        throw std::length_error("Foundation DAT exceeds the supported memory or file size");
    }
    const auto dataBytes = static_cast<std::uintmax_t>(cells) * recordBytes;
    return headerBytes + (dataBytes + page - 1) / page * page;
}

class TemporaryDat {
public:
    explicit TemporaryDat(const std::filesystem::path& directory)
        : path_((directory / ".meshrefine-dat-XXXXXX").string()) {
        const int fd = mkstemp(path_.data());
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(),
                                    "Cannot create a temporary Foundation DAT in " + directory.string());
        }
        if (close(fd) != 0) {
            const int error = errno;
            unlink(path_.c_str());
            throw std::system_error(error, std::generic_category(),
                                    "Cannot close the temporary Foundation DAT: " + path_);
        }
    }

    ~TemporaryDat() { unlink(path_.c_str()); }
    TemporaryDat(const TemporaryDat&) = delete;
    TemporaryDat& operator=(const TemporaryDat&) = delete;

    const char* path() const { return path_.c_str(); }

private:
    std::string path_;
};

}  // namespace dat_detail

void exportDat(const std::filesystem::path& dmhPath, const std::filesystem::path& outputPath,
               const surface::SurfaceData& surface, int order) {
    namespace fs = std::filesystem;
    using namespace dat_detail;

    if (dmxGetAPIVersion() != kApiVersion) {
        throw std::runtime_error("Foundation DAT export requires dmxMeshAPI 9356");
    }
    // The six-variable dispatcher aborts on unsupported orders, even though
    // dmhGetCellSolutionPointsNum returns a count for every order.
    if (order != 1 && order != 3 && order != 4 && order != 7) {
        throw std::invalid_argument("Foundation native DAT supports orders 1, 3, 4 and 7");
    }
    if (surface.empty()) {
        throw std::invalid_argument("Foundation DAT requires a surface with triangles");
    }
    if (outputPath.filename().empty() || fs::symlink_status(outputPath).type() != fs::file_type::not_found) {
        throw std::invalid_argument("Foundation DAT output must be a new file: " + outputPath.string());
    }
    const auto directory = outputPath.has_parent_path() ? outputPath.parent_path() : fs::path(".");
    if (!fs::is_directory(directory)) {
        throw std::invalid_argument("Foundation DAT output directory does not exist: " + directory.string());
    }

    // The native reader returns a buffer even for truncated input. A nonempty
    // DMH needs at least the 256-byte base header and one 128-byte-aligned block.
    if (!fs::is_regular_file(dmhPath) || fs::file_size(dmhPath) < 384) {
        throw std::invalid_argument("Foundation DMH is missing or too short: " + dmhPath.string());
    }
    const auto meshBytes = fs::file_size(dmhPath);
    const std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> mesh(
        dmxReadMeshObjectFromFile(dmhPath.c_str()), dmxDestroyMeshObject
    );
    checkDmx("dmxReadMeshObjectFromFile");
    if (!mesh) {
        throw std::runtime_error("Cannot read Foundation DMH: " + dmhPath.string());
    }
    const long long cellCount = dmxGetMeshObjTotalCellNumber(mesh.get());
    checkDmx("dmxGetMeshObjTotalCellNumber");
    const long long cuboidCount = dmxGetMeshObjCuboidsNumber(mesh.get());
    checkDmx("dmxGetMeshObjCuboidsNumber");
    // API 9356's total-cell getter can omit TetraK2 records.
    const auto unsupported = dmxGetMeshObjHexK1Number(mesh.get()) != 0 ||
        dmxGetMeshObjHexK2Number(mesh.get()) != 0 || dmxGetMeshObjHexK3Number(mesh.get()) != 0 ||
        dmxGetMeshObjTetraK1Number(mesh.get()) != 0 || dmxGetMeshObjTetraK2Number(mesh.get()) != 0;
    checkDmx("read native DMH cell types");
    const bool doubleMesh = dmxIsMeshObjectUseDouble(mesh.get());
    checkDmx("dmxIsMeshObjectUseDouble");
    const auto cuboidBytes = doubleMesh ? dmxGetCuboidMemorySize() : dmxGetCuboidMemorySizeFloat();
    checkDmx("dmxGetCuboidMemorySize");
    if (unsupported || cellCount <= 0 || cellCount != cuboidCount || cuboidBytes == 0 ||
        static_cast<std::uintmax_t>(cellCount) > meshBytes / cuboidBytes) {
        throw std::invalid_argument("Foundation DAT requires a nonempty cuboid-only DMH");
    }
    const auto expectedMeshBytes = dmxGetMeshObjectMemorySize(mesh.get());
    checkDmx("dmxGetMeshObjectMemorySize");
    if (expectedMeshBytes != meshBytes) {
        throw std::invalid_argument("Foundation DMH size does not match its native records");
    }

    const int pointsPerCell = dmhGetCellSolutionPointsNum(order);
    checkDmx("dmhGetCellSolutionPointsNum");
    if (pointsPerCell <= 0 || pointsPerCell > kBatchPoints) {
        throw std::runtime_error("Invalid Foundation cuboid solution-point count");
    }
    const auto expectedFileBytes = datFileSize(cellCount, pointsPerCell);
    checkDatStorage(directory, expectedFileBytes);
    const std::unique_ptr<void, decltype(&dmhDestroyDat)> dat(
        dmhCreateDatGeneral(cellCount, cellCount, cellCount, 0, order, order,
                            kVariableCount, 0, kEquationDataCount, 0.0, false), dmhDestroyDat
    );
    checkDmx("dmhCreateDatGeneral");
    if (!dat) {
        throw std::runtime_error("Cannot allocate Foundation DAT");
    }
    const std::string signature = "navier_stokes.k" + std::to_string(order) + ".ideal_gas";
    dmhSetVariableNameFromSolverSignature(dat.get(), signature.c_str());
    checkDmx("dmhSetVariableNameFromSolverSignature");
    dmhSetEquationDataName(dat.get(), 0, "WALL_DISTANCE");
    checkDmx("dmhSetEquationDataName");
    // dmhCreateDatGeneral zero-initializes the six primary fields.

    const long long cellsPerBatch = kBatchPoints / pointsPerCell;
    std::vector<double> coordinates;
    coordinates.reserve(3 * static_cast<std::size_t>(std::min(cellCount, cellsPerBatch)) * pointsPerCell);
    const auto meshAddress = reinterpret_cast<std::uintptr_t>(mesh.get());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (long long first = 0; first < cellCount;) {
        const long long end = first + std::min(cellsPerBatch, cellCount - first);
        coordinates.clear();
        for (long long index = first; index < end; ++index) {
            const auto cell = dmxGetMeshObjCuboid(mesh.get(), index);
            checkDmx("dmxGetMeshObjCuboid");
            const auto address = reinterpret_cast<std::uintptr_t>(cell);
            if (!cell || address < meshAddress || address - meshAddress > meshBytes - cuboidBytes) {
                throw std::runtime_error("Invalid Foundation cuboid handle at cell " + std::to_string(index));
            }
            const int type = dmxGetCellType(cell);
            checkDmx("dmxGetCellType");
            if (type != kCuboidType) {
                throw std::runtime_error("Invalid Foundation cuboid type at cell " + std::to_string(index));
            }
            double lo[3] = {nan, nan, nan};
            double hi[3] = {nan, nan, nan};
            dmxGetCuboidGeometry(cell, &lo[0], &hi[0], &lo[1], &hi[1], &lo[2], &hi[2]);
            checkDmx("dmxGetCuboidGeometry");
            for (int axis = 0; axis < 3; ++axis) {
                const double extent = hi[axis] - lo[axis];
                if (!std::isfinite(extent) || extent <= 0.0) {
                    throw std::runtime_error("Invalid Foundation cuboid extent at cell " + std::to_string(index));
                }
            }
            for (int point = 0; point < pointsPerCell; ++point) {
                double x = nan, y = nan, z = nan;
                dmhGetCellSolutionPointLocationK(order, cell, point, &x, &y, &z);
                checkDmx("dmhGetCellSolutionPointLocationK");
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    throw std::runtime_error("Invalid Foundation solution point at cell " + std::to_string(index));
                }
                coordinates.insert(coordinates.end(), {x, y, z});
            }
        }

        const auto distances = walldist::computeSignedDistance(surface, coordinates);
        std::size_t offset = 0;
        for (long long index = first; index < end; ++index) {
            for (int point = 0; point < pointsPerCell; ++point) {
                const double distance = std::abs(distances[offset++]);
                if (!std::isfinite(distance) || distance > std::numeric_limits<float>::max()) {
                    throw std::runtime_error("Wall distance exceeds Foundation DAT float range at cell " +
                                             std::to_string(index));
                }
                dmhSetCellSolutionPointEquationData(dat.get(), index, point, 0, distance);
                checkDmx("dmhSetCellSolutionPointEquationData");
            }
        }
        first = end;
    }

    const TemporaryDat temporary(directory);
    dmhWriteDatToFile(dat.get(), temporary.path());
    checkDmx("dmhWriteDatToFile");
    if (fs::file_size(temporary.path()) != expectedFileBytes) {
        throw std::runtime_error("Foundation DAT write produced an incomplete file");
    }
    const std::unique_ptr<void, decltype(&dmhDestroyDat)> header(
        dmhReadDatHeaderFromFile(temporary.path()), dmhDestroyDat
    );
    checkDmx("dmhReadDatHeaderFromFile");
    if (!header || dmhGetReconstructionOrder(header.get()) != order ||
        dmhGetElemLocalNum(header.get()) != cellCount || dmhGetUseDouble(header.get()) ||
        dmhGetVariableNumber(header.get()) != kVariableCount ||
        dmhGetEquationDataNumber(header.get()) != kEquationDataCount) {
        throw std::runtime_error("Foundation DAT readback header does not match the export");
    }
    // Publishing via a hard link is atomic and fails if the target appeared during export.
    fs::create_hard_link(temporary.path(), outputPath);
}

}  // namespace foundation
