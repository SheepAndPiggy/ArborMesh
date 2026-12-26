#include "OcTreeVtuWriter.hpp"

#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little, "VTU writer assumes little endian");

namespace octree {
namespace {

constexpr unsigned kBlockSize = 256;
constexpr std::uint8_t kVtkHexahedron = 12;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

// VTK_HEXAHEDRON corner order as unit offsets along x, y, z.
__constant__ std::uint8_t kHexCorner[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

// Corner coordinates range over [0, unitCount] per axis; (2^21 + 1)^3 < 2^64.
__device__ std::uint64_t cornerKey(
    const GridGeometry& grid,
    std::uint64_t x,
    std::uint64_t y,
    std::uint64_t z
) {
    return (x * (grid.unitCount[1] + 1ull) + y) * (grid.unitCount[2] + 1ull) + z;
}

__device__ std::uint64_t cellCornerKey(
    const OcTreeDeviceView& tree,
    std::uint32_t leaf,
    int corner
) {
    std::uint32_t u[3];
    morton::decode(tree.codes[leaf], u[0], u[1], u[2]);
    const std::uint64_t s = cellUnits(tree.grid, tree.levels[leaf]);
    return cornerKey(
        tree.grid,
        u[0] + kHexCorner[corner][0] * s,
        u[1] + kHexCorner[corner][1] * s,
        u[2] + kHexCorner[corner][2] * s
    );
}

__global__ void computeCornerKeys(
    OcTreeDeviceView tree,
    const std::uint32_t* selected,
    std::uint32_t cellCount,
    std::uint64_t* keys
) {
    const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cellCount) {
        return;
    }
    const std::uint32_t i = selected != nullptr ? selected[k] : k;
    for (int c = 0; c < 8; ++c) {
        keys[8ull * k + c] = cellCornerKey(tree, i, c);
    }
}

// Recomputes the corner keys and replaces them by their rank among the
// sorted unique corners, so the 8 keys per cell are never stored twice.
__global__ void computeConnectivity(
    OcTreeDeviceView tree,
    const std::uint32_t* selected,
    std::uint32_t cellCount,
    const std::uint64_t* corners,
    std::uint64_t pointCount,
    std::int32_t* connectivity
) {
    const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cellCount) {
        return;
    }
    const std::uint32_t i = selected != nullptr ? selected[k] : k;
    for (int c = 0; c < 8; ++c) {
        const std::uint64_t key = cellCornerKey(tree, i, c);
        std::uint64_t lo = 0;
        std::uint64_t hi = pointCount;
        while (lo < hi) {
            const std::uint64_t mid = lo + (hi - lo) / 2;
            if (corners[mid] < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        connectivity[8ull * k + c] = static_cast<std::int32_t>(lo);
    }
}

__global__ void computePoints(
    GridGeometry grid,
    const std::uint64_t* keys,
    std::size_t count,
    double* xyz
) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    const std::uint64_t ny = grid.unitCount[1] + 1ull;
    const std::uint64_t nz = grid.unitCount[2] + 1ull;
    const std::uint64_t key = keys[i];
    const std::uint64_t u[3] = {key / (ny * nz), (key / nz) % ny, key % nz};
    for (int a = 0; a < 3; ++a) {
        xyz[3 * i + a] = worldCoordinate(grid, a, static_cast<std::uint32_t>(u[a]));
    }
}

__global__ void gatherCellData(
    OcTreeDeviceView tree,
    const std::uint32_t* selected,
    std::uint32_t cellCount,
    std::uint8_t* level,
    std::uint8_t* surfaceFlag,
    std::uint8_t* zone,
    std::uint8_t* boundaryMask
) {
    const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cellCount) {
        return;
    }
    const std::uint32_t i = selected != nullptr ? selected[k] : k;
    level[k] = tree.levels[i];
    surfaceFlag[k] = (tree.flags[i] & LeafSurface) != 0 ? 1 : 0;
    if (tree.zones != nullptr) {
        zone[k] = tree.zones[i];
    }
    // Bit 2a: face on the domain min of axis a; bit 2a + 1: on the max.
    std::uint32_t u[3];
    morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const std::uint32_t size = cellUnits(tree.grid, tree.levels[i]);
    unsigned mask = 0;
    for (int a = 0; a < 3; ++a) {
        mask |= (u[a] == 0 ? 1u : 0u) << (2 * a);
        mask |= (u[a] + size == tree.grid.unitCount[a] ? 1u : 0u) << (2 * a + 1);
    }
    boundaryMask[k] = static_cast<std::uint8_t>(mask);
}

struct CutByPlane {
    const MortonCode* codes;
    const Level* levels;
    GridGeometry grid;
    int axis;
    double unit;  // plane position in integer units

    __device__ bool operator()(std::uint32_t i) const {
        std::uint32_t u[3];
        morton::decode(codes[i], u[0], u[1], u[2]);
        const double lo = static_cast<double>(u[axis]);
        const double hi = lo + static_cast<double>(cellUnits(grid, levels[i]));
        const bool onMaxFace = hi == static_cast<double>(grid.unitCount[axis]) && unit == hi;
        return lo <= unit && (unit < hi || onMaxFace);
    }
};

template <typename T>
void writeBlock(std::ofstream& out, const std::vector<T>& data) {
    const std::uint64_t bytes = data.size() * sizeof(T);
    out.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(bytes));
}

using Clock = std::chrono::steady_clock;

double secondsBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// Host copy of the hexahedra built from the (selected) leaves.
struct LeafArrays {
    std::vector<double> points;
    std::vector<std::int32_t> connectivity;
    std::vector<std::uint8_t> level;
    std::vector<std::uint8_t> surface;
    std::vector<std::uint8_t> zone;  // empty when the tree has no zones
    std::vector<std::uint8_t> boundaryMask;
    double gpuSeconds = 0.0;
    double downloadSeconds = 0.0;
};

LeafArrays extractLeaves(
    const OcTreeData& tree,
    const std::uint32_t* selected,
    std::size_t cellCount
) {
    if (cellCount == 0) {
        throw std::invalid_argument("OcTreeVtuWriter: no cells to export");
    }
    const OcTreeDeviceView view = tree.deviceView();
    const auto cells = static_cast<std::uint32_t>(cellCount);
    const auto tGpu = Clock::now();

    // 1. Corner keys of every cell, then the sorted unique corners.
    gpu::DeviceArray<std::uint64_t> corners(8 * cellCount);
    computeCornerKeys<<<blocksFor(cellCount), kBlockSize>>>(view, selected, cells, corners.data());
    gpu::check(cudaGetLastError(), "computeCornerKeys");
    thrust::sort(thrust::device, corners.data(), corners.data() + corners.size());
    const std::size_t pointCount = static_cast<std::size_t>(
        thrust::unique(thrust::device, corners.data(), corners.data() + corners.size()) - corners.data()
    );
    if (pointCount > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::length_error("OcTreeVtuWriter: too many points for Int32 connectivity");
    }

    // 2. Connectivity = rank of each corner key among the unique corners.
    gpu::DeviceArray<std::int32_t> connectivity(8 * cellCount);
    computeConnectivity<<<blocksFor(cellCount), kBlockSize>>>(
        view, selected, cells, corners.data(), pointCount, connectivity.data()
    );
    gpu::check(cudaGetLastError(), "computeConnectivity");

    gpu::DeviceArray<double> points(3 * pointCount);
    computePoints<<<blocksFor(pointCount), kBlockSize>>>(view.grid, corners.data(), pointCount, points.data());
    gpu::check(cudaGetLastError(), "computePoints");
    corners.reset();

    gpu::DeviceArray<std::uint8_t> level(cellCount);
    gpu::DeviceArray<std::uint8_t> surfaceFlag(cellCount);
    gpu::DeviceArray<std::uint8_t> zone(view.zones != nullptr ? cellCount : 0);
    gpu::DeviceArray<std::uint8_t> boundaryMask(cellCount);
    gatherCellData<<<blocksFor(cellCount), kBlockSize>>>(
        view, selected, cells, level.data(), surfaceFlag.data(), zone.data(), boundaryMask.data()
    );
    gpu::check(cudaGetLastError(), "gatherCellData");
    gpu::check(cudaDeviceSynchronize(), "OcTreeVtuWriter");
    const auto tDownload = Clock::now();

    LeafArrays host;
    host.points = points.download();
    host.connectivity = connectivity.download();
    host.level = level.download();
    host.surface = surfaceFlag.download();
    host.zone = zone.download();
    host.boundaryMask = boundaryMask.download();
    host.gpuSeconds = secondsBetween(tGpu, tDownload);
    host.downloadSeconds = secondsBetween(tDownload, Clock::now());
    return host;
}

VtuWriteStats writeLeaves(
    const std::string& path,
    const OcTreeData& tree,
    const std::uint32_t* selected,
    std::size_t cellCount,
    const std::vector<double>& targets = {}
) {
    if (!targets.empty() && targets.size() != cellCount) throw std::invalid_argument("wrong target count");
    if (cellCount == 0) {
        throw std::invalid_argument("OcTreeVtuWriter: no cells to write to " + path);
    }
    const LeafArrays leaves = extractLeaves(tree, selected, cellCount);
    const std::vector<double>& hostPoints = leaves.points;
    const std::vector<std::int32_t>& hostConnectivity = leaves.connectivity;
    const std::vector<std::uint8_t>& hostLevel = leaves.level;
    const std::vector<std::uint8_t>& hostSurface = leaves.surface;
    const std::vector<std::uint8_t>& hostZone = leaves.zone;
    const bool hasZone = !hostZone.empty();
    const std::size_t pointCount = hostPoints.size() / 3;
    const auto tWrite = Clock::now();

    std::vector<std::int64_t> offsets(cellCount);
    for (std::size_t k = 0; k < cellCount; ++k) {
        offsets[k] = static_cast<std::int64_t>(8 * (k + 1));
    }
    const std::vector<std::uint8_t> types(cellCount, kVtkHexahedron);

    // 3. XML header with the byte offsets of the appended blocks.
    const std::uint64_t blockBytes[7] = {
        hostPoints.size() * sizeof(double),
        hostConnectivity.size() * sizeof(std::int32_t),
        offsets.size() * sizeof(std::int64_t),
        types.size(),
        hostLevel.size(),
        hostSurface.size(),
        hostZone.size(),
    };
    std::uint64_t blockOffset[7];
    std::uint64_t running = 0;
    for (int b = 0; b < 7; ++b) {
        blockOffset[b] = running;
        running += sizeof(std::uint64_t) + blockBytes[b];
    }

    std::ostringstream header;
    header << "<?xml version=\"1.0\"?>\n"
           << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
              "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
           << "  <UnstructuredGrid>\n"
           << "    <Piece NumberOfPoints=\"" << pointCount << "\" NumberOfCells=\"" << cellCount << "\">\n"
           << "      <Points>\n"
           << "        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" "
              "format=\"appended\" offset=\"" << blockOffset[0] << "\"/>\n"
           << "      </Points>\n"
           << "      <Cells>\n"
           << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"appended\" offset=\""
           << blockOffset[1] << "\"/>\n"
           << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\""
           << blockOffset[2] << "\"/>\n"
           << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\""
           << blockOffset[3] << "\"/>\n"
           << "      </Cells>\n"
           << "      <CellData Scalars=\"level\">\n"
           << "        <DataArray type=\"UInt8\" Name=\"level\" format=\"appended\" offset=\""
           << blockOffset[4] << "\"/>\n"
           << "        <DataArray type=\"UInt8\" Name=\"surface\" format=\"appended\" offset=\""
           << blockOffset[5] << "\"/>\n";
    if (hasZone) {
        header << "        <DataArray type=\"UInt8\" Name=\"zone\" format=\"appended\" offset=\""
               << blockOffset[6] << "\"/>\n";
    }
    if (!targets.empty()) {
        header << "        <DataArray type=\"Float64\" Name=\"target_size\" format=\"appended\" offset=\""
               << (hasZone ? running : blockOffset[6]) << "\"/>\n";
    }
    header << "      </CellData>\n"
           << "    </Piece>\n"
           << "  </UnstructuredGrid>\n"
           << "  <AppendedData encoding=\"raw\">\n_";

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("OcTreeVtuWriter: cannot open " + path);
    }
    const std::string headerText = header.str();
    out.write(headerText.data(), static_cast<std::streamsize>(headerText.size()));
    writeBlock(out, hostPoints);
    writeBlock(out, hostConnectivity);
    writeBlock(out, offsets);
    writeBlock(out, types);
    writeBlock(out, hostLevel);
    writeBlock(out, hostSurface);
    if (hasZone) {
        writeBlock(out, hostZone);
    }
    if (!targets.empty()) writeBlock(out,targets);
    out << "\n  </AppendedData>\n</VTKFile>\n";
    out.flush();
    if (!out) {
        throw std::runtime_error("OcTreeVtuWriter: failed while writing " + path);
    }
    const auto fileBytes = static_cast<std::uint64_t>(out.tellp());
    out.close();
    const auto tSync = Clock::now();

    // Force the data onto the storage device so the timing is not just a
    // copy into the page cache.
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0 || ::fsync(fd) != 0) {
        if (fd >= 0) {
            ::close(fd);
        }
        throw std::runtime_error("OcTreeVtuWriter: fsync failed for " + path);
    }
    ::close(fd);
    const auto tEnd = Clock::now();

    VtuWriteStats stats;
    stats.cellCount = cellCount;
    stats.pointCount = pointCount;
    stats.fileBytes = fileBytes;
    stats.gpuSeconds = leaves.gpuSeconds;
    stats.downloadSeconds = leaves.downloadSeconds;
    stats.writeSeconds = secondsBetween(tWrite, tSync);
    stats.syncSeconds = secondsBetween(tSync, tEnd);
    return stats;
}

}  // namespace

mesh::VolumeMesh toVolumeMesh(const OcTreeData& tree) {
    if (!tree.hasZones()) {
        throw std::logic_error("OcTreeVtuWriter: toVolumeMesh needs classifyZones first");
    }
    return extractLeafMesh(tree, nullptr, tree.leafCount());
}

mesh::VolumeMesh extractLeafMesh(const OcTreeData& tree, const std::uint32_t* selected,
                                    std::size_t count) {
    LeafArrays leaves = extractLeaves(tree, selected, count);
    if (selected) leaves.zone.assign(count, mesh::FLUID_ZONE);
    mesh::VolumeData data;
    data.points = std::move(leaves.points);
    data.connectivity = std::move(leaves.connectivity);
    data.level = std::move(leaves.level);
    data.zone = std::move(leaves.zone);
    data.boundaryMask = std::move(leaves.boundaryMask);
    return mesh::VolumeMesh(std::move(data));
}

VtuWriteStats writeVtu(const std::string& path, const OcTreeData& tree) {
    return writeLeaves(path, tree, nullptr, tree.leafCount());
}

VtuWriteStats writeVtu(const std::string& path, const OcTreeData& tree,
                       const std::vector<double>& targets) {
    return writeLeaves(path,tree,nullptr,tree.leafCount(),targets);
}

VtuWriteStats writeVtuSlice(
    const std::string& path,
    const OcTreeData& tree,
    int axis,
    double value
) {
    if (axis < 0 || axis > 2) {
        throw std::invalid_argument("OcTreeVtuWriter: slice axis must be 0, 1 or 2");
    }
    const GridGeometry& grid = tree.grid();
    const double unit = unitCoordinate(grid, axis, value);
    if (!(unit >= 0.0) || unit > static_cast<double>(grid.unitCount[axis])) {
        throw std::invalid_argument("OcTreeVtuWriter: slice plane lies outside the domain");
    }

    const OcTreeDeviceView view = tree.deviceView();
    gpu::DeviceArray<std::uint32_t> selected(tree.leafCount());
    std::uint32_t* end = thrust::copy_if(
        thrust::device,
        thrust::counting_iterator<std::uint32_t>(0),
        thrust::counting_iterator<std::uint32_t>(view.count),
        selected.data(),
        CutByPlane{view.codes, view.levels, grid, axis, unit}
    );
    return writeLeaves(path, tree, selected.data(), static_cast<std::size_t>(end - selected.data()));
}

}  // namespace octree
