#include "VolumeMesh.hpp"

#include "TecplotDat.hpp"

#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little, "VTU writer assumes little endian");

namespace mesh {
namespace {

constexpr std::uint8_t kVtkQuad = 9;
constexpr std::uint8_t kVtkHexahedron = 12;
constexpr std::int32_t kUnmapped = -1;

// Corners of the hexahedron faces in VTK_HEXAHEDRON numbering, ordered so
// that the face normal points out of the cell. Indexed by DomainBoundary.
constexpr int kFaceCorners[kDomainBoundaryCount][4] = {
    {0, 4, 7, 3},  // xmin
    {1, 2, 6, 5},  // xmax
    {0, 1, 5, 4},  // ymin
    {3, 7, 6, 2},  // ymax
    {0, 3, 2, 1},  // zmin
    {4, 5, 6, 7},  // zmax
};

struct CellArray {
    const char* name;
    const std::vector<std::uint8_t>* values;
};

template <typename T>
void writeBlock(std::ofstream& out, const std::vector<T>& data) {
    const std::uint64_t bytes = data.size() * sizeof(T);
    out.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(bytes));
}

// Single-piece unstructured grid whose cells all have the same type.
std::uint64_t writeUniformCellsVtu(
    const std::string& path,
    const std::vector<double>& points,
    const std::vector<std::int32_t>& connectivity,
    std::size_t nodesPerCell,
    std::uint8_t vtkType,
    const std::vector<CellArray>& cellArrays,
    const std::vector<double>* pointDistance = nullptr
) {
    const std::size_t cellCount = connectivity.size() / nodesPerCell;
    const std::size_t pointCount = points.size() / 3;
    if (cellCount == 0) {
        throw std::invalid_argument("VolumeMesh: no cells to write to " + path);
    }

    std::vector<std::int64_t> offsets(cellCount);
    for (std::size_t k = 0; k < cellCount; ++k) {
        offsets[k] = static_cast<std::int64_t>(nodesPerCell * (k + 1));
    }
    const std::vector<std::uint8_t> types(cellCount, vtkType);

    // Byte offsets of the appended blocks; every block has a UInt64 header.
    std::uint64_t running = 0;
    const auto reserve = [&running](std::uint64_t bytes) {
        const std::uint64_t offset = running;
        running += sizeof(std::uint64_t) + bytes;
        return offset;
    };
    const std::uint64_t pointsOffset = reserve(points.size() * sizeof(double));
    const std::uint64_t connectivityOffset = reserve(connectivity.size() * sizeof(std::int32_t));
    const std::uint64_t offsetsOffset = reserve(offsets.size() * sizeof(std::int64_t));
    const std::uint64_t typesOffset = reserve(types.size());

    std::ostringstream header;
    header << "<?xml version=\"1.0\"?>\n"
           << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
              "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
           << "  <UnstructuredGrid>\n"
           << "    <Piece NumberOfPoints=\"" << pointCount << "\" NumberOfCells=\"" << cellCount
           << "\">\n"
           << "      <Points>\n"
           << "        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" "
              "format=\"appended\" offset=\"" << pointsOffset << "\"/>\n"
           << "      </Points>\n"
           << "      <Cells>\n"
           << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"appended\" offset=\""
           << connectivityOffset << "\"/>\n"
           << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\""
           << offsetsOffset << "\"/>\n"
           << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\""
           << typesOffset << "\"/>\n"
           << "      </Cells>\n";
    const bool hasDistance = pointDistance != nullptr && !pointDistance->empty();
    if (hasDistance) {
        if (pointDistance->size() != pointCount) {
            throw std::invalid_argument("VolumeMesh: wall distance has the wrong size");
        }
        header << "      <PointData Scalars=\"wall_distance\">\n"
               << "        <DataArray type=\"Float64\" Name=\"wall_distance\" format=\"appended\" offset=\""
               << reserve(pointDistance->size() * sizeof(double)) << "\"/>\n"
               << "      </PointData>\n";
    }
    if (!cellArrays.empty()) {
        header << "      <CellData Scalars=\"" << cellArrays.front().name << "\">\n";
        for (const CellArray& array : cellArrays) {
            if (array.values->size() != cellCount) {
                throw std::invalid_argument(
                    std::string("VolumeMesh: cell array '") + array.name + "' has the wrong size"
                );
            }
            header << "        <DataArray type=\"UInt8\" Name=\"" << array.name
                   << "\" format=\"appended\" offset=\"" << reserve(cellCount) << "\"/>\n";
        }
        header << "      </CellData>\n";
    }
    header << "    </Piece>\n"
           << "  </UnstructuredGrid>\n"
           << "  <AppendedData encoding=\"raw\">\n_";

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("VolumeMesh: cannot open " + path);
    }
    const std::string headerText = header.str();
    out.write(headerText.data(), static_cast<std::streamsize>(headerText.size()));
    writeBlock(out, points);
    writeBlock(out, connectivity);
    writeBlock(out, offsets);
    writeBlock(out, types);
    if (hasDistance) {
        writeBlock(out, *pointDistance);
    }
    for (const CellArray& array : cellArrays) {
        writeBlock(out, *array.values);
    }
    out << "\n  </AppendedData>\n</VTKFile>\n";
    out.flush();
    if (!out) {
        throw std::runtime_error("VolumeMesh: failed while writing " + path);
    }
    return static_cast<std::uint64_t>(out.tellp());
}

// Renumbers the points referenced by `connectivity` compactly, in order of
// first use, and appends their coordinates to `outPoints` (and their
// distances to `outDistance` when `distance` is not empty).
void compactPoints(
    const std::vector<double>& points,
    const std::vector<double>& distance,
    std::vector<std::int32_t>& connectivity,
    std::vector<double>& outPoints,
    std::vector<double>* outDistance
) {
    std::vector<std::int32_t> remap(points.size() / 3, kUnmapped);
    std::int32_t next = 0;
    for (std::int32_t& id : connectivity) {
        std::int32_t& mapped = remap[static_cast<std::size_t>(id)];
        if (mapped == kUnmapped) {
            mapped = next++;
            const std::size_t source = 3 * static_cast<std::size_t>(id);
            outPoints.insert(outPoints.end(), points.begin() + source, points.begin() + source + 3);
            if (outDistance != nullptr && !distance.empty()) {
                outDistance->push_back(distance[static_cast<std::size_t>(id)]);
            }
        }
        id = mapped;
    }
}

}  // namespace

std::string_view zoneName(Zone zone) noexcept {
    switch (zone) {
    case FLUID_ZONE:
        return "fluid";
    case CUT_ZONE:
        return "cut";
    case GEOM_ZONE:
        return "geom";
    }
    return "unknown";
}

std::string_view domainBoundaryName(DomainBoundary boundary) noexcept {
    switch (boundary) {
    case DomainBoundary::XMin:
        return "xmin";
    case DomainBoundary::XMax:
        return "xmax";
    case DomainBoundary::YMin:
        return "ymin";
    case DomainBoundary::YMax:
        return "ymax";
    case DomainBoundary::ZMin:
        return "zmin";
    case DomainBoundary::ZMax:
        return "zmax";
    }
    return "unknown";
}

VolumeMesh::VolumeMesh(VolumeData data) : data_(std::move(data)) {
    const std::size_t cells = data_.level.size();
    if (data_.points.size() % 3 != 0 || data_.connectivity.size() != 8 * cells ||
        data_.zone.size() != cells || data_.boundaryMask.size() != cells) {
        throw std::invalid_argument("VolumeMesh: inconsistent array sizes");
    }
    if (!data_.pointDistance.empty() && data_.pointDistance.size() != data_.points.size() / 3) {
        throw std::invalid_argument("VolumeMesh: point distance count does not match the points");
    }
    if (data_.points.size() / 3 >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::length_error("VolumeMesh: too many points for Int32 connectivity");
    }
    const auto points = static_cast<std::int32_t>(data_.points.size() / 3);
    for (const std::int32_t id : data_.connectivity) {
        if (id < 0 || id >= points) {
            throw std::out_of_range("VolumeMesh: connectivity references a missing point");
        }
    }
    for (const std::uint8_t zone : data_.zone) {
        if (zone >= kZoneCount) {
            throw std::invalid_argument("VolumeMesh: unknown zone id");
        }
    }
}

void VolumeMesh::setPointDistance(std::vector<double> distance) {
    if (!distance.empty() && distance.size() != pointCount()) {
        throw std::invalid_argument("VolumeMesh: point distance count does not match the points");
    }
    data_.pointDistance = std::move(distance);
}

std::size_t VolumeMesh::zoneCellCount(Zone zone) const noexcept {
    std::size_t count = 0;
    for (const std::uint8_t value : data_.zone) {
        count += value == zone ? 1 : 0;
    }
    return count;
}

VolumeMesh VolumeMesh::extractZone(Zone zone) const {
    const std::size_t count = zoneCellCount(zone);
    VolumeData out;
    out.connectivity.reserve(8 * count);
    out.level.reserve(count);
    out.zone.reserve(count);
    out.boundaryMask.reserve(count);
    for (std::size_t cell = 0; cell < cellCount(); ++cell) {
        if (data_.zone[cell] != zone) {
            continue;
        }
        out.connectivity.insert(
            out.connectivity.end(),
            data_.connectivity.begin() + 8 * cell,
            data_.connectivity.begin() + 8 * cell + 8
        );
        out.level.push_back(data_.level[cell]);
        out.zone.push_back(data_.zone[cell]);
        out.boundaryMask.push_back(data_.boundaryMask[cell]);
    }
    compactPoints(data_.points, data_.pointDistance, out.connectivity, out.points, &out.pointDistance);
    return VolumeMesh(std::move(out));
}

BoundaryPatch VolumeMesh::extractBoundary(DomainBoundary boundary) const {
    const auto face = static_cast<int>(boundary);
    const auto bit = static_cast<std::uint8_t>(1u << face);
    BoundaryPatch patch;
    patch.name = std::string(domainBoundaryName(boundary));
    for (std::size_t cell = 0; cell < cellCount(); ++cell) {
        if ((data_.boundaryMask[cell] & bit) == 0) {
            continue;
        }
        for (const int corner : kFaceCorners[face]) {
            patch.quads.push_back(data_.connectivity[8 * cell + corner]);
        }
        patch.cells.push_back(static_cast<std::uint32_t>(cell));
        patch.level.push_back(data_.level[cell]);
        patch.zone.push_back(data_.zone[cell]);
    }
    compactPoints(data_.points, data_.pointDistance, patch.quads, patch.points, nullptr);
    return patch;
}

std::uint64_t VolumeMesh::writeVtu(const std::string& path) const {
    return writeUniformCellsVtu(
        path,
        data_.points,
        data_.connectivity,
        8,
        kVtkHexahedron,
        {{"level", &data_.level}, {"zone", &data_.zone}},
        &data_.pointDistance
    );
}

std::uint64_t VolumeMesh::writeZoneVtu(const std::string& path, Zone zone) const {
    return extractZone(zone).writeVtu(path);
}

std::uint64_t VolumeMesh::writeBoundaryVtu(
    const std::string& path,
    DomainBoundary boundary
) const {
    return writeBoundaryPatchVtu(path, extractBoundary(boundary));
}

std::vector<std::string> VolumeMesh::writeParts(const std::string& prefix) const {
    std::vector<std::string> written;
    for (int z = 0; z < kZoneCount; ++z) {
        const auto zone = static_cast<Zone>(z);
        const VolumeMesh part = extractZone(zone);
        if (part.empty()) {
            continue;
        }
        const std::string path = prefix + "_" + std::string(zoneName(zone)) + ".vtu";
        part.writeVtu(path);
        written.push_back(path);
    }
    for (int b = 0; b < kDomainBoundaryCount; ++b) {
        const BoundaryPatch patch = extractBoundary(static_cast<DomainBoundary>(b));
        if (patch.faceCount() == 0) {
            continue;
        }
        const std::string path = prefix + "_" + patch.name + ".vtu";
        writeBoundaryPatchVtu(path, patch);
        written.push_back(path);
    }
    return written;
}

TecplotZone toTecplotZone(const VolumeMesh& volume, const std::string& zoneName) {
    const VolumeData& d = volume.data();
    TecplotZone zone;
    zone.title = "MeshRefineCUDA octree";
    zone.zoneName = zoneName;
    zone.points = d.points;
    zone.connectivity = d.connectivity;
    if (!d.pointDistance.empty()) {
        zone.pointVariableNames.push_back("wall_distance");
        zone.pointVariables.push_back(d.pointDistance);
    }
    zone.cellVariableNames = {"level", "zone"};
    zone.cellVariables.emplace_back(d.level.begin(), d.level.end());
    zone.cellVariables.emplace_back(d.zone.begin(), d.zone.end());
    return zone;
}

VolumeMesh fromTecplotZone(const TecplotZone& zone) {
    VolumeData d;
    d.points = zone.points;
    d.connectivity = zone.connectivity;
    const std::size_t cells = zone.elementCount();
    d.level.assign(cells, 0);
    d.zone.assign(cells, FLUID_ZONE);
    d.boundaryMask.assign(cells, 0);
    auto toBytes = [&](int index, std::vector<std::uint8_t>& out, int limit) {
        if (index < 0) return;
        const std::vector<double>& values = zone.cellVariables[static_cast<std::size_t>(index)];
        for (std::size_t i = 0; i < cells; ++i) {
            const double v = values[i];
            if (!(v >= 0.0 && v <= limit) || v != static_cast<double>(static_cast<int>(v))) {
                throw std::invalid_argument("fromTecplotZone: invalid level/zone value");
            }
            out[i] = static_cast<std::uint8_t>(v);
        }
    };
    toBytes(zone.cellVariable("level"), d.level, 255);
    toBytes(zone.cellVariable("zone"), d.zone, kZoneCount - 1);
    const int distance = zone.pointVariable("wall_distance");
    if (distance >= 0) {
        d.pointDistance = zone.pointVariables[static_cast<std::size_t>(distance)];
    }
    return VolumeMesh(std::move(d));
}

std::uint64_t writeBoundaryPatchVtu(const std::string& path, const BoundaryPatch& patch) {
    return writeUniformCellsVtu(
        path,
        patch.points,
        patch.quads,
        4,
        kVtkQuad,
        {{"level", &patch.level}, {"zone", &patch.zone}}
    );
}

}  // namespace mesh
