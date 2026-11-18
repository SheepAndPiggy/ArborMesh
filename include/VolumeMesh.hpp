#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mesh {

// Classification of a volume cell against the closed object surface.
enum Zone : std::uint8_t {
    FLUID_ZONE = 0,  // connected to the user seed point without crossing the surface
    CUT_ZONE = 1,    // the closed cell box shares at least one point with the surface
    GEOM_ZONE = 2,   // every other cell: enclosed by the surface
};
inline constexpr int kZoneCount = 3;

// "fluid", "cut", "geom".
std::string_view zoneName(Zone zone) noexcept;

// The six faces of the axis-aligned computational domain. The value is also
// the bit index used in VolumeData::boundaryMask.
enum class DomainBoundary : std::uint8_t {
    XMin = 0,
    XMax = 1,
    YMin = 2,
    YMax = 3,
    ZMin = 4,
    ZMax = 5,
};
inline constexpr int kDomainBoundaryCount = 6;

// "xmin", "xmax", "ymin", "ymax", "zmin", "zmax".
std::string_view domainBoundaryName(DomainBoundary boundary) noexcept;

// Hexahedral volume mesh in flat arrays (structure of arrays).
struct VolumeData {
    std::vector<double> points;              // x, y, z per point
    std::vector<std::int32_t> connectivity;  // 8 point ids per cell, VTK_HEXAHEDRON order
    std::vector<std::uint8_t> level;         // octree level per cell
    std::vector<std::uint8_t> zone;          // mesh::Zone per cell
    std::vector<std::uint8_t> boundaryMask;  // bit b set: the cell has a face on DomainBoundary b
    // Optional point field: signed wall distance per point (empty when not
    // computed). + on the fluid side, - inside the geometry.
    std::vector<double> pointDistance;
};

// Quadrilateral faces of the cells lying on one domain boundary. The quads
// are oriented with their normal pointing out of the domain.
struct BoundaryPatch {
    std::string name;
    std::vector<double> points;        // x, y, z per point (only the points in use)
    std::vector<std::int32_t> quads;   // 4 point ids per face
    std::vector<std::uint32_t> cells;  // owning cell in the volume mesh
    std::vector<std::uint8_t> level;   // level of the owning cell
    std::vector<std::uint8_t> zone;    // zone of the owning cell

    std::size_t faceCount() const noexcept {
        return cells.size();
    }
    std::size_t pointCount() const noexcept {
        return points.size() / 3;
    }
};

// Host-side container of everything the mesh generator outputs: the
// hexahedral cells with their level and zone, and the domain boundaries.
class VolumeMesh {
public:
    VolumeMesh() = default;

    // Takes ownership of the arrays; throws when they are inconsistent.
    explicit VolumeMesh(VolumeData data);

    bool empty() const noexcept {
        return data_.level.empty();
    }
    std::size_t cellCount() const noexcept {
        return data_.level.size();
    }
    std::size_t pointCount() const noexcept {
        return data_.points.size() / 3;
    }
    std::size_t zoneCellCount(Zone zone) const noexcept;

    const VolumeData& data() const noexcept {
        return data_;
    }

    // Attaches a per-point signed wall distance (pointCount() values).
    void setPointDistance(std::vector<double> distance);
    bool hasPointDistance() const noexcept {
        return !data_.pointDistance.empty();
    }

    // Cells of one zone with their points renumbered compactly.
    VolumeMesh extractZone(Zone zone) const;

    // Faces lying on one domain boundary.
    BoundaryPatch extractBoundary(DomainBoundary boundary) const;

    // Binary VTU (appended raw data, UInt64 headers) of VTK_HEXAHEDRON cells
    // with the cell data "level" and "zone". Returns the file size in bytes.
    std::uint64_t writeVtu(const std::string& path) const;
    std::uint64_t writeZoneVtu(const std::string& path, Zone zone) const;

    // Binary VTU of VTK_QUAD faces with the cell data "level" and "zone".
    std::uint64_t writeBoundaryVtu(const std::string& path, DomainBoundary boundary) const;

    // Writes <prefix>_fluid.vtu, <prefix>_cut.vtu, <prefix>_geom.vtu and
    // <prefix>_xmin.vtu ... <prefix>_zmax.vtu. Empty parts are skipped.
    // Returns the paths that were written.
    std::vector<std::string> writeParts(const std::string& prefix) const;

private:
    VolumeData data_;
};

struct TecplotZone;

// Tecplot FEBRICK zone of a volume mesh: point variable "wall_distance"
// (when present) and cell variables "level" and "zone".
TecplotZone toTecplotZone(const VolumeMesh& volume, const std::string& zoneName = "volume");

// Volume mesh back from a Tecplot zone written by toTecplotZone. Missing
// level / zone variables default to 0 / FLUID_ZONE; boundaryMask is not
// stored in the file and is left at 0.
VolumeMesh fromTecplotZone(const TecplotZone& zone);

// Writes a boundary patch as VTK_QUAD cells. Returns the file size in bytes.
std::uint64_t writeBoundaryPatchVtu(const std::string& path, const BoundaryPatch& patch);

}  // namespace mesh
