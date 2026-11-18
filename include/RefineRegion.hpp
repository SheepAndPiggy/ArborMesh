#pragma once

#include "MeshIR.hpp"
#include "OcTreeData.hpp"
#include "SurfaceData.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace refine {

// How a region raises the level of the leaves it touches.
//
// Volume:  every leaf that overlaps the region (boundary included) is
//          refined to the region level.
// Surface: only leaves that overlap the region AND intersect the object
//          surface are refined to the region level.
//
// A leaf's final level is the maximum over the object surface level and
// every region that applies to it.
enum class RefineMode : std::uint8_t {
    Surface = 0,
    Volume = 1,
};

enum class RegionShape : std::uint8_t {
    Box = 0,
    Sphere = 1,
    Cylinder = 2,  // finite, capped; axis from p0 to p1
    Mesh = 3,      // closed, outward-oriented triangle surface
};

// Analytic primitive parameters (world coordinates).
struct BoxShape {
    mesh::Vec3d min;
    mesh::Vec3d max;
};

struct SphereShape {
    mesh::Vec3d center;
    double radius = 0.0;
};

struct CylinderShape {
    mesh::Vec3d p0;  // center of the first cap
    mesh::Vec3d p1;  // center of the second cap
    double radius = 0.0;
};

// A refinement region. Build one with the static factories.
class RefineRegion {
public:
    static RefineRegion box(const BoxShape& shape, octree::Level level, RefineMode mode);
    static RefineRegion sphere(const SphereShape& shape, octree::Level level, RefineMode mode);
    static RefineRegion cylinder(const CylinderShape& shape, octree::Level level, RefineMode mode);

    // Closed surface mesh with outward normals (STL facet normals or VTU
    // normals / corner_normals). The interior is the side the normals point
    // away from. Throws when the file has no triangles.
    static RefineRegion meshFile(const std::string& path, octree::Level level, RefineMode mode);
    static RefineRegion mesh(const mesh::MeshIR& surface, octree::Level level, RefineMode mode);

    RegionShape shape() const noexcept {
        return shape_;
    }
    RefineMode mode() const noexcept {
        return mode_;
    }
    octree::Level level() const noexcept {
        return level_;
    }
    const std::string& name() const noexcept {
        return name_;
    }
    void setName(std::string name) {
        name_ = std::move(name);
    }

    // Conservative world bounding box of the region.
    surface::BoxD bounds() const noexcept {
        return bounds_;
    }

    const BoxShape& boxShape() const noexcept {
        return box_;
    }
    const SphereShape& sphereShape() const noexcept {
        return sphere_;
    }
    const CylinderShape& cylinderShape() const noexcept {
        return cylinder_;
    }
    // Only for RegionShape::Mesh.
    const surface::SurfaceData* surface() const noexcept {
        return surface_.get();
    }

private:
    RefineRegion() = default;

    RegionShape shape_ = RegionShape::Box;
    RefineMode mode_ = RefineMode::Volume;
    octree::Level level_ = 0;
    std::string name_;
    surface::BoxD bounds_{};
    BoxShape box_;
    SphereShape sphere_;
    CylinderShape cylinder_;
    std::shared_ptr<const surface::SurfaceData> surface_;
};

struct RegionRefineStats {
    std::uint32_t iterations = 0;     // mark/split rounds
    std::size_t regionSplits = 0;     // leaves split to reach region levels
    std::uint32_t balanceRounds = 0;
    std::size_t balanceSplits = 0;    // leaves split by the local 2:1 repair
    std::size_t leafCount = 0;
};

// Applies all regions at once on the GPU, after the surface refinement and
// the global 2:1 balance:
//   1. repeat: every leaf computes its required level (max over the regions
//      it overlaps; surface-mode regions only for leaves cut by the object
//      surface) and leaves below it are split - only the new children are
//      re-tested in the next round;
//   2. a 2:1 wavefront starts from the leaves created in step 1 and stops
//      as soon as no violation is left (it does not sweep the whole domain).
// New children inherit the object-surface flag by re-testing them against
// `object` (pass the same SurfaceData used for refineToSurface).
// Any split invalidates the zones: classify after this call.
RegionRefineStats applyRefineRegions(
    octree::OcTreeData& tree,
    const surface::SurfaceData& object,
    const std::vector<RefineRegion>& regions
);

}  // namespace refine
