#pragma once
#include "OcTreeData.hpp"
#include <span>

namespace mesh3d {

// One non-overlapping periodic patch, from the low to the high domain face.
// Indices address complete background leaves, including any OverSet holes.
// Quadrants follow DeviceMesh3D::adjacent, with a distinct whole-face marker.
struct PeriodicPair3D {
    static constexpr std::uint8_t whole=4;
    unsigned low, high;
    std::uint16_t axis;
    std::uint8_t lowPart, highPart;

    OCTREE_HD unsigned lowSide() const {return axis==0 ? 4 : axis==1 ? 1 : 0;}
    OCTREE_HD unsigned highSide() const {return axis==0 ? 2 : axis==1 ? 3 : 5;}
    OCTREE_HD double period(const octree::GridGeometry& grid) const {
        return grid.upper[axis]-grid.origin[axis];
    }
    // Low-side patch in world coordinates. Translate by +period along axis
    // for its match. The finer cell supplies the exact tangential limits.
    OCTREE_HD surface::BoxD patch(octree::OcTreeDeviceView t) const {
        const unsigned i=lowPart==whole ? low : high;
        auto box=octree::cellBox(t.grid,t.codes[i],t.levels[i]);
        box.lo[axis]=box.hi[axis]=t.grid.origin[axis];
        return box;
    }
};
static_assert(sizeof(PeriodicPair3D)==12);

// Optional compact list for boundary-only consumers. Sorted by low leaf,
// axis, then quadrant. Rebuild only when the tree topology changes.
class PeriodicPairs3D {
public:
    std::span<const PeriodicPair3D> build(octree::OcTreeDeviceView tree,cudaStream_t stream=nullptr);
    std::span<const PeriodicPair3D> pairs() const {return {rows_.data(),rows_.size()};}

private:
    gpu::DeviceArray<PeriodicPair3D> rows_;
    gpu::DeviceArray<unsigned long long> offsets_;
    gpu::DeviceArray<std::byte> scratch_;
};
} // namespace mesh3d
