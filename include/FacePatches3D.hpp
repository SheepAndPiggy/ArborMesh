#pragma once
#include "DeviceMesh3D.hpp"

namespace mesh3d {

// One rectangle of the full Cartesian background, before any zone filtering.
// The coarse leaf owns a hanging fan. Otherwise the positive direction owns
// the pair. Physical boundaries have just the one incident leaf.
struct FacePatch3D {
    static constexpr std::uint8_t whole=4;
    unsigned owner,neighbor; // neighbor == missing on Boundary::Domain
    std::uint8_t direction;   // owner outward, -x,+x,-y,+y,-z,+z
    std::uint8_t ownerPart,neighborPart; // whole or quadrant in ascending tangent axes
    Boundary boundary;

    OCTREE_HD unsigned axis() const {return direction/2;}
    OCTREE_HD int normalSign() const {return direction&1 ? 1 : -1;}
    OCTREE_HD static int side(unsigned dir) {
        constexpr int order[]={4,2,1,3,0,5};
        return order[dir];
    }
    OCTREE_HD int ownerSide() const {return side(direction);}
    OCTREE_HD int neighborSide() const {return neighbor==missing ? -1 : side(direction^1);}
    // Add to the neighbor along axis() to place it in the owner's frame.
    OCTREE_HD double shift(const octree::GridGeometry& grid) const {
        return boundary==Boundary::Periodic ? normalSign()*(grid.upper[axis()]-grid.origin[axis()]) : 0.;
    }
    // Tangential bounds come from the finer cell. Use the owner's actual
    // plane, even for a periodic self-pair or unequal boundary root widths.
    OCTREE_HD surface::BoxD box(octree::OcTreeDeviceView tree) const {
        const auto leaf=ownerPart==whole ? owner : neighbor;
        auto rect=octree::cellBox(tree.grid,tree.codes[leaf],tree.levels[leaf]);
        const auto a=axis();
        double plane;
        if (boundary==Boundary::Periodic)
            plane=direction&1 ? tree.grid.upper[a] : tree.grid.origin[a];
        else if (leaf==owner) plane=direction&1 ? rect.hi[a] : rect.lo[a];
        else plane=direction&1 ? rect.lo[a] : rect.hi[a];
        rect.lo[a]=rect.hi[a]=plane;
        return rect;
    }
    OCTREE_HD double area(octree::OcTreeDeviceView tree) const {
        const auto r=box(tree);
        const auto b=(axis()+1)%3,c=(axis()+2)%3;
        return (r.hi[b]-r.lo[b])*(r.hi[c]-r.lo[c]);
    }
};
static_assert(sizeof(FacePatch3D)==12);

struct FacePatchRange3D {unsigned first,count;};

struct FacePatchView3D {
    const FacePatch3D* patches=nullptr;
    const unsigned* first=nullptr; // direction-major, one start per leaf face
    unsigned count=0,leaves=0;

    // Use direction, not Foundation side. Coarse quadrants are contiguous.
    OCTREE_HD FacePatchRange3D face(unsigned leaf,unsigned dir) const {
        if (leaf>=leaves || dir>=6) return {};
        const auto id=first[std::size_t(dir)*leaves+leaf];
        const auto& r=patches[id];
        return {id,r.owner==leaf && r.ownerPart!=FacePatch3D::whole ? 4u : 1u};
    }
};

// Optional GPU table for a complete, face-balanced background. Only rebuild
// after layout changes. The returned device view lasts until rebuild/destruction.
// Emission is ordered on stream; wait before use on another stream.
class FacePatches3D {
public:
    FacePatchView3D build(octree::OcTreeDeviceView tree,cudaStream_t stream=nullptr);
    FacePatchView3D view() const {
        if (rows_.empty()) return {};
        return {rows_.data(),first_.data(),unsigned(rows_.size()),unsigned(first_.size()/6)};
    }

private:
    gpu::DeviceArray<FacePatch3D> rows_;
    gpu::DeviceArray<unsigned> first_;
    gpu::DeviceArray<std::uint16_t> plan_;
    gpu::DeviceArray<unsigned long long> offsets_;
    gpu::DeviceArray<std::byte> scratch_;
};
} // namespace mesh3d
