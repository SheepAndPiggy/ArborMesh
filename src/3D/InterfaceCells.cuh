#pragma once
#include "OcTreeData.hpp"
#include <algorithm>

namespace octree::interfaces {

// Invert the outward-rounded AABB test, including the nonuniform roots.
// Touching either endpoint belongs to the overlap interval.
struct Range { unsigned start, count; };
__device__ inline Range latticeRange(const GridGeometry& grid, int a, unsigned step,
                                     const surface::BoxF& box) {
    const unsigned n=grid.unitCount[a]/step;
    unsigned lo=0, hi=n;
    while (lo<hi) {
        const unsigned m=(lo+hi)/2;
        if (__double2float_ru(octree::worldCoordinate(grid,a,(m+1)*step))<box.lo[a]) lo=m+1;
        else hi=m;
    }
    const unsigned first=lo;
    hi=n;
    while (lo<hi) {
        const unsigned m=(lo+hi)/2;
        if (__double2float_rd(octree::worldCoordinate(grid,a,m*step))<=box.hi[a]) lo=m+1;
        else hi=m;
    }
    return {first,lo-first};
}

// One warp per triangle is worthwhile only for sufficiently dense grids.
// Bound both the sum of all candidate counts and the maximum warp work.
// These limits select a traversal and never truncate the geometry.
inline unsigned workLimit(std::size_t leaves, int triangles) {
    if (triangles<=0 || leaves<16ull*triangles) return 0;
    return std::min<std::size_t>(8192,16*(leaves/triangles));
}

template<class Mark>
__device__ bool visitCells(const GridGeometry& grid, Level level, surface::LbvhView tree,
                           unsigned face, unsigned limit, Mark mark) {
    const auto& bounds=tree.boxes[tree.triangleCount-1+face];
    const auto step=cellUnits(grid,level);
    const auto x=latticeRange(grid,0,step,bounds);
    const auto y=latticeRange(grid,1,step,bounds);
    const auto z=latticeRange(grid,2,step,bounds);
    const auto size=std::uint64_t(x.count)*y.count*z.count;
    if (size>limit) return false;
    for (unsigned j=threadIdx.x&31;j<size;j+=32) {
        const unsigned u=x.start+j%x.count, v=y.start+j/x.count%y.count, w=z.start+j/(x.count*y.count);
        const auto code=morton::encode(u*step,v*step,w*step);
        if (surface::triangleIntersectsBox(tree.triangles[face],cellBox(grid,code,level)))
            mark(code,u,v,w);
    }
    return true;
}

} // namespace octree::interfaces
