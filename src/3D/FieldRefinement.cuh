#pragma once
#include "OcTreeData.hpp"
#include "SizeField.hpp"

namespace octree {
__device__ inline bool fieldSplit(feature::SizeFieldView field, const GridGeometry& grid,
                           MortonCode code, Level level, bool testSurface, bool& cut) {
    const auto box = cellBox(grid,code,level);
    const auto edge = longestEdge(grid,code,level);
    if (testSurface && field.requiresSurfaceSplit(box,cut,edge)) return true;
    if (cut) {
        for (unsigned c = 0; c < 8; ++c) {
            const double p[3] = {c & 1 ? box.hi[0] : box.lo[0],
                                 c & 2 ? box.hi[1] : box.lo[1],
                                 c & 4 ? box.hi[2] : box.lo[2]};
            if (field.requiresSplit(p,edge)) return true;
        }
        return false;
    }
    double center[3];
    for (int a=0; a<3; ++a) center[a] = 0.5*box.lo[a]+0.5*box.hi[a];
    return field.requiresSplit(center,edge);
}

// Classify every input leaf once. After a split, only pending children
// need field queries, and only children of CUT parents can intersect.
static __global__ void applySizeFieldFront(
    feature::SizeFieldView field, OcTreeDeviceView tree,
    const std::uint32_t* front, std::uint32_t frontCount, Level maxLevel,
    bool firstRound, std::uint8_t* flags, std::uint8_t* split
) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= frontCount) return;
    const auto i = front[t];
    if (!firstRound && !(flags[i] & LeafPending)) return;

    const Level level = tree.levels[i];
    const bool test = firstRound || (flags[i] & LeafSurface);
    bool cut = false;
    if (level == maxLevel) {
        if (test) cut = surface::boxIntersectsSurface(field.bvh,cellBox(tree.grid,tree.codes[i],level));
    } else if (fieldSplit(field,tree.grid,tree.codes[i],level,test,cut)) {
        split[i] = 1;
    }
    flags[i] = static_cast<std::uint8_t>((flags[i] & ~(LeafSurface | LeafPending)) |
                                         (cut ? LeafSurface : 0));
}

} // namespace octree
