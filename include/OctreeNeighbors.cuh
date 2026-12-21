#pragma once

#include "OcTreeData.hpp"

namespace octree {

// Index of the leaf containing finest-unit code p: the last leaf whose code
// is <= p. Valid because the leaves partition the domain and p lies in it.
__device__ inline std::uint32_t findLeaf(
    const MortonCode* codes,
    std::uint32_t count,
    MortonCode p
) {
    std::uint32_t lo = 0;
    std::uint32_t hi = count;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        if (codes[mid] <= p) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo - 1;
}

// Leaf across one face of the leaf with min corner u and edge length size
// (integer units): the leaf holding the unit cell just outside the face at
// the min corner. It always shares a face with the leaf, and when it is not
// finer it is the only leaf across that face. Returns false on the domain
// boundary.
__device__ inline bool faceNeighbor(
    const GridGeometry& grid,
    const MortonCode* codes,
    std::uint32_t count,
    const std::uint32_t u[3],
    std::uint32_t size,
    int axis,
    int side,
    std::uint32_t& neighbor
) {
    std::uint32_t p[3] = {u[0], u[1], u[2]};
    if (side == 0) {
        if (u[axis] == 0) {
            return false;
        }
        p[axis] = u[axis] - 1;
    } else {
        if (u[axis] + size >= grid.unitCount[axis]) {
            return false;
        }
        p[axis] = u[axis] + size;
    }
    neighbor = findLeaf(codes, count, morton::encode(p[0], p[1], p[2]));
    return true;
}

} // namespace octree
