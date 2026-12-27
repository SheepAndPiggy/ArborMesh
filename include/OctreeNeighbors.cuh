#pragma once

#include "OcTreeData.hpp"

namespace octree {

// Select the high side on an internal face and the last cell at a
// physical maximum. A periodic maximum is identified with the minimum.
OCTREE_HD bool pointCode(const GridGeometry& grid,mesh::Vec3d p,MortonCode& key) {
    double x[]={p.x,p.y,p.z};
    unsigned u[3];
    for (int a=0;a<3;++a) {
        x[a]=wrapCoordinate(grid,a,x[a]);
        if (!(x[a]>=grid.origin[a] && x[a]<=grid.upper[a])) return false;
        const auto n=grid.unitCount[a];
        const auto t=unitCoordinate(grid,a,x[a]);
        unsigned i=t>=n ? n-1 : t>0 ? unsigned(t) : 0;
        if (i && x[a]<worldCoordinate(grid,a,i)) --i;
        else if (i+1<n && x[a]>=worldCoordinate(grid,a,i+1)) ++i;
        u[a]=i;
    }
    key=morton::encode(u[0],u[1],u[2]);
    return true;
}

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

__device__ inline unsigned locateLeaf(OcTreeDeviceView tree,mesh::Vec3d p,unsigned hint=UINT32_MAX) {
    MortonCode code;
    if (!tree.count || !pointCode(tree.grid,p,code)) return UINT32_MAX;
    if (hint<tree.count && tree.codes[hint]<=code &&
        code<=lastDescendant(tree.grid,tree.codes[hint],tree.levels[hint])) return hint;
    return findLeaf(tree.codes,tree.count,code);
}

// Position of a fine patch on the coarser face. Tangent axes in ascending order.
OCTREE_HD unsigned faceQuadrant(const unsigned u[3],unsigned h,unsigned axis) {
    return unsigned((u[axis==0 ? 1 : 0]&h)!=0) | (unsigned((u[axis==2 ? 1 : 2]&h)!=0)<<1);
}

// Leaf across one face of the leaf with min corner u and edge length size
// (integer units): the leaf holding the unit cell just outside the face at
// the min corner. It always shares a face with the leaf, and when it is not
// finer it is the only leaf across that face. Returns false at a physical
// boundary. Periodic faces can legitimately point back to the same cell.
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
    p[axis] = side ? u[axis]+size : u[axis]-1;
    if (!grid.wrapIndex(p[axis],grid.unitCount[axis],axis)) return false;
    neighbor = findLeaf(codes, count, morton::encode(p[0], p[1], p[2]));
    return true;
}

} // namespace octree
