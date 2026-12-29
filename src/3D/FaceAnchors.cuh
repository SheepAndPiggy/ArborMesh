#pragma once
#include "OctreeNeighbors.cuh"

namespace octree {

// Six independent predecessors in the same sorted array. Advance one
// bisection step on every axis before issuing the next dependent loads.
// Physical ends get UINT32_MAX, periodic self-pairs keep their leaf ID.
__device__ __forceinline__ void faceAnchors(OcTreeDeviceView t,unsigned i,unsigned (&ids)[6]) {
    const auto code=t.codes[i];
    const auto h=cellUnits(t.grid,t.levels[i]);
    unsigned u[3];
    morton::decode(code,u[0],u[1],u[2]);
    MortonCode keys[6];
    #pragma unroll
    for (int d=0;d<6;++d) {
        const int a=d/2;
        unsigned x=d%2 ? u[a]+h : u[a]-1;
        const auto mask=morton::spreadBits(morton::kAxisMask)<<a;
        keys[d]=t.grid.wrapIndex(x,t.grid.unitCount[a],a)
            ? (code&~mask)|(morton::spreadBits(x)<<a) : UINT64_MAX;
        ids[d]=0;
    }
    // lo is always feasible. For an odd length the lower interval keeps
    // one extra sentinel candidate, which will fail the same comparison.
    for (unsigned len=t.count;len>1;len-=len/2) {
        #pragma unroll
        for (int d=0;d<6;++d) {
            const auto mid=ids[d]+len/2;
            if (t.codes[mid]<=keys[d]) ids[d]=mid;
        }
    }
    #pragma unroll
    for (int d=0;d<6;++d)
        if (keys[d]==UINT64_MAX) ids[d]=UINT32_MAX;
}
} // namespace octree
