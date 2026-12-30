#pragma once
#include "PartitionOps.hpp"
#include <bit>

namespace octree::partition::family {

// Every rank owns complete roots. For a split parent the first leaf
// under child 1 starts at a unique nonzero key: the lowest set bit
// determines the child depth. This remains true if child 1 is refined.
struct Child {
    unsigned shift,octant;
    MortonCode base;

    OCTREE_HD Child(MortonCode key,unsigned bits):shift(bits),octant((key>>bits)&7),
        base(key&~(MortonCode{7}<<bits)) {}

    OCTREE_HD unsigned first(OcTreeDeviceView t,unsigned i,unsigned q) const {
        const auto key=base|(MortonCode{q}<<shift);
        const auto estimate=i-octant+q;
        if (estimate<t.count && t.codes[estimate]==key) return estimate;
        // Subdivided siblings between the two octants break the stride.
        unsigned lo=q>octant ? i+1 : 0,hi=q>octant ? t.count : i;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            if (t.codes[mid]<key) lo=mid+1;
            else hi=mid;
        }
        return lo;
    }
};

// Direct uncut children of one parent form an induced subgraph of
// the cube. Expand one face at a time, never across a corner or edge.
OCTREE_HD unsigned leader(unsigned mask,unsigned q) {
    unsigned reached=1u<<q;
    while (!(reached&1)) {
        const auto neighbors=((reached&0x55)<<1)|((reached&0xaa)>>1)|
                             ((reached&0x33)<<2)|((reached&0xcc)>>2)|
                             ((reached&0x0f)<<4)|((reached&0xf0)>>4);
        const auto next=reached|(neighbors&mask);
        if (next==reached) break;
        reached=next;
    }
#ifdef __CUDA_ARCH__
    return __ffs(reached)-1;
#else
    return std::countr_zero(reached);
#endif
}

// The inward face on each axis either meets a sibling (already
// contracted) or finer cells, which contribute their own outward faces.
// Roots have no siblings. Use their negative faces for equal-level pairs.
OCTREE_HD unsigned contact(OcTreeDeviceView t,Range range,unsigned i,const unsigned u[3],
                           unsigned h,Level level,unsigned axis) {
    const auto d=2*axis+unsigned(level>kBaseLevel && (u[axis]&h));
    const auto j=locate(t,range,probe(t.grid,u,h,d));
    if (j==UINT32_MAX || t.levels[j]>level || (t.flags[j]&LeafSurface)) return i;
    if (level>kBaseLevel && t.levels[j]==level && j>i) return i;
    return j;
}

// The first count labels are the initial forest, followed by one word
// for convergence. The three rows use local leaf indices, including self.
void connect(OcTreeDeviceView t,const unsigned* contacts,unsigned* labels);

} // namespace octree::partition::family
