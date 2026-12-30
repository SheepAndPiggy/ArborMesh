#pragma once
#include "PartitionOps.hpp"
#include <bit>

namespace octree::partition::closure {

// A split node is aligned to at least eight Morton positions. Order it
// before descendants with the same origin by putting its level in the
// unused low bits. Keep the ordinary wave path at the encoding limit.
OCTREE_HD bool supported(const GridGeometry& g,Level limit) {
    return limit>kBaseLevel && (limit<=8 || limit<g.unitLevel);
}
OCTREE_HD MortonCode tags(Level limit) {return limit<=8 ? 7u : 31u;}

template<class Put>
OCTREE_HD void requireParent(const GridGeometry& g,Region region,MortonCode key,Level child,Put put) {
    if (key!=UINT64_MAX && region.contains(key))
        put((key&~lastDescendant(g,0,child-1)) | (child-1));
}

// Uncoupled IBM has every CUT at the same target level. A coarser
// neighbor of a CUT is therefore uncut, including across an edge.
template<class Put>
OCTREE_HD void seed(OcTreeDeviceView t,Region region,unsigned i,Put put) {
    const auto l=t.levels[i];
    if (l<=kBaseLevel) return;
    const auto code=t.codes[i];
    // If child zero is itself split, ancestry will supply this parent.
    if (!(code&lastDescendant(t.grid,0,l-1))) put(code | (l-1));
    if (!(t.flags[i]&LeafSurface)) return;
    unsigned u[3];
    morton::decode(code,u[0],u[1],u[2]);
    const auto h=cellUnits(t.grid,l);
    for (int a=0;a<3;++a) {
        const auto d=2*a+unsigned((u[a]&h)!=0);
        requireParent(t.grid,region,probe(t.grid,u,h,d),l,put);
        requireParent(t.grid,region,edgeProbe(t.grid,u,h,a),l,put);
    }
}

// A split requires its parent and the neighboring parents across the
// three outward faces. The opposite three faces point at siblings.
// Propagate over the region, including foreign roots, before exchanging.
template<class Put>
OCTREE_HD void ascend(const GridGeometry& g,Region region,Level limit,MortonCode key,Put put) {
    const Level l=key&tags(limit);
    if (l<=kBaseLevel) return;
    const auto code=key&~tags(limit);
    put((code&~lastDescendant(g,0,l-1)) | (l-1));
    unsigned u[3];
    morton::decode(code,u[0],u[1],u[2]);
    const auto h=cellUnits(g,l);
    for (int a=0;a<3;++a) {
        const auto d=2*a+unsigned((u[a]&h)!=0);
        requireParent(g,region,probe(g,u,h,d),l,put);
    }
}

OCTREE_HD unsigned digits(MortonCode x) {
    constexpr MortonCode bits=0x1249249249249249ull;
#ifdef __CUDA_ARCH__
    return __popcll(x&bits)+2*__popcll(x&(bits<<1))+4*__popcll(x&(bits<<2));
#else
    return std::popcount(x&bits)+2*std::popcount(x&(bits<<1))+4*std::popcount(x&(bits<<2));
#endif
}

OCTREE_HD unsigned lowerBound(const MortonCode* keys,unsigned n,MortonCode value) {
    unsigned first=0;
    while (first<n) {
        const auto mid=first+(n-first)/2;
        if (keys[mid]<value) first=mid+1;
        else n=mid;
    }
    return first;
}

struct Output {
    MortonCode* codes;
    Level* levels;
    std::uint8_t* flags;
    OCTREE_HD void set(unsigned i,MortonCode code,Level l,std::uint8_t flag) const {
        codes[i]=code;
        levels[i]=l;
        flags[i]=flag;
    }
};

struct Layout {
    OcTreeDeviceView source;
    Range rank;
    Level limit;
    const MortonCode* roots;
    unsigned rootCount;
    const MortonCode* split;
    unsigned count;

    OCTREE_HD void emitRoot(unsigned r,Output out) const {
        const auto code=roots[r];
        const auto i=lowerBound(split,count,code);
        if (i==count || split[i]!=(code|kBaseLevel)) out.set(r+7*i,code,kBaseLevel,0);
    }

    // Sorted split keys form a preorder. Each earlier split outside the
    // current ancestry adds seven leaves. At each ancestor, the child
    // digit counts preceding siblings. Emit only up to the next split.
    OCTREE_HD void emitRun(unsigned i,Output out) const {
        const auto& g=source.grid;
        const auto key=split[i];
        const Level l=key&tags(limit);
        auto code=key&~tags(limit);
        const auto end=lastDescendant(g,code,kBaseLevel)+1;
        const auto next=i+1<count ? split[i+1]&~tags(limit) : end;
        if (code==next) return;
        const auto base=code&~lastDescendant(g,0,kBaseLevel);
        const auto r=lowerBound(roots,rootCount,base);
        unsigned pos=r+7*(i-(l-1))+digits(code-base);
        Level depth=l+1;
        unsigned original=UINT32_MAX;
        if (depth==limit) {
            const auto j=locate(source,rank,code);
            if (source.levels[j]==limit) original=j;
        }
        while (code<end && code<next) {
            std::uint8_t flag=0;
            if (depth==limit && original!=UINT32_MAX) flag=source.flags[original++]&LeafSurface;
            out.set(pos++,code,depth,flag);
            code+=MortonCode{1}<<(3*(g.unitLevel-depth));
            // A completed family can be followed by unrefined siblings
            // of its parent. Never step into a different root.
            while (depth>kBaseLevel && !(code&lastDescendant(g,0,depth-1))) --depth;
        }
    }
};

struct Requests {
    gpu::DeviceArray<MortonCode> keys,imports;
    std::vector<unsigned> first;
    unsigned rounds=0;
    std::uint64_t visits=0;
    bool ready=false;

    void build(OcTreeDeviceView tree,unsigned roots,Level limit,std::span<const Range> ranks,Region region);
    std::span<const MortonCode> merge(unsigned rank,std::span<MortonCode> received);
};
void emit(Layout layout,Output out);

} // namespace octree::partition::closure
