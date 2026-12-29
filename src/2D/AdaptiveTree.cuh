#pragma once
#include "AdaptiveMotion2D.hpp"

namespace mesh2d::motion {
using namespace quadtree;
constexpr unsigned cut = 1, split = 2;
constexpr unsigned overflow = 33;

// The leading bit encodes the level. A slot is published once per step;
// flags and descendant counts are consumed only after the level barrier.
struct Requirements {
    GridGeometry grid;
    unsigned capacity;
    unsigned long long* keys;
    unsigned *bits, *descendants, *queue, *counts;

    __device__ MortonCode marker(unsigned level) const {
        return 1ull << (2*(31 + level - grid.unitLevel));
    }
    __device__ unsigned hash(MortonCode key) const {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ull;
        key ^= key >> 27;
        return static_cast<unsigned>(key) & (capacity-1);
    }
    __device__ void add(unsigned k, unsigned x, unsigned y, unsigned flags, unsigned sub=0) {
        const auto h=cellUnits(grid,k);
        if (!grid.wrap(x,grid.unitCount[0]/h,0) || !grid.wrap(y,grid.unitCount[1]/h,1)) return;
        const auto key=marker(k)|encode(x,y);
        unsigned slot=hash(key);
        for (unsigned attempt=0;attempt<128;++attempt) {
            const auto old=atomicCAS(keys+slot,0ull,key);
            if (!old || old==key) {
                if (!old) queue[(k&1)*capacity+atomicAdd(counts+k,1u)]=slot;
                atomicOr(bits+slot,flags);
                if (sub) atomicAdd(descendants+slot,sub);
                return;
            }
            slot=(slot+1)&(capacity-1);
        }
        atomicExch(counts+overflow,1u);
    }
    __device__ unsigned find(MortonCode code,unsigned k) const {
        const auto key=marker(k)|(code>>(2*(grid.unitLevel-k)));
        unsigned slot=hash(key);
        for (unsigned i=0;i<128;++i) {
            if (keys[slot]==key) return slot;
            if (!keys[slot]) break;
            slot=(slot+1)&(capacity-1);
        }
        return capacity;
    }
    __device__ unsigned children(MortonCode code,unsigned k) const {
        const auto slot=find(code,k);
        return slot<capacity && (bits[slot]&split) ? 1+descendants[slot] : 0;
    }
};

// Every split requires its own parent and the two parents across external
// faces. A CUT additionally requests the corner and, for two layers, the
// opposite face parents. Only the spatial parent inherits subtree size.
__global__ void propagate(Requirements r,unsigned k,bool secondRing) {
    for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<r.counts[k];i+=blockDim.x*gridDim.x) {
        const auto slot=r.queue[(k&1)*r.capacity+i];
        unsigned x,y;
        decode(r.keys[slot]^r.marker(k),x,y);
        const unsigned px=x/2,py=y/2;
        const int sx=(x&1) ? 1 : -1, sy=(y&1) ? 1 : -1;
        const auto flags=r.bits[slot];
        r.add(k-1,px,py,split|(flags&cut),(flags&split) ? 1+r.descendants[slot] : 0);
        r.add(k-1,px+sx,py,split);
        r.add(k-1,px,py+sy,split);
        if (flags&cut) {
            r.add(k-1,px+sx,py+sy,split);
            if (secondRing) {
                r.add(k-1,px-sx,py,split);
                r.add(k-1,px,py-sy,split);
            }
        }
    }
}

// Return zero for siblings removed by a merge. Only the first descendant
// at the surviving ancestor's minimum corner may emit that ancestor.
__device__ unsigned survivor(Requirements r,MortonCode code,unsigned k) {
    while (k>1 && !r.children(code,k-1)) {
        if (code & (3ull<<(2*(r.grid.unitLevel-k)))) return 0;
        --k;
    }
    return k;
}
__global__ void sizes(Requirements r, DeviceView old, std::uint64_t* counts, MortonCode seed, unsigned level) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=old.count) return;
    const auto code=old.codes[i];
    const unsigned k=old.levels[i];
    counts[i]=survivor(r,code,k) ? 1+3ull*r.children(code,k) : 0;
    // All CUT leaves are at the finest requested level. Carry seed and
    // hash errors in the existing count readback, before modifying the tree.
    if (!i) {
        const unsigned slot=r.find(seed,level);
        if (r.counts[overflow]) counts[i]|=1ull<<63;
        else if (slot<r.capacity && (r.bits[slot]&cut)) counts[i]|=1ull<<62;
    }
}

// Each old leaf owns a contiguous output range. Locate each new leaf by
// rank within that range, so even large jumps need no serial subtree walk.
__global__ void scatter(Requirements r,DeviceView old,const std::uint64_t* offsets,
                        unsigned n,MortonCode* out,Level* levels,std::uint8_t* flags) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned lo=0,hi=old.count;
    while (lo<hi) {
        const unsigned mid=lo+(hi-lo)/2;
        if (offsets[mid]<=i) lo=mid+1;
        else hi=mid;
    }
    const unsigned j=lo-1;
    auto code=old.codes[j];
    unsigned k=old.levels[j], rank=i-offsets[j];
    if (offsets[j+1]-offsets[j]==1) k=survivor(r,code,k);
    else while (r.children(code,k)) {
        ++k;
        const unsigned shift=2*(r.grid.unitLevel-k);
        for (unsigned c=0;c<4;++c) {
            const auto child=code|(MortonCode{c}<<shift);
            const auto size=1+3*r.children(child,k);
            if (rank<size) { code=child; break; }
            rank-=size;
        }
    }
    const auto slot=r.find(code,k);
    out[i]=code;
    levels[i]=k;
    flags[i]=slot<r.capacity && (r.bits[slot]&cut);
}
}
