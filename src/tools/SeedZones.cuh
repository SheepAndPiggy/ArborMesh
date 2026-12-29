#pragma once
#include "DeviceArray.hpp"
#include "VolumeMesh.hpp"

#include <span>
#include <stdexcept>

namespace seed_zones {
constexpr unsigned threads=256;

// Labeling has completed. A 2D component may still have intermediate parents.
__device__ inline unsigned root(const unsigned* parent,unsigned i) {
    while (parent[i]!=i) i=parent[i];
    return i;
}

template<class View>
__global__ void mark(View tree,const unsigned* parent,std::uint64_t first,
                     const std::uint64_t* keys,unsigned n,unsigned* counts) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto key=keys ? keys[i] : first;
    unsigned lo=0,hi=tree.count;
    while (lo<hi) {
        const unsigned mid=lo+(hi-lo)/2;
        if (tree.codes[mid]<=key) lo=mid+1;
        else hi=mid;
    }
    if (tree.flags[lo-1]&1u) {
        atomicMax(counts+3,n-i);
        return;
    }
    const auto label=root(parent,lo-1);
    atomicOr(counts+4+label/32,1u<<(label%32));
}

static __global__ void assign(const std::uint8_t* flags,const unsigned* parent,unsigned n,
                              std::uint8_t* zones,unsigned* counts) {
    // Keep the previous valid classification intact on any failed seed.
    if (counts[3]) return;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const bool cut=i<n && (flags[i]&1u);
    const bool open=i<n && !cut;
    bool fluid=false;
    if (open) {
        const auto label=root(parent,i);
        fluid=counts[4+label/32]&(1u<<(label%32));
    }
    if (i<n) zones[i]=cut ? mesh::CUT_ZONE : fluid ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
    const auto a=__popc(__ballot_sync(0xffffffffu,fluid));
    const auto b=__popc(__ballot_sync(0xffffffffu,cut));
    const auto c=__popc(__ballot_sync(0xffffffffu,open && parent[i]==i));
    if (!(threadIdx.x%32)) {
        if (a) atomicAdd(counts,a);
        if (b) atomicAdd(counts+1,b);
        if (c) atomicAdd(counts+2,c);
    }
}

struct Counts {unsigned fluid,cut,components;};

// Reuse inactive refinement scratch for counts and a bit per component root.
inline std::size_t words(std::size_t leaves) { return 4+(leaves+31)/32; }

template<class View>
Counts classify(View tree,const unsigned* labels,std::span<const std::uint64_t> keys,
                unsigned* scratch,gpu::DeviceArray<std::uint8_t>& zones) {
    gpu::DeviceArray<std::uint64_t> batch;
    if (keys.size()>1) batch.upload(keys.data(),keys.size());
    gpu::check(cudaMemset(scratch,0,words(tree.count)*sizeof(unsigned)),"clear seed labels");
    zones.resizeDiscard(tree.count);
    mark<<<(keys.size()-1)/threads+1,threads>>>(tree,labels,keys.front(),batch.data(),keys.size(),scratch);
    gpu::check(cudaGetLastError(),"select fluid components");
    assign<<<(tree.count-1)/threads+1,threads>>>(tree.flags,labels,tree.count,zones.data(),scratch);
    gpu::check(cudaGetLastError(),"classify selected components");
    unsigned host[4];
    gpu::check(cudaMemcpy(host,scratch,sizeof(host),cudaMemcpyDeviceToHost),"read zone counts");
    if (host[3]) throw std::invalid_argument("seed "+std::to_string(keys.size()-host[3]+1)+" lies in a CUT cell");
    return {host[0],host[1],host[2]};
}
} // namespace seed_zones
