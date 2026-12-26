#pragma once
#include "Overset.hpp"
#include "OctreeNeighbors.cuh"
#include "Interface.hpp"
#include "../LocalPartition.cuh"
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace overset::interface {
using octree::OcTreeDeviceView;
using gpu::DeviceArray;

inline std::vector<Face> topFaces(const std::vector<Block>& blocks) {
    std::vector<Face> top;
    unsigned base = 0;
    for (const auto& block : blocks) {
        if (block.volume.types.size() > UINT32_MAX-base) throw std::length_error("too many near-wall cells");
        visit(block,{},[](unsigned){},[](const auto&,Face,Face,int){},
              [&](Face f,bool onTop) {
                  if (onTop) top.push_back({base+f.cell,f.side});
              });
        base += block.volume.types.size();
    }
    return top;
}

__global__ static void invert(const unsigned* leaves, unsigned n, unsigned* compact) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) compact[leaves[i]] = i;
}

// For a coarse/fine transition both retained sides become receivers if
// any of the four fine leaves is missing. Test the coarse face from either side.
__device__ inline bool incomplete(OcTreeDeviceView t, const unsigned* compact, unsigned coarse, int face) {
    unsigned u[3];
    morton::decode(t.codes[coarse],u[0],u[1],u[2]);
    const auto h = octree::cellUnits(t.grid,t.levels[coarse]);
    const int a = face/2;
    for (int q = 0; q < 4; ++q) {
        unsigned p[] = {u[0],u[1],u[2]}, j;
        if (q&1) p[(a+1)%3] += h/2;
        if (q&2) p[(a+2)%3] += h/2;
        if (octree::faceNeighbor(t.grid,t.codes,t.count,p,h,a,face%2,j) && compact[j] == UINT32_MAX)
            return true;
    }
    return false;
}

__global__ static void classify(OcTreeDeviceView t, const unsigned* leaves, unsigned n,
                         const unsigned* compact, const unsigned* neighbors,
                         unsigned char* masks, unsigned* offsets, octree::LocalGraph graph) {
    const unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k >= (graph.count ? graph.count : n) || (graph.count && !k)) return;
    const unsigned leaf = graph.count ? graph.leaves[k] : leaves[k];
    const unsigned i = graph.count ? compact[leaf] : k;
    if (i==UINT32_MAX) return;
    unsigned u[3], mask = 0;
    morton::decode(t.codes[leaf],u[0],u[1],u[2]);
    const auto h = octree::cellUnits(t.grid,t.levels[leaf]);
    constexpr unsigned sides[] = {4,2,1,3,0,5};
    for (unsigned f = 0; f < 6; ++f) {
        unsigned j;
        if (graph.count) {
            const unsigned local=graph.neighbor(k,f);
            if (!local) continue;
            j=graph.leaves[local];
        } else if (neighbors) j = neighbors[std::size_t(f)*t.count+leaf];
        else if (!octree::faceNeighbor(t.grid,t.codes,t.count,u,h,f/2,f%2,j)) continue;
        if (compact[j] == UINT32_MAX ||
            (t.levels[leaf] < t.levels[j] && incomplete(t,compact,leaf,f)) ||
            (t.levels[leaf] > t.levels[j] && incomplete(t,compact,j,f^1))) mask |= 1u << sides[f];
    }
    masks[i] = mask;
    offsets[i] = __popc(mask);
    if (i == 0) offsets[n] = 0;
}

__global__ static void emitFaces(const unsigned char* masks, unsigned n, const unsigned* offsets,
                          const Face* top, unsigned nearCount, Face* faces) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        unsigned offset = offsets[i];
        for (int f = 0; f < 6; ++f) {
            if (masks[i] & (1u<<f)) faces[offset++] = {i,f};
        }
    }
    if (i < nearCount) faces[offsets[n]+i] = {n+top[i].cell,top[i].side};
}

struct Receivers {
    DeviceArray<unsigned> offsets;
    DeviceArray<unsigned char> masks;
    DeviceArray<Face> top, faces;
    unsigned background = 0;

    void build(OcTreeDeviceView t, const unsigned* leaves, unsigned n, const unsigned* neighbors,
               DeviceArray<unsigned>& compact, octree::LocalGraph graph = {}) {
        if (!n || n > UINT32_MAX/6 || top.size() > UINT32_MAX-6*n)
            throw std::length_error("invalid receiver count");
        compact.resizeDiscard(t.count);
        compact.fillBytes(0xff);
        offsets.resizeDiscard(n+1);
        masks.resizeDiscard(n);
        invert<<<(n+127)/128,128>>>(leaves,n,compact.data());
        gpu::check(cudaGetLastError(),"index active OverSet leaves");
        if (graph.count) {
            masks.fillBytes(0);
            offsets.fillBytes(0);
        }
        const unsigned work=graph.count ? graph.count : n;
        classify<<<(work+127)/128,128>>>(t,leaves,n,compact.data(),neighbors,masks.data(),offsets.data(),graph);
        gpu::check(cudaGetLastError(),"classify active receiver faces");
        thrust::exclusive_scan(thrust::device,offsets.data(),offsets.data()+n+1,offsets.data());
        gpu::check(cudaMemcpy(&background,offsets.data()+n,sizeof(unsigned),cudaMemcpyDeviceToHost),
                   "read background receiver count");
        if (!background) throw std::invalid_argument("no background hole faces");
        faces.resizeDiscard(background+top.size());
        const auto count = std::max<std::size_t>(n,top.size());
        emitFaces<<<(count+127)/128,128>>>(masks.data(),n,offsets.data(),top.data(),top.size(),faces.data());
        gpu::check(cudaGetLastError(),"compact OverSet receiver faces");
    }
};
} // namespace overset::interface
