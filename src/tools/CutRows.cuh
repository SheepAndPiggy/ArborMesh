#pragma once
#include "DeviceArray.hpp"

#include <cub/device/device_scan.cuh>
#include <cstdint>
#include <stdexcept>

// Shared two-pass CSR assembly for closed contacts with a 2D or 3D IBM surface.
namespace cut_rows {
constexpr unsigned threads=128;

template<int capacity,class Overlaps,class Visit>
__device__ unsigned traverse(int n,const int* left,const int* right,Overlaps overlaps,Visit visit) {
    int stack[capacity],depth=0,node=0;
    const int base=n-1;
    unsigned count=0;
    for (unsigned steps=0;steps<2u*unsigned(n)-1;++steps) {
        if (overlaps(node)) {
            if (node<base) {
                if (depth==capacity) break;
                stack[depth++]=right[node];
                node=left[node];
                continue;
            }
            if (visit(node-base,count)) ++count;
        }
        if (!depth) return count;
        node=stack[--depth];
    }
    // Restart the row if a borrowed tree is deeper than the stack.
    count=0;
    for (int i=0;i<n;++i) if (overlaps(base+i) && visit(i,count)) ++count;
    return count;
}

template<bool emit,class Tree,class Visitor,class Face>
__global__ void enumerate(Tree t,Visitor visitor,std::uint64_t* starts,Face* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    if (!(t.flags[i]&1u)) {
        if constexpr (!emit) starts[i]=0;
        return;
    }
    const auto box=cellBox(t.grid,t.codes[i],t.levels[i]);
    auto* status=reinterpret_cast<unsigned long long*>(starts+t.count+1);
    const unsigned n=visitor.template contacts<emit>(box,i,emit ? out+starts[i] : nullptr,status);
    if constexpr (!emit) {
        starts[i]=n;
        if (!n) atomicOr(status,1ull);
    }
}

template<class Tree,class Visitor,class Face>
void build(Tree t,Visitor visitor,gpu::DeviceArray<std::uint64_t>& offsets,
           gpu::DeviceArray<Face>& faces,gpu::DeviceArray<std::byte>& scratch,cudaStream_t stream) {
    offsets.resizeDiscard(t.count+2ull);
    auto* starts=offsets.data();
    const auto blocks=(t.count-1)/threads+1;
    gpu::check(cudaMemsetAsync(starts+t.count,0,2*sizeof(*starts),stream),"clear CUT row status");
    enumerate<false><<<blocks,threads,0,stream>>>(t,visitor,starts,static_cast<Face*>(nullptr));
    gpu::check(cudaGetLastError(),"count CUT contacts");
    std::size_t bytes=0;
    const auto n=t.count+1ull;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,starts,starts,n,stream),"size CUT scan");
    scratch.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch.data(),bytes,starts,starts,n,stream),"scan CUT counts");
    std::uint64_t status[2];
    gpu::check(cudaMemcpyAsync(status,starts+t.count,sizeof(status),cudaMemcpyDeviceToHost,stream),
               "read CUT row status");
    gpu::check(cudaStreamSynchronize(stream),"finish CUT count");
    if (status[1]&2) throw std::invalid_argument("invalid CUT input face or body mapping");
    if (status[1]&1) throw std::invalid_argument("a marked CUT leaf has no contact with the supplied wall");
    if (status[0]>SIZE_MAX/sizeof(Face)) throw std::length_error("too many CUT contacts");
    faces.resizeDiscard(status[0]);
    if (status[0]) {
        enumerate<true><<<blocks,threads,0,stream>>>(t,visitor,starts,faces.data());
        gpu::check(cudaGetLastError(),"emit CUT contacts");
    }
}
} // namespace cut_rows
