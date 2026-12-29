#pragma once
#include "DeviceArray.hpp"
#include <algorithm>

namespace octree::partition {

inline bool peerCapable(int dst,int src,bool forceStaging) {
    if (forceStaging) return false;
    int capable=0;
    gpu::check(cudaDeviceCanAccessPeer(&capable,dst,src),"query CUDA peer access");
    return capable!=0;
}

inline void transfer(void* dst,int to,const void* src,int from,std::size_t bytes,bool peer,
              std::vector<unsigned char>& staging) {
    if (from==to) {
        gpu::check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,nullptr),"retain local leaf range");
    } else if (peer) {
        gpu::check(cudaMemcpyPeerAsync(dst,to,src,from,bytes,nullptr),"migrate leaf range");
    } else {
        // Bound host space even when a whole root subtree migrates.
        if (staging.empty()) staging.resize(1u<<20);
        for (std::size_t i=0;i<bytes;i+=staging.size()) {
            const auto n=std::min(staging.size(),bytes-i);
            gpu::check(cudaSetDevice(from),"select migration source");
            gpu::check(cudaMemcpy(staging.data(),static_cast<const char*>(src)+i,n,cudaMemcpyDeviceToHost),
                  "stage leaf range");
            gpu::check(cudaSetDevice(to),"select migration destination");
            gpu::check(cudaMemcpy(static_cast<char*>(dst)+i,staging.data(),n,cudaMemcpyHostToDevice),
                  "upload leaf range");
        }
    }
}

} // namespace octree::partition
