#pragma once
#include "DeviceArray.hpp"
#include <algorithm>
#include <map>

namespace octree::partition {

inline bool peerCapable(int dst,int src,bool forceStaging) {
    if (forceStaging) return false;
    int capable=0;
    gpu::check(cudaDeviceCanAccessPeer(&capable,dst,src),"query CUDA peer access");
    return capable!=0;
}

// Owned by one receiver worker across frames. Its private pool and
// those of its peers never need to be mapped into another GPU's context.
class PeerBuffers {
    static constexpr std::size_t capacity=1u<<20;
    struct Block {
        void* data=nullptr;
        cudaEvent_t done=nullptr;
    };
    std::map<int,Block> blocks_;

    Block& get(int device) {
        auto& b=blocks_[device];
        if (!b.data) gpu::check(cudaMalloc(&b.data,capacity),"allocate peer buffer");
        if (!b.done) gpu::check(cudaEventCreateWithFlags(&b.done,cudaEventDisableTiming),
                                "create peer fence");
        return b;
    }
public:
    PeerBuffers()=default;
    PeerBuffers(const PeerBuffers&)=delete;
    PeerBuffers& operator=(const PeerBuffers&)=delete;
    ~PeerBuffers() {
        if (blocks_.empty()) return;
        int saved;
        const bool restore=cudaGetDevice(&saved)==cudaSuccess;
        for (auto& [device,b]:blocks_) {
            cudaSetDevice(device);
            if (b.done) cudaEventDestroy(b.done);
            if (b.data) cudaFree(b.data);
        }
        if (restore) cudaSetDevice(saved);
    }

    void copy(void* dst,int to,const void* src,int from,std::size_t bytes) {
        using gpu::check;
        auto& rx=get(to);
        try {
            for (std::size_t i=0;i<bytes;i+=capacity) {
                const auto n=std::min(capacity,bytes-i);
                check(cudaSetDevice(from),"select peer sender");
                auto& tx=get(from);
                // Do not overwrite the previous packet before the receiver
                // has read it. An unrecorded event denotes an empty stream.
                check(cudaStreamWaitEvent(nullptr,rx.done),"wait for peer buffer");
                check(cudaMemcpyAsync(tx.data,static_cast<const char*>(src)+i,n,
                                      cudaMemcpyDeviceToDevice),"pack peer data");
                check(cudaEventRecord(tx.done),"record peer packet");
                check(cudaSetDevice(to),"select peer receiver");
                check(cudaStreamWaitEvent(nullptr,tx.done),"wait for peer packet");
                check(cudaMemcpyPeerAsync(rx.data,to,tx.data,from,n,nullptr),"transfer peer packet");
                check(cudaEventRecord(rx.done),"release peer buffer");
                check(cudaMemcpyAsync(static_cast<char*>(dst)+i,rx.data,n,
                                      cudaMemcpyDeviceToDevice),"unpack peer data");
            }
        } catch (...) {
            cudaSetDevice(from);
            cudaStreamSynchronize(nullptr);
            cudaSetDevice(to);
            throw;
        }
    }
};

inline void peerTransfer(void* dst,int to,const void* src,int from,std::size_t bytes,
                         PeerBuffers* buffers) {
    if (buffers) buffers->copy(dst,to,src,from,bytes);
    else gpu::check(cudaMemcpyPeerAsync(dst,to,src,from,bytes,nullptr),"transfer partition data");
}

inline void transfer(void* dst,int to,const void* src,int from,std::size_t bytes,bool peer,
              std::vector<unsigned char>& staging,PeerBuffers* buffers) {
    if (from==to) {
        gpu::check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,nullptr),"retain local leaf range");
    } else if (peer) {
        peerTransfer(dst,to,src,from,bytes,buffers);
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
