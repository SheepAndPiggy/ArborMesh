#pragma once
#include "DeviceArray.hpp"
#include <algorithm>
#include <map>
#include <span>

namespace octree::partition {

inline bool peerCapable(int dst,int src,bool forceStaging) {
    if (forceStaging) return false;
    int capable=0;
    gpu::check(cudaDeviceCanAccessPeer(&capable,dst,src),"query CUDA peer access");
    return capable!=0;
}

// VMM is optional. Only this send buffer is exposed to other selected
// devices. No change to global peer access or process-default pools.
void* mapOutbound(int owner,std::span<const int> devices,std::size_t capacity,std::size_t& reserved);
void unmapOutbound(void* address,std::size_t bytes) noexcept;

struct PostedPacket {
    const void* address=nullptr;
    bool mapped=false;
    explicit operator bool() const {return address!=nullptr;}

    void receive(void* dst,int to,int from,std::size_t bytes) const {
        if (mapped)
            gpu::check(cudaMemcpyAsync(dst,address,bytes,cudaMemcpyDeviceToDevice),"read mapped peer packet");
        else gpu::check(cudaMemcpyPeerAsync(dst,to,address,from,bytes,nullptr),"receive prepared peer packet");
    }
};

// Owned by one receiver worker across frames. Its private pool and
// those of its peers never need to be mapped into another GPU's context.
class PeerBuffers {
    static constexpr std::size_t capacity=1u<<20;
    struct Block {
        void* data=nullptr;
        void* outbound=nullptr;
        std::size_t reserved=0;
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
            if (b.reserved) unmapOutbound(b.outbound,b.reserved);
            else if (b.outbound) cudaFree(b.outbound);
        }
        if (restore) cudaSetDevice(saved);
    }

    // One arena per sender. A completed producer phase makes every
    // returned span visible until the receiver phase has joined.
    PostedPacket post(int device,const void* source,std::size_t bytes,std::size_t& used,
                      std::span<const int> devices) {
        if (!bytes || used>=capacity || bytes>capacity-used) return {};
        auto& b=blocks_[device];
        if (!b.outbound) {
            b.outbound=mapOutbound(device,devices,capacity,b.reserved);
            if (!b.outbound) gpu::check(cudaMalloc(&b.outbound,capacity),"allocate outbound peer buffer");
        }
        auto* dst=static_cast<unsigned char*>(b.outbound)+used;
        gpu::check(cudaMemcpyAsync(dst,source,bytes,cudaMemcpyDeviceToDevice),"prepare peer packet");
        used+=bytes;
        return {dst,b.reserved!=0};
    }

    std::size_t mappedBytes() const {
        std::size_t result=0;
        for (const auto& [id,b]:blocks_) result+=b.reserved;
        return result;
    }

    void* receiveBuffer(int device,std::size_t bytes) {
        return bytes && bytes<=capacity ? get(device).data : nullptr;
    }

    void copy(void* dst,int to,const void* src,int from,std::size_t bytes,PostedPacket posted={}) {
        using gpu::check;
        auto& rx=get(to);
        if (posted) {
            if (bytes>capacity) throw std::logic_error("peer packet exceeds prepared buffer");
            posted.receive(rx.data,to,from,bytes);
            check(cudaMemcpyAsync(dst,rx.data,bytes,cudaMemcpyDeviceToDevice),"unpack prepared peer packet");
            return;
        }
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
                         PeerBuffers* buffers,PostedPacket posted={}) {
    if (buffers) buffers->copy(dst,to,src,from,bytes,posted);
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
