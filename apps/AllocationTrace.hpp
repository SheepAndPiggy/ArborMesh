#pragma once
// Test-only linker wrappers. Include in the executable's entry point only.
#include <cuda_runtime_api.h>
#include <mutex>
#include <unordered_map>
namespace {
struct Memory {std::size_t live=0,peak=0,calls=0,poolCalls=0;};
std::mutex lock;
std::unordered_map<int,Memory> usage;
std::unordered_map<void*,std::pair<int,std::size_t>> allocations;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaMallocFromPoolAsync(void**,std::size_t,cudaMemPool_t,cudaStream_t);
extern "C" cudaError_t __real_cudaFreeAsync(void*,cudaStream_t);
static cudaError_t recordAllocation(cudaError_t result,void** p,std::size_t bytes,cudaMemPool_t pool) {
    if (result==cudaSuccess && bytes) {
        int device;
        if (cudaGetDevice(&device)!=cudaSuccess) return result;
        std::lock_guard guard(lock);
        allocations[*p]={device,bytes};
        auto& info=usage[device];
        ++info.calls;
        info.poolCalls+=pool!=nullptr;
        info.live+=bytes;
        info.peak=std::max(info.live,info.peak);
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t bytes) {
    return recordAllocation(__real_cudaMalloc(p,bytes),p,bytes,nullptr);
}
extern "C" cudaError_t __wrap_cudaMallocFromPoolAsync(void** p,std::size_t bytes,cudaMemPool_t pool,cudaStream_t stream) {
    return recordAllocation(__real_cudaMallocFromPoolAsync(p,bytes,pool,stream),p,bytes,pool);
}
static cudaError_t recordFree(void* p,cudaStream_t stream,bool async) {
    // cudaFree can wait for pending work. Do not block allocations on
    // another GPU while this device is synchronizing.
    decltype(allocations)::node_type allocation;
    if (p) {
        std::lock_guard guard(lock);
        allocation=allocations.extract(p);
    }
    const auto result=async ? __real_cudaFreeAsync(p,stream) : __real_cudaFree(p);
    if (allocation) {
        std::lock_guard guard(lock);
        const auto [device,bytes]=allocation.mapped();
        if (result==cudaSuccess) usage[device].live-=bytes;
        else allocations.insert(std::move(allocation));
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {return recordFree(p,nullptr,false);}
extern "C" cudaError_t __wrap_cudaFreeAsync(void* p,cudaStream_t stream) {return recordFree(p,stream,true);}
