#pragma once
#include "DeviceArray.hpp"
#include <thrust/execution_policy.h>

namespace gpu::detail {

struct ScratchBuffer {
    DeviceArray<char> bytes;
    bool busy=false;
};
inline thread_local ScratchBuffer* workerScratch=nullptr;

// One reusable buffer on this rank's default stream. Nested requests and
// large sorts keep their own lifetimes so a rare large frame cannot pin them.
struct WorkerScratch {
    using value_type=char;
    cudaMemPool_t pool;
    ScratchBuffer* scratch;
    char* allocate(std::size_t bytes) {
        if (!bytes) return nullptr;
        if (!scratch->busy && bytes<=256*1024) {
            scratch->bytes.resizeDiscard(bytes);
            scratch->busy=true;
            return scratch->bytes.data();
        }
        void* p=nullptr;
        check(cudaMallocFromPoolAsync(&p,bytes,pool,nullptr),"allocate temporary mesh storage");
        return static_cast<char*>(p);
    }
    void deallocate(char* p,std::size_t) noexcept {
        if (p==scratch->bytes.data()) scratch->busy=false;
        else if (p) cudaFreeAsync(p,nullptr);
    }
};

template<class F>
auto withScratch(F f) {
    if (!workerPool || !workerScratch) return f(thrust::device);
    return f(thrust::cuda::par_nosync(WorkerScratch{workerPool,workerScratch}));
}

} // namespace gpu::detail
