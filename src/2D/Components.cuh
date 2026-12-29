#pragma once
#include <cuda/atomic>

namespace mesh2d::components {
__device__ inline unsigned root(unsigned* parents, unsigned i) {
    for (;;) {
        const auto next = cuda::atomic_ref<unsigned,cuda::thread_scope_device>(parents[i]).load(cuda::memory_order_relaxed);
        if (i == next) return i;
        const auto grand = cuda::atomic_ref<unsigned,cuda::thread_scope_device>(parents[next]).load(cuda::memory_order_relaxed);
        if (grand == next) return next;
        atomicMin(parents+i,grand);
        i = grand;
    }
}

// Hook a root under a lower index. If another edge won that root,
// retry this edge immediately rather than relaunching the whole grid.
__device__ inline void unite(unsigned* parents,unsigned i,unsigned j) {
    for (;;) {
        const auto a=root(parents,i),b=root(parents,j);
        if (a==b) return;
        const auto hi=max(a,b);
        if (atomicCAS(parents+hi,hi,min(a,b))==hi) return;
    }
}
} // namespace mesh2d::components
