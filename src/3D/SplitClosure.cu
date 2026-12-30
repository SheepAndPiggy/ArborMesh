#include "SplitClosure.hpp"
#include "WorkerScratch.cuh"
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/merge.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <algorithm>

namespace octree::partition::closure {
namespace {
constexpr unsigned threads=256;
unsigned blocks(unsigned n) {return (n-1)/threads+1;}

struct Count {unsigned size,overflow;};

// Each distinct split is expanded once on the device that discovered it.
// A full table or a long probe restarts the pass before any tree is changed.
struct Insert {
    unsigned long long* slots;
    MortonCode* queue;
    Count* count;
    unsigned mask,capacity;

    OCTREE_HD void operator()([[maybe_unused]] MortonCode key) const {
#ifdef __CUDA_ARCH__
        auto x=key;
        x^=x>>33;
        x*=0xff51afd7ed558ccdull;
        x^=x>>33;
        unsigned i=unsigned(x)&mask;
        for (unsigned tries=0;tries<128;++tries,i=(i+1)&mask) {
            const auto old=atomicCAS(slots+i,0ull,static_cast<unsigned long long>(key));
            if (old==key) return;
            if (!old) {
                const auto pos=atomicAdd(&count->size,1u);
                if (pos<capacity) queue[pos]=key;
                else atomicExch(&count->overflow,1u);
                return;
            }
        }
        atomicExch(&count->overflow,1u);
#endif
    }
};

__global__ void initial(OcTreeDeviceView t,Region region,Insert put) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<t.count) seed(t,region,i,put);
}

__global__ void expand(GridGeometry grid,Region region,Level limit,unsigned begin,unsigned n,Insert put) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) ascend(grid,region,limit,put.queue[begin+i],put);
}

struct Present {
    const MortonCode* keys;
    unsigned count;
    __device__ bool operator()(MortonCode x) const {
        const auto i=lowerBound(keys,count,x);
        return i<count && keys[i]==x;
    }
};

__global__ void scatter(Layout layout,Output out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<layout.rootCount) layout.emitRoot(i,out);
    if (i<layout.count) layout.emitRun(i,out);
}
} // namespace

void Requests::build(OcTreeDeviceView tree,unsigned roots,Level limit,std::span<const Range> ranks,Region region) {
    first.assign(ranks.size()+1,0);
    if (tree.count==roots) {
        ready=true;
        return;
    }
    const auto approximate=(tree.count-roots)/7;
    gpu::DeviceArray<unsigned long long> slots;
    gpu::DeviceArray<Count> progress(1);
    for (std::size_t n=256;n<=(1u<<30);n*=2) {
        if (n<5ull*approximate) continue;
        const unsigned capacity=n*3/4;
        if (n>=(1u<<20)) {
            std::size_t avail,total;
            gpu::check(cudaMemGetInfo(&avail,&total),"query split workspace");
            if ((n+capacity)*sizeof(MortonCode)>avail) break;
        }
        slots.resizeDiscard(n);
        slots.fillBytes(0);
        keys.resizeDiscard(capacity);
        progress.fillBytes(0);
        Insert put{slots.data(),keys.data(),progress.data(),unsigned(n-1),capacity};
        initial<<<blocks(tree.count),threads>>>(tree,region,put);
        gpu::check(cudaGetLastError(),"mark primary split nodes");
        visits+=tree.count;
        unsigned begin=0;
        Count end{};
        for (;;) {
            gpu::check(cudaMemcpy(&end,progress.data(),sizeof(end),cudaMemcpyDeviceToHost),"read split queue");
            if (end.overflow || begin==end.size) break;
            const auto added=end.size-begin;
            expand<<<blocks(added),threads>>>(tree.grid,region,limit,begin,added,put);
            gpu::check(cudaGetLastError(),"propagate split requirements");
            visits+=added;
            ++rounds;
            begin=end.size;
        }
        if (end.overflow) continue;
        slots.reset();
        keys.resizeDiscard(end.size);
        if (!end.size) throw std::logic_error("missing primary split nodes");
        gpu::detail::withScratch([&](auto exec) {thrust::sort(exec,keys.data(),keys.data()+end.size);});
        first.back()=end.size;
        if (ranks.size()>1) {
            std::vector<MortonCode> start;
            for (auto range:ranks.subspan(1)) start.push_back(range.first);
            gpu::DeviceArray<MortonCode> cuts;
            cuts.upload(start);
            gpu::DeviceArray<unsigned> offsets(start.size());
            thrust::lower_bound(thrust::device,keys.data(),keys.data()+end.size,
                                cuts.data(),cuts.data()+start.size(),offsets.data());
            gpu::check(cudaMemcpy(first.data()+1,offsets.data(),start.size()*sizeof(unsigned),
                                  cudaMemcpyDeviceToHost),"read split destinations");
        }
        ready=true;
        return;
    }
}

std::span<const MortonCode> Requests::merge(unsigned rank,std::span<MortonCode> received) {
    const unsigned n=first[rank+1]-first[rank];
    const auto* local=n ? keys.data()+first[rank] : nullptr;
    if (received.empty()) return {local,n};
    auto* incoming=received.data();
    auto* end=incoming+received.size();
    if (n) end=gpu::detail::withScratch([&](auto exec) {
        return thrust::remove_if(exec,incoming,end,Present{local,n});
    });
    if (end==incoming) return {local,n};
    end=gpu::detail::withScratch([&](auto exec) {
        thrust::sort(exec,incoming,end);
        return thrust::unique(exec,incoming,end);
    });
    const auto added=std::size_t(end-incoming);
    if (!n) return {incoming,added};
    gpu::DeviceArray<MortonCode> combined(n+added);
    gpu::detail::withScratch([&](auto exec) {thrust::merge(exec,local,local+n,incoming,end,combined.data());});
    keys.swap(combined);
    return {keys.data(),keys.size()};
}

void emit(Layout layout,Output out) {
    scatter<<<blocks(std::max(layout.rootCount,layout.count)),threads>>>(layout,out);
    gpu::check(cudaGetLastError(),"emit balanced leaves");
}
} // namespace octree::partition::closure
