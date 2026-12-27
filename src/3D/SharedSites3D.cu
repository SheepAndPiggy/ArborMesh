#include "SharedSites3D.hpp"

#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <algorithm>
#include <stdexcept>

namespace surface {
namespace {
using mesh::Vec3d;
constexpr unsigned threads=256;

__device__ unsigned mix(double x,unsigned seed) {
    // Equal finite doubles have a unique representation except signed zero.
    auto bits=x==0. ? 0ull : static_cast<unsigned long long>(__double_as_longlong(x));
    bits^=bits>>30;
    bits*=0xbf58476d1ce4e5b9ull;
    bits^=bits>>27;
    return (seed^unsigned(bits))*0x9e3779b9u;
}

__global__ void groupSites(const Vec3d* points,unsigned n,unsigned* table,unsigned capacity,unsigned* slots) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto p=points[i];
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
        slots[i]=UINT32_MAX; // preserve separate invalid slots as query misses
        return;
    }
    unsigned slot=__umulhi(mix(p.z,mix(p.y,mix(p.x,0))),capacity);
    // Each slot, once claimed, refers only to one coordinate. The layout
    // of the table may vary. The smallest input index is deterministic.
    for (;;) {
        const auto other=atomicCAS(table+slot,UINT32_MAX,i);
        if (other==UINT32_MAX) break;
        const auto q=points[other];
        if (p.x==q.x && p.y==q.y && p.z==q.z) {
            if (i<other) atomicMin(table+slot,i);
            break;
        }
        if (++slot==capacity) slot=0;
    }
    slots[i]=slot;
}

__global__ void representatives(const unsigned* table,unsigned* slots,unsigned n,unsigned* prefix) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const unsigned first=slots[i]==UINT32_MAX ? i : table[slots[i]];
    slots[i]=first;
    prefix[i]=unsigned(i==first);
    if (!i) prefix[n]=0;
}

__global__ void compact(const Vec3d* source,unsigned n,const unsigned* prefix,unsigned* slots,
                        Vec3d* points,int* hints) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const unsigned first=slots[i],id=prefix[first];
    slots[i]=id;
    if (i==first) {
        points[id]=source[i];
        hints[id]=-1;
    }
}
} // namespace

void SharedSites3D::reset(std::span<const Vec3d> slots) {
    if (slots.empty()) {
        points_.reset(); indices_.reset(); samples_.reset(); hints_.reset();
        return;
    }
    if (!slots.data() || slots.size()>=UINT32_MAX) throw std::invalid_argument("invalid shared site array");
    const unsigned n=slots.size(),blocks=(n-1)/threads+1;
    const auto capacity=std::min<std::size_t>(UINT32_MAX,slots.size()+(slots.size()+1)/2);
    gpu::DeviceArray<unsigned> table(capacity),prefix(slots.size()+1),indices(n);
    table.fillBytes(0xff);
    groupSites<<<blocks,threads>>>(slots.data(),n,table.data(),capacity,indices.data());
    gpu::check(cudaGetLastError(),"group coincident samples");
    representatives<<<blocks,threads>>>(table.data(),indices.data(),n,prefix.data());
    gpu::check(cudaGetLastError(),"mark first sample slots");
    thrust::exclusive_scan(thrust::device,prefix.data(),prefix.data()+prefix.size(),prefix.data());
    unsigned count;
    gpu::check(cudaMemcpy(&count,prefix.data()+n,sizeof(count),cudaMemcpyDeviceToHost),"count distinct sites");
    gpu::DeviceArray<Vec3d> points(count);
    gpu::DeviceArray<int> hints(count);
    compact<<<blocks,threads>>>(slots.data(),n,prefix.data(),indices.data(),points.data(),hints.data());
    gpu::check(cudaGetLastError(),"index shared coordinates");
    // Make the index ready for nonblocking consumer streams too. Scratch
    // buffers are released before the (larger) result array is allocated.
    gpu::check(cudaStreamSynchronize(nullptr),"finish shared coordinates");
    prefix.reset();
    table.reset();
    samples_.resizeDiscard(count);
    points_.swap(points);
    indices_.swap(indices);
    hints_.swap(hints);
}

std::span<const SurfaceSample3D> SharedSites3D::query(TriangleView3D wall,QueryOptions3D options,
                                                      cudaStream_t stream) {
    querySurface(wall,points(),{samples_.data(),samples_.size()},options,{hints_.data(),hints_.size()},stream);
    return {samples_.data(),samples_.size()};
}
} // namespace surface
