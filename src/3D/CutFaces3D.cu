#include "CutFaces3D.hpp"

#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace mesh3d {
namespace {
using namespace surface;
constexpr unsigned threads=128;

template<bool emit>
__device__ unsigned contacts(const BoxD& box,TriangleView3D wall,unsigned leaf,CutFace3D* out,
                             unsigned long long* status) {
    const auto& bvh=wall.bvh;
    const auto query=toBoxF(box);
    const int base=bvh.triangleCount-1;
    unsigned count=0;
    auto visit=[&](int node) {
        const unsigned t=node-base;
        if (!overlap_detail::leafHit(bvh.triangles[t],box)) return;
        const unsigned id=wall.inputIds ? wall.inputIds[t] : t;
        if constexpr (emit) {
            out[count]={leaf,t,id,wall.bodyIds ? wall.bodyIds[id] : 0};
        } else if (id>=unsigned(bvh.triangleCount) || (wall.bodyIds && wall.bodyIds[id]>=wall.bodyCount)) {
            atomicOr(status,2ull);
        }
        ++count;
    };
    int stack[kLbvhStackSize],depth=0,node=0;
    for (unsigned visits=0;visits<2u*unsigned(bvh.triangleCount)-1;++visits) {
        if (overlaps(bvh.boxes[node],query)) {
            if (node<base) {
                if (depth==kLbvhStackSize) break;
                stack[depth++]=bvh.right[node];
                node=bvh.left[node];
                continue;
            }
            visit(node);
        }
        if (!depth) return count;
        node=stack[--depth];
    }
    // An unusually deep borrowed tree can exceed the local stack. Restart
    // this leaf's row, overwriting any partial entries rather than duplicating them.
    count=0;
    for (int j=0;j<bvh.triangleCount;++j)
        if (overlaps(bvh.boxes[base+j],query)) visit(base+j);
    return count;
}

template<bool emit>
__global__ void enumerate(octree::OcTreeDeviceView t,TriangleView3D wall,
                          std::uint64_t* starts,CutFace3D* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    if (!(t.flags[i]&octree::LeafSurface)) {
        if constexpr (!emit) starts[i]=0;
        return;
    }
    const auto box=octree::cellBox(t.grid,t.codes[i],t.levels[i]);
    auto* status=reinterpret_cast<unsigned long long*>(starts+t.count+1);
    const unsigned n=contacts<emit>(box,wall,i,emit ? out+starts[i] : nullptr,status);
    if constexpr (!emit) {
        starts[i]=n;
        if (!n) atomicOr(status,1ull);
    }
}
} // namespace

CutFaceView3D CutFaces3D::build(octree::OcTreeDeviceView t,surface::TriangleView3D wall,
                                cudaStream_t stream) {
    leaves_=0;
    const auto& b=wall.bvh;
    if (t.grid.overset || !t.count || !t.codes || !t.levels || !t.flags ||
        b.triangleCount<1 || !b.boxes || !b.triangles || (b.triangleCount>1 && (!b.left || !b.right)) ||
        !wall.bodyCount || (wall.bodyCount>1 && !wall.bodyIds))
        throw std::invalid_argument("CUT faces require a complete IBM background and matching surface");
    offsets_.resizeDiscard(t.count+2ull);
    auto* starts=offsets_.data();
    const auto blocks=(t.count-1)/threads+1;
    gpu::check(cudaMemsetAsync(starts+t.count,0,2*sizeof(*starts),stream),"clear CUT row status");
    enumerate<false><<<blocks,threads,0,stream>>>(t,wall,starts,nullptr);
    gpu::check(cudaGetLastError(),"count CUT contacts");
    std::size_t bytes=0;
    const auto n=t.count+1ull;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,starts,starts,n,stream),"size CUT scan");
    scratch_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,starts,starts,n,stream),"scan CUT counts");
    std::uint64_t status[2];
    gpu::check(cudaMemcpyAsync(status,starts+t.count,sizeof(status),cudaMemcpyDeviceToHost,stream),
               "read CUT row status");
    gpu::check(cudaStreamSynchronize(stream),"finish CUT count");
    if (status[1]&2) throw std::invalid_argument("invalid CUT input face or body mapping");
    if (status[1]&1) throw std::invalid_argument("a marked CUT leaf has no contact with the supplied wall");
    if (status[0]>SIZE_MAX/sizeof(CutFace3D)) throw std::length_error("too many CUT contacts");
    faces_.resizeDiscard(status[0]);
    if (status[0]) {
        enumerate<true><<<blocks,threads,0,stream>>>(t,wall,starts,faces_.data());
        gpu::check(cudaGetLastError(),"emit CUT contacts");
    }
    leaves_=t.count;
    return view();
}
} // namespace mesh3d
