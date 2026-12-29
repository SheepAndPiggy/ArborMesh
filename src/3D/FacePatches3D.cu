#include "FacePatches3D.hpp"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>

namespace mesh3d {
namespace {
using namespace octree;
constexpr unsigned threads=256;
using Rank=unsigned long long;

// Two bits per face: 0 emitted by the other side, 1 whole, 2 fan, 3 domain.
// Only the emitting thread reads its temporary anchors. Non-owner slots
// remain untouched until their unique reverse index is written.
__global__ void countFaces(OcTreeDeviceView tree,unsigned* first,std::uint16_t* plans,Rank* offsets) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned count=0,plan=0;
    if (i<tree.count) {
        unsigned u[3];
        morton::decode(tree.codes[i],u[0],u[1],u[2]);
        const auto h=cellUnits(tree.grid,tree.levels[i]);
        for (unsigned d=0;d<6;++d) {
            unsigned j=missing;
            unsigned kind=3;
            if (faceNeighbor(tree.grid,tree.codes,tree.count,u,h,d/2,d%2,j)) {
                const int diff=int(tree.levels[j])-tree.levels[i];
                // Each fine leaf checks its coarse neighbor. This also catches
                // an unbalanced quadrant invisible from the coarse anchor.
                if (diff>1 || diff< -1) atomicExch(offsets+gridDim.x+1,1ull);
                if (diff<0 || (!diff && !(d&1))) continue;
                kind=diff ? 2 : 1;
            }
            first[std::size_t(d)*tree.count+i]=j;
            plan|=kind<<(2*d);
            count+=kind==2 ? 4 : 1;
        }
        plans[i]=plan;
    }
    using Reduce=cub::BlockReduce<unsigned,threads>;
    __shared__ typename Reduce::TempStorage temp;
    const auto total=Reduce(temp).Sum(count);
    if (!threadIdx.x) offsets[blockIdx.x]=total;
}

__global__ void writeFaces(OcTreeDeviceView tree,unsigned* first,const std::uint16_t* plans,
                           const Rank* offsets,FacePatch3D* rows) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned plan=i<tree.count ? plans[i] : 0;
    unsigned count=0;
    for (unsigned d=0;d<6;++d) {
        const unsigned kind=(plan>>(2*d))&3;
        count+=kind==2 ? 4 : unsigned(kind!=0);
    }
    using Scan=cub::BlockScan<unsigned,threads>;
    __shared__ typename Scan::TempStorage scratch;
    unsigned rank;
    Scan(scratch).ExclusiveSum(count,rank);
    if (!count) return;
    unsigned id=unsigned(offsets[blockIdx.x])+rank;
    unsigned u[3];
    morton::decode(tree.codes[i],u[0],u[1],u[2]);
    const auto h=cellUnits(tree.grid,tree.levels[i]);
    for (unsigned d=0;d<6;++d) {
        const auto kind=(plan>>(2*d))&3;
        if (!kind) continue;
        auto& slot=first[std::size_t(d)*tree.count+i];
        unsigned j=slot;
        slot=id;
        const unsigned a=d/2;
        const bool end=d&1 ? u[a]+h==tree.grid.unitCount[a] : !u[a];
        const auto boundary=kind==3 ? Boundary::Domain : end ? Boundary::Periodic : Boundary::Interior;
        for (unsigned q=0;q<(kind==2 ? 4u : 1u);++q) {
            if (q) {
                unsigned probe[]={u[0],u[1],u[2]};
                if (q&1) probe[a==0 ? 1 : 0]+=h/2;
                if (q&2) probe[a==2 ? 1 : 2]+=h/2;
                faceNeighbor(tree.grid,tree.codes,tree.count,probe,h,a,d%2,j);
            }
            if (j!=missing) first[std::size_t(d^1)*tree.count+j]=id;
            rows[id++]={i,j,std::uint8_t(d),kind==2 ? std::uint8_t(q) : FacePatch3D::whole,
                        FacePatch3D::whole,boundary};
        }
    }
}
} // namespace

FacePatchView3D FacePatches3D::build(octree::OcTreeDeviceView tree,cudaStream_t stream) {
    rows_.resizeDiscard(0);
    first_.resizeDiscard(0);
    if (!tree.count || !tree.codes || !tree.levels)
        throw std::invalid_argument("missing background for face patches");
    const auto blocks=(tree.count-1)/threads+1;
    first_.resizeDiscard(6ull*tree.count);
    plan_.resizeDiscard(tree.count);
    offsets_.resizeDiscard(blocks+2);
    auto* offsets=offsets_.data();
    gpu::check(cudaMemsetAsync(offsets+blocks,0,2*sizeof(Rank),stream),"clear face totals");
    countFaces<<<blocks,threads,0,stream>>>(tree,first_.data(),plan_.data(),offsets);
    gpu::check(cudaGetLastError(),"count face patches");
    std::size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,offsets,offsets,blocks+1,stream),"size face scan");
    scratch_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,offsets,offsets,blocks+1,stream),"scan face tiles");
    Rank status[2];
    gpu::check(cudaMemcpyAsync(status,offsets+blocks,sizeof(status),cudaMemcpyDeviceToHost,stream),"read face totals");
    gpu::check(cudaStreamSynchronize(stream),"finish face count");
    if (status[1] || status[0]>UINT32_MAX) {
        first_.resizeDiscard(0);
        if (status[1]) throw std::invalid_argument("unbalanced background, run 2:1 balance before pairing");
        throw std::length_error("too many background face patches");
    }
    rows_.resizeDiscard(status[0]);
    writeFaces<<<blocks,threads,0,stream>>>(tree,first_.data(),plan_.data(),offsets,rows_.data());
    gpu::check(cudaGetLastError(),"write face patches");
    return view();
}
} // namespace mesh3d
