#include "PeriodicPairs3D.hpp"
#include "OctreeNeighbors.cuh"

#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace mesh3d {
namespace {
using namespace octree;
constexpr unsigned threads=256;
using Rank=unsigned long long;

__device__ inline unsigned lowFaces(MortonCode code,unsigned axes) {
    const auto x=morton::spreadBits(morton::kAxisMask);
    return axes & (unsigned(!(code&x)) | (unsigned(!(code&(x<<1)))<<1) | (unsigned(!(code&(x<<2)))<<2));
}

// All leaves in a tile share the prefix above its highest varying bit.
// If that prefix is interior on every requested axis, no other keys or
// levels in the tile need to be read.
__device__ inline bool possible(OcTreeDeviceView t,unsigned base) {
    const auto a=t.codes[base],b=t.codes[base+min(t.count-base,threads)-1];
    const auto mask=UINT64_MAX << (64-__clzll((a^b)|1ull));
    return lowFaces(a&mask,unsigned(t.grid.periodic))!=0;
}

__device__ inline unsigned opposite(OcTreeDeviceView t,MortonCode code,unsigned axis) {
    // A low face has zero normal bits. Fill in the final lattice point
    // before the high face, leaving both tangential coordinates intact.
    const auto key=code | (morton::spreadBits(t.grid.unitCount[axis]-1)<<axis);
    return findLeaf(t.codes,t.count,key);
}

template<bool emit>
__global__ void enumerate(OcTreeDeviceView t,Rank* offsets,PeriodicPair3D* rows) {
    const unsigned base=blockIdx.x*blockDim.x,i=base+threadIdx.x;
    if constexpr (emit) {
        if (offsets[blockIdx.x]==offsets[blockIdx.x+1]) return;
    } else if (!possible(t,base)) {
        if (!threadIdx.x) offsets[blockIdx.x]=0;
        return;
    }
    const auto code=i<t.count ? t.codes[i] : UINT64_MAX;
    const unsigned mask=lowFaces(code,unsigned(t.grid.periodic));
    unsigned count=0;
    for (unsigned a=0;a<3;++a) if (mask&(1u<<a)) {
        const auto j=opposite(t,code,a);
        const int diff=int(t.levels[j])-t.levels[i];
        if constexpr (!emit) {
            if (diff>1 || diff< -1) atomicExch(offsets+gridDim.x+1,1ull);
            if (diff==1) {
                const auto bit=morton::spreadBits(cellUnits(t.grid,t.levels[i])/2);
                for (unsigned q=1;q<4;++q) {
                    auto probe=code;
                    if (q&1) probe|=bit<<(a==0 ? 1 : 0);
                    if (q&2) probe|=bit<<(a==2 ? 1 : 2);
                    if (t.levels[opposite(t,probe,a)]!=t.levels[j]) atomicExch(offsets+gridDim.x+1,1ull);
                }
            }
        }
        count+=diff>0 ? 4 : 1;
    }
    using Scan=cub::BlockScan<unsigned,threads>;
    __shared__ typename Scan::TempStorage scratch;
    unsigned offset,total;
    Scan(scratch).ExclusiveSum(count,offset,total);
    if constexpr (!emit) {
        if (!threadIdx.x) offsets[blockIdx.x]=total;
    } else if (count) {
        auto* out=rows+offsets[blockIdx.x]+offset;
        unsigned u[3];
        morton::decode(code,u[0],u[1],u[2]);
        const auto h=cellUnits(t.grid,t.levels[i]);
        constexpr auto whole=PeriodicPair3D::whole;
        for (unsigned a=0;a<3;++a) if (mask&(1u<<a)) {
            const auto j=opposite(t,code,a);
            if (t.levels[j]>t.levels[i]) {
                for (unsigned q=0;q<4;++q) {
                    auto probe=code;
                    if (q&1) probe|=morton::spreadBits(h/2)<<(a==0 ? 1 : 0);
                    if (q&2) probe|=morton::spreadBits(h/2)<<(a==2 ? 1 : 2);
                    *out++={i,q ? opposite(t,probe,a) : j,std::uint16_t(a),std::uint8_t(q),whole};
                }
            } else {
                const auto part=t.levels[j]<t.levels[i] ? faceQuadrant(u,h,a) : whole;
                *out++={i,j,std::uint16_t(a),whole,std::uint8_t(part)};
            }
        }
    }
}
} // namespace

std::span<const PeriodicPair3D> PeriodicPairs3D::build(OcTreeDeviceView t,cudaStream_t stream) {
    rows_.resizeDiscard(0);
    if (!t.count || !t.codes || !t.levels) throw std::invalid_argument("missing background for periodic pairing");
    if (t.grid.periodic==PeriodicAxes::None) return {};
    const auto blocks=(t.count-1)/threads+1;
    offsets_.resizeDiscard(blocks+2);
    auto* offsets=offsets_.data();
    gpu::check(cudaMemsetAsync(offsets+blocks,0,2*sizeof(Rank),stream),"initialize periodic pair totals");
    enumerate<false><<<blocks,threads,0,stream>>>(t,offsets,nullptr);
    gpu::check(cudaGetLastError(),"count periodic pairs");
    std::size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,offsets,offsets,blocks+1,stream),
               "size periodic tile scan");
    scratch_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,offsets,offsets,blocks+1,stream),
               "scan periodic tile counts");
    Rank status[2];
    gpu::check(cudaMemcpyAsync(status,offsets+blocks,sizeof(status),cudaMemcpyDeviceToHost,stream),
               "read periodic pair totals");
    gpu::check(cudaStreamSynchronize(stream),"finish periodic count");
    if (status[1]) throw std::invalid_argument("unbalanced periodic face, run 2:1 balance before pairing");
    rows_.resizeDiscard(status[0]);
    enumerate<true><<<blocks,threads,0,stream>>>(t,offsets,rows_.data());
    gpu::check(cudaGetLastError(),"write periodic pairs");
    return pairs();
}
} // namespace mesh3d
