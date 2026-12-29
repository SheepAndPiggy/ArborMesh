#include "WindowChanges3D.cuh"
#include "OctreeNeighbors.cuh"
#include "PartitionTransfer.hpp"
#include <algorithm>

namespace octree::partition {
namespace {
using gpu::check;
constexpr unsigned threads=256;
unsigned blocks(unsigned n) {return (n-1)/threads+1;}

__global__ void locateStarts(PartitionView3D v,const MortonCode* roots,unsigned n,unsigned* starts) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) starts[i]=findLeaf(v.codes,v.count,roots[i]);
}

void locateRanges(const MultiGpuIbm3D& mesh,std::span<const MortonCode> roots,
                  std::vector<RootChange3D>& rows,bool before) {
    unsigned first=0;
    for (unsigned r=0;r<mesh.rankCount();++r) {
        check(cudaSetDevice(mesh.device(r)),"locate changed root ranges");
        const auto v=mesh.view(r);
        MortonCode last;
        check(cudaMemcpy(&last,v.codes+v.count-1,sizeof(last),cudaMemcpyDeviceToHost),"read last local key");
        const unsigned end=std::upper_bound(roots.begin()+first,roots.end(),last)-roots.begin();
        if (end<=first) throw std::logic_error("missing window roots");
        gpu::DeviceArray<MortonCode> keys;
        keys.upload(roots.data()+first,end-first);
        gpu::DeviceArray<unsigned> starts(end-first);
        locateStarts<<<blocks(end-first),threads>>>(v,keys.data(),end-first,starts.data());
        check(cudaGetLastError(),"locate window roots");
        const auto pos=starts.download();
        for (unsigned i=first;i<end;++i) {
            const auto begin=pos[i-first],stop=i+1==end ? v.count : pos[i-first+1];
            if (begin>=stop || stop>v.count || (i==first && begin))
                throw std::logic_error("invalid changed root interval");
            auto& row=rows[i];
            row.code=roots[i];
            row.region=1;
            (before ? row.before : row.after)={r,begin,stop-begin};
        }
        first=end;
    }
    if (first!=roots.size()) throw std::logic_error("incomplete window ranges");
}

struct Counts {unsigned born,lost,labels,topologyFaces,labelFaces;};

__device__ unsigned touched(const GridGeometry& g,MortonCode code,Level level) {
    unsigned u[3],bits=0;
    morton::decode(code,u[0],u[1],u[2]);
    const auto h=cellUnits(g,level),mask=unitsPerRoot(g)-1;
    for (unsigned a=0;a<3;++a) {
        if (!(u[a]&mask)) bits|=1u<<(2*a);
        if (!((u[a]+h)&mask)) bits|=2u<<(2*a);
    }
    return bits;
}

__global__ void markChanges(OcTreeDeviceView src,OcTreeDeviceView dst,bool forward,
                            const MortonCode* roots,unsigned n,Counts* counts) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=src.count) return;
    const auto key=src.codes[i];
    const auto j=i<dst.count && dst.codes[i]==key ? i : findLeaf(dst.codes,dst.count,key);
    const bool same=dst.codes[j]==key && dst.levels[j]==src.levels[i];
    if (same && (!forward || (src.flags[i]==dst.flags[j] && src.zones[i]==dst.zones[j]))) return;
    auto& row=counts[findLeaf(roots,n,key)];
    const unsigned sides=touched(src.grid,key,src.levels[i]);
    if (!same) {
        atomicAdd(forward ? &row.lost : &row.born,1u);
        if (sides) atomicOr(&row.topologyFaces,sides);
    } else {
        atomicAdd(&row.labels,1u);
        if (sides) atomicOr(&row.labelFaces,sides);
    }
}

OcTreeDeviceView slice(PartitionView3D v,RootRange3D start,RootRange3D last) {
    const auto k=start.first;
    return {v.codes+k,v.levels+k,v.flags+k,v.zones+k,last.first+last.count-k,v.grid};
}
} // namespace

void compareWindow(const MultiGpuIbm3D& before,const MultiGpuIbm3D& after,
                   std::span<const MortonCode> codes,bool staged,WindowChanges3D& changes) {
    auto& rows=changes.roots;
    rows.resize(codes.size());
    locateRanges(before,codes,rows,true);
    if (after.stats().layoutHeld) {
        for (auto& row:rows) row.after=row.before;
        return;
    }
    locateRanges(after,codes,rows,false);
    // Intersect two contiguous rank layouts. Each piece covers complete
    // roots, so a Morton predecessor cannot refer to a hole or another rank.
    std::vector<unsigned char> staging;
    for (unsigned i=0;i<rows.size();) {
        const auto a=rows[i].before,b=rows[i].after;
        unsigned end=i+1;
        while (end<rows.size() && rows[end].before.rank==a.rank && rows[end].after.rank==b.rank) ++end;
        const int from=before.device(a.rank),to=after.device(b.rank);
        check(cudaSetDevice(to),"compare changed intervals");
        auto old=slice(before.view(a.rank),a,rows[end-1].before);
        const auto now=slice(after.view(b.rank),b,rows[end-1].after);
        gpu::DeviceArray<MortonCode> imported;
        gpu::DeviceArray<std::uint8_t> levels,flags,zones;
        if (from!=to) {
            const bool peer=peerCapable(to,from,staged);
            auto copy=[&](auto& buffer,auto& input) {
                const auto bytes=old.count*sizeof(*input);
                buffer.resizeDiscard(old.count);
                transfer(buffer.data(),to,input,from,bytes,peer,staging);
                changes.comparisonBytes+=bytes;
                input=buffer.data();
            };
            copy(imported,old.codes);
            copy(levels,old.levels);
            copy(flags,old.flags);
            copy(zones,old.zones);
        }
        gpu::DeviceArray<MortonCode> keys;
        keys.upload(codes.data()+i,end-i);
        gpu::DeviceArray<Counts> marks(end-i);
        marks.fillBytes(0);
        markChanges<<<blocks(old.count),threads>>>(old,now,true,keys.data(),end-i,marks.data());
        check(cudaGetLastError(),"mark old root changes");
        markChanges<<<blocks(now.count),threads>>>(now,old,false,keys.data(),end-i,marks.data());
        check(cudaGetLastError(),"mark new root changes");
        changes.comparedLeaves+=std::uint64_t(old.count)+now.count;
        const auto result=marks.download();
        for (unsigned k=i;k<end;++k) {
            const auto& m=result[k-i];
            auto& row=rows[k];
            row.added=m.born;
            row.removed=m.lost;
            row.relabeled=m.labels;
            row.topologyFaces=m.topologyFaces;
            row.labelFaces=m.labelFaces;
            if (a.rank!=b.rank) row.ownershipFaces=63;
        }
        i=end;
    }
}
} // namespace octree::partition
