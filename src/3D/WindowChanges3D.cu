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
                  RootIndex& index,const ForRanks& run) {
    if (!index.ranges.empty()) return;
    if (index.cuts.size()!=mesh.rankCount()+1 || index.cuts.back()!=roots.size())
        throw std::logic_error("incomplete window cuts");
    std::vector<RootRange3D> ranges(roots.size());
    run([&](unsigned r) {
        check(cudaSetDevice(mesh.device(r)),"locate changed root ranges");
        const auto v=mesh.view(r);
        const unsigned first=index.cuts[r],end=index.cuts[r+1];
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
            ranges[i]={r,begin,stop-begin};
        }
    });
    index.ranges=std::move(ranges);
}

struct Counts {unsigned unmatched,labels,topologyFaces,labelFaces;};

__global__ void markChanges(OcTreeDeviceView src,OcTreeDeviceView dst,
                            const MortonCode* roots,unsigned n,Counts* counts) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=src.count) return;
    const auto key=src.codes[i];
    const auto j=i<dst.count && dst.codes[i]==key ? i : findLeaf(dst.codes,dst.count,key);
    const bool same=dst.codes[j]==key && dst.levels[j]==src.levels[i];
    if (same && src.flags[i]==dst.flags[j] && src.zones[i]==dst.zones[j]) return;
    auto& row=counts[findLeaf(roots,n,key)];
    const unsigned sides=touched(src.grid,key,src.levels[i]);
    auto* counter=same ? &row.labels : &row.unmatched;
#if __CUDA_ARCH__ >= 700
    const unsigned group=__match_any_sync(__activemask(),reinterpret_cast<std::uintptr_t>(counter));
    if (int(threadIdx.x&31)==__ffs(group)-1) atomicAdd(counter,unsigned(__popc(group)));
#else
    atomicAdd(counter,1u);
#endif
    if (sides) atomicOr(same ? &row.labelFaces : &row.topologyFaces,sides);
}

OcTreeDeviceView slice(PartitionView3D v,RootRange3D start,RootRange3D last) {
    const auto k=start.first;
    return {v.codes+k,v.levels+k,v.flags+k,v.zones+k,last.first+last.count-k,v.grid};
}
} // namespace

std::vector<RootRange3D> frozenRanges(PartitionView3D view,std::span<const MortonCode> codes) {
    if (codes.empty()) return {};
    if (codes.size()>UINT32_MAX/2) throw std::length_error("too many exterior root bounds");
    std::vector<MortonCode> bounds;
    bounds.reserve(2*codes.size());
    for (auto code:codes) {
        bounds.push_back(code);
        bounds.push_back(lastDescendant(view.grid,code,kBaseLevel));
    }
    gpu::DeviceArray<MortonCode> keys;
    keys.upload(bounds);
    gpu::DeviceArray<unsigned> positions(bounds.size());
    locateStarts<<<blocks(bounds.size()),threads>>>(view,keys.data(),bounds.size(),positions.data());
    check(cudaGetLastError(),"locate exterior root bounds");
    const auto pos=positions.download();
    std::vector<RootRange3D> result;
    result.reserve(codes.size());
    for (std::size_t i=0;i<pos.size();i+=2) {
        if (pos[i]>pos[i+1] || pos[i+1]>=view.count) throw std::logic_error("invalid exterior root");
        result.push_back({view.rank,pos[i],pos[i+1]-pos[i]+1});
    }
    return result;
}

void compareWindow(const MultiGpuIbm3D& before,const MultiGpuIbm3D& after,
                   std::span<const MortonCode> codes,RootIndex& prior,RootIndex& current,
                   bool staged,std::span<PeerBuffers* const> buffers,const ForRanks& run,
                   WindowChanges3D& changes) {
    auto& rows=changes.roots;
    rows.resize(codes.size());
    locateRanges(before,codes,prior,run);
    if (after.stats().layoutHeld) current.ranges=prior.ranges;
    else locateRanges(after,codes,current,run);
    for (unsigned i=0;i<rows.size();++i)
        rows[i]={codes[i],1,prior.ranges[i],current.ranges[i]};
    if (after.stats().layoutHeld) return;
    // Each receiver compares its own contiguous root intervals. Old
    // layouts remain immutable until every comparison has finished.
    struct Traffic {std::uint64_t leaves=0,bytes=0;};
    std::vector<Traffic> traffic(after.rankCount());
    run([&](unsigned r) {
        std::vector<unsigned char> staging;
        const auto stop=current.cuts[r+1];
        for (unsigned i=current.cuts[r];i<stop;) {
            const auto a=rows[i].before,b=rows[i].after;
            unsigned end=i+1;
            while (end<stop && rows[end].before.rank==a.rank) ++end;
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
                    transfer(buffer.data(),to,input,from,bytes,peer,staging,buffers[r],
                             buffers[a.rank]->slice(r));
                    traffic[r].bytes+=bytes;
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
            // Both layouts tile the same complete roots. After excluding
            // common (code,level) pairs, the unmatched cells cover the
            // same volume and touch the same root faces on either side.
            const bool forward=old.count<=now.count;
            const auto src=forward ? old : now;
            const auto dst=forward ? now : old;
            markChanges<<<blocks(src.count),threads>>>(src,dst,keys.data(),end-i,marks.data());
            check(cudaGetLastError(),"mark root changes");
            traffic[r].leaves+=std::uint64_t(old.count)+now.count;
            const auto result=marks.download();
            for (unsigned k=i;k<end;++k) {
                const auto& m=result[k-i];
                auto& row=rows[k];
                const auto kept=(forward ? row.before : row.after).count-m.unmatched;
                if (kept>row.before.count || kept>row.after.count || m.labels>kept)
                    throw std::logic_error("invalid common leaf count");
                row.added=row.after.count-kept;
                row.removed=row.before.count-kept;
                row.relabeled=m.labels;
                row.topologyFaces=m.topologyFaces;
                row.labelFaces=m.labelFaces;
                if (a.rank!=b.rank) row.ownershipFaces=63;
            }
            i=end;
        }
    });
    for (auto t:traffic) {
        changes.comparedLeaves+=t.leaves;
        changes.comparisonBytes+=t.bytes;
    }
}
} // namespace octree::partition
