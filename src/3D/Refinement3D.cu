#include "Refinement3D.hpp"
#include "RefinementDevice.cuh"
#include "OctreeNeighbors.cuh"
#include "SizeField.hpp"
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/transform_reduce.h>
#include <algorithm>
#include <stdexcept>

namespace octree {
namespace {
constexpr unsigned threads=256;
unsigned blocks(std::size_t n) { return unsigned((n+threads-1)/threads); }

void requireTree(OcTreeDeviceView t) {
    if (!t.count || !t.codes || !t.levels)
        throw std::invalid_argument("expected a complete device octree");
}

__global__ void locate(OcTreeDeviceView t,const mesh::Vec3d* points,unsigned n,
                       unsigned* out,const unsigned* hints) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=locateLeaf(t,points[i],hints ? hints[i] : UINT32_MAX);
}

struct MakeTarget {
    OcTreeDeviceView tree;
    const Level* levels;
    const double* sizes;
    __device__ LeafTarget3D operator()(unsigned i) const {
        const double size=sizes ? sizes[i] : 0.;
        const auto level=levels ? levels[i] : 0;
        const bool valid=isfinite(size) && size>=0;
        return {tree.codes[i],i,tree.levels[i],
                Level(valid ? targets::required(tree.grid,level,size) : 0),0,
                valid ? TargetStatus::Coarse : TargetStatus::Invalid};
    }
};
struct Enabled {
    __device__ bool operator()(LeafTarget3D x) const {
        return x.requested || x.status==TargetStatus::Invalid;
    }
};
struct IsCut {
    __device__ bool operator()(unsigned char x) const { return x&LeafSurface; }
};
struct CountTargets {
    __device__ std::uint64_t operator()(LeafTarget3D x) const {
        return std::uint64_t(Enabled{}(x)) | (std::uint64_t(x.requested>x.sourceLevel+1)<<32);
    }
};

__device__ void mark(unsigned* words,unsigned leaf) {
    // Several targets can map to one leaf. The downstream splitter consumes
    // one byte per leaf. Pad to full words so even the final update is safe.
    atomicOr(words+leaf/4,1u<<(8*(leaf%4)));
}

__device__ TargetStatus outcome(unsigned actual,unsigned desired,unsigned limit,bool budget) {
    if (!desired) return TargetStatus::Disabled;
    if (actual>=desired) return TargetStatus::Met;
    if (desired>limit) return TargetStatus::LevelLimit;
    return budget ? TargetStatus::Budget : TargetStatus::Coarse;
}

template<bool evaluate>
__global__ void pointTargets(OcTreeDeviceView t,Level limit,const PointTarget3D* points,unsigned n,
                             unsigned* words,PointResult3D* out,unsigned* unmet,bool budget) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto q=points[i];
    PointResult3D result;
    if (targets::valid(q)) {
        result.requested=targets::required(t.grid,q.level,q.maxEdge);
        result.leaf=locateLeaf(t,q.point);
        if (result.leaf!=UINT32_MAX) {
            result.actual=t.levels[result.leaf];
            if (!evaluate && result.actual<min(unsigned(limit),result.requested)) mark(words,result.leaf);
            if (evaluate) {
                result.edge=longestEdge(t.grid,t.codes[result.leaf],result.actual);
                result.status=outcome(result.actual,result.requested,limit,budget);
            }
        } else result.status=TargetStatus::Outside;
    }
    if (evaluate) {
        out[i]=result;
        if (result.status!=TargetStatus::Met && result.status!=TargetStatus::Disabled)
            atomicAdd(unmet,1u);
    }
}

// An old leaf can cover many leaves after regridding, or be only a small
// part of a coarsened leaf. Never treat an old array index as a new ID.
template<bool evaluate,int lanes>
__global__ void leafTargets(OcTreeDeviceView t,Level limit,LeafTarget3D* regions,unsigned n,
                            unsigned* words,unsigned* unmet,bool budget) {
    const unsigned i=blockIdx.x*(blockDim.x/lanes)+threadIdx.x/lanes;
    const unsigned lane=threadIdx.x%lanes;
    if (i>=n) return;
    const auto r=regions[i];
    if (r.status==TargetStatus::Invalid) {
        if (evaluate && !lane) atomicAdd(unmet,1u);
        return;
    }
    const auto stop=lastDescendant(t.grid,r.code,r.sourceLevel);
    const auto target=min(limit,r.requested);
    unsigned lowest=t.grid.unitLevel;
    const std::size_t first=findLeaf(t.codes,t.count,r.code);
    for (auto j=first+lane;j<t.count && t.codes[j]<=stop;j+=lanes) {
        const auto level=t.levels[j];
        if (evaluate) lowest=min(unsigned(lowest),unsigned(level));
        else if (level<target) mark(words,j);
    }
    if (evaluate) {
        if constexpr(lanes==32)
            for (int stride=16;stride;stride/=2)
                lowest=min(lowest,__shfl_down_sync(0xffffffffu,lowest,stride));
        if (lane) return;
        auto& row=regions[i];
        row.actual=lowest;
        row.status=outcome(lowest,r.requested,limit,budget);
        if (row.status!=TargetStatus::Met) atomicAdd(unmet,1u);
    }
}

template<bool evaluate>
void visitRegions(OcTreeDeviceView tree,Level level,gpu::DeviceArray<LeafTarget3D>& requests,
                  unsigned* marks,unsigned* unmet,bool budget) {
    const auto n=requests.size();
    if (!n) return;
    // A sparse request over a previously coarse root can span thousands
    // of leaves. Share its range across a warp. Dense fields favor one
    // thread per source to avoid probing the same key in all 32 lanes.
    if (32*n<tree.count)
        leafTargets<evaluate,32><<<blocks(32*n),threads>>>(tree,level,requests.data(),n,marks,unmet,budget);
    else
        leafTargets<evaluate,1><<<blocks(n),threads>>>(tree,level,requests.data(),n,marks,unmet,budget);
    gpu::check(cudaGetLastError(),"visit old Morton intervals");
}
} // namespace

void locatePoints(OcTreeDeviceView tree,std::span<const mesh::Vec3d> points,
                  std::span<unsigned> leaves,std::span<const unsigned> hints,cudaStream_t stream) {
    requireTree(tree);
    if (points.size()!=leaves.size() || points.size()>UINT32_MAX ||
        (!hints.empty() && (hints.size()!=points.size() || !hints.data())) ||
        (!points.empty() && (!points.data() || !leaves.data())))
        throw std::invalid_argument("invalid device point location spans");
    if (points.empty()) return;
    locate<<<blocks(points.size()),threads,0,stream>>>(tree,points.data(),points.size(),leaves.data(),
                                                       hints.empty() ? nullptr : hints.data());
    gpu::check(cudaGetLastError(),"locate octree points");
}

void Refinement3D::setPoints(std::span<const PointTarget3D> points) {
    if (points.size()>UINT32_MAX || (!points.empty() && !points.data()))
        throw std::invalid_argument("invalid device point requests");
    points_=points;
    ready_=false;
}

void Refinement3D::clearLeafTargets() {
    ready_=false;
    multiLevel_=false;
    regions_.resizeDiscard(0);
}

void Refinement3D::setLeafTargets(OcTreeDeviceView source,std::span<const Level> levels,
                                  std::span<const double> sizes) {
    if (levels.empty() && sizes.empty()) return clearLeafTargets();
    requireTree(source);
    if (source.grid.overset || (!levels.empty() && (!levels.data() || levels.size()!=source.count)) ||
        (!sizes.empty() && (!sizes.data() || sizes.size()!=source.count)))
        throw std::invalid_argument("invalid IBM leaf target arrays");
    ready_=false;
    sourceGrid_=source.grid;
    const auto start=thrust::make_transform_iterator(thrust::counting_iterator<unsigned>(0),
        MakeTarget{source,levels.empty() ? nullptr : levels.data(),sizes.empty() ? nullptr : sizes.data()});
    // Count active and multi-level requests together. Allocate by the
    // active count rather than retaining one 16-byte record per old leaf.
    const auto count=thrust::transform_reduce(thrust::device,start,start+source.count,CountTargets{},
                                              std::uint64_t{},thrust::plus<std::uint64_t>{});
    multiLevel_=count>>32;
    regions_.resizeDiscard(unsigned(count));
    if (regions_.empty()) return;
    auto* output=regions_.data();
    if (regions_.size()==source.count) thrust::copy(thrust::device,start,start+source.count,output);
    else thrust::copy_if(thrust::device,start,start+source.count,output,Enabled{});
}

void Refinement3D::check(OcTreeDeviceView t,Level maxLevel) {
    ready_=false;
    requireTree(t);
    if (!maxLevel || maxLevel>t.grid.unitLevel || t.grid.overset)
        throw std::invalid_argument("invalid IBM refinement level or layout");
    if (!regions_.empty()) for (int i=0;i<3;++i)
        if (sourceGrid_.origin[i]!=t.grid.origin[i] || sourceGrid_.rootCount[i]!=t.grid.rootCount[i] ||
            sourceGrid_.rootSize[i]!=t.grid.rootSize[i] || sourceGrid_.unitLevel!=t.grid.unitLevel)
            throw std::invalid_argument("leaf targets use a different Morton lattice");
    summary_={t.count,t.count,0,0,budget_ && t.count>budget_};
}

void Refinement3D::evaluate(OcTreeDeviceView t,Level maxLevel) {
    results_.resizeDiscard(points_.size());
    counts_.resizeDiscard(2);
    counts_.fillBytes(0);
    if (!points_.empty()) {
        results_.fillBytes(0);
        pointTargets<true><<<blocks(points_.size()),threads>>>(t,maxLevel,points_.data(),points_.size(),
            nullptr,results_.data(),counts_.data(),summary_.budgetExceeded);
        gpu::check(cudaGetLastError(),"check point targets");
    }
    visitRegions<true>(t,maxLevel,regions_,nullptr,counts_.data()+1,summary_.budgetExceeded);
    summary_.finalLeaves=t.count;
    ready_=true;
}

void Refinement3D::assess(OcTreeDeviceView t,Level maxLevel) {
    check(t,maxLevel);
    evaluate(t,maxLevel);
}

void Refinement3D::split(OcTreeData& tree,Level limit,surface::TriangleView3D wall,unsigned layers,
                         const feature::SizeFieldView* field) {
    const auto n=tree.leafCount();
    for (unsigned pass=1;pass<limit;++pass) {
        const auto t=tree.deviceView();
        marks_.resizeDiscard((std::size_t(t.count)+3)/4);
        marks_.fillBytes(0);
        if (!points_.empty()) {
            pointTargets<false><<<blocks(points_.size()),threads>>>(t,limit,points_.data(),points_.size(),
                marks_.data(),nullptr,nullptr,false);
            gpu::check(cudaGetLastError(),"mark point requests");
        }
        visitRegions<false>(t,limit,regions_,marks_.data(),nullptr,false);
        if (!tree.splitMarked(reinterpret_cast<const std::uint8_t*>(marks_.data()),nullptr,
                              wall.bvh,budget_)) break;
    }
    if (tree.leafCount()==n) return;
    // A split driven by another client may expose a stronger constraint.
    // Keep exact CUT flags, the configured band and the original size field.
    tree.state_.fillBytes(1);
    tree.propagateBalance(wall.bvh,field,limit,true,budget_);
    if (layers && wall.bvh.triangleCount) {
        if (field) {
            while (tree.refineLayerView(wall.bvh,layers,limit,budget_).splitCount)
                if (!tree.propagateBalance(wall.bvh,field,limit,true,budget_).splitCount) break;
        } else tree.refineLayerView(wall.bvh,layers,0,budget_);
    }
    tree.clearFlags(LeafFresh|LeafPending);
}

void Refinement3D::apply(OcTreeData& tree,Level limit,surface::TriangleView3D wall,unsigned layers) {
    refine(tree,limit,wall,layers,nullptr);
}

void Refinement3D::refine(OcTreeData& tree,Level limit,surface::TriangleView3D wall,unsigned layers,
                          const feature::SizeFieldView* field) {
    const auto t=tree.deviceView();
    check(t,limit);
    if (wall.bvh.triangleCount && (!wall.bvh.triangles || !wall.bvh.boxes ||
        (wall.bvh.triangleCount>1 && (!wall.bvh.left || !wall.bvh.right))))
        throw std::invalid_argument("invalid refinement surface");
    if (!wall.bvh.triangleCount && thrust::count_if(thrust::device,t.flags,t.flags+t.count,IsCut{}))
        throw std::invalid_argument("CUT refinement requires the current triangle surface");
    if (summary_.budgetExceeded || (points_.empty() && regions_.empty())) {
        evaluate(t,limit);
        return;
    }
    if (!budget_) split(tree,limit,wall,layers,field);
    else {
        // Keep the original layout live until all 2:1 and CUT repairs fit.
        // splitMarked checks the exact output count before allocating children.
        trial_.grid_=t.grid;
        const auto copy=[&](auto& buffer,const auto* input) {
            buffer.resizeDiscard(t.count);
            gpu::check(cudaMemcpyAsync(buffer.data(),input,sizeof(*input)*t.count,cudaMemcpyDeviceToDevice),
                       "stage bounded IBM layout");
        };
        copy(trial_.codes_,t.codes);
        copy(trial_.levels_,t.levels);
        copy(trial_.flags_,t.flags);
        trial_.state_.resizeDiscard(t.count);
        try {
            split(trial_,limit,wall,layers,field);
            if (trial_.leafCount()!=t.count) {
                tree.codes_.swap(trial_.codes_);
                tree.levels_.swap(trial_.levels_);
                tree.flags_.swap(trial_.flags_);
                tree.state_.swap(trial_.state_);
                tree.zonesValid_=false;
            }
        } catch (const OcTreeData::LeafLimit&) {
            summary_.budgetExceeded=true;
        }
    }
    evaluate(tree.deviceView(),limit);
}

std::span<const PointResult3D> Refinement3D::pointResults() const {
    if (!ready_) throw std::logic_error("evaluate refinement first");
    return {results_.data(),results_.size()};
}
std::span<const LeafTarget3D> Refinement3D::leafResults() const {
    if (!ready_) throw std::logic_error("evaluate refinement first");
    return {regions_.data(),regions_.size()};
}
RefinementStats3D Refinement3D::stats() const {
    if (!ready_) throw std::logic_error("evaluate refinement first");
    const auto counts=counts_.download();
    auto s=summary_;
    s.unmetPoints=counts[0];
    s.unmetLeaves=counts[1];
    return s;
}
} // namespace octree
