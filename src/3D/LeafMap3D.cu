#include "LeafMap3D.hpp"
#include "MotionLeafMap.cuh"
#include "OctreeNeighbors.cuh"

#include <algorithm>
#include <stdexcept>

namespace mesh3d {
namespace {
using octree::MortonCode;
using octree::OcTreeDeviceView;
constexpr unsigned threads=256;
constexpr unsigned stride=128;

// A leaf's first overlap is the last start not exceeding its own key.
// This holds for complete partitions of the same forest, including gaps
// between Morton roots. The two sets of ranks are nondecreasing.
template<unsigned step>
__global__ void anchors(const MortonCode* a,const MortonCode* b,unsigned n,unsigned m,
                         unsigned* forward,unsigned* reverse) {
    const std::size_t i=(std::size_t(blockIdx.x)*blockDim.x+threadIdx.x)*step;
    if (!i) { forward[n]=m; reverse[m]=n; }
    if (i<n) forward[i]=octree::findLeaf(b,m,a[i]);
    if (i<m) reverse[i]=octree::findLeaf(a,n,b[i]);
}

// Bound the search by the adjacent anchors, which already occupy their
// final slots. Unchanged runs often retain the same offset from the anchor.
// Check the actual key before accepting that fast path.
__device__ inline unsigned within(const MortonCode* a,const MortonCode* b,unsigned i,
                                  unsigned n,unsigned m,const unsigned* out) {
    const unsigned base=i/stride*stride;
    unsigned left=out[base],right=min(m-1,out[base+min(n-base,stride)]);
    const auto code=a[i];
    const unsigned guess=left+(i-base);
    if (guess>=left && guess<=right && b[guess]==code) return guess;
    while (left<right) {
        const auto mid=left+(right-left+1)/2;
        if (b[mid]<=code) left=mid;
        else right=mid-1;
    }
    return left;
}

__global__ void complete(const MortonCode* a,const MortonCode* b,unsigned n,unsigned m,
                          unsigned* forward,unsigned* reverse) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!(i%stride)) return;
    if (i<n) forward[i]=within(a,b,i,n,m,forward);
    if (i<m) reverse[i]=within(b,a,i,m,n,reverse);
}

void requireTree(OcTreeDeviceView tree) {
    if (!tree.count || !tree.codes) throw std::invalid_argument("leaf mapping needs a complete forest");
}

LeafMapView3D indexIntervals(OcTreeDeviceView before,OcTreeDeviceView after,
                             gpu::DeviceArray<unsigned>& forward,gpu::DeviceArray<unsigned>& reverse,
                             cudaStream_t stream) {
    requireTree(before);
    requireTree(after);
    if (before.grid!=after.grid)
        throw std::invalid_argument("leaf mapping requires identical background lattices");
    const auto n=before.count,m=after.count;
    forward.resizeDiscard(std::size_t(n)+1);
    reverse.resizeDiscard(std::size_t(m)+1);
    const unsigned blocks=(std::max(n,m)-1)/threads+1;
    auto* f=forward.data();
    auto* r=reverse.data();
    // Small arrays fit in cache. A separate bounds pass costs more than
    // it saves below the crossover measured on the moving-wing layouts.
    if (std::max(n,m)<(1u<<18)) {
        anchors<1><<<blocks,threads,0,stream>>>(before.codes,after.codes,n,m,f,r);
    } else {
        anchors<stride><<<(blocks-1)/stride+1,threads,0,stream>>>(before.codes,after.codes,n,m,f,r);
        gpu::check(cudaGetLastError(),"anchor leaf intervals");
        complete<<<blocks,threads,0,stream>>>(before.codes,after.codes,n,m,f,r);
    }
    gpu::check(cudaGetLastError(),"index leaf intervals");
    return {f,r,n,m};
}
} // namespace

LeafMapView3D LeafMap3D::build(OcTreeDeviceView before,OcTreeDeviceView after,cudaStream_t stream) {
    return indexIntervals(before,after,oldToNew_,newToOld_,stream);
}

void LeafMap3D::capture(OcTreeDeviceView before,cudaStream_t stream) {
    requireTree(before);
    history_.resizeDiscard(before.count);
    gpu::check(cudaMemcpyAsync(history_.data(),before.codes,history_.size()*sizeof(MortonCode),
                               cudaMemcpyDeviceToDevice,stream),"retain Morton starts");
    grid_=before.grid;
}

LeafMapView3D LeafMap3D::advance(OcTreeDeviceView after,cudaStream_t stream) {
    if (history_.empty()) throw std::logic_error("capture a previous layout before advancing");
    const OcTreeDeviceView before{history_.data(),nullptr,nullptr,nullptr,unsigned(history_.size()),grid_};
    const auto result=build(before,after,stream);
    capture(after,stream);
    return result;
}
} // namespace mesh3d

void octree::MotionLeafMap::publish(OcTreeData& tree,bool adaptive,const AdaptiveLayout3D& layout) {
    if (previous_.count) {
        if (!adaptive) view_=mesh3d::LeafMapView3D::identity(tree.leafCount());
        else {
            if (layout.retainInput_ || previous_.codes!=(layout.previousStarts()
                    ? tree.nextCodes_.data() : tree.offsets_.data()))
                throw std::logic_error("old leaf storage is no longer available");
            // Must run after the last use of the local graph and donor search.
            // Both the old work queue and the union-find labels are scratch
            // until the next update, which also ends the borrowed map's life.
            view_=mesh3d::indexIntervals(previous_,tree.deviceView(),tree.labels_,tree.front_,nullptr);
        }
    }
    published_=true;
}
