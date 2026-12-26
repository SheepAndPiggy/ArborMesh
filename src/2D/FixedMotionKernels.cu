#include "AdaptiveMotion2D.hpp"
#include "VolumeMesh.hpp"
#include <cuda/atomic>

namespace mesh2d {
namespace {
using quadtree::DeviceView;
constexpr unsigned threads = 128;

__device__ unsigned locate(DeviceView tree, unsigned x, unsigned y) {
    const auto key = quadtree::encode(x,y);
    unsigned lo = 0, hi = tree.count;
    while (lo < hi) {
        const unsigned mid = lo+(hi-lo)/2;
        if (tree.codes[mid] <= key) lo = mid+1;
        else hi = mid;
    }
    return lo-1;
}

__global__ void cacheFaces(DeviceView tree, unsigned* neighbors) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= tree.count) return;
    unsigned x,y;
    quadtree::decode(tree.codes[i],x,y);
    const auto size = quadtree::cellUnits(tree.grid,tree.levels[i]);
    const std::size_t n = tree.count;
    neighbors[i] = x ? locate(tree,x-1,y) : i;
    neighbors[n+i] = x+size < tree.grid.unitCount[0] ? locate(tree,x+size,y) : i;
    neighbors[2*n+i] = y ? locate(tree,x,y-1) : i;
    neighbors[3*n+i] = y+size < tree.grid.unitCount[1] ? locate(tree,x,y+size) : i;
}

// Only inspect the segment footprint, padded by one bin for contacts on
// closed grid lines. Long segments are sliced along the dominant axis.
template<bool sparse = false>
__global__ void raster(DeviceView tree, unsigned level, const Segment* segments, unsigned* mask,
                       quadtree::MortonCode* hits = nullptr, unsigned capacity = 0) {
    const auto s = segments[blockIdx.x];
    const auto g = tree.grid;
    const unsigned h = quadtree::cellUnits(g,level);
    const double factor = double(quadtree::cellUnits(g,1))/h;
    const double ax = (s.a.x-g.origin.x)/g.rootSize.x*factor;
    const double ay = (s.a.y-g.origin.y)/g.rootSize.y*factor;
    const double bx = (s.b.x-g.origin.x)/g.rootSize.x*factor;
    const double by = (s.b.y-g.origin.y)/g.rootSize.y*factor;
    const bool swap = fabs(by-ay)>fabs(bx-ax);
    const double a = swap ? ay : ax, b = swap ? by : bx;
    const double c = swap ? ax : ay, d = swap ? bx : by;
    const long long width = g.unitCount[swap]/h, height = g.unitCount[!swap]/h;
    const auto start = max(0ll,static_cast<long long>(floor(fmin(a,b)))-1);
    const auto stop = min(width-1,static_cast<long long>(floor(fmax(a,b)))+1);
    for (long long i=start+threadIdx.x;i<=stop;i+=blockDim.x) {
        const double slope = b==a ? 0. : (d-c)/(b-a);
        const double p = c+(i-a)*slope, q = p+slope;
        const auto low = max(0ll,static_cast<long long>(floor(fmin(p,q)))-1);
        const auto high = min(height-1,static_cast<long long>(floor(fmax(p,q)))+1);
        for (auto j=low; j<=high; ++j) {
            const unsigned x = (swap ? j : i)*h, y = (swap ? i : j)*h;
            const auto box = quadtree::cellBox(g,quadtree::encode(x,y),level);
            if (!segmentIntersectsBox(s,box)) continue;
            if constexpr (sparse) {
                const auto index = atomicAdd(mask,1u);
                if (index < capacity) hits[index] = quadtree::encode(x/h,y/h);
            } else atomicExch(mask+locate(tree,x,y),1u);
        }
    }
}

__device__ unsigned root(unsigned* parents, unsigned i) {
    for (;;) {
        const auto next = cuda::atomic_ref<unsigned,cuda::thread_scope_device>(parents[i]).load(cuda::memory_order_relaxed);
        if (i == next) return i;
        const auto grand = cuda::atomic_ref<unsigned,cuda::thread_scope_device>(parents[next]).load(cuda::memory_order_relaxed);
        if (grand == next) return next;
        atomicMin(parents+i,grand);
        i = grand;
    }
}
__global__ void reset(unsigned n, unsigned* parents) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) parents[i] = i;
}

// Join roots only. Losing a race requires retrying that edge, not another
// global sweep. Every fine side visits its coarse neighbor.
template<class Flag>
__global__ void join(unsigned n, const unsigned* neighbors, const Flag* mask, unsigned* parents) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || mask[i]) return;
    for (int f=0;f<4;++f) {
        const auto j = neighbors[std::size_t(f)*n+i];
        if (i==j || mask[j]) continue;
        for (;;) {
            const auto a = root(parents,i), b = root(parents,j);
            if (a==b) break;
            const auto hi = max(a,b);
            if (atomicCAS(parents+hi,hi,min(a,b))==hi) break;
        }
    }
}
template<class Flag>
__global__ void label(unsigned n, unsigned seed, unsigned* parents, const Flag* mask, std::uint8_t* zones) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) zones[i] = mask[i] ? mesh::CUT_ZONE :
        (root(parents,i)==root(parents,seed) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
}
}

// Emit only finest-level touches. Shared vertices and closed grid lines
// can contribute the same cell more than once.
std::vector<quadtree::MortonCode> AdaptiveMotion2D::rasterize() {
    deviceSegments_.upload(segments_);
    count_.resizeDiscard(1);
    const auto grid = tree_.grid();
    const double factor = std::ldexp(1.,config_.level-1);
    double bound = 0;
    for (const auto& s : segments_) {
        const auto d = s.b-s.a;
        bound += 5*(4+std::ceil(factor*std::max(std::abs(d.x)/grid.rootSize.x,
                                                std::abs(d.y)/grid.rootSize.y)));
    }
    if (!(bound < UINT32_MAX)) throw std::length_error("Motion raster exceeds index range");
    hits_.resizeDiscard(static_cast<unsigned>(bound));
    count_.fillBytes(0);
    raster<true><<<segments_.size(),threads>>>(tree_.deviceView(),config_.level,deviceSegments_.data(),
                                                count_.data(),hits_.data(),hits_.size());
    gpu::check(cudaGetLastError(),"rasterize adaptive boundary");
    const auto count = count_.download().front();
    if (count > hits_.size()) throw std::length_error("Motion raster overflow");
    hits_.resizeDiscard(count);
    auto result = hits_.download();
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
    return result;
}

void AdaptiveMotion2D::classify(quadtree::HostData& current) {
    const auto grid=tree_.grid();
    const auto p=config_.seed;
    const double units=quadtree::cellUnits(grid,1);
    const auto key=quadtree::encode((p.x-grid.origin.x)/grid.rootSize.x*units,
                                     (p.y-grid.origin.y)/grid.rootSize.y*units);
    const auto seed=std::upper_bound(current.codes.begin(),current.codes.end(),key)-current.codes.begin()-1;
    const auto n=current.codes.size();
    const unsigned blocks=(n+threads-1)/threads;
    if (neighbors_.empty() || !edits_.empty() || config_.layers>2) {
        // An edit can shift every later compact offset, including far-field
        // neighbors. Keep the allocation but refresh the indices together.
        neighbors_.resizeDiscard(4*n);
        cacheFaces<<<blocks,threads>>>(tree_.deviceView(),neighbors_.data());
        gpu::check(cudaGetLastError(),"index adaptive neighbors");
    }
    if (current.flags[seed]) throw std::invalid_argument("Moving interface crossed seed");
    parents_.resizeDiscard(n);
    tree_.zones_.resizeDiscard(n);
    reset<<<blocks,threads>>>(n,parents_.data());
    join<<<blocks,threads>>>(n,neighbors_.data(),tree_.deviceView().flags,parents_.data());
    label<<<blocks,threads>>>(n,seed,parents_.data(),tree_.deviceView().flags,tree_.zones_.data());
    gpu::check(cudaGetLastError(),"classify adaptive motion");
    current.zones=tree_.zones_.download();
    tree_.zonesValid_=true;
}

void FixedMotion2D::classify() {
    const auto n = tree_.leafCount();
    const unsigned blocks = (n+threads-1)/threads;
    if (neighbors_.empty()) {
        neighbors_.resizeDiscard(4*n);
        mask_.resizeDiscard(n);
        parent_.resizeDiscard(n);
        zones_.resizeDiscard(n);
        cacheFaces<<<blocks,threads>>>(tree_.deviceView(),neighbors_.data());
        gpu::check(cudaGetLastError(),"cache fixed neighbors");
    }
    deviceSegments_.upload(segments_);
    mask_.fillBytes(0);
    raster<<<segments_.size(),threads>>>(tree_.deviceView(),config_.level,deviceSegments_.data(),mask_.data());
    gpu::check(cudaGetLastError(),"rasterize moving boundary");
    reset<<<blocks,threads>>>(n,parent_.data());
    join<<<blocks,threads>>>(n,neighbors_.data(),mask_.data(),parent_.data());
    label<<<blocks,threads>>>(n,seed_,parent_.data(),mask_.data(),zones_.data());
    gpu::check(cudaGetLastError(),"classify moving boundary");
    gpu::check(cudaMemcpy(nextZones_.data(),zones_.data(),n,cudaMemcpyDeviceToHost),"download motion zones");
}
}
