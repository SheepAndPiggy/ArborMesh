#include "FixedMotion2D.hpp"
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
__global__ void raster(DeviceView tree, unsigned level, const Segment* segments, unsigned* mask) {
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
            if (segmentIntersectsBox(s,box)) atomicExch(mask+locate(tree,x,y),1u);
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
__global__ void join(unsigned n, const unsigned* neighbors, const unsigned* mask, unsigned* parents) {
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
__global__ void label(unsigned n, unsigned seed, unsigned* parents, const unsigned* mask, std::uint8_t* zones) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) zones[i] = mask[i] ? mesh::CUT_ZONE :
        (root(parents,i)==root(parents,seed) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
}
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
