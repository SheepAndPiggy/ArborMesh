#include "AdaptiveMotion2D.hpp"
#include "VolumeMesh.hpp"
#include <cuda/atomic>
#include <cub/device/device_scan.cuh>
#include "AdaptiveTree.cuh"
#include "MotionPose.cuh"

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
template<bool sparse = false,bool moving = sparse>
__global__ void raster(DeviceView tree, unsigned level, const Segment* segments, unsigned* mask,
                       motion::Requirements r = {}, DevicePose pose = {}) {
    auto s = segments[blockIdx.x];
    if constexpr (moving) {
        s.a=pose(s.a);
        s.b=pose(s.b);
    }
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
                r.add(level,x/h,y/h,motion::cut);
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

// The sentinel distinguishes a parent from its first child. Disjoint
// leaves stay sorted by these keys, even on a rectangular root lattice.
__global__ void packLayout(DeviceView tree,const std::uint8_t* zones,std::uint8_t* packed,
                           quadtree::MortonCode* keys,const quadtree::MortonCode* oldKeys,
                           unsigned oldCount,unsigned* previous) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=tree.count) return;
    packed[i]=((tree.levels[i]-1)<<2)|zones[i];
    const auto key=(tree.codes[i]<<1)|(1ull<<(2*(tree.grid.unitLevel-tree.levels[i])));
    keys[i]=key;
    unsigned lo=0,hi=oldCount;
    while (lo<hi) {
        const unsigned mid=lo+(hi-lo)/2;
        if (oldKeys[mid]<key) lo=mid+1;
        else hi=mid;
    }
    previous[i]=lo<oldCount && oldKeys[lo]==key ? lo : UINT32_MAX;
}

template<class T>
static void reserve(gpu::DeviceArray<T>& buf,std::size_t n) {
    if (n>buf.size()) buf.resizeDiscard(n+n/4);
}

void AdaptiveMotion2D::adapt(const Pose2D& pose) {
    const auto old=tree_.deviceView();
    const double units=quadtree::cellUnits(old.grid,1);
    const auto seed=quadtree::encode((config_.seed.x-old.grid.origin.x)/old.grid.rootSize.x*units,
                                     (config_.seed.y-old.grid.origin.y)/old.grid.rootSize.y*units);
    const std::size_t n=old.count;
    counters_.resizeDiscard(motion::overflow+1);
    reserve(tree_.offsets_,n+1);
    std::size_t bytes=0;
    auto* offsets=tree_.offsets_.data();
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,offsets,offsets,n+1),"size Morton scan");
    reserve(scratch_,bytes);
    const unsigned groups=std::min(256u,1u+hitCapacity_/threads);
    unsigned capacity=keys_.empty() ? 1024 : keys_.size();
    if (keys_.empty()) while (capacity<hitCapacity_ && capacity<(1u<<29)) capacity*=2;
    for (;;) {
        keys_.resizeDiscard(capacity);
        bits_.resizeDiscard(capacity);
        descendants_.resizeDiscard(capacity);
        frontier_.resizeDiscard(2ull*capacity);
        keys_.fillBytes(0);
        bits_.fillBytes(0);
        descendants_.fillBytes(0);
        counters_.fillBytes(0);
        motion::Requirements r{old.grid,capacity,keys_.data(),bits_.data(),descendants_.data(),
                               frontier_.data(),counters_.data()};
        raster<true><<<deviceSegments_.size(),threads>>>(old,config_.level,deviceSegments_.data(),
                                                         nullptr,r,DevicePose(pose));
        for (unsigned k=config_.level;k>1;--k)
            motion::propagate<<<groups,threads>>>(r,k,config_.layers==2 && k==config_.level);
        motion::sizes<<<(n+threads-1)/threads,threads>>>(r,old,offsets,seed,config_.level);
        gpu::check(cudaMemset(offsets+n,0,sizeof(*offsets)),"Morton scan tail");
        gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,offsets,offsets,n+1),"Morton scan");
        std::uint64_t total;
        gpu::check(cudaMemcpy(&total,offsets+n,sizeof(total),cudaMemcpyDeviceToHost),"moving leaf count");
        if (total>>63) {
            if (capacity>=(1u<<29)) throw std::length_error("Motion table overflow");
            capacity*=2;
            continue;
        }
        if (total>>62) throw std::invalid_argument("Moving interface crossed seed");
        if (!total || total>UINT32_MAX) throw std::length_error("Invalid moving leaf count");
        auto grow=[&](auto& buf) {
            buf.resizeDiscard((total+2047)/2048*2048);
            buf.resizeDiscard(total);
        };
        grow(tree_.nextCodes_);
        grow(tree_.nextLevels_);
        grow(tree_.nextFlags_);
        motion::scatter<<<(total+threads-1)/threads,threads>>>(r,old,offsets,total,
            tree_.nextCodes_.data(),tree_.nextLevels_.data(),tree_.nextFlags_.data());
        gpu::check(cudaGetLastError(),"adaptive Morton scatter");
        tree_.codes_.swap(tree_.nextCodes_);
        tree_.levels_.swap(tree_.nextLevels_);
        tree_.flags_.swap(tree_.nextFlags_);
        tree_.zonesValid_=false;
        tree_.surfaceFlagsValid_=true;
        return;
    }
}

__global__ void seedIndex(DeviceView tree, unsigned x, unsigned y, unsigned* seed) {
    *seed=locate(tree,x,y);
}
__global__ void packZones(DeviceView tree, const unsigned* seed, unsigned* parents, std::uint8_t* zones) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=tree.count) return;
    zones[i]=tree.flags[i] ? mesh::CUT_ZONE :
        (root(parents,i)==root(parents,*seed) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
}

void AdaptiveMotion2D::classify() {
    const auto grid=tree_.grid();
    const auto p=config_.seed;
    const double units=quadtree::cellUnits(grid,1);
    const unsigned x=(p.x-grid.origin.x)/grid.rootSize.x*units;
    const unsigned y=(p.y-grid.origin.y)/grid.rootSize.y*units;
    const auto n=tree_.leafCount();
    const unsigned blocks=(n+threads-1)/threads;
    reserve(neighbors_,4*n);
    reserve(parents_,n);
    reserve(packed_,n);
    reserve(keysNow_,n);
    reserve(devicePrevious_,n);
    reserve(tree_.zones_,n);
    tree_.zones_.resizeDiscard(n);
    auto view=tree_.deviceView();
    cacheFaces<<<blocks,threads>>>(view,neighbors_.data());
    seedIndex<<<1,1>>>(view,x,y,counters_.data());
    reset<<<blocks,threads>>>(n,parents_.data());
    join<<<blocks,threads>>>(n,neighbors_.data(),view.flags,parents_.data());
    packZones<<<blocks,threads>>>(view,counters_.data(),parents_.data(),tree_.zones_.data());
    packLayout<<<blocks,threads>>>(view,tree_.zones_.data(),packed_.data(),keysNow_.data(),
                                  keysLast_.data(),view_.leaves.count,devicePrevious_.data());
    gpu::check(cudaGetLastError(),"classify adaptive motion");
    tree_.zonesValid_=true;
}

quadtree::HostData AdaptiveMotion2D::readLayout(const std::uint8_t* data,unsigned n) const {
    quadtree::HostData current;
    const auto grid=tree_.grid();
    // A complete Morton partition needs just one byte per leaf at the host
    // boundary. Jump to the next sorted root across rectangular domain gaps.
    current.codes.resize(n);
    current.levels.resize(n);
    current.flags.resize(n);
    current.zones.resize(n);
    gpu::check(cudaMemcpy(current.zones.data(),data,n,cudaMemcpyDeviceToHost),"moving layout");
    std::size_t index=0;
    auto code=roots_.front();
    for (std::size_t i=0;i<n;++i) {
        const auto value=current.zones[i];
        const auto level=static_cast<quadtree::Level>(1+(value>>2));
        current.codes[i]=code;
        current.levels[i]=level;
        current.zones[i]=value&3;
        current.flags[i]=(value&3)==mesh::CUT_ZONE;
        const auto last=quadtree::lastDescendant(grid,code,level);
        code=last+1;
        if (last==quadtree::lastDescendant(grid,roots_[index],1) && i+1<n)
            code=roots_.at(++index);
    }
    return current;
}

__global__ void fixedMetadata(unsigned n,const unsigned* mask,std::uint8_t* flags,
                              unsigned* previous,bool hasPrior) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    flags[i]=mask[i];
    previous[i]=hasPrior ? i : UINT32_MAX;
}

void FixedMotion2D::classify(const Pose2D* devicePose) {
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
    mask_.fillBytes(0);
    if (devicePose) {
        if (!view_.leaves.count) deviceSegments_.upload(validateGeometry(reference_));
        nextDeviceZones_.resizeDiscard(n);
        deviceFlags_.resizeDiscard(n);
        devicePrevious_.resizeDiscard(n);
        raster<false,true><<<segments_.size(),threads>>>(tree_.deviceView(),config_.level,
            deviceSegments_.data(),mask_.data(),{},DevicePose(*devicePose));
        fixedMetadata<<<blocks,threads>>>(n,mask_.data(),deviceFlags_.data(),devicePrevious_.data(),
                                          initialized_ || view_.leaves.count);
    } else {
        deviceSegments_.upload(segments_);
        raster<<<segments_.size(),threads>>>(tree_.deviceView(),config_.level,deviceSegments_.data(),mask_.data());
    }
    gpu::check(cudaGetLastError(),"rasterize moving boundary");
    reset<<<blocks,threads>>>(n,parent_.data());
    join<<<blocks,threads>>>(n,neighbors_.data(),mask_.data(),parent_.data());
    auto* output=devicePose ? nextDeviceZones_.data() : zones_.data();
    label<<<blocks,threads>>>(n,seed_,parent_.data(),mask_.data(),output);
    gpu::check(cudaGetLastError(),"classify moving boundary");
    if (devicePose) {
        unsigned blocked;
        gpu::check(cudaMemcpy(&blocked,mask_.data()+seed_,sizeof(blocked),cudaMemcpyDeviceToHost),"fixed seed status");
        if (blocked) throw std::invalid_argument("Moving interface crossed seed");
        return;
    }
    gpu::check(cudaMemcpy(nextZones_.data(),zones_.data(),n,cudaMemcpyDeviceToHost),"download motion zones");
}
}
