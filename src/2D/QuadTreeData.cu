#include "QuadTreeData.hpp"
#include "Components.cuh"
#include "../tools/SeedZones.cuh"
#include "VolumeMesh.hpp"
#include "SurfaceQueries2D.cuh"
#include "MotionSizing.hpp"
#include "LayerFront.cuh"
#include <cub/device/device_scan.cuh>
#include <thrust/count.h>
#include <cfloat>
#include <climits>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform_scan.h>
#include <algorithm>
#include <bit>
#include <limits>

namespace quadtree {
namespace {
constexpr unsigned block = 256;
unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + block - 1) / block); }
struct ChildCount {
    __host__ __device__ std::uint64_t operator()(std::uint32_t split) const { return split ? 4 : 1; }
};
__global__ void roots(GridGeometry grid, unsigned n, MortonCode* codes, Level* levels) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned units = cellUnits(grid, kBaseLevel);
    codes[i] = encode((i % grid.rootCount[0]) * units, (i / grid.rootCount[0]) * units);
    levels[i] = kBaseLevel;
}
__global__ void surfaceFlags(DeviceView tree, mesh2d::SurfaceView surface, std::uint8_t* flags) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tree.count) flags[i] = mesh2d::intersectsSurface(surface, cellBox(tree.grid, tree.codes[i], tree.levels[i]));
}
__global__ void newCutFlags(DeviceView tree,mesh2d::SurfaceView surface,std::uint8_t* flags,
                            const unsigned* fresh,unsigned count) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    const unsigned i=fresh[k];
    if (flags[i]&LeafSurface)
        flags[i]=mesh2d::intersectsSurface(surface,cellBox(tree.grid,tree.codes[i],tree.levels[i]));
}
__global__ void splitOffsets(unsigned n,const unsigned* split,std::uint64_t* sizes) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) sizes[i]=split[i] ? 4 : 1;
    if (!i) sizes[n]=0;
}

// Only for disposable output or scratch. Small changes should not trigger
// a free and allocation for every wave of the layer propagation.
template<class T>
void outputBuffer(gpu::DeviceArray<T>& a,std::size_t n,bool moving) {
    if (moving && n>a.size()) {
        const auto step=std::max<std::size_t>(32,std::bit_floor(n)/8);
        a.resizeDiscard((n+step-1)/step*step);
    }
    a.resizeDiscard(n);
}
__global__ void markRefinement(DeviceView tree, Level target, mesh2d::SizeFieldView field,
                                const RefineRegion* regions, unsigned regionCount, std::uint32_t* split) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto box = cellBox(tree.grid, tree.codes[i], tree.levels[i]);
    const bool cut = tree.flags[i] & LeafSurface;
    bool refine = cut && tree.levels[i] < target && !field.sizedSegments;
    if (field.sizedSegments && tree.levels[i] < target) {
        double h = field.hMax;
        if (cut) {
            h = mesh2d::fieldInBox(field, box);
            for (unsigned corner = 0; corner < 4; ++corner) {
                h = fmin(h, mesh2d::fieldAt(field, {corner & 1 ? box.hi.x : box.lo.x,
                                                    corner & 2 ? box.hi.y : box.lo.y}));
            }
        } else {
            h = mesh2d::fieldAt(field, box.lo * 0.5 + box.hi * 0.5);
        }
        const double edge = ldexp(fmax(tree.grid.rootSize.x, tree.grid.rootSize.y), 1 - tree.levels[i]);
        refine = edge > h * (1 + 8 * DBL_EPSILON);
    }
    for (unsigned r = 0; r < regionCount; ++r) {
        const auto region = regions[r];
        if (tree.levels[i] >= region.level || (region.surfaceOnly && !cut)) continue;
        const bool overlap = region.circular ? mesh2d::boxDistance(box, region.center) <= region.radius
                                               : mesh2d::overlaps(box, region.bounds);
        refine |= overlap;
    }
    split[i] = refine;
}
using layers::localNeighbor;
__global__ void markBalance(DeviceView tree, std::uint32_t* split,bool partial=false) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
        if (dx == 0 && dy == 0) continue;
        unsigned j;
        if (!localNeighbor(tree,x,y,size,dx,dy,j,partial)) continue;
        const bool face = dx == 0 || dy == 0;
        if (face && tree.levels[i] > tree.levels[j] + 1) atomicExch(split + j, 1u);
        if ((tree.flags[i] & LeafSurface) && !(tree.flags[j] & LeafSurface) && tree.levels[j] < tree.levels[i]) {
            atomicExch(split + j, 1u);
        }
    }
}
__global__ void scatter(DeviceView tree, const std::uint32_t* split, const std::uint64_t* offsets,
                         MortonCode* codes, Level* levels, std::uint8_t* flags,unsigned* fresh) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto start = offsets[i];
    if (!split[i]) {
        codes[start] = tree.codes[i]; levels[start] = tree.levels[i]; flags[start] = tree.flags[i];
        return;
    }
    for (unsigned c = 0; c < 4; ++c) {
        codes[start + c] = tree.codes[i] | (MortonCode{c} << (2 * (tree.grid.unitLevel - tree.levels[i] - 1)));
        levels[start + c] = tree.levels[i] + 1;
        flags[start + c] = tree.flags[i];
        if (fresh) fresh[4*((start-i)/3)+c]=start+c;
    }
}

using Decision=mesh2d::motion::Sizing::Decision;
using Metric=mesh2d::motion::Sizing::Metric;
using Samples=mesh2d::motion::Sizing::Samples;

// For a split, any witness strictly below the threshold is an upper
// bound on the field. For a keep, clipping from above gives a valid
// lower bound. Both can be carried as conservative signed margins.
__device__ double sizeBound(mesh2d::SizeFieldView field,const Metric* metrics,mesh2d::Vec2 point,double edge) {
    double best=fmin(field.hMax,edge*1.25);
    int stack[mesh2d::kStackSize],top=0;
    stack[top++]=0;
    while (top) {
        const int node=stack[--top];
        const auto box=field.surface.boxes[node];
        const auto dx=fmax(0.,fmax(box.lo.x-point.x,point.x-box.hi.x));
        const auto dy=fmax(0.,fmax(box.lo.y-point.y,point.y-box.hi.y));
        // A max-norm lower bound avoids a square root on rejected nodes.
        if (field.nodeMin[node]+field.gradient*fmax(dx,dy)>=best) continue;
        if (node<field.surface.count-1) {
            stack[top++]=field.surface.left[node];
            stack[top++]=field.surface.right[node];
        } else {
            best=fmin(best,metrics[node-field.surface.count+1].value(point,field.gradient));
            if (edge>best*(1+8*DBL_EPSILON)) return best;
        }
    }
    return best;
}
__global__ void movingFront(DeviceView tree,mesh2d::SurfaceView surface,mesh2d::SizeFieldView field,
                            Level limit,const unsigned* fresh,unsigned n,std::uint8_t* flags,
                            unsigned* split,const Decision* prior,unsigned count,Decision* saved,
                            double change,mesh2d::SizeWork2D* work,const Metric* metrics,Samples samples) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    const unsigned i=fresh ? fresh[j] : j;
    const auto code=tree.codes[i];
    const auto level=tree.levels[i];
    const auto box=cellBox(tree.grid,code,level);
    const bool cut=(!fresh || (flags[i]&LeafSurface)) && mesh2d::intersectsSurface(surface,box);
    flags[i]=cut;
    if (!saved) {
        split[i]=cut && level<limit;
        return;
    }
    const auto key=(code<<1)|(1ull<<(2*(tree.grid.unitLevel-level)));
    saved[j]={key,0};
    if (level>=limit) return;
    const double edge=ldexp(fmax(tree.grid.rootSize.x,tree.grid.rootSize.y),1-level);
    constexpr double factor=1+8*DBL_EPSILON;
    if (cut) {
        // Clipping does not have the same continuity bound as a fixed
        // point. Always test current CUTs, stopping at the first witness.
        atomicAdd(&work->queries,1ull);
        double h=mesh2d::fieldInBox(field,box);
        for (int k=0;k<4 && !(edge>h*factor);++k) {
            const mesh2d::Vec2 q{k&1 ? box.hi.x : box.lo.x,k&2 ? box.hi.y : box.lo.y};
            double target;
            if (!samples.decide(q,field.gradient,edge,target)) target=sizeBound(field,metrics,q,edge);
            h=fmin(h,target);
        }
        split[i]=edge>h*factor;
        return;
    }
    const auto point=box.lo*.5+box.hi*.5;
    if (field.hMin+field.gradient*mesh2d::boxDistance(surface.boxes[0],point)>edge*factor) {
        atomicAdd(&work->outside,1ull);
        return;
    }
    // Exact lattice key including depth. Reduce the previous certificate
    // on every use so many small movements cannot accumulate stale slack.
    unsigned lo=0,hi=count;
    while (lo<hi) {
        const auto mid=lo+(hi-lo)/2;
        if (prior[mid].key<key) lo=mid+1;
        else hi=mid;
    }
    if (lo<count && prior[lo].key==key && fabs(prior[lo].margin)>change) {
        const auto margin=prior[lo].margin;
        saved[j].margin=margin-copysign(change,margin);
        split[i]=margin<0;
        atomicAdd(&work->reused,1ull);
        return;
    }
    double target;
    if (samples.decide(point,field.gradient,edge,target)) {
        target=fmin(target,field.hMax);
        atomicAdd(&work->bounded,1ull);
    } else {
        atomicAdd(&work->queries,1ull);
        target=sizeBound(field,metrics,point,edge);
    }
    saved[j].margin=target-edge/factor;
    split[i]=edge>target*factor;
}
__global__ void initParents(unsigned count, unsigned* parent) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) parent[i] = i;
}
__global__ void connect(DeviceView tree, unsigned* parent) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count || (tree.flags[i] & LeafSurface)) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int axis = 0; axis < 2; ++axis) for (int side : {-1, 1}) {
        unsigned j;
        if (!neighbor(tree, x, y, size, axis == 0 ? side : 0, axis == 1 ? side : 0, j) ||
            (tree.flags[j] & LeafSurface)) continue;
        if (j!=i) mesh2d::components::unite(parent,i,j);
    }
}
__global__ void initializeCutLevels(DeviceView tree, unsigned* targets) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tree.count) targets[i] = tree.flags[i] & LeafSurface ? tree.levels[i] : 0;
}
__global__ void propagateCutLevels(DeviceView tree,const unsigned* targets,unsigned* next,bool partial) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int axis = 0; axis < 2; ++axis) for (int side : {-1, 1}) {
        unsigned j;
        if (!localNeighbor(tree,x,y,size,axis==0 ? side : 0,axis==1 ? side : 0,j,partial)) continue;
        // Fine leaves visit every portion of a coarse face. Propagate both
        // ways to cover coarse-to-fine adjacency without a neighbor list.
        atomicMax(next + i, targets[j]);
        atomicMax(next + j, targets[i]);
    }
}
__global__ void markCutLevels(DeviceView tree, const unsigned* targets, std::uint32_t* split) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tree.count) split[i] = tree.levels[i] < targets[i];
}
__global__ void markLayerFront(DeviceView t,const unsigned* fresh,unsigned count,
                               bool partial,bool second,unsigned* split) {
    const unsigned width=second ? 16 : 4;
    const unsigned k=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;
    if (k<count) layers::inspect(t,fresh[k],partial,second,threadIdx.x%width,
                                 [&](unsigned j){atomicExch(split+j,1u);});
}
void validateLevel(GridGeometry grid, Level level) {
    if (level < kBaseLevel || level > grid.unitLevel) throw std::invalid_argument("2D level exceeds Morton lattice");
    const double stepX = ldexp(grid.rootSize.x, 1 - level), stepY = ldexp(grid.rootSize.y, 1 - level);
    const double highX = grid.upper.x;
    const double highY = grid.upper.y;
    if (grid.origin.x + stepX == grid.origin.x || highX - stepX == highX ||
        grid.origin.y + stepY == grid.origin.y || highY - stepY == highY) {
        throw std::invalid_argument("2D cell size is below world-coordinate precision");
    }
}
}
GridGeometry QuadTreeData::describeGrid(Domain domain,mesh2d::Vec2 baseSize,PeriodicAxes axes) {
    GridGeometry grid_;
    if (unsigned(axes)>3) throw std::invalid_argument("Invalid 2D periodic axes");
    grid_.periodic=axes;
    grid_.upper=domain.max;
    const double lo[2] = {domain.min.x, domain.min.y}, hi[2] = {domain.max.x, domain.max.y};
    const double base[2] = {baseSize.x, baseSize.y};
    grid_.origin = domain.min;
    unsigned bits = 0;
    for (int axis = 0; axis < 2; ++axis) {
        const double extent = hi[axis] - lo[axis];
        if (!(std::isfinite(lo[axis]) && std::isfinite(hi[axis]) && extent > 0 && std::isfinite(extent) &&
              base[axis] > 0 && std::isfinite(base[axis]))) throw std::invalid_argument("Invalid 2D domain or base size");
        const double n = fmax(1., floor(extent / base[axis]));
        if (n > 2147483648.) throw std::length_error("Too many 2D root cells");
        grid_.rootCount[axis] = static_cast<unsigned>(n);
        bits = std::max(bits, static_cast<unsigned>(std::bit_width(grid_.rootCount[axis] - 1)));
        if (axis == 0) grid_.rootSize.x = extent / n;
        else grid_.rootSize.y = extent / n;
    }
    grid_.unitLevel = 32 - bits;
    const auto units = cellUnits(grid_, kBaseLevel);
    for (int a = 0; a < 2; ++a) grid_.unitCount[a] = grid_.rootCount[a] * units;
    const std::uint64_t n = std::uint64_t{grid_.rootCount[0]} * grid_.rootCount[1];
    if (n > std::numeric_limits<unsigned>::max()) throw std::length_error("2D leaf index overflow");
    validateLevel(grid_, 1);
    return grid_;
}
QuadTreeData::QuadTreeData(Domain domain,mesh2d::Vec2 baseSize,PeriodicAxes axes)
    :grid_(describeGrid(domain,baseSize,axes)) {
    const std::uint64_t n=std::uint64_t{grid_.rootCount[0]}*grid_.rootCount[1];
    codes_.resizeDiscard(n); levels_.resizeDiscard(n); flags_.resizeDiscard(n);
    flags_.fillBytes(0);
    roots<<<blocks(n), block>>>(grid_, n, codes_.data(), levels_.data());
    gpu::check(cudaGetLastError(), "2D root cells");
    thrust::sort(thrust::device, codes_.data(), codes_.data() + n);
}
DeviceView QuadTreeData::deviceView() const noexcept {
    return {codes_.data(), levels_.data(), flags_.data(), static_cast<unsigned>(codes_.size()), grid_};
}
HostData QuadTreeData::download() const {
    return {codes_.download(), levels_.download(), flags_.download(), zonesValid_ ? zones_.download() : std::vector<std::uint8_t>{}};
}
bool QuadTreeData::splitMarked(gpu::DeviceArray<unsigned>* fresh) {
    const auto n = codes_.size();
    std::uint64_t next=0;
    if (fresh && n<INT_MAX) {
        outputBuffer(offsets_,n+1,true);
        auto* p=offsets_.data();
        splitOffsets<<<blocks(n),block>>>(n,split_.data(),p);
        gpu::check(cudaGetLastError(),"motion output lengths");
        std::size_t bytes=0;
        gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,p,p,int(n+1)),"size moving split scan");
        outputBuffer(scanScratch_,bytes,true);
        gpu::check(cub::DeviceScan::ExclusiveSum(scanScratch_.data(),bytes,p,p,int(n+1)),"moving split scan");
        gpu::check(cudaMemcpy(&next,p+n,sizeof(next),cudaMemcpyDeviceToHost),"moving split count");
        if (next==n) return false;
    } else {
        const auto count=thrust::count(thrust::device,split_.data(),split_.data()+n,1u);
        if (!count) return false;
        next=n+3ull*count;
        offsets_.resizeDiscard(n);
        thrust::transform_exclusive_scan(thrust::device, split_.data(), split_.data() + n, offsets_.data(),
                                         ChildCount{}, std::uint64_t{0}, thrust::plus<std::uint64_t>{});
    }
    if (next > std::numeric_limits<unsigned>::max()) throw std::length_error("2D leaf index overflow");
    outputBuffer(nextCodes_,next,fresh); outputBuffer(nextLevels_,next,fresh);
    outputBuffer(nextFlags_,next,fresh);
    if (fresh) outputBuffer(*fresh,4*((next-n)/3),true);
    scatter<<<blocks(n), block>>>(deviceView(), split_.data(), offsets_.data(), nextCodes_.data(),
                                   nextLevels_.data(), nextFlags_.data(),fresh ? fresh->data() : nullptr);
    gpu::check(cudaGetLastError(), "2D leaf split");
    codes_.swap(nextCodes_); levels_.swap(nextLevels_); flags_.swap(nextFlags_);
    zonesValid_ = false;
    return true;
}

void QuadTreeData::refineMoving(mesh2d::motion::Sizing& s,Level level,bool top) {
    validateLevel(grid_,level);
    zonesValid_=surfaceFlagsValid_=false;
    const auto surface=top ? s.interface : s.view.surface;
    unsigned pass=0;
    for (;;) {
        const auto n=leafCount();
        const auto active=pass ? s.fresh.size() : n;
        outputBuffer(split_,n,true);
        split_.fillBytes(0);
        if (!top && pass>=s.history.size()) s.history.emplace_back();
        auto* prior=top ? nullptr : &s.history[pass];
        if (prior) outputBuffer(s.scratch,active,true);
        movingFront<<<blocks(active),block>>>(deviceView(),surface,s.view,level,pass ? s.fresh.data() : nullptr,
            active,flags_.data(),split_.data(),prior ? prior->data() : nullptr,prior ? prior->size() : 0,
            prior ? s.scratch.data() : nullptr,s.change,s.work.data(),s.metrics.data(),s.samples);
        gpu::check(cudaGetLastError(),"2D moving size front");
        if (prior) prior->swap(s.scratch);
        markBalance<<<blocks(n),block>>>(deviceView(),split_.data(),!s.outside.empty());
        gpu::check(cudaGetLastError(),"2D motion size balance");
        ++pass;
        if (!splitMarked(&s.fresh)) break;
    }
    if (!top) s.history.resize(pass);
    surfaceFlagsValid_=true;
}
void QuadTreeData::refine(const mesh2d::SurfaceData& surface, Level level,
                          mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions) {
    refineView(surface.view(),level,field,regions);
}
void QuadTreeData::refineView(mesh2d::SurfaceView surface, Level level,
                             mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions) {
    validateLevel(grid_, level);
    for (auto region : regions) validateLevel(grid_, region.level);
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    gpu::DeviceArray<RefineRegion> deviceRegions;
    deviceRegions.upload(regions);
    do {
        const auto n = codes_.size();
        surfaceFlags<<<blocks(n), block>>>(deviceView(), surface, flags_.data());
        split_.resizeDiscard(n);
        markRefinement<<<blocks(n), block>>>(deviceView(), level, field, deviceRegions.data(), regions.size(), split_.data());
        // Balance-created children must also be tested against the field.
        // Converge both constraints in the same split loop.
        markBalance<<<blocks(n), block>>>(deviceView(), split_.data());
        gpu::check(cudaGetLastError(), "2D refinement marking");
    } while (splitMarked());
    balanceView(surface);
}
void QuadTreeData::refineToSurface(const mesh2d::SurfaceData& surface, Level level) {
    refine(surface, level, {}, {});
}
void QuadTreeData::refineToSizeField(const mesh2d::SurfaceData& surface, const mesh2d::SizeField& field, Level maxLevel) {
    validateLevel(grid_, maxLevel);
    const auto view = field.view();
    const double hMax = std::max(grid_.rootSize.x, grid_.rootSize.y);
    if (view.surface.segments != surface.view().segments ||
        std::abs(view.hMax - hMax) > 1e-12 * hMax ||
        std::abs(view.hMin - ldexp(hMax, 1 - maxLevel)) > 1e-12 * view.hMin) {
        throw std::invalid_argument("2D size field does not match surface or grid levels");
    }
    if (thrust::reduce(thrust::device, levels_.data(), levels_.data() + levels_.size(), Level{1}, thrust::maximum<Level>{}) > maxLevel) {
        throw std::invalid_argument("Existing 2D leaves exceed size-field level cap");
    }
    refine(surface, maxLevel, view, {});
}
void QuadTreeData::balance(const mesh2d::SurfaceData& surface) {
    balanceView(surface.view());
}
void QuadTreeData::balanceView(mesh2d::SurfaceView surface) {
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    do {
        const auto n = codes_.size();
        surfaceFlags<<<blocks(n), block>>>(deviceView(), surface, flags_.data());
        split_.resizeDiscard(n); split_.fillBytes(0);
        markBalance<<<blocks(n), block>>>(deviceView(), split_.data());
        gpu::check(cudaGetLastError(), "2D balance marking");
    } while (splitMarked());
    surfaceFlagsValid_ = true;
}
void QuadTreeData::refineRegions(const mesh2d::SurfaceData& surface, const std::vector<RefineRegion>& regions) {
    refine(surface, 1, {}, regions);
}
void QuadTreeData::refineCutLayers(const mesh2d::SurfaceData& surface, unsigned layers) {
    propagateLayers(surface.view(),layers);
}
void QuadTreeData::propagateLayers(mesh2d::SurfaceView surface,unsigned layers,
                                   gpu::DeviceArray<unsigned>* fresh,bool partial) {
    if (layers == 0) return;
    if (fresh) {
        if (!surfaceFlagsValid_) throw std::logic_error("motion layer needs accurate CUT flags");
        fresh->resizeDiscard(0);
    }
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    gpu::DeviceArray<unsigned> targets, next;
    do {
        const auto n = codes_.size();
        // New children of a CUT may no longer intersect the surface.
        if (fresh) {
            if (!fresh->empty()) newCutFlags<<<blocks(fresh->size()),block>>>(
                deviceView(),surface,flags_.data(),fresh->data(),fresh->size());
        } else if (surface.count) surfaceFlags<<<blocks(n), block>>>(deviceView(), surface, flags_.data());
        if (fresh && !fresh->empty() && layers<=2 && fresh->size()*4<n) {
            outputBuffer(split_,n,true);
            split_.fillBytes(0);
            const unsigned width=layers==2 ? 16 : 4;
            markLayerFront<<<(fresh->size()-1)/(block/width)+1,block>>>(deviceView(),fresh->data(),fresh->size(),
                                                                       partial,layers==2,split_.data());
            gpu::check(cudaGetLastError(),"propagate local CUT layers");
            continue;
        }
        outputBuffer(targets,n,fresh);
        outputBuffer(next,n,fresh);
        initializeCutLevels<<<blocks(n), block>>>(deviceView(), targets.data());
        for (std::size_t layer = 0; layer < std::min<std::size_t>(layers, n); ++layer) {
            gpu::check(cudaMemcpy(next.data(), targets.data(), n * sizeof(unsigned), cudaMemcpyDeviceToDevice),
                       "copy CUT layer targets");
            propagateCutLevels<<<blocks(n),block>>>(deviceView(),targets.data(),next.data(),partial);
            targets.swap(next);
        }
        outputBuffer(split_,n,fresh);
        markCutLevels<<<blocks(n), block>>>(deviceView(), targets.data(), split_.data());
        markBalance<<<blocks(n),block>>>(deviceView(),split_.data(),partial);
        gpu::check(cudaGetLastError(), "CUT level layer refinement");
    } while (splitMarked(fresh));
    surfaceFlagsValid_ = true;
}
ZoneStats QuadTreeData::classifyZones(mesh2d::Vec2 seed) {
    return classifyZonesFromSeeds({&seed,1});
}
ZoneStats QuadTreeData::classifyZonesFromSeeds(std::span<const mesh2d::Vec2> seeds) {
    if (!surfaceFlagsValid_) throw std::logic_error("Refine or balance against 2D geometry before classification");
    if (seeds.empty() || seeds.size()>UINT32_MAX) throw std::invalid_argument("invalid number of 2D seeds");
    const auto n=codes_.size();
    std::vector<MortonCode> keys;
    keys.reserve(seeds.size());
    for (const auto p:seeds) {
        if (!(p.x>=grid_.origin.x && p.x<grid_.upper.x && p.y>=grid_.origin.y && p.y<grid_.upper.y))
            throw std::invalid_argument("2D seed "+std::to_string(keys.size()+1)+" outside the half-open domain");
        keys.push_back(grid_.pointKey(p));
    }
    split_.resizeDiscard(n+seed_zones::words(n));
    auto* parents=split_.data();
    initParents<<<blocks(n),block>>>(n,parents);
    connect<<<blocks(n),block>>>(deviceView(),parents);
    gpu::check(cudaGetLastError(),"join 2D fluid components");
    const auto counts=seed_zones::classify(deviceView(),parents,keys,parents+n,zones_);
    zonesValid_=true;
    return {counts.fluid,counts.cut,n-counts.fluid-counts.cut};
}
RefineRegion RefineRegion::box(mesh2d::Box bounds, Level level, bool surfaceOnly) {
    if (!(std::isfinite(bounds.lo.x) && std::isfinite(bounds.lo.y) && std::isfinite(bounds.hi.x) &&
          std::isfinite(bounds.hi.y) && bounds.hi.x > bounds.lo.x && bounds.hi.y > bounds.lo.y)) {
        throw std::invalid_argument("Invalid 2D refinement box");
    }
    return {bounds, {}, 0, level, false, surfaceOnly};
}
RefineRegion RefineRegion::circle(mesh2d::Vec2 center, double radius, Level level, bool surfaceOnly) {
    if (!(radius > 0 && std::isfinite(radius) && std::isfinite(center.x) && std::isfinite(center.y))) {
        throw std::invalid_argument("Invalid 2D refinement circle");
    }
    return {{}, center, radius, level, true, surfaceOnly};
}
} // namespace quadtree
