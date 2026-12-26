#include "QuadTreeData.hpp"
#include "VolumeMesh.hpp"
#include "SurfaceQueries2D.cuh"
#include <thrust/count.h>
#include <thrust/binary_search.h>
#include <cfloat>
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
__device__ unsigned findLeaf(DeviceView view, MortonCode code) {
    unsigned lo = 0, hi = view.count;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (view.codes[mid] <= code) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}
// The eight points just outside a leaf include its face and corner neighbors.
// Fine leaves visit their coarse neighbors, covering arbitrarily large gaps.
__device__ bool neighbor(DeviceView view, unsigned x, unsigned y, unsigned size,
                           int dx, int dy, unsigned& index) {
    const long long px = dx < 0 ? static_cast<long long>(x) - 1 : (dx > 0 ? x + size : x);
    const long long py = dy < 0 ? static_cast<long long>(y) - 1 : (dy > 0 ? y + size : y);
    if (px < 0 || py < 0 || px >= view.grid.unitCount[0] || py >= view.grid.unitCount[1]) return false;
    index = findLeaf(view, encode(px, py));
    return true;
}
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
__global__ void markBalance(DeviceView tree, std::uint32_t* split) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
        if (dx == 0 && dy == 0) continue;
        unsigned j;
        if (!neighbor(tree, x, y, size, dx, dy, j)) continue;
        const bool face = dx == 0 || dy == 0;
        if (face && tree.levels[i] > tree.levels[j] + 1) atomicExch(split + j, 1u);
        if ((tree.flags[i] & LeafSurface) && !(tree.flags[j] & LeafSurface) && tree.levels[j] < tree.levels[i]) {
            atomicExch(split + j, 1u);
        }
    }
}
__global__ void scatter(DeviceView tree, const std::uint32_t* split, const std::uint64_t* offsets,
                         MortonCode* codes, Level* levels, std::uint8_t* flags) {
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
    }
}
__device__ unsigned rootOf(unsigned* parent, unsigned i) {
    unsigned next = atomicAdd(parent + i, 0u);
    while (next != i) { i = next; next = atomicAdd(parent + i, 0u); }
    return i;
}
__global__ void initParents(unsigned count, unsigned* parent) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) parent[i] = i;
}
__global__ void connect(DeviceView tree, unsigned* parent, unsigned* changed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count || (tree.flags[i] & LeafSurface)) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int axis = 0; axis < 2; ++axis) for (int side : {-1, 1}) {
        unsigned j;
        if (!neighbor(tree, x, y, size, axis == 0 ? side : 0, axis == 1 ? side : 0, j) ||
            (tree.flags[j] & LeafSurface)) continue;
        const unsigned a = rootOf(parent, i), b = rootOf(parent, j);
        if (a != b) {
            const unsigned hi = max(a, b), lo = min(a, b);
            if (atomicMin(parent + hi, lo) > lo) atomicExch(changed, 1u);
        }
    }
}
__global__ void classify(DeviceView tree, unsigned* parent, unsigned seed, std::uint8_t* zones) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tree.count) zones[i] = tree.flags[i] & LeafSurface ? mesh::CUT_ZONE :
        (rootOf(parent, i) == rootOf(parent, seed) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
}
__global__ void initializeCutLevels(DeviceView tree, unsigned* targets) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tree.count) targets[i] = tree.flags[i] & LeafSurface ? tree.levels[i] : 0;
}
__global__ void propagateCutLevels(DeviceView tree, const unsigned* targets, unsigned* next) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned x, y;
    decode(tree.codes[i], x, y);
    const unsigned size = cellUnits(tree.grid, tree.levels[i]);
    for (int axis = 0; axis < 2; ++axis) for (int side : {-1, 1}) {
        unsigned j;
        if (!neighbor(tree, x, y, size, axis == 0 ? side : 0, axis == 1 ? side : 0, j)) continue;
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
void validateLevel(GridGeometry grid, Level level) {
    if (level < kBaseLevel || level > grid.unitLevel) throw std::invalid_argument("2D level exceeds Morton lattice");
    const double stepX = ldexp(grid.rootSize.x, 1 - level), stepY = ldexp(grid.rootSize.y, 1 - level);
    const double highX = grid.origin.x + grid.rootCount[0] * grid.rootSize.x;
    const double highY = grid.origin.y + grid.rootCount[1] * grid.rootSize.y;
    if (grid.origin.x + stepX == grid.origin.x || highX - stepX == highX ||
        grid.origin.y + stepY == grid.origin.y || highY - stepY == highY) {
        throw std::invalid_argument("2D cell size is below world-coordinate precision");
    }
}
}
QuadTreeData::QuadTreeData(Domain domain, mesh2d::Vec2 baseSize) {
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
bool QuadTreeData::splitMarked() {
    const auto n = codes_.size();
    const auto count = thrust::count(thrust::device, split_.data(), split_.data() + n, 1u);
    if (count == 0) return false;
    const auto next = n + 3ull * count;
    if (next > std::numeric_limits<unsigned>::max()) throw std::length_error("2D leaf index overflow");
    offsets_.resizeDiscard(n);
    thrust::transform_exclusive_scan(thrust::device, split_.data(), split_.data() + n, offsets_.data(),
                                     ChildCount{}, std::uint64_t{0}, thrust::plus<std::uint64_t>{});
    nextCodes_.resizeDiscard(next); nextLevels_.resizeDiscard(next); nextFlags_.resizeDiscard(next);
    scatter<<<blocks(n), block>>>(deviceView(), split_.data(), offsets_.data(), nextCodes_.data(), nextLevels_.data(), nextFlags_.data());
    gpu::check(cudaGetLastError(), "2D leaf split");
    codes_.swap(nextCodes_); levels_.swap(nextLevels_); flags_.swap(nextFlags_);
    zonesValid_ = false;
    return true;
}
void QuadTreeData::refine(const mesh2d::SurfaceData& surface, Level level,
                          mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions) {
    validateLevel(grid_, level);
    for (auto region : regions) validateLevel(grid_, region.level);
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    gpu::DeviceArray<RefineRegion> deviceRegions;
    deviceRegions.upload(regions);
    do {
        const auto n = codes_.size();
        surfaceFlags<<<blocks(n), block>>>(deviceView(), surface.view(), flags_.data());
        split_.resizeDiscard(n);
        markRefinement<<<blocks(n), block>>>(deviceView(), level, field, deviceRegions.data(), regions.size(), split_.data());
        // Balance-created children must also be tested against the field.
        // Converge both constraints in the same split loop.
        markBalance<<<blocks(n), block>>>(deviceView(), split_.data());
        gpu::check(cudaGetLastError(), "2D refinement marking");
    } while (splitMarked());
    balance(surface);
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
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    do {
        const auto n = codes_.size();
        surfaceFlags<<<blocks(n), block>>>(deviceView(), surface.view(), flags_.data());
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
    propagateLayers(&surface,layers);
}
void QuadTreeData::propagateLayers(const mesh2d::SurfaceData* surface, unsigned layers) {
    if (layers == 0) return;
    zonesValid_ = false;
    surfaceFlagsValid_ = false;
    gpu::DeviceArray<unsigned> targets, next;
    do {
        const auto n = codes_.size();
        // Adaptive motion already has exact flags at the maximum depth.
        // Only non-CUT leaves can split in that case, inheriting a zero flag.
        if (surface) surfaceFlags<<<blocks(n), block>>>(deviceView(), surface->view(), flags_.data());
        targets.resizeDiscard(n);
        next.resizeDiscard(n);
        initializeCutLevels<<<blocks(n), block>>>(deviceView(), targets.data());
        for (std::size_t layer = 0; layer < std::min<std::size_t>(layers, n); ++layer) {
            gpu::check(cudaMemcpy(next.data(), targets.data(), n * sizeof(unsigned), cudaMemcpyDeviceToDevice),
                       "copy CUT layer targets");
            propagateCutLevels<<<blocks(n), block>>>(deviceView(), targets.data(), next.data());
            targets.swap(next);
        }
        split_.resizeDiscard(n);
        markCutLevels<<<blocks(n), block>>>(deviceView(), targets.data(), split_.data());
        markBalance<<<blocks(n), block>>>(deviceView(), split_.data());
        gpu::check(cudaGetLastError(), "CUT level layer refinement");
    } while (splitMarked());
    surfaceFlagsValid_ = true;
}
ZoneStats QuadTreeData::classifyZones(mesh2d::Vec2 seed) {
    if (!surfaceFlagsValid_) throw std::logic_error("Refine or balance against 2D geometry before classification");
    const auto n = codes_.size();
    const double highX = grid_.origin.x + grid_.rootSize.x * grid_.rootCount[0];
    const double highY = grid_.origin.y + grid_.rootSize.y * grid_.rootCount[1];
    if (!(seed.x >= grid_.origin.x && seed.x < highX && seed.y >= grid_.origin.y && seed.y < highY)) {
        throw std::invalid_argument("Seed must lie inside the half-open 2D domain");
    }
    const double units = cellUnits(grid_, 1);
    const auto code = encode(static_cast<unsigned>((seed.x - grid_.origin.x) / grid_.rootSize.x * units),
                             static_cast<unsigned>((seed.y - grid_.origin.y) / grid_.rootSize.y * units));
    const auto leaf = thrust::upper_bound(thrust::device, codes_.data(), codes_.data() + n, code) - codes_.data() - 1;
    std::uint8_t flag;
    gpu::check(cudaMemcpy(&flag, flags_.data() + leaf, sizeof(flag), cudaMemcpyDeviceToHost), "2D seed flag");
    if (flag & LeafSurface) throw std::invalid_argument("Seed lies in a CUT cell");
    gpu::DeviceArray<unsigned> parent(n), changed(1);
    initParents<<<blocks(n), block>>>(n, parent.data());
    unsigned again;
    do {
        changed.fillBytes(0);
        connect<<<blocks(n), block>>>(deviceView(), parent.data(), changed.data());
        gpu::check(cudaMemcpy(&again, changed.data(), sizeof(again), cudaMemcpyDeviceToHost), "2D component convergence");
    } while (again);
    zones_.resizeDiscard(n);
    classify<<<blocks(n), block>>>(deviceView(), parent.data(), leaf, zones_.data());
    gpu::check(cudaGetLastError(), "2D zones");
    ZoneStats stats;
    stats.fluidCount = thrust::count(thrust::device, zones_.data(), zones_.data() + n, mesh::FLUID_ZONE);
    stats.cutCount = thrust::count(thrust::device, zones_.data(), zones_.data() + n, mesh::CUT_ZONE);
    stats.geomCount = n - stats.fluidCount - stats.cutCount;
    zonesValid_ = true;
    return stats;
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
