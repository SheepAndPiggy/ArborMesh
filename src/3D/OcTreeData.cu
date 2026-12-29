#include "OcTreeData.hpp"
#include "AdaptiveLayout3D.hpp"
#include "LocalPartition.cuh"
#include "OctreeNeighbors.cuh"
#include "SizeField.hpp"

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_scan.h>
#include <thrust/sort.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace octree {
namespace {

constexpr unsigned kBlockSize = 256;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

void checkLaunch(const char* kernel) {
    gpu::check(cudaGetLastError(), kernel);
}

struct IsNonZero {
    __host__ __device__ bool operator()(std::uint8_t value) const {
        return value != 0;
    }
};

struct HasFlag {
    std::uint8_t flag;
    __host__ __device__ bool operator()(std::uint8_t value) const {
        return (value & flag) != 0;
    }
};

struct AboveLevel {
    Level limit;
    __host__ __device__ bool operator()(Level level) const {
        return level > limit;
    }
};

struct IsSplit {
    __host__ __device__ unsigned operator()(std::uint8_t value) const {
        return value!=0;
    }
};

// Propagate a depth violation through the existing rank scan. UINT32_MAX
// valid splits could never fit the 32-bit leaf count after subdivision.
struct CheckedMark {
    const std::uint8_t* marks;
    const Level* levels;
    unsigned limit;
    __device__ unsigned operator()(unsigned i) const {
        if (!marks[i]) return 0;
        return levels[i]<limit ? 1u : UINT32_MAX;
    }
};
struct SplitSum {
    __host__ __device__ unsigned operator()(unsigned a,unsigned b) const {
        return a==UINT32_MAX || b==UINT32_MAX ? UINT32_MAX : a+b;
    }
};

__global__ void buildRootCells(GridGeometry grid, std::uint32_t count, MortonCode* codes) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const std::uint32_t nx = grid.rootCount[0];
    const std::uint32_t ny = grid.rootCount[1];
    const std::uint32_t rx = i % nx;
    const std::uint32_t ry = (i / nx) % ny;
    const std::uint32_t rz = i / (nx * ny);
    const std::uint32_t units = unitsPerRoot(grid);
    codes[i] = morton::encode(rx * units, ry * units, rz * units);
}

__global__ void initializeCutLevels(OcTreeDeviceView tree, surface::LbvhView bvh,
                                     std::uint8_t* flags, unsigned* targets,
                                     std::uint8_t* split, std::uint8_t* fieldFront, Level fieldLimit) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    split[i]=0;
    // Children emitted by layer repair already have exact surface flags.
    // All still participate in balance below. Only children which can
    // split again need another field query after the repair converges.
    if (fieldFront) fieldFront[i]=(tree.flags[i]&LeafPending) && tree.levels[i]<fieldLimit;
    if (flags) {
        const bool cut = surface::boxIntersectsSurface(bvh, cellBox(tree.grid, tree.codes[i], tree.levels[i]));
        flags[i] = static_cast<std::uint8_t>((flags[i] & ~LeafSurface) | (cut ? LeafSurface : 0));
        targets[i] = cut ? tree.levels[i] : 0;
    } else {
        targets[i] = tree.flags[i] & LeafSurface ? tree.levels[i] : 0;
    }
}

__global__ void propagateCutLevels(OcTreeDeviceView tree, const unsigned* targets, unsigned* next) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    std::uint32_t u[3];
    morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const auto size = cellUnits(tree.grid, tree.levels[i]);
    const unsigned own=targets[i];
    unsigned largest=own;
    for (int axis=0;axis<3;++axis) {
        unsigned j;
        const int outer=(u[axis]&size)!=0;
        if (faceNeighbor(tree.grid,tree.codes,tree.count,u,size,axis,outer,j)) {
            largest=max(largest,targets[j]);
            if (own>targets[j] && tree.levels[j]<tree.levels[i]) atomicMax(next+j,own);
        }
        // An inner face is either a sibling pair or a coarse/fine pair
        // already processed by the finer side. Siblings push nonzero values.
        if (own && faceNeighbor(tree.grid,tree.codes,tree.count,u,size,axis,outer^1,j)
            && own>targets[j] && tree.levels[j]==tree.levels[i]) atomicMax(next+j,own);
    }
    if (largest>own) atomicMax(next+i,largest);
}

// Tests the front leaves against the surface; marks surface leaves and
// requests a split for those still below the target level.
__global__ void classifySurfaceFront(
    surface::LbvhView bvh,
    GridGeometry grid,
    const std::uint32_t* front,
    std::uint32_t frontCount,
    const MortonCode* codes,
    const Level* levels,
    Level targetLevel,
    std::uint8_t* flags,
    std::uint8_t* split
) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= frontCount) {
        return;
    }
    const std::uint32_t i = front[t];
    const Level level = levels[i];
    if (surface::boxIntersectsSurface(bvh, cellBox(grid, codes[i], level))) {
        flags[i] |= LeafSurface;
        split[i] = level < targetLevel ? 1 : 0;
    } else {
        flags[i] &= static_cast<std::uint8_t>(~LeafSurface);
    }
}

__device__ bool fieldSplit(feature::SizeFieldView field, const GridGeometry& grid,
                           MortonCode code, Level level, bool testSurface, bool& cut) {
    const auto box = cellBox(grid,code,level);
    const auto edge = longestEdge(grid,code,level);
    if (testSurface && field.requiresSurfaceSplit(box,cut,edge)) return true;
    if (cut) {
        for (unsigned c = 0; c < 8; ++c) {
            const double p[3] = {c & 1 ? box.hi[0] : box.lo[0],
                                 c & 2 ? box.hi[1] : box.lo[1],
                                 c & 4 ? box.hi[2] : box.lo[2]};
            if (field.requiresSplit(p,edge)) return true;
        }
        return false;
    }
    double center[3];
    for (int a=0; a<3; ++a) center[a] = 0.5*box.lo[a]+0.5*box.hi[a];
    return field.requiresSplit(center,edge);
}

// Classify every input leaf once. After a split, only pending children
// need field queries, and only children of CUT parents can intersect.
__global__ void applySizeFieldFront(
    feature::SizeFieldView field, OcTreeDeviceView tree,
    const std::uint32_t* front, std::uint32_t frontCount, Level maxLevel,
    bool firstRound, std::uint8_t* flags, std::uint8_t* split
) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= frontCount) return;
    const auto i = front[t];
    if (!firstRound && !(flags[i] & LeafPending)) return;

    const Level level = tree.levels[i];
    const bool test = firstRound || (flags[i] & LeafSurface);
    bool cut = false;
    if (level == maxLevel) {
        if (test) cut = surface::boxIntersectsSurface(field.bvh,cellBox(tree.grid,tree.codes[i],level));
    } else if (fieldSplit(field,tree.grid,tree.codes[i],level,test,cut)) {
        split[i] = 1;
    }
    flags[i] = static_cast<std::uint8_t>((flags[i] & ~(LeafSurface | LeafPending)) |
                                         (cut ? LeafSurface : 0));
}

// The protected OverSet layout is already balanced and all interface
// cells are at maxLevel. Only previously clear cells can be subdivided.
__global__ void interiorFront(unsigned n, const Level* levels, Level maxLevel,
                              std::uint8_t* flags, std::uint8_t* state) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    state[i]=levels[i]<maxLevel;
    if (state[i]) flags[i]=LeafPending;
}

// IBM applies edge balance to a CUT parent even when its children no
// longer touch that edge. Keeping a deep branch would skip that transient
// constraint and make the mesh depend on frame history. Replay current
// CUT roots in level order. Keep incremental coarsening on all other roots.
__device__ unsigned rootIndex(const GridGeometry& grid, MortonCode code) {
    unsigned x,y,z;
    morton::decode(code >> (3*(grid.unitLevel-kBaseLevel)),x,y,z);
    return x+grid.rootCount[0]*(y+grid.rootCount[1]*z);
}

__device__ bool startsRoot(const GridGeometry& grid, MortonCode code) {
    const auto bits=3*(grid.unitLevel-kBaseLevel);
    return !(code & ((1ull<<bits)-1));
}

__global__ void replayRoots(OcTreeDeviceView old, surface::LbvhView bvh, std::uint8_t* replay) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=old.count) return;
    const auto code=old.codes[i];
    if (!startsRoot(old.grid,code)) return;
    replay[rootIndex(old.grid,code)] = old.levels[i]>kBaseLevel &&
        surface::boxIntersectsSurface(bvh,cellBox(old.grid,code,kBaseLevel));
}

// Evaluate each internal node at its leftmost descendant.
__global__ void markCollapses(OcTreeDeviceView old, feature::SizeFieldView field,
                              const std::uint8_t* replay, unsigned* mask) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=old.count) return;
    if (replay[rootIndex(old.grid,old.codes[i])]) return;
    unsigned bits = 0;
    for (int k = old.levels[i]-1; k >= kBaseLevel; --k) {
        if (old.codes[i] & (7ull << (3*(old.grid.unitLevel-k-1)))) break;
        // Only non-CUT roots reach this loop. Their children cannot
        // intersect either, so the centre alone decides the field split.
        bool cut = false;
        if (!fieldSplit(field,old.grid,old.codes[i],k,false,cut)) bits |= 1u<<k;
    }
    mask[i] = bits;
}

__global__ void survivingLevels(OcTreeDeviceView old, const unsigned* mask,
                                const std::uint8_t* replay, Level* levels) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= old.count) return;
    const auto code = old.codes[i];
    if (replay[rootIndex(old.grid,code)]) {
        levels[i] = startsRoot(old.grid,code) ? kBaseLevel : 0;
        return;
    }
    auto level = old.levels[i];
    for (int k = level-1; k >= kBaseLevel; --k) {
        const auto shift = 3*(old.grid.unitLevel-k);
        const auto anchor = (code >> shift) << shift;
        const auto first = anchor == code ? i : findLeaf(old.codes,old.count,anchor);
        if (mask[first] & (1u<<k)) level = anchor == code ? k : 0;
    }
    levels[i] = level;
}

__global__ void compactLayout(const unsigned* indices, unsigned count, OcTreeDeviceView old,
                              const Level* levels,
                              MortonCode* out, Level* depth, std::uint8_t* flags) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto j=indices[i];
    out[i] = old.codes[j];
    depth[i] = levels[j];
    // A root needs full classification. Elsewhere only surviving old
    // leaves need centre tests. A collapsed parent already passed one.
    flags[i] = levels[j]==kBaseLevel ? (LeafPending|LeafSurface) :
               (levels[j]==old.levels[j] ? LeafPending : LeafNone);
}

// Ordinary 2:1 violations start at level 3; CUT violations can start at 2.
// For a local repair, also seed existing CUT leaves: subdividing their CUT
// neighbors may have exposed new, coarser non-CUT leaves.
__global__ void initBalanceFront(
    const Level* levels,
    const std::uint8_t* flags,
    std::uint8_t flagMask,
    std::uint32_t count,
    std::uint8_t* state
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const bool cut = (flags[i] & LeafSurface) != 0;
        const bool selected = flagMask == 0 || (flags[i] & flagMask) != 0;
        state[i] = (cut && levels[i] > kBaseLevel) ||
                   (selected && levels[i] >= kBaseLevel + 2) ? 1 : 0;
    }
}

__global__ void updateSurfaceFlagsKernel(
    surface::LbvhView bvh,
    GridGeometry grid,
    const MortonCode* codes,
    const Level* levels,
    std::uint32_t count,
    std::uint8_t flagMask,
    std::uint8_t* flags
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || (flags[i] & flagMask) == 0 || (flags[i] & LeafSurface) == 0) {
        return;
    }
    if (surface::boxIntersectsSurface(bvh, cellBox(grid, codes[i], levels[i]))) {
        flags[i] |= LeafSurface;
    } else {
        flags[i] &= static_cast<std::uint8_t>(~LeafSurface);
    }
}

__global__ void clearFlagsKernel(std::uint32_t count, std::uint8_t mask, std::uint8_t* flags) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        flags[i] &= static_cast<std::uint8_t>(~mask);
    }
}

__global__ void setFlagsKernel(std::uint32_t count, std::uint8_t mask, std::uint8_t* flags) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        flags[i] |= mask;
    }
}

// One wavefront round: ordinary 2:1 on faces, and a stricter lower bound
// on non-CUT neighbors of CUT leaves, across faces and (IBM only) edges.
// Only coarser neighbors can violate either rule; dyadic alignment means
// one probe per face/edge suffices to find them.
__global__ void balanceFront(
    GridGeometry grid,
    const std::uint32_t* front,
    std::uint32_t frontCount,
    const MortonCode* codes,
    const Level* levels,
    const std::uint8_t* flags,
    std::uint32_t count,
    std::uint8_t* split,
    std::uint8_t* keep,
    const unsigned* targets=nullptr
) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= frontCount) {
        return;
    }
    const std::uint32_t i = front ? front[t] : t;
    const Level level = levels[i];
    std::uint32_t u[3];
    morton::decode(codes[i], u[0], u[1], u[2]);
    const std::uint32_t size = cellUnits(grid, level);
    const bool cut = (flags[i] & LeafSurface) != 0;

    // A coarser neighbor can only begin on the outer side of our
    // dyadic parent. A higher layer target may also force a same-level
    // sibling to split. Finer leaves always visit us in the reverse pass.
    const unsigned required=targets ? targets[i] : 0;
    if (required>level) split[i]=1;
    bool revisit=false;
    for (int axis=0;axis<3;++axis) {
        const int outer=(u[axis]&size)!=0;
        for (int pass=0;pass<1+int(required>level);++pass) {
            unsigned j;
            if (!faceNeighbor(grid,codes,count,u,size,axis,outer^pass,j)) continue;
            if (targets && targets[j]>level) split[i]=1;
            if (required>levels[j] || levels[j]+1<level ||
                (cut && levels[j]<level && !(flags[j]&LeafSurface))) {
                split[j]=1;
                revisit=true;
            }
            // A coarser CUT can later expose a non-CUT child.
            if (cut && levels[j]<level) revisit=true;
        }
    }
    // An edge probe crossing just one parent boundary would find the
    // same coarser cell as the corresponding face probe. Crossing no
    // boundary cannot reach one. Only one corner per axis pair remains.
    if (cut && !grid.overset && level>kBaseLevel) {
        for (int a=0;a<3;++a) {
            const int b=(a+1)%3;
            unsigned p[3]={u[0],u[1],u[2]};
            p[a]=u[a]&size ? u[a]+size : u[a]-1;
            p[b]=u[b]&size ? u[b]+size : u[b]-1;
            if (!grid.wrapIndex(p[a],grid.unitCount[a],a) ||
                !grid.wrapIndex(p[b],grid.unitCount[b],b)) continue;
            const auto j=findLeaf(codes,count,morton::encode(p[0],p[1],p[2]));
            if (levels[j]<level) {
                if (!(flags[j]&LeafSurface)) split[j]=1;
                revisit=true;
            }
        }
    }
    if (keep) keep[i] = revisit ? 1 : 0;
}

struct SplitOutput {
    MortonCode* codes;
    Level* levels;
    std::uint8_t* flags;
    std::uint8_t* state;
};

// The inclusive split rank is one-based for a split parent. Unsplit
// leaves move right by seven slots for each preceding split.
__global__ void scatterFamilies(OcTreeDeviceView tree, const std::uint8_t* split,
                                const std::uint8_t* keep, const unsigned* ranks,
                                surface::LbvhView bvh, SplitOutput out) {
    __shared__ unsigned parents[kBlockSize];
    const unsigned start=blockIdx.x*blockDim.x, i=start+threadIdx.x;
    const unsigned initial=start ? ranks[start-1] : 0;
    const unsigned count=ranks[start+min(tree.count-start,blockDim.x)-1]-initial;
    if (i<tree.count) {
        const unsigned rank=ranks[i];
        if (split[i]) {
            parents[rank-1-initial]=i;
        } else {
            const unsigned j=i+7u*rank;
            out.codes[j]=tree.codes[i];
            out.levels[j]=tree.levels[i];
            out.flags[j]=tree.flags[i];
            out.state[j]=keep && keep[i];
        }
    }
    __syncthreads();
    for (unsigned t=threadIdx.x;t<8u*count;t+=blockDim.x) {
        const unsigned f=t/8, p=parents[f], j=p+7u*(initial+f)+(t&7);
        const auto code=childCode(tree.grid,tree.codes[p],tree.levels[p],t&7);
        const auto level=static_cast<Level>(tree.levels[p]+1);
        const bool cut=(tree.flags[p]&LeafSurface) && (!bvh.triangleCount ||
            surface::boxIntersectsSurface(bvh,cellBox(tree.grid,code,level)));
        out.codes[j]=code;
        out.levels[j]=level;
        out.flags[j]=LeafFresh|LeafPending|(cut ? LeafSurface : LeafNone);
        out.state[j]=1;
    }
}

// ---------------------------------------------------------------------------
// Zone classification: lock-free union-find over the face adjacency of the
// non-cut leaves (the scheme of ECL-CC, Jaiganesh & Burtscher 2018).

struct IsOwnLabel {
    const std::uint32_t* labels;
    const std::uint8_t* flags;
    __device__ bool operator()(std::uint32_t i) const {
        return (flags[i] & LeafSurface) == 0 && labels[i] == i;
    }
};

struct IsZone {
    std::uint8_t zone;
    __host__ __device__ bool operator()(std::uint8_t value) const {
        return value == zone;
    }
};

__global__ void initLabels(std::uint32_t count, std::uint32_t* labels) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        labels[i] = i;
    }
}

// Pre-link each open cell to its smallest open face neighbor. Every arc
// descends in local index, so this initializes a forest without atomics.
__global__ void seedLocal(LocalGraph graph, const std::uint8_t* flags, unsigned* labels) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=graph.count) return;
    unsigned parent=i;
    if (!(flags[i]&LeafSurface)) {
        for (unsigned f=0; f<6; ++f) {
            const auto j=graph.neighbor(i,f);
            if (j<parent && !(flags[j]&LeafSurface)) parent=j;
        }
    }
    labels[i]=parent;
}

// Root of the set holding x, halving the path on the way. A parent is only
// ever replaced by one of its ancestors, so concurrent updates are benign.
// Labels are read with __ldcg (L2, bypassing the non-coherent L1): other
// threads keep hooking roots while this one walks the forest, and a stale
// L1 line could report a hooked node as a root.
__device__ std::uint32_t findRoot(std::uint32_t* labels, std::uint32_t x) {
    while (true) {
        const std::uint32_t parent = __ldcg(&labels[x]);
        if (parent == x) {
            return x;
        }
        const std::uint32_t grand = __ldcg(&labels[parent]);
        if (grand != parent) {
            labels[x] = grand;
        }
        x = parent;
    }
}

// Roots are hooked under the smaller index, which rules out cycles.
__device__ void uniteSets(std::uint32_t* labels, std::uint32_t a, std::uint32_t b) {
    while (true) {
        a = findRoot(labels, a);
        b = findRoot(labels, b);
        if (a == b) {
            return;
        }
        if (a < b) {
            const std::uint32_t t = a;
            a = b;
            b = t;
        }
        if (atomicCAS(&labels[a], a, b) == a) {
            return;
        }
    }
}

// Every face is visited from the finer side. The optional six-probe
// cache amortizes Morton lookup across multiple OverSet barrier passes.
template<bool verify, bool local = false>
__global__ void visitComponents(OcTreeDeviceView tree, const std::uint8_t* flags,
                                const unsigned* cache, unsigned* labels, unsigned* mismatches,
                                LocalGraph graph) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count || (flags[i] & LeafSurface)) return;
    unsigned u[3];
    if (!local && !cache) morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const auto size = local ? 0 : cellUnits(tree.grid, tree.levels[i]);
    for (int face = 0; face < 6; ++face) {
        unsigned j;
        if (local) {
            j = graph.neighbor(i,face);
            if (j == i) continue;
        } else if (cache) {
            j = cache[std::size_t(face) * tree.count + i];
            if (j == i) continue;
        } else if (!faceNeighbor(tree.grid, tree.codes, tree.count, u, size, face / 2, face % 2, j)) {
            continue;
        }
        if (flags[j] & LeafSurface) continue;
        if constexpr (verify) {
            if (labels[i] != labels[j]) atomicExch(mismatches, 1u);
        } else {
            if (local && __ldcg(labels+i)==__ldcg(labels+j)) continue;
            uniteSets(labels, i, j);
        }
    }
}

__global__ void flattenLabels(std::uint32_t count, std::uint32_t* labels) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        labels[i] = findRoot(labels, i);
    }
}

__global__ void assignZones(
    const std::uint8_t* flags,
    const std::uint32_t* labels,
    std::uint32_t count,
    std::uint32_t fluidLabel,
    std::uint8_t* zones
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    if ((flags[i] & LeafSurface) != 0) {
        zones[i] = mesh::CUT_ZONE;
    } else {
        zones[i] = labels[i] == fluidLabel ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
    }
}

std::uint32_t ceilLog2(std::uint32_t value) {
    std::uint32_t bits = 0;
    while ((1u << bits) < value) {
        ++bits;
    }
    return bits;
}

}  // namespace

OcTreeData::OcTreeData(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes) {
    buildBaseGrid(domain, baseSize, axes);
}

void OcTreeData::buildBaseGrid(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes) {
    buildGrid(domain, baseSize, false, axes);
}

void OcTreeData::buildOversetGrid(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes) {
    buildGrid(domain, baseSize, true, axes);
}

void OcTreeData::buildGrid(const Domain& domain, const mesh::Vec3d& baseSize, bool overset, PeriodicAxes axes) {
    if (unsigned(axes)>7) throw std::invalid_argument("invalid periodic axes");
    const double lo[3] = {domain.min.x, domain.min.y, domain.min.z};
    const double hi[3] = {domain.max.x, domain.max.y, domain.max.z};
    const double size[3] = {baseSize.x, baseSize.y, baseSize.z};
    const char* axisName = "xyz";

    GridGeometry grid;
    grid.overset = overset;
    grid.periodic = axes;
    std::uint32_t maxCount = 1;
    std::uint64_t rootTotal = 1;
    for (int a = 0; a < 3; ++a) {
        const double extent = hi[a] - lo[a];
        if (!(extent > 0.0) || !(size[a] > 0.0) || !std::isfinite(extent) ||
            !std::isfinite(size[a])) {
            throw std::invalid_argument(
                std::string("OcTreeData: invalid domain or base size along ") + axisName[a]
            );
        }
        // IBM uses Foundation convertDx (floor, then split evenly).
        // OverSet adds a low-end root for remainders of at least half a
        // spacing. Allow for division roundoff at the half-step threshold.
        const double ratio = extent / size[a];
        const double tol = 8.0 * std::numeric_limits<double>::epsilon() * ratio;
        const double count = std::max(1.0, std::floor(overset ? ratio + 0.5 + tol : ratio));
        if (count > static_cast<double>(1u << (morton::kBitsPerAxis - 1))) {
            throw std::invalid_argument("OcTreeData: too many base cells along one axis");
        }
        grid.origin[a] = lo[a];
        grid.upper[a] = hi[a];
        grid.rootCount[a] = static_cast<std::uint32_t>(count);
        grid.rootSize[a] = extent / count;
        if (overset) {
            const double dx = count == 1 ? extent : size[a];
            const double remainder = std::abs(ratio - count) <= tol ? 0.0 : extent - count * dx;
            grid.rootSize[a] = dx;
            // Share a short final spacing between both ends on a periodic
            // axis. Paired faces must see equal normal spacings at equal depth.
            const bool shortFirst=remainder<0. && !grid.isPeriodic(a);
            grid.firstRootSize[a] = dx + (shortFirst ? remainder : 0.5 * remainder);
            grid.lastRootSize[a] = dx + (shortFirst ? 0. : 0.5 * remainder);
        }
        maxCount = grid.rootCount[a] > maxCount ? grid.rootCount[a] : maxCount;
        rootTotal *= grid.rootCount[a];
    }
    if (rootTotal > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("OcTreeData: too many base cells");
    }
    // Base cells are level kBaseLevel; the integer lattice leaves room for
    // kBitsPerAxis - ceilLog2(maxCount) further splits.
    grid.unitLevel = kBaseLevel + morton::kBitsPerAxis - ceilLog2(maxCount);
    for (int a = 0; a < 3; ++a) {
        grid.unitCount[a] = grid.rootCount[a] * unitsPerRoot(grid);
    }
    grid_ = grid;

    const auto n = static_cast<std::uint32_t>(rootTotal);
    codes_.resizeDiscard(n);
    levels_.resizeDiscard(n);
    flags_.resizeDiscard(n);
    state_.resizeDiscard(n);
    zonesValid_ = false;
    buildRootCells<<<blocksFor(n), kBlockSize>>>(grid_, n, codes_.data());
    checkLaunch("buildRootCells");
    thrust::sort(thrust::device, codes_.data(), codes_.data() + n);
    levels_.fillBytes(kBaseLevel);
    flags_.fillBytes(0);
    state_.fillBytes(0);
    gpu::check(cudaDeviceSynchronize(), "OcTreeData::buildBaseGrid");
}

std::size_t OcTreeData::collectFront() {
    const std::size_t n = leafCount();
    front_.resizeDiscard(n);
    std::uint32_t* end = thrust::copy_if(
        thrust::device,
        thrust::counting_iterator<std::uint32_t>(0),
        thrust::counting_iterator<std::uint32_t>(static_cast<std::uint32_t>(n)),
        state_.data(),
        front_.data(),
        IsNonZero{}
    );
    const auto count = static_cast<std::size_t>(end - front_.data());
    front_.resizeDiscard(count);
    return count;
}

std::size_t OcTreeData::splitMarked(
    const std::uint8_t* split, const std::uint8_t* keep, surface::LbvhView bvh, unsigned limit
) {
    const std::size_t n = leafCount();
    if (n == 0) {
        return 0;
    }
    // The front has already been consumed on this stream. A prefix
    // of split counts fits in 32 bits even when the output would not.
    front_.resizeDiscard(n);
    if (split==split_.data()) {
        // Internal refinement and balance kernels already enforce their level caps.
        thrust::transform_inclusive_scan(thrust::device,split,split+n,front_.data(),
                                         IsSplit{},thrust::plus<unsigned>{});
    } else {
        const auto first=thrust::counting_iterator<unsigned>(0);
        thrust::transform_inclusive_scan(thrust::device,first,first+n,front_.data(),
                                         CheckedMark{split,levels_.data(),grid_.unitLevel},SplitSum{});
    }
    unsigned splits=0;
    gpu::check(cudaMemcpy(&splits,front_.data()+n-1,sizeof(splits),cudaMemcpyDeviceToHost),
               "read split count");
    if (splits==UINT32_MAX)
        throw std::invalid_argument("OcTreeData: cannot split a leaf at the Morton depth limit");
    const std::uint64_t total=n+7ull*splits;
    if (splits == 0) {
        return 0;
    }
    if (limit && total>limit) throw LeafLimit{};
    if (total > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("OcTreeData: leaf count exceeds 2^32 - 1");
    }

    nextCodes_.resizeDiscard(total);
    nextLevels_.resizeDiscard(total);
    nextFlags_.resizeDiscard(total);
    nextState_.resizeDiscard(total);
    const SplitOutput out{nextCodes_.data(),nextLevels_.data(),nextFlags_.data(),nextState_.data()};
    scatterFamilies<<<blocksFor(n),kBlockSize>>>(deviceView(),split,keep,front_.data(),bvh,out);
    checkLaunch("emit kept leaves and children");
    codes_.swap(nextCodes_);
    levels_.swap(nextLevels_);
    flags_.swap(nextFlags_);
    state_.swap(nextState_);
    zonesValid_ = false;
    return splits;
}

RefineStats OcTreeData::refineToSurface(
    const surface::SurfaceData& surface,
    Level targetLevel
) {
    if (targetLevel < kBaseLevel) {
        throw std::invalid_argument(
            "OcTreeData: target level must be >= " + std::to_string(kBaseLevel) +
            " (level 1 is the base grid)"
        );
    }
    if (targetLevel > grid_.unitLevel) {
        throw std::invalid_argument(
            "OcTreeData: target level " + std::to_string(targetLevel) +
            " exceeds the deepest representable level " +
            std::to_string(grid_.unitLevel)
        );
    }
    RefineStats stats;
    state_.fillBytes(1);  // every leaf is tested once
    while (true) {
        const std::size_t frontCount = collectFront();
        if (frontCount == 0) {
            break;
        }
        split_.resizeDiscard(leafCount());
        split_.fillBytes(0);
        classifySurfaceFront<<<blocksFor(frontCount), kBlockSize>>>(
            surface.view(),
            grid_,
            front_.data(),
            static_cast<std::uint32_t>(frontCount),
            codes_.data(),
            levels_.data(),
            targetLevel,
            flags_.data(),
            split_.data()
        );
        checkLaunch("classifySurfaceFront");
        ++stats.iterations;
        // Only the new children are tested in the next iteration.
        if (splitMarked(split_.data(), nullptr) == 0) {
            break;
        }
    }
    state_.fillBytes(0);
    clearFlags(LeafFresh | LeafPending);
    stats.leafCount = leafCount();
    stats.surfaceLeafCount = static_cast<std::size_t>(thrust::count_if(
        thrust::device, flags_.data(), flags_.data() + leafCount(), HasFlag{LeafSurface}
    ));
    gpu::check(cudaDeviceSynchronize(), "OcTreeData::refineToSurface");
    return stats;
}

RefineStats OcTreeData::refineToSizeField(const surface::SurfaceData& surface,
                                          const feature::SizeField& field, Level maxLevel) {
    if (maxLevel < kBaseLevel || maxLevel > grid_.unitLevel) {
        throw std::invalid_argument("OcTreeData: maxLevel outside representable levels");
    }
    const auto view = field.view();
    const auto bvh = surface.view();
    if (view.bvh.triangles != bvh.triangles || view.bvh.triangleCount != bvh.triangleCount) {
        throw std::invalid_argument("OcTreeData: size field belongs to a different surface");
    }
    const double longest = grid_.maxRootSize();
    if (view.hMax != longest || view.hMin != std::ldexp(longest, kBaseLevel - maxLevel)) {
        throw std::invalid_argument("OcTreeData: size field bounds disagree with grid and maxLevel");
    }
    if (leafCount() == 0) return {};
    if (thrust::count_if(thrust::device, levels_.data(), levels_.data() + leafCount(),
                         AboveLevel{maxLevel}) != 0) {
        throw std::invalid_argument("OcTreeData: existing leaf exceeds maxLevel");
    }

    zonesValid_ = false;  // Reclassification may change CUT even without splitting.
    state_.fillBytes(1);
    const auto balance = propagateBalance(bvh, &view, maxLevel);
    clearFlags(LeafFresh | LeafPending);
    const auto cutCount = thrust::count_if(thrust::device, flags_.data(),
                                           flags_.data() + leafCount(), HasFlag{LeafSurface});
    return {balance.rounds, leafCount(), static_cast<std::size_t>(cutCount)};
}

void AdaptiveLayout3D::fitField(OcTreeData& tree, const feature::SizeFieldView& field,
                                Level level, unsigned layers, bool protectedInterfaces) {
    previous_ = nullptr;
    if (!tree.leafCount() || !field.bvh.triangleCount || !level || level > tree.grid_.unitLevel)
        throw std::invalid_argument("invalid motion field or level");
    tree.zonesValid_ = false;
    if (!tree.grid_.overset) {
        const auto old = tree.deviceView();
        below_.resizeDiscard(old.count);
        tree.keep_.resizeDiscard(old.count);
        tree.front_.resizeDiscard(old.count);
        const auto* roots=old.grid.rootCount;
        tree.nextFlags_.resizeDiscard(roots[0]*roots[1]*roots[2]);
        auto* replay=tree.nextFlags_.data();
        replayRoots<<<blocksFor(old.count),kBlockSize>>>(old,field.bvh,replay);
        checkLaunch("classify moving CUT roots");
        auto first = thrust::counting_iterator<unsigned>(0);
        auto* ids = tree.front_.data();
        markCollapses<<<blocksFor(old.count),kBlockSize>>>(old,field,replay,below_.data());
        checkLaunch("check size-field parent requirements");
        survivingLevels<<<blocksFor(old.count),kBlockSize>>>(old,below_.data(),replay,tree.keep_.data());
        checkLaunch("mark size-field collapses");
        const auto n = thrust::copy_if(thrust::device,first,first+old.count,tree.keep_.data(),ids,IsNonZero{})-ids;
        tree.nextCodes_.resizeDiscard(n);
        tree.nextLevels_.resizeDiscard(n);
        tree.flags_.resizeDiscard(n);
        compactLayout<<<blocksFor(n),kBlockSize>>>(ids,n,old,tree.keep_.data(),
            tree.nextCodes_.data(),tree.nextLevels_.data(),tree.flags_.data());
        checkLaunch("compact size-field layout");
        tree.codes_.swap(tree.nextCodes_);
        tree.levels_.swap(tree.nextLevels_);
        preserveInput(tree);
        tree.state_.resizeDiscard(n);
    }
    // OverSet starts from its protected wall/Top layout. Only add the
    // physical wall field outside the interface band. IBM rechecks layers
    // after field-driven refinement, just like the static path.
    if (protectedInterfaces && tree.grid_.overset) {
        interiorFront<<<blocksFor(tree.leafCount()),kBlockSize>>>(tree.leafCount(),tree.levels_.data(),
            level,tree.flags_.data(),tree.state_.data());
        checkLaunch("keep exact wall and Top flags");
    } else tree.state_.fillBytes(1);
    tree.propagateBalance(field.bvh,&field,level,!tree.grid_.overset || protectedInterfaces);
    if (!tree.grid_.overset && layers) {
        // Each field pass clears Pending as it checks a leaf. Layer repair
        // classifies its new children exactly, but only those children may
        // still need a field split. No other leaf changed within the frame.
        while (tree.refineLayerView(field.bvh,layers,level).splitCount) {
            if (!tree.propagateBalance(field.bvh,&field,level,true).splitCount) break;
        }
    }
    tree.clearFlags(LeafFresh|LeafPending);
}

BalanceStats OcTreeData::balance() {
    const std::size_t n = leafCount();
    if (n == 0) {
        return {};
    }
    initBalanceFront<<<blocksFor(n), kBlockSize>>>(
        levels_.data(), flags_.data(), 0, static_cast<std::uint32_t>(n), state_.data()
    );
    checkLaunch("initBalanceFront");
    BalanceStats stats = propagateBalance();
    clearFlags(LeafFresh | LeafPending);
    return stats;
}

BalanceStats OcTreeData::refineCutLayers(const surface::SurfaceData& surface, unsigned layers) {
    return refineLayerView(surface.view(),layers);
}

BalanceStats OcTreeData::refineLayerView(surface::LbvhView bvh, unsigned layers, Level fieldLimit,
                                        unsigned limit) {
    const bool afterField=fieldLimit!=0;
    BalanceStats stats;
    stats.leafCount = leafCount();
    if (layers == 0 || leafCount() == 0) return stats;
    zonesValid_ = false;
    while (true) {
        const auto n = leafCount();
        // Neither active-front indices nor component labels are live
        // during layer repair. The scan reuses front_ after these reads.
        front_.resizeDiscard(n);
        if (layers>1) labels_.resizeDiscard(n);
        auto* targets=front_.data();
        auto* next=labels_.data();
        split_.resizeDiscard(n);
        initializeCutLevels<<<blocksFor(n),kBlockSize>>>(deviceView(),bvh,
            afterField ? nullptr : flags_.data(),targets,split_.data(),afterField ? state_.data() : nullptr,
            fieldLimit);
        checkLaunch("initializeCutLevels");
        for (std::size_t layer=1;layer<std::min<std::size_t>(layers,n);++layer) {
            gpu::check(cudaMemcpy(next,targets,n*sizeof(unsigned),cudaMemcpyDeviceToDevice),
                       "copy CUT layer targets");
            propagateCutLevels<<<blocksFor(n),kBlockSize>>>(deviceView(),targets,next);
            checkLaunch("propagateCutLevels");
            std::swap(targets,next);
        }
        balanceFront<<<blocksFor(n),kBlockSize>>>(grid_,nullptr,n,
            codes_.data(),levels_.data(),flags_.data(),n,split_.data(),nullptr,targets);
        checkLaunch("CUT layer balance");
        ++stats.rounds;
        const auto splits = splitMarked(split_.data(), nullptr, bvh, limit);
        if (splits == 0) break;
        stats.splitCount += splits;
    }
    if (!afterField) {
        state_.fillBytes(0);
        clearFlags(LeafFresh | LeafPending);
    }
    stats.leafCount = leafCount();
    gpu::check(cudaDeviceSynchronize(), "OcTreeData::refineCutLayers");
    return stats;
}

BalanceStats OcTreeData::balanceFrom(std::uint8_t flagMask, const surface::SurfaceData& surface) {
    const std::size_t n = leafCount();
    if (n == 0 || flagMask == 0) {
        return {};
    }
    initBalanceFront<<<blocksFor(n), kBlockSize>>>(
        levels_.data(), flags_.data(), flagMask, static_cast<std::uint32_t>(n), state_.data()
    );
    checkLaunch("initBalanceFront");
    return propagateBalance(surface.view());
}

BalanceStats OcTreeData::propagateBalance(surface::LbvhView bvh,
                                          const feature::SizeFieldView* field, Level maxLevel,
                                          bool pendingOnly, unsigned limit) {
    BalanceStats stats;
    while (true) {
        const std::size_t frontCount = collectFront();
        if (frontCount == 0) {
            break;
        }
        const std::size_t count = leafCount();
        split_.resizeDiscard(count);
        split_.fillBytes(0);
        if (field != nullptr) {
            // Finish classification before balance reads neighboring flags.
            applySizeFieldFront<<<blocksFor(frontCount), kBlockSize>>>(
                *field, deviceView(), front_.data(), static_cast<std::uint32_t>(frontCount),
                maxLevel, !pendingOnly && stats.rounds == 0, flags_.data(), split_.data());
            checkLaunch("applySizeFieldFront");
        }
        keep_.resizeDiscard(count);
        keep_.fillBytes(0);
        balanceFront<<<blocksFor(frontCount), kBlockSize>>>(
            grid_,
            front_.data(),
            static_cast<std::uint32_t>(frontCount),
            codes_.data(),
            levels_.data(),
            flags_.data(),
            static_cast<std::uint32_t>(count),
            split_.data(),
            keep_.data()
        );
        checkLaunch("balanceFront");
        ++stats.rounds;
        // The field kernel classifies children before the next balance round.
        // Region repair has no field kernel, so scatter must classify them.
        const std::size_t splits = splitMarked(split_.data(), keep_.data(),
                                               field ? surface::LbvhView{} : bvh,limit);
        if (splits == 0) {
            break;
        }
        stats.splitCount += splits;
    }
    state_.fillBytes(0);
    stats.leafCount = leafCount();
    gpu::check(cudaDeviceSynchronize(), "OcTreeData::balance");
    return stats;
}

std::size_t OcTreeData::splitLeaves(const std::uint8_t* split) {
    if (!split && leafCount()) throw std::invalid_argument("OcTreeData: missing device split mask");
    const std::size_t splits = splitMarked(split, nullptr);
    state_.fillBytes(0);
    return splits;
}

void OcTreeData::updateSurfaceFlags(const surface::SurfaceData& surface, std::uint8_t flagMask) {
    const std::size_t n = leafCount();
    if (n == 0) {
        return;
    }
    updateSurfaceFlagsKernel<<<blocksFor(n), kBlockSize>>>(
        surface.view(), grid_, codes_.data(), levels_.data(),
        static_cast<std::uint32_t>(n), flagMask, flags_.data()
    );
    checkLaunch("updateSurfaceFlags");
}

void OcTreeData::setFlags(std::uint8_t mask) {
    const std::size_t n = leafCount();
    if (n == 0) {
        return;
    }
    setFlagsKernel<<<blocksFor(n), kBlockSize>>>(static_cast<std::uint32_t>(n), mask, flags_.data());
    checkLaunch("setFlags");
}

void OcTreeData::clearFlags(std::uint8_t mask) {
    const std::size_t n = leafCount();
    if (n == 0) {
        return;
    }
    clearFlagsKernel<<<blocksFor(n), kBlockSize>>>(static_cast<std::uint32_t>(n), mask, flags_.data());
    checkLaunch("clearFlags");
}

std::uint32_t OcTreeData::locateSeed(const mesh::Vec3d& seed) const {
    if (!leafCount()) throw std::logic_error("OcTreeData: locateSeed needs a base grid");
    const auto n = leafCount();
    MortonCode seedCode;
    if (!pointCode(grid_,seed,seedCode))
        throw std::invalid_argument("OcTreeData: the seed point lies outside the domain");
    const MortonCode* upper = thrust::upper_bound(
        thrust::device, codes_.data(), codes_.data() + n, seedCode
    );
    const auto seedLeaf = static_cast<std::size_t>(upper - codes_.data()) - 1;
    return static_cast<std::uint32_t>(seedLeaf);
}

const std::uint32_t* OcTreeData::labelComponents(const std::uint8_t* barriers,
                                                 const std::uint32_t* faceCache) {
    return labelGraph(barriers,faceCache,nullptr);
}

const std::uint32_t* OcTreeData::labelGraph(const std::uint8_t* barriers,
                                           const std::uint32_t* faceCache, const LocalGraph* local) {
    if (!leafCount() || !barriers) throw std::invalid_argument("missing leaves or barriers");
    const auto n = local ? local->count : leafCount();
    auto view = deviceView();
    view.count = n;
    const auto count = static_cast<std::uint32_t>(n);
    labels_.resizeDiscard(n);
    if (local) {
        seedLocal<<<blocksFor(n), kBlockSize>>>(*local,barriers,labels_.data());
        checkLaunch("initialize local face links");
        flattenLabels<<<blocksFor(n), kBlockSize>>>(count,labels_.data());
    } else initLabels<<<blocksFor(n), kBlockSize>>>(count, labels_.data());
    checkLaunch("initLabels");
    // Union passes until no adjacent non-cut pair has different labels.
    // One pass normally suffices; the check makes the result independent of
    // how concurrent hooks interleave.
    gpu::DeviceArray<std::uint32_t> mismatches(1);
    for (int pass = 0;; ++pass) {
        if (local) visitComponents<false,true><<<blocksFor(n), kBlockSize>>>(
            view, barriers, nullptr, labels_.data(), nullptr,*local);
        else visitComponents<false><<<blocksFor(n), kBlockSize>>>(
            view, barriers, faceCache, labels_.data(), nullptr,{});
        checkLaunch("uniteFaceNeighbors");
        flattenLabels<<<blocksFor(n), kBlockSize>>>(count, labels_.data());
        checkLaunch("flattenLabels");
        mismatches.fillBytes(0);
        if (local) visitComponents<true,true><<<blocksFor(n), kBlockSize>>>(
            view, barriers, nullptr, labels_.data(), mismatches.data(),*local);
        else visitComponents<true><<<blocksFor(n), kBlockSize>>>(
            view, barriers, faceCache, labels_.data(), mismatches.data(),{});
        checkLaunch("countSplitPairs");
        if (mismatches.download()[0] == 0) {
            break;
        }
        if (pass == 32) {
            throw std::runtime_error("OcTreeData: zone union-find did not converge");
        }
    }

    return labels_.data();
}

ZoneStats OcTreeData::classifyZones(const mesh::Vec3d& seed) {
    const std::size_t n = leafCount();
    if (n == 0) {
        throw std::logic_error("OcTreeData: classifyZones needs a base grid");
    }
    const auto count = static_cast<std::uint32_t>(n);

    const auto seedLeaf = locateSeed(seed);
    std::uint8_t seedFlags = 0;
    gpu::check(
        cudaMemcpy(&seedFlags, flags_.data() + seedLeaf, sizeof(seedFlags), cudaMemcpyDeviceToHost),
        "read seed flags"
    );
    if ((seedFlags & LeafSurface) != 0) {
        throw std::invalid_argument(
            "OcTreeData: the seed point lies in a cell cut by the surface; "
            "move it at least one cell away from the surface"
        );
    }

    labelComponents(flags_.data());
    std::uint32_t fluidLabel = 0;
    gpu::check(
        cudaMemcpy(&fluidLabel, labels_.data() + seedLeaf, sizeof(fluidLabel), cudaMemcpyDeviceToHost),
        "read seed label"
    );
    zones_.resizeDiscard(n);
    assignZones<<<blocksFor(n), kBlockSize>>>(
        flags_.data(), labels_.data(), count, fluidLabel, zones_.data()
    );
    checkLaunch("assignZones");
    zonesValid_ = true;

    ZoneStats stats;
    const std::uint8_t* zones = zones_.data();
    stats.fluidCount = static_cast<std::size_t>(
        thrust::count_if(thrust::device, zones, zones + n, IsZone{mesh::FLUID_ZONE})
    );
    stats.cutCount = static_cast<std::size_t>(
        thrust::count_if(thrust::device, zones, zones + n, IsZone{mesh::CUT_ZONE})
    );
    stats.geomCount = n - stats.fluidCount - stats.cutCount;
    stats.componentCount = static_cast<std::size_t>(thrust::count_if(
        thrust::device,
        thrust::counting_iterator<std::uint32_t>(0),
        thrust::counting_iterator<std::uint32_t>(count),
        IsOwnLabel{labels_.data(), flags_.data()}
    ));
    gpu::check(cudaDeviceSynchronize(), "OcTreeData::classifyZones");
    return stats;
}

OcTreeDeviceView OcTreeData::deviceView() const noexcept {
    OcTreeDeviceView view;
    view.codes = codes_.data();
    view.levels = levels_.data();
    view.flags = flags_.data();
    view.zones = zonesValid_ ? zones_.data() : nullptr;
    view.count = static_cast<std::uint32_t>(leafCount());
    view.grid = grid_;
    return view;
}

OcTreeHostData OcTreeData::download() const {
    OcTreeHostData host;
    host.codes = codes_.download();
    host.levels = levels_.download();
    host.flags = flags_.download();
    if (zonesValid_) {
        host.zones = zones_.download();
    }
    return host;
}

}  // namespace octree
