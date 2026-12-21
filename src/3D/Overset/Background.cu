#include "Overset.hpp"
#include "Coverage.cuh"
#include "OctreeNeighbors.cuh"
#include "OcTreeVtuWriter.hpp"
#include "SizeField.hpp"

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace overset {
namespace {
using gpu::DeviceArray;
using octree::OcTreeDeviceView;
using surface::BoxD;
using surface::LbvhView;
using Byte = std::uint8_t;
constexpr unsigned threads = 128;
unsigned gridSize(std::size_t n) { return (n + threads - 1) / threads; }

struct Tag {
    unsigned wall, top, patch;
};

struct Surfaces {
    LbvhView tree;
    const unsigned* ids;
    const Tag* tags;
};

struct Hit {
    unsigned wall = 0;
    unsigned top = 0;
    bool multiple = false;
    bool multipleWalls = false;
    bool seam = false;
    bool coincident = false;
};

// The two surfaces share one BVH but retain independent block ownership.
// A top touched by several blocks is a barrier for every embedded search.
__device__ Hit contacts(Surfaces s, const BoxD& box) {
    const auto query = surface::toBoxF(box);
    const int base = s.tree.triangleCount - 1;
    int stack[surface::kLbvhStackSize], n = 0;
    stack[n++] = 0;
    Hit hit;
    unsigned patch = 0;
    while (n) {
        const int node = stack[--n];
        if (!surface::overlaps(s.tree.boxes[node], query)) continue;
        if (node < base) {
            stack[n++] = s.tree.left[node];
            stack[n++] = s.tree.right[node];
            continue;
        }
        if (!surface::triangleIntersectsBox(s.tree.triangles[node-base], box)) continue;
        const auto tag = s.tags[s.ids[node-base]];
        if (tag.top) {
            hit.multiple |= hit.top && hit.top != tag.top;
            if (!hit.top || tag.top < hit.top) hit.top = tag.top;
        } else {
            hit.multipleWalls |= hit.wall && hit.wall != tag.wall;
            hit.seam |= hit.multipleWalls || (hit.wall && patch != tag.patch);
            hit.wall = tag.wall;
            patch = tag.patch;
        }
    }
    // In crowded cells compare owners explicitly rather than assuming that
    // the last wall and the first top belong to the same block.
    if (hit.wall && hit.top && !hit.multipleWalls) {
        hit.coincident = hit.wall == hit.top;
        if (!hit.coincident && hit.multiple) {
            stack[n++] = 0;
            while (n) {
                const int node = stack[--n];
                if (!surface::overlaps(s.tree.boxes[node], query)) continue;
                if (node < base) {
                    stack[n++] = s.tree.left[node];
                    stack[n++] = s.tree.right[node];
                } else if (s.tags[s.ids[node-base]].top == hit.wall &&
                           surface::triangleIntersectsBox(s.tree.triangles[node-base], box)) {
                    hit.coincident = true;
                    break;
                }
            }
        }
    }
    return hit;
}

__device__ double minSide(const BoxD& b) {
    return fmin(b.hi[0]-b.lo[0], fmin(b.hi[1]-b.lo[1], b.hi[2]-b.lo[2]));
}

struct Volumes {
    LbvhView tree;
    const unsigned* ids;
    const BoxD* bounds;
};

__device__ bool needsResolution(Volumes v, const BoxD& box) {
    const auto query = surface::toBoxF(box);
    const double threshold = 2 * minSide(box);
    const int base = v.tree.triangleCount - 1;
    int stack[surface::kLbvhStackSize], n = 0;
    stack[n++] = 0;
    while (n) {
        const int node = stack[--n];
        if (!surface::overlaps(v.tree.boxes[node], query)) continue;
        if (node < base) {
            stack[n++] = v.tree.left[node];
            stack[n++] = v.tree.right[node];
            continue;
        }
        const auto& cell = v.bounds[v.ids[node-base]];
        if (minSide(cell) >= threshold) continue;
        bool overlap = true;
        for (int a = 0; a < 3; ++a) {
            overlap &= cell.lo[a] <= box.hi[a] && box.lo[a] <= cell.hi[a];
        }
        if (overlap) return true;
    }
    return false;
}

__global__ void markRefinement(OcTreeDeviceView tree, Surfaces surfaces, Volumes cells,
                               Refinement opt, feature::SizeFieldView field,
                               Byte* flags, Byte* split) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    split[i] = 0;
    if (!(flags[i] & octree::LeafPending)) return;
    flags[i] &= ~(octree::LeafPending | octree::LeafSurface);
    const unsigned level = tree.levels[i];
    const auto box = octree::cellBox(tree.grid, tree.codes[i], tree.levels[i]);
    if (level < opt.level && needsResolution(cells, box)) {
        split[i] = 1;
        return;
    }
    const Hit hit = contacts(surfaces, box);
    if (hit.wall || hit.top) flags[i] |= octree::LeafSurface;
    if ((hit.coincident && level < opt.level + opt.extra) ||
        (hit.seam && level < opt.level + opt.seamExtra && level < tree.grid.unitLevel)) {
        split[i] = 1;
        return;
    }
    if (field.bvh.triangleCount && level < opt.level) {
        const double edge = octree::longestEdge(tree.grid, tree.codes[i], tree.levels[i]);
        if (hit.wall) {
            bool cut = false;
            if (edge > field.onSurfaceInBox(box, cut)) split[i] = 1;
            for (int c = 0; c < 8 && !split[i]; ++c) {
                const double p[] = {c & 1 ? box.hi[0] : box.lo[0], c & 2 ? box.hi[1] : box.lo[1],
                                    c & 4 ? box.hi[2] : box.lo[2]};
                split[i] = field.requiresSplit(p, edge);
            }
        } else {
            const double p[] = {(box.lo[0]+box.hi[0])*0.5, (box.lo[1]+box.hi[1])*0.5,
                                (box.lo[2]+box.hi[2])*0.5};
            split[i] = field.requiresSplit(p, edge);
        }
    }
}

void appendSurface(mesh::Geometry& all, std::vector<Tag>& tags, const mesh::MeshIR& input,
                   unsigned block, bool top) {
    const auto& g = input.geometry;
    if (g.triangles.empty()) throw std::invalid_argument(top ? "missing explicit Top" : "empty wall");
    if (g.positions.size() > UINT32_MAX - all.positions.size()) throw std::length_error("too many points");
    const unsigned offset = all.positions.size();
    all.positions.insert(all.positions.end(), g.positions.begin(), g.positions.end());
    const auto& patches = input.attributes.region_ids;
    for (std::size_t i = 0; i < g.triangles.size(); ++i) {
        auto [a,b,c] = g.triangles[i];
        if (std::max({a,b,c}) >= g.positions.size()) throw std::invalid_argument("invalid surface index");
        all.triangles.push_back({a+offset,b+offset,c+offset});
        tags.push_back({top ? 0u : block, top ? block : 0u, patches.empty() ? 0u : patches.at(i)});
    }
}

void appendVolume(std::vector<BoxD>& bounds, const Volume& v) {
    if (v.types.empty() || v.offsets.size() != v.types.size()+1 || v.offsets.front() != 0 ||
        v.offsets.back() != v.connectivity.size()) throw std::invalid_argument("invalid near-wall volume");
    for (std::size_t i = 0; i < v.types.size(); ++i) {
        const unsigned type = v.types[i];
        const unsigned nodes = type == 12 ? 8 : type == 29 ? 27 : type == 10 ? 4 : type == 24 ? 10 : 0;
        if (!nodes || v.offsets[i+1] - v.offsets[i] != nodes) {
            throw std::invalid_argument("unsupported near-wall element");
        }
        BoxD box;
        for (unsigned j = 0; j < (nodes == 4 || nodes == 10 ? 4u : 8u); ++j) {
            const auto& p = v.points.at(v.connectivity.at(v.offsets[i]+j));
            const double x[] = {p.x,p.y,p.z};
            for (int a=0; a<3; ++a) {
                if (!std::isfinite(x[a])) throw std::invalid_argument("invalid near-wall coordinate");
                box.lo[a] = j ? std::min(box.lo[a], x[a]) : x[a];
                box.hi[a] = j ? std::max(box.hi[a], x[a]) : x[a];
            }
        }
        for (int a=0; a<3; ++a) {
            if (box.lo[a] >= box.hi[a]) throw std::invalid_argument("degenerate near-wall cell");
        }
        bounds.push_back(box);
    }
}

enum State : Byte { Solid, Cut, Residual, Outer, Top, Embedded };

__global__ void indexLeaves(OcTreeDeviceView tree, Surfaces surfaces, Hit* hits,
                            unsigned* neighbors, Byte* blocked, unsigned* conflict) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    Hit hit;
    if (tree.flags[i] & octree::LeafSurface) {
        hit = contacts(surfaces, octree::cellBox(tree.grid, tree.codes[i], tree.levels[i]));
        if (hit.coincident || hit.multipleWalls) atomicMin(conflict, i);
    }
    hits[i] = hit;
    blocked[i] = hit.wall != 0;
    unsigned u[3];
    morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const auto size = octree::cellUnits(tree.grid, tree.levels[i]);
    for (int face = 0; face < 6; ++face) {
        unsigned j = i;
        octree::faceNeighbor(tree.grid, tree.codes, tree.count, u, size, face/2, face%2, j);
        neighbors[std::size_t(face)*tree.count+i] = j;
    }
}

__global__ void markSeeds(unsigned n, const unsigned* indices, const unsigned* labels,
                          const Hit* hits, unsigned* selected, unsigned* invalid) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned leaf = indices[i];
    if (hits[leaf].wall || hits[leaf].top) atomicMin(invalid, i);
    atomicExch(selected + labels[leaf], 1u);
}

__global__ void classify(unsigned n, const Hit* hits, const unsigned* labels,
                         const unsigned* selected, Byte* blocked, Byte* state, bool exterior) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!exterior) {
        if (hits[i].wall) state[i] = Cut;
        else if (!selected[labels[i]]) state[i] = Solid;
        else state[i] = hits[i].top ? Top : Residual;
        blocked[i] = state[i] != Residual;
    } else if (state[i] == Residual && selected[labels[i]]) {
        state[i] = Outer;
    }
}

__global__ void embeddedBarriers(unsigned n, const Hit* hits, const Byte* state,
                                 unsigned block, Byte* blocked) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Other blocks' single tops are transparent. Never change the input
    // partition between floods: the union is taken only at the end.
    const bool transparent = state[i] == Top && !hits[i].multiple && hits[i].top != block;
    blocked[i] = state[i] != Residual && !transparent;
}

__global__ void markWallNeighbors(unsigned n, const Hit* hits, const Byte* state,
                                  unsigned block, const unsigned* neighbors,
                                  const unsigned* labels, unsigned* selected) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (state[i] != Cut && state[i] != Residual)) return;
    // Visit from both directions: a coarse probe sees only one fine neighbor.
    for (int f=0; f<6; ++f) {
        const unsigned j = neighbors[std::size_t(f)*n+i];
        if (hits[i].wall == block && state[j] == Residual) atomicExch(selected + labels[j], 1u);
        if (hits[j].wall == block && state[i] == Residual) atomicExch(selected + labels[i], 1u);
    }
}

__global__ void recordEmbedded(unsigned n, const unsigned* labels, const unsigned* selected,
                               const Byte* blocked, Byte* embedded) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !blocked[i] && selected[labels[i]]) embedded[i] = 1;
}

// Unsplit leaves retain these two flags across partial-face repair passes.
// splitMarked gives new children fresh flags, invalidating the parent's proof.
constexpr Byte kChecked = 1u << 3;
constexpr Byte kCovered = 1u << 4;

// Topology can leave a pocket between overlapping Top surfaces, including
// two sheets in the same block. Only remove it when the volume union covers
// the entire box. Keep the overlap layer where a Top is exactly grid-aligned.
__global__ void checkCoverage(OcTreeDeviceView tree, Volumes volumes, coverage::View elements,
                              const Byte* state, Byte* embedded, unsigned* removed, Byte* flags) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count || embedded[i] || (state[i] != Residual && state[i] != Top)) return;
    if (flags[i] & kChecked) {
        if (flags[i] & kCovered) {
            embedded[i] = 1;
            atomicAdd(removed, 1u);
        }
        return;
    }
    flags[i] |= kChecked;
    auto box = octree::cellBox(tree.grid, tree.codes[i], tree.levels[i]);
    if (state[i] == Top) {
        for (int a = 0; a < 3; ++a) {
            box.lo[a] = nextafter(box.lo[a], -CUDART_INF);
            box.hi[a] = nextafter(box.hi[a], CUDART_INF);
        }
    }
    if (coverage::covered(elements, volumes.tree, volumes.ids, volumes.bounds, box)) {
        flags[i] |= kCovered;
        embedded[i] = 1;
        atomicAdd(removed, 1u);
    }
}

__global__ void finish(unsigned n, const Hit* hits, Byte* state, const Byte* embedded,
                       unsigned* owners, unsigned* hasTop) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (embedded[i]) state[i] = Embedded;
    else if (state[i] == Residual) state[i] = Outer;
    owners[i] = state[i] == Top ? hits[i].top : 0;
    if (owners[i]) atomicExch(hasTop, 1u);
}

struct Retained {
    __device__ bool operator()(Byte s) const { return s == Outer || s == Top; }
};

__device__ bool holeNeighbor(OcTreeDeviceView tree, const Byte* state, const Hit* hits,
                             unsigned i, unsigned block) {
    return (state[i] == Cut && hits[i].wall == block) ||
           (state[i] == Embedded && !(tree.flags[i] & (octree::LeafSurface | kCovered)));
}

// A single Foundation face cannot be partly nonconformal and partly
// OverSet. Gather quadrant occupancy from the fine side, two bits per face.
// Bits 12..19 identify virtual children touching a fine hole neighbor.
__global__ void faceOccupancy(OcTreeDeviceView tree, const unsigned* neighbors,
                              const Byte* state, const Hit* hits, unsigned* masks) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto bit = Retained{}(state[i]) ? 1u : 2u;
    for (int face = 0; face < 6; ++face) {
        const unsigned j = neighbors[std::size_t(face)*tree.count + i];
        if (tree.levels[i] > tree.levels[j] && Retained{}(state[j])) {
            unsigned mask = bit << (2*face);
            if (state[j] == Top && holeNeighbor(tree, state, hits, i, hits[j].top)) {
                // Across this face only the normal bit of the Morton child changes.
                const unsigned shift = 3u*(tree.grid.unitLevel-tree.levels[i]);
                const unsigned child = ((tree.codes[i] >> shift) & 7u) ^ (1u << (face/2));
                mask |= 1u << (12+child);
            }
            atomicOr(masks+j, mask);
        }
    }
}

__global__ void markPartialFaces(unsigned n, unsigned* masks, Byte* split, Byte* seeds,
                                 unsigned* queue, unsigned* count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    split[i] = (masks[i] & (masks[i] >> 1) & 0x555u) != 0;
    seeds[i] = static_cast<Byte>(masks[i] >> 12);
    masks[i] = split[i]; // Reuse the occupancy word for atomic queue membership.
    if (split[i]) queue[atomicAdd(count, 1u)] = i;
}

// Morton child bits on each parent face, in xmin..zmax order.
__device__ unsigned faceChildren(int face) {
    constexpr unsigned masks[] = {0x55, 0xaa, 0x33, 0xcc, 0x0f, 0xf0};
    return masks[face];
}

// A split Top cell can expose another mixed face along the same Top.
// Preview one child level without changing the tree. Only propagate across
// equal-level faces with both a Top child and a child connected to the hole.
// The actual split, balance and complete partition still run afterwards.
__global__ void extendPartialFaces(OcTreeDeviceView tree, LbvhView surfaces,
                                   const unsigned* neighbors, const Byte* state,
                                   const Hit* hits, const Byte* seeds, unsigned* marked, Byte* split,
                                   unsigned* queue, unsigned first, unsigned end, unsigned* count) {
    const std::size_t t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t/8 >= end-first) return;
    const unsigned i = queue[first+t/8];
    if (state[i] != Top || hits[i].multiple) return;
    const auto level = tree.levels[i];
    unsigned inside = seeds[i];
    for (int face = 0; face < 6; ++face) {
        const unsigned j = neighbors[std::size_t(face)*tree.count+i];
        if (tree.levels[j] <= level && holeNeighbor(tree, state, hits, j, hits[i].top)) {
            inside |= faceChildren(face);
        }
    }
    if (!inside) return;
    // Eight consecutive lanes test one parent. All early exits above are
    // uniform within that group, including the last, partially filled warp.
    const unsigned c = t%8;
    const auto code = octree::childCode(tree.grid, tree.codes[i], level, c);
    const bool hit = surface::boxIntersectsSurface(surfaces, octree::cellBox(tree.grid, code, level+1));
    const unsigned shift = (threadIdx.x % 32u) & ~7u;
    const unsigned top = (__ballot_sync(0xffu << shift, hit) >> shift) & 0xffu;
    if (c) return;
    inside &= ~top;
    if (!inside) return;
    for (int face = 0; face < 6; ++face) {
        const auto mask = faceChildren(face);
        if (!(inside & mask) || !(top & mask)) continue;
        const unsigned j = neighbors[std::size_t(face)*tree.count+i];
        if (tree.levels[j] == level && state[j] == Top && !hits[j].multiple &&
            hits[j].top == hits[i].top && !atomicExch(marked+j, 1u)) {
            split[j] = 1;
            queue[atomicAdd(count, 1u)] = j;
        }
    }
}

__global__ void packNeighbors(unsigned n, const unsigned* neighbors, unsigned count,
                              const unsigned* active, unsigned* packed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    for (int f = 0; f < 6; ++f) packed[6ull*i+f] = neighbors[std::size_t(f)*n+active[i]];
}

std::optional<Background> partition(octree::OcTreeData& tree, Surfaces surfaces, unsigned blockCount,
                     const std::vector<mesh::Vec3d>& seeds, bool cacheDmhNeighbors,
                     Volumes volumes, coverage::View elements, Timings& times) {
    StageClock clock;
    ++times.partitions;
    const auto n = tree.leafCount();
    const auto grid = gridSize(n);
    DeviceArray<Hit> hits(n);
    DeviceArray<unsigned> neighbors(6*n), selected(n), invalid(1), indices;
    DeviceArray<Byte> barriers(n), state(n), embedded(n);
    invalid.fillBytes(0xff);
    indexLeaves<<<grid, threads>>>(tree.deviceView(), surfaces, hits.data(), neighbors.data(),
                                   barriers.data(), invalid.data());
    gpu::check(cudaGetLastError(), "index OverSet leaves");
    const auto conflict = invalid.download()[0];
    if (conflict != UINT32_MAX) {
        throw std::runtime_error("unresolved wall/Top or multiple wall blocks in leaf " + std::to_string(conflict) +
                                 "; check geometry, --level and extra refinement levels");
    }
    std::vector<unsigned> seedIds;
    for (const auto& p : seeds) seedIds.push_back(tree.locateSeed(p));
    indices.upload(seedIds);
    clock.record(times.adjacency);
    const unsigned* labels = nullptr;
    for (bool exterior : {false, true}) {
        labels = tree.labelComponents(barriers.data(), neighbors.data());
        selected.fillBytes(0);
        markSeeds<<<gridSize(seeds.size()), threads>>>(seeds.size(), indices.data(), labels,
                                                       hits.data(), selected.data(), invalid.data());
        if (!exterior && invalid.download()[0] != UINT32_MAX) {
            throw std::invalid_argument("OverSet seed intersects a wall or Top");
        }
        classify<<<grid, threads>>>(n, hits.data(), labels, selected.data(), barriers.data(),
                                    state.data(), exterior);
        gpu::check(cudaGetLastError(), "classify OverSet background");
    }
    embedded.fillBytes(0);
    for (unsigned b=1; b<=blockCount; ++b) {
        // Single-block residuals already have the correct component labels.
        if (blockCount > 1) {
            embeddedBarriers<<<grid, threads>>>(n, hits.data(), state.data(), b, barriers.data());
            labels = tree.labelComponents(barriers.data(), neighbors.data());
        }
        selected.fillBytes(0);
        markWallNeighbors<<<grid, threads>>>(n, hits.data(), state.data(), b, neighbors.data(),
                                             labels, selected.data());
        recordEmbedded<<<grid, threads>>>(n, labels, selected.data(), barriers.data(), embedded.data());
        gpu::check(cudaGetLastError(), "identify covered background");
    }
    gpu::check(cudaDeviceSynchronize(), "OverSet connected regions");
    clock.record(times.zones);
    invalid.fillBytes(0);
    checkCoverage<<<grid, threads>>>(tree.deviceView(), volumes, elements, state.data(),
                                      embedded.data(), invalid.data(), tree.deviceFlags());
    gpu::check(cudaGetLastError(), "verify near-wall volume coverage");
    times.covered = invalid.download()[0];
    clock.record(times.coverage);
    DeviceArray<unsigned> owners(n), active(n);
    invalid.fillBytes(0);
    finish<<<grid, threads>>>(n, hits.data(), state.data(), embedded.data(), owners.data(), invalid.data());
    gpu::check(cudaGetLastError(), "finalize OverSet cells");
    if (!invalid.download()[0]) throw std::runtime_error("no Top reachable from fluid seeds");
    invalid.fillBytes(0);
    selected.fillBytes(0);
    faceOccupancy<<<grid, threads>>>(tree.deviceView(), neighbors.data(), state.data(), hits.data(), selected.data());
    markPartialFaces<<<grid, threads>>>(n, selected.data(), barriers.data(), embedded.data(),
                                        active.data(), invalid.data());
    gpu::check(cudaGetLastError(), "check partial OverSet faces");
    unsigned partial = invalid.download()[0];
    if (partial) {
        // Reuse the compaction indices as a queue. Each leaf is appended once.
        unsigned first = 0;
        while (first < partial) {
            extendPartialFaces<<<gridSize(8ull*(partial-first)), threads>>>(
                tree.deviceView(), surfaces.tree, neighbors.data(), state.data(), hits.data(),
                embedded.data(), selected.data(), barriers.data(), active.data(), first, partial, invalid.data());
            gpu::check(cudaGetLastError(), "extend partial OverSet faces");
            first = partial;
            partial = invalid.download()[0];
        }
        hits.reset();
        times.partialSplits += partial;
        tree.splitLeaves(barriers.data());
        clock.record(times.compact);
        return std::nullopt;
    }
    hits.reset();
    const auto first = thrust::counting_iterator<unsigned>(0);
    const auto end = thrust::copy_if(thrust::device, first, first+n, state.data(), active.data(), Retained{});
    active.resizeDiscard(end-active.data());
    selected.resizeDiscard(active.size());
    thrust::gather(thrust::device, active.data(), end, owners.data(), selected.data());
    Background bg;
    if (cacheDmhNeighbors) {
        DeviceArray<unsigned> packed(active.size() * 6);
        packNeighbors<<<gridSize(active.size()), threads>>>(n, neighbors.data(), active.size(),
                                                            active.data(), packed.data());
        gpu::check(cudaGetLastError(), "pack OverSet neighbors");
        bg.faceNeighbors.resize(active.size());
        static_assert(sizeof(bg.faceNeighbors.front()) == 6 * sizeof(unsigned));
        gpu::check(cudaMemcpy(bg.faceNeighbors.data(), packed.data(), packed.size() * sizeof(unsigned),
                              cudaMemcpyDeviceToHost), "download OverSet neighbors");
    }
    neighbors.reset();
    bg.leaves = active.download();
    bg.topBlock = selected.download();
    bg.embedded = thrust::count(thrust::device, state.data(), state.data()+n, Embedded);
    bg.cut = thrust::count(thrust::device, state.data(), state.data()+n, Cut);
    bg.solid = n - bg.cut - bg.embedded - bg.leaves.size();
    bg.mesh = octree::extractLeafMesh(tree, active.data(), active.size());
    clock.record(times.compact);
    return bg;
}

} // namespace

Background generate(octree::OcTreeData& tree, const std::vector<Block>& blocks,
                    const std::vector<mesh::Vec3d>& seeds, const Refinement& opt,
                    const feature::SizeField* field,
                    const std::vector<refine::RefineRegion>& regions, Timings* timings) {
    StageClock clock;
    Timings scratch;
    auto& times = timings ? *timings : scratch;
    if (tree.hasZones()) throw std::invalid_argument("OverSet requires an unclassified background tree");
    if (!tree.leafCount() || blocks.empty() || seeds.empty()) {
        throw std::invalid_argument("OverSet requires a base grid, near-wall blocks and a fluid seed");
    }
    const auto depth = tree.grid().unitLevel;
    if (!opt.level || opt.level > depth || opt.extra > depth-opt.level || opt.seamExtra > 255) {
        throw std::invalid_argument("invalid OverSet refinement depth");
    }
    surface::SurfaceData interfaces;
    DeviceArray<Tag> tags;
    {
        mesh::Geometry all;
        std::vector<Tag> host;
        for (unsigned b=0; b<blocks.size(); ++b) {
            appendSurface(all, host, blocks[b].wall, b+1, false);
            appendSurface(all, host, blocks[b].top, b+1, true);
        }
        interfaces.build(all, {}, false);
        tags.upload(host);
    }
    const Surfaces surfaces{interfaces.view(), interfaces.sortedTriangleIds().data(), tags.data()};
    clock.record(times.index);
    if (!regions.empty()) {
        // Region refinement propagates the parent intersection bit to its
        // children. Initialize that bit for both surfaces before the first split.
        tree.refineToSurface(interfaces, octree::kBaseLevel);
        refine::applyRefineRegions(tree, interfaces, regions);
    }
    clock.record(times.refinement);
    std::vector<BoxD> bounds;
    for (const auto& block : blocks) appendVolume(bounds, block.volume);
    surface::BoxTree volume(bounds);
    DeviceArray<BoxD> boxes;
    boxes.upload(bounds);
    const Volumes cells{volume.view(), volume.sortedIds(), boxes.data()};
    const coverage::Data elements(blocks);
    gpu::check(cudaDeviceSynchronize(), "prepare near-wall index");
    clock.record(times.index);
    DeviceArray<Byte> split;
    tree.clearFlags(kChecked | kCovered);
    tree.setFlags(octree::LeafPending);
    while (true) {
        while (true) {
            const auto n = tree.leafCount();
            split.resizeDiscard(n);
            markRefinement<<<gridSize(n), threads>>>(tree.deviceView(), surfaces, cells, opt,
                field ? field->view() : feature::SizeFieldView{}, tree.deviceFlags(), split.data());
            gpu::check(cudaGetLastError(), "refine near-wall cells");
            if (!tree.splitLeaves(split.data())) break;
        }
        clock.record(times.refinement);
        const auto before = tree.leafCount();
        tree.balanceFrom(octree::LeafFresh, interfaces);
        if (opt.layers) {
            tree.refineCutLayers(interfaces, opt.layers);
            if (tree.leafCount() != before) tree.setFlags(octree::LeafPending);
        }
        tree.clearFlags(octree::LeafFresh);
        clock.record(times.balance);
        if (tree.leafCount() != before) continue;
        auto result = partition(tree, surfaces, blocks.size(), seeds, opt.cacheDmhNeighbors,
                                cells, elements.view(), times);
        clock.last = StageClock::Clock::now();
        if (result) {
            tree.clearFlags(kChecked | kCovered);
            return std::move(*result);
        }
    }
}

} // namespace overset
