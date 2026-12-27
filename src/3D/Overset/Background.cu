#include "MotionDonors.cuh"
#include "DeviceMesh3D.hpp"
#include "Interface.hpp"
#include "../Rigid.cuh"
#include "../InterfaceCells.cuh"
#include "../Refit.cuh"
#include "../MotionSizing.cuh"
#include "../MotionLeafMap.cuh"
#include "../LocalPartition.cuh"
#include "Overset.hpp"
#include "Coverage.cuh"
#include "WallExtension.hpp"
#include "VolumeValidity.cuh"
#include "Probe.cuh"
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

struct Group {
    unsigned first, last;
    int root=-1;
};

struct Surfaces {
    LbvhView tree;
    const unsigned* ids;
    const Tag* tags;
    const Group* groups=nullptr;
    unsigned groupCount=0;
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

// Each group contains just one block's wall or its explicit Top. Only
// ownership is required here, unlike seam detection during static setup.
__device__ Hit surfaceOwners(Surfaces s, const BoxD& box, bool known) {
    if (!s.groupCount) return contacts(s,box);
    const auto query=surface::toBoxF(box);
    unsigned possible=0;
    for (unsigned g=0;g<s.groupCount;++g) {
        const int root=s.groups[g].root;
        if (root<0) return contacts(s,box);
        if (surface::overlaps(s.tree.boxes[root],query)) possible|=1u<<g;
    }
    Hit hit;
    while (possible) {
        const unsigned g=__ffs(possible)-1;
        possible&=possible-1;
        // The adaptive mask already proves some group intersects. If
        // every other group missed, the final group is certain.
        const bool certain=known && !possible && !hit.wall && !hit.top;
        if (!certain && !surface::boxIntersectsSurface(s.tree,box,s.groups[g].root)) continue;
        const unsigned b=g/2+1;
        if (g&1) {
            hit.coincident |= hit.wall==b;
            hit.multiple |= hit.top!=0;
            if (!hit.top) hit.top=b;
        } else {
            hit.multipleWalls |= hit.wall!=0;
            hit.wall=b;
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
    // A Top receiver can miss the wall by less than its probe offset.
    // Refine before partitioning. Never expand the physical CUT mask.
    if (hit.top && !hit.wall && level < opt.level + opt.extra) {
        auto probe = box;
        for (int a = 0; a < 3; ++a) {
            const double pad = kProbeWidth * (box.hi[a] - box.lo[a]);
            probe.lo[a] = nextafter(box.lo[a] - pad, -CUDART_INF);
            probe.hi[a] = nextafter(box.hi[a] + pad, CUDART_INF);
        }
        if (contacts(surfaces, probe).coincident) {
            split[i] = 1;
            return;
        }
    }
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

// A warped HEX8 face is bilinear. Across the diagonal the mid-point
// departure from either triangle plane is 1/4 of the opposite vertex
// height. An m-by-m parametric split reduces the twist by m^2.
double departure(mesh::Vec3d a, mesh::Vec3d b, mesh::Vec3d c, mesh::Vec3d d) {
    const mesh::Vec3d u{b.x-a.x,b.y-a.y,b.z-a.z}, v{c.x-a.x,c.y-a.y,c.z-a.z};
    const mesh::Vec3d n{u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
    const double length = std::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
    if (length == 0) return 0;
    return std::abs(n.x*(d.x-a.x) + n.y*(d.y-a.y) + n.z*(d.z-a.z)) / (4*length);
}

bool appendPatch(mesh::Geometry& all, std::vector<Tag>& tags, const mesh::Vec3d& a,
                 const mesh::Vec3d& b, const mesh::Vec3d& c, const mesh::Vec3d& d,
                 unsigned block, double tolerance) {
    const double error = std::max(departure(a,b,c,d), departure(a,c,d,b));
    if (!(error > tolerance)) return false;
    // Bound scratch geometry even for extremely fine forests. Donor checks
    // still apply to the original volume, never to this search proxy.
    const unsigned m = std::min(16.0, std::ceil(std::sqrt(error / tolerance)));
    const unsigned stride = m + 1;
    if (all.positions.size() > UINT32_MAX - stride*stride) throw std::length_error("too many Top points");
    const unsigned start = all.positions.size();
    for (unsigned j = 0; j <= m; ++j) {
        for (unsigned i = 0; i <= m; ++i) {
            const double x = double(i)/m, y = double(j)/m;
            const auto blend = [=](double p, double q, double r, double s) {
                return (1-y)*((1-x)*p+x*q) + y*((1-x)*s+x*r);
            };
            all.positions.push_back({blend(a.x,b.x,c.x,d.x), blend(a.y,b.y,c.y,d.y), blend(a.z,b.z,c.z,d.z)});
            if (i == m || j == m) continue;
            const unsigned k = start + j*stride + i;
            all.triangles.push_back({k,k+1,k+stride+1});
            all.triangles.push_back({k,k+stride+1,k+stride});
            tags.insert(tags.end(), 2, Tag{0,block,0});
        }
    }
    return true;
}

void appendSurface(mesh::Geometry& all, std::vector<Tag>& tags, const mesh::MeshIR& input,
                   unsigned block, bool top, double tolerance = 0) {
    const auto& g = input.geometry;
    if (g.triangles.empty()) throw std::invalid_argument(top ? "missing explicit Top" : "empty wall");
    if (g.positions.size() > UINT32_MAX - all.positions.size()) throw std::length_error("too many points");
    const unsigned offset = all.positions.size();
    all.positions.insert(all.positions.end(), g.positions.begin(), g.positions.end());
    const auto& patches = input.attributes.region_ids;
    const auto& quads = input.metadata.quad_starts;
    std::size_t next = 0;
    for (std::size_t i = 0; i < g.triangles.size(); ++i) {
        auto [a,b,c] = g.triangles[i];
        if (std::max({a,b,c}) >= g.positions.size()) throw std::invalid_argument("invalid surface index");
        if (top && next < quads.size() && quads[next] == i) {
            ++next;
            const auto [e,f,d] = g.triangles.at(i+1);
            if (e != a || f != c) throw std::invalid_argument("invalid Top quad triangle pair");
            if (appendPatch(all, tags, g.positions[a], g.positions[b], g.positions[c],
                            g.positions.at(d), block, tolerance)) {
                ++i;
                continue;
            }
        }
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

using octree::LocalGraph;
// Only ownership survives contact detection. The combined LBVH limits
// the total number of input faces (and thus block IDs) to INT_MAX/2.
struct Owner {
    unsigned wall;
    unsigned top:31;
    unsigned multiple:1;
};

__global__ void markUniformCells(OcTreeDeviceView tree, Surfaces s, const unsigned* leaves,
                                 unsigned limit, unsigned* mask, unsigned* fallback) {
    const unsigned f=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (f>=unsigned(s.tree.triangleCount)) return;
    const auto level=tree.levels[leaves[1]];
    const auto tag=s.tags[s.ids[f]];
    const unsigned bit=1u<<(tag.wall ? tag.wall-1 : tag.top+15);
    const bool ok=octree::interfaces::visitCells(tree.grid,level,s.tree,f,limit,
        [&](octree::MortonCode code,unsigned,unsigned,unsigned) {
            const auto leaf=octree::findLeaf(tree.codes,tree.count,code);
            if (tree.levels[leaf]!=level || tree.codes[leaf]!=code) atomicExch(fallback,0u);
            else atomicOr(mask+leaf,bit);
        });
    if (!ok && !(threadIdx.x&31)) atomicExch(fallback,0u);
}

__global__ void indexLeaves(OcTreeDeviceView tree, Surfaces surfaces, Owner* hits,
                            unsigned* neighbors, Byte* blocked, unsigned* conflict, Byte* fixedFlags,
                            LocalGraph graph, const unsigned* uniform) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (graph.count ? graph.count : tree.count)) return;
    if (graph.count && !i) {
        hits[0]={};
        blocked[0]=0;
        return;
    }
    const auto leaf=graph.count ? graph.leaves[i] : i;
    Hit hit;
    if (uniform && conflict[1]==UINT32_MAX) {
        const unsigned wall=uniform[leaf]&65535u, top=uniform[leaf]>>16;
        hit.wall=__ffs(wall);
        hit.top=__ffs(top);
        hit.multiple=__popc(top)>1;
        if ((wall&top) || __popc(wall)>1) atomicMin(conflict,leaf);
    } else if (fixedFlags || (tree.flags[leaf] & octree::LeafSurface)) {
        hit = surfaceOwners(surfaces,octree::cellBox(tree.grid,tree.codes[leaf],tree.levels[leaf]),!fixedFlags);
        if (hit.coincident || hit.multipleWalls) atomicMin(conflict, leaf);
    }
    if (fixedFlags) fixedFlags[leaf] = hit.wall || hit.top ? octree::LeafSurface : octree::LeafNone;
    hits[i] = {hit.wall,hit.top,hit.multiple};
    blocked[i] = hit.wall != 0;
    if (!neighbors) return;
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
                          const Owner* hits, unsigned* selected, unsigned* invalid) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned leaf = indices[i];
    if (hits[leaf].wall || hits[leaf].top) atomicMin(invalid, i);
    atomicExch(selected + labels[leaf], 1u);
}

__global__ void classify(unsigned n, const Owner* hits, const unsigned* labels,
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

__global__ void embeddedBarriers(unsigned n, const Owner* hits, const Byte* state,
                                 unsigned block, Byte* blocked) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Other blocks' single tops are transparent. Never change the input
    // partition between floods: the union is taken only at the end.
    const bool transparent = state[i] == Top && !hits[i].multiple && hits[i].top != block;
    blocked[i] = state[i] != Residual && !transparent;
}

__global__ void markWallNeighbors(unsigned n, const Owner* hits, const Byte* state,
                                  unsigned block, const unsigned* neighbors,
                                  const unsigned* labels, unsigned* selected, LocalGraph graph) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (state[i] != Cut && state[i] != Residual)) return;
    // Visit from both directions: a coarse probe sees only one fine neighbor.
    for (int f=0; f<6; ++f) {
        const unsigned j = graph.count ? graph.neighbor(i,f) : neighbors[std::size_t(f)*n+i];
        if (hits[i].wall && (!block || hits[i].wall == block) && state[j] == Residual)
            atomicExch(selected + labels[j], 1u);
        if (hits[j].wall && (!block || hits[j].wall == block) && state[i] == Residual)
            atomicExch(selected + labels[i], 1u);
    }
}

__global__ void recordEmbedded(unsigned n, const unsigned* labels, const unsigned* selected,
                               const Byte* blocked, Byte* embedded) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !blocked[i] && selected[labels[i]]) embedded[i] = 1;
}

// Topology can leave a pocket between overlapping Top surfaces, including
// two sheets in the same block. Only remove it when the volume union covers
// the entire box. Keep the overlap layer where a Top is exactly grid-aligned.
__global__ void checkCoverage(OcTreeDeviceView tree, Volumes volumes, coverage::View elements,
                              const Byte* state, Byte* embedded, unsigned* removed, LocalGraph graph,
                              const coverage::Planes* planes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (graph.count ? graph.count : tree.count) || embedded[i] ||
        (state[i] != Residual && state[i] != Top)) return;
    const auto leaf=graph.count ? graph.leaves[i] : i;
    auto box = octree::cellBox(tree.grid, tree.codes[leaf], tree.levels[leaf]);
    if (state[i] == Top) {
        for (int a = 0; a < 3; ++a) {
            box.lo[a] = nextafter(box.lo[a], -CUDART_INF);
            box.hi[a] = nextafter(box.hi[a], CUDART_INF);
        }
    }
    if (planes && !coverage::possible(elements,volumes.tree,volumes.ids,volumes.bounds,box,planes)) return;
    if (coverage::covered(elements, volumes.tree, volumes.ids, volumes.bounds, box)) {
        embedded[i] = 1;
        atomicAdd(removed, 1u);
    }
}

__global__ void finish(unsigned n, const Owner* hits, const Byte* local, const Byte* embedded,
                       unsigned* owners, unsigned* hasTop, LocalGraph graph, Byte* state) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (graph.count && !i)) return;
    const auto leaf=graph.count ? graph.leaves[i] : i;
    const auto s=embedded[i] ? Embedded : (local[i]==Residual ? Outer : local[i]);
    state[leaf]=s;
    owners[leaf]=s==Top ? hits[i].top : 0;
    if (s==Top) atomicExch(hasTop,1u);
    // If a removed cell reaches the edge of a window, the exterior may
    // contain a receiver. Use full face discovery in that case.
    if (graph.count && s!=Top && s!=Outer)
        for (unsigned f=0;f<6;++f) if (!graph.neighbor(i,f)) {
            atomicExch(hasTop+1,1u);
            break;
        }
}

struct Retained {
    __device__ bool operator()(Byte s) const { return s == Outer || s == Top; }
};

__global__ void packNeighbors(unsigned n, const unsigned* neighbors, unsigned count,
                              const unsigned* active, unsigned* packed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    for (int f = 0; f < 6; ++f) packed[6ull*i+f] = neighbors[std::size_t(f)*n+active[i]];
}

struct Partition {
    DeviceArray<coverage::Planes> planes;
    DeviceArray<std::byte> scratch; // owner records, then motion donor workspace
    DeviceArray<unsigned> neighbors, selected, invalid, indices, owners, active;
    DeviceArray<Byte> barriers, state, embedded, localState;
    bool fullFaces = false;

    void compute(octree::OcTreeData& tree, Surfaces surfaces, unsigned blockCount,
                 const std::vector<mesh::Vec3d>& seeds, Volumes volumes,
                 coverage::View elements, Timings& times, bool fixed = false,
                 const octree::LocalPartition* window = nullptr);
    Background download(const octree::OcTreeData& tree, bool cacheDmhNeighbors) const;
};

void Partition::compute(octree::OcTreeData& tree, Surfaces surfaces, unsigned blockCount,
                        const std::vector<mesh::Vec3d>& seeds, Volumes volumes,
                        coverage::View elements, Timings& times, bool fixed,
                        const octree::LocalPartition* window) {
    StageClock clock;
    ++times.partitions;
    const auto graph=window ? window->graph : LocalGraph{};
    const auto total=tree.leafCount();
    const auto n=graph.count ? graph.count : total;
    const auto grid = gridSize(n);
    const bool cached = fixed && neighbors.size() == 6*n;
    scratch.resizeDiscard(n*sizeof(Owner));
    auto* hits=reinterpret_cast<Owner*>(scratch.data());
    if (!graph.count) neighbors.resizeDiscard(6*n);
    selected.resizeDiscard(n);
    invalid.resizeDiscard(2);
    barriers.resizeDiscard(n);
    state.resizeDiscard(total);
    if (graph.count) {
        localState.resizeDiscard(n);
        state.fillBytes(Outer);
        if (fixed)
            gpu::check(cudaMemset(tree.deviceFlags(),0,total*sizeof(Byte)),"clear exterior surface flags");
    }
    auto* work=graph.count ? localState.data() : state.data();
    embedded.resizeDiscard(n);
    invalid.fillBytes(0xff);
    owners.resizeDiscard(total);
    // Reuse the eventual owner array as two 16-bit sets of wall and
    // Top IDs. A failed budget or layout check disables the entire mask.
    const auto limit=octree::interfaces::workLimit(n,surfaces.tree.triangleCount);
    const bool uniform=fixed && graph.strides && surfaces.groupCount && limit;
    if (uniform) {
        owners.fillBytes(0);
        markUniformCells<<<gridSize(32ull*surfaces.tree.triangleCount),threads>>>(
            tree.deviceView(),surfaces,graph.leaves,limit,owners.data(),invalid.data()+1);
        gpu::check(cudaGetLastError(),"classify uniform motion cells");
    }
    indexLeaves<<<grid, threads>>>(tree.deviceView(), surfaces, hits,
        cached || graph.count ? nullptr : neighbors.data(),barriers.data(), invalid.data(),
        fixed ? tree.deviceFlags() : nullptr,graph,uniform ? owners.data() : nullptr);
    gpu::check(cudaGetLastError(), "index OverSet leaves");
    const auto conflict = invalid.download()[0];
    if (conflict != UINT32_MAX) {
        throw std::runtime_error("unresolved wall/Top or multiple wall blocks in leaf " + std::to_string(conflict) +
                                 "; check geometry, --level and extra refinement levels");
    }
    std::vector<unsigned> seedIds;
    for (const auto& p : seeds) seedIds.push_back(graph.count ? 0u : tree.locateSeed(p));
    indices.upload(seedIds);
    clock.record(times.adjacency);
    const auto components = [&] {
        return graph.count ? window->label(tree,barriers.data()) : tree.labelComponents(barriers.data(),neighbors.data());
    };
    const unsigned* labels = nullptr;
    for (bool exterior : {false, true}) {
        labels = components();
        selected.fillBytes(0);
        markSeeds<<<gridSize(seeds.size()), threads>>>(seeds.size(), indices.data(), labels,
                                                       hits, selected.data(), invalid.data());
        if (!exterior && invalid.download()[0] != UINT32_MAX) {
            throw std::invalid_argument("OverSet seed intersects a wall or Top");
        }
        classify<<<grid, threads>>>(n, hits, labels, selected.data(), barriers.data(),
                                    work, exterior);
        gpu::check(cudaGetLastError(), "classify OverSet background");
    }
    embedded.fillBytes(0);
    // Disjoint windows cannot share a residual component: every path to
    // another window crosses Outer. One pass handles all wall owners.
    const bool shared=blockCount==1 || graph.separated;
    for (unsigned b=1; b<=(shared ? 1 : blockCount); ++b) {
        if (!shared) {
            embeddedBarriers<<<grid, threads>>>(n, hits, work, b, barriers.data());
            labels = components();
        }
        selected.fillBytes(0);
        markWallNeighbors<<<grid, threads>>>(n, hits, work, shared ? 0 : b, neighbors.data(),
                                             labels, selected.data(),graph);
        recordEmbedded<<<grid, threads>>>(n, labels, selected.data(), barriers.data(), embedded.data());
        gpu::check(cudaGetLastError(), "identify covered background");
    }
    gpu::check(cudaDeviceSynchronize(), "OverSet connected regions");
    clock.record(times.zones);
    invalid.fillBytes(0);
    // Bound extra storage to six bytes per local node. Large near-wall
    // blocks continue using the original direct coverage checks.
    const unsigned cells=volumes.tree.triangleCount;
    const bool filter=window && cells<=n/32;
    if (filter) {
        planes.resizeDiscard(cells);
        coverage::preparePlanes<<<gridSize(cells),threads>>>(elements,cells,planes.data());
        gpu::check(cudaGetLastError(),"bound moving coverage cells");
    }
    checkCoverage<<<grid, threads>>>(tree.deviceView(), volumes, elements, work,
                                      embedded.data(), invalid.data(),graph,filter ? planes.data() : nullptr);
    gpu::check(cudaGetLastError(), "verify near-wall volume coverage");
    times.covered = invalid.download()[0];
    clock.record(times.coverage);
    if (graph.count) owners.fillBytes(0);
    active.resizeDiscard(total);
    invalid.fillBytes(0);
    finish<<<grid, threads>>>(n, hits, work, embedded.data(), owners.data(), invalid.data(),graph,state.data());
    gpu::check(cudaGetLastError(), "finalize OverSet cells");
    const auto status=invalid.download();
    if (!status[0]) throw std::runtime_error("no Top reachable from fluid seeds");
    fullFaces = status[1]!=0;
    const auto first = thrust::counting_iterator<unsigned>(0);
    const auto end = thrust::copy_if(thrust::device, first, first+total, state.data(), active.data(), Retained{});
    active.resizeDiscard(end-active.data());
    selected.resizeDiscard(active.size());
    thrust::gather(thrust::device, active.data(), end, owners.data(), selected.data());
    clock.record(times.compact);
}

Background Partition::download(const octree::OcTreeData& tree, bool cacheDmhNeighbors) const {
    const auto n = tree.leafCount();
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
    bg.leaves = active.download();
    bg.topBlock = selected.download();
    bg.embedded = thrust::count(thrust::device, state.data(), state.data()+n, Embedded);
    bg.cut = thrust::count(thrust::device, state.data(), state.data()+n, Cut);
    bg.solid = n - bg.cut - bg.embedded - bg.leaves.size();
    bg.mesh = octree::extractLeafMesh(tree, active.data(), active.size());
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
        const auto& root = tree.grid().rootSize;
        const double tolerance = std::ldexp(std::min({root[0],root[1],root[2]}), 1-int(opt.level)) * 0.01;
        for (unsigned b=0; b<blocks.size(); ++b) {
            appendSurface(all, host, blocks[b].wall, b+1, false);
            appendSurface(all, host, blocks[b].top, b+1, true, tolerance);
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
        if (tree.leafCount() == before) break;
    }
    // Mixed coarse faces are handled by interpolation at export. Hole
    // cutting no longer changes the balanced tree or restarts refinement.
    Partition partition;
    partition.compute(tree,surfaces,blocks.size(),seeds,cells,elements.view(),times);
    StageClock output;
    partition.scratch.reset();
    if (!opt.cacheDmhNeighbors) partition.neighbors.reset();
    auto result = partition.download(tree,opt.cacheDmhNeighbors);
    output.record(times.compact);
    return result;
}

} // namespace overset

#include "Motion.cuh"
