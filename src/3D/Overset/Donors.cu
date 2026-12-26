#include <math_constants.h>
#include "MotionDonors.cuh"
#include "Receivers.cuh"
#include "Overset.hpp"
#include "OctreeNeighbors.cuh"
#include "Probe.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace overset {
namespace {

using mesh::Vec3d;
using std::uint32_t;
constexpr uint32_t kMissing = UINT32_MAX;
constexpr int kSamples = 37;
constexpr double kStrict = 1.e-3, kRelaxed = 1.e-2;

// DmxDmhAssembleTask.h sideLocalPoints. Each hex face uses the same set
// up to permutation. Tangential coordinates stay just inside the edges.
constexpr double a = 0.999, b = 0.446766381904458, c = 0.653999017037269;
__device__ __constant__ double2 hexPoints[kSamples] = {
    {-a,-a}, {-a,a}, {a,a}, {a,-a}, {-a,0}, {0,a}, {a,0}, {0,-a}, {0,0},
    {-a,-b}, {-a,b}, {-b,a}, {b,a}, {a,b}, {a,-b}, {b,-a}, {-b,-a},
    {-b,-b}, {-b,b}, {b,b}, {b,-b},
    {-a,-c}, {-a,c}, {-c,a}, {c,a}, {a,c}, {a,-c}, {c,-a}, {-c,-a},
    {-c,-c}, {-c,c}, {c,c}, {c,-c}, {-c,0}, {0,c}, {c,0}, {0,-c}
};

__device__ Vec3d hexSample(int side, int i) {
    const auto p = hexPoints[i];
    switch (side) {
        case 0: return {p.x, p.y, -kHexProbe};
        case 1: return {p.x, -kHexProbe, p.y};
        case 2: return {kHexProbe, p.x, p.y};
        case 3: return {p.x, kHexProbe, p.y};
        case 4: return {-kHexProbe, p.x, p.y};
        default: return {p.x, p.y, kHexProbe};
    }
}

// tetSideLocalPoints. The slanted face has its own reference coordinates.
constexpr int kTetSamples = 21;
__device__ __constant__ double3 tetPoints[kTetSamples] = {
    {.999,.001,.001}, {.001,.999,.001}, {.001,.001,.999}, {.5,.5,.001},
    {.001,.5,.5}, {.5,.001,.5}, {.75,.25,.001}, {.25,.75,.001},
    {.75,.001,.25}, {.5,.25,.25}, {.25,.001,.75}, {.001,.25,.75},
    {.2,.2,.6}, {.6,.2,.2}, {.2,.6,.2}, {.33,.33,.33},
    {.15,.15,.7}, {.7,.15,.15}, {.15,.7,.15}, {.4,.2,.4}, {.2,.4,.4}
};
__device__ __constant__ double2 triPoints[kTetSamples] = {
    {.001,.001}, {.999,.001}, {.001,.999}, {.5,.001}, {.5,.5}, {.001,.5},
    {.25,.001}, {.75,.001}, {.75,.25}, {.5,.25}, {.25,.75}, {.001,.75},
    {.2,.2}, {.6,.2}, {.2,.6}, {.33,.33}, {.15,.15}, {.7,.15}, {.15,.7},
    {.4,.2}, {.2,.4}
};

__device__ Vec3d tetSample(int side, int i) {
    if (side == 0) {
        const auto p = tetPoints[i];
        return {p.x, p.y, p.z};
    }
    const auto p = triPoints[i];
    if (side == 1) return {-.001, p.x, p.y};
    if (side == 2) return {p.x, -.001, p.y};
    return {p.x, p.y, -.001};
}

__host__ __device__ Vec3d operator+(Vec3d u, Vec3d v) {
    return {u.x + v.x, u.y + v.y, u.z + v.z};
}
__host__ __device__ Vec3d operator-(Vec3d u, Vec3d v) {
    return {u.x - v.x, u.y - v.y, u.z - v.z};
}
__host__ __device__ Vec3d operator*(double s, Vec3d v) {
    return {s * v.x, s * v.y, s * v.z};
}
__device__ double dot(Vec3d u, Vec3d v) {
    return u.x * v.x + u.y * v.y + u.z * v.z;
}
__device__ Vec3d cross(Vec3d u, Vec3d v) {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
}
__device__ double length(Vec3d v) {
    return sqrt(dot(v, v));
}

using Cell = DeviceNearCell;

__host__ __device__ int2 tetEdge(int e) {
    constexpr int2 edges[] = {{0,1}, {1,2}, {2,0}, {0,3}, {1,3}, {2,3}};
    return edges[e];
}

// In the private GPU copy only, put hex nodes in tensor order, x fastest.
void orderHex(uint32_t* ids, int n) {
    constexpr int hex8[] = {0,1,3,2,4,5,7,6};
    constexpr int hex27[] = {0,8,1, 11,24,9, 3,10,2,
                             16,22,17, 20,26,21, 19,23,18,
                             4,12,5, 15,25,13, 7,14,6};
    uint32_t tmp[27];
    const auto* order = n == 8 ? hex8 : hex27;
    for (int i = 0; i < n; ++i) tmp[i] = ids[order[i]];
    std::copy_n(tmp, n, ids);
}

// Quadratic Lagrange cells can extend beyond the nodal box. Bound the
// equivalent Bernstein control net, whose convex hull contains the cell.
surface::BoxD cellBounds(Cell cell) {
    Vec3d p[27];
    for (int i = 0; i < cell.count; ++i) p[i] = cell[i];
    if (cell.count == 10) {
        for (int e = 0; e < 6; ++e) {
            const auto ij = tetEdge(e);
            p[4 + e] = 2.0 * p[4 + e] - 0.5 * (p[ij.x] + p[ij.y]);
        }
    } else if (cell.count == 27) {
        for (int stride : {1, 3, 9}) {
            for (int i = 0; i < 27; ++i) {
                if ((i / stride) % 3 == 1)
                    p[i] = 2.0 * p[i] - 0.5 * (p[i - stride] + p[i + stride]);
            }
        }
    }
    surface::BoxD box{{p[0].x, p[0].y, p[0].z}, {p[0].x, p[0].y, p[0].z}};
    for (int i = 1; i < cell.count; ++i) {
        const double xyz[] = {p[i].x, p[i].y, p[i].z};
        for (int d = 0; d < 3; ++d) {
            box.lo[d] = std::min(box.lo[d], xyz[d]);
            box.hi[d] = std::max(box.hi[d], xyz[d]);
        }
    }
    return box;
}

struct Mapping {
    Vec3d p, dx, dy, dz;
};

// Positions relative to the first node avoid cancellation in the Jacobian.
__device__ Mapping mapTet(Cell cell, Vec3d q) {
    const Vec3d origin = cell[0];
    Mapping m{{}, cell[1] - origin, cell[2] - origin, cell[3] - origin};
    m.p = q.x * m.dx + q.y * m.dy + q.z * m.dz;
    if (cell.count == 10) {
        const double l[] = {1.0 - q.x - q.y - q.z, q.x, q.y, q.z};
        constexpr Vec3d dl[] = {{-1,-1,-1}, {1,0,0}, {0,1,0}, {0,0,1}};
        #pragma unroll
        for (int e = 0; e < 6; ++e) {
            const auto ij = tetEdge(e);
            const int i = ij.x, j = ij.y;
            const Vec3d delta = 2.0 * ((cell[4 + e] - cell[i]) + (cell[4 + e] - cell[j]));
            const Vec3d grad = l[i] * dl[j] + l[j] * dl[i];
            m.p = m.p + (l[i] * l[j]) * delta;
            m.dx = m.dx + grad.x * delta;
            m.dy = m.dy + grad.y * delta;
            m.dz = m.dz + grad.z * delta;
        }
    }
    return m;
}

template<int N>
__device__ double2 basis(int i, double x) {
    if constexpr (N == 2) {
        const double d = i == 0 ? -0.5 : 0.5;
        return {0.5 + d * x, d};
    }
    if (i == 1) return {1.0 - x * x, -2.0 * x};
    const double s = i == 0 ? -0.5 : 0.5;
    return {x * (0.5 * x + s), x + s};
}

template<int N>
__device__ Mapping mapHex(Cell cell, Vec3d q) {
    const Vec3d origin = cell[0];
    Mapping m{};
    for (int k = 0; k < N; ++k) {
        const auto z = basis<N>(k, q.z);
        for (int j = 0; j < N; ++j) {
            const auto y = basis<N>(j, q.y);
            for (int i = 0; i < N; ++i) {
                const auto x = basis<N>(i, q.x);
                const Vec3d p = cell[i + N * (j + N * k)] - origin;
                m.p = m.p + (x.x * y.x * z.x) * p;
                m.dx = m.dx + (x.y * y.x * z.x) * p;
                m.dy = m.dy + (x.x * y.y * z.x) * p;
                m.dz = m.dz + (x.x * y.x * z.y) * p;
            }
        }
    }
    return m;
}

__device__ Mapping mapCell(Cell cell, Vec3d q) {
    if (cell.tet()) return mapTet(cell, q);
    return cell.count == 8 ? mapHex<2>(cell, q) : mapHex<3>(cell, q);
}

// Check the center and corners before using the volume for either direction
// of transfer. These finite samples do not certify curved cells everywhere.
__global__ void checkJacobians(const Cell* cells, uint32_t count, uint32_t* invalid) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const auto cell = cells[id];
    const int corners = cell.tet() ? 4 : 8;
    for (int i = 0; i <= corners; ++i) {
        Vec3d q{};
        if (cell.tet()) {
            q = i == corners ? Vec3d{.25,.25,.25}
                             : Vec3d{double(i == 1), double(i == 2), double(i == 3)};
        } else if (i != corners) {
            q = {i & 1 ? 1.0 : -1.0, i & 2 ? 1.0 : -1.0, i & 4 ? 1.0 : -1.0};
        }
        const auto m = mapCell(cell, q);
        const double det = dot(m.dx, cross(m.dy, m.dz));
        if (!(det > 0.0) || !isfinite(det)) {
            atomicMin(invalid, id);
            return;
        }
        if (cell.count == 4) break; // constant Jacobian
    }
}

__device__ double meanEdge(Cell cell) {
    double sum = 0.0;
    if (cell.tet()) {
        for (int e = 0; e < 6; ++e) {
            const auto ij = tetEdge(e);
            sum += length(cell[ij.x] - cell[ij.y]);
        }
        return sum / 6.0;
    }
    const int n = cell.count == 8 ? 2 : 3;
    for (int i = 0; i < 8; ++i) {
        const int offset = (n - 1) * ((i & 1) + n * ((i >> 1) & 1) + n * n * (i >> 2));
        for (int d = 0, stride = n - 1; d < 3; ++d, stride *= n) {
            if (!(i & (1 << d))) sum += length(cell[offset + stride] - cell[offset]);
        }
    }
    return sum / 12.0;
}

__device__ double referenceDistance(Vec3d q, bool tet) {
    if (!tet) {
        return length({fmax(fabs(q.x) - 1.0, 0.0), fmax(fabs(q.y) - 1.0, 0.0),
                       fmax(fabs(q.z) - 1.0, 0.0)});
    }
    // Euclidean projection onto x,y,z >= 0, x+y+z <= 1.
    double t = 0.0;
    const double x = fmax(q.x, 0.0), y = fmax(q.y, 0.0), z = fmax(q.z, 0.0);
    if (x + y + z > 1.0) {
        const double largest = fmax(x, fmax(y, z));
        const double smallest = fmin(x, fmin(y, z));
        t = fmax((x + y + z - 1.0) / 3.0, (x + y + z - smallest - 1.0) / 2.0);
        t = fmax(t, largest - 1.0);
    }
    return length({fmin(q.x, t), fmin(q.y, t), fmin(q.z, t)});
}

struct InitialMap {
    Vec3d p, yz, zx, xy;
    double inverse, scale;
    float3 inner;       // rounded down, per reference axis
    float strictBase;   // rounded up, zero disables both certificates

    __device__ double outer(float limit) const {
        // A strict inverse lies in [-a,a]^3. The sum of the absolute
        // trilinear weights there is at most a^3. The inset (1-limit)
        // already bounds this component of the corner defect.
        constexpr double a=1.+kStrict;
        return strictBase+a*a*a*(1.-limit);
    }
};
static_assert(sizeof(InitialMap)==128);

// Newton inverse with analytic Jacobian. A small world residual alone
// does not imply that the preimage belongs to the reference element.
__device__ double inverseError(Cell cell, Vec3d p, const InitialMap* start) {
    const Vec3d target = p - cell[0];
    Vec3d q = cell.tet() ? Vec3d{.25,.25,.25} : Vec3d{};
    double scale = 0.0;
    if (start) {
        if (!(start->inverse>0.)) return 1.;
        scale=start->scale;
        const auto r=target-start->p;
        const auto step=start->inverse*Vec3d{dot(r,start->yz),dot(r,start->zx),dot(r,start->xy)};
        if (dot(step,step)<=1.e-24) return scale>0. ? length(r)/scale : 1.;
        q=q+step;
        if (!(dot(q,q)<1.e6)) return 1.;
    }
    for (int iteration = start ? 1 : 0; iteration < 20; ++iteration) {
        const auto m = mapCell(cell, q);
        const Vec3d yz = cross(m.dy, m.dz);
        const double det = dot(m.dx, yz);
        if (det == 0.0 || !isfinite(det)) return 1.0;
        if (iteration == 0) {
            // Foundation uses the mean edge for tets and twice the distance
            // to the corner centroid for hexes (not the curved center node).
            if (cell.count == 27) {
                Vec3d sum{};
                for (int i = 0; i < 8; ++i) {
                    const int j = 2 * (i & 1) + 6 * ((i >> 1) & 1) + 18 * (i >> 2);
                    sum = sum + (cell[j] - cell[0]);
                }
                scale = 0.25 * length(sum);
            } else {
                scale = cell.tet() ? meanEdge(cell) : 2.0 * length(m.p);
            }
        }
        const Vec3d r = target - m.p;
        const Vec3d step = (1.0 / det) * Vec3d{dot(r, yz), dot(r, cross(m.dz, m.dx)),
                                               dot(r, cross(m.dx, m.dy))};
        if (dot(step, step) <= 1.e-24) {
            if (!(scale > 0.0) || det < 0.0) return 1.0;
            // For straight tetrahedra match the barycentric inclusion test.
            // Curved edges can protrude outside the corner tetrahedron.
            if (cell.count == 4 && (q.x < -1.e-12 || q.y < -1.e-12 || q.z < -1.e-12 ||
                                    q.x + q.y + q.z > 1.0 + 1.e-12)) return 1.0;
            return fmax(length(r) / scale, referenceDistance(q, cell.tet()));
        }
        q = q + step;
        if (!(dot(q, q) < 1.e6)) return 1.0;
    }
    return 1.0;
}

struct Search {
    octree::OcTreeDeviceView tree;
    const uint32_t* leaves;
    const uint32_t* compact;
    uint32_t backgroundCount;
    surface::LbvhView bvh;
    const uint32_t* sortedIds;
    const Cell* cells;
    const InitialMap* initial = nullptr;
};

struct Hit {
    uint32_t id;
    std::uint16_t strict;
    std::uint16_t holeBit = 0; // background sample facing a removed quadrant
};

// Even when a whole face cannot be classified together, a sample can
// have exactly one guaranteed strict donor. Any ambiguity keeps the
// original inverse errors, strict/relaxed tests and deterministic ties.
__device__ unsigned singleInterior(const Search& s, Vec3d p, const Candidates& list) {
    const double xyz[]={p.x,p.y,p.z};
    const int base=s.bvh.triangleCount-1;
    unsigned found=kMissing;
    for (unsigned i=0;i<list.count;++i) {
        const auto node=list.node(i);
        if (surface::boxDistanceSq(s.bvh.boxes[node],xyz)>0.) continue;
        const auto index=s.sortedIds[node-base];
        const auto& m=s.initial[index];
        if (!m.strictBase) return kMissing;
        const auto r=p-s.cells[index][0]-m.p;
        const double x=m.inverse*fabs(dot(r,m.yz)), y=m.inverse*fabs(dot(r,m.zx)),
                     z=m.inverse*fabs(dot(r,m.xy));
        if (x>m.outer(m.inner.x) || y>m.outer(m.inner.y) || z>m.outer(m.inner.z)) continue;
        if (found!=kMissing || !(x<m.inner.x && y<m.inner.y && z<m.inner.z)) return kMissing;
        found=s.backgroundCount+index;
    }
    return found;
}

__device__ Hit volumeDonor(const Search& s, Vec3d p, uint32_t receiver,
                           const Candidates* list = nullptr) {
    const double xyz[] = {p.x, p.y, p.z};
    uint32_t best = kMissing;
    double error = kRelaxed;
    int stack[surface::kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
    const int base = s.bvh.triangleCount - 1;
    const bool useList = list && list->valid();
    if (useList) top = list->count;
    while (top) {
        --top;
        const int node = useList ? int(list->node(top)) : stack[top];
        if (surface::boxDistanceSq(s.bvh.boxes[node],xyz) > 0.0) continue;
        if (node < base) {
            stack[top++] = s.bvh.left[node];
            stack[top++] = s.bvh.right[node];
            continue;
        }
        const auto index = s.sortedIds[node - base];
        const auto cell = s.cells[index];
        if (s.backgroundCount + index == receiver) continue;
        // Keep tetrahedra on the original barycentric path. At shared
        // edges even a different rounding of the first step can break ties.
        const double e = inverseError(cell, p, s.initial && cell.count==8 ? s.initial+index : nullptr);
        // A merged block may contain two overlapping shells. Only a true
        // interior match may supply a face from the same block; do not
        // extrapolate across adjacent faces of the receiver itself.
        if (receiver != kMissing && cell.block == s.cells[receiver-s.backgroundCount].block &&
            e > 1.e-10) continue;
        const auto id = s.backgroundCount + index;
        if (e < kRelaxed && (e < error || (e == error && id < best))) {
            error = e;
            best = id;
        }
    }
    return {best, error < kStrict};
}

// With deferred set, return a missing ID and the original world point
// for background samples which still need the full inverse search.
__device__ Hit sampleDonor(const Search& s, Face face, int i, unsigned* hint = nullptr,
                           const Candidates* list = nullptr, unsigned* reused = nullptr,
                           Vec3d* deferred = nullptr) {
    const auto& grid = s.tree.grid;
    if (face.cell < s.backgroundCount) {
        const auto leaf = s.leaves[face.cell];
        const auto code = s.tree.codes[leaf];
        const auto level = s.tree.levels[leaf];
        // Face balance limits the opposite side to four quadrants. Probe in
        // lattice units so roundoff cannot select the receiver or a side neighbor.
        constexpr int normal[] = {4, 2, 1, 3, 0, 5}; // xmin..zmax indices by DMH side
        const int direction = normal[face.side];
        const int axis = direction / 2;
        const auto size = octree::cellUnits(grid, level);
        uint32_t u[3], neighbor;
        morton::decode(code, u[0], u[1], u[2]);
        const auto sample = hexPoints[i];
        const unsigned quadrant = (sample.x >= 0) | ((sample.y >= 0) << 1);
        if (quadrant & 1) u[axis == 0 ? 1 : 0] += size/2;
        if (quadrant & 2) u[axis == 2 ? 1 : 2] += size/2;
        if ((!list || !list->wholeHole) &&
            octree::faceNeighbor(grid, s.tree.codes, s.tree.count, u, size, axis,
                                 direction % 2, neighbor) && s.compact[neighbor] != kMissing) {
            return {s.compact[neighbor], true};
        }
        const auto box = octree::cellBox(grid, code, level);
        const Vec3d lo{box.lo[0], box.lo[1], box.lo[2]};
        const Vec3d hi{box.hi[0], box.hi[1], box.hi[2]};
        const Vec3d q = hexSample(face.side, i);
        const Vec3d p = lo + 0.5 * Vec3d{(1.0 + q.x) * (hi.x - lo.x),
                                         (1.0 + q.y) * (hi.y - lo.y),
                                         (1.0 + q.z) * (hi.z - lo.z)};
        if (list && list->reused) atomicAdd(reused,1u);
        Hit hit;
        if (deferred) {
            *deferred=p;
            const auto id=singleInterior(s,p,*list);
            hit={id,id!=kMissing};
        } else hit=volumeDonor(s,p,kMissing,list);
        // A sample on a quadrant boundary can find a donor belonging only
        // to the adjacent quadrant. Keep the link but require interior evidence.
        if (sample.x != 0 && sample.y != 0) hit.holeBit = 1u << quadrant;
        return hit;
    }

    const Cell cell = s.cells[face.cell - s.backgroundCount];
    if (cell.tet() && i >= kTetSamples) return {kMissing, false};
    const auto q = cell.tet() ? tetSample(face.side, i) : hexSample(face.side, i);
    const auto p = cell[0] + mapCell(cell, q).p;
    double xyz[] = {p.x, p.y, p.z};
    uint32_t u[3];
    for (int d = 0; d < 3; ++d) {
        const double lo = grid.origin[d], hi = octree::worldCoordinate(grid, d, grid.unitCount[d]);
        if (xyz[d] < lo || xyz[d] > hi) {
            // Match adjustPointToBBox only for samples just beyond a domain face.
            const double edge = xyz[d] < lo ? lo : hi;
            if (fabs(xyz[d] - edge) >= 0.05 * meanEdge(cell)) return {kMissing, false};
            xyz[d] = edge;
        }
        const double t = octree::unitCoordinate(grid, d, xyz[d]);
        u[d] = t >= grid.unitCount[d] ? grid.unitCount[d] - 1 : static_cast<uint32_t>(t);
    }
    const auto code = morton::encode(u[0], u[1], u[2]);
    if (hint && *hint < s.tree.count && s.compact[*hint] != kMissing &&
        s.tree.codes[*hint] <= code &&
        code <= octree::lastDescendant(grid,s.tree.codes[*hint],s.tree.levels[*hint])) {
        atomicAdd(reused,1u);
        return {s.compact[*hint],true};
    }
    const auto leaf = octree::findLeaf(s.tree.codes, s.tree.count, code);
    if (hint) *hint = leaf;
    if (s.compact[leaf] != kMissing) return {s.compact[leaf], true};
    return volumeDonor(s, {xyz[0], xyz[1], xyz[2]}, face.cell);
}

__global__ void searchSamples(Search s, const Face* faces, std::size_t count, Hit* hits) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) hits[i] = sampleDonor(s, faces[i / kSamples], i % kSamples);
}

} // namespace

std::vector<Connection> findDonors(const octree::OcTreeData& tree, const Background& bg,
                                   const std::vector<Block>& blocks, const std::vector<Face>& faces) {
    if (faces.empty()) return {};
    if (!tree.leafCount() || bg.leaves.size() != bg.mesh.cellCount())
        throw std::invalid_argument("Overset: inconsistent background leaf map");
    const auto nbg = bg.leaves.size();
    std::size_t ncell = 0;
    for (const auto& block : blocks) ncell += block.volume.types.size();
    if (ncell == 0) throw std::invalid_argument("Overset: missing near-wall volume cells");
    if (ncell + nbg > kMissing)
        throw std::length_error("Overset: global cell IDs exceed 32 bits");

    std::vector<gpu::DeviceArray<Vec3d>> points(blocks.size());
    std::vector<gpu::DeviceArray<uint32_t>> ids(blocks.size());
    std::vector<Cell> cells;
    std::vector<surface::BoxD> boxes;
    cells.reserve(ncell);
    boxes.reserve(ncell);
    for (uint32_t k = 0; k < blocks.size(); ++k) {
        const auto& v = blocks[k].volume;
        if (v.offsets.size() != v.types.size() + 1 || v.offsets.front() != 0 ||
            v.offsets.back() != v.connectivity.size())
            throw std::invalid_argument("Overset: invalid volume offsets");
        points[k].upload(v.points);
        auto connectivity = v.connectivity;
        ids[k].resizeDiscard(connectivity.size());
        for (std::size_t j = 0; j < v.types.size(); ++j) {
            const auto off = v.offsets[j];
            if (v.offsets[j + 1] > connectivity.size() || v.offsets[j + 1] < off)
                throw std::invalid_argument("Overset: invalid volume offsets");
            const int n = static_cast<int>(v.offsets[j + 1] - off);
            if (n == 8 || n == 27) orderHex(connectivity.data() + off, n);
            else if (n != 4 && n != 10) throw std::invalid_argument("Overset: unsupported volume cell");
            for (int i = 0; i < n; ++i) {
                if (connectivity[off + i] >= v.points.size())
                    throw std::out_of_range("Overset: invalid volume point ID");
            }
            boxes.push_back(cellBounds({v.points.data(), connectivity.data() + off, n, k}));
            cells.push_back({points[k].data(), ids[k].data() + off, n, k});
        }
        ids[k].upload(connectivity);
    }
    for (auto face : faces) {
        if (face.cell >= nbg + ncell) throw std::out_of_range("Overset: invalid receiver ID");
        const bool tet = face.cell >= nbg && cells[face.cell - nbg].tet();
        if (face.side < 0 || face.side >= (tet ? 4 : 6))
            throw std::out_of_range("Overset: invalid receiver side");
    }

    constexpr unsigned threads = 128;
    gpu::DeviceArray<Cell> dCells;
    dCells.upload(cells);
    gpu::DeviceArray<uint32_t> invalid(1);
    invalid.fillBytes(0xff);
    checkJacobians<<<(ncell + threads - 1) / threads, threads>>>(dCells.data(), ncell, invalid.data());
    gpu::check(cudaGetLastError(), "Overset checkJacobians");
    const auto bad = invalid.download().front();
    if (bad != kMissing)
        throw std::runtime_error("Overset: invalid Jacobian in cell " + std::to_string(nbg + bad));

    const surface::BoxTree bvh(boxes);
    gpu::DeviceArray<uint32_t> leaves, compact;
    leaves.upload(bg.leaves);
    std::vector<uint32_t> map(tree.leafCount(), kMissing);
    for (std::size_t i = 0; i < nbg; ++i) map.at(bg.leaves[i]) = static_cast<uint32_t>(i);
    compact.upload(map);
    const Search search{tree.deviceView(), leaves.data(), compact.data(), static_cast<uint32_t>(nbg),
                        bvh.view(), bvh.sortedIds(), dCells.data()};

    // Keep the tree and volume resident. Bound temporary hit storage even for
    // large interfaces. On mixed faces each removed quadrant needs its own
    // volume donor. A strict background hit must not hide an uncovered hole.
    constexpr std::size_t batch = 65536;
    gpu::DeviceArray<Face> receivers;
    gpu::DeviceArray<Hit> hits;
    std::vector<Connection> result;
    result.reserve(faces.size());
    for (std::size_t first = 0; first < faces.size(); first += batch) {
        const auto count = std::min(batch, faces.size() - first);
        receivers.upload(faces.data() + first, count);
        hits.resizeDiscard(count * kSamples);
        const auto groups = static_cast<unsigned>((hits.size() + threads - 1) / threads);
        searchSamples<<<groups, threads>>>(search, receivers.data(), hits.size(), hits.data());
        gpu::check(cudaGetLastError(), "Overset searchSamples");
        const auto host = hits.download();
        for (std::size_t i = 0; i < count; ++i) {
            const auto face = faces[first + i];
            const auto* begin = host.data() + i * kSamples;
            const auto* end = begin + kSamples;
            unsigned holes = 0, occupied = 0, strictHoles = 0;
            bool strict = false;
            for (auto h = begin; h != end; ++h) {
                holes |= h->holeBit;
                if (h->id != kMissing) occupied |= h->holeBit;
                if (h->strict) {
                    strict = true;
                    strictHoles |= h->holeBit;
                }
            }
            const bool mixed = holes != 0 && holes != 0xf;
            if (mixed && occupied != holes) {
                throw std::runtime_error("Overset: missing near-wall donor for mixed quadrant on cell " +
                    std::to_string(face.cell) + " side " + std::to_string(face.side));
            }
            uint32_t donors[kSamples];
            int n = 0;
            for (auto h = begin; h != end; ++h) {
                const bool requireStrict = mixed && h->holeBit ? (strictHoles & h->holeBit) != 0 : strict;
                if (h->id != kMissing && h->strict == requireStrict) donors[n++] = h->id;
            }
            if (!n) {
                throw std::runtime_error("Overset: no donor for receiver cell " +
                    std::to_string(face.cell) + " side " + std::to_string(face.side));
            }
            std::sort(donors, donors + n);
            const auto last = std::unique(donors, donors + n);
            for (auto it = donors; it != last; ++it) result.push_back({face, *it});
        }
    }
    return result;
}

} // namespace overset

#include "Incremental.cuh"
