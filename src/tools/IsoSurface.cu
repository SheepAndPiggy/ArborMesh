#include "IsoSurface.hpp"

#include "DeviceArray.hpp"
#include "Morton.hpp"
#include "StlWriter.hpp"
#include "TecplotDat.hpp"
#include "VtuWriter.hpp"

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace iso {
namespace {

constexpr unsigned kBlockSize = 256;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

void checkLaunch(const char* kernel) {
    gpu::check(cudaGetLastError(), kernel);
}

// VTK_HEXAHEDRON corner index of the local corner (bx, by, bz).
__constant__ int kVtkCorner[2][2][2] = {
    {{0, 4}, {3, 7}},  // bx = 0: (by, bz)
    {{1, 5}, {2, 6}},  // bx = 1
};

// The 6 Kuhn tetrahedra: axis permutations; vertices v0 -> +e[p0] -> +e[p1] -> v1.
__constant__ int kKuhnPerm[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
};

struct Lattice {
    double origin[3];
    double step[3];          // finest cell edge per axis
    std::uint32_t extent[3]; // finest cells per axis (points range 0..extent)
};

__host__ __device__ std::uint64_t pointKey(const std::uint32_t u[3]) {
    return morton::encode(u[0], u[1], u[2]);
}

__device__ void latticeCoords(const Lattice& lat, const double* xyz, std::uint32_t u[3]) {
    for (int a = 0; a < 3; ++a) {
        u[a] = static_cast<std::uint32_t>(llround((xyz[a] - lat.origin[a]) / lat.step[a]));
    }
}

// 1. Integer coordinates of every point, rejected when off the lattice.
__global__ void pointKeysKernel(
    Lattice lat,
    const double* points,
    std::size_t count,
    std::uint64_t* keys,
    std::uint32_t* index,
    std::uint32_t* bad
) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    std::uint32_t u[3];
    for (int a = 0; a < 3; ++a) {
        const double t = (points[3 * i + a] - lat.origin[a]) / lat.step[a];
        const double r = rint(t);
        if (fabs(t - r) > 1.0e-6 || r < 0.0 || r > static_cast<double>(lat.extent[a])) {
            atomicAdd(bad, 1u);
        }
        u[a] = static_cast<std::uint32_t>(fmax(r, 0.0));
    }
    keys[i] = pointKey(u);
    index[i] = static_cast<std::uint32_t>(i);
}

// Leaf code (min corner) and size of every cell, rejected when the cell is
// not an aligned cube of 2^k finest units.
__global__ void cellKeysKernel(
    Lattice lat,
    const double* points,
    const std::int32_t* conn,
    std::size_t count,
    std::uint64_t* codes,
    std::uint32_t* sizes,
    std::uint32_t* index,
    std::uint32_t* bad
) {
    const std::size_t c = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (c >= count) {
        return;
    }
    std::uint32_t lo[3];
    std::uint32_t hi[3];
    latticeCoords(lat, points + 3 * conn[8 * c + 0], lo);
    latticeCoords(lat, points + 3 * conn[8 * c + 6], hi);
    const std::uint32_t s = hi[0] - lo[0];
    bool ok = hi[0] > lo[0] && hi[1] - lo[1] == s && hi[2] - lo[2] == s && (s & (s - 1)) == 0;
    for (int a = 0; a < 3 && ok; ++a) {
        ok = (lo[a] & (s - 1)) == 0;
    }
    if (!ok) {
        atomicAdd(bad, 1u);
    }
    codes[c] = pointKey(lo);
    sizes[c] = s;
    index[c] = static_cast<std::uint32_t>(c);
}

__device__ std::int64_t findSorted(const std::uint64_t* keys, std::size_t count, std::uint64_t key) {
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < count && keys[lo] == key ? static_cast<std::int64_t>(lo) : -1;
}

// Last sorted leaf with code <= key (or -1).
__device__ std::int64_t floorLeaf(const std::uint64_t* codes, std::size_t count, std::uint64_t key) {
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (codes[mid] <= key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return static_cast<std::int64_t>(lo) - 1;
}

// Piecewise-linear (Kuhn) interpolation inside a cube from its 8 corner
// values; x in [0, 1]^3.
__device__ double kuhnInterpolate(const double corner[2][2][2], const double x[3]) {
    int order[3] = {0, 1, 2};
    // Sort axes by descending coordinate.
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2 - i; ++j) {
            if (x[order[j]] < x[order[j + 1]]) {
                const int t = order[j];
                order[j] = order[j + 1];
                order[j + 1] = t;
            }
        }
    }
    int b[3] = {0, 0, 0};
    double value = (1.0 - x[order[0]]) * corner[0][0][0];
    b[order[0]] = 1;
    value += (x[order[0]] - x[order[1]]) * corner[b[0]][b[1]][b[2]];
    b[order[1]] = 1;
    value += (x[order[1]] - x[order[2]]) * corner[b[0]][b[1]][b[2]];
    value += x[order[2]] * corner[1][1][1];
    return value;
}

struct CellIndex {
    const std::uint64_t* codes;   // sorted leaf codes
    const std::uint32_t* sizes;   // finest units, same order
    const std::uint32_t* cells;   // original cell index, same order
    std::size_t count;
};

// 2. One constraint pass: a point that is not a corner of some touching
// cell takes the value the coarsest such cell interpolates there.
__global__ void constrainKernel(
    Lattice lat,
    CellIndex leaves,
    const double* points,
    const std::int32_t* conn,
    const double* original,
    const double* current,
    std::size_t count,
    double* next,
    std::uint8_t* hanging
) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    std::uint32_t u[3];
    latticeCoords(lat, points + 3 * i, u);
    std::int64_t best = -1;
    std::uint32_t bestSize = 0;
    for (int octant = 0; octant < 8; ++octant) {
        std::uint32_t p[3];
        bool inside = true;
        for (int a = 0; a < 3; ++a) {
            const bool minus = ((octant >> a) & 1) != 0;
            if (minus) {
                inside = inside && u[a] > 0;
                p[a] = u[a] - 1;
            } else {
                inside = inside && u[a] < lat.extent[a];
                p[a] = u[a];
            }
        }
        if (!inside) {
            continue;
        }
        const std::int64_t j = floorLeaf(leaves.codes, leaves.count, pointKey(p));
        if (j < 0) {
            continue;
        }
        const std::uint32_t s = leaves.sizes[j];
        std::uint32_t c[3];
        morton::decode(leaves.codes[j], c[0], c[1], c[2]);
        bool contains = true;
        bool corner = true;
        for (int a = 0; a < 3; ++a) {
            contains = contains && p[a] >= c[a] && p[a] < c[a] + s;
            corner = corner && (u[a] == c[a] || u[a] == c[a] + s);
        }
        if (contains && !corner && s > bestSize) {
            best = j;
            bestSize = s;
        }
    }
    if (best < 0) {
        next[i] = original[i];
        hanging[i] = 0;
        return;
    }
    const std::uint32_t cell = leaves.cells[best];
    std::uint32_t c[3];
    morton::decode(leaves.codes[best], c[0], c[1], c[2]);
    double corner[2][2][2];
    for (int bx = 0; bx < 2; ++bx) {
        for (int by = 0; by < 2; ++by) {
            for (int bz = 0; bz < 2; ++bz) {
                corner[bx][by][bz] = current[conn[8 * cell + kVtkCorner[bx][by][bz]]];
            }
        }
    }
    double x[3];
    for (int a = 0; a < 3; ++a) {
        x[a] = static_cast<double>(u[a] - c[a]) / static_cast<double>(bestSize);
    }
    next[i] = kuhnInterpolate(corner, x);
    hanging[i] = 1;
}

struct PointIndex {
    const std::uint64_t* keys;     // sorted point keys
    const std::uint32_t* points;   // point index, same order
    std::size_t count;
};

struct TetContext {
    Lattice lat;
    PointIndex pts;
    const double* xyz;
    const double* value;
    double iso;
};

// Smallest mesh edge containing the crossing on segment (a, b): bisect while
// the midpoint is a mesh point, keeping the half with the sign change.
__device__ void minimalEdge(const TetContext& ctx, std::uint32_t& a, std::uint32_t& b) {
    while (true) {
        std::uint32_t ua[3];
        std::uint32_t ub[3];
        latticeCoords(ctx.lat, ctx.xyz + 3 * a, ua);
        latticeCoords(ctx.lat, ctx.xyz + 3 * b, ub);
        std::uint32_t m[3];
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t sum = ua[k] + ub[k];
            if (sum & 1u) {
                return;
            }
            m[k] = sum / 2;
        }
        const std::int64_t found = findSorted(ctx.pts.keys, ctx.pts.count, pointKey(m));
        if (found < 0) {
            return;
        }
        const std::uint32_t mid = ctx.pts.points[found];
        const bool aInside = ctx.value[a] < ctx.iso;
        const bool midInside = ctx.value[mid] < ctx.iso;
        if (aInside != midInside) {
            b = mid;
        } else {
            a = mid;
        }
    }
}

// Iso-surface vertex key: the minimal mesh edge holding the crossing, as
// (smaller point index << 32) | larger point index; a crossing exactly on a
// mesh point p is (p << 32) | p. Producers on both sides of a 2:1 interface
// arrive at the same edge, so equal keys are the same vertex.
using IsoKey = std::uint64_t;

__host__ __device__ IsoKey edgeKey(std::uint32_t a, std::uint32_t b) {
    return a < b ? (static_cast<IsoKey>(a) << 32) | b : (static_cast<IsoKey>(b) << 32) | a;
}

// Crossing position on the edge (a, b): interpolated from the inside
// endpoint so that every producer and the final pass agree bit for bit.
__device__ void crossingPosition(
    const double* xyz,
    const double* value,
    double iso,
    std::uint32_t a,
    std::uint32_t b,
    double p[3]
) {
    if (a == b) {
        for (int k = 0; k < 3; ++k) p[k] = xyz[3 * a + k];
        return;
    }
    if (!(value[a] < iso)) {  // make a the inside endpoint
        const std::uint32_t t = a;
        a = b;
        b = t;
    }
    const double fa = value[a] - iso;
    const double fb = value[b] - iso;
    const double t = fa / (fa - fb);
    for (int k = 0; k < 3; ++k) {
        p[k] = xyz[3 * a + k] + t * (xyz[3 * b + k] - xyz[3 * a + k]);
    }
}

// Crossing vertex on edge (a, b) with a inside (< iso) and b outside.
__device__ void crossing(const TetContext& ctx, std::uint32_t a, std::uint32_t b, IsoKey& key, double p[3]) {
    minimalEdge(ctx, a, b);
    if (ctx.value[b] - ctx.iso == 0.0) {
        key = edgeKey(b, b);  // the crossing is the mesh point b itself
        crossingPosition(ctx.xyz, ctx.value, ctx.iso, b, b, p);
        return;
    }
    key = edgeKey(a, b);
    crossingPosition(ctx.xyz, ctx.value, ctx.iso, a, b, p);
}

__device__ void tetVertices(const std::int32_t* conn, std::size_t cell, int tet, std::uint32_t v[4]) {
    int b[3] = {0, 0, 0};
    v[0] = static_cast<std::uint32_t>(conn[8 * cell + kVtkCorner[0][0][0]]);
    for (int k = 0; k < 3; ++k) {
        b[kKuhnPerm[tet][k]] = 1;
        v[k + 1] = static_cast<std::uint32_t>(conn[8 * cell + kVtkCorner[b[0]][b[1]][b[2]]]);
    }
}

__device__ int tetTriangleCount(const TetContext& ctx, const std::uint32_t v[4]) {
    int inside = 0;
    for (int k = 0; k < 4; ++k) {
        inside += ctx.value[v[k]] < ctx.iso ? 1 : 0;
    }
    return inside == 0 || inside == 4 ? 0 : (inside == 2 ? 2 : 1);
}

__global__ void countTrianglesKernel(TetContext ctx, const std::int32_t* conn, std::size_t cells, std::uint32_t* counts) {
    const std::size_t c = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (c >= cells) {
        return;
    }
    std::uint32_t total = 0;
    for (int tet = 0; tet < 6; ++tet) {
        std::uint32_t v[4];
        tetVertices(conn, c, tet, v);
        total += static_cast<std::uint32_t>(tetTriangleCount(ctx, v));
    }
    counts[c] = total;
}

// Stores the triangle's vertex keys so that its normal points from the
// inside vertices towards the outside vertices.
__device__ void emitTriangle(
    const IsoKey key[3],
    const double p[3][3],
    const double towardOutside[3],
    std::uint64_t slot,
    IsoKey* keys
) {
    const double e1[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
    const double e2[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
    const double n[3] = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    };
    const bool flip = n[0] * towardOutside[0] + n[1] * towardOutside[1] + n[2] * towardOutside[2] < 0.0;
    keys[3 * slot + 0] = key[0];
    keys[3 * slot + 1] = key[flip ? 2 : 1];
    keys[3 * slot + 2] = key[flip ? 1 : 2];
}

__global__ void emitTrianglesKernel(
    TetContext ctx,
    const std::int32_t* conn,
    std::size_t cells,
    const std::uint64_t* offsets,
    IsoKey* keys
) {
    const std::size_t c = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (c >= cells) {
        return;
    }
    std::uint64_t slot = offsets[c];
    for (int tet = 0; tet < 6; ++tet) {
        std::uint32_t v[4];
        tetVertices(conn, c, tet, v);
        std::uint32_t in[4];
        std::uint32_t out[4];
        int nIn = 0;
        int nOut = 0;
        for (int k = 0; k < 4; ++k) {
            if (ctx.value[v[k]] < ctx.iso) {
                in[nIn++] = v[k];
            } else {
                out[nOut++] = v[k];
            }
        }
        if (nIn == 0 || nOut == 0) {
            continue;
        }
        double cin[3] = {0, 0, 0};
        double cout[3] = {0, 0, 0};
        for (int k = 0; k < nIn; ++k)
            for (int m = 0; m < 3; ++m) cin[m] += ctx.xyz[3 * in[k] + m] / nIn;
        for (int k = 0; k < nOut; ++k)
            for (int m = 0; m < 3; ++m) cout[m] += ctx.xyz[3 * out[k] + m] / nOut;
        const double toward[3] = {cout[0] - cin[0], cout[1] - cin[1], cout[2] - cin[2]};

        if (nIn == 1 || nOut == 1) {
            // One vertex separated from the other three: one triangle.
            IsoKey key[3];
            double p[3][3];
            for (int k = 0; k < 3; ++k) {
                if (nIn == 1) {
                    crossing(ctx, in[0], out[k], key[k], p[k]);
                } else {
                    crossing(ctx, in[k], out[0], key[k], p[k]);
                }
            }
            emitTriangle(key, p, toward, slot++, keys);
        } else {
            // Two and two: quad in cyclic order (i0o0, i0o1, i1o1, i1o0).
            IsoKey key[4];
            double p[4][3];
            crossing(ctx, in[0], out[0], key[0], p[0]);
            crossing(ctx, in[0], out[1], key[1], p[1]);
            crossing(ctx, in[1], out[1], key[2], p[2]);
            crossing(ctx, in[1], out[0], key[3], p[3]);
            const IsoKey k1[3] = {key[0], key[1], key[2]};
            const double p1[3][3] = {
                {p[0][0], p[0][1], p[0][2]}, {p[1][0], p[1][1], p[1][2]}, {p[2][0], p[2][1], p[2][2]},
            };
            emitTriangle(k1, p1, toward, slot++, keys);
            const IsoKey k2[3] = {key[0], key[2], key[3]};
            const double p2[3][3] = {
                {p[0][0], p[0][1], p[0][2]}, {p[2][0], p[2][1], p[2][2]}, {p[3][0], p[3][1], p[3][2]},
            };
            emitTriangle(k2, p2, toward, slot++, keys);
        }
    }
}

// Replaces every corner key by the index of its unique vertex, in place
// (the 64-bit slot holds the 32-bit id afterwards).
__global__ void lookupVerticesKernel(
    const IsoKey* unique,
    std::size_t uniqueCount,
    IsoKey* keys,
    std::size_t count
) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    const IsoKey key = keys[i];
    std::size_t lo = 0;
    std::size_t hi = uniqueCount;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (unique[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    keys[i] = lo;
}

__global__ void vertexPositionsKernel(
    const IsoKey* unique,
    std::size_t count,
    const double* xyz,
    const double* value,
    double iso,
    double* positions
) {
    const std::size_t v = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (v < count) {
        const auto a = static_cast<std::uint32_t>(unique[v] >> 32);
        const auto b = static_cast<std::uint32_t>(unique[v] & 0xffffffffu);
        crossingPosition(xyz, value, iso, a, b, positions + 3 * v);
    }
}

Lattice buildLattice(const mesh::VolumeData& d) {
    Lattice lat{};
    const std::size_t cells = d.level.size();
    for (int a = 0; a < 3; ++a) {
        lat.origin[a] = std::numeric_limits<double>::infinity();
        lat.step[a] = std::numeric_limits<double>::infinity();
    }
    double hi[3] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (std::size_t i = 0; i < d.points.size() / 3; ++i) {
        for (int a = 0; a < 3; ++a) {
            lat.origin[a] = std::min(lat.origin[a], d.points[3 * i + a]);
            hi[a] = std::max(hi[a], d.points[3 * i + a]);
        }
    }
    for (std::size_t c = 0; c < cells; ++c) {
        const double* p0 = &d.points[3 * static_cast<std::size_t>(d.connectivity[8 * c])];
        const double* p6 = &d.points[3 * static_cast<std::size_t>(d.connectivity[8 * c + 6])];
        for (int a = 0; a < 3; ++a) {
            const double e = p6[a] - p0[a];
            if (!(e > 0.0)) {
                throw std::invalid_argument(
                    "extractIsoSurface: cells must be axis-aligned hexahedra in VTK order"
                );
            }
            lat.step[a] = std::min(lat.step[a], e);
        }
    }
    for (int a = 0; a < 3; ++a) {
        const double n = std::round((hi[a] - lat.origin[a]) / lat.step[a]);
        if (n >= static_cast<double>(1u << morton::kBitsPerAxis)) {
            throw std::invalid_argument("extractIsoSurface: more than 2^21 finest cells along one axis");
        }
        lat.extent[a] = static_cast<std::uint32_t>(n);
    }
    return lat;
}

}  // namespace

mesh::MeshIR extractIsoSurface(const mesh::VolumeMesh& volume, double iso, IsoSurfaceStats* stats) {
    const auto start = std::chrono::steady_clock::now();
    const mesh::VolumeData& d = volume.data();
    const std::size_t cells = volume.cellCount();
    const std::size_t points = volume.pointCount();
    if (d.pointDistance.size() != points) {
        throw std::invalid_argument("extractIsoSurface: the volume mesh has no point field");
    }
    if (cells == 0) {
        throw std::invalid_argument("extractIsoSurface: the volume mesh has no cells");
    }
    IsoSurfaceStats local;
    local.cellCount = cells;
    const Lattice lat = buildLattice(d);

    gpu::DeviceArray<double> xyz;
    xyz.upload(d.points);
    gpu::DeviceArray<std::int32_t> conn;
    conn.upload(d.connectivity);
    gpu::DeviceArray<double> original;
    original.upload(d.pointDistance);
    gpu::DeviceArray<std::uint32_t> bad(1);
    bad.fillBytes(0);

    // Sorted point and leaf indexes.
    gpu::DeviceArray<std::uint64_t> pointKeys(points);
    gpu::DeviceArray<std::uint32_t> pointOrder(points);
    pointKeysKernel<<<blocksFor(points), kBlockSize>>>(
        lat, xyz.data(), points, pointKeys.data(), pointOrder.data(), bad.data()
    );
    checkLaunch("pointKeysKernel");
    thrust::sort_by_key(thrust::device, pointKeys.data(), pointKeys.data() + points, pointOrder.data());

    gpu::DeviceArray<std::uint64_t> leafCodes(cells);
    gpu::DeviceArray<std::uint32_t> leafSizes(cells);
    gpu::DeviceArray<std::uint32_t> leafCells(cells);
    cellKeysKernel<<<blocksFor(cells), kBlockSize>>>(
        lat, xyz.data(), conn.data(), cells, leafCodes.data(), leafSizes.data(), leafCells.data(), bad.data()
    );
    checkLaunch("cellKeysKernel");
    if (bad.download()[0] != 0) {
        throw std::invalid_argument(
            "extractIsoSurface: the mesh is not an octree (cells must be aligned cubes of 2^k "
            "finest units on one lattice)"
        );
    }
    {
        // Sort leaves by code, carrying size and cell index.
        gpu::DeviceArray<std::uint32_t> perm(cells);
        thrust::sequence(thrust::device, perm.data(), perm.data() + cells);
        thrust::sort_by_key(thrust::device, leafCodes.data(), leafCodes.data() + cells, perm.data());
        gpu::DeviceArray<std::uint32_t> sizes(cells);
        gpu::DeviceArray<std::uint32_t> ids(cells);
        thrust::gather(thrust::device, perm.data(), perm.data() + cells, leafSizes.data(), sizes.data());
        thrust::gather(thrust::device, perm.data(), perm.data() + cells, leafCells.data(), ids.data());
        leafSizes.swap(sizes);
        leafCells.swap(ids);
    }

    // Hanging-point constraints, Jacobi passes until the values settle
    // (one pass per level of dependency).
    gpu::DeviceArray<double> current;
    current.upload(d.pointDistance);
    gpu::DeviceArray<double> next(points);
    gpu::DeviceArray<std::uint8_t> hanging(points);
    const CellIndex leaves{leafCodes.data(), leafSizes.data(), leafCells.data(), cells};
    for (int pass = 0; pass < 64; ++pass) {
        constrainKernel<<<blocksFor(points), kBlockSize>>>(
            lat, leaves, xyz.data(), conn.data(), original.data(), current.data(), points,
            next.data(), hanging.data()
        );
        checkLaunch("constrainKernel");
        ++local.constraintPasses;
        const bool same = thrust::equal(thrust::device, next.data(), next.data() + points, current.data());
        current.swap(next);
        if (same) {
            break;
        }
        if (pass == 63) {
            throw std::runtime_error("extractIsoSurface: hanging-point constraints did not settle");
        }
    }
    local.hangingPointCount = static_cast<std::size_t>(
        thrust::count(thrust::device, hanging.data(), hanging.data() + points, std::uint8_t{1})
    );
    original.reset();
    next.reset();
    hanging.reset();

    // Count, scan and emit the triangles.
    const TetContext ctx{lat, {pointKeys.data(), pointOrder.data(), points}, xyz.data(), current.data(), iso};
    gpu::DeviceArray<std::uint32_t> counts(cells);
    countTrianglesKernel<<<blocksFor(cells), kBlockSize>>>(ctx, conn.data(), cells, counts.data());
    checkLaunch("countTrianglesKernel");
    gpu::DeviceArray<std::uint64_t> offsets(cells);
    thrust::exclusive_scan(
        thrust::device, counts.data(), counts.data() + cells, offsets.data(), std::uint64_t{0}
    );
    std::uint64_t lastOffset = 0;
    std::uint32_t lastCount = 0;
    gpu::check(cudaMemcpy(&lastOffset, offsets.data() + cells - 1, sizeof(lastOffset), cudaMemcpyDeviceToHost), "offsets");
    gpu::check(cudaMemcpy(&lastCount, counts.data() + cells - 1, sizeof(lastCount), cudaMemcpyDeviceToHost), "counts");
    const std::size_t rawTriangles = static_cast<std::size_t>(lastOffset + lastCount);
    counts.reset();

    mesh::MeshIR result;
    result.metadata.source_format = "isosurface";
    if (rawTriangles == 0) {
        if (stats) *stats = local;
        return result;
    }
    if (3 * rawTriangles > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("extractIsoSurface: too many triangles");
    }
    const std::size_t corners = 3 * rawTriangles;
    gpu::DeviceArray<IsoKey> keys(corners);
    emitTrianglesKernel<<<blocksFor(cells), kBlockSize>>>(ctx, conn.data(), cells, offsets.data(), keys.data());
    checkLaunch("emitTrianglesKernel");
    gpu::check(cudaDeviceSynchronize(), "emitTrianglesKernel");
    // Free everything the weld does not need before the large sort.
    offsets.reset();
    conn.reset();
    pointKeys.reset();
    pointOrder.reset();
    leafCodes.reset();
    leafSizes.reset();
    leafCells.reset();

    // Weld: sorted unique vertex keys.
    std::size_t vertexCount = 0;
    gpu::DeviceArray<double> vertexPositions;
    {
        gpu::DeviceArray<IsoKey> unique(corners);
        gpu::check(cudaMemcpy(unique.data(), keys.data(), corners * sizeof(IsoKey), cudaMemcpyDeviceToDevice), "copy keys");
        thrust::sort(thrust::device, unique.data(), unique.data() + corners);
        vertexCount = static_cast<std::size_t>(
            thrust::unique(thrust::device, unique.data(), unique.data() + corners) - unique.data()
        );
        lookupVerticesKernel<<<blocksFor(corners), kBlockSize>>>(unique.data(), vertexCount, keys.data(), corners);
        checkLaunch("lookupVerticesKernel");
        vertexPositions.resizeDiscard(3 * vertexCount);
        vertexPositionsKernel<<<blocksFor(vertexCount), kBlockSize>>>(
            unique.data(), vertexCount, xyz.data(), current.data(), iso, vertexPositions.data()
        );
        checkLaunch("vertexPositionsKernel");
        gpu::check(cudaDeviceSynchronize(), "extractIsoSurface");
    }

    const std::vector<IsoKey> hostIds = keys.download();
    const std::vector<double> hostPositions = vertexPositions.download();
    result.geometry.positions.resize(vertexCount);
    for (std::size_t v = 0; v < vertexCount; ++v) {
        result.geometry.positions[v] = {hostPositions[3 * v], hostPositions[3 * v + 1], hostPositions[3 * v + 2]};
    }
    result.geometry.triangles.reserve(rawTriangles);
    result.attributes.corner_normals.reserve(corners);
    for (std::size_t t = 0; t < rawTriangles; ++t) {
        const auto a = static_cast<std::uint32_t>(hostIds[3 * t]);
        const auto b = static_cast<std::uint32_t>(hostIds[3 * t + 1]);
        const auto c = static_cast<std::uint32_t>(hostIds[3 * t + 2]);
        if (a == b || b == c || a == c) {
            ++local.degenerateDropped;  // crossing exactly on a mesh point
            continue;
        }
        const mesh::Vec3d& pa = result.geometry.positions[a];
        const mesh::Vec3d& pb = result.geometry.positions[b];
        const mesh::Vec3d& pc = result.geometry.positions[c];
        const double u[3] = {pb.x - pa.x, pb.y - pa.y, pb.z - pa.z};
        const double w[3] = {pc.x - pa.x, pc.y - pa.y, pc.z - pa.z};
        double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(length > 0.0)) {
            ++local.degenerateDropped;  // collinear corners
            continue;
        }
        for (double& x : n) x /= length;
        result.geometry.triangles.push_back({a, b, c});
        for (int k = 0; k < 3; ++k) {
            result.attributes.corner_normals.push_back({n[0], n[1], n[2]});
        }
    }
    const std::size_t kept = result.geometry.triangles.size();
    result.attributes.region_ids.assign(kept, 0);
    result.attributes.source_face_ids.resize(kept);
    for (std::size_t t = 0; t < kept; ++t) {
        result.attributes.source_face_ids[t] = t;
    }
    local.triangleCount = kept;
    local.vertexCount = vertexCount;
    local.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (stats) {
        *stats = local;
    }
    return result;
}

IsoSurfaceStats extractIsoSurfaceFromDat(
    const std::string& datPath,
    const std::string& outputPath,
    double iso,
    const std::string& variable
) {
    mesh::TecplotZone zone = mesh::readTecplotDat(datPath);
    const int field = zone.pointVariable(variable);
    if (field < 0) {
        throw std::invalid_argument(
            "extractIsoSurfaceFromDat: " + datPath + " has no point variable '" + variable + "'"
        );
    }
    if (variable != "wall_distance") {
        // fromTecplotZone picks up "wall_distance"; expose the chosen field under that name.
        zone.pointVariableNames[static_cast<std::size_t>(field)] = "wall_distance";
        for (std::size_t i = 0; i < zone.pointVariableNames.size(); ++i) {
            if (static_cast<int>(i) != field && zone.pointVariableNames[i] == "wall_distance") {
                zone.pointVariableNames[i] = "wall_distance_original";
            }
        }
    }
    const mesh::VolumeMesh volume = mesh::fromTecplotZone(zone);
    IsoSurfaceStats stats;
    const mesh::MeshIR surfaceMesh = extractIsoSurface(volume, iso, &stats);
    if (surfaceMesh.geometry.triangles.empty()) {
        throw std::runtime_error("extractIsoSurfaceFromDat: the iso-surface is empty");
    }
    std::string extension = std::filesystem::path(outputPath).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (extension == ".stl") {
        mesh::writeBinaryStl(outputPath, surfaceMesh);
    } else if (extension == ".vtu") {
        mesh::writeVtu(outputPath, surfaceMesh, mesh::VtuOutputEncoding::AppendedRaw);
    } else {
        throw std::invalid_argument("extractIsoSurfaceFromDat: output must be .stl or .vtu");
    }
    return stats;
}

}  // namespace iso
