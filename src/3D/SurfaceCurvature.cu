#include "SurfaceCurvature.hpp"

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace feature {
namespace {

using surface::TriangleD;
using EdgeKey = std::uint64_t;
constexpr EdgeKey invalidEdge = ~EdgeKey{0};
constexpr double pi = 3.14159265358979323846;
constexpr int blockSize = 128;

struct Vec {
    double x, y, z;
};
struct Tensor {
    double a, b, c;
};  // symmetric [a b; b c]
struct Frame {
    Vec u, n;
    double scale;
};

__device__ Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ Vec operator*(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ Vec operator/(Vec a, double s) { return {a.x / s, a.y / s, a.z / s}; }
__device__ double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ double maxAbs(Vec a) { return fmax(fabs(a.x), fmax(fabs(a.y), fabs(a.z))); }
__device__ Vec unit(Vec a) { return a / sqrt(dot(a, a)); }
__device__ Vec point(const TriangleD& t, int c) { return {t.v[c][0], t.v[c][1], t.v[c][2]}; }
__device__ int nextCorner(int i) { return i % 3 == 2 ? i - 2 : i + 1; }

__global__ void buildFrames(const TriangleD* triangles, int count, Frame* frames) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const TriangleD& tri = triangles[t];
    Vec ab = point(tri, 1) - point(tri, 0), ac = point(tri, 2) - point(tri, 0);
    double scale = fmax(maxAbs(ab), maxAbs(ac));
    frames[t] = {};
    if (!(scale > 0 && isfinite(scale))) return;
    ab = ab / scale;
    ac = ac / scale;
    Vec bc = ac - ab, n = cross(ab, ac);
    // Scale-relative area test also rejects repeated and collinear corners.
    if (!(dot(n, n) > (32 * DBL_EPSILON) * (32 * DBL_EPSILON))) return;
    Vec u = dot(ab, ab) >= dot(ac, ac) ? ab : ac;
    if (dot(bc, bc) > dot(u, u)) u = bc;
    frames[t] = {unit(u), unit(n), scale};
}

struct PositionLess {
    const TriangleD* triangles;
    __host__ __device__ bool operator()(int i, int j) const {
        const double* a = triangles[i / 3].v[i % 3];
        const double* b = triangles[j / 3].v[j % 3];
        for (int k = 0; k < 3; ++k) {
            if (a[k] < b[k]) return true;
            if (a[k] > b[k]) return false;
            // Place NaNs after numeric values to preserve strict weak ordering.
            if (isnan(a[k]) != isnan(b[k])) return isnan(b[k]);
        }
        return false;
    }
};

__global__ void markVertexStarts(PositionLess less, const int* order, int count, int* group) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) group[i] = (i && less(order[i - 1], order[i])) ? i : 0;
}
__global__ void labelVertices(const int* order, const int* group, int count, int* vertex) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) vertex[order[i]] = group[i];
}
__global__ void makeEdgeKeys(const int* vertex, const Frame* frames, int count, EdgeKey* keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int a = vertex[i], b = vertex[nextCorner(i)];
    keys[i] = frames[i / 3].scale ? (EdgeKey(min(a, b)) << 32) | EdgeKey(max(a, b)) : invalidEdge;
}

// Shared exact coordinate welding and edge sorting for curvature and medial
// classification. SizeField requests adjacency during its curvature pass.
void prepareTopology(surface::LbvhView bvh, gpu::DeviceArray<Frame>& frames,
                     gpu::DeviceArray<int>& vertex, gpu::DeviceArray<int>& order,
                     gpu::DeviceArray<int>& groups, gpu::DeviceArray<EdgeKey>& keys) {
    const int nt = bvh.triangleCount, nc = 3 * nt;
    const int tb = 1 + (nt - 1) / blockSize, cb = 1 + (nc - 1) / blockSize;
    buildFrames<<<tb, blockSize>>>(bvh.triangles, nt, frames.data());
    thrust::sequence(thrust::device, order.data(), order.data() + nc);
    PositionLess less{bvh.triangles};
    thrust::sort(thrust::device, order.data(), order.data() + nc, less);
    markVertexStarts<<<cb, blockSize>>>(less, order.data(), nc, groups.data());
    thrust::inclusive_scan(thrust::device, groups.data(), groups.data() + nc, groups.data(),
                           thrust::maximum<int>{});
    labelVertices<<<cb, blockSize>>>(order.data(), groups.data(), nc, vertex.data());
    thrust::sequence(thrust::device, order.data(), order.data() + nc);
    makeEdgeKeys<<<cb, blockSize>>>(vertex.data(), frames.data(), nc, keys.data());
    thrust::sort_by_key(thrust::device, keys.data(), keys.data() + nc, order.data());
}

__global__ void extractAdjacency(const EdgeKey* keys, const int* order, const int* vertex,
                                 const Frame* frames, int count, FaceAdjacency* adjacency) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int a = order[i], e = a % 3;
    auto& face = adjacency[a / 3];
    face.neighbor[e] = -2;
    face.turnDegrees[e] = 0;
    if (keys[i] == invalidEdge) return;
    const bool prev = i > 0 && keys[i - 1] == keys[i];
    const bool next = i + 1 < count && keys[i + 1] == keys[i];
    if (!prev && !next) { face.neighbor[e] = -1; return; }
    if ((prev && next) || (i >= 2 && keys[i-2] == keys[i]) ||
        (i + 2 < count && keys[i+2] == keys[i])) return;
    const int b = order[prev ? i-1 : i+1];
    // Consistent winding traverses a manifold edge in opposite directions.
    if (a / 3 == b / 3 || vertex[a] != vertex[nextCorner(b)] ||
        vertex[nextCorner(a)] != vertex[b]) return;
    const Vec na = frames[a / 3].n, nb = frames[b / 3].n;
    const Vec axis = cross(na, nb);
    face.neighbor[e] = b / 3;
    face.turnDegrees[e] = atan2(sqrt(dot(axis,axis)), dot(na,nb)) * (180 / pi);
}

// Join corner components across smooth edges only. Linking the higher root to
// the lower root keeps concurrent unions acyclic and yields a canonical fan ID.
__device__ void join(int* parent, int a, int b) {
    while (a != b) {
        int hi = max(a, b), lo = min(a, b);
        int old = atomicCAS(parent + hi, hi, lo);
        if (old == hi) return;
        a = old;
        b = lo;
    }
}

__global__ void classifyEdges(const EdgeKey* keys, const int* order, const int* vertex,
                              const Frame* frames, int count, double angle, int* parent,
                              int* sharpVertex, unsigned char* edgeFlag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int a = order[i], an = nextCorner(a);
    EdgeKey key = keys[i];
    edgeFlag[a] = 0;
    if (key == invalidEdge) return;
    bool prev = i > 0 && keys[i - 1] == key;
    bool next = i + 1 < count && keys[i + 1] == key;
    if (!prev && !next) return;  // open boundary
    bool multiple =
        (prev && next) || (i >= 2 && keys[i - 2] == key) || (i < count - 2 && keys[i + 2] == key);
    if (!multiple) {
        int b = order[prev ? i - 1 : i + 1], bn = nextCorner(b);
        Vec na = frames[a / 3].n, nb = frames[b / 3].n;
        Vec axis = cross(na, nb);
        // Allow for roundoff in the two independently normalized face normals.
        if (atan2(sqrt(dot(axis, axis)), dot(na, nb)) <= angle + 8 * DBL_EPSILON) {
            if (!prev) {
                if (vertex[a] == vertex[b]) {
                    join(parent, a, b);
                    join(parent, an, bn);
                } else {
                    join(parent, a, bn);
                    join(parent, an, b);
                }
            }
            return;
        }
    }
    edgeFlag[a] = 1;
    atomicExch(sharpVertex + vertex[a], 1);
    atomicExch(sharpVertex + vertex[an], 1);
}

__global__ void findFans(const int* parent, int count, int* fan) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int root = i;
    while (parent[root] != root) root = parent[root];
    fan[i] = root;
}

// fanKeys and order group the corners by fan. One writer per fan gives the
// arithmetic means a reproducible order, including at high-valence vertices.
__global__ void fanNormals(const int* fanKeys, const int* order, int count, const Frame* frames,
                           Vec* normals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || (i && fanKeys[i - 1] == fanKeys[i])) return;
    int root = fanKeys[i];
    Vec sum{};
    for (int j = i; j < count && fanKeys[j] == root; ++j) sum = sum + frames[order[j] / 3].n;
    normals[root] = dot(sum, sum) > DBL_EPSILON * DBL_EPSILON ? unit(sum) : frames[root / 3].n;
}

__global__ void fitTensors(const TriangleD* triangles, const Frame* frames, const int* fan,
                           const Vec* normals, int count, Tensor* tensors) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    Frame f = frames[t];
    tensors[t] = {};
    if (!f.scale) return;
    Vec v = cross(f.n, f.u);
    double xx = 0, xy = 0, yy = 0;
    double ra = 0, rb = 0, rc = 0;
    for (int e = 0; e < 3; ++e) {
        int j = (e + 1) % 3;
        Vec edge = (point(triangles[t], j) - point(triangles[t], e)) / f.scale;
        Vec dn = normals[fan[3 * t + j]] - normals[fan[3 * t + e]];
        double x = dot(edge, f.u), y = dot(edge, v), p = dot(dn, f.u), q = dot(dn, v);
        xx += x * x;
        xy += x * y;
        yy += y * y;
        ra += x * p;
        rb += y * p + x * q;
        rc += y * q;
    }
    // Eq. (6): minimize (a*x+b*y-p)^2 + (b*x+c*y-q)^2 on all three edges.
    // Eliminate a and c from the 3x3 symmetric normal equations first.
    double s = xx + yy - xy * (xy / xx + xy / yy);
    if (!(s > 0)) return;
    double b = (rb - xy * (ra / xx + rc / yy)) / s;
    tensors[t] = {(ra - xy * b) / xx / f.scale, b / f.scale, (rc - xy * b) / yy / f.scale};
}

__device__ Vec tangent(Vec n) {
    Vec axis = fabs(n.x) < 0.8 ? Vec{1, 0, 0} : Vec{0, 1, 0};
    return unit(cross(axis, n));
}

__device__ Tensor transport(Tensor s, Frame f, Vec n, Vec u, Vec v) {
    // Shortest-arc rotation from the triangle normal to the fan normal.
    Vec axis = cross(f.n, n), ru = f.u;
    double sine = sqrt(dot(axis, axis));
    if (sine > 8 * DBL_EPSILON) {
        axis = axis / sine;
        double cosine = dot(f.n, n);
        ru = f.u * cosine + cross(axis, f.u) * sine + axis * (dot(axis, f.u) * (1 - cosine));
    }
    // In the antiparallel limit take f.u as the half-turn axis.
    Vec rv = cross(n, ru);
    double x = dot(u, ru), y = dot(u, rv), z = dot(v, ru), w = dot(v, rv);
    double a = s.a * x + s.b * y, b = s.b * x + s.c * y;
    return {x * a + y * b, z * a + w * b, z * z * s.a + 2 * z * w * s.b + w * w * s.c};
}

__global__ void sizeFans(const int* fanKeys, const int* order, int count, const Frame* frames,
                         const Tensor* tensors, const Vec* normals, const int* vertex,
                         const int* sharpVertex, double density, double hMin, double hMax,
                         double* cornerH) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || (i && fanKeys[i - 1] == fanKeys[i])) return;
    int root = fanKeys[i], end = i;
    while (end < count && fanKeys[end] == root) ++end;
    double h = hMax;
    if (sharpVertex[vertex[root]]) {
        h = hMin;
    } else if (frames[root / 3].scale) {
        Vec n = normals[root], u = tangent(n), v = cross(n, u);
        Tensor mean{};
        for (int j = i; j < end; ++j) {
            int t = order[j] / 3;
            Tensor s = transport(tensors[t], frames[t], n, u, v);
            mean.a += s.a;
            mean.b += s.b;
            mean.c += s.c;
        }
        // max(|lambda_1|,|lambda_2|) of the symmetric mean, then Eq. (1).
        double k = (fabs(mean.a + mean.c) + hypot(mean.a - mean.c, 2 * mean.b)) * (0.5 / (end - i));
        if (k > 0) h = fmin(hMax, fmax(hMin, (2 * pi / density) / k));
    }
    for (int j = i; j < end; ++j) cornerH[order[j]] = h;
}

__global__ void packEdges(const unsigned char* flags, int count, unsigned char* output) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count) output[t] = flags[3 * t] | (flags[3 * t + 1] << 1) | (flags[3 * t + 2] << 2);
}

}  // namespace

void computeCurvature(surface::LbvhView bvh, double sharpAngleDegrees, double pointsPerCircle,
                      double hMin, double hMax, double* cornerH, unsigned char* sharpEdges,
                      FaceAdjacency* adjacency) {
    int nt = bvh.triangleCount;
    if (nt < 0 || nt > INT_MAX / 3) throw std::invalid_argument("unsupported curvature triangle count");
    if (!nt) return;
    if (!bvh.triangles || !cornerH || !sharpEdges ||
        !(sharpAngleDegrees >= 0 && sharpAngleDegrees <= 180) ||
        !(pointsPerCircle > 0 && std::isfinite(pointsPerCircle)) ||
        !(hMin > 0 && hMax >= hMin && std::isfinite(hMax))) {
        throw std::invalid_argument("invalid surface curvature arguments");
    }
    int nc = 3 * nt, tb = 1 + (nt - 1) / blockSize, cb = 1 + (nc - 1) / blockSize;
    gpu::DeviceArray<Frame> frames(nt);
    gpu::DeviceArray<int> vertex(nc), order(nc), fan(nc), fanKeys(nc), sharpVertex(nc);
    gpu::DeviceArray<EdgeKey> keys(nc);
    prepareTopology(bvh, frames, vertex, order, fanKeys, keys);
    if (adjacency) extractAdjacency<<<cb, blockSize>>>(keys.data(), order.data(), vertex.data(),
                                                      frames.data(), nc, adjacency);
    sharpVertex.fillBytes(0);
    {
        gpu::DeviceArray<int> parent(nc);
        gpu::DeviceArray<unsigned char> flags(nc);
        thrust::sequence(thrust::device, parent.data(), parent.data() + nc);
        classifyEdges<<<cb, blockSize>>>(keys.data(), order.data(), vertex.data(), frames.data(), nc,
                                         sharpAngleDegrees * (pi / 180), parent.data(),
                                         sharpVertex.data(), flags.data());
        packEdges<<<tb, blockSize>>>(flags.data(), nt, sharpEdges);
        findFans<<<cb, blockSize>>>(parent.data(), nc, fan.data());
        gpu::check(cudaGetLastError(), "curvature fan construction");
    }
    gpu::check(cudaMemcpy(fanKeys.data(), fan.data(), sizeof(int) * nc, cudaMemcpyDeviceToDevice),
               "copy curvature fan IDs");
    thrust::sequence(thrust::device, order.data(), order.data() + nc);
    thrust::stable_sort_by_key(thrust::device, fanKeys.data(), fanKeys.data() + nc, order.data());
    gpu::DeviceArray<Vec> normals(nc);
    gpu::DeviceArray<Tensor> tensors(nt);
    fanNormals<<<cb, blockSize>>>(fanKeys.data(), order.data(), nc, frames.data(), normals.data());
    fitTensors<<<tb, blockSize>>>(bvh.triangles, frames.data(), fan.data(), normals.data(), nt,
                                  tensors.data());
    sizeFans<<<cb, blockSize>>>(fanKeys.data(), order.data(), nc, frames.data(), tensors.data(),
                                normals.data(), vertex.data(), sharpVertex.data(), pointsPerCircle, hMin,
                                hMax, cornerH);
    gpu::check(cudaGetLastError(), "surface curvature sizing");
    gpu::check(cudaStreamSynchronize(0), "surface curvature execution");
}

void computeFaceAdjacency(surface::LbvhView bvh, FaceAdjacency* adjacency) {
    const int nt = bvh.triangleCount;
    if (nt < 0 || nt > INT_MAX / 3 || (nt && (!bvh.triangles || !adjacency)))
        throw std::invalid_argument("invalid face adjacency arguments");
    if (!nt) return;
    const int nc = 3 * nt, cb = 1 + (nc - 1) / blockSize;
    gpu::DeviceArray<Frame> frames(nt);
    gpu::DeviceArray<int> vertex(nc), order(nc), groups(nc);
    gpu::DeviceArray<EdgeKey> keys(nc);
    prepareTopology(bvh, frames, vertex, order, groups, keys);
    extractAdjacency<<<cb, blockSize>>>(keys.data(), order.data(), vertex.data(), frames.data(),
                                       nc, adjacency);
    gpu::check(cudaGetLastError(), "medial face adjacency");
}

}  // namespace feature
