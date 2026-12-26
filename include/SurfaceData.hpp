#pragma once

#include "DeviceArray.hpp"
#include "MeshIR.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define SURFACE_HD __host__ __device__ __forceinline__
#else
#define SURFACE_HD inline
#endif

namespace surface {

// Axis-aligned box in double precision (world coordinates).
struct BoxD {
    double lo[3];
    double hi[3];
};

// Conservative float box used for BVH traversal. Every float box encloses
// the exact double box it was built from (rounded outward).
struct BoxF {
    float lo[3];
    float hi[3];
};

// Triangle corners in double precision, three corners of three coordinates.
struct TriangleD {
    double v[3][3];
};

// Unit normal of a triangle (the side it points to is "outside").
struct NormalD {
    double v[3];
};

// Angle-weighted pseudonormals (Baerentzen & Aanaes 2005) of the features of
// one triangle: n[0..2] vertices a, b, c; n[3] edge ab, n[4] edge ac,
// n[5] edge bc. On a closed, consistently oriented manifold the sign of
// (p - q) . n(feature of q) is the exact inside/outside test for the
// nearest point q, also when q lies on an edge or a vertex.
struct PseudoNormalsD {
    double n[6][3];
};

// Feature of a triangle that holds its closest point (same numbering as
// PseudoNormalsD; 6 = interior of the face).
enum TriangleFeature : int {
    FeatureVertexA = 0,
    FeatureVertexB = 1,
    FeatureVertexC = 2,
    FeatureEdgeAB = 3,
    FeatureEdgeAC = 4,
    FeatureEdgeBC = 5,
    FeatureFace = 6,
};

// Device-side, non-owning view of the LBVH (Karras 2012 layout).
//
// Nodes [0, triangleCount - 1) are internal, nodes
// [triangleCount - 1, 2 * triangleCount - 1) are leaves. Leaf node
// (triangleCount - 1 + i) holds triangles[i] (Morton-sorted order). The root
// is node 0; with one triangle the root is that leaf.
struct LbvhView {
    const BoxF* boxes = nullptr;
    const std::int32_t* left = nullptr;
    const std::int32_t* right = nullptr;
    const TriangleD* triangles = nullptr;
    const NormalD* normals = nullptr;  // per triangle, same order as triangles
    const PseudoNormalsD* pseudoNormals = nullptr;  // per triangle
    std::int32_t triangleCount = 0;
};

// Box-only LBVH for volume queries. Leaves reference input boxes by sortedIds().
class BoxTree {
public:
    explicit BoxTree(const std::vector<BoxD>& bounds, const std::vector<unsigned>& groups = {});
    LbvhView view() const noexcept {
        return {boxes_.data(), left_.data(), right_.data(), nullptr, nullptr, nullptr,
                static_cast<std::int32_t>(ids_.size())};
    }
    const std::uint32_t* sortedIds() const noexcept { return ids_.data(); }

private:
    gpu::DeviceArray<std::uint32_t> ids_;
    gpu::DeviceArray<BoxF> boxes_;
    gpu::DeviceArray<std::int32_t> left_, right_;
};

// Owns the surface triangles and the LBVH on the GPU.
class SurfaceData {
public:
    SurfaceData() = default;
    explicit SurfaceData(const mesh::Geometry& geometry);
    // Uses attributes.corner_normals (three per triangle) as the outward
    // normals; falls back to the winding when they are missing.
    explicit SurfaceData(const mesh::MeshIR& mesh);

    SurfaceData(const SurfaceData&) = delete;
    SurfaceData& operator=(const SurfaceData&) = delete;
    SurfaceData(SurfaceData&&) noexcept = default;
    SurfaceData& operator=(SurfaceData&&) noexcept = default;

    // Uploads the triangles and builds the LBVH entirely on the GPU.
    // Triangle normals are the normalized sum of their three corner normals
    // (cornerNormals, three per triangle); with no corner normals, or when
    // they cancel out, the normal follows the vertex winding (right hand).
    void build(
        const mesh::Geometry& geometry,
        const std::vector<mesh::Vec3d>& cornerNormals = {},
        bool computeNormals = true,
        const std::vector<unsigned>& groups = {}
    );

    bool empty() const noexcept {
        return triangleCount_ == 0;
    }
    std::size_t triangleCount() const noexcept {
        return triangleCount_;
    }
    std::size_t nodeCount() const noexcept {
        return triangleCount_ == 0 ? 0 : 2 * triangleCount_ - 1;
    }

    // Bounding box of all triangles (exact, double precision).
    const BoxD& bounds() const noexcept {
        return bounds_;
    }

    // Original triangle id of each Morton-sorted triangle.
    const gpu::DeviceArray<std::uint32_t>& sortedTriangleIds() const noexcept {
        return sortedIds_;
    }

    LbvhView view() const noexcept;

private:
    std::size_t triangleCount_ = 0;
    BoxD bounds_{};

    gpu::DeviceArray<TriangleD> triangles_;
    gpu::DeviceArray<NormalD> normals_;
    gpu::DeviceArray<PseudoNormalsD> pseudoNormals_;
    gpu::DeviceArray<std::uint32_t> sortedIds_;
    gpu::DeviceArray<BoxF> boxes_;
    gpu::DeviceArray<std::int32_t> left_;
    gpu::DeviceArray<std::int32_t> right_;
};

// ---------------------------------------------------------------------------
// Geometric predicates (host and device).

SURFACE_HD bool overlaps(const BoxF& a, const BoxF& b) {
    return a.lo[0] <= b.hi[0] && b.lo[0] <= a.hi[0] &&
           a.lo[1] <= b.hi[1] && b.lo[1] <= a.hi[1] &&
           a.lo[2] <= b.hi[2] && b.lo[2] <= a.hi[2];
}

// Closed separating-axis test (Akenine-Moller): returns true when the
// triangle and the box share at least one point, touching included.
SURFACE_HD bool triangleIntersectsBox(const TriangleD& tri, const BoxD& box) {
    double c[3];
    double h[3];
    double v[3][3];
    for (int a = 0; a < 3; ++a) {
        c[a] = 0.5 * (box.lo[a] + box.hi[a]);
        h[a] = 0.5 * (box.hi[a] - box.lo[a]);
    }
    for (int k = 0; k < 3; ++k) {
        for (int a = 0; a < 3; ++a) {
            v[k][a] = tri.v[k][a] - c[a];
        }
    }

    // 1. Box face normals: triangle bounds against box extents.
    for (int a = 0; a < 3; ++a) {
        double mn = v[0][a];
        double mx = v[0][a];
        for (int k = 1; k < 3; ++k) {
            mn = v[k][a] < mn ? v[k][a] : mn;
            mx = v[k][a] > mx ? v[k][a] : mx;
        }
        if (mn > h[a] || mx < -h[a]) {
            return false;
        }
    }

    double e[3][3];
    for (int k = 0; k < 3; ++k) {
        const int n = (k + 1) % 3;
        for (int a = 0; a < 3; ++a) {
            e[k][a] = v[n][a] - v[k][a];
        }
    }

    // 2. Nine cross products of box axes with triangle edges.
    for (int k = 0; k < 3; ++k) {
        for (int a = 0; a < 3; ++a) {
            // axis = unit(a) x e[k]
            double axis[3] = {0.0, 0.0, 0.0};
            const int b = (a + 1) % 3;
            const int d = (a + 2) % 3;
            axis[b] = -e[k][d];
            axis[d] = e[k][b];

            double p0 = axis[0] * v[0][0] + axis[1] * v[0][1] + axis[2] * v[0][2];
            double p1 = axis[0] * v[1][0] + axis[1] * v[1][1] + axis[2] * v[1][2];
            double p2 = axis[0] * v[2][0] + axis[1] * v[2][1] + axis[2] * v[2][2];
            double mn = p0 < p1 ? p0 : p1;
            double mx = p0 < p1 ? p1 : p0;
            mn = p2 < mn ? p2 : mn;
            mx = p2 > mx ? p2 : mx;
            const double r = h[0] * (axis[0] < 0 ? -axis[0] : axis[0]) +
                             h[1] * (axis[1] < 0 ? -axis[1] : axis[1]) +
                             h[2] * (axis[2] < 0 ? -axis[2] : axis[2]);
            if (mn > r || mx < -r) {
                return false;
            }
        }
    }

    // 3. Triangle plane.
    const double nrm[3] = {
        e[0][1] * e[1][2] - e[0][2] * e[1][1],
        e[0][2] * e[1][0] - e[0][0] * e[1][2],
        e[0][0] * e[1][1] - e[0][1] * e[1][0],
    };
    const double dist = nrm[0] * v[0][0] + nrm[1] * v[0][1] + nrm[2] * v[0][2];
    const double r = h[0] * (nrm[0] < 0 ? -nrm[0] : nrm[0]) +
                     h[1] * (nrm[1] < 0 ? -nrm[1] : nrm[1]) +
                     h[2] * (nrm[2] < 0 ? -nrm[2] : nrm[2]);
    return !(dist > r || dist < -r);
}

#if defined(__CUDACC__)

// Rounds a double box outward to a float box that encloses it.
__device__ __forceinline__ BoxF toBoxF(const BoxD& box) {
    BoxF out;
    for (int a = 0; a < 3; ++a) {
        out.lo[a] = __double2float_rd(box.lo[a]);
        out.hi[a] = __double2float_ru(box.hi[a]);
    }
    return out;
}

// Maximum LBVH depth is bounded by the 63-bit Morton key plus the 32-bit
// index tie-break, so 128 entries always suffice.
inline constexpr int kLbvhStackSize = 128;

// Return the subtree of a contiguous group-key prefix, or -1 when the
// requested range is not a subtree. In the Karras layout the left child
// index (minus the leaf base for a leaf) identifies the split position.
__device__ inline int groupRoot(LbvhView tree, unsigned first, unsigned last) {
    unsigned begin=0, end=tree.triangleCount;
    int node=0;
    const int base=tree.triangleCount-1;
    while (begin!=first || end!=last) {
        if (node>=base) return -1;
        const int left=tree.left[node];
        const unsigned split=unsigned(left>=base ? left-base : left)+1;
        if (last<=split) { node=left; end=split; }
        else if (first>=split) { node=tree.right[node]; begin=split; }
        else return -1;
    }
    return node;
}

// Returns true when any surface triangle shares a point with the box.
__device__ inline bool boxIntersectsSurface(const LbvhView& bvh, const BoxD& box, int root=0) {
    const std::int32_t n = bvh.triangleCount;
    if (n == 0) {
        return false;
    }
    const BoxF query = toBoxF(box);
    const std::int32_t leafBase = n - 1;

    std::int32_t stack[kLbvhStackSize];
    int top = 0;
    stack[top++] = root;
    while (top > 0) {
        const std::int32_t node = stack[--top];
        if (!overlaps(bvh.boxes[node], query)) {
            continue;
        }
        if (node >= leafBase) {
            if (triangleIntersectsBox(bvh.triangles[node - leafBase], box)) {
                return true;
            }
            continue;
        }
        stack[top++] = bvh.left[node];
        stack[top++] = bvh.right[node];
    }
    return false;
}

#endif  // __CUDACC__

// ---------------------------------------------------------------------------
// Closest point and signed distance.

// Closest point on a triangle to p (Ericson, Real-Time Collision Detection,
// section 5.1.5) and the feature (TriangleFeature) that holds it. Works for
// degenerate triangles as well.
SURFACE_HD int closestPointOnTriangle(
    const TriangleD& tri,
    const double p[3],
    double q[3]
) {
    const double* a = tri.v[0];
    const double* b = tri.v[1];
    const double* c = tri.v[2];
    double ab[3], ac[3], ap[3];
    for (int k = 0; k < 3; ++k) {
        ab[k] = b[k] - a[k];
        ac[k] = c[k] - a[k];
        ap[k] = p[k] - a[k];
    }
    const double d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    const double d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    if (d1 <= 0.0 && d2 <= 0.0) {
        for (int k = 0; k < 3; ++k) q[k] = a[k];
        return FeatureVertexA;
    }
    double bp[3];
    for (int k = 0; k < 3; ++k) bp[k] = p[k] - b[k];
    const double d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    const double d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    if (d3 >= 0.0 && d4 <= d3) {
        for (int k = 0; k < 3; ++k) q[k] = b[k];
        return FeatureVertexB;
    }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double t = d1 / (d1 - d3);
        for (int k = 0; k < 3; ++k) q[k] = a[k] + t * ab[k];
        return FeatureEdgeAB;
    }
    double cp[3];
    for (int k = 0; k < 3; ++k) cp[k] = p[k] - c[k];
    const double d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
    const double d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
    if (d6 >= 0.0 && d5 <= d6) {
        for (int k = 0; k < 3; ++k) q[k] = c[k];
        return FeatureVertexC;
    }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double t = d2 / (d2 - d6);
        for (int k = 0; k < 3; ++k) q[k] = a[k] + t * ac[k];
        return FeatureEdgeAC;
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        for (int k = 0; k < 3; ++k) q[k] = b[k] + t * (c[k] - b[k]);
        return FeatureEdgeBC;
    }
    const double sum = va + vb + vc;
    if (!(sum > 0.0)) {  // degenerate triangle: fall back to vertex a
        for (int k = 0; k < 3; ++k) q[k] = a[k];
        return FeatureVertexA;
    }
    const double v = vb / sum;
    const double w = vc / sum;
    for (int k = 0; k < 3; ++k) q[k] = a[k] + ab[k] * v + ac[k] * w;
    return FeatureFace;
}

// Nearest surface point of a query.
//
// distance >= 0. sign is +1 on the side the normals point to (outside) and
// -1 on the other side; 0 when p lies on the surface. The sign uses the
// angle-weighted pseudonormal of the feature (face, edge or vertex) holding
// the nearest point, which is exact on a closed, consistently oriented
// manifold surface.
struct NearestResult {
    double distance = 0.0;
    double point[3] = {0.0, 0.0, 0.0};
    int sign = 0;
    std::int32_t triangle = -1;  // index in the Morton-sorted order
};

#if defined(__CUDACC__)

// Squared distance from p to the box (0 inside).
__device__ __forceinline__ double boxDistanceSq(const BoxF& box, const double p[3]) {
    double d2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double lo = static_cast<double>(box.lo[a]);
        const double hi = static_cast<double>(box.hi[a]);
        const double d = p[a] < lo ? lo - p[a] : (p[a] > hi ? p[a] - hi : 0.0);
        d2 += d * d;
    }
    return d2;
}

// Exact nearest-triangle search; best-first descent with box pruning.
__device__ inline NearestResult nearestSurfacePoint(const LbvhView& bvh, const double p[3]) {
    NearestResult result;
    const std::int32_t n = bvh.triangleCount;
    if (n == 0) {
        return result;
    }
    const std::int32_t leafBase = n - 1;
    double best = 1.0e300;  // squared distance
    double bestDot = 0.0;   // (p - q) . pseudonormal of the nearest feature

    std::int32_t stack[kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const std::int32_t node = stack[--top];
        if (boxDistanceSq(bvh.boxes[node], p) > best) {
            continue;
        }
        if (node >= leafBase) {
            const std::int32_t t = node - leafBase;
            double q[3];
            const int feature = closestPointOnTriangle(bvh.triangles[t], p, q);
            const double d[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
            const double d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (d2 < best) {
                const double* nrm = feature == FeatureFace
                    ? bvh.normals[t].v
                    : bvh.pseudoNormals[t].n[feature];
                best = d2;
                bestDot = d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2];
                result.triangle = t;
                for (int k = 0; k < 3; ++k) result.point[k] = q[k];
            }
            continue;
        }
        const std::int32_t l = bvh.left[node];
        const std::int32_t r = bvh.right[node];
        const double dl = boxDistanceSq(bvh.boxes[l], p);
        const double dr = boxDistanceSq(bvh.boxes[r], p);
        // Push the farther child first so the nearer one is visited first.
        if (dl <= dr) {
            if (dr <= best) stack[top++] = r;
            if (dl <= best) stack[top++] = l;
        } else {
            if (dl <= best) stack[top++] = l;
            if (dr <= best) stack[top++] = r;
        }
    }
    result.distance = sqrt(best);
    result.sign = best == 0.0 ? 0 : (bestDot >= 0.0 ? 1 : -1);
    return result;
}

#endif  // __CUDACC__

}  // namespace surface
