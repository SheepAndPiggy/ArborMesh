#pragma once

#include "DeviceArray.hpp"
#include "MeshIR.hpp"

#include <cstddef>
#include <cstdint>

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
    std::int32_t triangleCount = 0;
};

// Owns the surface triangles and the LBVH on the GPU.
class SurfaceData {
public:
    SurfaceData() = default;
    explicit SurfaceData(const mesh::Geometry& geometry);

    SurfaceData(const SurfaceData&) = delete;
    SurfaceData& operator=(const SurfaceData&) = delete;
    SurfaceData(SurfaceData&&) noexcept = default;
    SurfaceData& operator=(SurfaceData&&) noexcept = default;

    // Uploads the triangles and builds the LBVH entirely on the GPU.
    void build(const mesh::Geometry& geometry);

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

// Returns true when any surface triangle shares a point with the box.
__device__ inline bool boxIntersectsSurface(const LbvhView& bvh, const BoxD& box) {
    const std::int32_t n = bvh.triangleCount;
    if (n == 0) {
        return false;
    }
    const BoxF query = toBoxF(box);
    const std::int32_t leafBase = n - 1;

    std::int32_t stack[kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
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

}  // namespace surface
