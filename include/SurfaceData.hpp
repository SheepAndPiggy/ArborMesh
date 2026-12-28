#pragma once

#include "DeviceArray.hpp"
#include "MeshIR.hpp"

#include <cstddef>
#include <cfloat>
#include <cmath>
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

enum class Orientation3D : std::uint8_t { Unknown, Open, Closed, Inconsistent };

// Device arrays in fixed LBVH order. inputIds maps sorted triangles to
// the original concatenated input, bodyIds maps input to zero-based body
// (null for a single body). Normals are optional and belong to this pose.
struct TriangleView3D {
    LbvhView bvh{};
    const unsigned* inputIds = nullptr;
    const unsigned* bodyIds = nullptr;
    const int* parents = nullptr;
    std::uint64_t revision = 0;
    const mesh::Triangle* faces = nullptr; // input order, concatenated vertex indices
    unsigned vertexCount = 0;
    unsigned bodyCount = 1;
    // Input face IDs across AB, BC, CA. -1 open, -2 inconsistent/nonmanifold.
    const int* adjacent = nullptr;
    Orientation3D orientation = Orientation3D::Unknown;
};

// Refit without reordering. Device storage: 2*n-1 parents (root -1),
// n-1 arrivals and 2*n-1 output boxes. Assign posed.boxes to the output
// before querying. This operation does not compute surface normals.
void refitTriangles(LbvhView posed, const int* parents, int* arrivals, BoxF* boxes);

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

namespace overlap_detail {
// Add a floating-point value to a nonoverlapping expansion. Only used
// when the ordinary determinant cannot reliably decide a projection sign.
template<int N> struct Sum {
    double x[N];
    int n=0;
    SURFACE_HD void add(double a) {
        if (!a) return;
        int j=0;
        for (int i=0;i<n;++i) {
            const double b=x[i], s=a+b, z=s-a;
            const double error=(a-(s-z))+(b-z);
            if (error) x[j++]=error;
            a=s;
        }
        if (a) x[j++]=a;
        n=j;
    }
    SURFACE_HD static double mul(double a,double b) {
#ifdef __CUDA_ARCH__
        return __dmul_rn(a,b);
#else
        volatile double rounded=a*b;
        return rounded;
#endif
    }
    SURFACE_HD void product(double a,double b) {
        const double p=mul(a,b);
        add(fma(a,b,-p)); add(p);
    }
    SURFACE_HD void triple(double a,double b,double c) {
        const double p=mul(a,b);
        product(fma(a,b,-p),c); product(p,c);
    }
    SURFACE_HD int sign() const { return !n ? 0 : x[n-1]>0 ? 1 : -1; }
    SURFACE_HD double value() const {
        double a=0;
        for (int i=0;i<n;++i) a+=x[i];
        return a;
    }
};

#ifdef __CUDACC__
#define SURFACE_RARE static __host__ __device__ __noinline__
#else
#define SURFACE_RARE inline
#endif
SURFACE_RARE int edgeSign(double x,double y,double u,double v,double a,double b,
                          double* value=nullptr) {
    // A query can sit one representable step from zero. Shift the
    // binary exponent before forming the products to retain that step.
    const double scale=fmax(fmax(fabs(x),fabs(y)),fmax(fmax(fabs(u),fabs(v)),fmax(fabs(a),fabs(b))));
    const double k=scale<=0x1p130 ? 0x1p180 : 1.;
    x*=k; y*=k; u*=k; v*=k; a*=k; b*=k;
    Sum<12> s;
    s.product(x,v); s.product(-y,u);
    s.product(u,b); s.product(-v,a);
    s.product(a,y); s.product(-b,x);
    if (value) *value=ldexp(s.value(),k==1. ? 0 : -360);
    return s.sign();
}

SURFACE_RARE int planeSign(const TriangleD& tri,const double* p,double* value=nullptr) {
    // det(B-A,C-A,P-A), expanded in the original world coordinates
    // (24 products of three doubles, each occupies at most four terms).
    Sum<96> s;
    const double* q[4]={tri.v[0],tri.v[1],tri.v[2],p};
    double maximum=0;
    for (int j=0;j<4;++j) for (int k=0;k<3;++k)
        maximum=fmax(maximum,fabs(q[j][k]));
    const double scale=maximum<=0x1p130 ? 0x1p180 : 1.;
    for (int i=0;i<4;++i) {
        const auto a=q[(i+1)%4],b=q[(i+2)%4],c=q[(i+3)%4];
        for (int j=0;j<3;++j) {
            const int k=(j+1)%3,l=(j+2)%3;
            const double v=i%2 ? -a[j] : a[j];
            s.triple(v*scale,b[k]*scale,c[l]*scale);
            s.triple(-v*scale,b[l]*scale,c[k]*scale);
        }
    }
    if (value) *value=ldexp(s.value(),scale==1. ? 0 : -540);
    return s.sign();
}
#undef SURFACE_RARE

SURFACE_HD int orient(double x,double y,double u,double v,double a,double b) {
    const double ab=(u-x)*(b-y),ba=(v-y)*(a-x);
    const double d=ab-ba;
    if (fabs(d)>8*DBL_EPSILON*(fabs(ab)+fabs(ba))) return d>0 ? 1 : -1;
    if (((u==x || b==y) && (v==y || a==x)) || (a==u && b==v)) return 0;
    return edgeSign(x,y,u,v,a,b);
}
} // namespace overlap_detail

// Closed separating-axis test. Use the actual box endpoints, including
// when an edge or corner of the box lies exactly on the triangle.
SURFACE_HD bool triangleIntersectsBox(const TriangleD& tri, const BoxD& box) {
    using namespace overlap_detail;
    for (int i=0;i<3;++i) {
        if ((tri.v[0][i]<box.lo[i] && tri.v[1][i]<box.lo[i] && tri.v[2][i]<box.lo[i]) ||
            (tri.v[0][i]>box.hi[i] && tri.v[1][i]>box.hi[i] && tri.v[2][i]>box.hi[i])) return false;
    }
    double lo[3], hi[3], normal[3], magnitude[3];
    bool aligned=false;
    for (int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        const auto a=tri.v[0],b=tri.v[1],c=tri.v[2];
        const double ab=(b[j]-a[j])*(c[k]-a[k]),ba=(b[k]-a[k])*(c[j]-a[j]);
        const double value=ab-ba;
        normal[i]=value;
        magnitude[i]=fabs(ab)+fabs(ba);
        const int s=fabs(value)>8*DBL_EPSILON*magnitude[i] ? (value>0?1:-1) :
            orient(a[j],a[k],b[j],b[k],c[j],c[k]);
        lo[i]=s<0 ? box.hi[i] : box.lo[i];
        hi[i]=s<0 ? box.lo[i] : box.hi[i];
        aligned|=a[i]==b[i] && a[i]==c[i];
        // In each projection the three oriented edges bound the triangle.
        // A collapsed projection has opposite directed edges on one line.
        for (int f=0;f<3;++f) {
            const auto u=tri.v[f],v=tri.v[(f+1)%3];
            if (v[j]==u[j] || v[k]==u[k]) continue;
            const bool cw=s<0;
            const auto x=((v[k]>u[k])!=cw) ? box.lo[j] : box.hi[j];
            const auto y=((v[j]>u[j])!=cw) ? box.hi[k] : box.lo[k];
            const int sign=orient(u[j],u[k],v[j],v[k],x,y);
            if (cw ? sign>0 : sign<0) return false;
        }
    }
    if (aligned) return true;
    for (int side=0;side<2;++side) {
        const auto p=side ? hi : lo;
        double d=0, scale=0;
        for (int i=0;i<3;++i) {
            const auto x=p[i]-tri.v[0][i];
            d+=normal[i]*x;
            scale+=magnitude[i]*fabs(x);
        }
        const int s=fabs(d)>32*DBL_EPSILON*scale ? (d>0?1:-1) : planeSign(tri,p);
        if (side ? s<0 : s>0) return false;
    }
    return true;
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

// Keep the exact predicate's expansion arrays and divergent control flow
// out of the traversal loop. Both the walk and the fallback test the same
// closed triangle, including edge and vertex contact.
namespace overlap_detail {
static __device__ __noinline__ bool leafHit(const TriangleD& triangle, const BoxD& box) {
    return triangleIntersectsBox(triangle, box);
}
}

// Returns true when any surface triangle shares a point with the box.
__device__ inline bool boxIntersectsSurface(const LbvhView& bvh, const BoxD& box, int root=0) {
    const std::int32_t n = bvh.triangleCount;
    if (n == 0) {
        return false;
    }
    const BoxF query = toBoxF(box);
    const std::int32_t leafBase = n - 1;

    // Visit the right child directly. Only its deferred sibling needs
    // storage, avoiding a push followed by an immediate pop of that slot.
    std::int32_t stack[kLbvhStackSize];
    int top = 0, node = root;
    for (unsigned visits = 0; visits < 2u * unsigned(n) - 1; ++visits) {
        if (overlaps(bvh.boxes[node], query)) {
            if (node < leafBase) {
                if (top >= kLbvhStackSize) break;
                stack[top++] = bvh.left[node];
                node = bvh.right[node];
                continue;
            }
            if (overlap_detail::leafHit(bvh.triangles[node - leafBase], box)) return true;
        }
        if (!top) return false;
        node = stack[--top];
    }

    // Never truncate an overlap query. LBVH subtrees cover contiguous
    // leaves. Restrict the fallback to the requested wall or Top group.
    int first = root, last = root;
    while (first < leafBase) first = bvh.left[first];
    while (last < leafBase) last = bvh.right[last];
    for (int i = first; i <= last; ++i) {
        if (overlaps(bvh.boxes[i], query) &&
            overlap_detail::leafHit(bvh.triangles[i - leafBase], box)) return true;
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
    int sign = 0; // also zero if the selected feature has no orientation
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
                    ? (bvh.normals ? bvh.normals[t].v : nullptr)
                    : (bvh.pseudoNormals ? bvh.pseudoNormals[t].n[feature] : nullptr);
                best = d2;
                bestDot = nrm ? d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2] : 0.;
                result.sign = nrm ? 1 : 0;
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
    if (best == 0.0) result.sign=0;
    else if (bestDot<0.) result.sign=-1;
    return result;
}

#endif  // __CUDACC__

}  // namespace surface
