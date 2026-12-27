#pragma once
#include "SurfaceData.hpp"

namespace surface {

struct SegmentHit3D {
    int triangle = -1;             // LBVH order
    unsigned inputId = UINT32_MAX;
    double t = 1.;                 // test triangle >= 0, t=1 is a valid hit
};

#ifdef __CUDACC__
namespace segment_detail {

struct Ray {
    double start[3], end[3], invLo[3], invHi[3];
};

// All intervals include contacts at edges and vertices. Only the final
// intersection comparison excludes the lower endpoint of the segment.
__device__ inline bool overlaps(const Ray& ray,const BoxF& box,double lo,double hi) {
    for (int i=0;i<3;++i) {
        const double a=ray.start[i], b=ray.end[i];
        if (fmax(a,b)<box.lo[i] || fmin(a,b)>box.hi[i]) return false;
        if (a==b) continue;
        const double enter=b>a ? __dsub_rd(box.lo[i],a) : __dsub_rd(a,box.hi[i]);
        const double exit=b>a ? __dsub_ru(box.hi[i],a) : __dsub_ru(a,box.lo[i]);
        if (enter>0) lo=fmax(lo,__dmul_rd(enter,ray.invLo[i]));
        hi=fmin(hi,__dmul_ru(exit,ray.invHi[i]));
    }
    return lo<=hi;
}

// Signed volume of a tetrahedron. Fall back only for cancellation, e.g.
// a nearly parallel crossing or a line passing through a shared edge.
__device__ inline int side(const double* a,const double* b,const double* c,
                           const double* p,double& value,double& magnitude) {
    double sum=0, scale=0;
    for (int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        const double u=(b[j]-a[j])*(c[k]-a[k]),v=(b[k]-a[k])*(c[j]-a[j]);
        const double d=p[i]-a[i];
        sum+=(u-v)*d;
        scale+=(fabs(u)+fabs(v))*fabs(d);
    }
    value=sum;
    magnitude=scale;
    if (fabs(sum)>32*DBL_EPSILON*scale) return sum>0 ? 1 : -1;
    if (!scale) return 0;
    const TriangleD tri={{{a[0],a[1],a[2]},{b[0],b[1],b[2]},{c[0],c[1],c[2]}}};
    magnitude=0.; // value already uses the expanded determinant
    return overlap_detail::planeSign(tri,p,&value);
}

// Compute the crossing parameter from the shared feature alone so its
// value is independent of the two incident planes and their orientations.
__device__ inline double edgeTime(const Ray& r,const double* a,const double* b) {
    int dim=0;
    double size=-1;
    for (int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        double d=fabs((r.end[j]-r.start[j])*(b[k]-a[k])-(r.end[k]-r.start[k])*(b[j]-a[j]));
        if (d>size) { size=d; dim=i; }
    }
    for (int pass=0;pass<3;++pass) {
        const int j=(dim+pass+1)%3,k=(dim+pass+2)%3;
        double x,y;
        overlap_detail::edgeSign(a[j],a[k],b[j],b[k],r.start[j],r.start[k],&x);
        overlap_detail::edgeSign(a[j],a[k],b[j],b[k],r.end[j],r.end[k],&y);
        if (x!=y) return x/(x-y);
    }
    return 0.;
}

__device__ inline double intersect(const Ray& r,const TriangleD& tri) {
    const auto a=tri.v[0], b=tri.v[1], c=tri.v[2];
    double start,end,tmp,u,v,w;
    const int s=side(a,b,c,r.start,start,u);
    if (!s) return 0.; // origin on the plane, coplanar, or degenerate
    const int e=side(a,b,c,r.end,end,v);
    if (s==e) return 0.;
    const int x=side(r.start,r.end,b,c,tmp,w);
    const int y=side(r.start,r.end,c,a,tmp,w);
    if (x*y<0) return 0.;
    const int z=side(r.start,r.end,a,b,tmp,w);
    if (x*z<0 || y*z<0) return 0.;
    if (!e) return 1.;
    if (int(x==0)+int(y==0)+int(z==0)>=2) {
        const auto vertex=x ? a : y ? b : c;
        int i=0;
        for (int j=1;j<3;++j)
            if (fabs(r.end[j]-r.start[j])>fabs(r.end[i]-r.start[i])) i=j;
        return (vertex[i]-r.start[i])/(r.end[i]-r.start[i]);
    }
    if (!x) return edgeTime(r,b,c);
    if (!y) return edgeTime(r,c,a);
    if (!z) return edgeTime(r,a,b);
    // A reliable sign need not give an accurate parameter on a grazing
    // ray. Restore precision only for actual hits with cancellation.
    if (fabs(start)<u/16.) overlap_detail::planeSign(tri,r.start,&start);
    if (fabs(end)<v/16.) overlap_detail::planeSign(tri,r.end,&end);
    return start/(start-end);
}

} // namespace segment_detail

// First transverse hit with start+t*(end-start), t in (max(0,tMin),1].
// Two-sided triangles, closed edges. An exact tie selects the minimum
// input ID (or sorted index without a mapping). No normals required.
__device__ inline SegmentHit3D firstSegmentHit(const LbvhView& bvh,const double start[3],
                                               const double end[3],double tMin=0.,
                                               const unsigned* inputIds=nullptr) {
    SegmentHit3D hit;
    if (bvh.triangleCount<=0 || !bvh.triangles || !bvh.boxes ||
        !isfinite(tMin) || tMin>=1.) return hit;
    tMin=fmax(tMin,0.);
    segment_detail::Ray ray{};
    bool moving=false;
    for (int i=0;i<3;++i) {
        const double a=start[i],b=end[i];
        if (!isfinite(a) || !isfinite(b)) return hit;
        ray.start[i]=a;
        ray.end[i]=b;
        if (a==b) continue;
        moving=true;
        const double hi=fmax(a,b),lo=fmin(a,b);
        ray.invLo[i]=__ddiv_rd(1.,__dsub_ru(hi,lo));
        ray.invHi[i]=__ddiv_ru(1.,__dsub_rd(hi,lo));
    }
    if (!moving) return hit;
    int stack[kLbvhStackSize],depth=1;
    stack[0]=0;
    const int first=bvh.triangleCount-1;
    while (depth) {
        const auto node=stack[--depth];
        if (!segment_detail::overlaps(ray,bvh.boxes[node],tMin,hit.t)) continue;
        if (node<first) {
            stack[depth++]=bvh.right[node];
            stack[depth++]=bvh.left[node];
            continue;
        }
        const int i=node-first;
        const double t=segment_detail::intersect(ray,bvh.triangles[i]);
        const unsigned id=inputIds ? inputIds[i] : unsigned(i);
        if (t>tMin && (t<hit.t || (t==hit.t && (hit.triangle<0 || id<hit.inputId))))
            hit={i,id,t};
    }
    return hit;
}

__device__ inline SegmentHit3D firstSegmentHit(TriangleView3D surface,const double start[3],
                                               const double end[3],double tMin=0.) {
    return firstSegmentHit(surface.bvh,start,end,tMin,surface.inputIds);
}
#endif
} // namespace surface
