#pragma once
#include "SurfaceData.hpp"
#include "SurfaceProximity3D.cuh"

#ifdef __CUDACC__
#include <math_constants.h>
#endif

namespace surface {

struct SegmentHit3D {
    int triangle = -1;             // LBVH order
    unsigned inputId = UINT32_MAX;
    double t = 1.;                 // test triangle >= 0, t=1 is a valid hit
};

#ifdef __CUDACC__
namespace segment_detail {

struct Ray {
    double start[3], end[3];
    float originLo[3], originHi[3], invLo[3], invHi[3];
    bool reverse[3];

    __device__ bool init(const double* from,const double* to) {
        bool moving=false;
        for (int i=0;i<3;++i) {
            const double a=from[i],b=to[i];
            if (!isfinite(a) || !isfinite(b)) return false;
            start[i]=a;
            end[i]=b;
            moving|=a!=b;
            reverse[i]=b<a;
            const double x=reverse[i] ? -a : a,y=reverse[i] ? -b : b;
            originLo[i]=__double2float_rd(x);
            originHi[i]=__double2float_ru(x);
            invLo[i]=a==b ? CUDART_INF_F : __frcp_rd(__double2float_ru(__dsub_ru(y,x)));
            // Round-down subtraction of equal numbers can produce -0.
            // Use +infinity as the upper inverse for a parallel slab.
            const float d=__double2float_rd(__dsub_rd(y,x));
            invHi[i]=d>0.f ? __frcp_ru(d) : CUDART_INF_F;
        }
        return moving;
    }

    // Outward bounds only. A parallel ray on a slab face gives 0*inf;
    // fminf/fmaxf leave that bound unchanged. Final tests use doubles.
    __device__ bool overlaps(const BoxF& box,float lo,float hi) const {
        for (int i=0;i<3;++i) {
            const float near=reverse[i] ? -box.hi[i] : box.lo[i];
            const float far=reverse[i] ? -box.lo[i] : box.hi[i];
            lo=fmaxf(lo,__fmul_rd(__fsub_rd(near,originHi[i]),invLo[i]));
            hi=fminf(hi,__fmul_ru(__fsub_ru(far,originLo[i]),invHi[i]));
        }
        return lo<=hi;
    }
};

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

// First test the remaining interval against the plane. This avoids an
// exact predicate at the self-contact of a ray leaving a wall. Near
// either endpoint we still evaluate the original open-interval test.
template<bool any>
__device__ inline double intersect(const Ray& r,const TriangleD& tri,double lower) {
    const auto a=tri.v[0],b=tri.v[1],c=tri.v[2];
    double start=0,end=0,u=0,v=0,tmp,w;
    for (int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        const double ab=(b[j]-a[j])*(c[k]-a[k]),ba=(b[k]-a[k])*(c[j]-a[j]);
        const double d=r.start[i]-a[i],f=r.end[i]-a[i],m=fabs(ab)+fabs(ba);
        start+=(ab-ba)*d; end+=(ab-ba)*f;
        u+=m*fabs(d); v+=m*fabs(f);
    }
    const double first=(1.-lower)*start+lower*end;
    const double margin=128*DBL_EPSILON*(u+lower*v);
    const bool certain=fabs(end)>128*DBL_EPSILON*v && fabs(first)>margin;
    if (certain) {
        if ((first>0)==(end>0)) return 0.;
    } else {
        const int s=side(a,b,c,r.start,start,u);
        if (!s) return 0.; // origin on plane, coplanar or degenerate
        if (s==side(a,b,c,r.end,end,v)) return 0.;
    }
    const int x=side(r.start,r.end,b,c,tmp,w);
    const int y=side(r.start,r.end,c,a,tmp,w);
    if (x*y<0) return 0.;
    const int z=side(r.start,r.end,a,b,tmp,w);
    if (x*z<0 || y*z<0) return 0.;
    if ((any && certain) || end==0.) return 1.;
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
    segment_detail::Ray ray;
    if (!ray.init(start,end)) return hit;
    int stack[kLbvhStackSize],depth=1;
    stack[0]=0;
    const int first=bvh.triangleCount-1;
    while (depth) {
        const auto node=stack[--depth];
        if (!ray.overlaps(bvh.boxes[node],__double2float_rd(tMin),__double2float_ru(hit.t))) continue;
        if (node<first) {
            stack[depth++]=bvh.right[node];
            stack[depth++]=bvh.left[node];
            continue;
        }
        const int i=node-first;
        const double t=segment_detail::intersect<false>(ray,bvh.triangles[i],tMin);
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

namespace segment_detail {
template<bool threaded>
__device__ inline bool visibleHit(const LbvhView& tree,const double* start,const double* end,
                                  double tMin,const int* parents) {
    if (tree.triangleCount<=0 || !tree.triangles || !tree.boxes || !isfinite(tMin) || tMin>=1.)
        return false;
    tMin=fmax(0.,tMin);
    Ray r;
    if (!r.init(start,end)) return false;
    const int first=tree.triangleCount-1;
    int stack[threaded ? 1 : kLbvhStackSize];
    int top=0,node=0;
    for (;;) {
        if (r.overlaps(tree.boxes[node],__double2float_rd(tMin),1.f)) {
            if (node<first) {
                if constexpr(!threaded) stack[top++]=tree.right[node];
                node=tree.left[node];
                continue;
            }
            if (intersect<true>(r,tree.triangles[node-first],tMin)>tMin) return true;
        }
        if constexpr(threaded) {
            while (node && node==tree.right[parents[node]]) node=parents[node];
            if (!node) break;
            node=tree.right[parents[node]];
        } else {
            if (!top) break;
            node=stack[--top];
        }
    }
    return false;
}
} // namespace segment_detail

// Visibility only. Using parents avoids a per-thread traversal stack.
// A null parent array selects the bounded-stack path.
__device__ inline bool anySegmentHit(const LbvhView& tree,const double start[3],const double end[3],
                                     double tMin=0.,const int* parents=nullptr) {
    return parents ? segment_detail::visibleHit<true>(tree,start,end,tMin,parents)
                   : segment_detail::visibleHit<false>(tree,start,end,tMin,nullptr);
}

__device__ inline bool anySegmentHit(TriangleView3D frame,const double start[3],const double end[3],
                                     double tMin=0.) {
    return anySegmentHit(frame.bvh,start,end,tMin,frame.parents);
}
#endif
} // namespace surface
