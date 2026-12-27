#pragma once
#include "RefinementDevice.cuh"
#include "SurfaceProximity3D.cuh"

namespace octree::targets {
namespace distances {
using surface::BoxD;
using surface::TriangleD;

__device__ inline double toBox(const BoxD& box,const double* p) {
    double d2=0;
    for (int k=0;k<3;++k) {
        const double d=fmax(0.,fmax(box.lo[k]-p[k],p[k]-box.hi[k]));
        d2+=d*d;
    }
    return d2;
}

// The nearest pair of two disjoint polytopes has a representative on
// vertex/face or edge/edge features. A box edge has just one free axis.
// Minimize the distance in the other two coordinates, then check the
// free coordinate. Endpoints are covered by the two vertex tests.
__device__ inline bool close(const TriangleD& tri,const BoxD& box,double width) {
    if (surface::triangleIntersectsBox(tri,box)) return true;
    if (!width) return false;
    const double limit=__dmul_ru(width,width);
    for (int i=0;i<3;++i) if (toBox(box,tri.v[i])<=limit) return true;
    for (int corner=0;corner<8;++corner) {
        double p[3],q[3];
        for (int k=0;k<3;++k) p[k]=(corner&(1<<k)) ? box.hi[k] : box.lo[k];
        surface::proximity_detail::closest(tri,p,q);
        if (surface::proximity_detail::distance2(p,q)<=limit) return true;
    }
    for (int i=0;i<3;++i) {
        const auto a=tri.v[i],b=tri.v[(i+1)%3];
        for (int axis=0;axis<3;++axis) {
            const int j=(axis+1)%3,k=(axis+2)%3;
            const double u=b[j]-a[j],v=b[k]-a[k],denom=u*u+v*v;
            if (!(denom>0.)) continue;
            for (int e=0;e<4;++e) {
                const double x=(e&1 ? box.hi[j] : box.lo[j])-a[j];
                const double y=(e&2 ? box.hi[k] : box.lo[k])-a[k];
                const double dot=x*u+y*v;
                if (dot<=0. || dot>=denom) continue;
                const double t=dot/denom;
                const double z=a[axis]+t*(b[axis]-a[axis]);
                if (z<box.lo[axis] || z>box.hi[axis]) continue;
                const double dx=x-u*t, dy=y-v*t;
                if (dx*dx+dy*dy<=limit) return true;
            }
        }
    }
    return false;
}

__device__ inline bool within(const BoxD& box,surface::TriangleView3D wall,unsigned body,double width) {
    BoxD padded;
    for (int k=0;k<3;++k) {
        padded.lo[k]=__dsub_rd(box.lo[k],width);
        padded.hi[k]=__dadd_ru(box.hi[k],width);
    }
    const auto outer=surface::toBoxF(padded);
    const double limit=__dmul_ru(width,width);
    const auto& bvh=wall.bvh;
    int stack[surface::kLbvhStackSize],depth=1;
    stack[0]=0;
    while (depth) {
        const int node=stack[--depth];
        if (!surface::overlaps(bvh.boxes[node],outer)) continue;
        // The expanded AABB admits a large corner volume beyond the
        // Euclidean band. Reject that volume using a rounded-down bound.
        const auto& b=bvh.boxes[node];
        double gap2=0.;
        for (int a=0;a<3;++a) {
            const double gap=fmax(0.,fmax(__dsub_rd(box.lo[a],double(b.hi[a])),
                                           __dsub_rd(double(b.lo[a]),box.hi[a])));
            gap2=__fma_rd(gap,gap,gap2);
        }
        if (gap2>limit) continue;
        const int face=node-(bvh.triangleCount-1);
        if (face<0) {
            stack[depth++]=bvh.left[node];
            stack[depth++]=bvh.right[node];
            continue;
        }
        if (body!=UINT32_MAX && surface::proximity_detail::owner(wall,
                surface::proximity_detail::input(wall,face))!=body) continue;
        if (close(bvh.triangles[face],box,width)) return true;
    }
    return false;
}
} // namespace distances

// For a closed surface, the side is constant throughout a box which
// does not touch it. A touching box has distance zero for either width.
__device__ inline bool inBand(const surface::BoxD& box,surface::TriangleView3D wall,
                              DistanceBand3D band) {
    // Distance to a set is 1-Lipschitz. A centre search can certify
    // exclusion, or give a feasible point on the wall. Only the
    // remaining boxes need the full triangle/box minimization.
    const double widest=fmax(band.inside,band.outside);
    if (!widest) return distances::within(box,wall,band.body,0.);
    double p[3],radius2=0,scale=0;
    for (int a=0;a<3;++a) {
        p[a]=.5*box.lo[a]+.5*box.hi[a];
        const double d=box.hi[a]-box.lo[a];
        radius2+=d*d;
        scale+=fabs(box.lo[a])+fabs(box.hi[a]);
    }
    const double radius=.5*sqrt(radius2)+128*DBL_EPSILON*(scale+sqrt(radius2)+widest);
    const auto hit=surface::proximity_detail::search(wall,p,{widest+radius,0.,band.body},-1);
    if (hit.first<0) return false;
    const auto side=band.inside==band.outside ? 0 : surface::proximity_detail::sign(hit,p,wall.bvh);
    const double width=side<0 ? band.inside : side>0 ? band.outside : widest;
    if (sqrt(hit.best)>width+radius) return false;
    if (width>0. && distances::toBox(box,hit.point)<=__dmul_ru(width,width)) return true;
    return distances::within(box,wall,band.body,width);
}
} // namespace octree::targets
