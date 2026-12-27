#pragma once
#include "SurfaceData.hpp"
#include <limits>
#include <span>

namespace surface {
struct QueryOptions3D {
    double maxDistance=std::numeric_limits<double>::infinity();
    double tieDistance=0.; // absolute distance between nearest and competing hit
    unsigned body=UINT32_MAX; // all bodies
};

struct SurfaceSample3D {
    mesh::Vec3d point;       // closest location
    mesh::Vec3d normal;      // normalized feature pseudonormal, if supplied
    mesh::Vec3d faceNormal;  // normalized oriented face normal, if supplied
    double weights[3]{};     // in the original face's corner order
    double distance=std::numeric_limits<double>::infinity();
    unsigned inputId=UINT32_MAX,bodyId=UINT32_MAX;
    int triangle=-1, feature=-1, sign=0;
    int alternative=-1;       // sorted ID within tieDistance, -1 if unique
};

// The optional in/out hint array contains sorted triangle indices, one
// per point. Initialize it to -1 once. Each hint is re-evaluated against
// the current geometry, and may be wrong or stale without changing results.
void querySurface(TriangleView3D surface,std::span<const mesh::Vec3d> points,
                  std::span<SurfaceSample3D> samples,QueryOptions3D options={},
                  std::span<int> hints={},cudaStream_t stream=nullptr);

#ifdef __CUDACC__
namespace proximity_detail {
__device__ inline double norm2(const double* d) {
    return d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
}

__device__ inline double diff(double a,double b,double c,double d) {
    const double p=__dmul_rn(c,d);
    return fma(a,b,-p)+fma(-c,d,p);
}

__device__ inline double distance2(const double* p,const double* q) {
    double a[3];
    for (int k=0;k<3;++k) a[k]=p[k]-q[k];
    return norm2(a);
}

// The coordinate projection normal to the largest component avoids
// subtracting nearly equal squared dot products on very thin triangles.
__device__ inline int dominant(const double* d) {
    int i=fabs(d[0])>=fabs(d[1]) ? 0 : 1;
    return fabs(d[i])>=fabs(d[2]) ? i : 2;
}

__device__ inline void weights(const TriangleD& t,const double* q,int axis,double* w) {
    const int a=(axis+1)%3,b=(axis+2)%3;
    for (int k=0;k<3;++k) {
        const auto x=t.v[(k+1)%3],y=t.v[(k+2)%3];
        w[k]=diff(x[a]-q[a],y[b]-q[b],x[b]-q[b],y[a]-q[a]);
    }
}

__device__ inline void normal(const TriangleD& tri,double* n) {
    for (int k=0;k<3;++k) {
        const int i=(k+1)%3,j=(k+2)%3;
        n[k]=diff(tri.v[1][i]-tri.v[0][i],tri.v[2][j]-tri.v[0][j],
                  tri.v[1][j]-tri.v[0][j],tri.v[2][i]-tri.v[0][i]);
    }
}

__device__ inline int closest(const TriangleD& tri,const double* p,double* q) {
    double n[3],ab[3],ac[3];
    for (int k=0;k<3;++k) {
        ab[k]=tri.v[1][k]-tri.v[0][k];
        ac[k]=tri.v[2][k]-tri.v[0][k];
    }
    for (int k=0;k<3;++k) {
        int i=(k+1)%3,j=(k+2)%3;
        n[k]=ab[i]*ac[j]-ab[j]*ac[i];
    }
    const double approx=norm2(n);
    const double scale=fmax(norm2(ab),norm2(ac));
    if (approx>1.e-8*scale*scale) return closestPointOnTriangle(tri,p,q);
    normal(tri,n);
    const auto area=norm2(n);
    if (area>0.) {
        double offset=0;
        for (int k=0;k<3;++k) offset+=(p[k]-tri.v[0][k])*n[k];
        for (int k=0;k<3;++k) q[k]=p[k]-(offset/area)*n[k];
        double w[3];
        const int axis=dominant(n);
        weights(tri,q,axis,w);
        if (w[0]*n[axis]>0. && w[1]*n[axis]>0. && w[2]*n[axis]>0.) return FeatureFace;
    }
    double best=DBL_MAX;
    int feature=FeatureVertexA;
    constexpr int edge[]={FeatureEdgeAB,FeatureEdgeBC,FeatureEdgeAC};
    for (int a=0;a<3;++a) {
        const int b=(a+1)%3;
        double u[3],v[3],dot=0;
        for (int k=0;k<3;++k) {
            u[k]=tri.v[b][k]-tri.v[a][k];
            dot+=(p[k]-tri.v[a][k])*u[k];
        }
        const double l=norm2(u),t=l>0 ? fmin(1.,fmax(0.,dot/l)) : 0.;
        for (int k=0;k<3;++k) v[k]=t==1 ? tri.v[b][k] : tri.v[a][k]+t*u[k];
        const auto d=distance2(p,v);
        if (d<best) {
            best=d;
            feature=t==0 ? a : t==1 ? b : edge[a];
            for (int k=0;k<3;++k) q[k]=v[k];
        }
    }
    return feature;
}

__device__ inline unsigned input(TriangleView3D v,int t) {
    return v.inputIds ? v.inputIds[t] : unsigned(t);
}

__device__ inline unsigned owner(TriangleView3D v,unsigned id) {
    return v.bodyIds ? v.bodyIds[id] : 0;
}

__device__ inline mesh::Vec3d unit(const double* v) {
    if (!v) return {};
    const auto length=sqrt(norm2(v));
    if (!(length>0)) return {};
    return {v[0]/length,v[1]/length,v[2]/length};
}

struct Closest {
    double best=DBL_MAX,second=DBL_MAX;
    int first=-1,other=-1,feature=-1;
    double point[3]{};

    __device__ void consider(TriangleView3D v,const double* p,int t,unsigned body) {
        if (body!=UINT32_MAX && owner(v,input(v,t))!=body) return;
        double q[3];
        const int f=closest(v.bvh.triangles[t],p,q);
        const double d=distance2(p,q);
        if (d<best || (d==best && first>=0 && input(v,t)<input(v,first))) {
            second=best; other=first;
            first=t; best=d; feature=f;
            for (int k=0;k<3;++k) point[k]=q[k];
        } else if (d<second || (d==second && other>=0 && input(v,t)<input(v,other))) {
            second=d; other=t;
        }
    }
};

// Round squared node distances down and the current search radius up.
// The L1 conversion error bounds the displacement of the double query
// point. Only the filter and visit order use floats.
struct Bounds {
    float p[3];
    double error=0;
    __device__ Bounds(const double* q) {
        for (int i=0;i<3;++i) {
            p[i]=__double2float_rn(q[i]);
            error=__dadd_ru(error,fabs(q[i]-double(p[i])));
        }
    }
    __device__ float upper(const Closest& c,QueryOptions3D opts) const {
        const double r=fmin(opts.maxDistance,__dadd_ru(__dsqrt_ru(c.best),opts.tieDistance));
        const float extent=__double2float_ru(__dadd_ru(error,__dmul_ru(r,1.+32*DBL_EPSILON)));
        return __fmul_ru(extent,extent);
    }
    __device__ float lower(const BoxF& box) const {
        float d2=0;
        for (int i=0;i<3;++i) {
            const float d=fmaxf(0.f,fmaxf(__fsub_rd(box.lo[i],p[i]),__fsub_rd(p[i],box.hi[i])));
            d2=__fmaf_rd(d,d,d2);
        }
        return d2;
    }
};

__device__ inline Closest search(TriangleView3D v,const double* p,QueryOptions3D options,int hint) {
    Closest c;
    const auto bvh=v.bvh;
    if (bvh.triangleCount<=0 || !bvh.triangles || !bvh.boxes ||
        !isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
        !(options.maxDistance>=0.) || !(options.tieDistance>=0.) ||
        (options.body!=UINT32_MAX && options.body>=v.bodyCount)) return c;
    if (unsigned(hint)<unsigned(bvh.triangleCount)) c.consider(v,p,hint,options.body);
    const Bounds bounds(p);
    auto cutoff=bounds.upper(c,options);
    int stack[kLbvhStackSize],top=1;
    stack[0]=0;
    while (top) {
        const int node=stack[--top];
        if (bounds.lower(bvh.boxes[node])>cutoff) continue;
        const int t=node-(bvh.triangleCount-1);
        if (t>=0) {
            if (t==hint) continue;
            const auto old=c.best;
            c.consider(v,p,t,options.body);
            if (c.best<old) cutoff=bounds.upper(c,options);
        } else {
            const int l=bvh.left[node],r=bvh.right[node];
            const auto dl=bounds.lower(bvh.boxes[l]),dr=bounds.lower(bvh.boxes[r]);
            if (dl<dr) {
                if (dr<=cutoff) stack[top++]=r;
                if (dl<=cutoff) stack[top++]=l;
            } else {
                if (dl<=cutoff) stack[top++]=l;
                if (dr<=cutoff) stack[top++]=r;
            }
        }
    }
    return c;
}

__device__ inline const double* featureNormal(const LbvhView& bvh,int t,int f) {
    return f==FeatureFace ? (bvh.normals ? bvh.normals[t].v : nullptr)
                          : (bvh.pseudoNormals ? bvh.pseudoNormals[t].n[f] : nullptr);
}

__device__ inline int sign(const Closest& hit,const double* p,const LbvhView& bvh) {
    const auto n=featureNormal(bvh,hit.first,hit.feature);
    if (!n || !hit.best || !norm2(n)) return 0;
    double dot=0;
    for (int k=0;k<3;++k) dot+=n[k]*(p[k]-hit.point[k]);
    return dot<0 ? -1 : 1;
}

__device__ inline void barycentric(const TriangleD& tri,const Closest& hit,double* out) {
    if (hit.feature<=FeatureVertexC) { out[hit.feature]=1; return; }
    if (hit.feature!=FeatureFace) {
        const int i=hit.feature==FeatureEdgeBC ? 1 : 0;
        const int j=hit.feature==FeatureEdgeAB ? 1 : 2;
        double edge[3];
        for (int k=0;k<3;++k) edge[k]=tri.v[j][k]-tri.v[i][k];
        const int k=dominant(edge);
        out[j]=fmin(1.,fmax(0.,(hit.point[k]-tri.v[i][k])/edge[k]));
        out[i]=1.-out[j];
        return;
    }
    double n[3];
    normal(tri,n);
    weights(tri,hit.point,dominant(n),out);
    const double sum=out[0]+out[1]+out[2];
    out[0]=fmin(1.,fmax(0.,out[0]/sum));
    out[1]=fmin(1.-out[0],fmax(0.,out[1]/sum));
    out[2]=(1.-out[0])-out[1];
}
} // namespace proximity_detail

// Deterministic minimum by (squared distance, input triangle index).
// A nonzero tieDistance enlarges only the ambiguity search, not the winner.
__device__ inline SurfaceSample3D closestSurface(TriangleView3D v,const double p[3],
                                                QueryOptions3D options={},int hint=-1) {
    SurfaceSample3D result;
    using namespace proximity_detail;
    const auto hit=search(v,p,options,hint);
    if (hit.first<0 || sqrt(hit.best)>options.maxDistance) return result;
    result.triangle=hit.first;
    result.inputId=input(v,hit.first);
    result.bodyId=owner(v,result.inputId);
    result.distance=sqrt(hit.best);
    result.point={hit.point[0],hit.point[1],hit.point[2]};
    result.feature=hit.feature;
    result.normal=unit(featureNormal(v.bvh,hit.first,hit.feature));
    if (v.bvh.normals) result.faceNormal=unit(v.bvh.normals[hit.first].v);
    result.sign=sign(hit,p,v.bvh);
    if (hit.other>=0 && sqrt(hit.second)<=fmin(options.maxDistance,result.distance+options.tieDistance))
        result.alternative=hit.other;
    barycentric(v.bvh.triangles[hit.first],hit,result.weights);
    return result;
}
#endif
} // namespace surface
