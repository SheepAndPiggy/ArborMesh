#pragma once
#include "SurfaceData.hpp"
#include <limits>
#include <span>

namespace surface {
struct QueryOptions3D {
    double maxDistance=std::numeric_limits<double>::infinity();
    double tieDistance=0.; // absolute distance between nearest and competing hit
    unsigned body=UINT32_MAX; // all bodies
    bool refineSharedEdges=false; // verify rounded edge/face ties on smooth indexed walls
};

struct SurfaceSample3D {
    mesh::Vec3d point;       // closest location
    mesh::Vec3d normal;      // normalized feature pseudonormal, if supplied
    mesh::Vec3d faceNormal;  // normalized oriented face normal, if supplied
    double weights[3]{};     // in the original face's corner order
    double distance=std::numeric_limits<double>::infinity();
    unsigned inputId=UINT32_MAX,bodyId=UINT32_MAX;
    int triangle=-1, feature=-1, sign=0; // sign 0 can also mean tangent or unoriented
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

// Near a sheet the projected point may round to p, even on opposite
// sides of it. Only in that small neighborhood, repeat the candidate
// comparison with linear distances and the original (unrounded) operands.
__device__ inline bool nearContact(double d2,const TriangleD& tri,const double* p) {
    return d2<=1.e-24*(norm2(p)+norm2(tri.v[0])+norm2(tri.v[1])+norm2(tri.v[2])) || d2<DBL_MIN;
}

__device__ inline double length3(double x,double y,double z) {
    const double scale=fmax(fabs(x),fmax(fabs(y),fabs(z)));
    if (!scale) return 0.;
    x/=scale; y/=scale; z/=scale;
    return scale*sqrt(x*x+y*y+z*z);
}

__device__ inline double contactDistance(const TriangleD& tri,const double* p,double* q,
                                         int& feature,int& faceSide,const NormalD* oriented) {
    if (feature<=FeatureVertexC) return length3(p[0]-q[0],p[1]-q[1],p[2]-q[2]);
    double n[3],volume;
    normal(tri,n);
    const auto length=length3(n[0],n[1],n[2]);
    const int plane=length>0. ? overlap_detail::planeSign(tri,p,&volume) : 0;
    if (!plane && length>0.) {
        // Confirm membership before accepting zero. Projection on the
        // dominant coordinate plane also identifies exact shared edges.
        const int axis=dominant(n),a=(axis+1)%3,b=(axis+2)%3;
        int s[3];
        for (int j=0;j<3;++j) {
            const auto u=tri.v[j],v=tri.v[(j+1)%3];
            s[j]=overlap_detail::orient(u[a],u[b],v[a],v[b],p[a],p[b]);
        }
        if (s[0]*s[1]>=0 && s[1]*s[2]>=0 && s[2]*s[0]>=0) {
            if (!s[0] && !s[2]) feature=FeatureVertexA;
            else if (!s[0] && !s[1]) feature=FeatureVertexB;
            else if (!s[1] && !s[2]) feature=FeatureVertexC;
            else if (!s[0]) feature=FeatureEdgeAB;
            else if (!s[1]) feature=FeatureEdgeBC;
            else if (!s[2]) feature=FeatureEdgeAC;
            else feature=FeatureFace;
            for (int k=0;k<3;++k) q[k]=p[k];
            return 0.;
        }
    }
    if (feature==FeatureFace && plane) {
        const double d=volume/length;
        for (int k=0;k<3;++k) q[k]=p[k]-d*(n[k]/length);
        if (oriented) {
            double dot=0.;
            for (int k=0;k<3;++k) dot+=n[k]*oriented->v[k];
            faceSide=dot>0. ? plane : dot<0. ? -plane : 0;
        }
        return fmax(fabs(d),DBL_TRUE_MIN);
    }
    // A rounded projection near a boundary can place the point just on
    // the wrong side of an edge. Minimize over the three closed segments.
    constexpr int edge[]={FeatureEdgeAB,FeatureEdgeBC,FeatureEdgeAC};
    double best=DBL_MAX;
    for (int j=0;j<3;++j) {
        const int r=(j+1)%3;
        const auto a=tri.v[j],b=tri.v[r];
        double u[3],ab=0.,ba=0.;
        for (int k=0;k<3;++k) {
            u[k]=b[k]-a[k];
            ab+=(p[k]-a[k])*u[k];
            ba+=(p[k]-b[k])*u[k];
        }
        const bool interior=ab>0. && ba<0.;
        double x[3],d;
        if (interior) {
            double cross[3];
            bool off=false;
            for (int k=0;k<3;++k) {
                const int l=(k+1)%3,m=(k+2)%3;
                off|=overlap_detail::edgeSign(a[l],a[m],b[l],b[m],p[l],p[m],cross+k)!=0;
                x[k]=a[k]+(ab/(ab-ba))*u[k];
            }
            d=length3(cross[0],cross[1],cross[2])/length3(u[0],u[1],u[2]);
            if (off) d=fmax(d,DBL_TRUE_MIN);
        } else {
            for (int k=0;k<3;++k) x[k]=ab<=0. ? a[k] : b[k];
            d=length3(p[0]-x[0],p[1]-x[1],p[2]-x[2]);
        }
        if (d<best) {
            best=d;
            feature=interior ? edge[j] : ab<=0. ? j : r;
            for (int k=0;k<3;++k) q[k]=d==0. ? p[k] : x[k];
        }
    }
    return best;
}

struct Closest {
    double best=DBL_MAX,second=DBL_MAX;
    int first=-1,other=-1,feature=-1;
    int faceSide=0;
    double point[3]{};

    template<bool linear>
    __device__ void consider(TriangleView3D v,const double* p,int t,unsigned body) {
        if (body!=UINT32_MAX && owner(v,input(v,t))!=body) return;
        double q[3];
        const auto& tri=v.bvh.triangles[t];
        int f=closest(tri,p,q),side=0;
        double d=distance2(p,q);
        if constexpr (linear)
            d=nearContact(d,tri,p) ? contactDistance(tri,p,q,f,side,
                v.bvh.normals ? v.bvh.normals+t : nullptr) : sqrt(d);
        if (d<best || (d==best && first>=0 && input(v,t)<input(v,first))) {
            second=best; other=first;
            first=t; best=d; feature=f;
            faceSide=side;
            for (int k=0;k<3;++k) point[k]=q[k];
        } else if (d<second || (d==second && other>=0 && input(v,t)<input(v,other))) {
            second=d; other=t;
        }
    }
};

// Enclose the query in a float interval per axis. Round interval/box
// distances down, the squared cutoff up. Only pruning and order use
// floats. With zero tie tolerance the fast path avoids a square root.
struct Bounds {
    float lo[3],hi[3];
    __device__ Bounds(const double* q) {
        for (int i=0;i<3;++i) {
            lo[i]=__double2float_rd(q[i]);
            hi[i]=__double2float_ru(q[i]);
        }
    }
    template<bool linear>
    __device__ float upper(const Closest& c,QueryOptions3D opts) const {
        const float maxDist=__double2float_ru(opts.maxDistance);
        const float limit=__fmul_ru(maxDist,maxDist);
        float d2=__double2float_ru(c.best);
        if (linear || opts.tieDistance>0.) {
            const float radius=__fadd_ru(linear ? d2 : __fsqrt_ru(d2),__double2float_ru(opts.tieDistance));
            d2=__fmul_ru(radius,radius);
        }
        return __fmul_ru(fminf(limit,d2),1.f+FLT_EPSILON);
    }
    __device__ float lower(const BoxF& box) const {
        float d2=0;
        for (int i=0;i<3;++i) {
            const float d=fmaxf(0.f,fmaxf(__fsub_rd(box.lo[i],hi[i]),__fsub_rd(lo[i],box.hi[i])));
            d2=__fmaf_rd(d,d,d2);
        }
        return d2;
    }
};

template<bool linear=false>
__device__ inline Closest search(TriangleView3D v,const double* p,QueryOptions3D options,int hint,
                                 int exclude=-1) {
    Closest c;
    const auto bvh=v.bvh;
    if (bvh.triangleCount<=0 || !bvh.triangles || !bvh.boxes ||
        !isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
        !(options.maxDistance>=0.) || !(options.tieDistance>=0.) ||
        (options.body!=UINT32_MAX && options.body>=v.bodyCount)) return c;
    if (hint!=exclude && unsigned(hint)<unsigned(bvh.triangleCount)) c.consider<linear>(v,p,hint,options.body);
    const Bounds bounds(p);
    auto cutoff=bounds.upper<linear>(c,options);
    int stack[kLbvhStackSize],top=1;
    stack[0]=0;
    while (top) {
        const int node=stack[--top];
        if (bounds.lower(bvh.boxes[node])>cutoff) continue;
        const int t=node-(bvh.triangleCount-1);
        if (t>=0) {
            if (t==hint || t==exclude) continue;
            const auto old=c.best;
            c.consider<linear>(v,p,t,options.body);
            if (c.best<old) cutoff=bounds.upper<linear>(c,options);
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
    if (hit.faceSide) return hit.faceSide;
    const auto n=featureNormal(bvh,hit.first,hit.feature);
    if (!n || !hit.best || !norm2(n)) return 0;
    double dot=0;
    for (int k=0;k<3;++k) dot+=n[k]*(p[k]-hit.point[k]);
    return dot<0 ? -1 : dot>0 ? 1 : 0;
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

// Trailing part of the rounded difference d=a-b.
__device__ inline double tail(double a,double b,double d) {
    const double rest=__dsub_rn(a,d);
    return __dadd_rn(__dsub_rn(a,__dadd_rn(d,rest)),__dsub_rn(rest,b));
}

// Twice the signed area opposite AB. With a unit geometric normal N,
// N . ((B-A)x(P-A)) is unchanged by projecting P onto the triangle.
// Its magnitude divided by |AB| is the in-plane distance to the edge.
__device__ inline double projectedArea(const TriangleD& t,int edge,const double* p,
                                       const double* n,double& error) {
    const auto a=t.v[edge],b=t.v[(edge+1)%3];
    double value=0,scale=0;
    for (int k=0;k<3;++k) {
        const int i=(k+1)%3,j=(k+2)%3;
        const double u=__dsub_rn(b[i],a[i]),v=__dsub_rn(b[j],a[j]);
        const double s=__dsub_rn(p[i],a[i]),r=__dsub_rn(p[j],a[j]);
        const double du=tail(b[i],a[i],u),dv=tail(b[j],a[j],v);
        const double ds=tail(p[i],a[i],s),dr=tail(p[j],a[j],r);
        scale+=fabs(u*r)+fabs(v*s);
        value+=n[k]*(diff(u,r,v,s)+(u*dr+du*r-v*ds-dv*s));
    }
    error=scale>=DBL_MIN ? 64*DBL_EPSILON*scale : DBL_MAX;
    return value;
}

// Only compare a paired edge and its neighbor's genuine face interior.
// If the projection onto the neighbor is inside, its distance is strictly
// smaller than the distance to *any* point on the edge, even when the
// rounded squared distances agree. Do not prioritize faces in general.
static __device__ __noinline__ bool refineEdge(TriangleView3D v,const double* p,
                                               QueryOptions3D options,Closest& hit,double* w) {
    const int edge=hit.feature==FeatureFace ? hit.other : hit.first;
    const int face=edge==hit.first ? hit.other : hit.first;
    const auto a=input(v,edge),b=input(v,face);
    if (!v.adjacent || !v.bvh.normals || (v.bodyCount>1 && !v.bodyIds) ||
        a>=unsigned(v.bvh.triangleCount) || b>=unsigned(v.bvh.triangleCount) ||
        owner(v,a)!=owner(v,b)) return false;
    const auto na=v.bvh.normals[edge].v,nb=v.bvh.normals[face].v;
    // Compare the normal difference directly. A dot product can round
    // to one long before the difference reaches 1e-10.
    if (!(distance2(na,nb)<=1.e-20 && fabs(norm2(nb)-1.)<=64*DBL_EPSILON)) return false;
    const auto& left=v.bvh.triangles[edge];
    const auto& right=v.bvh.triangles[face];
    double q[3];
    const int f=edge==hit.first ? hit.feature : closest(left,p,q);
    const int j=f==FeatureEdgeAB ? 0 : f==FeatureEdgeBC ? 1 : f==FeatureEdgeAC ? 2 : -1;
    if (j<0 || v.adjacent[3*a+j]!=int(b)) return false;
    int e=0;
    while (e<3 && v.adjacent[3*b+e]!=int(a)) ++e;
    if (e==3) return false;
    for (int k=0;k<3;++k)
        if (left.v[j][k]!=right.v[(e+1)%3][k] || left.v[(j+1)%3][k]!=right.v[e][k]) return false;
    double error;
    const double prior=projectedArea(left,j,p,na,error);
    if (!(prior<=error)) return false;
    // At a shallow fold the old projection can be exactly on AB.
    // Resolve only when the neighbor's lower bound on the improvement
    // exceeds even the upper bound of the original triangle.
    const double previous=fmax(0.,prior+error);
    double area[3];
    for (int i=0;i<3;++i) {
        area[i]=projectedArea(right,i,p,nb,error);
        if (!(area[i]>error+(i==e ? previous : 0.))) return false;
    }
    const double total=area[0]+area[1]+area[2];
    if (!isfinite(total)) return false;

    // Recover any independent competitor obscured by the rounded tie.
    if (v.bvh.triangleCount>2) {
        const auto rest=search(v,p,options,face,edge);
        if (rest.first!=face) return false;
        hit=rest;
    } else {
        hit.other=-1;
        hit.second=DBL_MAX;
    }
    hit.first=face;
    hit.feature=FeatureFace;
    hit.faceSide=0;
    double normalOffset=0.;
    for (int k=0;k<3;++k) normalOffset+=(p[k]-right.v[0][k])*nb[k];
    for (int k=0;k<3;++k) {
        hit.point[k]=p[k]-normalOffset*nb[k];
        w[(k+2)%3]=area[k]/total;
    }
    hit.best=normalOffset*normalOffset;
    if (options.tieDistance>0.) {
        // d_edge - d_face = lateral^2 / (d_edge + d_face).
        const double edge2=distance2(right.v[e],right.v[(e+1)%3]);
        const double lateral=area[e]/sqrt(edge2);
        const double d=hypot(normalOffset,lateral);
        const double gap=lateral*(lateral/(d+fabs(normalOffset)));
        if (gap<=options.tieDistance && d<=options.maxDistance && d*d<hit.second) {
            hit.other=edge;
            hit.second=d*d;
        }
    }
    return true;
}
} // namespace proximity_detail

// Deterministic minimum by (distance, input triangle index).
// A nonzero tieDistance enlarges only the ambiguity search, not the winner.
__device__ inline SurfaceSample3D closestSurface(TriangleView3D v,const double p[3],
                                                QueryOptions3D options={},int hint=-1) {
    SurfaceSample3D result;
    using namespace proximity_detail;
    auto hit=search(v,p,options,hint);
    if (hit.first<0) return result;
    // Re-evaluate competitors as well. A rounded zero may have won
    // against the true contact on another sheet.
    const bool linear=nearContact(hit.best,v.bvh.triangles[hit.first],p);
    if (linear) hit=search<true>(v,p,options,hit.first);
    if (hit.first<0) return result;
    // A computed edge foot may have lost low bits to a large translation.
    // Check every winning edge. For faces, only revisit potential ties.
    const bool refined=options.refineSharedEdges && !linear && hit.other>=0 &&
        hit.feature>=FeatureEdgeAB && (hit.feature!=FeatureFace ||
            hit.second-hit.best<=64*DBL_EPSILON*(hit.second+norm2(p))) &&
        refineEdge(v,p,options,hit,result.weights);
    const double distance=linear ? hit.best : sqrt(hit.best);
    if (distance>options.maxDistance) return result;
    result.triangle=hit.first;
    result.inputId=input(v,hit.first);
    result.bodyId=owner(v,result.inputId);
    result.distance=distance;
    result.point={hit.point[0],hit.point[1],hit.point[2]};
    result.feature=hit.feature;
    result.normal=unit(featureNormal(v.bvh,hit.first,hit.feature));
    if (v.bvh.normals) result.faceNormal=unit(v.bvh.normals[hit.first].v);
    result.sign=sign(hit,p,v.bvh);
    if (hit.other>=0 && (linear ? hit.second : sqrt(hit.second))<=
            fmin(options.maxDistance,result.distance+options.tieDistance))
        result.alternative=hit.other;
    if (!refined) barycentric(v.bvh.triangles[hit.first],hit,result.weights);
    return result;
}
#endif
} // namespace surface
