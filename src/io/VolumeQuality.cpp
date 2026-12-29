#include "VolumeQuality.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace overset {
namespace {
using V=std::array<long double,3>;
using Matrix=std::array<V,3>; // columns with respect to the unit reference cell
using Points=std::array<V,27>;
constexpr long double infinity=std::numeric_limits<long double>::infinity();

long double norm(const V& v) {
    return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
}

struct Metrics {
    long double volume=0,lo=infinity,hi=-infinity,scaled=infinity,stretch=0,scale=0,nearest=infinity;
    long double sample(const Matrix& m) {
        const auto& [x,y,z]=m;
        const auto det=x[0]*(y[1]*z[2]-y[2]*z[1])+x[1]*(y[2]*z[0]-y[0]*z[2])+
                       x[2]*(y[0]*z[1]-y[1]*z[0]);
        const auto a=norm(x),b=norm(y),c=norm(z);
        const auto product=a*b*c;
        if (!std::isfinite(det) || !std::isfinite(product))
            throw std::range_error("Jacobian outside representable range");
        const auto shortest=std::min({a,b,c});
        stretch=std::max(stretch,shortest>0 ? std::max({a,b,c})/shortest : infinity);
        scaled=std::min(scaled,product>0 ? std::clamp(det/product,-1.L,1.L) : 0.L);
        lo=std::min(lo,det);
        hi=std::max(hi,det);
        nearest=std::min(nearest,std::abs(det));
        scale=std::max(scale,product);
        return det;
    }
    long double tolerance() const {return scale*8192*std::numeric_limits<double>::epsilon();}
};

void tetra(const Points& p,bool quadratic,Metrics& m) {
    Matrix base{p[1],p[2],p[3]};
    if (!quadratic) {
        m.volume=m.sample(base)/6;
        return;
    }
    constexpr int edges[][2]={{0,1},{1,2},{2,0},{0,3},{1,3},{2,3}};
    auto evaluate=[&](std::array<long double,4> l) {
        auto j=base;
        for (int e=0;e<6;++e) {
            const auto [a,b]=edges[e];
            for (int axis=0;axis<3;++axis) {
                const auto grad=l[a]*((b==axis+1)-(b==0))+l[b]*((a==axis+1)-(a==0));
                for (int k=0;k<3;++k)
                    j[axis][k]+=2*grad*(2*p[e+4][k]-p[a][k]-p[b][k]);
            }
        }
        return m.sample(j);
    };
    // The determinant is cubic. Integrate on the reference tetrahedron.
    long double integral=-.8L*evaluate({.25L,.25L,.25L,.25L});
    for (int i=0;i<4;++i) {
        std::array<long double,4> l{};
        l[i]=1;
        evaluate(l);
        l.fill(1.L/6);
        l[i]=.5L;
        integral+=.45L*evaluate(l);
    }
    for (auto [i,j]:edges) {
        std::array<long double,4> l{};
        l[i]=l[j]=.5L;
        evaluate(l);
    }
    m.volume=integral/6;
}

template<int N>
Matrix hex(const Points& p,const V& u) {
    constexpr int linear[]={0,1,3,2,4,5,7,6};
    constexpr int quadratic[]={0,8,1,11,24,9,3,10,2,16,22,17,20,26,21,19,23,18,
                               4,12,5,15,25,13,7,14,6};
    long double values[3][N],deriv[3][N];
    for (int a=0;a<3;++a) {
        auto* b=values[a];
        auto* d=deriv[a];
        const auto x=u[a];
        if constexpr (N==2) {
            b[0]=1-x; b[1]=x;
            d[0]=-1; d[1]=1;
        } else {
            b[0]=(1-x)*(1-2*x); b[1]=4*x*(1-x); b[2]=x*(2*x-1);
            d[0]=4*x-3; d[1]=4-8*x; d[2]=4*x-1;
        }
    }
    Matrix result{};
    for (int k=0;k<N;++k) for (int j=0;j<N;++j) for (int i=0;i<N;++i) {
        const auto& point=p[(N==2 ? linear : quadratic)[i+N*(j+N*k)]];
        const V grad{deriv[0][i]*values[1][j]*values[2][k],values[0][i]*deriv[1][j]*values[2][k],
                     values[0][i]*values[1][j]*deriv[2][k]};
        for (int a=0;a<3;++a) for (int d=0;d<3;++d) result[a][d]+=grad[a]*point[d];
    }
    return result;
}

// A positive Bernstein control net bounds a triquadratic determinant from
// below. Subdivide only boxes for which the bound is inconclusive.
bool hex8(const Points& p,Metrics& m,V origin={},long double h=1,int depth=0) {
    if (!depth) {
        // Exact parallelepipeds have constant derivatives. Never round
        // a small warp away to take this path.
        bool affine=true;
        for (int k=0;k<3;++k) {
            affine &= p[2][k]==p[1][k]+p[3][k] && p[5][k]==p[1][k]+p[4][k] &&
                      p[7][k]==p[3][k]+p[4][k] && p[6][k]==p[2][k]+p[4][k];
        }
        if (affine) {
            m.volume=m.sample({p[1],p[3],p[4]});
            return true;
        }
    }
    long double samples[27];
    constexpr unsigned w[]={1,4,1};
    for (int i=0;i<27;++i) {
        const int x=i%3,y=i/3%3,z=i/9;
        samples[i]=m.sample(hex<2>(p,{origin[0]+x*h/2,origin[1]+y*h/2,origin[2]+z*h/2}));
        if (!depth) m.volume+=samples[i]*w[x]*w[y]*w[z]/216;
    }
    if (m.lo<=m.tolerance()) return false;
    for (int step:{1,3,9})
        for (int i=0;i<27;++i) if ((i/step)%3==1)
            samples[i]=2*samples[i]-(samples[i-step]+samples[i+step])/2;
    if (*std::min_element(samples,samples+27)>m.tolerance()) return true;
    if (depth==4) return false;
    for (int i=0;i<8;++i) {
        auto low=origin;
        for (int a=0;a<3;++a) if (i&(1<<a)) low[a]+=h/2;
        if (!hex8(p,m,low,h/2,depth+1)) return false;
    }
    return true;
}

void hex27(const Points& p,Metrics& m) {
    // Degree at most five in each coordinate. Also sample all 27 nodes.
    const long double offset=std::sqrt(.6L)/2;
    const long double q[]={.5L-offset,.5L,.5L+offset},w[]={5.L/18,8.L/18,5.L/18};
    for (int i=0;i<27;++i) {
        const int x=i%3,y=i/3%3,z=i/9;
        m.sample(hex<3>(p,{x*.5L,y*.5L,z*.5L}));
        m.volume+=w[x]*w[y]*w[z]*m.sample(hex<3>(p,{q[x],q[y],q[z]}));
    }
}
} // namespace

VolumeQuality inspectVolume(const Volume& mesh,double threshold) {
    if (!(threshold>=0 && threshold<=1)) throw std::invalid_argument("min scaled Jacobian must be in [0,1]");
    const auto n=mesh.types.size();
    if (!n || n>UINT32_MAX || mesh.offsets.size()!=n+1 || mesh.offsets.front() ||
        mesh.offsets.back()!=mesh.connectivity.size()) throw std::invalid_argument("invalid volume arrays");
    VolumeQuality out;
    out.cells=n;
    out.minVolume=out.minJacobian=out.minScaledJacobian=infinity;
    for (std::size_t i=0;i<n;++i) {
        const auto type=mesh.types[i];
        const unsigned nodes=type==10 ? 4 : type==12 ? 8 : type==24 ? 10 : type==29 ? 27 : 0;
        const std::size_t start=mesh.offsets[i];
        if (!nodes || start+nodes!=mesh.offsets[i+1] || start+nodes>mesh.connectivity.size())
            throw std::invalid_argument("invalid volume cell "+std::to_string(i));
        Points p;
        const auto& o=mesh.points.at(mesh.connectivity[start]);
        for (unsigned j=0;j<nodes;++j) {
            const auto& x=mesh.points.at(mesh.connectivity[start+j]);
            if (!std::isfinite(x.x) || !std::isfinite(x.y) || !std::isfinite(x.z))
                throw std::invalid_argument("nonfinite coordinate at cell "+std::to_string(i));
            p[j]={static_cast<long double>(x.x)-o.x,static_cast<long double>(x.y)-o.y,
                  static_cast<long double>(x.z)-o.z};
        }
        Metrics m;
        bool bounded=true;
        if (type==10 || type==24) tetra(p,type==24,m);
        else if (type==29) hex27(p,m);
        else bounded=hex8(p,m);
        const auto tol=m.tolerance();
        const bool degenerate=m.nearest<=tol || m.volume==0;
        const bool negative=m.volume<0;
        const bool flipped=m.lo< -tol && m.hi<=tol;
        const bool folded=m.lo< -tol && m.hi>tol;
        const bool unresolved=!bounded && m.lo>tol;
        const bool poor=threshold>0 && m.scaled<threshold;
        out.sampledHighOrder+=type==24 || type==29;
        out.degenerate+=degenerate;
        out.negativeVolume+=negative;
        out.flipped+=flipped;
        out.folded+=folded;
        out.unresolved+=unresolved;
        out.belowThreshold+=poor;
        if ((negative || flipped || folded || degenerate || unresolved || poor) && out.firstBad==UINT32_MAX)
            out.firstBad=unsigned(i);
        out.signedVolume+=m.volume;
        out.minVolume=std::min(out.minVolume,m.volume);
        out.minJacobian=std::min(out.minJacobian,m.lo);
        out.maxStretch=std::max(out.maxStretch,m.stretch);
        if (m.scaled<out.minScaledJacobian) {
            out.worstScaled=unsigned(i);
            out.minScaledJacobian=m.scaled;
        }
    }
    return out;
}
} // namespace overset
