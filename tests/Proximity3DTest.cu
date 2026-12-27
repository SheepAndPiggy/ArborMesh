#include "ArborMesh3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace surface;
using namespace octree;
using P=mesh::Vec3d;
using Wide=std::array<long double,3>;

void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void near(double a,double b,double tolerance=2.e-12) {
    if (!(std::abs(a-b)<=tolerance))
        throw std::runtime_error("expected "+std::to_string(b)+", found "+std::to_string(a));
}
template<class T> std::vector<T> read(const T* p,unsigned n) {
    std::vector<T> result(n);
    gpu::check(cudaMemcpy(result.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"copy query results");
    return result;
}
Wide wide(P v) { return {v.x,v.y,v.z}; }
Wide operator-(Wide a,Wide b) {
    for (int j=0;j<3;++j) a[j]-=b[j];
    return a;
}
long double dot(Wide a,Wide b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Wide cross(Wide a,Wide b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

// Independent exhaustive reference: test the projected plane and all
// three finite segments with host long double arithmetic.
long double distance(const TriangleD& t,Wide x) {
    Wide v[3];
    for (int j=0;j<3;++j) for (int k=0;k<3;++k) v[j][k]=t.v[j][k];
    const auto n=cross(v[1]-v[0],v[2]-v[0]);
    long double best=INFINITY;
    bool inside=dot(n,n)>0;
    for (int j=0;j<3;++j) {
        auto e=v[(j+1)%3]-v[j], r=x-v[j];
        inside&=dot(cross(e,r),n)>=0;
        auto s=dot(e,e)>0 ? std::clamp(dot(e,r)/dot(e,e),0.L,1.L) : 0.L;
        for (int k=0;k<3;++k) r[k]-=s*e[k];
        best=std::min(best,dot(r,r));
    }
    if (inside) {
        auto d=dot(n,x-v[0]);
        best=std::min(best,d*d/dot(n,n));
    }
    return std::sqrt(best);
}

struct Cloud {
    gpu::DeviceArray<P> x;
    gpu::DeviceArray<SurfaceSample3D> samples;
    gpu::DeviceArray<int> hints;
    explicit Cloud(std::vector<P> p):samples(p.size()),hints(p.size()) {
        x.upload(p);
        hints.fillBytes(0xff);
    }
    auto sample(TriangleView3D view,QueryOptions3D options={},bool cached=true) {
        std::span<int> ids;
        if (cached) ids={hints.data(),hints.size()};
        querySurface(view,{x.data(),x.size()},{samples.data(),samples.size()},options,ids);
        return samples.download();
    }
};

void verify(TriangleView3D frame,const std::vector<P>& points,Cloud& cloud) {
    const auto hit=cloud.sample(frame);
    const auto raw=cloud.sample(frame,{},false);
    const auto n=frame.bvh.triangleCount;
    auto tri=read(frame.bvh.triangles,n);
    auto ids=read(frame.inputIds,n);
    for (unsigned i=0;i<points.size();++i) {
        const auto& a=hit[i];
        check(a.triangle>=0 && raw[i].inputId==a.inputId && raw[i].distance==a.distance &&
            raw[i].feature==a.feature && raw[i].alternative==a.alternative,"hint changed surface query");
        long double d=INFINITY;
        for (const auto& t:tri) d=std::min(d,distance(t,wide(points[i])));
        near(a.distance,double(d));
        check(a.inputId==ids[a.triangle],"wrong input ID");
        near(a.weights[0]+a.weights[1]+a.weights[2],1.,2.e-15);
        auto p=wide(a.point);
        for (int k=0;k<3;++k) {
            double q=0;
            for (int j=0;j<3;++j) q+=a.weights[j]*tri[a.triangle].v[j][k];
            near(q,p[k]);
            check(a.weights[k]>=0 && a.weights[k]<=1.,"outside barycentric range");
        }
    }
}

void motion() {
    mesh::Geometry wall;
    wall.positions={{-.25,-.25,0},{.25,-.25,0},{.25,.25,0},{-.25,.25,0}};
    wall.triangles={{0,1,2},{0,2,3}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{},4,
                     {{-.95,-.95,-.95},{.95,.95,.95}}};
    cfg.classifyZones=false;
    const std::array walls{wall,wall};
    IbmMotion3D moving(cfg,walls,true);
    std::array<Pose3D,2> poses{};
    poses[0].translation.z=.25; poses[1].translation.z=-.25;
    auto v=moving.poseBodies(poses);
    Cloud sites({{0,0,0},{.125,0,.249},{.75,.125,.25},{0,0,.25},{NAN,0,0}});
    auto sample=sites.sample(v);
    check(sample[0].inputId==0 && sample[0].alternative>=0 && sample[0].bodyId==0,
          "equal contacts were not reported");
    check(sample[0].sign==-1 && sample[0].feature==FeatureEdgeAC,"edge orientation");
    check(sample[1].feature==FeatureFace && sample[1].sign==-1,"face side");
    check(sample[2].feature==FeatureEdgeBC && sample[2].normal.z==1.,"edge normal");
    check(!sample[3].distance && sample[3].sign==0 && sample[4].triangle<0,"contact or invalid point");
    auto other=sites.sample(v,{.5,.01,1});
    check(other[0].bodyId==1 && other[0].inputId==2 && other[0].sign==1 && other[2].triangle<0,
          "body or range filter");
    other=sites.sample(v,{.25});
    check(other[0].triangle>=0 && other[2].triangle<0,"inclusive cutoff");
    auto tie=sites.sample(v,{1.,1.});
    check(tie[1].inputId==0 && tie[1].alternative>=0,"ambiguity changed nearest ID");
    std::mt19937 rng(1357);
    std::uniform_real_distribution<double> draw(-1.,1.);
    std::vector<P> x(4099);
    for (auto& q:x) q={draw(rng),draw(rng),draw(rng)};
    Cloud cloud(x);
    cloud.hints.fillBytes(0x7f);
    for (int i=0;i<8;++i) {
        poses[0].translation.x=.4*std::sin(1.3*i);
        poses[1].translation.y=.3*std::cos(i);
        poses[0].radians=.12*i;
        poses[0].axis={.2,1,-.7};
        auto a=wall,b=wall;
        a.positions[2].z=.07*std::sin(i);
        b.positions[1].y+=.1*std::cos(i);
        const std::array<VertexFrame3D,2> frames{{{a.positions,poses[0]},{b.positions,poses[1]}}};
        v=moving.poseVertices(frames);
        verify(v,x,cloud);
    }
    // Crossing a body interface invalidates the previous winner.
    std::swap(poses[0].translation.z,poses[1].translation.z);
    poses[0].radians=0;
    poses[1].translation.y=0;
    v=moving.poseBodies(poses);
    check(sites.sample(v)[1].bodyId==1,"stale body ID");
}

void thin() {
    for (auto width:{1.e-4,1.e-8,1.e-12,0.}) {
        mesh::Geometry g;
        g.positions={{-1,0,0},{1,0,0},{0,width,0}};
        g.triangles={{0,1,2}};
        SurfaceData s(g);
        TriangleView3D view{s.view(),s.sortedTriangleIds().data()};
        std::vector<P> x{{0,width*.5,.01},{0,width*.5,0},{-.5,0,.003},{1.2,-2.,1.}};
        Cloud cloud(x);
        verify(view,x,cloud);
        if (width>0.) {
            const auto sample=cloud.sample(view);
            near(sample[0].weights[2],.5);
            check(sample[0].feature==FeatureFace,"lost sliver interior");
        }
    }
}

void contact() {
    // Dyadic barycentric coordinates give exact face points. One ulp
    // either side can project back to the query itself after rounding.
    mesh::Geometry g{{{2,1,-1},{-3,4,2},{1,-3,5}},{{0,1,2}}};
    SurfaceData surface(g);
    TriangleView3D frame{surface.view(),surface.sortedTriangleIds().data()};
    std::vector<P> points;
    for (int i=1;i<64;++i) for (int j=1;j<64-i;++j) {
        const int k=64-i-j;
        P q{(2*i-3*j+k)/64.,(i+4*j-3*k)/64.,(-i+2*j+5*k)/64.};
        if (q.z==0) continue;
        points.push_back(q);
        points.push_back({q.x,q.y,std::nextafter(q.z,INFINITY)});
        points.push_back({q.x,q.y,std::nextafter(q.z,-INFINITY)});
    }
    Cloud cloud(points);
    const auto hit=cloud.sample(frame,{0.});
    const auto nearest=cloud.sample(frame);
    const auto n=cross(wide(g.positions[1])-wide(g.positions[0]),wide(g.positions[2])-wide(g.positions[0]));
    for (unsigned i=0;i<points.size();++i) {
        const int side=i%3==1 ? 1 : i%3==2 ? -1 : 0;
        check((hit[i].triangle==0)==(side==0),"zero-radius probe confused near and exact contact");
        check(nearest[i].sign==side,"wrong side one ulp from the wall");
        const double d=std::abs((points[i].z-points[i-i%3].z)*n[2])/std::sqrt(dot(n,n));
        near(nearest[i].distance,d,4*DBL_EPSILON*d);
    }
    mesh::Geometry flat{{{0,0,0},{1,0,0},{0,1,0}},{{0,1,2}}};
    SurfaceData sheet(flat);
    TriangleView3D view{sheet.view(),sheet.sortedTriangleIds().data()};
    const double gap=std::nextafter(0.,1.);
    Cloud tiny({{.25,.25,gap},{.25,.25,-gap},{.25,-gap,0},{-gap,0,0}});
    for (auto sample:tiny.sample(view,{0.})) check(sample.triangle<0,"squared distance underflow");
    for (auto sample:tiny.sample(view)) check(sample.distance==gap,"lost subnormal separation");
    // The first sheet is one representable step behind the exact contact.
    // Both squared distances round to zero and both float boxes contain it.
    flat.positions.insert(flat.positions.end(),{{0,0,gap},{1,0,gap},{0,1,gap}});
    flat.triangles.push_back({3,4,5});
    SurfaceData pair(flat);
    TriangleView3D sheets{pair.view(),pair.sortedTriangleIds().data()};
    Cloud site({{.25,.25,gap}});
    const auto winner=site.sample(sheets)[0];
    check(winner.inputId==1 && !winner.distance && winner.alternative==-1,"rounded tie selected wrong sheet");
    check(site.sample(sheets,{gap,gap})[0].alternative>=0,"lost near-contact competitor");
    check(site.sample(sheets,{0.,gap})[0].alternative==-1,"radius admitted an off-wall candidate");
}

void clouds() {
    // Large translations make all float boxes almost identical. Extreme
    // scales also exercise underflow/overflow of float squared distances.
    std::mt19937 rng(2134);
    std::uniform_real_distribution<double> draw(-1.,1.);
    for (auto [origin,scale]:{std::pair{0.,1.},std::pair{1.e9,1.},std::pair{0.,1.e-24},
                             std::pair{0.,1.e21}}) {
        const auto point=[&](){return P{origin+scale*draw(rng),-origin+scale*draw(rng),
                                       origin+scale*draw(rng)};};
        mesh::Geometry g;
        for (unsigned i=0;i<128;++i) {
            g.triangles.push_back({3*i,3*i+1,3*i+2});
            for (unsigned j=0;j<3;++j) g.positions.push_back(point());
        }
        std::vector<P> x(513);
        for (auto& p:x) p=point();
        SurfaceData bvh(g);
        TriangleView3D frame{bvh.view(),bvh.sortedTriangleIds().data()};
        Cloud sites(x);
        auto one=sites.sample(frame);
        std::reverse(one.begin(),one.end());
        std::vector<int> bad;
        for (auto q:one) bad.push_back(q.triangle);
        sites.hints.upload(bad);
        auto a=sites.sample(frame);
        std::reverse(one.begin(),one.end());
        const auto triangles=read(frame.bvh.triangles,128);
        for (unsigned i=0;i<x.size();++i) {
            long double expected=INFINITY;
            for (auto& t:triangles) expected=std::min(expected,distance(t,wide(x[i])));
            check(a[i].inputId==one[i].inputId && a[i].triangle>=0,"wrong winner after hint");
            near(a[i].distance,expected,2.e-12*scale+4*DBL_EPSILON*std::abs(origin));
        }
    }
}
}

int main() try {
    motion();
    thin();
    contact();
    clouds();
    std::cout<<"exhaustive proximity, stale hints, body filters and sliver checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
