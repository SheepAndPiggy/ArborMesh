#include <ArborMesh3D.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using mesh::Vec3d;
struct Segment {
    Vec3d a,b;
    double lower=0;
    int face=-1;
    double t=1;
};

__global__ void intersect(surface::TriangleView3D wall,const Segment* segments,unsigned n,
                          surface::SegmentHit3D* hits) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto s=segments[i];
    const double a[]={s.a.x,s.a.y,s.a.z},b[]={s.b.x,s.b.y,s.b.z};
    hits[i]=surface::firstSegmentHit(wall,a,b,s.lower);
    const auto raw=surface::firstSegmentHit(wall.bvh,a,b,s.lower);
    if ((raw.triangle<0)!=(hits[i].triangle<0) || raw.t!=hits[i].t ||
        raw.inputId!=unsigned(raw.triangle)) hits[i].t=-1;
    const auto any=surface::anySegmentHit(wall,a,b,s.lower);
    const auto stack=surface::anySegmentHit(wall.bvh,a,b,s.lower);
    if (any!=stack || any!=(raw.triangle>=0)) hits[i].t=-1;
}

void verify(surface::TriangleView3D view,const std::vector<Segment>& lines) {
    gpu::DeviceArray<Segment> input;
    input.upload(lines);
    gpu::DeviceArray<surface::SegmentHit3D> output(lines.size());
    intersect<<<(lines.size()+63)/64,64>>>(view,input.data(),lines.size(),output.data());
    gpu::check(cudaGetLastError(),"finite segment visibility");
    const auto hits=output.download();
    for (unsigned i=0;i<lines.size();++i) {
        const auto& h=hits[i];
        const auto& s=lines[i];
        if (h.inputId!=unsigned(s.face) || (h.triangle<0)!=(s.face<0) ||
            !(std::abs(h.t-s.t)<2.e-14))
            throw std::runtime_error("unexpected hit at "+std::to_string(i)+" face "+
                                     std::to_string(h.inputId)+" t="+std::to_string(h.t));
    }
}

void plates() {
    // Two sheets, shared diagonals, and a collapsed triangle in front.
    mesh::Geometry g;
    for (double z:{0.,.5}) for (double y:{0.,1.}) for (double x:{0.,1.})
        g.positions.push_back({x,y,z});
    g.triangles={{0,3,2},{0,1,3},{4,5,7},{4,7,6},{0,0,1}};
    surface::SurfaceData surface(g);
    const double left=std::nextafter(.5,0.), right=std::nextafter(.5,1.);
    const double h=std::ldexp(1.,-45);
    const std::vector<Segment> lines={
        {{.5,.5,-1},{.5,.5,1},0,0,.5},  // shared edge
        {{.5,.5,-1},{.5,.5,1},.5,2,.75},
        {{.5,.5,-1},{.5,.5,1},left,0,.5},
        {{.5,.5,-1},{.5,.5,1},.75},
        {{.5,.5,-1},{.5,.5,1},std::nextafter(.75,0.),2,.75},
        {{-.0,-.0,.5},{.0,.0,-.5},0,0,.5},
        {{.0,.0,-.5},{-.0,-.0,.5},0,0,.5},
        {{.5,1.,.5},{.5,1.,-.5},0,0,.5},
        {{0,0,-1},{0,0,0},0,0,1},         // shared vertex at the end
        {{1,1,0},{1,1,1},0,2,.5},         // start contact excluded
        {{.8,.2,1},{.8,.2,-1},0,2,.25},
        {{.2,.8,.25},{.2,.8,-.25},0,0,.5},
        {{.25,.5,-h},{.75,.5,h},0,0,.5},  // nearly parallel
        {{.25,.5,0},{.75,.5,0}},          // coplanar
        {{.25,.5,h},{.75,.5,h}},
        {{.5,.5,.2},{.5,.5,.2}},
        {{left,.5,-1},{left,.5,0},0,0,1},
        {{right,.5,-1},{right,.5,0},0,1,1},
        {{std::nextafter(1.,2.),.5,-1},{std::nextafter(1.,2.),.5,1}},
        {{.5,.5,-1},{.5,.5,1},NAN},
        {{NAN,.5,-1},{.5,.5,1}}
    };
    verify({surface.view(),surface.sortedTriangleIds().data()},lines);
    verify({},{{{0,0,0},{1,1,1}}});
}

void poseAndEdges() {
    mesh::Geometry g;
    g.positions={{-.5,-.5,0},{.5,-.5,0},{.5,.5,0},{-.5,.5,.25}};
    g.triangles={{0,2,3},{0,1,2}};
    octree::MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{.5,.5,.5},{},3,
                             {{-1,-1,-1},{1,1,1}}};
    cfg.classifyZones=false;
    octree::AdaptiveMotion3D motion(cfg,g);
    for (double shift:{0.,.25,-.125}) {
        auto points=g.positions;
        for (auto& p:points) p.z+=shift;
        const octree::VertexFrame3D frame{points};
        motion.updateVertices({&frame,1});
        std::vector<Segment> lines;
        for (int k=-8;k<=8;++k) {
            const double x=k/16.;
            lines.push_back({{x,x,shift-.25},{x,x,shift+.5},0,0,1./3});
            lines.push_back({{x,x,shift-.25},{x,x,shift+.5},1./3});
        }
        verify(motion.surfaceView(),lines);
    }
}

void grazing() {
    // A nearly parallel intersection. The sign alone is well resolved
    // while the ratio of ordinary signed volumes loses seven digits.
    mesh::Geometry g;
    g.positions={{.4375,-.3125,-.3125},{-.0625,.4375,.625},{-.6875,.5,-.5}};
    g.triangles={{0,1,2}};
    surface::SurfaceData bvh(g);
    const Vec3d a{-.5625000018669225,1.1875000056767377,1.562499996333122};
    const Vec3d b{.4375000018669225,-.31250000567673775,-.3124999963331222};
    // Reference computed from integer determinants of the binary coordinates.
    constexpr double t=.5000000018858526;
    verify({bvh.view(),bvh.sortedTriangleIds().data()},
           {{a,b,.5,0,t},{a,b,t+1.e-13},{b,a,0,0,1.-t}});
}
}

int main() try {
    plates();
    poseAndEdges();
    grazing();
    std::cout<<"finite segment visibility passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
