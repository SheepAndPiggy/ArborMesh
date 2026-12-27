#include "ArborMesh3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace octree;
using namespace surface;
using V=mesh::Vec3d;

void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
template<class F> void reject(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid map input");
}
template<class T> std::span<T> view(gpu::DeviceArray<T>& x) { return {x.data(),x.size()}; }

V cross(V a,V b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
double dot(V a,V b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
V sum(V a,V b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
V times(V a,double f) {return {a.x*f,a.y*f,a.z*f};}
double delta(V a,V b) {
    return std::max({std::abs(a.x-b.x),std::abs(a.y-b.y),std::abs(a.z-b.z)});
}

void transfer() {
    mesh::Geometry panel;
    // Deliberately leave one unused vertex on each body.
    panel.positions={{-.25,-.25,0},{.25,-.25,0},{.25,.25,0},{-.25,.25,0},{.1,0,0}};
    panel.triangles={{0,1,2},{0,2,3}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{},4,{{-1.6,-1,-1},{1.6,1,1}},1};
    cfg.classifyZones=false;
    const std::array walls{panel,panel};
    IbmMotion3D body(cfg,walls,true);
    std::array<Pose3D,2> pose{};
    pose[0].translation.x=-.625; pose[1].translation.x=.625;
    auto frame=body.poseBodies(pose,false);
    constexpr unsigned size=8191;
    std::vector<V> points(size),forces(size);
    for (unsigned i=0;i<size;++i) {
        const double a=(i%101)/100.,b=(i*73%101)/100.;
        points[i]={pose[i%2].translation.x-.25+.5*a,-.25+.5*b,.0125};
        forces[i]=times({.3+std::sin(i),.1+std::cos(3*i),.15-std::sin(.25*i)},1./size);
    }
    gpu::DeviceArray<V> x,f,locations(size),values(10),site(size),nodal(10);
    gpu::DeviceArray<SurfaceSample3D> hits(size);
    x.upload(points); f.upload(forces);
    querySurface(frame,view(x),view(hits));
    SurfaceMap3D map;
    map.bind(frame,view(hits));
    require(map.stencils().size()==size,"wrong row count");
    hits.fillBytes(0xff); // the original queries may be discarded
    gpu::DeviceArray<double> one,scalars(size),weights(10);
    one.upload(std::vector<double>(10,1.));
    map.gather(view(one),view(scalars));
    map.transpose(view(scalars),view(weights));
    double partition=0;
    for (double a:scalars.download()) require(std::abs(a-1)<2.e-15,"constant interpolation");
    for (double a:weights.download()) partition+=a;
    require(std::abs(partition-size)<1.e-11*size,"scalar transpose");

    cudaStream_t stream;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create transfer stream");
    double pointError=0,workError=0,forceError=0,momentError=0;
    for (int step=0;step<12;++step) {
        auto moved=walls;
        for (int k=0;k<2;++k) {
            // Cross the two bodies after binding. A repeated nearest search
            // on the world-space input sites would choose the wrong object.
            pose[k].translation.x=(k ? 1 : -1)*(.625-.112*step);
            pose[k].axis={.1,1.,-.3};
            pose[k].radians=(k ? .06 : -.06)*step;
            moved[k].positions[2].z=.1*std::sin(.7*step+k);
            moved[k].positions[1].y+=.055*std::cos(.3*step);
        }
        const std::array<VertexFrame3D,2> frames{{{moved[0].positions,pose[0]},{moved[1].positions,pose[1]}}};
        frame=body.poseVertices(frames,false);
        std::vector<V> coords,velocity;
        for (int k=0;k<2;++k) {
            transform(moved[k],pose[k]);
            for (auto p:moved[k].positions) {
                coords.push_back(p);
                velocity.push_back({p.y-.5*p.z,.25-p.x,p.z+p.y});
            }
        }
        values.upload(velocity);
        gpu::check(cudaDeviceSynchronize(),"make input ready");
        map.positions(frame,view(locations),stream);
        map.gather(view(values),view(site),stream);
        map.transpose(view(f),view(nodal),stream);
        gpu::check(cudaStreamSynchronize(stream),"finish surface map");
        const auto xyz=locations.download(),loads=nodal.download(),speeds=site.download();
        V before{},after{},ta{},tb{};
        long double w1=0,w2=0;
        for (unsigned i=0;i<size;++i) {
            const double a=(i%101)/100., b=(i*73%101)/100.;
            const auto& p=moved[i%2].positions;
            const auto expect=sum(sum(times(p[0],1-std::max(a,b)),times(p[2],std::min(a,b))),
                                  times(p[a>b ? 1 : 3],std::abs(a-b)));
            pointError=std::max(pointError,delta(xyz[i],expect));
            before=sum(before,forces[i]);
            ta=sum(ta,cross(expect,forces[i]));
            w1+=dot(forces[i],speeds[i]);
        }
        for (unsigned i=0;i<loads.size();++i) {
            after=sum(after,loads[i]);
            tb=sum(tb,cross(coords[i],loads[i]));
            w2+=dot(loads[i],velocity[i]);
            if (i%5==4) require(dot(loads[i],loads[i])==0.,"unused vertex received a load");
        }
        forceError=std::max(forceError,delta(before,after));
        momentError=std::max(momentError,delta(ta,tb));
        workError=std::max(workError,double(std::abs(w1-w2)));
    }
    gpu::check(cudaStreamDestroy(stream),"destroy stream");
    std::cout<<std::setprecision(12)<<"sites="<<size<<" steps=12 point="<<pointError
             <<" force="<<forceError<<" moment="<<momentError<<" work="<<workError<<'\n';
    require(pointError<1.e-12 && forceError<1.e-11 && momentError<1.e-11 && workError<1.e-11,
            "material point or transpose invariant");
    auto wrong=frame;
    wrong.faces=nullptr;
    reject([&]{ map.positions(wrong,view(locations)); });
    reject([&]{ map.gather(view(values),view(site).first(2)); });
    reject([&]{ map.gather(std::span<const V>{site.data(),10},view(site)); });
    reject([&]{ map.bind(frame,view(hits)); });
    require(map.stencils().empty(),"failed bind kept a stale attachment");
}

void rowLengths() {
    const mesh::Geometry panel{{{0,0,0},{1,0,0},{0,1,0},{1,1,0}},{{0,1,2},{1,3,2}}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{},4,{{-1,-1,-1},{1.5,1.5,1}},0};
    cfg.classifyZones=false;
    IbmMotion3D motion(cfg,panel,true);
    const Pose3D pose{};
    const auto frame=motion.poseBodies({&pose,1});
    SurfaceMap3D map;
    for (unsigned n:{1u,63u,64u,65u,16384u,3u}) {
        // First row has n entries, the last has 1. The two shared
        // vertices get n+1. Rebind the same map across the threshold.
        std::vector<V> points(n+1,{.25,.25,0});
        points.back()={.75,.75,0};
        std::vector<double> loads(n+1);
        long double total=0;
        for (unsigned i=0;i<n;++i) {
            loads[i]=(i%3==0 ? 1. : -.5)/(i+1);
            total+=loads[i];
        }
        loads.back()=2;
        gpu::DeviceArray<V> input;
        gpu::DeviceArray<SurfaceSample3D> hits(points.size());
        gpu::DeviceArray<double> source,target(4);
        input.upload(points);
        source.upload(loads);
        querySurface(frame,view(input),view(hits));
        map.bind(frame,view(hits));
        map.transpose(view(source),view(target));
        const auto first=target.download();
        const long double expect[]={.5L*total,.25L*total+.5L,.25L*total+.5L,1.L};
        for (unsigned i=0;i<4;++i)
            require(std::abs(first[i]-expect[i])<2e-14L,"long or short row sum");
        target.fillBytes(0xff);
        map.transpose(view(source),view(target));
        require(target.download()==first,"transpose reduction not repeatable");
    }
}
}
int main() try {
    transfer();
    rowLengths();
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
