#include "ArborMesh3D.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>

namespace {
using namespace surface;
using namespace octree;
using V=mesh::Vec3d;
void require(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class T> std::span<T> view(gpu::DeviceArray<T>& x) {return {x.data(),x.size()};}
template<class T> std::vector<T> copy(std::span<const T> data) {
    std::vector<T> v(data.size());
    gpu::check(cudaMemcpy(v.data(),data.data(),data.size_bytes(),cudaMemcpyDeviceToHost),"read shared sites");
    return v;
}
bool equal(V a,V b) {return a.x==b.x && a.y==b.y && a.z==b.z;}

void indices() {
    std::mt19937 rng(43);
    SharedSites3D sites;
    gpu::DeviceArray<V> input;
    for (unsigned n:{1u,255u,256u,257u,2049u,131071u}) {
        std::vector<V> points;
        for (unsigned i=0;i<n;++i) {
            const double a=(i%17)*.125, b=(i/17%17)*.125, c=(i/289%17)*.125;
            points.push_back({a,b,c});
        }
        std::shuffle(points.begin(),points.end(),rng);
        std::map<std::array<double,3>,unsigned> reference;
        std::vector<unsigned> expected;
        std::vector<V> first;
        for (auto p:points) {
            const auto [it,inserted]=reference.emplace(std::array{p.x,p.y,p.z},reference.size());
            expected.push_back(it->second);
            if (inserted) first.push_back(p);
        }
        input.upload(points);
        for (unsigned i=0;i<3;++i) {
            sites.reset(view(input));
            const auto active=copy(sites.points());
            require(active.size()==first.size() && std::equal(first.begin(),first.end(),active.begin(),equal),
                    "first-occurrence coordinates changed");
            require(copy(sites.indices())==expected,"wrong or unstable slot assignment");
        }
        sites.reset(sites.points());
        const auto identity=copy(sites.indices());
        for (unsigned i=0;i<identity.size();++i) require(identity[i]==i,"self rebind lost a unique coordinate");
    }
    input.upload(std::vector<V>(65536,{1,1,1}));
    sites.reset(view(input));
    const auto ids=copy(sites.indices());
    require(sites.points().size()==1 && *std::max_element(ids.begin(),ids.end())==0,
            "one highly repeated site was split");
    sites.reset({});
    require(sites.indices().empty() && sites.points().empty() && sites.query({}).empty(),"empty rebind");
}

void compare(const SurfaceSample3D& a,const SurfaceSample3D& b) {
    require(a.triangle==b.triangle && a.alternative==b.alternative && a.inputId==b.inputId &&
            a.feature==b.feature && a.bodyId==b.bodyId && a.sign==b.sign && a.distance==b.distance &&
            equal(a.normal,b.normal) && equal(a.faceNormal,b.faceNormal) && equal(a.point,b.point) &&
            std::equal(a.weights,a.weights+3,b.weights),"shared query disagrees with direct result");
}

void moving() {
    const mesh::Geometry wall{{{0,0,0},{1,0,0},{0,1,0}},{{0,1,2}}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{},4,{{-1.5,-1.5,-1},{1.5,1.5,1}},0};
    cfg.classifyZones=false;
    const std::array bodies{wall,wall};
    IbmMotion3D motion(cfg,bodies,true);
    const double tiny=std::nextafter(0.,1.),near=std::nextafter(.25,0.);
    const std::vector<V> points{{.25,.25,-0.},{.25,.25,tiny},{.25,.25,0.},{.25,.25,-tiny},
        {near,.25,0.},{.25,.25,tiny},{NAN,.25,0.},{NAN,.25,0.},{INFINITY,0,0},{-.2,-.4,.8}};
    gpu::DeviceArray<V> input,direct;
    input.upload(points);
    direct.upload(points);
    SharedSites3D sites;
    sites.reset(view(input));
    input.fillBytes(0xff);
    const auto ids=copy(sites.indices());
    require(ids==std::vector<unsigned>{0,1,0,2,3,1,4,5,6,7},"merged distinct coordinates or nonfinite slots");
    require(std::signbit(copy(sites.points())[0].z),"did not preserve first signed zero");
    gpu::DeviceArray<SurfaceSample3D> expected(points.size());
    cudaStream_t stream;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create shared stream");
    for (int i=0;i<6;++i) {
        std::array<Pose3D,2> pose{};
        pose[0].translation.z=(i-2)*.0625;
        pose[1].translation.z=-pose[0].translation.z;
        auto shape=wall;
        shape.positions[2].z=i==2 ? 0. : .03125*i;
        const std::array<VertexFrame3D,2> frames{{{wall.positions,pose[0]},{shape.positions,pose[1]}}};
        const auto frame=motion.poseVertices(frames);
        gpu::check(cudaDeviceSynchronize(),"make posed geometry ready");
        for (const auto opt:{QueryOptions3D{},QueryOptions3D{0.},QueryOptions3D{.08,.01,1}}) {
            const auto hits=sites.query(frame,opt,stream);
            querySurface(frame,view(direct),view(expected),opt,{},stream);
            gpu::check(cudaStreamSynchronize(stream),"finish shared queries");
            const auto full=expected.download(),shared=copy(hits);
            require(shared.size()==8,"wrong shared hit count");
            for (unsigned j=0;j<points.size();++j) compare(full[j],shared[ids[j]]);
        }
    }
    gpu::check(cudaStreamDestroy(stream),"destroy shared stream");
}
}
int main() try {
    indices();
    moving();
    std::cout<<"stable shared sites, exact coordinates, stale hints and independent fields passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
