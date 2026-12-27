#include "ArborMesh3D.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <cstring>
#include <stdexcept>

namespace {
using namespace octree;

void check(bool condition,const char* msg) {
    if (!condition) throw std::runtime_error(msg);
}

template<class T> std::vector<T> copy(const T* p,std::size_t n) {
    std::vector<T> out(n);
    gpu::check(cudaMemcpy(out.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"read geometry");
    return out;
}

mesh::Geometry tetra() {
    mesh::Geometry g;
    g.positions={{0,0,0},{.3,0,0},{0,.4,0},{0,0,.25}};
    g.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    return g;
}

MotionGrid3D config() {
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.5,-1.5,-1.5},4,
                     {{-1,-1,-1},{1,1,1}},2};
    cfg.classifyZones=false;
    return cfg;
}

void compare(surface::TriangleView3D v,const mesh::Geometry& g) {
    surface::SurfaceData reference(g);
    const auto w=reference.view();
    const unsigned n=w.triangleCount;
    check(v.orientation==surface::Orientation3D::Closed && v.faces && v.vertexCount==g.positions.size(),
          "closed topology not recognized");
    const auto ids=copy(v.inputIds,n);
    const auto other=reference.sortedTriangleIds().download();
    const auto adj=copy(v.adjacent,3*n);
    const auto p=copy(v.bvh.pseudoNormals,n),q=copy(w.pseudoNormals,n);
    const auto x=copy(v.bvh.normals,n),y=copy(w.normals,n);
    const auto tri=copy(v.bvh.triangles,n);
    const auto order=copy(v.faces,n);
    std::vector<unsigned> inverse(n);
    for (unsigned i=0;i<n;++i) inverse[other[i]]=i;
    for (unsigned i=0;i<n;++i) {
        const auto id=ids[i],j=inverse[id];
        const auto f=order[id];
        const std::array corners{f.v0,f.v1,f.v2};
        for (unsigned a=0;a<3;++a) {
            const auto point=g.positions[corners[a]];
            const auto b=adj[3*id+a];
            check(b>=0 && b<int(n),"missing manifold edge");
            const auto next=order[b];
            const std::array end{next.v0,next.v1,next.v2};
            bool found=false;
            for (int k=0;k<3;++k)
                found|=end[k]==corners[(a+1)%3] && end[(k+1)%3]==corners[a] && adj[3*b+k]==int(id);
            check(found,"edge direction or reciprocity");
            const double pos[]={point.x,point.y,point.z};
            for (int k=0;k<3;++k) {
                check(std::abs(tri[i].v[a][k]-pos[k])<1.e-14,"posed corner mapping");
                check(std::abs(x[i].v[k]-y[j].v[k])<1.e-13,"face normal");
                for (int e=0;e<6;++e)
                    check(std::abs(p[i].n[e][k]-q[j].n[e][k])<1.e-12,"posed feature normals");
            }
        }
    }
}

void geometrySteps() {
    auto g=tetra();
    auto cfg=config();
    gpu::DeviceArray<mesh::Vec3d> pos;
    for (bool sized:{false,true}) {
        if (sized) cfg.sizing=feature::SizeFieldOptions{};
        AdaptiveMotion3D motion(cfg,g);
        motion.updateDevice({});
        mesh3d::IbmSnapshot3D snapshot;
        snapshot.capture(motion.deviceView());
        check(!motion.surfaceView().bvh.normals,"unexpected default normal request");
        auto a=motion.surfaceView(true);
        compare(a,g);
        check(motion.surfaceView(true).bvh.normals==a.bvh.normals,"duplicate geometry cache");
        const Pose3D rotate{{},{1,2,-1},.35,{.15,-.01,.024}};
        auto h=g;
        transform(h,rotate);
        auto b=motion.poseBodies({&rotate,1});
        check(b.revision>a.revision,"stale geometry revision");
        compare(b,h);
        bool stale=false;
        try { motion.deviceView(); } catch (const std::logic_error&) { stale=true; }
        check(stale && snapshot.deviceView().count,"unmeshed pose reused stale grid");
        for (auto memory:{VertexMemory::Device,VertexMemory::Host}) {
            h=g;
            h.positions[3].x+=.22;
            pos.upload(h.positions);
            const auto* input=memory==VertexMemory::Host ? h.positions.data() : pos.data();
            const VertexFrame3D v{{input,h.positions.size()},rotate,memory};
            auto expected=h;
            transform(expected,rotate);
            compare(motion.poseVertices({&v,1}),expected);
            motion.updateVertices({&v,1});
            if (memory==VertexMemory::Device) pos.fillBytes(0xff);
            compare(motion.surfaceView(true),expected);
            AdaptiveMotion3D cold(cfg,g);
            const VertexFrame3D ref{h.positions,rotate};
            cold.updateVertices({&ref,1});
            const auto left=motion.tree().download(),right=cold.tree().download();
            check(left.codes==right.codes && left.flags==right.flags,"geometry-only step poisoned layout");
        }
        auto bad=g.positions;
        bad[0].y=NAN;
        pos.upload(bad);
        const VertexFrame3D v{{pos.data(),bad.size()},{},VertexMemory::Device};
        bool rejected=false;
        try { motion.poseVertices({&v,1}); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"nonfinite device point");
    }
}

void multiple() {
    const auto g=tetra();
    const std::array walls{g,g};
    IbmMotion3D motion(config(),walls,true);
    std::array<Pose3D,2> poses{};
    poses[0].translation.x=-.5; poses[1].translation.x=.5;
    auto view=motion.poseBodies(poses);
    check(view.bodyCount==2,"body count");
    mesh::Geometry together;
    for (auto pose:poses) {
        auto h=g;
        transform(h,pose);
        for (auto v:h.triangles) {
            const unsigned b=together.positions.size();
            together.triangles.push_back({v.v0+b,v.v1+b,v.v2+b});
        }
        together.positions.insert(together.positions.end(),h.positions.begin(),h.positions.end());
    }
    compare(view,together);
    check(copy(view.bodyIds,8)==std::vector<unsigned>({0,0,0,0,1,1,1,1}),"wrong body owner");
}

void sheet() {
    auto g=tetra();
    g.triangles.resize(1);
    AdaptiveMotion3D open(config(),g);
    open.updateDevice({});
    auto v=open.surfaceView(true);
    check(v.orientation==surface::Orientation3D::Open && copy(v.adjacent,3)==std::vector<int>(3,-1),
          "open surface adjacency");
    g.triangles.push_back(g.triangles[0]);
    AdaptiveMotion3D flipped(config(),g);
    flipped.updateDevice({});
    v=flipped.surfaceView(true);
    check(v.orientation==surface::Orientation3D::Inconsistent &&
          copy(v.adjacent,6)==std::vector<int>(6,-2),"same winding not flagged");
}

void fan() {
    constexpr unsigned n=1024;
    mesh::Geometry g;
    g.positions.push_back({});
    for (unsigned i=0;i<n;++i) {
        const double theta=2.*std::acos(-1.)*i/n;
        g.positions.push_back({.4*std::cos(theta),.4*std::sin(theta),0.});
        g.triangles.push_back({0,i+1,(i+1)%n+1});
    }
    AdaptiveMotion3D motion(config(),g);
    Pose3D pose{};
    auto v=motion.poseBodies({&pose,1});
    auto first=copy(v.bvh.pseudoNormals,n);
    for (const auto& q:first)
        check(std::abs(q.n[0][2]-2.*std::acos(-1.))<1.e-12,"high-valence fan angle sum");
    pose.radians=.5;
    motion.poseBodies({&pose,1});
    pose.radians=0.;
    v=motion.poseBodies({&pose,1});
    auto again=copy(v.bvh.pseudoNormals,n);
    check(!std::memcmp(first.data(),again.data(),n*sizeof(first[0])),"fan normal order changed");
}
}

int main() try {
    geometrySteps();
    multiple();
    sheet();
    fan();
    std::cout<<"shared geometry matches cold normals, indexed connectivity and motion\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
