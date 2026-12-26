#include "OversetMotion3D.hpp"
#include "../src/3D/Overset/VolumeValidity.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

mesh::MeshIR cube(double r) {
    mesh::MeshIR m;
    for (int i=0;i<8;++i) m.geometry.positions.push_back({i&1?r:-r,i&2?r:-r,i&4?r:-r});
    for (auto face:std::array<std::array<unsigned,4>,6>{{
         {0,2,3,1},{4,5,7,6},{0,1,5,4},{2,6,7,3},{0,4,6,2},{1,3,7,5}}}) {
        m.geometry.triangles.push_back({face[0],face[1],face[2]});
        m.geometry.triangles.push_back({face[0],face[2],face[3]});
    }
    return m;
}

overset::Block shell() {
    overset::Block block{cube(.35),{},cube(.85)};
    auto& v=block.volume;
    const double p[]={-.85,-.6,-.35,.35,.6,.85};
    for (double z:p) for (double y:p) for (double x:p) v.points.push_back({x,y,z});
    for (unsigned k=0;k<5;++k) for (unsigned j=0;j<5;++j) for (unsigned i=0;i<5;++i) {
        if (i==2 && j==2 && k==2) continue;
        for (unsigned d:{0,1,7,6,36,37,43,42}) v.connectivity.push_back(i+6*j+36*k+d);
        v.offsets.push_back(v.connectivity.size());
        v.types.push_back(12);
    }
    return block;
}

double length(mesh::Vec3d p) { return std::hypot(p.x,p.y,p.z); }
mesh::Vec3d operator-(mesh::Vec3d p, mesh::Vec3d q) { return {p.x-q.x,p.y-q.y,p.z-q.z}; }

// Independent stencil on the regular shell, including all Dirichlet nodes.
void verify(const overset::Block& ref, const overset::Block& moved) {
    const auto& p=ref.volume.points;
    const auto& x=moved.volume.points;
    for (int i=0;i<216;++i) {
        const auto r=std::max({std::abs(p[i].x),std::abs(p[i].y),std::abs(p[i].z)});
        if (r==.85) check(length(x[i]-p[i])==0,"Top drift");
        else if (r==.35) {
            const int j=(p[i].x>0)+2*(p[i].y>0)+4*(p[i].z>0);
            check(length(x[i]-moved.wall.geometry.positions[j])==0,"boundary mismatch");
        } else {
            double diagonal=0;
            mesh::Vec3d sum{};
            for (int step:{-1,1,-6,6,-36,36}) {
                const int q=i+step;
                const double w=1/std::pow(length(p[q]-p[i]),2);
                const auto v=(x[q]-p[q])-(x[i]-p[i]);
                sum.x+=v.x*w; sum.y+=v.y*w; sum.z+=v.z*w;
                diagonal+=w;
            }
            check(length(sum)/diagonal<1.e-10,"bad displacement residual");
        }
    }
}

__global__ void validateHex(unsigned* ok) {
    mesh::Vec3d p[8];
    unsigned indices[8];
    for (unsigned i=0;i<8;++i) {
        p[i]={double(i&1),double((i>>1)&1),double(i>>2)};
        indices[i]=i;
    }
    ok[0]=overset::extension::positiveHex({p,indices,8,0});
    // All eight corners and center have positive determinant, yet the
    // mapping folds between corners. A corner-only test would miss it.
    const mesh::Vec3d folded[]={{-.0622,.483,.048},{1.1671,.0877,-.5662},{.6704,1.0272,.6972},
        {1.4598,1.2088,-.1088},{.211,.1739,1.1966},{1.762,.3462,.9288},
        {.0977,.495,.1437},{1.1729,1.4841,1.3488}};
    ok[1]=overset::extension::positiveHex({folded,indices,8,0});
}

void test() {
    gpu::DeviceArray<unsigned> ok(2);
    validateHex<<<1,1>>>(ok.data());
    gpu::check(cudaGetLastError(),"check folded hex fixture");
    check(ok.download()==std::vector<unsigned>{1,0},"invalid hex test");
    const auto ref=shell();
    octree::MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.8,-1.8,-1.8},4,
                            {{-1.3,-1.3,-1.3},{1.3,1.3,1.3}},1};
    for (bool adaptive:{false,true}) {
        overset::Motion3D motion(cfg,{ref},adaptive);
        gpu::DeviceArray<mesh::Vec3d> input;
        for (double amp:{0.,.08,-.04,.05,0.}) {
            auto points=ref.wall.geometry.positions;
            for (auto& p:points) {
                p.x+=amp*p.z;
                p.y+=amp*(1+p.z);
                p.z+=amp*p.x;
            }
            input.upload(points);
            const octree::VertexFrame3D shape{{input.data(),input.size()},{},octree::VertexMemory::Device};
            const auto view=motion.updateVertices({&shape,1});
            check(view.displacementResidual<=1.e-9,"unconverged solve");
            const auto blocks=motion.downloadBlocks();
            verify(ref,blocks.front());
            const auto actual=motion.downloadConnections();
            const auto cold=overset::connectivity(motion.tree(),motion.downloadBackground(),blocks);
            check(actual.size()==cold.size(),"deformed donor count");
            for (std::size_t i=0;i<cold.size();++i)
                check(actual[i].receiver.cell==cold[i].receiver.cell &&
                      actual[i].receiver.side==cold[i].receiver.side &&
                      actual[i].donor==cold[i].donor,"deformed donor mismatch");
        }
        const auto moved=cube(1.05);
        const octree::VertexFrame3D bad{moved.geometry.positions};
        bool rejected=false;
        try { motion.updateVertices({&bad,1},false); }
        catch (const std::invalid_argument& e) {
            rejected=std::string(e.what()).find("Jacobian")!=std::string::npos;
        }
        check(rejected,"inverted volume accepted without donors");
        rejected=false;
        try { motion.deviceView(); } catch (const std::logic_error&) { rejected=true; }
        check(rejected,"inverted OverSet frame remained readable");
        const octree::VertexFrame3D original{ref.wall.geometry.positions};
        motion.updateVertices({&original,1},false);
        verify(ref,motion.downloadBlocks().front());
        // More independent RHSs than the cache can hold. A projection
        // miss must use PCG and match an independently initialized solve.
        for (unsigned i=0;i<7;++i) {
            auto p=ref.wall.geometry.positions;
            p[i].x+=.03;
            p[(i+1)%8].z-=.02;
            const octree::VertexFrame3D frame{p};
            const auto result=motion.updateVertices({&frame,1},false);
            if (i>=4) check(result.displacementIterations>0,"uncertified extrapolation");
            auto solved=motion.downloadBlocks().front();
            verify(ref,solved);
            overset::Motion3D fresh(cfg,{ref},adaptive);
            fresh.updateVertices({&frame,1},false);
            auto independent=fresh.downloadBlocks().front();
            for (std::size_t j=0;j<solved.volume.points.size();++j)
                check(length(solved.volume.points[j]-independent.volume.points[j])<1.e-9,
                      "history-dependent displacement");
            if (!i) {
                const auto repeated=fresh.updateVertices({&frame,1},false);
                check(!repeated.displacementIterations,"repeated system not recycled");
            }
        }
        motion.updateDevice({});
        verify(ref,motion.downloadBlocks().front());
        rejected=false;
        try { motion.updateBodies({}); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"missing OverSet pose accepted");
        verify(ref,motion.downloadBlocks().front());
        motion.updateDevice({});
        verify(ref,motion.downloadBlocks().front());
    }
}
} // namespace

int main() {
    try { test(); }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
