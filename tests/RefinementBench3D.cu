// Compare adding GPU sampling requests during and after adaptive layout.
// Inputs: the same two reference wings and 65 poses as twin_motion3d.
#include "ArborMesh3D.hpp"
#include "VtuReader.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace octree;

__global__ void wake(PointTarget3D* out,unsigned n,unsigned level,double time) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const double x=(i%128+.5)/128.,y=(i/128%16+.5)/16.-.5,z=(i/2048%16+.5)/16.-.5;
    out[i]={{1.02+.72*x,.14*y+.13*sin(6.283185307179586*(time-x)),.48*z},level};
}

void compare(const OcTreeData& a,const OcTreeData& b) {
    const auto x=a.download(),y=b.download();
    if (x.codes!=y.codes || x.levels!=y.levels || x.flags!=y.flags)
        throw std::runtime_error("different requested layouts");
}
}

int main(int argc,char** argv) try {
    if (argc!=5) throw std::invalid_argument("refinement_bench DIR LEVEL REPEATS POINTS");
    const std::string dir=argv[1];
    const auto level=std::stoi(argv[2]),repeats=std::stoi(argv[3]),n=std::stoi(argv[4]);
    if (level<2 || level>9 || repeats<0 || n<=0 || n>32768)
        throw std::invalid_argument("invalid depth, repeats or point count");
    const auto body=mesh::readVtu(dir+"/ibm/wing.vtu").geometry;
    MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{},Level(level),
                     {{-.5,-.95,-.75},{1.5,.95,.75}},2};
    cfg.classifyZones=false;
    const std::array walls{body,body};
    IbmMotion3D motion(cfg,walls,true);
    OcTreeData checkTree(cfg.domain,cfg.root);
    AdaptiveLayout3D checkLayout;
    Refinement3D requests,checkRequests;
    gpu::DeviceArray<PointTarget3D> points(n);
    requests.setPoints({points.data(),points.size()});
    checkRequests.setPoints({points.data(),points.size()});
    std::ifstream file(dir+"/poses.txt");
    std::vector<std::array<Pose3D,2>> poses(65);
    std::array<double,65> times;
    for (unsigned i=0;i<65;++i) {
        file>>times[i];
        for (auto& p:poses[i]) {
            auto& b=p.pivot; auto& a=p.axis; auto& t=p.translation;
            if (!(file>>b.x>>b.y>>b.z>>a.x>>a.y>>a.z>>p.radians>>t.x>>t.y>>t.z))
                throw std::runtime_error("invalid pose input");
            p.radians*=std::numbers::pi/180;
        }
    }
    std::cout<<"repeat,frame,ms,leaves,targets\n";
    for (int r=0;r<=repeats;++r) for (unsigned i=0;i<65;++i) {
        wake<<<(n+127)/128,128>>>(points.data(),n,level,times[i]);
        gpu::check(cudaDeviceSynchronize(),"prepare sampling sites");
        auto start=std::chrono::steady_clock::now();
        auto tree=motion.updateBodies(poses[i],requests);
        gpu::check(cudaDeviceSynchronize(),"refine background");
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (requests.stats().unmetPoints) throw std::runtime_error("uncovered sampling site");
        if (!repeats) {
            auto wall=motion.surfaceView();
            checkLayout.update(checkTree,wall.bvh,level,cfg.layers);
            checkRequests.apply(checkTree,level,wall,cfg.layers);
            compare(motion.tree(),checkTree);
        }
        if (r || !repeats) std::cout<<r<<','<<i<<','<<ms<<','<<tree.count<<','<<n<<'\n';
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
