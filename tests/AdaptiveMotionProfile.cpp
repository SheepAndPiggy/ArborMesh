// Isolate the adaptive path for comparison across releases and Nsight capture.
// Run from the directory containing the pitch/ files from examples/pitch2d.py.
#include "AdaptiveMotion2D.hpp"
#include <cuda_profiler_api.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numbers>

int main(int argc,char** argv) {
    using namespace mesh2d;
    using Clock=std::chrono::steady_clock;
    if (argc<4 || argc>5 || (std::string(argv[1])!="ibm" && std::string(argv[1])!="ov")) {
        std::cerr<<"usage: profile ibm|ov level repeats [trace]\n";
        return 1;
    }
    const bool overset=std::string(argv[1])=="ov";
    const int level=std::stoi(argv[2]), repeats=std::stoi(argv[3]);
    if (level<1 || level>32 || repeats<1) return 1;
    const MotionGrid cfg{{{-1.5,-1.5},{2.5,1.5}}, {.25,.25}, {-1,1},
                         static_cast<quadtree::Level>(level), {{-.15,-.34},{1.15,.34}}, 2};
    const auto wall=readGeometry("pitch/wall.xy");
    const OversetInput blocks({"pitch/layers.xy"});
    std::ifstream file("pitch/poses.txt");
    std::vector<Pose2D> path;
    double t,a,x,y;
    while (file>>t>>a>>x>>y) path.push_back({{.25,0},a*(std::numbers::pi/180),{x,y}});
    if (path.size()<2 || !file.eof()) return 1;
    std::cout<<"run,frame,setup,ms,n,output,links,reused,cache,search\n";
    for (int r=-1;r<repeats;++r) {
        const auto start=Clock::now();
        auto grid=overset ? AdaptiveMotion2D(cfg,blocks) : AdaptiveMotion2D(cfg,wall);
        const double setup=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        for (std::size_t i=0;i<path.size();++i) {
            if (r==0 && i==1 && argc>4) gpu::check(cudaProfilerStart(),"start capture");
            const auto t0=Clock::now();
            const auto& frame=grid.update(path[i]);
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
            const auto& s=grid.stats();
            if (r>=0) std::cout<<r<<','<<i<<','<<setup<<','<<ms<<','<<grid.layout().codes.size()
                <<','<<frame.mesh.quads.size()<<','<<frame.links.size()<<','<<s.reusedLinks
                <<','<<s.cachedEdges<<','<<s.searchedEdges<<'\n';
        }
        if (r==0 && argc>4) gpu::check(cudaProfilerStop(),"stop capture");
    }
}
