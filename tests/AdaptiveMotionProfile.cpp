// Isolate frame updates for comparison across releases and Nsight capture.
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
    if (argc<4 || argc>10 || (std::string(argv[1])!="ibm" && std::string(argv[1])!="ov")) {
        std::cerr<<"usage: profile ibm|ov level repeats [fixed] [device|stride=N] [trace] [sizing] [hold] [roots=N]\n";
        return 1;
    }
    bool trace=false, device=false, fixed=false, sizing=false, hold=false;
    unsigned stride=0,roots=0;
    for (int i=4;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="trace") trace=true;
        else if (arg=="sizing") sizing=true;
        else if (arg=="hold") hold=true;
        else if (arg=="fixed") fixed=true;
        else if (arg=="device") device=true;
        else if (arg.starts_with("roots=")) {
            const int n=std::stoi(arg.substr(6));
            if (n<16 || n>65535 || n%2) return 1;
            roots=n;
        }
        else if (arg.starts_with("stride=")) {
            const int n=std::stoi(arg.substr(7));
            if (n<=0) return 1;
            stride=n;
            device=true;
        } else return 1;
    }
    const bool overset=std::string(argv[1])=="ov";
    const int level=std::stoi(argv[2]), repeats=std::stoi(argv[3]);
    if (level<1 || level>32 || repeats<1) return 1;
    MotionGrid cfg{{{-1.5,-1.5},{2.5,1.5}}, {.25,.25}, {-1,1},
                   static_cast<quadtree::Level>(level), {{-.15,-.34},{1.15,.34}}, 2};
    // Expand both sides by whole roots without translating the near wall grid.
    if (roots) {
        const double half=.125*roots;
        cfg.domain={{.5-half,-half},{.5+half,half}};
    }
    if (sizing) cfg.sizing=SizeFieldOptions{};
    const auto wall=readGeometry("pitch/wall.xy");
    const OversetInput blocks({"pitch/layers.xy"});
    std::ifstream file("pitch/poses.txt");
    std::vector<Pose2D> path;
    double t,a,x,y;
    while (file>>t>>a>>x>>y) path.push_back({{.25,0},a*(std::numbers::pi/180),{x,y}});
    if (path.size()<2 || !file.eof()) return 1;
    if (hold) std::fill(path.begin(),path.end(),path.front());
    std::cout<<"run,frame,setup,ms,n,output,links,reused,cache,search";
    if (sizing && !fixed) std::cout<<",size_queries,certified,outside";
    if (sizing && !fixed && roots) std::cout<<",sizing_roots,bounded";
    std::cout<<'\n';
    auto measure=[&]<class Grid>() {
        for (int r=-1;r<repeats;++r) {
            const auto start=Clock::now();
            auto grid=overset ? Grid(cfg,blocks) : Grid(cfg,wall);
            const double setup=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            for (std::size_t i=0;i<path.size();++i) {
                if (r==0 && i==1 && trace) gpu::check(cudaProfilerStart(),"start capture");
                const auto t0=Clock::now();
                DeviceMesh2D s;
                if (device) {
                    s=grid.updateDevice(path[i]);
                    if (stride && (i%stride==0 || i+1==path.size())) grid.download();
                } else {
                    const auto& frame=grid.update(path[i]);
                    s.leaves.count=grid.layout().codes.size();
                    s.backgroundCount=frame.mesh.quads.size();
                    s.linkCount=frame.links.size();
                    if constexpr (std::is_same_v<Grid,AdaptiveMotion2D>) s=grid.deviceView();
                }
                const double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                if (r<0) continue;
                std::cout<<r<<','<<i<<','<<setup<<','<<ms<<','<<s.leaves.count
                    <<','<<s.cellCount()<<','<<s.linkCount<<','<<s.reusedLinks
                    <<','<<s.cachedEdges<<','<<s.searchedEdges;
                if constexpr (std::is_same_v<Grid,AdaptiveMotion2D>) if (sizing) {
                    const auto work=grid.sizeWork();
                    std::cout<<','<<work.queries<<','<<work.reused<<','<<work.outside;
                    if (roots) std::cout<<','<<work.roots<<','<<work.bounded;
                }
                std::cout<<'\n';
            }
            if (r==0 && trace) gpu::check(cudaProfilerStop(),"stop capture");
        }
    };
    if (fixed) measure.operator()<FixedMotion2D>();
    else measure.operator()<AdaptiveMotion2D>();
}
