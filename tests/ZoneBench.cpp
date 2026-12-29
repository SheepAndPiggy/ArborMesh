// Single-seed classification only, on a resident, previously refined tree.
#include "OcTreeData.hpp"
#include "QuadTreeData.hpp"
#include "VtuReader.hpp"
#include <chrono>
#include <iostream>

namespace {
template<class Tree,class Point>
void measure(const char* name,Tree& tree,Point seed) {
    for (int i=-5;i<25;++i) {
        const auto start=std::chrono::steady_clock::now();
        const auto z=tree.classifyZones(seed);
        gpu::check(cudaDeviceSynchronize(),"complete zone benchmark");
        const auto stop=std::chrono::steady_clock::now();
        if (z.cutCount+z.geomCount+z.fluidCount!=tree.leafCount()) throw std::runtime_error("invalid zone counts");
        if (i>=0) std::cout<<name<<','<<tree.leafCount()<<','<<i<<','
                          <<std::chrono::duration<double,std::milli>(stop-start).count()<<','
                          <<z.fluidCount<<','<<z.cutCount<<','<<z.geomCount<<'\n';
    }
}
}

int main(int argc,char** argv) try {
    std::cout<<"case,leaves,repeat,ms,fluid,cut,geom\n";
    for (int arg=1;arg<argc;++arg) {
        surface::SurfaceData wall(mesh::readVtu(argv[arg]));
        for (int k:{5,7,8}) {
            octree::OcTreeData tree({{-3.6,-2.4,-1.8},{3.6,2.4,1.8}},{.6,.6,.6});
            tree.refineToSurface(wall,k);
            tree.balance();
            tree.refineCutLayers(wall,1);
            measure(argv[arg],tree,mesh::Vec3d{-3.5,-2.3,-1.7});
        }
    }
    mesh2d::SurfaceData square(mesh2d::Geometry{{{{.3,.3},{.7,.3},{.7,.7},{.3,.7}}}});
    for (int k:{6,9,12}) {
        quadtree::QuadTreeData tree({{0,0},{1,1}},{.25,.25});
        tree.refineToSurface(square,k);
        tree.refineCutLayers(square,2);
        measure("square",tree,mesh2d::Vec2{.01,.01});
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
