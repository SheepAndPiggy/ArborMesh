#include "BackgroundQuality.hpp"
#include "OcTreeData.hpp"
#include "QuadTreeData.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class Tree> void reject(Tree tree,std::string_view expected) {
    try { mesh::checkBackground(tree); }
    catch (const std::invalid_argument& e) {
        check(std::string_view(e.what()).find(expected)!=std::string_view::npos,e.what());
        return;
    }
    throw std::runtime_error("invalid background accepted");
}
void split(octree::OcTreeData& t) {
    std::vector<std::uint8_t> marks(t.leafCount());
    marks.at(0)=1;
    gpu::DeviceArray<std::uint8_t> flags;
    flags.upload(marks);
    t.splitLeaves(flags.data());
}

void three() {
    octree::OcTreeData t({{0,0,0},{2,1,.5}},{2,1,.5});
    auto report=mesh::checkBackground(t.deviceView());
    check(report.leaves==1 && report.minLevel==1 && report.maxLevel==1 &&
          report.minEdge==.5 && report.maxEdge==2 && report.maxAspect==4 &&
          !report.hangingSubfaces,"single root with 2^63 integer volume");
    split(t);
    split(t);
    report=mesh::checkBackground(t.deviceView());
    check(report.minLevel==2 && report.maxLevel==3 && report.hangingSubfaces==12,
          "one refined octant");
    const auto before=t.download();
    auto v=t.deviceView();
    v.grid.periodic=octree::PeriodicAxes::All;
    check(mesh::checkBackground(v).hangingSubfaces==24,"wrapped octant");
    check(before.codes==t.download().codes,"audit changed layout");

    octree::OcTreeData seam({{0,0,0},{3,1,1}},{1,1,1});
    split(seam);
    split(seam);
    v=seam.deviceView();
    mesh::checkBackground(v);
    v.grid.periodic=octree::PeriodicAxes::X;
    reject(v,"2:1");
    v=seam.deviceView();
    --v.count;
    reject(v,"incomplete");
    v=seam.deviceView();
    ++v.grid.unitCount[1];
    reject(v,"lattice");

    octree::OcTreeData over;
    over.buildOversetGrid({{0,0,0},{2.5,1,1}},{1,1,1});
    report=mesh::checkBackground(over.deviceView());
    check(report.leaves==3 && report.minEdge==.5 && report.maxEdge==1 && report.maxAspect==2,
          "actual boundary root width");
    octree::OcTreeData tiny({{1.e16,0,0},{1.e16+2,1,1}},{2,1,1});
    split(tiny);
    reject(tiny.deviceView(),"edge");
}

void two() {
    using namespace quadtree;
    QuadTreeData t({{-2,-1},{4,1}},{2,1},PeriodicAxes::Y);
    const auto report=mesh::checkBackground(t.deviceView());
    check(report.leaves==6 && report.minEdge==1 && report.maxEdge==2 &&
          report.maxAspect==2 && !report.hangingSubfaces,"2D rectangle");
    auto d=t.download();
    gpu::DeviceArray<MortonCode> codes;
    gpu::DeviceArray<Level> levels;
    auto v=t.deviceView();
    d.codes[1]=d.codes[0]; codes.upload(d.codes); v.codes=codes.data();
    reject(v,"overlap");
    v=t.deviceView();
    d.levels[0]=0; levels.upload(d.levels); v.levels=levels.data();
    reject(v,"level");
    v=t.deviceView();
    d=t.download();
    d.codes.front()=1; codes.upload(d.codes); v.codes=codes.data();
    reject(v,"alignment");
    d.codes.front()=1ull<<63; codes.upload(d.codes);
    reject(v,"Morton");
    reject(DeviceView{},"missing");
}
}
int main() try {
    two();
    three();
    std::cout<<"background coverage, physical metrics and invalid layouts verified\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
