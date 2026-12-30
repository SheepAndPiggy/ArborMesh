#include "AdaptiveMotion2D.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace mesh2d;
using namespace quadtree;
using A=PeriodicAxes;
void check(bool ok,const char* why) {if (!ok) throw std::runtime_error(why);}

__global__ void readEdges(DeviceView t,DeviceMesh2D motion,EdgeNeighbors2D* result,unsigned* bad) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    for (unsigned d=0;d<4;++d) {
        const auto r=adjacent(t,i,d);
        result[4*i+d]=r;
        if (motion.neighbors) {
            if (motion.neighbor(i,d)!=(r.count ? r.leaf[0] : i) ||
                motion.neighbor(i,d,true)!=(r.count ? r.leaf[r.count-1] : i) ||
                motion.shift(i,d)!=r.shift) atomicExch(bad,1u);
        }
    }
}

// Independently cover every leaf edge by pixels in the finest retained grid.
void verify(DeviceView t,const HostData& data,DeviceMesh2D motion={}) {
    gpu::DeviceArray<EdgeNeighbors2D> edges(4*t.count);
    gpu::DeviceArray<unsigned> bad(1);
    bad.fillBytes(0);
    readEdges<<<(t.count+127)/128,128>>>(t,motion,edges.data(),bad.data());
    gpu::check(cudaGetLastError(),"inspect 2D edges");
    const auto rows=edges.download();
    check(!bad.download()[0],"motion cache mismatch");
    const auto grid=t.grid;
    const unsigned depth=*std::max_element(data.levels.begin(),data.levels.end());
    const unsigned scale=1u<<(grid.unitLevel-depth);
    const int dims[]={int(grid.unitCount[0]/scale),int(grid.unitCount[1]/scale)};
    std::vector<unsigned> pixels(dims[0]*dims[1],UINT32_MAX);
    std::vector<std::array<int,2>> lower(t.count);
    for (unsigned i=0;i<t.count;++i) {
        unsigned x,y;
        decode(data.codes[i],x,y);
        const auto u=lower[i]={int(x/scale),int(y/scale)};
        const int h=1<<(depth-data.levels[i]);
        for (int l=0;l<h;++l) for (int k=0;k<h;++k) {
            auto& id=pixels.at((u[1]+l)*dims[0]+u[0]+k);
            check(id==UINT32_MAX,"overlap");
            id=i;
        }
    }
    check(std::find(pixels.begin(),pixels.end(),UINT32_MAX)==pixels.end(),"hole in complete layout");
    for (unsigned i=0;i<t.count;++i) for (int d=0;d<4;++d) {
        auto r=rows[4*i+d];
        const int h=1<<(depth-data.levels[i]),a=d/2,b=1-a;
        auto p=lower[i];
        p[a]+=d%2 ? h : -1;
        const bool atEnd=p[a]<0 || p[a]==dims[a];
        if (atEnd && !(unsigned(grid.periodic)&(1<<a))) {
            check(!r.count && !r.shift,"physical boundary paired");
            continue;
        }
        const double length=a ? grid.upper.y-grid.origin.y : grid.upper.x-grid.origin.x;
        check(r.shift==(atEnd ? (d%2 ? length : -length) : 0.),"periodic shift");
        if (atEnd) p[a]=(p[a]+dims[a])%dims[a];
        for (int k=0;k<h;++k) {
            p[b]=lower[i][b]+k;
            const auto j=pixels[p[1]*dims[0]+p[0]];
            const int diff=int(data.levels[j])-data.levels[i];
            check(std::abs(diff)<=1 && r.count==(diff>0 ? 2u : 1u),"edge is not balanced");
            check(r.leaf[diff>0 && k>=h/2]==j,"wrong half-edge");
            check(r.coarsePart==(diff<0 ? unsigned(lower[i][b]>lower[j][b]) : 2u),"coarse half");
            if (data.flags[i] && !data.flags[j]) check(diff>=0,"CUT neighbor too coarse");
        }
    }
}

void staticCases() {
    const SurfaceData divider(Geometry{{{{-.2,-2},{.2,-2},{.2,2},{-.2,2}}}});
    for (auto axes:{A::None,A::X,A::Y,A::All}) {
        QuadTreeData t({{-2,-1},{2,1}},{1,2},axes);
        t.refineToSurface(divider,5);
        t.classifyZones({std::nextafter(2.,0.),.73});
        const auto d=t.download();
        verify(t.deviceView(),d);
        for (unsigned i=0;i<d.codes.size();++i) {
            const auto b=cellBox(t.grid(),d.codes[i],d.levels[i]);
            if (b.lo.x>.3) check(d.zones[i]==mesh::FLUID_ZONE,"rounded seed selected low side");
            if (b.hi.x<-.3) check(d.zones[i]==(t.grid().isPeriodic(0)?mesh::FLUID_ZONE:mesh::GEOM_ZONE),
                                   "periodic component mismatch");
        }
    }
    QuadTreeData one({{-.1,-1},{.2,1}},{1,2},A::All);
    verify(one.deviceView(),one.download());
    const auto g=one.grid();
    check(g.coordinate(0,g.unitCount[0])==.2,"upper endpoint lost");
    check(g.unitIndex(0,std::nextafter(.2,0.))==g.unitCount[0]-1,"wrapped final lattice point");
    bool rejected=false;
    try {QuadTreeData bad({{0,0},{1,1}},{1,1},A(4));}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"invalid axes");
}

void motionCases() {
    const Geometry shape{{{{.012,.018},{.185,.018},{.185,.26},{.012,.26}}}};
    for (unsigned layers:{0u,1u,2u,4u}) {
        MotionGrid cfg{{{0,0},{3,2}},{1,.5},{2.7,1.8},5,{{.001,.001},{2.99,1.99}},layers,A::All};
        AdaptiveMotion2D moving(cfg,shape);
        FixedMotion2D fixed(cfg,shape);
        cfg.sizing=SizeFieldOptions{};
        cfg.sizing->gradation=1.5;
        AdaptiveMotion2D sized(cfg,shape);
        for (auto delta:{Vec2{},Vec2{2.8,1.725},Vec2{1.2,.5},Vec2{}}) {
            Pose2D pose{{},0,delta};
            auto current=shape;
            transform(current,pose);
            SurfaceData wall(current);
            QuadTreeData reference(cfg.domain,cfg.root,cfg.periodic);
            reference.refineToSurface(wall,cfg.level);
            reference.refineCutLayers(wall,layers);
            reference.classifyZones(cfg.seed);
            const auto d=reference.download();
            const auto v=moving.updateDevice(pose);
            moving.download();
            const auto& m=moving.layout();
            check(d.codes==m.codes && d.levels==m.levels && d.flags==m.flags && d.zones==m.zones,
                  "adaptive layout differs from periodic rebuild");
            verify(v.leaves,m,v);
            const auto f=fixed.updateDevice(pose);
            fixed.download();
            verify(f.leaves,fixed.layout(),f);
            SizeField field(wall,std::ldexp(1.,1-cfg.level),1.,*cfg.sizing);
            QuadTreeData fresh(cfg.domain,cfg.root,cfg.periodic);
            fresh.refineToSizeField(wall,field,cfg.level);
            fresh.refineCutLayers(wall,layers);
            fresh.classifyZones(cfg.seed);
            const auto expected=fresh.download();
            const auto sv=sized.updateDevice(pose);
            sized.download();
            const auto& actual=sized.layout();
            check(expected.codes==actual.codes && expected.levels==actual.levels &&
                  expected.flags==actual.flags && expected.zones==actual.zones,
                  "sized layers differ from periodic rebuild");
            verify(sv.leaves,actual,sv);
        }
    }
}
}
int main() try {
    staticCases();
    motionCases();
    std::cout<<"2D periodic components, physical endpoints, edge coverage and motion verified\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
