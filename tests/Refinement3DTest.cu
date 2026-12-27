#include "ArborMesh3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace octree;

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class Error=std::invalid_argument,class F> void reject(F run) {
    try { run(); } catch (const Error&) { return; }
    throw std::runtime_error("invalid input accepted");
}

template<class T> std::vector<T> read(std::span<const T> v) {
    std::vector<T> a(v.size());
    if (!v.empty()) gpu::check(cudaMemcpy(a.data(),v.data(),v.size_bytes(),cudaMemcpyDeviceToHost),"read results");
    return a;
}

// Compare all face adjacencies against an independent uniform test lattice.
void verify(const OcTreeData& tree,unsigned level,const mesh::Geometry& body={}) {
    auto v=tree.download();
    auto g=tree.grid();
    const unsigned base=1u<<(level-1);
    const unsigned nx=base*g.rootCount[0],ny=base*g.rootCount[1],nz=base*g.rootCount[2];
    std::vector<int> levels(nx*ny*nz,-1);
    for (unsigned i=0;i<v.codes.size();++i) {
        check((!i || v.codes[i-1]<v.codes[i]) && v.levels[i]<=level,"Morton order or level");
        auto b=cellBox(g,v.codes[i],v.levels[i]);
        unsigned lo[3],n=1u<<(level-v.levels[i]);
        for (unsigned k=0;k<3;++k)
            lo[k]=std::llround(base*(b.lo[k]-g.origin[k])/g.rootSize[k]);
        for (unsigned z=lo[2];z<lo[2]+n;++z) for (unsigned y=lo[1];y<lo[1]+n;++y)
            for (unsigned x=lo[0];x<lo[0]+n;++x) {
                int& cell=levels.at(x+nx*(y+ny*z));
                check(cell==-1,"overlapping leaves");
                cell=v.levels[i];
            }
        bool hit=false;
        for (auto t:body.triangles) {
            const auto a=body.positions[t.v0],p=body.positions[t.v1],c=body.positions[t.v2];
            hit|=surface::triangleIntersectsBox({{{a.x,a.y,a.z},{p.x,p.y,p.z},{c.x,c.y,c.z}}},b);
        }
        check(v.flags[i]==(hit ? LeafSurface : LeafNone),"wrong CUT classification after refinement");
        if (tree.hasZones()) check((v.zones[i]==mesh::CUT_ZONE)==hit,"invalid zone");
    }
    for (unsigned i=0;i<levels.size();++i) {
        int l=levels[i];
        check(l>0 && (!(i%nx) || abs(l-levels[i-1])<=1) &&
              (!(i/nx%ny) || abs(l-levels[i-nx])<=1) &&
              (i<nx*ny || abs(l-levels[i-nx*ny])<=1),"incomplete or unbalanced layout");
    }
}

void locateTest() {
    for (bool over:{false,true}) {
        OcTreeData t;
        const Domain d{{-2.7,-.3,-1.3},{2.8,1.4,1.6}};
        if (over) t.buildOversetGrid(d,{.8,.4,.45});
        else t.buildBaseGrid(d,{.8,.4,.45});
        const auto v=t.download();
        std::vector<mesh::Vec3d> x;
        for (auto code:v.codes) {
            auto b=cellBox(t.grid(),code,1);
            x.push_back({b.lo[0],b.lo[1],b.lo[2]});
            if (b.lo[0]>d.min.x) x.push_back({std::nextafter(b.lo[0],-INFINITY),b.lo[1],b.lo[2]});
        }
        x.push_back(d.max);
        x.push_back({3,0,0});
        x.push_back({0,NAN,0});
        gpu::DeviceArray<mesh::Vec3d> points;
        points.upload(x);
        gpu::DeviceArray<unsigned> leaves(x.size());
        leaves.fillBytes(0);
        const std::span<const mesh::Vec3d> input{points.data(),x.size()};
        const std::span<unsigned> result{leaves.data(),x.size()};
        locatePoints(t.deviceView(),input,result,result);
        const auto out=leaves.download();
        for (unsigned i=0;i<x.size();++i) {
            if (i+2>=x.size()) { check(out[i]==UINT32_MAX,"invalid point found"); continue; }
            const auto b=cellBox(t.grid(),v.codes.at(out[i]),1);
            if (i%23==0) check(t.locateSeed(x[i])==out[i],"CPU/GPU location mismatch");
            const double p[]={x[i].x,x[i].y,x[i].z};
            for (unsigned a=0;a<3;++a) {
                if (!(p[a]>=b.lo[a] && (p[a]<b.hi[a] || p[a]==t.grid().upper[a]))) {
                    std::cerr<<std::hexfloat<<"grid "<<over<<" point "<<i<<" axis "<<a<<" p="<<p[a]
                             <<" bounds "<<b.lo[a]<<" "<<b.hi[a]<<'\n';
                    throw std::runtime_error("wrong containing leaf");
                }
            }
        }
        reject([&]{ locatePoints(t.deviceView(),input,result.subspan(1)); });
    }
}

void pointsAndBudget() {
    const Domain d{{0,0,0},{2,1,1}};
    OcTreeData t(d,{1,.5,.5});
    Refinement3D requests;
    gpu::DeviceArray<PointTarget3D> list;
    list.upload({{{.99,.49,.49},5},{{.99,.49,.49},2,.0625},{{1.9,.9,.9},6},
                 {{-1,0,0},4},{{0,0,0},0,-1},{{2,1,1},0,.25},{{0,1,0}},{{0,1,NAN},2}});
    requests.setPoints({list.data(),list.size()});
    requests.assess(t.deviceView(),5);
    check(read(requests.pointResults())[0].status==TargetStatus::Coarse,"coarse feedback");
    const auto before=t.download();
    requests.setLeafBudget(22);
    requests.apply(t,5);
    const auto shortfall=requests.stats();
    check(shortfall.budgetExceeded && t.download().codes==before.codes &&
          shortfall.initialLeaves==shortfall.finalLeaves,"budget corrupted geometry");
    check(read(requests.pointResults())[0].status==TargetStatus::Budget,"missing budget feedback");
    requests.setLeafBudget(0);
    requests.apply(t,5);
    auto results=read(requests.pointResults());
    check(results[0].leaf==results[1].leaf && results[1].edge==.0625 &&
          results[1].requested==5 && results[1].status==TargetStatus::Met,"maxEdge or duplicate");
    check(results[2].status==TargetStatus::LevelLimit && results[2].actual==5,"level limit");
    check(results[3].status==TargetStatus::Outside && results[4].status==TargetStatus::Invalid &&
          results[5].status==TargetStatus::Met && results[6].status==TargetStatus::Disabled &&
          results[7].status==TargetStatus::Invalid && requests.stats().unmetPoints==4,"point diagnostics");
    verify(t,5);

    OcTreeData same(d,{1,.5,.5});
    const auto n=t.leafCount();
    requests.setLeafBudget(n-1);
    requests.apply(same,5);
    check(requests.stats().budgetExceeded && same.leafCount()==8,"balance exceeded budget");
    requests.setLeafBudget(n);
    requests.apply(same,5);
    check(!requests.stats().budgetExceeded && same.download().codes==t.download().codes,"exact budget");
    requests.apply(same,5);
    check(same.leafCount()==n,"repeated request changed mesh");
}

void intervals() {
    const Domain domain{{0,0,0},{2,2,2}};
    OcTreeData coarse(domain,{1,1,1});
    Refinement3D r;
    gpu::DeviceArray<Level> levels;
    gpu::DeviceArray<double> sizes;
    levels.upload({4,0,2,0,0,0,0,0});
    sizes.upload({0.,0.,.125,0.,0.,0.,0.,NAN});
    r.setLeafTargets(coarse.deviceView(),{levels.data(),levels.size()},{sizes.data(),sizes.size()});
    levels.fillBytes(0);
    sizes.fillBytes(0);
    r.apply(coarse,4);
    verify(coarse,4);
    auto a=read(r.leafResults());
    check(a.size()==3 && a[0].actual==4 && a[1].actual==4 && a[1].sourceIndex==2 &&
          a[2].status==TargetStatus::Invalid && r.stats().unmetLeaves==1,"interval or array lifetime");
    const auto old=coarse.download();
    std::vector<Level> fine(old.codes.size(),0);
    fine[373]=5;
    levels.upload(fine);
    r.setLeafTargets(coarse.deviceView(),{levels.data(),levels.size()});
    coarse.buildBaseGrid(domain,{1,1,1});
    r.apply(coarse,5);
    verify(coarse,5);
    auto b=read(r.leafResults());
    check(b.size()==1 && b[0].code==old.codes[373] && b[0].actual==5,"shifted leaf index");
    OcTreeData wrong(domain,{.5,1,1});
    reject([&]{ r.apply(wrong,5); });
    reject([&]{ r.setLeafTargets(wrong.deviceView(),{levels.data(),1}); });
    r.clearLeafTargets();
    r.apply(wrong,5);
    check(r.stats().initialLeaves==r.stats().finalLeaves,"empty refinement");
    OcTreeData left({{-3,0,0},{1,1,1}},{1,1,1});
    OcTreeData right({{-3,0,0},{std::nextafter(1.,2.),1,1}},{1,1,1});
    levels.upload({0,0,0,2});
    r.setLeafTargets(left.deviceView(),{levels.data(),levels.size()});
    reject([&]{ r.apply(right,5); });
}

void fused() {
    // Reuse the previous frame as the application index space. Several
    // fine leaves can request the same parent and compete with point sites.
    mesh::Geometry g;
    g.positions={{-.32,-.41,0},{.46,-.3,0},{-.07,.2,.09}};
    g.triangles={{0,1,2}};
    surface::SurfaceData surface(g);
    const Domain domain{{-1,-1,-1},{1,1,1}};
    for (unsigned layers:{0u,1u,2u,4u}) {
        OcTreeData a(domain,{.5,.5,.5}),b(domain,{.5,.5,.5});
        AdaptiveLayout3D fused,post;
        Refinement3D input;
        gpu::DeviceArray<PointTarget3D> probes;
        gpu::DeviceArray<Level> levels;
        for (unsigned step=0;step<7;++step) {
            std::vector<Level> target=a.download().levels;
            for (unsigned j=0;j<target.size();++j)
                target[j]=(j+step)%23 || step==6 ? 0 : target[j]+1;
            levels.upload(target);
            input.setLeafTargets(a.deviceView(),{levels.data(),levels.size()});
            probes.upload({{{.1*step-.23,-.71,.87},step==6 ? 0u : step+2},
                           {{.4,.1,.7},0,step==6 ? 0. : .045}});
            input.setPoints({probes.data(),probes.size()});
            fused.update(a,surface.view(),5,layers,input);
            post.update(b,surface.view(),5,layers);
            input.apply(b,5,{surface.view()},layers);
            const auto x=a.download(),y=b.download();
            check(x.codes==y.codes && x.levels==y.levels && x.flags==y.flags,
                  "fused requirements differ from post-layout refinement");
            verify(a,5,g);
        }
    }
}

void motion() {
    mesh::Geometry body;
    body.positions={{-.2,-.2,-.2},{.3,-.2,-.2},{-.2,.3,-.2},{-.2,-.2,.3}};
    body.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    gpu::DeviceArray<PointTarget3D> points;
    points.upload({{{1.8,1.8,1.8},5}});
    Refinement3D r;
    r.setPoints({points.data(),1});
    MotionGrid3D grid{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.8,-1.8,-1.8},5,
                      {{-.5,-.5,-.5},{.5,.5,.5}},2};
    for (bool sized:{false,true}) {
        if (sized) grid.sizing=feature::SizeFieldOptions{20,4,2.,45};
        AdaptiveMotion3D motion(grid,body);
        motion.updateDevice({});
        const auto initial=motion.tree().download();
        motion.updateDevice({},r);
        const auto active=motion.tree().download();
        check(active.codes.size()>initial.codes.size() && r.stats().unmetPoints==0,"motion missed point");
        verify(motion.tree(),5,body);
        const VertexFrame3D frame{body.positions};
        motion.updateVertices({&frame,1},r);
        check(motion.tree().download().codes==active.codes,"point request not repeatable");
        reject([&]{ motion.updateVertices({},r); });
        reject<std::logic_error>([&]{ r.pointResults(); });
        motion.updateDevice({},r);
        Pose3D far;
        far.translation.x=4;
        reject([&]{ motion.updateDevice(far,r); });
        reject<std::logic_error>([&]{ r.stats(); });
        motion.updateDevice({});
        const auto next=motion.tree().download();
        check(initial.codes==next.codes && initial.flags==next.flags && initial.zones==next.zones,
              "expired requests prevented coarsening");
        FixedMotion3D fixed(grid,body);
        fixed.updateDevice({});
        const auto n=fixed.tree().leafCount();
        fixed.updateDevice({},r);
        check(fixed.tree().leafCount()==n && (sized || r.stats().unmetPoints==1),
              "changed fixed background");
    }
    // A seed can be covered after refinement has already evaluated requests.
    grid.sizing.reset();
    grid.seed={.35,-.18,-.18};
    AdaptiveMotion3D moved(grid,body);
    moved.updateDevice({},r);
    Pose3D touch;
    touch.translation.x=.0625;
    reject([&]{moved.updateDevice(touch,r);});
    reject<std::logic_error>([&]{r.pointResults();});
    moved.updateDevice({},r);
    check(!r.stats().unmetPoints,"could not recover after failed classification");
}
} // namespace

int main() try {
    locateTest();
    pointsAndBudget();
    intervals();
    fused();
    motion();
    std::cout<<"point location, feedback, budgets, multi-level targets and coarsening passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
