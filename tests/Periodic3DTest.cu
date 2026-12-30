#include "ArborMesh3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace octree;
using namespace mesh3d;
using V=mesh::Vec3d;
using A=PeriodicAxes;
void check(bool ok,const char* text) {if (!ok) throw std::runtime_error(text);}

struct Row {
    // Explicit last word keeps the device-to-host record free of padding.
    unsigned id[4],side[4],quadrant[4],coarse,count,kind,reserved;
    double shift;
};
static_assert(sizeof(Row)==16*sizeof(unsigned)+sizeof(double));
__global__ void adjacency(DeviceMesh3D grid,Row* out) {
    const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=grid.cellCount()) return;
    for (unsigned f=0;f<6;++f) {
        auto a=grid.adjacent(i,f);
        Row r{};
        r.count=a.count;
        r.kind=unsigned(a.boundary);
        r.shift=a.shift;
        r.coarse=a.coarseQuadrant;
        for (unsigned j=0;j<a.count;++j) {
            r.id[j]=a.cells[j].cell;
            r.side[j]=a.cells[j].side;
            r.quadrant[j]=a.quadrant[j];
        }
        out[i*6+f]=r;
    }
}

// Independently rasterize the complete forest at the maximum retained
// depth. Probe every pixel on both sides of every face, including seams.
unsigned verify(const OcTreeData& tree) {
    const auto d=tree.download();
    const auto g=tree.grid();
    const auto n=d.codes.size();
    const unsigned depth=*std::max_element(d.levels.begin(),d.levels.end());
    const int scale=1<<(g.unitLevel-depth);
    const int dims[]={int(g.unitCount[0])/scale,int(g.unitCount[1])/scale,int(g.unitCount[2])/scale};
    std::vector<unsigned> pixels(dims[0]*dims[1]*dims[2],UINT32_MAX);
    const auto at=[&](int x,int y,int z) -> unsigned& {return pixels[(z*dims[1]+y)*dims[0]+x];};
    std::vector<std::array<int,3>> corners(n);
    for (unsigned i=0;i<n;++i) {
        unsigned x,y,z;
        morton::decode(d.codes[i],x,y,z);
        const auto c=corners[i]={int(x)/scale,int(y)/scale,int(z)/scale};
        const int h=1<<(depth-d.levels[i]);
        for (int a=0;a<3;++a) check(c[a]%h==0 && c[a]+h<=dims[a],"bad leaf bounds");
        for (int k=c[2];k<c[2]+h;++k) for (int j=c[1];j<c[1]+h;++j) for (int l=c[0];l<c[0]+h;++l) {
            auto& value=at(l,j,k);
            check(value==UINT32_MAX,"overlap in forest");
            value=i;
        }
    }
    check(std::find(pixels.begin(),pixels.end(),UINT32_MAX)==pixels.end(),"incomplete forest");
    gpu::DeviceArray<unsigned> anchors;
    octree::indexFaces(tree.deviceView(),anchors);
    DeviceMesh3D mesh;
    mesh.view.tree=tree.deviceView();
    mesh.view.backgroundCount=n;
    mesh.neighbors=anchors.data();
    gpu::DeviceArray<Row> result(6*n);
    adjacency<<<(n+127)/128,128>>>(mesh,result.data());
    gpu::check(cudaGetLastError(),"read periodic neighbors");
    const auto rows=result.download();
    constexpr int sides[]={4,2,1,3,0,5};
    PeriodicPairs3D table;
    const auto pairs=table.build(tree.deviceView());
    std::vector<PeriodicPair3D> data(pairs.size());
    if (!data.empty()) gpu::check(cudaMemcpy(data.data(),pairs.data(),pairs.size_bytes(),cudaMemcpyDeviceToHost),
                                  "check periodic pairs");
    const OcTreeDeviceView host{d.codes.data(),d.levels.data(),nullptr,nullptr,unsigned(n),g};
    long double area[3]={};
    std::size_t cursor=0;
    unsigned coarseFine=0;
    for (unsigned i=0;i<n;++i) for (int dir=0;dir<6;++dir) {
        const auto& row=rows[6*i+sides[dir]];
        const int a=dir/2,b=a==0?1:0,c=a==2?1:2,h=1<<(depth-d.levels[i]);
        auto p=corners[i];
        p[a]+=dir%2 ? h : -1;
        const bool seam=p[a]<0 || p[a]==dims[a];
        if (seam && !(unsigned(g.periodic)&(1<<a))) {
            check(!row.count && row.kind==unsigned(Boundary::Domain) && !row.shift,"wrapped physical face");
            continue;
        }
        if (seam) p[a]=(p[a]+dims[a])%dims[a];
        const double shift=seam ? (dir%2 ? 1 : -1)*(g.upper[a]-g.origin[a]) : 0.;
        check(row.kind==unsigned(seam ? Boundary::Periodic : Boundary::Interior) && shift==row.shift,
              "wrong face type or shift");
        if (seam && !(dir%2)) {
            for (unsigned q=0;q<row.count;++q) {
                const auto pair=data.at(cursor++);
                check(pair.low==i && pair.high==row.id[q] && pair.lowSide()==unsigned(sides[dir]) &&
                      pair.highSide()==row.side[q] && pair.axis==a && pair.period(g)==-shift,
                      "compact periodic link");
                check(pair.lowPart==(row.count==4 ? q : PeriodicPair3D::whole) &&
                      pair.highPart==(d.levels[pair.high]<d.levels[i] ? row.coarse : PeriodicPair3D::whole),
                      "compact periodic quadrant");
                auto patch=pair.patch(host);
                check(patch.lo[a]==g.origin[a] && patch.lo[a]==patch.hi[a],"wrong patch plane");
                const auto high=cellBox(g,d.codes[pair.high],d.levels[pair.high]);
                const auto low=cellBox(g,d.codes[i],d.levels[i]);
                for (int k:{b,c}) check(patch.lo[k]==std::max(low.lo[k],high.lo[k]) &&
                                         patch.hi[k]==std::min(low.hi[k],high.hi[k]),"wrong patch extent");
                area[a]+=(patch.hi[b]-patch.lo[b])*(patch.hi[c]-patch.lo[c]);
            }
        }
        if (seam && row.count==4) ++coarseFine;
        for (int y=0;y<h;++y) for (int x=0;x<h;++x) {
            p[b]=corners[i][b]+x;
            p[c]=corners[i][c]+y;
            const auto j=at(p[0],p[1],p[2]);
            const int diff=int(d.levels[j])-int(d.levels[i]);
            check(std::abs(diff)<=1,"face imbalance");
            if ((d.flags[i]&LeafSurface) && !(d.flags[j]&LeafSurface)) check(diff>=0,"CUT face imbalance");
            const unsigned q=diff>0 ? (2*x>=h)+2*(2*y>=h) : 0;
            check(row.count==(diff>0?4u:1u) && row.id[q]==j && row.side[q]==unsigned(sides[dir^1]) &&
                  row.quadrant[q]==q,"wrong neighbor, opposite face or quadrant");
            const unsigned opposite=diff<0 ? (corners[i][b]-corners[j][b])/h+
                2*(corners[i][c]-corners[j][c])/h : 0;
            check(row.coarse==opposite,"wrong subface on coarse neighbor");
        }
    }
    check(cursor==data.size(),"duplicate periodic link");
    for (int a=0;a<3;++a) {
        const int b=(a+1)%3,c=(a+2)%3;
        const double expected=g.isPeriodic(a) ? (g.upper[b]-g.origin[b])*(g.upper[c]-g.origin[c]) : 0.;
        check(std::abs(area[a]-expected)<1.e-12,"periodic area mismatch");
    }
    return coarseFine;
}

void probeAndBalance() {
    const Domain domain{{-1,-2,.125},{2.5,1.25,1.125}};
    for (int mask=0;mask<8;++mask) for (bool over:{false,true}) for (bool high:{false,true}) {
        OcTreeData t;
        if (over) t.buildOversetGrid(domain,{1,1,1},A(mask));
        else t.buildBaseGrid(domain,{1,1,1},A(mask));
        verify(t);
        if (over) check(t.grid().firstRootSize[0]==(mask&1 ? .75 : .5),"OverSet periodic end widths");
        for (int l=1;l<5;++l) {
            gpu::DeviceArray<std::uint8_t> mark;
            std::vector<std::uint8_t> h(t.leafCount(),0);
            h.at(high ? h.size()-1 : 0)=1;
            mark.upload(h);
            t.splitLeaves(mark.data());
        }
        if (mask) {
            PeriodicPairs3D pairs;
            bool rejected=false;
            try {pairs.build(t.deviceView());} catch (const std::invalid_argument&) {rejected=true;}
            check(rejected && pairs.pairs().empty(),"unbalanced seam accepted");
        }
        t.balance();
        const auto pairs=verify(t);
        if (mask) check(pairs>0,"no hanging periodic face");
    }
    OcTreeData t(domain,{1,1,1},A::X|A::Z);
    gpu::DeviceArray<V> points;
    points.upload({{-1,-2,.125},{2.5,-2,1.125},{-8,-2,-1.875},{6.,-2,3.125},
                   {0.,2.,1.},{std::nextafter(-1.,-2.),-2,.125},{INFINITY,0,0}});
    gpu::DeviceArray<unsigned> ids(points.size());
    locatePoints(t.deviceView(),{points.data(),points.size()},{ids.data(),ids.size()});
    auto index=ids.download();
    check(index[0]==index[1] && index[1]==index[2] && index[2]==index[3] && index[0]!=UINT32_MAX &&
          index[4]==UINT32_MAX && index[5]!=index[0] && index[5]!=UINT32_MAX && index[6]==UINT32_MAX,"periodic point location");
    bool rejected=false;
    try {t.buildBaseGrid(domain,{1,1,1},A(8));} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"invalid periodic axes accepted");
}

void zones() {
    const mesh::Geometry wall{{{1.4,0,0},{1.4,2,0},{1.4,2,2},{1.4,0,2}},{{0,1,2},{0,2,3}}};
    surface::SurfaceData data(wall);
    for (A mask:{A::None,A::Y|A::Z,A::X,A::All}) {
        OcTreeData tree({{0,0,0},{3,2,2}},{1,1,1},mask);
        tree.refineToSurface(data,4);
        tree.balance();
        const auto result=tree.classifyZones({.2,.2,.2});
        check(result.componentCount==(tree.grid().isPeriodic(0)?1u:2u),"periodic component connectivity");
        verify(tree);
    }
}

void fullSpan() {
    const mesh::Geometry plate{{{-.5,-.12,-1},{.5,.12,-1},{.5,.12,1},{-.5,-.12,1}},
                               {{0,1,2},{2,3,0}}};
    MotionGrid3D cfg{{{-1,-1,-1},{1,1,1}},{1,.5,1},{},4,{{-.75,-.5,-1},{.75,.5,1}},1};
    cfg.periodic=A::Z;
    cfg.classifyZones=false;
    auto reject=[](const MotionGrid3D& q,bool overset=false) {
        const auto grid=OcTreeData::describeGrid(q.domain,q.root,overset,q.periodic);
        try {motionRegion(q,grid);}
        catch (const std::invalid_argument&) {return;}
        throw std::runtime_error("unexpected permission to touch a domain endpoint");
    };
    auto bad=cfg;
    bad.periodic=A::X;
    reject(bad);
    bad=cfg;
    bad.classifyZones=true;
    reject(bad);
    bad=cfg;
    bad.sizing.emplace();
    reject(bad);
    reject(cfg,true);
    bad=cfg;
    bad.envelope.max.z=std::nextafter(1.,2.);
    reject(bad);
    bad=cfg;
    bad.envelope.min.x=-1;
    reject(bad);

    FixedMotion3D fixed(cfg,plate);
    AdaptiveMotion3D adaptive(cfg,plate);
    auto cuts=[&](const OcTreeHostData& data) {
        std::vector<MortonCode> codes;
        for (unsigned i=0;i<data.flags.size();++i) if (data.flags[i]&LeafSurface) {
            check(data.levels[i]==cfg.level,"coarse full-span CUT");
            codes.push_back(data.codes[i]);
        }
        return codes;
    };
    for (double offset:{0.,.2,-.2,0.}) {
        const Pose3D pose{{},{0,0,1},offset,{offset,0,0}};
        auto g=plate;
        transform(g,pose);
        surface::SurfaceData wall(g);
        OcTreeData tree(cfg.domain,cfg.root,cfg.periodic);
        tree.refineToSurface(wall,cfg.level);
        tree.balance();
        tree.refineCutLayers(wall,cfg.layers);
        const auto ref=tree.download();
        const auto a=adaptive.updateDevice(pose),f=fixed.updateDevice(pose);
        check(!a.zones && !f.zones,"full-span topology unexpectedly classified");
        verify(adaptive.tree());
        verify(fixed.tree());
        const auto actual=adaptive.tree().download();
        check(actual.codes==ref.codes && actual.levels==ref.levels && actual.flags==ref.flags,
              "full-span motion differs from static rebuild");
        check(!cuts(ref).empty() && cuts(ref)==cuts(fixed.tree().download()),"fixed full-span CUT keys");
    }
    Pose3D outside;
    outside.translation.z=1.e-9;
    bool rejected=false;
    try {adaptive.updateDevice(outside);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"full-span wall left domain");
}

void motion() {
    const mesh::Geometry wall{{{.012,.014,.04},{.18,.018,.045},{.02,.17,.05},{.035,.025,.22}},
                              {{0,2,1},{0,1,3},{1,2,3},{2,0,3}}};
    MotionGrid3D cfg{{{0,0,0},{3,2,1}},{1,1,1},{2.6,1.6,.7},5,
                     {{.001,.001,.001},{.55,.5,.5}},2};
    cfg.periodic=A::All;
    for (unsigned layers:{0u,1u,2u,3u}) {
        cfg.layers=layers;
        AdaptiveMotion3D adaptive(cfg,wall);
        FixedMotion3D fixed(cfg,wall);
        for (double delta:{0.,.2,0.}) {
            const Pose3D pose{{},{0,0,1},0.,{delta,delta,delta}};
            auto g=wall;
            transform(g,pose);
            surface::SurfaceData surface(g);
            OcTreeData reference(cfg.domain,cfg.root,cfg.periodic);
            reference.refineToSurface(surface,cfg.level);
            reference.balance();
            reference.refineCutLayers(surface,layers);
            reference.classifyZones(cfg.seed);
            adaptive.updateDevice(pose);
            fixed.updateDevice(pose);
            verify(adaptive.tree());
            verify(fixed.tree());
            const auto a=adaptive.tree().download(),b=reference.download();
            check(a.codes==b.codes && a.levels==b.levels && a.flags==b.flags && a.zones==b.zones,
                  "static and moving periodic mesh differ");
            if (!delta && layers>=2) {
                check(adaptive.partitionLeafCount()<adaptive.tree().leafCount() &&
                      fixed.partitionLeafCount()<fixed.tree().leafCount(),
                      "one-sided periodic wall lost the local exterior");
                for (const auto* tree:{&adaptive.tree(),&fixed.tree()}) {
                    const auto leaves=tree->download();
                    check(leaves.levels[tree->locateSeed({2.9,.02,.05})]==cfg.level,
                          "missing second layer across seam");
                }
            }
        }
    }
    // Both ends are occupied. The two windows must not be connected
    // through a fictitious exterior node at the seam.
    cfg.envelope.max.x=2.999;
    const std::array walls{wall,wall};
    std::array<Pose3D,2> poses{};
    poses[1].translation.x=2.81;
    for (bool adaptive:{false,true}) {
        IbmMotion3D pair(cfg,walls,adaptive);
        pair.updateBodies(poses);
        check(pair.partitionLeafCount()==pair.tree().leafCount(),"opposite seam windows were contracted");
        verify(pair.tree());
    }
}
}
int main() try {
    probeAndBalance();
    zones();
    fullSpan();
    motion();
    std::cout<<"periodic pairing, wrapping, balance, connected components and moving layers passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
