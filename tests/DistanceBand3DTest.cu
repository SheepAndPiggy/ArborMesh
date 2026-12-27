#include "ArborMesh3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace octree;
using mesh::Vec3d;
void check(bool ok,const char* error) { if (!ok) throw std::runtime_error(error); }

mesh::Geometry cube(double center,double radius) {
    mesh::Geometry g;
    for (int i=0;i<8;++i)
        g.positions.push_back({center+(i&1 ? radius : -radius),i&2 ? radius : -radius,i&4 ? radius : -radius});
    constexpr unsigned faces[][4]={{0,2,3,1},{4,5,7,6},{0,1,5,4},{2,6,7,3},{0,4,6,2},{1,3,7,5}};
    for (auto& f:faces) {
        g.triangles.push_back({f[0],f[1],f[2]});
        g.triangles.push_back({f[0],f[2],f[3]});
    }
    return g;
}

// Analytic distance from an axis-aligned box to a cube boundary, including
// face, edge and corner contacts. Independent of triangle tessellation.
bool overlaps(surface::BoxD b,Vec3d center,double radius,double inner,double outer) {
    const double p[]={center.x,center.y,center.z};
    double square=0,inside=INFINITY;
    for (int k=0;k<3;++k) {
        const double a=b.lo[k]-p[k],z=b.hi[k]-p[k];
        inside=std::min({inside,a+radius,radius-z});
        const double d=std::max({0.,-radius-z,a-radius});
        square+=d*d;
    }
    return inside>0 ? inside<=inner : square<=outer*outer;
}

unsigned checkCube(const OcTreeData& tree,Vec3d center,double radius,const DistanceBand3D& band,unsigned depth) {
    unsigned missed=0;
    const auto data=tree.download();
    for (unsigned i=0;i<data.codes.size();++i) {
        const auto box=cellBox(tree.grid(),data.codes[i],data.levels[i]);
        const bool hit=overlaps(box,center,radius,0,0);
        if (band.body==UINT32_MAX)
            check(hit==bool(data.flags[i]&LeafSurface),"band changed CUT definition");
        if (overlaps(box,center,radius,band.inside,band.outside)) missed+=data.levels[i]<depth;
    }
    return missed;
}

MotionGrid3D config() {
    return {{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.875,-1.875,-1.875},5,
             {{-1.5,-1,-1},{1.5,1,1}},2};
}

void shells() {
    const auto g=cube(0.,.5);
    auto cfg=config();
    AdaptiveMotion3D m(cfg,g);
    Refinement3D request;
    const std::array bands{DistanceBand3D{.05,.34,5},DistanceBand3D{.1875,.125,0,.0625}};
    request.setBands(bands);
    for (int i=0;i<3;++i) {
        Pose3D pose;
        pose.translation={i*.125,-i*.0625,i*.03125};
        m.updateDevice(pose);
        const auto count=m.tree().leafCount();
        const auto initial=m.tree().download();
        request.assess(m.deviceView(),cfg.level,m.surfaceView(true));
        unsigned shortfalls[2];
        gpu::check(cudaMemcpy(shortfalls,request.bandShortfalls().data(),sizeof(shortfalls),
                              cudaMemcpyDeviceToHost),"read band shortfalls");
        for (int j=0;j<2;++j)
            check(shortfalls[j]==checkCube(m.tree(),pose.translation,.5,bands[j],5),"analytic band count");
        check(shortfalls[0] && request.stats().unmetBandLeaves>=shortfalls[0],"missing shortfall");
        request.setLeafBudget(count);
        m.updateDevice(pose,request);
        check(request.stats().budgetExceeded && m.tree().download().codes==initial.codes,"band budget rollback");
        request.setLeafBudget(0);
        m.updateDevice(pose,request);
        check(m.tree().hasZones() && m.tree().leafCount()>count && !request.stats().unmetBandLeaves,
              "lost zone labels or skipped band");
        for (const auto b:bands)
            check(!checkCube(m.tree(),pose.translation,.5,b,5),"underresolved physical shell");
        m.updateDevice(pose);
        check(m.tree().download().codes==initial.codes,"stale shell prevented coarsening");
    }
    // A request beyond the configured cap must remain visible in diagnostics.
    const DistanceBand3D deep{.1,.1,7};
    request.setBands({&deep,1});
    m.updateDevice({},request);
    check(request.stats().unmetBandLeaves>0,"depth limit lost band failure");
}

void bodies() {
    auto cfg=config();
    cfg.classifyZones=false;
    const std::array walls{cube(-.75,.25),cube(.75,.25)};
    IbmMotion3D m(cfg,walls,true);
    const DistanceBand3D only{0.,.39,5,0.,1};
    Refinement3D requests;
    requests.setBands({&only,1});
    m.updateDevice({},requests);
    check(!checkCube(m.tree(),{.75,0,0},.25,only,5),"body filter missed the selected body");
    check(checkCube(m.tree(),{-.75,0,0},.25,only,5)>0,"wrong body refined");
    check(!m.deviceMesh().hasRegions(),"band forced classification");
    const auto old=m.tree().download();
    std::array<VertexFrame3D,2> input{{{walls[0].positions},{walls[1].positions}}};
    m.updateVertices(input,requests);
    check(old.codes==m.tree().download().codes,"inconsistent posed vertex distance band");
}

void patches() {
    mesh::Geometry sheet;
    sheet.positions={{-.5,-.5,0},{.5,-.5,0},{-.5,.5,0}};
    sheet.triangles={{0,1,2}};
    auto cfg=config();
    cfg.classifyZones=false;
    AdaptiveMotion3D m(cfg,sheet);
    Refinement3D r;
    const DistanceBand3D side{0.,.25,5},both{.25,.25,5};
    r.setBands({&side,1});
    bool rejected=false;
    try { m.updateDevice({},r); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"open sheet accepted a solid sign");
    r.setBands({&both,1});
    m.updateDevice({},r);
    for (double z:{-.249,.249}) {
        auto i=m.tree().locateSeed({-.15,-.1,z});
        check(m.tree().download().levels[i]==5,"sheet did not refine both sides");
    }
    cfg.sizing=feature::SizeFieldOptions{20,4,2.,45};
    AdaptiveMotion3D sized(cfg,sheet);
    sized.updateDevice({},r);
    check(sized.deviceMesh().hasSizing() && !r.stats().unmetBandLeaves,"size constraints lost");
}

// Minimize squared distance to a box over the triangle's barycentric
// simplex. Nested convex scalar searches are independent of the device
// vertex/edge tests and the centre-distance filter.
template<class F>
double minimum(double end,F value) {
    double begin=0;
    for (int k=0;k<54;++k) {
        const auto left=(2*begin+end)/3,right=(begin+2*end)/3;
        if (value(left)<value(right)) end=right;
        else begin=left;
    }
    return value(.5*(begin+end));
}
void oblique() {
    std::mt19937 rng(6351);
    std::uniform_real_distribution<double> draw(-.91,.91);
    OcTreeData tree({{-1,-1,-1},{1,1,1}},{.34,.4,.5});
    const auto leaves=tree.download();
    const std::array bands{DistanceBand3D{.013,.013,2},DistanceBand3D{.131,.131,2},
                           DistanceBand3D{.237,.237,2},DistanceBand3D{.522,.522,2}};
    Refinement3D requests;
    requests.setBands(bands);
    for (int trial=0;trial<12;++trial) {
        mesh::Geometry shape;
        surface::TriangleD tri;
        for (auto& p:tri.v) {
            for (auto& x:p) x=draw(rng);
            shape.positions.push_back({p[0],p[1],p[2]});
        }
        shape.triangles={{0,1,2}};
        surface::SurfaceData surface(shape);
        requests.assess(tree.deviceView(),2,{surface.view()});
        std::array<unsigned,4> actual{},expected{};
        gpu::check(cudaMemcpy(actual.data(),requests.bandShortfalls().data(),sizeof(actual),
                              cudaMemcpyDeviceToHost),"oblique band counts");
        for (auto code:leaves.codes) {
            const auto box=cellBox(tree.grid(),code,1);
            const double d2=minimum(1.,[&](double u){
                return minimum(1.-u,[&](double v){
                    double d=0;
                    for (int k=0;k<3;++k) {
                        const double x=(1.-u-v)*tri.v[0][k]+u*tri.v[1][k]+v*tri.v[2][k];
                        const double gap=x-std::clamp(x,box.lo[k],box.hi[k]);
                        d+=gap*gap;
                    }
                    return d;
                });
            });
            for (unsigned j=0;j<bands.size();++j) expected[j]+=d2<=bands[j].inside*bands[j].inside;
        }
        check(actual==expected,"oblique box-to-triangle distance missed a band");
    }
}
}

int main() try {
    shells();
    bodies();
    patches();
    oblique();
    std::cout<<"distance bands, moving bodies, sheet sides and budget checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
