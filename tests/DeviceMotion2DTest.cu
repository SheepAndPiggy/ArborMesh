#include "AdaptiveMotion2D.hpp"
#include "SurfaceQueries2D.cuh"
#include "../src/2D/MotionSizing.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string_view>
#include <type_traits>

namespace {
using namespace mesh2d;

void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Materialize coefficients in a separate launch, as in an actual pose.
using Metric=motion::Sizing::Metric;
__global__ void prepare(const Segment* parts,unsigned n,Metric* metrics) {
    const auto i=threadIdx.x;
    if (i<n) metrics[i]=Metric::make(parts[i],.5);
}
__global__ void compareMetrics(const Segment* parts,const Metric* metrics,unsigned* errors) {
    const unsigned i=blockIdx.x;
    const auto s=parts[i];
    const Vec2 d=s.b-s.a;
    const auto p=s.a+d*((int(threadIdx.x%16)-3)*.125)+Vec2{-d.y,d.x}*((int(threadIdx.x/16)-8)*.25);
    const double direct=segmentEnvelope(s,p,.5);
    if (metrics[i].value(p,.5)!=direct) atomicAdd(errors,1u);
}
void checkMetrics() {
    std::vector<Segment> parts;
    for (Vec2 d:{Vec2{1,0},Vec2{0,-1},Vec2{.3,.4},Vec2{-.3,-.4},Vec2{.17,-.81}})
        for (double slope:{-.5,-.375,0.,.375,.5}) {
            const auto h=1.+length(d)*slope;
            for (double end:{std::nextafter(h,0.),h,std::nextafter(h,2.)})
                parts.push_back({{},d,1.,end,{},{}});
        }
    gpu::DeviceArray<Segment> segments;
    segments.upload(parts);
    gpu::DeviceArray<Metric> metrics(parts.size());
    gpu::DeviceArray<unsigned> errors(1);
    errors.fillBytes(0);
    prepare<<<1,128>>>(segments.data(),parts.size(),metrics.data());
    compareMetrics<<<parts.size(),256>>>(segments.data(),metrics.data(),errors.data());
    gpu::check(cudaGetLastError(),"compare motion metrics");
    check(errors.download()[0]==0,"cached segment size differs from direct evaluation");
}

__global__ void checkSamples(SizeFieldView field,motion::Sizing::Samples samples,unsigned* counts) {
    const unsigned x=threadIdx.x,y=blockIdx.x;
    const Vec2 point{(int(x)-32)/64.,(int(y)-64)/64.};
    const auto direct=fieldAt(field,point);
    constexpr double factor=1+8*DBL_EPSILON;
    for (int k=0;k<10;++k) {
        const auto edge=k<7 ? ldexp(field.hMax,-k) :
            fmin(field.hMax,direct*factor*(1+(k-8)*DBL_EPSILON));
        double h;
        if (!samples.decide(point,field.gradient,edge,h)) {
            atomicAdd(counts+2,1u);
            continue;
        }
        h=fmin(field.hMax,h);
        const bool split=edge>direct*factor;
        // An optimistic margin could be wrong several updates later,
        // even with the correct split at the current pose.
        if (split!=(edge>h*factor) || (split ? h<direct : h>direct)) atomicAdd(counts+3,1u);
        atomicAdd(counts+unsigned(split),1u);
    }
}

void sampleDecisions(const Geometry& wall) {
    MotionGrid cfg{{{-4,-4},{4,4}},{.25,.25},{-3,3},8,{{-2,-2},{2,2}},2};
    quadtree::QuadTreeData roots(cfg.domain,cfg.root);
    cfg.sizing=SizeFieldOptions{};
    const Pose2D poses[]={{{0,0},0,{}},{{.25,0},.36,{-.03,.12}},
                          {{-.65,.15},-.87,{.13,-.11}},{{1.1,.25},.22,{.02,.16}}};
    for (double growth:{1.1,1.5,2.5}) {
        cfg.sizing->gradation=growth;
        motion::Sizing s(cfg,roots.deviceView(),wall);
        gpu::DeviceArray<unsigned> counts(4);
        counts.fillBytes(0);
        for (auto pose:poses) {
            s.update(pose);
            s.begin(pose);
            checkSamples<<<128,128>>>(s.view,s.samples,counts.data());
            gpu::check(cudaGetLastError(),"test moving size bounds");
        }
        const auto c=counts.download();
        check(c[0] && c[1] && c[2] && !c[3],"invalid or untested reference bounds");
        std::cout<<"growth="<<growth<<" keep="<<c[0]<<" split="<<c[1]<<" exact="<<c[2]<<'\n';
    }
}

// Exercise the public view in a consumer kernel, before any host snapshot.
__global__ void probe(DeviceMesh2D v,DeviceQuad2D* geometry,unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<v.cellCount() && v.hasSizing()) {
        const auto q=v.quad(i);
        const auto h=fieldAt(v.sizing,q[0]*.5+q[2]*.5);
        if (!(h>=v.sizing.hMin*(1.-1.e-13) && h<=v.sizing.hMax)) atomicOr(errors,128u);
    }
    if (i<v.leaves.count) {
        const unsigned cell=v.cellId(i);
        if (cell!=UINT32_MAX && (cell>=v.backgroundCount || v.leafId(cell)!=i)) atomicOr(errors,1u);
        if (cell==UINT32_MAX && v.zones[i]!=mesh::GEOM_ZONE) atomicOr(errors,2u);
        for (unsigned f=0;f<4;++f) for (unsigned half=0;half<2;++half) {
            const auto j=v.neighbor(i,f,half);
            if (j>=v.leaves.count || abs(int(v.leaves.levels[j])-int(v.leaves.levels[i]))>1)
                atomicOr(errors,4u);
            else if (i!=j && v.neighbor(j,f^1)!=i && v.neighbor(j,f^1,true)!=i) atomicOr(errors,8u);
        }
    }
    if (i<v.cellCount()) {
        geometry[i]=v.quad(i);
        if (i>=v.backgroundCount) {
            const unsigned local=i-v.backgroundCount;
            const auto& q=v.nearCells[local];
            for (unsigned side=0;side<4;++side) {
                const auto j=q.adjacent[side];
                if (j==UINT32_MAX) continue;
                if (j>=v.nearCount || v.nearCells[j].adjacent[side^2]!=local ||
                    v.nodeKey(i,side)!=v.nodeKey(v.backgroundCount+j,(side+3)%4)) atomicOr(errors,16u);
            }
        }
    }
    if (i<v.linkCount) {
        const auto l=v.links[i];
        if (l.receiver>=v.cellCount() || l.donor>=v.cellCount() || l.edge>=4 ||
            v.masked(l.receiver) || v.masked(l.donor) ||
            l.block!=v.blockId(l.receiver) || l.block!=v.blockId(l.donor)) {
            atomicOr(errors,32u);
            return;
        }
        const auto a=v.quad(l.receiver), b=v.quad(l.donor);
        double sum=0;
        Vec2 p{};
        for (unsigned j=0;j<4;++j) {
            p=p+b[j]*l.weight(j);
            sum+=l.weight(j);
        }
        const auto mid=a[l.edge]+(a[l.edge+1]-a[l.edge])*(.5*(l.begin+l.end));
        if (!(fabs(sum-1)<1e-12 && length(mid-p)<1e-10)) atomicOr(errors,64u);
    }
}

template<class T> std::vector<T> copy(const T* ptr,std::size_t n) {
    std::vector<T> values(n);
    if (n) gpu::check(cudaMemcpy(values.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost),"test copy");
    return values;
}

template<class Grid,class Body>
void verify(const MotionGrid& cfg,const Body& input,const std::vector<Pose2D>& poses,bool cropped=false) {
    auto full=cfg;
    if (cropped) full.envelope.hi.x=cfg.domain.max.x-.01;
    Grid grid(cfg,input), eager(full,input);
    gpu::DeviceArray<unsigned> errors(1);
    gpu::DeviceArray<DeviceQuad2D> geometry;
    auto invalid=[&] {
        try { grid.download(); } catch (const std::logic_error&) { return; }
        throw std::runtime_error("stale frame available");
    };
    invalid();
    for (std::size_t i=0;i<poses.size();++i) {
        const auto& ref=eager.update(poses[i]);
        const auto v=grid.updateDevice(poses[i]);
        check(v.hasSizing()==bool(cfg.sizing),"unexpected motion size field");
        if constexpr (std::is_same_v<Grid,AdaptiveMotion2D>) {
            if (cropped && !v.unchanged) {
                const auto roots=v.leaves.grid.rootCount[0]*v.leaves.grid.rootCount[1];
                check(grid.sizeWork().roots && grid.sizeWork().roots<roots && eager.sizeWork().roots==roots,
                      "expected local and complete size fronts");
                check(copy(v.neighbors,4ull*v.leaves.count)==copy(eager.deviceView().neighbors,4ull*v.leaves.count),
                      "window changed a face neighbor");
            }
        }
        if (cfg.sizing && i<=2) check(v.unchanged==(i!=0),"held frame not reused");
        check(v.cellCount()==ref.mesh.quads.size() && v.linkCount==ref.links.size(),"device counts");
        check(grid.deviceView().leaves.codes==v.leaves.codes,"view changed");
        geometry.resizeDiscard(v.cellCount());
        errors.fillBytes(0);
        const auto count=std::max({v.cellCount(),v.leaves.count,v.linkCount});
        probe<<<(count+127)/128,128>>>(v,geometry.data(),errors.data());
        gpu::check(cudaGetLastError(),"consumer");
        check(errors.download()[0]==0,"consumer kernel");
        const auto& layout=eager.layout();
        check(copy(v.leaves.codes,v.leaves.count)==layout.codes &&
              copy(v.leaves.levels,v.leaves.count)==layout.levels &&
              copy(v.leaves.flags,v.leaves.count)==layout.flags &&
              copy(v.zones,v.leaves.count)==layout.zones,"device layout mismatch");
        const auto previous=copy(v.previous,v.leaves.count);
        if constexpr (std::is_same_v<Grid,AdaptiveMotion2D>)
            check(previous==eager.previousIds(),"previous leaf mapping");
        else for (unsigned j=0;j<previous.size();++j)
            check(previous[j]==(i ? j : UINT32_MAX),"fixed leaf mapping");
        const auto quads=geometry.download();
        for (unsigned k=0;k<v.cellCount();++k) for (unsigned c=0;c<4;++c)
            check(length(quads[k][c]-ref.mesh.points[ref.mesh.quads[k][c]])<1e-12,"device coordinates");
        const auto near=copy(v.nearCells,v.nearCount);
        for (unsigned k=0;k<near.size();++k) {
            check(near[k].block==ref.mesh.blockId[v.backgroundCount+k] && near[k].layer>0 &&
                  bool(near[k].wall)==(near[k].layer==1),"near-wall metadata");
        }
        const auto links=copy(v.links,v.linkCount);
        for (unsigned j=0;j<v.linkCount;++j) {
            const auto& a=links[j];
            const auto& b=ref.links[j];
            check(a.receiver==b.receiver && a.edge==b.edge && a.donor==b.donor &&
                  a.begin==b.begin && a.end==b.end,"device donor mismatch");
            for (int k=0;k<4;++k) check(std::abs(a.weight(k)-b.weights[k])<1e-12,"device weight mismatch");
        }
        if (i%4!=2 && i+1!=poses.size()) continue;
        const auto& snap=grid.download();
        check(snap.mesh.targetSize==ref.mesh.targetSize,"motion size snapshot");
        check(&snap==&grid.download() && snap.mesh.quads==ref.mesh.quads && snap.mesh.zones==ref.mesh.zones &&
              snap.mesh.oversetState==ref.mesh.oversetState && snap.mesh.blockId==ref.mesh.blockId &&
              snap.links.size()==ref.links.size(),"sparse snapshot");
        if constexpr (std::is_same_v<Grid,AdaptiveMotion2D>) {
            check(grid.previousIds()==previous && grid.stats().splits==eager.stats().splits &&
                  grid.stats().merges==eager.stats().merges,"sparse topology stats");
        } else {
            check(grid.changedCells()==eager.changedCells() && grid.exposedCells()==eager.exposedCells(),
                  "sparse zone changes");
        }
    }
    bool rejected=false;
    try { grid.updateDevice({{},0,{20,0}}); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"invalid pose accepted");
    invalid();
    check(grid.update(poses.front()).mesh.quads==eager.update(poses.front()).mesh.quads,"failed recovery");
}

__global__ void compareComplete(DeviceMesh2D a,DeviceMesh2D b,unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto n=a.leaves.count;
    if (i<n) {
        if (a.leaves.codes[i]!=b.leaves.codes[i] || a.leaves.levels[i]!=b.leaves.levels[i] ||
            a.leaves.flags[i]!=b.leaves.flags[i] || a.zones[i]!=b.zones[i] ||
            a.previous[i]!=b.previous[i]) atomicOr(errors,1u);
        for (unsigned d=0;d<4;++d) {
            const auto j=std::size_t(d)*n+i;
            if (a.neighbors[j]!=b.neighbors[j]) atomicOr(errors,2u);
        }
        if (a.cellId(i)!=b.cellId(i) || (a.owners && a.owners[i]!=b.owners[i])) atomicOr(errors,4u);
    }
    if (i<a.backgroundCount && a.leafId(i)!=b.leafId(i)) atomicOr(errors,8u);
    if (i<a.linkCount) {
        const auto x=a.links[i],y=b.links[i];
        if (x.receiver!=y.receiver || x.donor!=y.donor || x.block!=y.block || x.edge!=y.edge ||
            x.begin!=y.begin || x.end!=y.end || x.u!=y.u || x.v!=y.v) atomicOr(errors,16u);
    }
}

// Opt-in capacity test. Both meshes stay on one device. Expanding the
// control envelope to the boundary selects full refinement at every step.
template<class Body>
void compareScale(MotionGrid cfg,const Body& input,const std::vector<Pose2D>& poses,unsigned side) {
    if (side<64 || side>65535 || side%2) throw std::invalid_argument("invalid size comparison grid");
    const double half=.125*side;
    cfg.domain={{.5-half,-half},{.5+half,half}};
    cfg.periodic=quadtree::PeriodicAxes::All;
    cfg.sizing=SizeFieldOptions{};
    AdaptiveMotion2D local(cfg,input);
    cfg.envelope.hi.x=cfg.domain.max.x-.01;
    AdaptiveMotion2D full(cfg,input);
    gpu::DeviceArray<unsigned> errors(1);
    const std::size_t samples[]={0,1,poses.size()/4,3*poses.size()/4,0};
    for (auto k:samples) {
        const auto& pose=poses[k];
        const auto a=local.updateDevice(pose),b=full.updateDevice(pose);
        check(a.leaves.count==b.leaves.count && a.backgroundCount==b.backgroundCount &&
              a.nearCount==b.nearCount && a.linkCount==b.linkCount,"large layout counts differ");
        check(a.unchanged==b.unchanged && (a.unchanged ||
              (local.sizeWork().roots<side*side && full.sizeWork().roots==side*side)),"expected two sizing paths");
        errors.fillBytes(0);
        const auto n=std::max(a.leaves.count,a.linkCount);
        compareComplete<<<(n-1)/256+1,256>>>(a,b,errors.data());
        gpu::check(cudaGetLastError(),"compare full and local moving grids");
        const auto bits=errors.download()[0];
        if (bits) throw std::runtime_error("moving grids differ, mask "+std::to_string(bits));
        std::cout<<"step="<<k<<" leaves="<<a.leaves.count<<" links="<<a.linkCount<<" matched\n";
    }
}

void enclosedSeed() {
    const Geometry rings{{{{-.7,-.6},{.7,-.6},{.7,.6},{-.7,.6}},
                          {{-.3,-.3},{-.3,.3},{.3,.3},{.3,-.3}}}};
    MotionGrid cfg{{{-8.125,-6.25},{7.875,7.25}},{.25,.125},{0,0},5,{{-1,-1},{1,1}},2};
    cfg.sizing=SizeFieldOptions{};
    cfg.sizing->gradation=1.5;
    for (unsigned axes=0;axes<4;++axes) {
        cfg.periodic=quadtree::PeriodicAxes(axes);
        AdaptiveMotion2D local(cfg,rings);
        auto full=cfg;
        full.envelope.hi.x=cfg.domain.max.x-.01;
        AdaptiveMotion2D reference(full,rings);
        for (double angle:{0.,.21,-.13}) {
            const Pose2D pose{{0,0},angle,{.02,-.04}};
            const auto a=local.updateDevice(pose),b=reference.updateDevice(pose);
            const auto zones=copy(a.zones,a.leaves.count);
            check(local.sizeWork().roots<reference.sizeWork().roots && zones.front()==mesh::GEOM_ZONE &&
                  zones==copy(b.zones,b.leaves.count) &&
                  copy(a.neighbors,4ull*a.leaves.count)==copy(b.neighbors,4ull*b.leaves.count) &&
                  copy(a.previous,a.leaves.count)==copy(b.previous,b.leaves.count),
                  "enclosed seed or periodic exterior mismatch");
        }
    }
}

void sizingFallback() {
    // The diagonal strip fits when posed, but its conservative rotated
    // BVH box reaches far beyond the narrow physical envelope.
    Geometry strip{{{{-3,-3.1},{3,2.9},{3,3.1},{-3,-2.9}}}};
    MotionGrid cfg{{{-10,-10},{10,10}},{.25,.25},{-8,8},5,{{-4.5,-.5},{4.5,.5}},2};
    cfg.sizing=SizeFieldOptions{};
    cfg.sizing->gradation=1.5;
    AdaptiveMotion2D local(cfg,strip);
    cfg.envelope.hi.x=9.9;
    AdaptiveMotion2D full(cfg,strip);
    for (double dy:{0.,.125,0.}) {
        const Pose2D pose{{0,0},-std::numbers::pi/4,{0,dy}};
        local.update(pose);
        full.update(pose);
        check(local.sizeWork().roots==6400 && local.layout().codes==full.layout().codes &&
              local.layout().levels==full.layout().levels && local.layout().flags==full.layout().flags &&
              local.layout().zones==full.layout().zones && local.previousIds()==full.previousIds(),
              "failed to restore the complete sizing grid");
    }
    // Enter the dense fallback only after publishing a window. In particular,
    // the first full step must read the compact history from before the turn.
    cfg.domain={{-32,-32},{32,32}};
    cfg.envelope={{-4.5,-3.2},{4.5,3.2}};
    AdaptiveMotion2D moving(cfg,strip);
    cfg.envelope.hi.x=31.9;
    AdaptiveMotion2D control(cfg,strip);
    unsigned step=0;
    for (double angle:{0.,0.,-.01,-std::numbers::pi/4,0.}) {
        const Pose2D pose{{0,0},angle,{}};
        const auto a=moving.updateDevice(pose),b=control.updateDevice(pose);
        check(a.leaves.count==b.leaves.count && a.unchanged==(step==1) &&
              (a.unchanged || (moving.sizeWork().roots<65536)==(step<3)) &&
              copy(a.previous,a.leaves.count)==copy(b.previous,b.leaves.count) &&
              copy(a.leaves.codes,a.leaves.count)==copy(b.leaves.codes,b.leaves.count) &&
              copy(a.leaves.levels,a.leaves.count)==copy(b.leaves.levels,b.leaves.count),
              "incorrect leaf keys or previous IDs on guarded window fallback");
        ++step;
    }
}
}
int main(int argc,char** argv) {
    try {
        const bool scale=argc==5 && std::string_view(argv[3])=="--scale";
        if (argc!=2 && argc!=3 && !scale) throw std::invalid_argument("expected pitch directory [level [--scale N]]");
        std::filesystem::path dir=argv[1];
        auto wall=readGeometry((dir/"wall.xy").string());
        OversetInput body({(dir/"layers.xy").string()});
        std::ifstream file(dir/"poses.txt");
        std::vector<Pose2D> poses;
        double t,angle,x,y;
        while (file>>t>>angle>>x>>y) poses.push_back({{.25,0},angle*(std::numbers::pi/180),{x,y}});
        check(poses.size()>4,"trajectory missing");
        MotionGrid cfg{{{-1.5,-1.5},{2.5,1.5}}, {.25,.25}, {-1,1}, 6, {{-.15,-.34},{1.15,.34}},2};
        if (argc>=3) cfg.level=std::stoi(argv[2]);
        if (scale) {
            const unsigned side=std::stoi(argv[4]);
            compareScale(cfg,wall,poses,side);
            compareScale(cfg,body,poses,side);
            return 0;
        }
        verify<AdaptiveMotion2D>(cfg,wall,poses);
        verify<AdaptiveMotion2D>(cfg,body,poses);
        verify<FixedMotion2D>(cfg,wall,poses);
        verify<FixedMotion2D>(cfg,body,poses);
        // Just outside each contour, but in a finest cell touching it.
        cfg.seed={1.000001,0};
        bool rejected=false;
        try { AdaptiveMotion2D(cfg,wall).updateDevice({}); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"adaptive CUT seed accepted");
        cfg.seed={1.100001,0};
        rejected=false;
        try { AdaptiveMotion2D(cfg,body).updateDevice({}); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"adaptive Top seed accepted");
        cfg.seed={-1,1};
        cfg.sizing=SizeFieldOptions{};
        poses.insert(poses.begin()+1,2,poses.front());
        verify<AdaptiveMotion2D>(cfg,wall,poses);
        verify<AdaptiveMotion2D>(cfg,body,poses);
        verify<FixedMotion2D>(cfg,wall,poses);
        verify<FixedMotion2D>(cfg,body,poses);
        // Unequal root lengths, non-power-of-two counts, periodic faces
        // and a real seed outside the moving window.
        cfg.domain={{-6.375,-4.75},{8.875,6.375}};
        cfg.root={.25,.125};
        cfg.seed={-6.,-4.};
        cfg.periodic=quadtree::PeriodicAxes::All;
        cfg.layers=3;
        poses.resize(6);
        verify<AdaptiveMotion2D>(cfg,wall,poses,true);
        verify<AdaptiveMotion2D>(cfg,body,poses,true);
        sizingFallback();
        enclosedSeed();
        checkMetrics();
        sampleDecisions(wall);
        std::cout<<"Device geometry, links and sparse downloads verified\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
