#include "AdaptiveMotion2D.hpp"
#include "SurfaceQueries2D.cuh"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <type_traits>

namespace {
using namespace mesh2d;

void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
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
void verify(const MotionGrid& cfg,const Body& input,const std::vector<Pose2D>& poses) {
    Grid grid(cfg,input), eager(cfg,input);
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
}
int main(int argc,char** argv) {
    try {
        if (argc!=2 && argc!=3) throw std::invalid_argument("expected pitch directory");
        std::filesystem::path dir=argv[1];
        auto wall=readGeometry((dir/"wall.xy").string());
        OversetInput body({(dir/"layers.xy").string()});
        std::ifstream file(dir/"poses.txt");
        std::vector<Pose2D> poses;
        double t,angle,x,y;
        while (file>>t>>angle>>x>>y) poses.push_back({{.25,0},angle*(std::numbers::pi/180),{x,y}});
        check(poses.size()>4,"trajectory missing");
        MotionGrid cfg{{{-1.5,-1.5},{2.5,1.5}}, {.25,.25}, {-1,1}, 6, {{-.15,-.34},{1.15,.34}},2};
        if (argc==3) cfg.level=std::stoi(argv[2]);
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
        std::cout<<"Device geometry, links and sparse downloads verified\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
