// Linux benchmark only. Link with --wrap=cudaMalloc,--wrap=cudaFree.
// Run one case per process so the allocation high-water mark is unambiguous.
#include "OversetMotion3D.hpp"
#include "VtuReader.hpp"
#ifndef TWIN_BASELINE
#include "../apps/VertexSequence.hpp"
#include "TwinTopology3D.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numbers>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <unordered_map>

namespace {
std::unordered_map<void*,std::size_t> allocations;
std::size_t live = 0, peak = 0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    const auto status = __real_cudaMalloc(p,n);
    if (status == cudaSuccess && n) {
        allocations.emplace(*p,n);
        live += n;
        peak = std::max(peak,live);
    }
    return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    const auto status = __real_cudaFree(p);
    if (status==cudaSuccess && p) {
        auto it=allocations.find(p);
        if (it!=allocations.end()) { live-=it->second; allocations.erase(it); }
    }
    return status;
}

namespace {
using Pose = octree::Pose3D;
using Frame = std::array<Pose,2>;

template<class T>
void dump(const T* p, std::size_t count) {
    if (!p || !count) return;
    std::vector<T> host(count);
    gpu::check(cudaMemcpy(host.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost),"verify frame");
    if (std::fwrite(host.data(),sizeof(T),count,stdout)!=count) throw std::runtime_error("frame output");
}

#ifndef TWIN_BASELINE
// The control uses the same posed coordinates and reference ordering as
// the original motion algorithm. A second run re-sorts in world space,
// where equal-radius witnesses can be resolved in a different order.
void auditTree(const octree::MotionGrid3D& grid, const octree::IbmMotion3D& motion,
               const feature::SizeField& full, unsigned frame) {
    const auto field=full.view();
    octree::AdaptiveLayout3D fresh;
    octree::OcTreeData base(grid.domain,grid.root,grid.periodic);
    fresh.fitField(base,field,grid.level,grid.layers);
    base.classifyZones(grid.seed);
    const auto a=motion.tree().download();
    const auto matches=[&](const auto& b) {
        return a.codes==b.codes && a.levels==b.levels && a.flags==b.flags && a.zones==b.zones;
    };
    if (!matches(base.download())) throw std::runtime_error("IBM base-grid mismatch at "+std::to_string(frame));

    std::vector<surface::TriangleD> triangles(field.bvh.triangleCount);
    gpu::check(cudaMemcpy(triangles.data(),field.bvh.triangles,triangles.size()*sizeof(triangles[0]),
                          cudaMemcpyDeviceToHost),"read posed triangles");
    mesh::Geometry merged;
    std::vector<unsigned> input(triangles.size()), inverse(triangles.size());
    if (field.tieOrder)
        gpu::check(cudaMemcpy(input.data(),field.tieOrder,input.size()*sizeof(unsigned),
            cudaMemcpyDeviceToHost),"read original triangle ids");
    else std::iota(input.begin(),input.end(),0u);
    merged.triangles.resize(triangles.size());
    for (unsigned j=0;j<triangles.size();++j) {
        const auto k=unsigned(merged.positions.size());
        for (const auto& v:triangles[j].v) merged.positions.push_back({v[0],v[1],v[2]});
        merged.triangles.at(input[j])={k,k+1,k+2};
        inverse[input[j]]=j;
    }
    surface::SurfaceData geometry;
    geometry.build(merged,{},false);
    const feature::SizeField sorted(geometry,field.hMin,field.hMax,*grid.sizing);
    auto ids=geometry.sortedTriangleIds().download();
    for (auto& id:ids) id=inverse.at(id);
    const auto original=full.medialBalls().download(), reordered=sorted.medialBalls().download();
    std::size_t witnesses=0;
    double radius=0, chord=0;
    for (unsigned j=0;j<reordered.size();++j) {
        const auto& x=original[2*ids[j/2]+j%2];
        const auto& y=reordered[j];
        if ((x.contact<0)!=(y.contact<0)) throw std::runtime_error("re-sorted contact validity");
        if (x.contact<0) continue;
        witnesses+=unsigned(x.contact)!=ids[y.contact];
        radius=std::max(radius,std::abs(x.radius-y.radius));
        chord=std::max(chord,std::abs(x.contactDistance-y.contactDistance));
    }
    octree::OcTreeData rebuilt(grid.domain,grid.root,grid.periodic);
    do {
        rebuilt.refineToSizeField(geometry,sorted,grid.level);
    } while (rebuilt.refineCutLayers(geometry,grid.layers).splitCount);
    rebuilt.classifyZones(grid.seed);
    const bool same=matches(rebuilt.download());
    if (grid.sizing->stableContacts && (!same || witnesses || radius>1e-10 || chord>1e-10))
        throw std::runtime_error("stable contact order mismatch at "+std::to_string(frame));
    std::cout<<','<<a.codes.size()<<','<<rebuilt.leafCount()<<','<<same
             <<','<<witnesses<<','<<radius<<','<<chord;
}
#endif

void run(const std::filesystem::path& dir, bool ibm, bool adaptive, int level, int sized, int repeats,
         bool flex, bool topologyOnly, bool periodic, bool indices, bool nearSeam, bool tracked) {
    std::ifstream input(dir/"poses.txt");
    double time;
    std::vector<Frame> poses;
    std::vector<double> times;
    while (input>>time) {
        times.push_back(time);
        Frame frame;
        for (auto& p:frame) {
            auto& a=p.axis; auto& b=p.pivot; auto& t=p.translation;
            if (!(input>>b.x>>b.y>>b.z>>a.x>>a.y>>a.z>>p.radians>>t.x>>t.y>>t.z))
                throw std::runtime_error("bad twin poses");
            p.radians*=std::numbers::pi/180;
            if (nearSeam) t.z+=ibm ? .59 : .44;
        }
        poses.push_back(frame);
    }
    if (poses.size()!=65 || !input.eof()) throw std::runtime_error("expected 65 twin frames");
    mesh::Geometry wall;
    overset::Block block;
    if (ibm) wall=mesh::readVtu((dir/"ibm/wing.vtu").string()).geometry;
    else {
        block.wall=mesh::readVtu((dir/"overset/wall.vtu").string());
        block.volume=overset::readVolume(dir/"overset/volume.vtu");
        block.top=mesh::readVtu((dir/"overset/top.vtu").string());
    }
    using Pair=std::array<std::vector<mesh::Vec3d>,2>;
    std::vector<Pair> points;
#ifndef TWIN_BASELINE
    if (flex) {
        const auto* reference=ibm ? &wall : &block.wall.geometry;
        const std::array walls{reference,reference};
        motion_io::VertexSequence path(dir/(ibm?"ibm":"overset")/"deform.txt",walls);
        if (path.times()!=times) throw std::invalid_argument("mismatched flexible wing times");
        points.resize(poses.size());
        for (unsigned i=0;i<poses.size();++i) for (unsigned b=0;b<2;++b)
            points[i][b]=path.read(i,b,ibm?wall:block.wall.geometry);
    }
#endif
    octree::Domain envelope{{2,1,1},{-1,-1,-1}};
    for (int j=0;j<2;++j) {
        std::vector<Pose> track;
        for (auto& f:poses) track.push_back(f[j]);
        const auto [a,b]=octree::motionEnvelope(ibm?wall:block.top.geometry,track);
        auto& l=envelope.min; auto& h=envelope.max;
        l={std::min(l.x,a.x),std::min(l.y,a.y),std::min(l.z,a.z)};
        h={std::max(h.x,b.x),std::max(h.y,b.y),std::max(h.z,b.z)};
        for (unsigned i=0;i<points.size();++i) {
            mesh::Geometry g;
            g.positions=points[i][j];
            const auto [low,high]=octree::motionEnvelope(g,{track[i]});
            l={std::min(l.x,low.x),std::min(l.y,low.y),std::min(l.z,low.z)};
            h={std::max(h.x,high.x),std::max(h.y,high.y),std::max(h.z,high.z)};
        }
    }
    octree::MotionGrid3D grid{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{-.9,-.9,-.9},
                              octree::Level(level),envelope,2};
    if (sized) grid.sizing=feature::SizeFieldOptions{20,4,1.5,45};
#ifndef TWIN_BASELINE
    if (sized==2) grid.sizing->stableContacts=true;
    grid.classifyZones=!topologyOnly;
    grid.trackLeafMap=tracked;
    if (periodic) grid.periodic=octree::PeriodicAxes::All;
    twin::Topology topology;
#else
    (void)topologyOnly;
    (void)periodic;
#endif
    std::unique_ptr<octree::IbmMotion3D> im;
    std::unique_ptr<overset::Motion3D> ov;
    if (ibm) im=std::make_unique<octree::IbmMotion3D>(grid,std::array{wall,wall},adaptive);
    else ov=std::make_unique<overset::Motion3D>(grid,std::vector{block,block},adaptive);
    if (repeats>0) {
        std::cout<<"repeat,frame,ms,leaves,active,links,live_bytes,peak_bytes,partition_leaves,iterations,residual,background_receivers,interior_faces";
        if (indices) std::cout<<",map_ms,pair_ms,pairs,total_ms";
        if (!ibm) std::cout<<",reused_samples,total_samples,replayed_faces";
        std::cout<<'\n';
    }
    if (repeats==-2) std::cout<<"frame,leaves,pairs,hanging,same,refined,coarsened\n";
    if (repeats==-1) {
        if (sized) std::cout<<"frame,rays,reused_self,previous_bounds,searched,max_gap_delta,max_curvature_delta";
        else std::cout<<"frame,links,reused_samples,total_samples";
        if (ibm && adaptive) std::cout<<",leaves,resorted_leaves,resorted_equal,changed_witnesses,radius_delta,chord_delta";
        std::cout<<'\n';
    }
    for (int r=0; r<=std::max(0,repeats); ++r) {
        for (unsigned i=0;i<poses.size();++i) {
            const auto start=std::chrono::steady_clock::now();
            overset::MotionView v{};
#ifndef TWIN_BASELINE
            if (flex) {
                const std::array<octree::VertexFrame3D,2> frames{{
                    {points[i][0],poses[i][0]}, {points[i][1],poses[i][1]}}};
                if (ibm) v.tree=im->updateVertices(frames);
                else v=ov->updateVertices(frames);
            } else
#endif
            if (ibm) v.tree=im->updateBodies(poses[i]);
            else v=ov->updateBodies(poses[i]);
            gpu::check(cudaDeviceSynchronize(),"synchronize twin frame");
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            const auto& t=v.tree;
#ifndef TWIN_BASELINE
            if (indices) {
                const auto map=tracked ? (ibm ? im->leafMap() : ov->leafMap()) : mesh3d::LeafMapView3D{};
                topology.update(t,adaptive,tracked,map);
            }
            if (repeats==-2) {
                topology.audit(i,t);
                continue;
            }
#endif
            if (repeats<0) {
#ifndef TWIN_BASELINE
                if (!ibm) {
                    const auto actual=ov->downloadConnections();
                    const auto expected=overset::connectivity(ov->tree(),ov->downloadBackground(),ov->downloadBlocks());
                    if (actual.size()!=expected.size()) throw std::runtime_error("twin link count");
                    for (std::size_t k=0;k<actual.size();++k)
                        if (actual[k].receiver.cell!=expected[k].receiver.cell ||
                            actual[k].receiver.side!=expected[k].receiver.side || actual[k].donor!=expected[k].donor)
                            throw std::runtime_error("twin donor mismatch");
                    if (!sized) {
                        std::cout<<i<<','<<v.linkCount<<','<<v.reusedSamples<<','<<v.totalSamples<<'\n';
                        continue;
                    }
                }
                // Separate from timing and memory runs. Keep the exact same
                // posed coordinates and ordering, but recompute all contacts.
                const auto view=ibm ? im->sizeField() : ov->sizeField();
                const auto stats=ibm ? im->contactStats() : ov->contactStats();
                const feature::SizeField full(view.bvh,view.hMin,view.hMax,*grid.sizing,view.tieOrder);
                const auto cold=full.view();
                const auto compare=[](const double* a,const double* b,std::size_t n) {
                    std::vector<double> x(n), y(n);
                    gpu::check(cudaMemcpy(x.data(),a,n*sizeof(double),cudaMemcpyDeviceToHost),"read cached sizes");
                    gpu::check(cudaMemcpy(y.data(),b,n*sizeof(double),cudaMemcpyDeviceToHost),"read reference sizes");
                    double error=0;
                    for (std::size_t j=0;j<n;++j) {
                        if (!std::isfinite(x[j]) || !std::isfinite(y[j])) throw std::runtime_error("nonfinite size");
                        error=std::max(error,std::abs(x[j]-y[j]));
                    }
                    return error;
                };
                const auto n=view.bvh.triangleCount;
                const double gap=compare(view.gapH,cold.gapH,n);
                const double curve=compare(view.curvatureH,cold.curvatureH,3ull*n);
                std::cout<<i<<','<<stats.rays<<','<<stats.reusedSelf<<','<<stats.previousBounds<<','
                         <<stats.searched<<','<<std::setprecision(17)<<gap<<','<<curve;
                if (gap>1e-10 || curve>1e-10) throw std::runtime_error("twin field mismatch");
                if (ibm && adaptive) auditTree(grid,*im,full,i);
                std::cout<<'\n';
#endif
            } else if (!repeats) {
                std::uint64_t info[]={t.count,v.backgroundCount,v.linkCount};
                std::fwrite(info,sizeof(info),1,stdout);
                dump(t.codes,t.count);
                dump(t.levels,t.count);
                dump(t.flags,t.count);
                dump(t.zones,t.count);
                dump(v.active,v.backgroundCount);
                dump(v.topBlock,v.backgroundCount);
                dump(v.links,v.linkCount);
            } else if (r) {
                std::size_t partition=t.count;
                unsigned iterations=0;
                unsigned receivers=0,interior=0;
                double residual=0;
#ifndef TWIN_BASELINE
                partition=ibm ? im->partitionLeafCount() : v.partitionLeaves;
                iterations=v.displacementIterations;
                residual=v.displacementResidual;
                receivers=v.backgroundReceivers;
                interior=v.interiorFaces;
#endif
                std::cout<<r<<','<<i<<','<<ms<<','<<t.count<<','<<(ibm?t.count:v.backgroundCount+v.nearCount)
                         <<','<<v.linkCount<<','<<live<<','<<peak<<','<<partition<<','<<iterations<<','<<residual
                         <<','<<receivers<<','<<interior;
#ifndef TWIN_BASELINE
                if (indices) std::cout<<','<<topology.mapMs<<','<<topology.pairMs<<','
                    <<topology.table.pairs().size()<<','<<ms+topology.mapMs+topology.pairMs;
                if (!ibm) std::cout<<','<<v.reusedSamples<<','<<v.totalSamples<<','<<v.replayedFaces;
#endif
                std::cout<<'\n';
            }
        }
    }
}
}
int main(int argc,char** argv) {
    try {
        if (argc<7) throw std::invalid_argument("twin DIR ibm|overset fixed|adaptive LEVEL SIZED REPEATS|--audit|--check-topology [--flex] [--topology-only] [--periodic] [--indices] [--track-map] [--near-seam]");
        bool flex=false, topologyOnly=false, periodic=false, indices=false, nearSeam=false, tracked=false;
        for (int i=7;i<argc;++i) {
            const std::string flag=argv[i];
            if (flag=="--flex" && !flex) flex=true;
            else if (flag=="--topology-only" && !topologyOnly) topologyOnly=true;
            else if (flag=="--periodic" && !periodic) periodic=true;
            else if (flag=="--indices" && !indices) indices=true;
            else if (flag=="--track-map" && !tracked) tracked=true;
            else if (flag=="--near-seam" && !nearSeam) nearSeam=true;
            else throw std::invalid_argument("unknown or repeated option");
        }
        const bool audit=std::string(argv[6])=="--audit";
        const bool check=std::string(argv[6])=="--check-topology";
        indices|=check || tracked;
        const auto level=std::stoi(argv[4]), repeats=audit ? -1 : check ? -2 : std::stoi(argv[6]);
#ifdef TWIN_BASELINE
        if (audit || flex || topologyOnly || periodic || indices || std::stoi(argv[5])==2) throw std::invalid_argument("requires incremental build");
#endif
        const std::string kind=argv[2], mode=argv[3];
        if ((kind!="ibm" && kind!="overset") || (mode!="fixed" && mode!="adaptive") ||
            level<1 || level>22 || std::stoi(argv[5])<0 || std::stoi(argv[5])>2 ||
            (audit ? kind=="ibm" && !std::stoi(argv[5]) : (!check && repeats<0)) || (topologyOnly && (kind!="ibm" || audit)) ||
            (indices && audit))
            throw std::invalid_argument("invalid benchmark parameters");
        run(argv[1],kind=="ibm",mode=="adaptive",level,std::stoi(argv[5]),repeats,flex,topologyOnly,
            periodic,indices,nearSeam,tracked);
        if (!allocations.empty() || !peak) throw std::runtime_error("unexpected device allocation accounting");
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
