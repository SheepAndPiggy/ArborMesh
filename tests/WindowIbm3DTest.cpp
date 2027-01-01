// Opt-in GPU test. The independent complete tree and its face table are
// intentionally outside the timing driver and have their own memory cost.
#include "WindowIbm3D.hpp"
#include "OctreeNeighbors.cuh"
#include "FacePatches3D.hpp"
#include "SurfaceMesh.hpp"
#include "../apps/PoseSequence3D.hpp"
#include "../apps/VertexSequence.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

namespace {
using namespace octree;
void check(bool ok,const char* reason) {if (!ok) throw std::runtime_error(reason);}
template<class T>
std::vector<T> read(const T* p,unsigned n) {
    std::vector<T> out(n);
    if (n) gpu::check(cudaMemcpy(out.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"read window data");
    return out;
}

struct Rank {
    std::vector<unsigned> global;
    std::vector<InterfaceFace3D> faces;
    std::vector<HaloLeaf3D> ghosts;
    std::vector<WindowFace3D> links[2];
};

struct Root {
    unsigned region;
    RootRange3D range;
};
using SpanMap=std::map<MortonCode,Root>;

void checkReport(const WindowChanges3D& report,const GridGeometry& grid,const mesh::Geometry& oldWall,
                 const mesh::Geometry& newWall,const SpanMap& before,const SpanMap& after,
                 const OcTreeHostData& old,const OcTreeHostData& now) {
    std::vector<unsigned> moved;
    for (unsigned i=0;i<oldWall.triangles.size();++i) {
        const auto t=oldWall.triangles[i];
        for (auto j:{t.v0,t.v1,t.v2}) {
            const auto p=oldWall.positions[j],q=newWall.positions[j];
            if (p.x!=q.x || p.y!=q.y || p.z!=q.z) {moved.push_back(i);break;}
        }
    }
    check(moved==report.movedTriangles,"wrong changed input triangle set");
    if (report.full || moved.empty()) {
        check(report.roots.empty(),"incremental claims on hold or fallback");
        return;
    }
    std::map<MortonCode,RootChange3D> expected;
    for (const auto& [code,p]:after) {
        auto& row=expected[code];
        row={code,p.region,before.at(code).range,p.range};
        const auto box=cellBox(grid,code,kBaseLevel);
        for (auto id:moved) for (auto* wall:{&oldWall,&newWall}) {
            const auto t=wall->triangles[id];
            bool overlaps=true;
            for (int a=0;a<3;++a) {
                auto coord=[&](unsigned i) {
                    const auto p=wall->positions[i];
                    return a==0 ? p.x : a==1 ? p.y : p.z;
                };
                const auto x=std::minmax({coord(t.v0),coord(t.v1),coord(t.v2)});
                overlaps &= x.first<=box.hi[a] && x.second>=box.lo[a];
            }
            row.geometry|=overlaps;
        }
    }
    using Mask=std::uint8_t RootChange3D::*;
    auto touch=[&](MortonCode key,Level level,Mask mask) {
        const auto base=key&~lastDescendant(grid,0,kBaseLevel);
        const auto box=cellBox(grid,key,level),root=cellBox(grid,base,kBaseLevel);
        for (unsigned d=0;d<6;++d) {
            unsigned v[3];
            morton::decode(base,v[0],v[1],v[2]);
            const int a=d/2;
            if (d&1 ? box.hi[a]!=root.hi[a] : box.lo[a]!=root.lo[a]) continue;
            v[a]=v[a]/unitsPerRoot(grid)+(d&1 ? 1u : -1u);
            expected.at(base).*mask|=1u<<d;
            if (!grid.wrapIndex(v[a],grid.rootCount[a],a)) continue;
            v[a]*=unitsPerRoot(grid);
            expected.at(morton::encode(v[0],v[1],v[2])).*mask|=1u<<(d^1);
        }
    };
    std::uint64_t bytes=0;
    for (const auto& [code,row]:expected) if (row.before.rank!=row.after.rank) {
        touch(code,kBaseLevel,&RootChange3D::ownershipFaces);
        bytes+=11ull*row.before.count;
    }
    check(report.comparisonBytes==bytes,"comparison transferred unmoved root data");
    const auto mask=~lastDescendant(grid,0,kBaseLevel);
    std::size_t i=0,j=0;
    while (i<old.codes.size() || j<now.codes.size()) {
        if (j==now.codes.size() || (i<old.codes.size() &&
            std::tie(old.codes[i],old.levels[i])<std::tie(now.codes[j],now.levels[j]))) {
            ++expected.at(old.codes[i]&mask).removed;
            touch(old.codes[i],old.levels[i],&RootChange3D::topologyFaces);
            ++i;
        } else if (i==old.codes.size() || old.codes[i]!=now.codes[j] || old.levels[i]!=now.levels[j]) {
            ++expected.at(now.codes[j]&mask).added;
            touch(now.codes[j],now.levels[j],&RootChange3D::topologyFaces);
            ++j;
        } else {
            if (old.flags[i]!=now.flags[j] || old.zones[i]!=now.zones[j]) {
                ++expected.at(now.codes[j]&mask).relabeled;
                touch(now.codes[j],now.levels[j],&RootChange3D::labelFaces);
            }
            ++i;
            ++j;
        }
    }
    unsigned pos=0;
    for (const auto& [key,a]:expected) {
        if (a.before==a.after && !a.geometry && !a.added && !a.removed && !a.relabeled &&
            !a.topologyFaces && !a.labelFaces && !a.ownershipFaces) continue;
        const auto& b=report.roots.at(pos++);
        check(b.code==key && a.region==b.region && a.before==b.before && a.after==b.after &&
              a.geometry==b.geometry && a.added==b.added && a.removed==b.removed &&
              a.relabeled==b.relabeled && a.topologyFaces==b.topologyFaces &&
              a.labelFaces==b.labelFaces && a.ownershipFaces==b.ownershipFaces,"sparse report differs from full merge");
    }
    check(pos==report.roots.size(),"spurious modified roots");
}

unsigned compare(const WindowIbm3D& mesh,const OcTreeData& reference,const OcTreeHostData& data,bool allFaces,
             SpanMap& spans) {
    const unsigned n=mesh.region(0).rankCount();
    const auto count=data.codes.size();
    std::vector<unsigned> owner(count,UINT32_MAX);
    std::vector<Rank> ranks(mesh.regionCount()*n);
    for (unsigned w=0;w<mesh.regionCount();++w) {
        const auto& part=mesh.region(w);
        unsigned pos=0;
        std::vector<std::uint64_t> offsets{0};
        for (unsigned r=0;r<n;++r) offsets.push_back(offsets.back()+part.view(r).count);
        for (unsigned r=0;r<n;++r) {
            gpu::check(cudaSetDevice(part.device(r)),"select test rank");
            const auto v=part.view(r);
            const auto leaves=part.download(r);
            check(v.grid==reference.grid() && v.rank==r && v.base==offsets[r] && v.rankCount==n &&
                  read(v.offsets,n+1)==offsets,"lattice or prefix");
            auto& row=ranks[w*n+r];
            row.global.reserve(v.count);
            Root* root=nullptr;
            const auto mask=lastDescendant(v.grid,0,kBaseLevel);
            for (unsigned k=0;k<v.count;++k) {
                if (!(leaves.codes[k]&mask))
                    root=&spans.emplace(leaves.codes[k],Root{w,{r,k,0}}).first->second;
                check(root!=nullptr,"rank cuts a root");
                ++root->range.count;
                while (pos<count && data.codes[pos]<leaves.codes[k]) ++pos;
                check(pos<count && data.codes[pos]==leaves.codes[k] && data.levels[pos]==leaves.levels[k] &&
                      data.flags[pos]==leaves.flags[k] && data.zones[pos]==leaves.zones[k],"wrong leaf or zone");
                check(owner[pos]==UINT32_MAX,"duplicate leaf");
                owner[pos]=w*n+r;
                row.global.push_back(pos++);
            }
            row.faces=read(v.faces,v.faceCount);
            row.ghosts=read(v.ghosts,v.ghostCount);
            for (unsigned other=0;other<mesh.regionCount();++other) if (other!=w) {
                const auto seam=mesh.boundary(w,r,other);
                if (other+1!=w && w+1!=other) check(!seam.count,"nonadjacent windows linked");
                else row.links[other>w]=read(seam.data,seam.count);
            }
        }
    }
    check(std::find(owner.begin(),owner.end(),UINT32_MAX)==owner.end(),"missing leaf");

    using Key=std::tuple<unsigned,unsigned,unsigned,unsigned,bool>;
    std::set<Key> actual;
    unsigned seam=0,hanging=0,cutPairs=0;
    for (unsigned p=0;p<ranks.size();++p) {
        const auto w=p/n,r=p%n;
        const auto& a=ranks[p];
        for (unsigned i=0;i<a.faces.size();++i) {
            const auto f=a.faces[i];
            check(f.peer<n && f.peer!=r,"wrong peer");
            const auto& b=ranks.at(w*n+f.peer);
            const auto back=b.faces.at(f.reverse);
            const auto g=a.ghosts.at(f.ghost);
            const auto remote=b.global.at(g.local);
            check(back.peer==r && back.reverse==i && back.local==g.local && back.owner!=f.owner &&
                  back.direction==(f.direction^1) && back.quadrant==f.quadrant && back.periodic==f.periodic,
                  "wrong reverse face");
            check(data.codes[remote]==g.code && data.levels[remote]==g.level &&
                  data.flags[remote]==g.flags && data.zones[remote]==g.zone,"stale ghost");
            if (f.owner) check(actual.emplace(a.global.at(f.local),remote,f.direction,f.quadrant,f.periodic).second,
                               "duplicate face");
        }
        for (unsigned side:{0u,1u}) for (unsigned i=0;i<a.links[side].size();++i) {
            const auto f=a.links[side][i];
            check(mesh.regionCount()>=2 && f.peer<n,"wrong peer on window");
            const auto& b=ranks.at((side ? w+1:w-1)*n+f.peer);
            const auto back=b.links[1-side].at(f.reverse);
            check(back.peer==r && back.reverse==i && back.local==f.remote && back.remote==f.local &&
                  back.owner!=f.owner && back.direction==(f.direction^1) && back.quadrant==f.quadrant,
                  "wrong reverse on window");
            if (f.owner) {
                check(actual.emplace(a.global.at(f.local),b.global.at(f.remote),f.direction,f.quadrant,false).second,
                      "duplicate window face");
                cutPairs+=((data.flags[a.global[f.local]]|data.flags[b.global[f.remote]])&LeafSurface)!=0;
                ++seam;
                hanging+=f.quadrant<4;
            }
        }
    }
    check((seam!=0)==(mesh.regionCount()>=2),"missing window pairs");
    gpu::check(cudaSetDevice(0),"restore reference device");
    if (allFaces) {
        mesh3d::FacePatches3D faces;
        const auto v=faces.build(reference.deviceView());
        for (unsigned i=0;i<v.count;) {
            const unsigned chunk=std::min(v.count-i,1u<<20);
            for (auto f:read(v.patches+i,chunk)) {
                if (f.neighbor==mesh3d::missing || owner[f.owner]==owner[f.neighbor]) continue;
                check(actual.erase(Key{f.owner,f.neighbor,f.direction,f.ownerPart,
                                       f.boundary==mesh3d::Boundary::Periodic})==1,"missing interface");
            }
            i+=chunk;
        }
        check(actual.empty(),"extra interface");
    }
    std::cout<<" seam="<<seam<<" hanging="<<hanging<<" cut_pairs="<<cutPairs<<" checked_faces="<<allFaces;
    return cutPairs;
}

mesh::Geometry combine(mesh::Geometry wall,const mesh::Geometry& other) {
    const unsigned n=wall.positions.size();
    for (auto p:other.positions) wall.positions.push_back(p);
    for (auto t:other.triangles) wall.triangles.push_back({n+t.v0,n+t.v1,n+t.v2});
    return wall;
}

void nested(const std::vector<int>& devices,const mesh::Geometry& cube,bool sized) {
    const Domain domain{{-12,-12,-12},{12,12,12}};
    const mesh::Vec3d spacing{.75,.75,.75};
    const std::vector<mesh::Vec3d> seeds{{-10.1,-10.2,-10.3}};
    const RootWindow3D outer{{4,4,4},{28,28,28}},inner{{12,12,12},{20,20,20}};
    const auto periodic=PeriodicAxes::X|PeriodicAxes::Z;
    MultiGpuIbmOptions policy;
    policy.predict=policy.rebalance=true;
    if (sized) {policy.sizing.emplace();policy.sizing->gradation=2.5;}
    const Level level=5;
    auto fixed=cube;
    for (auto& p:fixed.positions) p.x+=6.;
    auto wall=combine(cube,fixed);
    WindowIbm3D mesh(devices,domain,spacing,wall,level,seeds,outer,inner,periodic,policy);
    check(mesh.regionCount()==3,"nested window not enabled");
    std::vector<PartitionView3D> saved;
    std::vector<const WindowFace3D*> outerFaces;
    std::uint64_t retained=0;
    for (unsigned w:{0u,1u}) for (unsigned r=0;r<devices.size();++r) {
        const auto v=mesh.region(w).view(r);
        saved.push_back(v);
        outerFaces.push_back(mesh.boundary(w,r,1-w).data);
        if (w) retained+=v.count;
    }
    check(retained>24*24*24-8*8*8,"missing static refinement inside the window");
    WindowChanges3D changes;
    SpanMap spans;
    OcTreeHostData prior;
    unsigned step=0;
    for (double offset:{0.,.078,.078,-.12,0.,3.7,3.8,10.4}) {
        auto posed=cube;
        for (auto& p:posed.positions) {
            p.x+=offset;
            if (offset==-.12) p.y+=p.z*.13;
        }
        auto next=combine(posed,fixed);
        if (step && step%2) {
            std::vector<VertexUpdate3D> edits;
            for (unsigned i=0;i<posed.positions.size();++i) edits.push_back({i,posed.positions[i]});
            mesh.updateVertices(edits,changes);
        } else if (step) mesh.updateGeometry(next,changes);
        const unsigned regions=step<5 ? 3 : step<7 ? 2 : 1;
        check(mesh.regionCount()==regions,"wrong nested guard fallback");
        if (regions==3) for (unsigned i=0;i<saved.size();++i) {
            const unsigned w=i/devices.size(),r=i%devices.size();
            const auto v=mesh.region(w).view(r);
            const auto& old=saved[i];
            check(v.count==old.count && v.codes==old.codes && v.levels==old.levels && v.flags==old.flags &&
                  v.zones==old.zones && v.faces==old.faces && v.ghosts==old.ghosts && v.offsets==old.offsets &&
                  mesh.boundary(w,r,1-w).data==outerFaces[i],"retained interior or interface replaced");
        }
        gpu::check(cudaSetDevice(0),"reference device");
        surface::SurfaceData shape(next);
        OcTreeData tree(domain,spacing,periodic);
        if (sized) {
            const auto h=tree.grid().maxRootSize();
            feature::SizeField field(shape,std::ldexp(h,1-int(level)),h,*policy.sizing);
            tree.refineToSizeField(shape,field,level);
        } else {tree.refineToSurface(shape,level);tree.balance();}
        tree.classifyZonesFromSeeds(seeds);
        auto current=tree.download();
        SpanMap now;
        compare(mesh,tree,current,true,now);
        if (step) {
            check(changes.full==(step==5 || step==7) && changes.from==step && changes.to==step+1,
                  "wrong nested invalidation");
            checkReport(changes,tree.grid(),wall,next,spans,now,prior,current);
        }
        if (step && regions==3 && !mesh.stats().layoutHeld) {
            std::uint64_t active=0;
            for (unsigned r=0;r<devices.size();++r) active+=mesh.region(2).view(r).count;
            check(mesh.stats().classifiedLeaves==active,"nested update classified retained leaves");
        }
        std::cout<<" nested="<<step<<" sized="<<sized<<" regions="<<regions<<std::endl;
        wall=std::move(next);
        spans=std::move(now);
        prior=std::move(current);
        ++step;
    }
}

void checkBounds(const mesh::Geometry& small,const mesh::Geometry& far) {
    const auto grid=OcTreeData::describeGrid({{-4,-4,-4},{12,8,8}},{1,1,1},false,PeriodicAxes::Z);
    const auto wall=combine(small,far);
    MotionBounds3D bounds;
    bounds.include(wall,wall);
    auto checkBox=[&](const MultiGpuIbmOptions& policy,RootWindow3D expected) {
        const auto b=bounds.select(grid,9,policy);
        check(b.begin==expected.begin && b.end==expected.end,"motion envelope selected wrong roots");
    };
    const RootWindow3D full{{0,0,0},{16,12,12}};
    checkBox({},full);
    auto posed=wall;
    for (unsigned i=0;i<small.positions.size();++i) posed.positions[i].x+=.1;
    bounds.include(wall,posed);
    bounds.include(wall,wall); // closed trajectory
    checkBox({},{{2,2,2},{6,6,6}});
    auto other=[&](double x) {
        auto body=small;
        for (auto& p:body.positions) p.x+=x;
        auto next=body;
        for (auto& p:next.positions) p.x+=.08;
        MotionBounds3D sweep;
        sweep.include(body,next);
        return sweep;
    };
    const MotionBounds3D separate[]={bounds,{},other(8)};
    const auto pair=MotionBounds3D::selectWindows(separate,grid,9);
    check(pair.size()==2 && pair[0].end[0]==6 && pair[1].begin[0]==10,"filled motion gap");
    const MotionBounds3D bridged[]={bounds,other(8),other(4)};
    const auto joined=MotionBounds3D::selectWindows(bridged,grid,9);
    check(joined.size()==1 && joined.front().begin[0]==2 && joined.front().end[0]==14,
          "failed to coalesce windows bridged by a third body");
    // The interior faces share the moving faces' fixed edges. Only
    // the ends move, but their stationary corners widen both boxes.
    const mesh::Triangle strip[]={{0,1,2},{1,2,3},{2,3,4},{3,4,5}};
    const std::vector<mesh::Vec3d> lo{{0,0,0},{.2,.2,0},{1.2,0,0},{6.8,.2,0},{7.8,0,0},{8,.2,0}};
    auto hi=lo;
    check(MotionBounds3D::components(strip,lo,hi).empty(),"static strip selected");
    hi[0].z=.1;
    hi[5].z=.1;
    const auto parts=MotionBounds3D::components(strip,lo,hi);
    const auto tips=MotionBounds3D::selectWindows(parts,grid,9);
    check(parts.size()==2 && tips.size()==2 && tips[0].end[0]==7 && tips[1].begin[0]==9,
          "stationary corners dropped or connected through inactive faces");
    hi[2].y=.04;
    check(MotionBounds3D::components(strip,lo,hi).size()==1,"missed incident faces");
    hi[0].z=-1;
    bool bad=false;
    try {MotionBounds3D::components(strip,lo,hi);}
    catch (const std::invalid_argument&) {bad=true;}
    check(bad,"accepted inverted vertex sweep");
    MultiGpuIbmOptions policy;
    policy.sizing.emplace();
    checkBox(policy,full);
    policy.sizing->gradation=1.5;
    checkBox(policy,{{1,1,1},{7,7,7}});
    for (unsigned i=0;i<small.positions.size();++i) posed.positions[i].x-=2.;
    bounds.include(wall,posed);
    checkBox({},full);
}

struct Test {
    Domain domain{{-4,-4,-4},{12,8,8}};
    mesh::Vec3d spacing{1,1,1};
    std::vector<mesh::Vec3d> seeds{{-3.5,-3.5,-3.5}};
    RootWindow3D window{{2,2,2},{6,6,6}};
    std::vector<RootWindow3D> windows;
    PeriodicAxes axes=PeriodicAxes::X|PeriodicAxes::Z;
    Level level=6;
    MultiGpuIbmOptions policy;
    std::unique_ptr<WindowIbm3D> mesh;
    std::vector<PartitionView3D> frozen;
    OcTreeHostData previous;
    SpanMap spans;
    mesh::Geometry priorWall;
    WindowChanges3D changes;
    bool sparse=false,exteriorChange=false,inspectGate=false;
    std::size_t outerChanges=0;
    unsigned cutPairs=0;

    void step(const std::vector<int>& devices,const mesh::Geometry& wall,bool local,bool hold=false,
              bool faces=true,bool report=true) {
        gpu::check(cudaSetDevice(0),"reference device");
        if (!mesh && !windows.empty())
            mesh=std::make_unique<WindowIbm3D>(devices,domain,spacing,wall,level,seeds,windows,axes,policy);
        else if (!mesh) mesh=std::make_unique<WindowIbm3D>(devices,domain,spacing,wall,level,seeds,window,axes,policy);
        else if (sparse) {
            std::vector<VertexUpdate3D> edits;
            for (unsigned i=wall.positions.size();i--;) {
                const auto p=wall.positions[i],q=priorWall.positions[i];
                if (p.x!=q.x || p.y!=q.y || p.z!=q.z) edits.push_back({i,p});
            }
            if (report) mesh->updateVertices(edits,changes);
            else mesh->updateVertices(edits);
        } else if (report) mesh->updateGeometry(wall,changes);
        else mesh->updateGeometry(wall);
        int device;
        gpu::check(cudaGetDevice(&device),"current device");
        check(!device && mesh->stats().held==hold,"frame state");
        const auto& stats=mesh->stats();
        std::cout<<"frame="<<stats.frame<<" regions="<<mesh->regionCount();
        check(mesh->regionCount()==(local ? 2u : 1u),"unexpected regional fallback");
        if (!stats.layoutHeld && !policy.sizing)
            check(stats.directBalance && stats.balanceWrites<=stats.classifiedLeaves,
                  "direct balance did not emit the layout in one pass");
        if (stats.layoutHeld)
            check(!stats.assembledLeaves && !stats.classifiedLeaves && !stats.balanceVisits &&
                  !stats.balanceWrites && !stats.waveBytes,"unchanged layout was rebuilt");
        if (policy.sizing) check(!stats.directBalance,"size field requires coupled balance");
        if (local) {
            for (unsigned r=0;r<devices.size();++r) {
                const auto v=mesh->region(0).view(r);
                if (stats.frame==1) frozen.push_back(v);
                const auto old=frozen.at(r);
                check(v.count==old.count && v.codes==old.codes && v.levels==old.levels &&
                      v.flags==old.flags && (exteriorChange || (v.zones==old.zones && v.ghosts==old.ghosts)) &&
                      v.faces==old.faces && v.offsets==old.offsets,"background was replaced");
                frozen[r]=v;
            }
            if (!stats.layoutHeld && stats.frame>1) {
                std::uint64_t expected=0;
                for (unsigned r=0;r<devices.size();++r) expected+=mesh->region(1).view(r).count;
                check(expected==stats.classifiedLeaves,"global labeling reached background");
            }
        }
        surface::SurfaceData shape(wall);
        OcTreeData tree(domain,spacing,axes);
        if (policy.sizing) {
            const auto h=tree.grid().maxRootSize();
            feature::SizeField field(shape,std::ldexp(h,1-int(level)),h,*policy.sizing);
            tree.refineToSizeField(shape,field,level);
        } else {
            tree.refineToSurface(shape,level);
            tree.balance();
        }
        tree.classifyZonesFromSeeds(seeds);
        auto current=tree.download();
        SpanMap nextSpans;
        cutPairs=compare(*mesh,tree,current,faces,nextSpans);
        if (report && stats.frame>1) {
            check(changes.from+1==stats.frame && changes.to==stats.frame &&
                  changes.full==(!local && !hold),"invalid report generation");
            checkReport(changes,tree.grid(),priorWall,wall,spans,nextSpans,previous,current);
            if (stats.layoutHeld) check(!changes.comparedLeaves && !changes.comparisonBytes,
                                       "held layout scanned history");
            std::cout<<" change_roots="<<changes.roots.size()<<" comparison_bytes="<<changes.comparisonBytes;
        }
        std::size_t kept=0,changed=0,i=0,flags=0,zones=0;
        outerChanges=0;
        for (unsigned k=0;k<current.codes.size();++k) {
            while (i<previous.codes.size() && previous.codes[i]<current.codes[k]) ++i;
            if (i<previous.codes.size() && previous.codes[i]==current.codes[k] && previous.levels[i]==current.levels[k]) {
                ++kept;
                changed+=current.flags[k]!=previous.flags[i] || current.zones[k]!=previous.zones[i];
                if (inspectGate) {
                    flags+=current.flags[k]!=previous.flags[i];
                    if (current.zones[k]!=previous.zones[i]) {
                        ++zones;
                        unsigned u[3];
                        morton::decode(current.codes[k],u[0],u[1],u[2]);
                        auto inside=[&](const RootWindow3D& w) {
                            for (int a=0;a<3;++a) {
                                const auto root=u[a]/unitsPerRoot(tree.grid());
                                if (root<w.begin[a] || root>=w.end[a]) return false;
                            }
                            return true;
                        };
                        outerChanges+=windows.empty() ? !inside(window) :
                            std::none_of(windows.begin(),windows.end(),inside);
                    }
                }
            }
        }
        if (inspectGate) {
            std::cout<<" flags_diff="<<flags<<" zones_diff="<<zones<<" outside_diff="<<outerChanges;
            if (local && report && stats.frame>1) {
                std::uint64_t reported=0;
                for (const auto& row:changes.roots) if (!row.region) reported+=row.relabeled;
                check(reported==outerChanges,"exterior label count differs from full tree");
            }
        }
        std::cout<<" leaves="<<current.codes.size()<<" new="<<current.codes.size()-kept
                 <<" removed="<<previous.codes.size()-kept<<" changed="<<changed<<std::endl;
        previous=std::move(current);
        spans=std::move(nextSpans);
        priorWall=wall;
    }
};

void modalInput(const std::filesystem::path& dir) {
    const auto body=mesh::SurfaceMesh((dir/"body.vtu").string()).geometry();
    const mesh::Geometry* bodies[]={&body};
    motion_io::VertexSequence motion(dir/"motion.txt",bodies);
    const auto ids=motion.modalSupport(0);
    check(ids.size()==12 && std::is_sorted(ids.begin(),ids.end()),"unexpected moving modal vertices");
    auto positions=motion.read(0,0,body);
    check(positions.front().z==body.positions.front().z+.001,"lost constant shape offset");
    for (std::size_t i=1;i<motion.times().size();++i) {
        const auto full=motion.read(i,0,body);
        const auto subset=motion.read(i,0,body,ids);
        for (unsigned k=0;k<ids.size();++k) positions.at(ids[k])=subset.at(k);
        for (unsigned k=0;k<positions.size();++k) {
            const auto p=positions[k],q=full[k];
            check(p.x==q.x && p.y==q.y && p.z==q.z,"sparse modal coordinates differ");
        }
    }
    const unsigned missing[]={unsigned(positions.size())};
    try {motion.read(0,0,body,missing);}
    catch (const std::out_of_range&) {return;}
    throw std::runtime_error("invalid modal index accepted");
}

void separatedBodies(const std::vector<int>& devices,const std::filesystem::path& dir,const std::string& scale,
                     Level level,bool field) {
    const auto small=mesh::SurfaceMesh((dir/"moving.vtu").string()).geometry();
    const auto center=mesh::SurfaceMesh((dir/(scale+".vtu")).string()).geometry();
    const motion_io::PoseSequence3D input((dir/"separated.txt").string(),true,3,{},{});
    Test t;
    t.domain={{-8,-6,-6},{24,10,10}};
    t.seeds={{-6.5,-4.5,-4.5}};
    t.policy.predict=t.policy.rebalance=devices.size()>1;
    t.level=level;
    if (field) {
        t.policy.sizing.emplace();
        t.policy.sizing->gradation=2.5;
        t.policy.sizing->stableContacts=true;
    }
    auto body=[&](unsigned b,unsigned frame) {
        auto result=b==2 ? center : small;
        transform(result,input.poses.at(3*frame+b));
        return result;
    };
    MotionBounds3D sweeps[3];
    for (unsigned b=0;b<3;++b)
        for (unsigned i=1;i<=8;++i) sweeps[b].include(body(b,0),body(b,i));
    const auto grid=OcTreeData::describeGrid(t.domain,t.spacing,false,t.axes);
    t.windows=MotionBounds3D::selectWindows(sweeps,grid,t.level,t.policy);
    check(t.windows.size()==2,"expected two active blocks");
    for (unsigned i=0;i<=8;++i) {
        t.sparse=i%2;
        t.step(devices,combine(combine(body(0,i),body(1,i)),body(2,i)),true,false,level<=7 || i==2);
        if (!i) continue;
        check(t.mesh->stats().geometryTriangles==(field ? 36 : 24) && t.changes.movedTriangles.size()==24,
              "stationary surface or moving face count");
        for (const auto& row:t.changes.roots) if (!row.region)
            check(!row.geometry && !row.added && !row.removed && !row.relabeled,"spurious gap update");
    }
    if (level>7) return;
    // An edit without a change report must still reject jumps between
    // disjoint windows, even when each individual position is protected.
    t.sparse=!field;
    t.step(devices,combine(combine(body(0,2),body(1,4)),center),true,false,true,false);
    t.step(devices,combine(combine(body(1,2),body(0,4)),center),false,false,true,false);

    // More than two disjoint blocks, with the only seed in a gap.
    // Keep the middle body fixed in the second step.
    Test three;
    three.domain={{-4,-4,-4},{16,4,4}};
    three.seeds={{3.5,.25,.25}};
    three.windows={{{2,2,2},{6,6,6}},{{8,2,2},{12,6,6}},{{14,2,2},{18,6,6}}};
    three.policy.sizing=t.policy.sizing;
    for (int i=0;i<3;++i) {
        mesh::Geometry wall;
        for (int j=0;j<3;++j) {
            auto moving=small;
            for (auto& p:moving.positions) {
                p.x+=6*j;
                p.y+=.054*(j==1 ? std::min(i,1) : i);
            }
            wall=combine(std::move(wall),moving);
        }
        three.step(devices,wall,true);
    }
    check(three.changes.movedTriangles.size()==24,"counted stationary middle body");
}

void tail(const std::vector<int>& devices,const std::filesystem::path& dir,int length,Level level,bool field,
          bool both=false) {
    const auto folder=dir/std::to_string(length);
    const auto body=mesh::SurfaceMesh((folder/"body.vtu").string()).geometry();
    const mesh::Geometry* bodies[]={&body};
    motion_io::VertexSequence motion(folder/"motion.txt",bodies);
    Test t;
    t.domain={{-double(length)-(both ? 6 : 4),-4,-4},{6,4,4}};
    t.seeds={{3.4,3.4,-3.4}};
    t.level=level;
    t.policy.predict=true;
    if (field) {
        t.policy.rebalance=true;
        t.policy.sizing.emplace();
        t.policy.sizing->gradation=2.5;
        t.policy.sizing->stableContacts=true;
    }
    MotionBounds3D bounds;
    auto first=body;
    first.positions=motion.read(0,0,body);
    auto posed=first;
    for (unsigned i=1;i<=8;++i) {
        posed.positions=motion.read(i,0,body);
        bounds.include(first,posed);
    }
    const auto grid=OcTreeData::describeGrid(t.domain,t.spacing,false,t.axes);
    if (both) {
        // Both endpoints return to rest. Use the two opposite extremes
        // of this sinusoidal mode as an independent sweep oracle.
        auto low=motion.read(2,0,body),high=motion.read(6,0,body);
        for (unsigned i=0;i<low.size();++i) {
            if (low[i].y>high[i].y) std::swap(low[i].y,high[i].y);
            if (low[i].z>high[i].z) std::swap(low[i].z,high[i].z);
        }
        const auto groups=MotionBounds3D::components(body.triangles,low,high);
        t.windows=MotionBounds3D::selectWindows(groups,grid,t.level,t.policy);
        check(groups.size()==2 && t.windows.size()==(length==4 ? 1u : 2u),"wrong active tip count");
        t.policy.rebalance=true;
    } else t.window=bounds.select(grid,level,t.policy);
    for (unsigned i=0;i<=8;++i) {
        posed.positions=motion.read(i,0,body);
        t.sparse=i%2;
        t.step(devices,posed,true,false,level<=7 || i==2);
        if (!both || length!=4) check(t.cutPairs>0,"tail fixture did not cross the window");
        if (field && t.cutPairs && level<=9) {
            const auto& s=t.mesh->stats();
            check(s.seamDeviceWaves && !s.seamHostWaves && s.seamBytes && s.seamBytes<=(8u<<20),
                  "missing device seam verification");
        }
        if (both && i) check(t.changes.movedTriangles.size()==52,"lost moving tip faces");
        if (i) check(t.changes.movedTriangles.size()>0 && t.mesh->stats().classifiedLeaves<t.previous.codes.size(),
                     "no incremental work on a connected body");
    }
    if (level>7) return;
    if (both) {
        if (length>4) {
            t.sparse=true;
            posed.positions[posed.positions.size()/2].z+=.02;
            t.step(devices,posed,false);
        }
        return;
    }
    // Moving the far end of the body must invalidate the frozen exterior.
    posed.positions[0].z+=.02;
    t.step(devices,posed,false);
    if (length==4 && !field) {
        // Keep the original narrow window but expand the field support
        // well past it. A geometric contact check alone is not sufficient.
        Test sized;
        sized.domain=t.domain;
        sized.seeds=t.seeds;
        sized.level=level;
        sized.window=t.window;
        sized.policy.sizing.emplace();
        sized.policy.sizing->gradation=1.1;
        sized.policy.sizing->stableContacts=true;
        sized.step(devices,first,false);
        posed.positions=motion.read(1,0,body);
        sized.step(devices,posed,false);
    }
    if (field && length==16 && level==6) {
        // A slower growth rate needs room even on the stationary side.
        for (double rate:{1.1,1.3,1.5,2.5}) {
            Test wide;
            wide.domain={{-32,-16,-16},{16,16,16}};
            wide.seeds={{13.4,-14.4,13.7}};
            wide.policy=t.policy;
            wide.policy.sizing->gradation=rate;
            wide.level=level;
            wide.window=bounds.select(OcTreeData::describeGrid(wide.domain,wide.spacing,false,wide.axes),
                                      level,wide.policy);
            for (unsigned i=0;i<=8;++i) {
                posed.positions=motion.read(i,0,body);
                wide.step(devices,posed,true,false,i==2);
            }
        }
    }
    if (field && length==4 && level==6) {
        Test narrow;
        narrow.policy=t.policy;
        narrow.domain=t.domain;
        narrow.seeds=t.seeds;
        narrow.window={{5,2,2},{10,5,6}};
        narrow.step(devices,first,false);
        posed.positions=motion.read(1,0,body);
        narrow.step(devices,posed,false);
    }
}

// Two X-normal faces with 224 x 224 exterior roots each and at least
// six refinement snapshots exceed the per-device 8 MiB limit.
void wideSeam(const std::vector<int>& devices,const std::filesystem::path& dir) {
    const auto body=mesh::SurfaceMesh((dir/"4"/"body.vtu").string()).geometry();
    const mesh::Geometry* bodies[]={&body};
    motion_io::VertexSequence motion(dir/"4"/"motion.txt",bodies);
    Test t;
    t.domain={{-10,-113,-113},{6,113,113}};
    t.seeds={{3.4,3.4,-3.4}};
    t.window={{7,1,1},{13,225,225}};
    t.policy.sizing.emplace();
    t.policy.sizing->gradation=2.5;
    t.policy.sizing->stableContacts=true;
    for (unsigned i:{0,1}) {
        auto posed=body;
        posed.positions=motion.read(i,0,body);
        t.step(devices,posed,true,false,true,false);
        const auto& s=t.mesh->stats();
        check(t.cutPairs && s.seamHostWaves && !s.seamDeviceWaves && !s.seamBytes,
              "oversized boundary skipped the host check");
        std::cout<<"host seam waves="<<s.seamHostWaves<<'\n';
    }
}

// The wall crosses the window. Only the small lid moves. Opening it
// connects the right-hand exterior to the seed on the left.
void gate(const std::vector<int>& devices) {
    Test t;
    t.domain={{-4,-4,-4},{4,4,4}};
    t.level=4;
    t.axes=PeriodicAxes::Y|PeriodicAxes::Z;
    t.sparse=true;
    t.inspectGate=true;
    mesh::Geometry wall;
    auto panel=[&](double a,double b,double c,double d) {
        const auto k=unsigned(wall.positions.size());
        wall.positions.insert(wall.positions.end(),{{.17,a,c},{.17,b,c},{.17,b,d},{.17,a,d}});
        wall.triangles.push_back({k,k+1,k+2});
        wall.triangles.push_back({k,k+2,k+3});
    };
    panel(-3.999,-.5,-3.999,3.999);
    panel(.5,3.999,-3.999,3.999);
    panel(-.5,.5,-3.999,-.5);
    panel(-.5,.5,.5,3.999);
    const auto hinge=wall.positions.size();
    panel(-.5,.5,-.5,.5);
    auto rightZone=[&] {
        const auto grid=t.mesh->region(0).view(0).grid;
        for (std::size_t i=0;i<t.previous.codes.size();++i) {
            const auto box=cellBox(grid,t.previous.codes[i],t.previous.levels[i]);
            if (box.lo[0]>=3.) return t.previous.zones[i];
        }
        throw std::logic_error("missing far-side probe");
    };
    auto open=wall;
    for (auto i=hinge;i<open.positions.size();++i) {
        auto& p=open.positions[i];
        p.x+=.5-p.y;
        p.y=.5;
    }
    // In the tight window the opened lid forces a 2:1 split in the
    // exterior. Keep this as a separate geometric rejection fixture.
    Test tight;
    tight.domain=t.domain;
    tight.level=t.level;
    tight.axes=t.axes;
    tight.sparse=true;
    tight.inspectGate=true;
    tight.step(devices,wall,true);
    tight.step(devices,open,false);
    check(tight.changes.full,"missing balance fallback");
    tight.step(devices,wall,false);
    t.window.end[0]=7;
    t.step(devices,wall,true);
    check(t.cutPairs && rightZone()==mesh::GEOM_ZONE,"closed lid leaked through the wall");
    const auto closed=t.frozen;
    t.exteriorChange=true;
    t.step(devices,open,true);
    check(rightZone()==mesh::FLUID_ZONE && !t.changes.full,"stale exterior after opening");
    check(t.outerChanges!=0,"no exterior label changes");
    check(std::any_of(t.changes.roots.begin(),t.changes.roots.end(),[](const auto& r) {
        return r.region==0 && r.relabeled && r.labelFaces;
    }),"missing changed exterior roots");
    const auto opened=t.frozen;
    auto invalid=open;
    invalid.positions[hinge]=t.seeds.front();
    bool rejected=false;
    try {t.mesh->updateGeometry(invalid,t.changes);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && t.mesh->stats().frame==2 && t.changes.to==2 &&
          t.mesh->regionCount()==2,"failed door update damaged the last publication");
    t.exteriorChange=false;
    t.step(devices,open,true,true);
    t.exteriorChange=true;
    t.step(devices,wall,true);
    check(rightZone()==mesh::GEOM_ZONE,"stale exterior after closing");
    auto cached=[&](const auto& state) {
        for (unsigned r=0;r<state.size();++r)
            check(t.frozen[r].zones==state[r].zones && t.frozen[r].ghosts==state[r].ghosts,
                  "a repeated exterior state replaced a cached buffer");
    };
    cached(closed);
    t.sparse=false;
    t.step(devices,open,true);
    cached(opened);
    t.step(devices,wall,true);
    cached(closed);
    Test initiallyOpen;
    initiallyOpen.domain=t.domain;
    initiallyOpen.level=t.level;
    initiallyOpen.axes=t.axes;
    initiallyOpen.window=t.window;
    initiallyOpen.step(devices,open,true);
    initiallyOpen.exteriorChange=true;
    initiallyOpen.step(devices,wall,true);

    for (unsigned end:{6u,7u}) {
        Test both;
        both.domain=t.domain;
        both.level=t.level;
        both.axes=t.axes;
        both.window.end[0]=end;
        both.inspectGate=true;
        both.seeds.push_back({3.5,3.5,3.5});
        both.step(devices,wall,true);
        both.step(devices,open,end==7);
        check(!both.outerChanges,"opening changed seeded exterior");
        both.step(devices,wall,end==7);
        check(!both.outerChanges,"closing changed seeded exterior");
    }

    // Two lids in series. Their windows share a single exterior slab.
    // Opening only the remote lid cannot reach the inlet seed.
    Test chain;
    chain.domain={{-4,-4,-4},{10,4,4}};
    chain.windows={t.window,{{8,2,2},{13,6,6}}};
    chain.level=t.level;
    chain.axes=t.axes;
    chain.inspectGate=chain.exteriorChange=true;
    unsigned prior=0;
    for (unsigned state:{0,2,3,1,0,1,3,2,0}) {
        auto far=state&2 ? open : wall;
        for (auto& p:far.positions) p.x+=6.;
        chain.step(devices,combine(state&1 ? open : wall,far),true);
        auto reached=[](unsigned s){return s&1 ? (s==3 ? 2u : 1u) : 0u;};
        check(bool(chain.outerChanges)==(reached(state)!=reached(prior)),"serial lid reachability");
        const auto grid=chain.mesh->region(0).view(0).grid;
        for (double x:{3.5,9.5}) {
            const auto expected=reached(state)>unsigned(x>4.) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
            MortonCode code=0;
            check(pointCode(grid,{x,.25,.25},code),"invalid serial lid probe");
            auto it=std::upper_bound(chain.previous.codes.begin(),chain.previous.codes.end(),code);
            check(it!=chain.previous.codes.begin() && chain.previous.zones[it-chain.previous.codes.begin()-1]==expected,
                  "wrong chamber label");
        }
        prior=state;
        chain.sparse=!chain.sparse;
    }

    // A divider behind the doors creates two independent exterior
    // components. Visit more than two sets of reachable components.
    wall={};
    panel(-3.999,3.999,-3.999,-.5);
    panel(-3.999,3.999,.5,3.999);
    panel(-3.999,-1.4,-.5,.5);
    panel(-.6,.6,-.5,.5);
    panel(1.4,3.999,-.5,.5);
    const auto k=unsigned(wall.positions.size());
    wall.positions.insert(wall.positions.end(),{{.17,.04,-3.999},{3.999,.04,-3.999},
                                                {3.999,.04,3.999},{.17,.04,3.999}});
    wall.triangles.push_back({k,k+1,k+2});
    wall.triangles.push_back({k,k+2,k+3});
    panel(-1.4,-.6,-.5,.5);
    panel(.6,1.4,-.5,.5);
    Test two;
    two.domain=t.domain;
    two.level=t.level;
    two.axes=PeriodicAxes::Z;
    two.window={{2,1,2},{7,7,6}};
    two.inspectGate=true;
    for (unsigned state:{0,1,3,2,1,0,3,0}) {
        auto pose=wall;
        for (unsigned door=0;door<2;++door) if (state&(1u<<door)) {
            for (unsigned i=0;i<4;++i) {
                auto& p=pose.positions[k+4+4*door+i];
                const double hinge=door ? 1.4 : -.6;
                p.x+=hinge-p.y;
                p.y=hinge;
            }
        }
        two.exteriorChange=bool(two.mesh);
        const bool report=!two.mesh || two.mesh->stats().frame!=1;
        two.step(devices,pose,true,false,true,report);
        if (two.exteriorChange) check(two.outerChanges!=0,"independent doors changed no distant labels");
        two.sparse=!two.sparse;
    }
}

void scaledGate(const std::vector<int>& devices,const std::filesystem::path& dir,
                const std::filesystem::path& stationary,Level level) {
    const auto plate=mesh::SurfaceMesh((dir/"gate.vtu").string()).geometry();
    const auto cube=mesh::SurfaceMesh(stationary.string()).geometry();
    const mesh::Geometry* bodies[]={&plate,&cube};
    motion_io::VertexSequence frames(dir/"motion.txt",bodies);
    Test t;
    t.window.end[0]=7;
    t.axes=PeriodicAxes::Y|PeriodicAxes::Z;
    t.seeds={{3.5,-3.5,-3.5}};
    t.level=level;
    t.inspectGate=t.policy.predict=true;
    for (unsigned i=0;i<=4;++i) {
        auto moving=plate;
        moving.positions=frames.read(i,0,plate);
        t.sparse=i%2;
        t.exteriorChange=i>0;
        t.step(devices,combine(moving,cube),true,false,level<=7 || i==1);
        if (i) check(t.outerChanges && t.changes.movedTriangles.size()==2,"missing remote gate update");
    }
}

void run(const std::vector<int>& devices,const std::filesystem::path& dir,const std::string& scale,
         Level level,bool featureSize) {
    mesh::Geometry small=mesh::SurfaceMesh((dir/"moving.vtu").string()).geometry();
    mesh::Geometry far=mesh::SurfaceMesh((dir/(scale+".vtu")).string()).geometry();
    checkBounds(small,far);
    const mesh::Geometry* bodies[]={&small,&far};
    motion_io::VertexSequence frames(dir/"move.txt",bodies);
    Test t;
    t.policy.predict=true;
    if (featureSize) {
        t.policy.sizing.emplace();
        t.policy.sizing->gradation=2.5;
        t.policy.sizing->stableContacts=true;
    }
    if (level) t.level=level;
    for (unsigned i=0;i<=8;++i) {
        auto body=small;
        body.positions=frames.read(i,0,small);
        t.sparse=i%2;
        t.step(devices,combine(body,far),true,false,!level || i==2);
        if (i) check(t.mesh->stats().geometryTriangles==small.triangles.size()+
                     (featureSize ? far.triangles.size() : 0),"unexpected LBVH input");
    }
    if (level) return;
    gate(devices);
    auto wall=combine(small,far);
    Test reversed;
    reversed.sparse=true;
    reversed.step(devices,combine(far,small),true);
    auto perturbed=small;
    for (auto& p:perturbed.positions) p.z+=.063;
    reversed.step(devices,combine(far,perturbed),true);
    check(reversed.changes.movedTriangles.size()==small.triangles.size() &&
          reversed.changes.movedTriangles.front()==far.triangles.size(),"lost original triangle numbers");
    const auto* retained=reversed.mesh->region(1).view(0).codes;
    for (const auto& bad:std::vector<std::vector<VertexUpdate3D>>{
             {{2,{1,2,3}},{0,{}},{2,{}}},
             {{0,{std::numeric_limits<double>::infinity(),0,0}}},
             {{unsigned(wall.positions.size()),{}}}}) {
        bool failed=false;
        try {reversed.mesh->updateVertices(bad,reversed.changes);}
        catch (const std::invalid_argument&) {failed=true;}
        check(failed && reversed.mesh->stats().frame==2 && reversed.changes.to==2 &&
              retained==reversed.mesh->region(1).view(0).codes,"invalid vertex edit modified state");
    }
    auto remote=far;
    remote.positions.front().y+=.01;
    reversed.step(devices,combine(remote,perturbed),false);
    check(reversed.mesh->stats().geometryTriangles==wall.triangles.size(),"stale window on exterior change");
    Test tiny;
    tiny.sparse=true;
    tiny.policy.predict=tiny.policy.rebalance=true;
    tiny.step(devices,wall,true);
    const auto base=tiny.mesh->region(1).view(0);
    const auto oldLinks=tiny.mesh->boundary(0,0);
    auto inCell=wall;
    for (unsigned i=0;i<8;++i) inCell.positions[i].x+=1.e-9;
    tiny.step(devices,inCell,true);
    const auto now=tiny.mesh->region(1).view(0);
    check(tiny.changes.roots.size()==8 && tiny.changes.movedTriangles.size()==12,"geometry-only report");
    check(tiny.mesh->stats().layoutHeld && !tiny.mesh->stats().held &&
          tiny.mesh->stats().reusedLeaves==tiny.previous.codes.size() &&
          base.codes==now.codes && base.levels==now.levels && base.flags==now.flags &&
          base.zones==now.zones && base.faces==now.faces && base.ghosts==now.ghosts &&
          base.offsets==now.offsets && oldLinks.data==tiny.mesh->boundary(0,0).data,
          "subcell motion replaced published data");
    tiny.step(devices,inCell,true,true);
    for (unsigned i=0;i<8;++i) inCell.positions[i].x+=.09;
    tiny.step(devices,inCell,true);
    check(!tiny.mesh->stats().layoutHeld,"missed a real split after a subcell move");
    tiny.step(devices,wall,true,false,true,false);
    tiny.step(devices,inCell,true);
    check(!tiny.changes.roots.empty(),"report did not resume after an untracked frame");

    // Reflect a small box within one root. Counts alone cannot certify
    // reuse. Then contract and expand to reverse the smaller input.
    Test symmetric;
    symmetric.window={{1,1,1},{7,7,7}};
    auto place=[&](double x,double scale) {
        auto box=small;
        for (auto& p:box.positions) p={x+scale*p.x,.5+scale*p.y,.5+scale*p.z};
        return box;
    };
    symmetric.step(devices,place(.3,.4),true);
    symmetric.step(devices,place(.7,.4),true);
    const auto& diff=symmetric.changes.roots;
    check(std::any_of(diff.begin(),diff.end(),[](const auto& row) {
        return row.before.count==row.after.count && row.added && row.added==row.removed;
    }),"equal counts hid changed Morton keys");
    const auto size=symmetric.previous.codes.size();
    symmetric.step(devices,place(.7,.1),true);
    check(symmetric.previous.codes.size()<size,"missing contraction");
    symmetric.step(devices,place(.7,.4),true);
    check(symmetric.previous.codes.size()==size,"missing expansion");

    t.step(devices,wall,true,true);
    auto invalid=wall;
    invalid.triangles.front().v0=12;
    bool rejected=false;
    try {t.mesh->updateGeometry(invalid,t.changes);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && t.mesh->stats().frame==10 && t.changes.to==10 && t.changes.roots.empty(),
          "bad topology published");
    invalid=wall;
    invalid.positions[0]=t.seeds.front();
    rejected=false;
    try {t.mesh->updateGeometry(invalid);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && t.mesh->stats().frame==10,"seed CUT damaged the committed window");
    auto moved=wall;
    for (unsigned i=0;i<8;++i) moved.positions[i].z+=.055;
    t.step(devices,moved,true);
    for (unsigned i=0;i<8;++i) moved.positions[i].x+=3.1;
    t.step(devices,moved,false);
    t.step(devices,moved,false,true);
    t.step(devices,wall,false);

    // A stationary enclosing shell separates the moving fluid cavity
    // from the only seed. No window component may become fluid.
    Test cavity;
    cavity.domain={{-7,-7,-7},{7,7,7}};
    cavity.window={{5,5,5},{9,9,9}};
    cavity.seeds={{-6.5,-6.5,-6.5}};
    cavity.policy.rebalance=cavity.policy.forceStaging=true;
    cavity.level=4;
    auto shell=small;
    for (auto& p:shell.positions) p={std::copysign(4.41,p.x),std::copysign(4.37,p.y),std::copysign(4.23,p.z)};
    cavity.step(devices,combine(small,shell),true);
    auto bend=small;
    for (auto& p:bend.positions) p.x+=p.y*.6;
    cavity.step(devices,combine(bend,shell),true);

    Test inside;
    inside.seeds.push_back({.61,.41,.36});
    inside.step(devices,wall,false);
    Test proxy;
    proxy.step(devices,small,true);
    auto crossing=small;
    for (auto& p:crossing.positions)
        p={p.x<0 ? -1.5 : -1.1,p.y<0 ? -1.5 : -1.1,p.z<0 ? -1.5 : -1.1};
    proxy.step(devices,crossing,false);
    proxy.step(devices,small,false);
    Test compactProxy;
    compactProxy.sparse=true;
    compactProxy.step(devices,combine(far,small),true);
    compactProxy.step(devices,combine(far,crossing),false);
    compactProxy.step(devices,combine(far,small),false);
    Test initialProxy;
    initialProxy.step(devices,crossing,false);
    Test real;
    real.seeds={{-1.5,-1.5,-1.5}};
    real.step(devices,small,false);
    rejected=false;
    try {real.mesh->updateGeometry(crossing);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && real.mesh->stats().frame==1,"real seed collision was silently accepted");
    real.step(devices,small,false,true);
    Test guard;
    for (auto& p:moved.positions) p.x-=1.52;
    guard.step(devices,moved,false);
    Test sized;
    sized.policy.sizing.emplace();
    sized.policy.sizing->gradation=2.5;
    sized.policy.sizing->stableContacts=true;
    sized.level=5;
    sized.step(devices,wall,true);
    sized.step(devices,combine(bend,far),true);
    auto wide=bend;
    for (auto& p:wide.positions) p.x+=1.37;
    sized.step(devices,combine(wide,far),false);
    Test broad;
    broad.policy.sizing.emplace();
    broad.level=5;
    broad.step(devices,wall,false);

    // The motion fits well inside the window. But the gap divided by
    // eight crosses the L2 threshold on a stationary exterior triangle.
    Test contact;
    contact.sparse=true;
    contact.level=5;
    contact.policy.sizing=sized.policy.sizing;
    contact.policy.sizing->layersPerGap=8;
    const auto walls=[](double x) {
        mesh::Geometry g;
        for (double px:{x,4.21}) {
            g.positions.push_back({px,-.28,-.28});
            g.positions.push_back({px, .30,-.28});
            g.positions.push_back({px,0.,.40});
        }
        g.triangles={{0,1,2},{3,5,4}};
        return g;
    };
    contact.step(devices,walls(.08),true);
    const auto exteriorCount=[&] {
        unsigned n=0;
        const auto grid=contact.mesh->region(0).view(0).grid;
        for (unsigned i=0;i<contact.previous.codes.size();++i)
            n+=cellBox(grid,contact.previous.codes[i],contact.previous.levels[i]).lo[0]>=4.;
        return n;
    };
    const auto prior=exteriorCount();
    contact.step(devices,walls(.34),false);
    check(exteriorCount()>prior,"stationary triangle did not refine after the gap narrowed");

    Test anisotropic;
    anisotropic.domain={{-4,-3,-5},{12,6,10}};
    anisotropic.spacing={1,.75,1.25};
    anisotropic.seeds={{-3.9,-2.8,-4.9}};
    anisotropic.axes=PeriodicAxes::All;
    anisotropic.policy.predict=anisotropic.policy.rebalance=true;
    anisotropic.step(devices,wall,true);
    anisotropic.step(devices,combine(bend,far),true);

    auto translate=[&](double z) {
        auto moved=small;
        for (auto& p:moved.positions) p.z+=z;
        return moved;
    };
    for (bool staged:{true,false}) {
        Test migration;
        migration.sparse=true;
        migration.domain={{-5,-5,-5},{5,5,5}};
        migration.window={{1,1,1},{9,9,9}};
        migration.seeds={{-4.9,-4.8,-4.6}};
        migration.policy.predict=migration.policy.rebalance=true;
        migration.policy.forceStaging=staged;
        migration.step(devices,translate(-1.07),true);
        migration.step(devices,translate(1.05),true);
        check(devices.size()==1 || migration.changes.comparisonBytes,"no migration in report");
    }
}

} // namespace

int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string_view(argv[2])=="--modal-only") {
            modalInput(argv[1]);
            std::cout<<"CPU modal input passed\n";
            return 0;
        }
        if (argc==3 && std::string_view(argv[2])=="--bounds-only") {
            const std::filesystem::path dir(argv[1]);
            checkBounds(mesh::SurfaceMesh((dir/"moving.vtu").string()).geometry(),
                        mesh::SurfaceMesh((dir/"100m.vtu").string()).geometry());
            std::cout<<"CPU trajectory bounds passed\n";
            return 0;
        }
        const bool connected=argc==5 && std::string_view(argv[4])=="--tail";
        const bool sizedTail=argc==5 && std::string_view(argv[4])=="--tail-size";
        const bool tips=argc==5 && std::string_view(argv[4])=="--tips";
        const bool sizedTips=argc==5 && std::string_view(argv[4])=="--tips-size";
        const bool door=argc==5 && std::string_view(argv[4])=="--gate";
        const bool pair=argc==5 && std::string_view(argv[4])=="--separated";
        const bool sizedPair=argc==5 && std::string_view(argv[4])=="--separated-size";
        check(argc>=2 && argc<=5 && (argc!=5 || connected || sizedTail || tips || sizedTips || door || pair || sizedPair ||
              std::string_view(argv[4])=="--feature-size"),
              "usage: window_ibm_test input-directory [scale [level [--feature-size|--tail|--tail-size|"
              "--tips|--tips-size|--separated|--separated-size]]]"
              " or window_ibm_test gate-directory stationary.vtu level --gate");
        int n;
        gpu::check(cudaGetDeviceCount(&n),"enumerate devices");
        check(n>0,"select idle GPUs with CUDA_VISIBLE_DEVICES");
        std::vector<int> devices(n);
        std::iota(devices.rbegin(),devices.rend(),0);
        const auto level=argc>=4 ? std::stoi(argv[3]) : 9;
        check(level>=5 && level<=12,"test level must be in [5,12]");
        if (argc==3 && std::string_view(argv[2])=="--nested") {
            const auto cube=mesh::SurfaceMesh(argv[1]).geometry();
            for (bool sized:{false,true}) nested(devices,cube,sized);
        }
        else if (argc==3 && std::string_view(argv[2])=="--wide-seam") wideSeam(devices,argv[1]);
        else if (door) scaledGate(devices,argv[1],argv[2],level);
        else if (pair || sizedPair) separatedBodies(devices,argv[1],argv[2],level,sizedPair);
        else if (tips || sizedTips) tail(devices,argv[1],std::stoi(argv[2]),level,sizedTips,true);
        else if (connected || sizedTail) tail(devices,argv[1],std::stoi(argv[2]),level,sizedTail);
        else run(devices,argv[1],argc>=3 ? argv[2] : "1m",argc>=3 ? level : 0,argc==5);
        std::cout<<"window checks passed on "<<n<<" devices\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
