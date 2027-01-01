#include "../src/3D/PartitionOps.hpp"
#include "../src/3D/FamilyLinks.hpp"
#include "../src/3D/SplitClosure.hpp"
#include "../src/3D/WindowSeam.hpp"
#include "../src/mpi/RankFaces.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace {
using namespace octree;
using namespace octree::partition;
unsigned fans=0,wrapped=0,remoteSplits=0,migrations=0,missingQuadrants=0;
void check(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}

struct Forest {
    OcTreeHostData data;
    OcTreeDeviceView view(const GridGeometry& g) const {
        return {data.codes.data(),data.levels.data(),data.flags.data(),nullptr,unsigned(data.codes.size()),g};
    }
    void emit(MortonCode c,Level level,bool cut) {
        data.codes.push_back(c);
        data.levels.push_back(level);
        data.flags.push_back(cut ? LeafSurface : 0);
    }
    void refine(const GridGeometry& g,MortonCode c,Level l) {
        // An asymmetric closed shell spanning the root partition.
        unsigned u[3];
        morton::decode(c,u[0],u[1],u[2]);
        const auto h=cellUnits(g,l);
        bool inside=true,hit=true;
        for (int d=0;d<3;d++) {
            const unsigned lo=(d==2 ? 1 : g.unitCount[d]/4);
            const unsigned hi=d==2 && g.rootCount[0]==2 ? 8 : g.unitCount[d]*3/4;
            hit &= u[d]<hi && u[d]+h>lo;
            inside &= u[d]>lo && u[d]+h<hi;
        }
        const bool cut=hit && !inside;
        if (cut && l<g.unitLevel)
            for (unsigned j=0;j<8;++j) refine(g,childCode(g,c,l,j),l+1);
        else emit(c,l,cut);
    }
};

struct DSU {
    std::vector<unsigned> parent;
    explicit DSU(unsigned n):parent(n) {std::iota(parent.begin(),parent.end(),0u);}
    unsigned get(unsigned i) {
        while (parent[i]!=i) {parent[i]=parent[parent[i]]; i=parent[i];}
        return i;
    }
    void join(unsigned a,unsigned b) {
        a=get(a); b=get(b);
        parent[std::max(a,b)]=std::min(a,b);
    }
};

// Reconstruct the device's three contacts per leaf. Compare *all*
// components with the unit raster, including ones never reached by a seed.
void checkFamilies(OcTreeDeviceView t,Range range,DSU& local,unsigned offset) {
    DSU groups(t.count);
    std::vector<unsigned> masks(t.count);
    std::vector<MortonCode> keys(t.count,UINT64_MAX);
    for (unsigned i=0;i<t.count;++i) if (t.levels[i]>kBaseLevel && !(t.flags[i]&LeafSurface)) {
        const family::Child child(t.codes[i],3*(t.grid.unitLevel-t.levels[i]));
        const auto slot=child.first(t,i,1);
        const auto key=child.base|(MortonCode{1}<<child.shift);
        check(slot<t.count && t.codes[slot]==key && (keys[slot]==UINT64_MAX || keys[slot]==key),
              "invalid sibling mask slot");
        keys[slot]=key;
        masks[slot]|=1u<<child.octant;
    }
    for (unsigned i=0;i<t.count;++i) if (!(t.flags[i]&LeafSurface)) {
        const auto l=t.levels[i];
        if (l>kBaseLevel) {
            const family::Child child(t.codes[i],3*(t.grid.unitLevel-l));
            const auto q=family::leader(masks.at(child.first(t,i,1)),child.octant);
            const auto parent=child.first(t,i,q);
            check(parent<=i && t.levels[parent]==l && !(t.flags[parent]&LeafSurface),"invalid family leader");
            groups.join(i,parent);
        }
        unsigned u[3];
        morton::decode(t.codes[i],u[0],u[1],u[2]);
        for (unsigned a=0;a<3;++a)
            groups.join(i,family::contact(t,range,i,u,cellUnits(t.grid,l),l,a));
    }
    for (unsigned i=0;i<t.count;++i)
        check(groups.get(i)+offset==local.get(i+offset),"compressed components differ from raster");
}

void siblingMasks() {
    for (unsigned mask=0;mask<256;++mask) {
        DSU connected(8);
        for (unsigned i=0;i<8;++i) for (unsigned j=0;j<i;++j)
            if (mask&(1u<<i) && mask&(1u<<j) && std::popcount(i^j)==1) connected.join(i,j);
        for (unsigned i=0;i<8;++i) if (mask&(1u<<i))
            check(family::leader(mask,i)==connected.get(i),"wrong open octant connectivity");
    }

    // Three choices per child: open, closed or split. A split child
    // displaces subsequent siblings and can share its start with a leaf
    // another level down. Compare against all faces in a 4x4x4 raster.
    GridGeometry g;
    g.unitLevel=3;
    for (auto& n:g.unitCount) n=4;
    for (unsigned config=0;config<6561;++config) {
        Forest cells;
        unsigned raster[64];
        unsigned remaining=config;
        for (unsigned q=0;q<8;++q,remaining/=3) {
            const auto state=remaining%3;
            const auto first=unsigned(cells.data.codes.size());
            if (state<2) cells.emit(q*8,2,state!=0);
            for (unsigned sub=0;sub<8;++sub) {
                const auto key=q*8+sub;
                if (state==2) cells.emit(key,3,((sub+q+config)%3)==0);
                raster[key]=first+(state==2 ? sub : 0);
            }
        }
        const auto t=cells.view(g);
        DSU reference(t.count);
        for (unsigned key=0;key<64;++key) {
            const auto i=raster[key];
            if (t.flags[i]) continue;
            unsigned u[3];
            morton::decode(key,u[0],u[1],u[2]);
            for (int a=0;a<3;++a) if (u[a]<3) {
                ++u[a];
                const auto j=raster[morton::encode(u[0],u[1],u[2])];
                --u[a];
                if (!t.flags[j]) reference.join(i,j);
            }
        }
        checkFamilies(t,{0,63},reference,0);
    }
}

// The central root is the active region. Its six faces are conforming
// while all twelve edge neighbors can independently be a level coarser.
void windowInterface() {
    GridGeometry g;
    g.unitLevel=4;
    for (int a=0;a<3;++a) {
        g.rootCount[a]=3;
        g.unitCount[a]=24;
    }
    const RootWindow3D w{{1,1,1},{2,2,2}};
    auto inside=divide(g,1,&w),outside=divide(g,1,&w,true);
    WindowSeam seam;
    seam.outside=outside.ranges;
    seam.frozen.resize(1);
    auto& shell=seam.frozen[0].leaves;
    for (auto code:outside.codes) {
        unsigned x,y,z;
        morton::decode(code,x,y,z);
        const bool face=(x==8)+(y==8)+(z==8)==2;
        if (!face) shell.push_back({code,unsigned(shell.size()),1,0,mesh::FLUID_ZONE});
        else for (unsigned j=0;j<8;++j)
            shell.push_back({childCode(g,code,1,j),unsigned(shell.size()),2,0,mesh::FLUID_ZONE});
    }
    std::vector<Border> edge(1);
    for (unsigned j=0;j<8;++j) {
        edge[0].leaves.push_back({childCode(g,inside.codes[0],1,j),j,2,0,0});
        edge[0].labels.push_back(13);
    }
    auto join=[&] {
        std::vector<Border> ranks(1);
        seam.connect(g,inside.ranges,edge,ranks);
        const auto result=stitch(g,inside.ranges,ranks);
        seam.resolve(ranks,result);
        return result[0].fluidLabels;
    };
    auto invalid=[&] {
        try {join();}
        catch (const WindowInvalidated&) {return true;}
        return false;
    };
    check(join()==std::vector<unsigned>{13} && seam.rows[0][0].size()==24,"open window contact");
    edge[0].leaves.front().flags=LeafSurface;
    check(invalid(),"missing CUT edge split was accepted");
    // An intermediate CUT can disappear at the contact edge after it
    // splits. Its request on this round must still reach the other side.
    seam.waveRanges=outside.ranges;
    seam.waves={seam.frozen};
    auto permitted=[&](const Border& interior,const Border& exterior) {
        Forest cells;
        std::vector<std::uint8_t> split;
        for (const auto& x:interior.leaves) {
            cells.emit(x.code,x.level,x.flags&LeafSurface);
            split.push_back((x.flags&WindowSeam::splitting)!=0);
        }
        const WaveGuard guard{exterior.leaves.data(),unsigned(exterior.leaves.size())};
        for (auto inner:{false,true}) for (auto x:inner ? interior.leaves : exterior.leaves)
            if (!guard.check(cells.view(g),inside.ranges[0],split.data(),x.code,x.level,
                             x.flags&LeafSurface,inner)) return false;
        return true;
    };
    seam.indexWaves(1);
    check(seam.waveEnds.empty(),"ignored wave storage bound");
    seam.indexWaves(shell.size()*sizeof(HaloLeaf3D));
    check(seam.waveEnds==std::vector<unsigned>{unsigned(shell.size())},"wave storage off by one");
    edge[0].leaves.front().flags|=WindowSeam::splitting;
    auto parent=edge;
    bool rejected=false;
    try {seam.verifyWave(g,inside.ranges,parent,0,false);}
    catch (const WindowInvalidated&) {rejected=true;}
    check(rejected && !permitted(parent[0],seam.waves[0][0]),"missed a transient CUT edge demand");
    for (auto& x:seam.waves[0][0].leaves) if (x.level==1) x.flags=WindowSeam::splitting;
    seam.verifyWave(g,inside.ranges,parent,0,false);
    check(permitted(parent[0],seam.waves[0][0]),"rejected a scheduled split");
    auto coarse=edge;
    auto& fine=edge[0];
    const auto key=fine.leaves.front().code;
    fine.leaves.erase(fine.leaves.begin());
    fine.labels.resize(15,13);
    for (unsigned i=8;i--;) fine.leaves.insert(fine.leaves.begin(),
        HaloLeaf3D{childCode(g,key,2,i),i,3,std::uint8_t(i==7 ? LeafSurface : 0),0});
    for (unsigned i=0;i<fine.leaves.size();++i) fine.leaves[i].local=i;
    // Final geometry alone would have accepted the missing earlier split.
    check(join()==std::vector<unsigned>{13},"final fan unexpectedly invalid");
    seam.waves={seam.frozen};
    seam.verifyWave(g,inside.ranges,edge,1,true);
    check(permitted(edge[0],seam.frozen[0]),"rejected a valid fine boundary");
    // An idle inside can still receive a request from a later exterior
    // wave. Check the reverse direction, including unequal round counts.
    std::vector<Border> idle(1);
    idle[0].leaves.push_back({inside.codes[0],0,1,0,0});
    seam.waves.push_back(seam.frozen);
    for (auto& x:seam.waves.back()[0].leaves)
        if (x.code==morton::encode(4,8,8)) x.flags=LeafSurface;
    seam.verifyWave(g,inside.ranges,idle,0,false);
    rejected=false;
    try {seam.verifyWave(g,inside.ranges,idle,0,true);}
    catch (const WindowInvalidated&) {rejected=true;}
    check(rejected && permitted(idle[0],seam.waves[0][0]) && !permitted(idle[0],seam.waves[1][0]),
          "missed a late exterior CUT after local convergence");
    // Compare the two directional device predicates to the independent
    // host walk for varying split and CUT masks, including unequal depths.
    seam.waves.resize(1);
    for (unsigned m=0;m<256;++m) {
        auto test=m%3==0 ? idle : m%3==1 ? coarse : edge;
        for (auto& x:test[0].leaves)
            x.flags=((m>>(x.local%8))&1 ? LeafSurface : 0)|
                    ((m>>((x.local+1)%8))&1 ? WindowSeam::splitting : 0);
        auto& exterior=seam.waves[0][0];
        for (auto& x:exterior.leaves)
            x.flags=((m>>((x.local+3)%8))&1 ? LeafSurface : 0)|
                    ((m>>((x.local+5)%8))&1 ? WindowSeam::splitting : 0);
        bool expected=true;
        try {seam.verifyWave(g,inside.ranges,test,0,true);}
        catch (const WindowInvalidated&) {expected=false;}
        check(permitted(test[0],exterior)==expected,"host and device seam decisions differ");
    }
    edge=std::move(coarse);
    edge[0].leaves.front().flags=0;
    seam.frozen[0].labels.assign(shell.size(),5);
    for (auto& leaf:shell) leaf.zone=mesh::GEOM_ZONE;
    check(join().empty(),"unseeded exterior supplied fluid");
    for (auto& leaf:shell) if (leaf.level==2) {
        unsigned x,y,z;
        morton::decode(leaf.code,x,y,z);
        if (x==4 && y==8 && z==8) leaf.zone=mesh::FLUID_ZONE;
    }
    edge[0].labels.back()=42;
    check(join()==std::vector<unsigned>({13,42}) && seam.pending==std::vector<unsigned>{5},
          "missed return path through the exterior");
    for (auto& leaf:shell) leaf.zone=mesh::GEOM_ZONE;
    check(join().empty() && seam.pending.empty(),"closing the path retained an old connection");

    // Two otherwise disjoint branches and a third sealed component.
    // Only components touching a window face need a mutable group.
    std::vector<Border> ranks(1),contact(1);
    ranks[0].seeds={3};
    contact[0].leaves.resize(4);
    contact[0].labels={3,18,18,19};
    const auto result=stitch(g,inside.ranges,ranks,{},contact);
    check(result[0].groups.size()==2 && contact[0].leaves[0].zone==mesh::FLUID_ZONE &&
          contact[0].labels[1]==contact[0].labels[2] && contact[0].labels[1]!=contact[0].labels[3],
          "incorrect component contraction");
    ranks[0].through={{3,1},{5,1},{5,7},{8,7},{9,12}};
    check(stitch(g,inside.ranges,ranks)[0].fluidLabels==std::vector<unsigned>({3,5,8}),
          "wrong transitive component reachability");
}

std::vector<Forest> bottomUp(const GridGeometry& g,const Roots& roots,const std::vector<Forest>& trees,
                             Level limit) {
    check(closure::supported(g,limit),"split key too narrow");
    std::vector<std::set<MortonCode>> remote(trees.size());
    for (const auto& tree:trees) {
        // Derive each source's complete demands before the single exchange.
        std::set<MortonCode> known;
        std::vector<MortonCode> todo;
        auto put=[&](MortonCode key) {if (known.insert(key).second) todo.push_back(key);};
        const auto t=tree.view(g);
        for (unsigned i=0;i<t.count;++i) closure::seed(t,roots.region,i,put);
        for (unsigned i=0;i<todo.size();++i) closure::ascend(g,roots.region,limit,todo[i],put);
        for (auto key:known) remote[owner(roots.ranges,key)].insert(key);
    }
    std::vector<Forest> result(trees.size());
    for (unsigned r=0;r<trees.size();++r) {
        const std::vector<MortonCode> keys(remote[r].begin(),remote[r].end());
        closure::Layout layout{trees[r].view(g),roots.ranges[r],limit,roots.codes.data()+roots.first[r],
            roots.first[r+1]-roots.first[r],keys.data(),unsigned(keys.size())};
        auto& v=result[r].data;
        const auto n=layout.rootCount+7*keys.size();
        v.codes.assign(n,UINT64_MAX);
        v.levels.assign(n,0);
        v.flags.assign(n,255);
        const closure::Output out{v.codes.data(),v.levels.data(),v.flags.data()};
        for (unsigned i=0;i<layout.rootCount;++i) layout.emitRoot(i,out);
        for (unsigned i=0;i<layout.count;++i) layout.emitRun(i,out);
    }
    return result;
}

using Pair=std::tuple<unsigned,unsigned,unsigned>;

void deep(unsigned axes,Level limit) {
    GridGeometry g;
    g.periodic=PeriodicAxes(axes);
    g.unitLevel=20;
    const unsigned h=unitsPerRoot(g);
    for (int d=0;d<3;++d) {
        g.rootCount[d]=4;
        g.unitCount[d]=4*h;
    }
    check(!closure::supported(g,20),"level would overlap Morton digits");
    const auto plan=divide(g,8);
    Forest full;
    std::vector<Forest> parts(8);
    for (const auto root:plan.codes) {
        // Follow selected paths through many scales. Include corners
        // shared by eight ranks, periodic seams and uncut terminal groups.
        const auto rank=owner(plan.ranges,root);
        const auto last=lastDescendant(g,root,1);
        unsigned u[3];
        morton::decode(root,u[0],u[1],u[2]);
        const bool middle=u[0]==h && u[1]==h && u[2]==h;
        const auto target=root==0 ? root : middle || rank==7 ? last :
            root+((root/17+axes*9749ull)&(last-root));
        const auto depth=middle || root==0 || rank==7 ? limit : rank==3 ? 3 : 1;
        auto path=[&](auto&& self,MortonCode code,Level l)->void {
            const bool directed=code<=target && target<=lastDescendant(g,code,l);
            if (directed && l<depth) {
                for (unsigned i=0;i<8;++i) self(self,childCode(g,code,l,i),l+1);
            } else {
                const bool cut=directed && l==limit;
                full.emit(code,l,cut);
                parts[rank].emit(code,l,cut);
            }
        };
        path(path,root,kBaseLevel);
    }
    const auto direct=bottomUp(g,plan,parts,limit);
    for (unsigned round=0;round<=2u*limit;++round) {
        const auto t=full.view(g);
        std::vector<unsigned> bits((t.count+31)/32);
        for (unsigned i=0;i<t.count;++i)
            mark(t,{0,lastDescendant(g,plan.codes.back(),1)},t.codes[i],t.levels[i],t.flags[i],bits.data());
        if (std::all_of(bits.begin(),bits.end(),[](auto v){return !v;})) {
            unsigned pos=0;
            for (auto& p:direct) {
                const auto v=p.view(g);
                for (unsigned i=0;i<v.count;++i,++pos)
                    check(pos<t.count && t.codes[pos]==v.codes[i] && t.levels[pos]==v.levels[i] &&
                          t.flags[pos]==v.flags[i],"deep closure differs from wave balance");
            }
            check(pos==t.count,"deep closure lost leaves");
            return;
        }
        Forest next;
        for (unsigned i=0;i<t.count;++i) {
            if ((bits[i/32]>>(i%32))&1) {
                check(!t.flags[i],"split deep CUT");
                for (unsigned c=0;c<8;++c) next.emit(childCode(g,t.codes[i],t.levels[i],c),t.levels[i]+1,false);
            } else next.emit(t.codes[i],t.levels[i],t.flags[i]);
        }
        full=std::move(next);
    }
    throw std::runtime_error("deep wave comparison did not converge");
}

void sharedShell() {
    GridGeometry g;
    g.unitLevel=4;
    for (int a=0;a<3;++a) {
        g.rootCount[a]=a ? 5 : 9;
        g.unitCount[a]=8*g.rootCount[a];
    }
    const WindowBlock pair[]={{g,{{1,1,1},{4,4,4}}},{g,{{5,1,1},{8,4,4}}}};
    auto plan=divide(g,4,pair,true);
    Subdomain exterior{pair,true,{}};
    selectShell(g,plan,exterior);
    // This gap is one root thick. The outer shells cover the entire
    // complement and have a common 5x5 slab which must be stored once.
    std::vector<MortonCode> keys;
    for (const auto& row:exterior.shell) for (const auto& cell:row) keys.push_back(cell.code);
    std::sort(keys.begin(),keys.end());
    check(keys==plan.codes && keys.size()==171,"incomplete or repeated exterior shell");
    for (unsigned x:{3,4}) {
        const WindowBlock bad[]={pair[0],{g,{{x,1,1},{8,4,4}}}};
        bool rejected=false;
        try {divide(g,4,bad,false);}
        catch (const std::invalid_argument&) {rejected=true;}
        check(rejected,"accepted touching root windows");
    }
}

void checkPackets() {
    GridGeometry grid;
    grid.rootCount[0]=2;
    grid.unitLevel=4;
    grid.unitCount[0]=16;
    grid.unitCount[1]=grid.unitCount[2]=8;
    grid.periodic=PeriodicAxes::X;
    const auto roots=divide(grid,2);
    Border a,b;
    a.leaves.push_back({roots.codes[0],0,1,0,0});
    b.leaves.push_back({roots.codes[1],UINT32_MAX-1,1,0,0});
    a.labels={0};
    b.labels={UINT32_MAX-2};
    b.seeds=b.labels;
    RankFaces left(grid,roots.ranges,0,a),right(grid,roots.ranges,1,b);
    RankFaces::Packets toLeft(2),toRight(2);
    toLeft[1]=right.describe()[0];
    toRight[0]=left.describe()[1];
    auto reject=[&](RankFaces::Packets broken) {
        RankFaces trial(grid,roots.ranges,0,a);
        try {trial.match(broken);}
        catch (const std::logic_error&) {return;}
        throw std::runtime_error("invalid MPI descriptions accepted");
    };
    auto broken=toLeft;
    broken[1].pop_back();
    reject(broken);
    broken[1].assign(5,255);
    reject(broken);
    broken=toLeft;
    broken[1].push_back(0);
    reject(broken);
    left.match(toLeft);
    auto starts=right.match(toRight);
    toLeft[1]=starts[0];
    auto graph=right.links();
    graph.insert(graph.end(),left.links().begin(),left.links().end());
    const auto ok=left.finish(toLeft,graph);
    check(ok.faces.size()==2 && ok.ghosts.size()==1 && ok.ghosts[0].local==UINT32_MAX-1 &&
          ok.ghosts[0].zone==mesh::FLUID_ZONE && ok.fluidLabels==a.labels,
          "large MPI indices or periodic duplicate");
    a.leaves[0].level=2;
    RankFaces gap(grid,roots.ranges,0,a);
    try {gap.describe();}
    catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("partial root face accepted");
}

void verifyExchange(GridGeometry grid,const std::vector<Range>& ranges,
                    const std::vector<Border>& border,const std::vector<Stitch>& expected) {
    const unsigned n=border.size();
    std::vector<RankFaces> sides;
    std::vector<RankFaces::Packets> descriptions,starts;
    std::vector<RankFaces::Link> graph;
    for (unsigned r=0;r<n;++r) {
        sides.emplace_back(grid,ranges,r,border[r]);
        descriptions.push_back(sides.back().describe());
    }
    auto exchange=[&](const auto& all,unsigned r) {
        RankFaces::Packets input;
        for (auto& row:all) input.push_back(row.at(r));
        return input;
    };
    for (unsigned r=0;r<n;++r) {
        starts.push_back(sides[r].match(exchange(descriptions,r)));
        const auto& links=sides[r].links();
        graph.insert(graph.end(),links.begin(),links.end());
    }
    for (unsigned r=0;r<n;++r) {
        const auto result=sides[r].finish(exchange(starts,r),graph);
        const auto& ref=expected[r];
        check(result.fluidLabels==ref.fluidLabels && result.faces.size()==ref.faces.size() &&
              result.ghosts.size()==ref.ghosts.size(),"neighbor exchange shape");
        for (unsigned i=0;i<ref.faces.size();++i) {
            const auto a=result.faces[i],b=ref.faces[i];
            check(a.local==b.local && a.reverse==b.reverse && a.peer==b.peer && a.direction==b.direction &&
                  a.quadrant==b.quadrant && a.owner==b.owner && a.periodic==b.periodic,"neighbor exchange face");
            const auto x=result.ghosts.at(a.ghost),y=ref.ghosts.at(b.ghost);
            check(x.local==y.local && x.code==y.code && x.flags==y.flags && x.level==y.level &&
                  x.zone==y.zone,"neighbor exchange ghost");
        }
    }
}

void verify(unsigned ranks,unsigned axes,unsigned nx,unsigned ny,unsigned nz,
            bool uniform=false,bool weighted=false,std::span<const RootWindow3D> windows={},bool exterior=false) {
    GridGeometry g;
    g.periodic=PeriodicAxes(axes);
    g.unitLevel=4;
    unsigned shape[]={nx,ny,nz};
    std::size_t size=1;
    for (int a=0;a<3;++a) {
        g.origin[a]=-2.5+a;
        g.rootSize[a]=.5*(a+1);
        g.upper[a]=g.origin[a]+g.rootSize[a]*shape[a];
        g.rootCount[a]=shape[a];
        g.unitCount[a]=shape[a]*8;
        size*=g.unitCount[a];
    }
    std::vector<WindowBlock> blocks;
    for (const auto& w:windows) blocks.emplace_back(g,w);
    auto roots=divide(g,ranks,blocks,exterior);
    std::vector<Forest> trees(ranks);
    std::vector<unsigned> weights;
    for (auto code:roots.codes) {
        auto& t=trees[owner(roots.ranges,code)];
        const auto before=t.data.codes.size();
        if (uniform) t.emit(code,1,false);
        else t.refine(g,code,1);
        weights.push_back(t.data.codes.size()-before);
    }
    if (weighted) {
        const auto move=rebalance(roots,g,weights);
        migrations+=move.moved>0;
        auto copy=trees;
        for (unsigned r=0;r<ranks;++r) {
            if (move.incoming[r].empty()) continue;
            trees[r]={};
            for (auto slice:move.incoming[r]) {
                const auto& v=copy[slice.source].data;
                for (unsigned i=slice.first;i<slice.first+slice.count;++i) {
                    check(owner(roots.ranges,v.codes.at(i))==r,"misrouted migration");
                    trees[r].emit(v.codes[i],v.levels.at(i),v.flags.at(i));
                }
            }
        }
    }
    const auto direct=bottomUp(g,roots,trees,g.unitLevel);
    for (unsigned pass=0;pass<8;++pass) {
        std::vector<std::uint64_t> offsets{0};
        std::vector<unsigned> rank;
        for (unsigned r=0;r<ranks;++r) {
            const auto n=trees[r].data.codes.size();
            offsets.push_back(offsets.back()+n);
            rank.insert(rank.end(),n,r);
        }
        const unsigned total=offsets.back();
        std::vector<Border> border(ranks);
        std::vector<unsigned> raster(size,UINT32_MAX);
        std::vector<unsigned> cut(total),levels(total),expected(total);
        auto slot=[&](int x,int y,int z) {
            return (z*g.unitCount[1]+y)*g.unitCount[0]+x;
        };
        for (unsigned r=0;r<ranks;++r) {
            const auto t=trees[r].view(g);
            border[r].isolated=roots.peers[r].empty();
            for (unsigned i=0;i<t.count;++i) {
                auto id=i+offsets[r];
                cut[id]=t.flags[i];
                levels[id]=t.levels[i];
                if (exportLeaf(t,roots.ranges[r],i,true))
                    border[r].leaves.push_back({t.codes[i],i,t.levels[i],t.flags[i],0});
                unsigned u[3];
                morton::decode(t.codes[i],u[0],u[1],u[2]);
                auto h=cellUnits(g,t.levels[i]);
                for (unsigned z=u[2];z<u[2]+h;++z)
                    for (unsigned y=u[1];y<u[1]+h;++y)
                        for (unsigned x=u[0];x<u[0]+h;++x) {
                            auto& cell=raster.at(slot(x,y,z));
                            check(cell==UINT32_MAX,"overlap");
                            cell=id;
                        }
            }
        }
        // Independently enumerate unit face and edge contacts without
        // Morton predecessors, parent-side shortcuts or octree probes.
        DSU local(total),full(total);
        std::set<Pair> interfaces;
        for (int z=0;z<int(g.unitCount[2]);++z)
        for (int y=0;y<int(g.unitCount[1]);++y)
        for (int x=0;x<int(g.unitCount[0]);++x) {
            const unsigned i=raster[slot(x,y,z)];
            if (!windows.empty()) {
                const unsigned root[]={unsigned(x)/8,unsigned(y)/8,unsigned(z)/8};
                bool inside=false;
                for (const auto& w:windows) {
                    bool match=true;
                    for (unsigned d=0;d<3;++d)
                        match &= root[d]>=w.begin[d] && root[d]<w.end[d];
                    inside|=match;
                }
                if (inside==exterior) {
                    check(i==UINT32_MAX,"gap in the Morton sequence was filled");
                    continue;
                }
            }
            check(i!=UINT32_MAX,"gap");
            for (int dz=-1;dz<=1;++dz)
            for (int dy=-1;dy<=1;++dy)
            for (int dx=-1;dx<=1;++dx) {
                const auto dist=std::abs(dx)+std::abs(dy)+std::abs(dz);
                if (dist==0 || dist==3 || (dist==2 && !cut[i])) continue;
                int p[]={x+dx,y+dy,z+dz};
                bool outside=false;
                for (int a=0;a<3;++a) {
                    const int n=g.unitCount[a];
                    if (p[a]>=0 && p[a]<n) continue;
                    if (!(axes&(1<<a))) outside=true;
                    p[a]=(p[a]+n)%n;
                }
                if (outside) continue;
                auto j=raster[slot(p[0],p[1],p[2])];
                if (j==UINT32_MAX) continue;
                if ((dist==1 && levels[j]+1<levels[i]) ||
                    (cut[i] && !cut[j] && levels[j]<levels[i])) expected[j]=1;
                if (dist!=1) continue;
                if (!cut[i] && !cut[j]) {
                    full.join(i,j);
                    if (rank[i]==rank[j]) local.join(i,j);
                }
                if (rank[i]!=rank[j])
                    interfaces.emplace(i,j,dx ? (dx>0) : dy ? 2+(dy>0) : 4+(dz>0));
            }
        }
        bool changed=false;
        std::vector<Forest> nextTrees(ranks);
        for (unsigned r=0;r<ranks;++r) {
            const auto t=trees[r].view(g);
            checkFamilies(t,roots.ranges[r],local,offsets[r]);
            std::vector<unsigned> bits((t.count+31)/32);
            for (unsigned i=0;i<t.count;++i)
                mark(t,roots.ranges[r],t.codes[i],t.levels[i],t.flags[i],bits.data());
            const auto initial=bits;
            for (auto peer:roots.peers[r]) {
                const auto other=trees[peer].view(g);
                for (const auto& leaf:border[peer].leaves)
                    if (exportLeaf(other,roots.ranges[r],leaf.local))
                        mark(t,roots.ranges[r],leaf.code,leaf.level,leaf.flags,bits.data());
            }
            Forest next;
            for (unsigned i=0;i<t.count;++i) {
                const auto split=(bits[i/32]>>(i%32))&1;
                if (split && !(initial[i/32]&(1u<<(i%32)))) ++remoteSplits;
                check(split==expected[i+offsets[r]],"split mask differs from raster");
                if (split) {
                    check(!t.flags[i],"split CUT");
                    changed=true;
                    for (unsigned k=0;k<8;++k)
                        next.emit(childCode(g,t.codes[i],t.levels[i],k),t.levels[i]+1,false);
                } else next.emit(t.codes[i],t.levels[i],t.flags[i]);
            }
            nextTrees[r]=std::move(next);
        }
        if (changed) {trees.swap(nextTrees); continue;}
        for (unsigned r=0;r<ranks;++r)
            check(direct[r].data.codes==trees[r].data.codes && direct[r].data.levels==trees[r].data.levels &&
                  direct[r].data.flags==trees[r].data.flags,"split closure differs from raster balance");
        for (unsigned r=0;r<ranks;++r)
            for (const auto& leaf:border[r].leaves)
                border[r].labels.push_back(local.get(offsets[r]+leaf.local)-offsets[r]);
        border[0].seeds.push_back(local.get(0));
        const auto merged=stitch(g,roots.ranges,border);
        verifyExchange(g,roots.ranges,border,merged);
        std::vector<PartitionView3D> views(ranks);
        for (unsigned r=0;r<ranks;++r) {
            const auto& m=merged[r];
            const auto t=trees[r].view(g);
            for (unsigned i=0;i<t.count;++i) if (!t.flags[i]) {
                const auto id=i+offsets[r];
                check(std::binary_search(m.fluidLabels.begin(),m.fluidLabels.end(),local.get(id)-offsets[r])==
                      (full.get(id)==full.get(0)),"disconnected fluid");
            }
            views[r]={g,t.codes,t.levels,t.flags,nullptr,m.ghosts.data(),m.faces.data(),
                      t.count,unsigned(m.ghosts.size()),unsigned(m.faces.size()),r,
                      offsets[r],ranks==2 ? offsets[1-r] : UINT64_MAX,offsets.data(),ranks};
        }
        bool testedGap=false;
        for (auto v:views) {
            std::set<std::uint64_t> unique;
            for (unsigned i=0;i<v.faceCount;++i) {
                auto a=v.faces[i];
                check(std::binary_search(roots.peers[v.rank].begin(),roots.peers[v.rank].end(),a.peer),
                      "undiscovered peer");
                const auto& peer=views.at(a.peer);
                const auto b=merged[a.peer].faces.at(a.reverse);
                const auto row=v.interface(a.local,a.direction);
                check(row.first<=i && row.first+row.count>i && row.count==(a.owner && a.quadrant!=4 ? 4u:1u),
                      "interface row");
                check(b.reverse==i && b.peer==v.rank && a.owner!=b.owner && a.direction==(b.direction^1),
                      "reverse");
                check(v.key(a)==peer.key(b),"face key");
                const auto gid=v.remoteId(a);
                unique.insert(gid);
                check(gid==peer.base+b.local && peer.remoteId(b)==v.base+a.local,"ghost global ID");
                check(interfaces.erase({unsigned(v.base)+a.local,unsigned(gid),a.direction})==1,"extra pair");
                const auto box=v.rectangle(a),other=peer.rectangle(b);
                for (int d=0;d<3;++d) {
                    const double shift=d==a.direction/2 ? a.shift(g) : 0;
                    check(box.lo[d]==other.lo[d]+shift && box.hi[d]==other.hi[d]+shift,"shifted rectangle");
                }
                check(a.shift(g)==-b.shift(g),"reverse shift");
                if (a.periodic && a.owner) ++wrapped;
                if (a.quadrant!=4 && a.owner) {
                    ++fans;
                    unsigned u[3];
                    morton::decode(peer.codes[b.local],u[0],u[1],u[2]);
                    const auto h=cellUnits(g,peer.levels[b.local]);
                    unsigned q=0,bit=1;
                    for (int d=0;d<3;++d) if (d!=a.direction/2) {
                        if (u[d]&h) q|=bit;
                        bit*=2;
                    }
                    check(q==a.quadrant,"quadrant");
                    if (!testedGap && q==2) {
                        // Keep valid, sorted neighbors on both sides of a
                        // hole in the middle of a four-way hanging face.
                        auto broken=border;
                        auto& side=broken.at(a.peer);
                        const auto it=std::lower_bound(side.leaves.begin(),side.leaves.end(),b.local,
                            [](const HaloLeaf3D& leaf,unsigned k){return leaf.local<k;});
                        check(it!=side.leaves.end() && it->local==b.local,"missing fixture leaf");
                        side.labels.erase(side.labels.begin()+(it-side.leaves.begin()));
                        side.leaves.erase(it);
                        try {stitch(g,roots.ranges,broken);}
                        catch (const std::invalid_argument&) {testedGap=true;}
                        check(testedGap,"accepted incomplete hanging face");
                        ++missingQuadrants;
                    }
                }
            }
            check(unique.size()==v.ghostCount,"duplicate or unused ghosts");
        }
        check(interfaces.empty(),"missing cross-partition faces");
        if (border[0].leaves.empty()) {
            check(border[0].isolated && windows.size()>1,"unexpected empty border");
            border[0].isolated=false;
        }
        border[0].leaves.clear();
        border[0].labels.clear();
        try {stitch(g,roots.ranges,border);}
        catch (const std::invalid_argument&) {return;}
        throw std::runtime_error("missing ghosts accepted");
    }
    throw std::runtime_error("balance did not terminate");
}
}

int main() {
    try {
        unsigned cases=0;
        windowInterface();
        checkPackets();
        sharedShell();
        siblingMasks();
        for (unsigned axes=0;axes<8;++axes) for (Level limit:{8,9,19}) deep(axes,limit);
        std::cout<<"24 deep closure comparisons passed\n";
        const RootWindow3D window[]={{{1,1,1},{3,3,3}}};
        const RootWindow3D pair[]={window[0],{{5,1,1},{7,3,3}}};
        for (unsigned ranks:{2,3,4}) for (unsigned axes=0;axes<8;++axes)
            for (bool exterior:{false,true}) {
                verify(ranks,axes,4,4,4,false,true,window,exterior);
                verify(ranks,axes,8,4,4,false,true,pair,exterior);
                cases+=2;
            }
        for (unsigned ranks:{2,3,4,5,8,12}) {
            for (unsigned axes=0;axes<8;++axes) {
                verify(ranks,axes,3,2,2); ++cases;
                verify(ranks,axes,3,2,2,false,true); ++cases;
                if (ranks<=4) {verify(ranks,axes,4,1,1); ++cases;}
                if (ranks<=8) {verify(ranks,axes,2,2,2); ++cases;}
                if (ranks==2) {verify(ranks,axes,1,1,2,true); ++cases;}
            }
        }
        std::cout<<cases<<" CPU comparisons, hanging patches "<<fans<<", periodic "<<wrapped
                 <<", remote splits "<<remoteSplits<<", changed layouts "<<migrations<<'\n';
        check(fans && wrapped && remoteSplits && migrations && missingQuadrants,"missing interface coverage");
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
