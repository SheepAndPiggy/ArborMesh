#include "../src/3D/PartitionOps.hpp"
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
unsigned fans=0,wrapped=0,remoteSplits=0;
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

using Pair=std::tuple<unsigned,unsigned,unsigned>;
void verify(unsigned axes,unsigned nx,unsigned ny,unsigned nz,bool uniform=false) {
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
    const auto roots=divide(g);
    std::array<Forest,2> trees;
    for (auto code:roots.codes) {
        auto& t=trees[roots.ranges[1].owns(code)];
        if (uniform) t.emit(code,1,false);
        else t.refine(g,code,1);
    }
    for (unsigned pass=0;pass<8;++pass) {
        const unsigned base=trees[0].data.codes.size(),total=base+trees[1].data.codes.size();
        std::array<Border,2> border;
        std::vector<unsigned> raster(size,UINT32_MAX);
        std::vector<unsigned> cut(total),levels(total),expected(total);
        auto slot=[&](int x,int y,int z) {
            return (z*g.unitCount[1]+y)*g.unitCount[0]+x;
        };
        for (unsigned r=0;r<2;++r) {
            const auto t=trees[r].view(g);
            for (unsigned i=0;i<t.count;++i) {
                auto id=i+r*base;
                cut[id]=t.flags[i];
                levels[id]=t.levels[i];
                if (exportLeaf(t,roots.ranges[1-r],i))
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
                if ((dist==1 && levels[j]+1<levels[i]) ||
                    (cut[i] && !cut[j] && levels[j]<levels[i])) expected[j]=1;
                if (dist!=1) continue;
                if (!cut[i] && !cut[j]) {
                    full.join(i,j);
                    if ((i<base)==(j<base)) local.join(i,j);
                }
                if (i<base && j>=base)
                    interfaces.emplace(i,j-base,dx ? (dx>0) : dy ? 2+(dy>0) : 4+(dz>0));
            }
        }
        bool changed=false;
        for (unsigned r=0;r<2;++r) {
            const auto t=trees[r].view(g);
            std::vector<unsigned> bits((t.count+31)/32);
            for (unsigned i=0;i<t.count;++i)
                mark(t,roots.ranges[r],t.codes[i],t.levels[i],t.flags[i],bits.data());
            const auto initial=bits;
            for (const auto& leaf:border[1-r].leaves)
                mark(t,roots.ranges[r],leaf.code,leaf.level,leaf.flags,bits.data());
            Forest next;
            for (unsigned i=0;i<t.count;++i) {
                const auto split=(bits[i/32]>>(i%32))&1;
                if (split && !(initial[i/32]&(1u<<(i%32)))) ++remoteSplits;
                check(split==expected[i+r*base],"split mask differs from raster");
                if (split) {
                    check(!t.flags[i],"split CUT");
                    changed=true;
                    for (unsigned k=0;k<8;++k)
                        next.emit(childCode(g,t.codes[i],t.levels[i],k),t.levels[i]+1,false);
                } else next.emit(t.codes[i],t.levels[i],t.flags[i]);
            }
            trees[r]=std::move(next);
        }
        if (changed) continue;
        for (unsigned r=0;r<2;++r)
            for (const auto& leaf:border[r].leaves)
                border[r].labels.push_back(local.get(r*base+leaf.local)-r*base);
        border[0].seeds.push_back(local.get(0));
        const auto merged=stitch(g,roots.ranges,border);
        PartitionView3D views[2];
        for (unsigned r=0;r<2;++r) {
            const auto& labels=merged[r].fluidLabels;
            const auto t=trees[r].view(g);
            for (unsigned i=0;i<t.count;++i) if (!t.flags[i]) {
                const auto id=i+r*base;
                check(std::binary_search(labels.begin(),labels.end(),local.get(id)-r*base)==
                      (full.get(id)==full.get(0)),"disconnected fluid");
            }
            views[r]={g,t.codes,t.levels,t.flags,nullptr,border[1-r].leaves.data(),merged[r].faces.data(),
                      t.count,unsigned(border[1-r].leaves.size()),unsigned(merged[r].faces.size()),r,
                      r*base,(1-r)*base};
        }
        for (unsigned i=0;i<views[0].faceCount;++i) {
            auto a=views[0].faces[i];
            const auto b=merged[1].faces.at(a.reverse);
            const auto row=views[0].interface(a.local,a.direction);
            check(row.first<=i && row.first+row.count>i && row.count==(a.owner && a.quadrant!=4 ? 4u:1u),
                  "interface row");
            check(b.reverse==i && a.owner!=b.owner && a.direction==(b.direction^1),"reverse");
            check(views[0].key(a)==views[1].key(b),"face key");
            check(interfaces.erase({a.local,b.local,a.direction})==1,"extra pair");
            const auto box=views[0].rectangle(a),other=views[1].rectangle(b);
            for (int d=0;d<3;++d) {
                double shift=d==a.direction/2 ? a.shift(g) : 0;
                check(box.lo[d]==other.lo[d]+shift && box.hi[d]==other.hi[d]+shift,"shifted rectangle");
            }
            check(a.shift(g)==-b.shift(g),"reverse shift");
            if (a.periodic) ++wrapped;
            if (a.quadrant!=4) {
                ++fans;
                unsigned u[3];
                auto fine=a.owner ? views[1].codes[b.local] : views[0].codes[a.local];
                morton::decode(fine,u[0],u[1],u[2]);
                const auto h=cellUnits(g,a.owner ? views[1].levels[b.local] : views[0].levels[a.local]);
                unsigned q=0,bit=1;
                for (int d=0;d<3;++d) if (d!=a.direction/2) {
                    if (u[d]&h) q|=bit;
                    bit*=2;
                }
                check(q==a.quadrant,"quadrant");
            }
        }
        check(interfaces.empty(),"missing cross-partition faces");
        check(!border[0].leaves.empty(),"empty border");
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
        for (unsigned axes=0;axes<8;++axes) {
            verify(axes,3,2,2);
            verify(axes,4,1,1);
            verify(axes,2,2,2);
            verify(axes,1,1,2,true);
        }
        std::cout<<"32 CPU comparisons, hanging patches "<<fans<<", periodic "<<wrapped
                 <<", splits requiring remote leaves "<<remoteSplits<<'\n';
        check(fans && wrapped && remoteSplits,"missing interface coverage");
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
