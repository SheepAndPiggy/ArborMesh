#include "WindowSeam.hpp"
#include "OctreeNeighbors.cuh"
#include <algorithm>

namespace octree::partition {
namespace {
struct Side {
    std::span<const Range> ranges;
    std::span<const Border> border;

    std::pair<unsigned,unsigned> find(const GridGeometry& g,MortonCode p) const {
        const auto r=owner(ranges,p);
        const auto& leaves=border[r].leaves;
        auto it=std::upper_bound(leaves.begin(),leaves.end(),p,
            [](MortonCode key,const HaloLeaf3D& x){return key<x.code;});
        if (it==leaves.begin()) throw WindowInvalidated{};
        --it;
        if (p>lastDescendant(g,it->code,it->level)) throw WindowInvalidated{};
        return {r,unsigned(it-leaves.begin())};
    }
};

void checkEdges(const GridGeometry& g,const Side& from,const Side& other) {
    for (const auto& rank:from.border) for (const auto& x:rank.leaves) {
        if (!(x.flags&LeafSurface) || x.level==kBaseLevel) continue;
        unsigned u[3];
        morton::decode(x.code,u[0],u[1],u[2]);
        for (unsigned a=0;a<3;++a) {
            const auto p=edgeProbe(g,u,cellUnits(g,x.level),a);
            if (p==UINT64_MAX || from.ranges.front().region.contains(p)) continue;
            const auto [r,i]=other.find(g,p);
            const auto& y=other.border[r].leaves[i];
            if (y.level<x.level && !(y.flags&LeafSurface)) throw WindowInvalidated{};
        }
    }
}

void checkWave(const GridGeometry& g,const Side& from,const Side& other) {
    for (const auto& rank:from.border) for (const auto& x:rank.leaves) {
        if (x.level==kBaseLevel) continue;
        const bool cut=x.flags&LeafSurface;
        unsigned u[3];
        morton::decode(x.code,u[0],u[1],u[2]);
        const auto h=cellUnits(g,x.level);
        auto check=[&](MortonCode p,bool edge) {
            if (p==UINT64_MAX || from.ranges.front().region.contains(p)) return;
            const auto [r,i]=other.find(g,p);
            const auto& y=other.border[r].leaves[i];
            if (y.level>=x.level || (y.flags&WindowSeam::splitting)) return;
            if ((!edge && y.level+1<x.level) || (cut && !(y.flags&LeafSurface)))
                throw WindowInvalidated{};
        };
        for (unsigned a=0;a<3;++a) {
            check(probe(g,u,h,2*a+unsigned((u[a]&h)!=0)),false);
            if (cut) check(edgeProbe(g,u,h,a),true);
        }
    }
}
} // namespace

void WindowSeam::indexWaves(std::size_t bytes) {
    waveEnds.clear();
    std::uint64_t count=0;
    for (const auto& wave:waves) {
        for (const auto& rank:wave) count+=rank.leaves.size();
        if (count>bytes/sizeof(HaloLeaf3D) || count>UINT32_MAX) {
            waveEnds.clear();
            return;
        }
        waveEnds.push_back(unsigned(count));
    }
    if (!count) waveEnds.clear();
}

void WindowSeam::verifyWave(const GridGeometry& g,std::span<const Range> inside,
                            std::span<const Border> active,unsigned wave,bool final) const {
    if (waves.empty()) throw std::logic_error("missing exterior refinement history");
    // After either side converges, repeat its last (unsplit) snapshot
    // through the other side's remaining rounds.
    const Side inner{inside,active};
    const auto end=final ? std::max<std::size_t>(wave+1,waves.size()) : wave+1;
    for (std::size_t i=wave;i<end;++i) {
        const Side outer{waveRanges,waves[std::min(i,waves.size()-1)]};
        checkWave(g,inner,outer);
        checkWave(g,outer,inner);
    }
}

void WindowSeam::connect(const GridGeometry& g,std::span<const Range> inside,
                         std::span<const Border> edge,std::span<Border> ranks) {
    const Side outer{outside,frozen},inner{inside,edge};
    checkEdges(g,outer,inner);
    checkEdges(g,inner,outer);
    rows.assign(ranks.size(),{});
    const auto mask=unitsPerRoot(g)-1;
    for (unsigned r=0;r<edge.size();++r) {
        auto& local=rows[r][1];
        for (unsigned i=0;i<edge[r].leaves.size();++i) {
            const auto& x=edge[r].leaves[i];
            const auto h=cellUnits(g,x.level);
            unsigned u[3];
            morton::decode(x.code,u[0],u[1],u[2]);
            for (unsigned d=0;d<6;++d) {
                if ((u[d/2]+(d&1 ? h : 0))&mask) continue;
                const auto p=probe(g,u,h,d);
                if (p==UINT64_MAX || inside[r].region.contains(p)) continue;
                const auto [peer,j]=outer.find(g,p);
                const int delta=int(frozen[peer].leaves[j].level)-x.level;
                if (delta< -1 || delta>1) throw WindowInvalidated{};
                const unsigned count=delta>0 ? 4 : 1;
                const bool owned=delta>0 || (!delta && (d&1));
                auto& remote=rows[peer][0];
                if (local.size()>UINT32_MAX-count || remote.size()>UINT32_MAX-count)
                    throw std::length_error("too many window faces");
                for (unsigned q=0;q<count;++q) {
                    const auto k=q ? outer.find(g,probe(g,u,h,d,q)).second : j;
                    const auto& y=frozen[peer].leaves[k];
                    if (int(y.level)-x.level!=delta ||
                        (delta<0 && (x.flags&LeafSurface) && !(y.flags&LeafSurface)) ||
                        (delta>0 && (y.flags&LeafSurface) && !(x.flags&LeafSurface)))
                        throw WindowInvalidated{};
                    const auto part=std::uint8_t(!delta ? 4 : delta>0 ? q : faceQuadrant(u,h,d/2));
                    const auto a=unsigned(local.size()),b=unsigned(remote.size());
                    local.push_back({x.local,peer,y.local,b,std::uint8_t(d),part,owned});
                    remote.push_back({y.local,r,x.local,a,std::uint8_t(d^1),part,!owned});
                    if ((x.flags|y.flags)&LeafSurface) continue;
                    const auto label=edge[r].labels[i];
                    if (y.zone==mesh::FLUID_ZONE) {
                        auto& seeds=ranks[r].seeds;
                        if (seeds.empty() || seeds.back()!=label) seeds.push_back(label);
                    } else {
                        auto& through=ranks[r].through;
                        const auto group=frozen[peer].labels.at(k);
                        if (through.empty() || through.back().local!=label || through.back().group!=group)
                            through.push_back({label,group});
                    }
                }
            }
        }
    }
}

void WindowSeam::resolve(std::span<const Border> ranks,std::span<const Stitch> result) {
    pending.clear();
    for (unsigned r=0;r<ranks.size();++r) {
        const auto& fluid=result[r].fluidLabels;
        for (const auto [label,group]:ranks[r].through)
            if (std::binary_search(fluid.begin(),fluid.end(),label)) pending.push_back(group);
    }
    std::sort(pending.begin(),pending.end());
    pending.erase(std::unique(pending.begin(),pending.end()),pending.end());
}
} // namespace octree::partition
