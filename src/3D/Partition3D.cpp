#include "PartitionOps.hpp"
#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace octree::partition {

Roots divide(const GridGeometry& g) {
    if (g.overset || !g.unitLevel || g.unitLevel>morton::kBitsPerAxis+1)
        throw std::invalid_argument("two-device partition requires an IBM lattice");
    const auto h=unitsPerRoot(g);
    std::uint64_t total=1;
    for (unsigned a=0;a<3;++a) {
        if (!g.rootCount[a] || g.rootCount[a]>(1u<<morton::kBitsPerAxis)/h ||
            g.rootCount[a]*h!=g.unitCount[a])
            throw std::invalid_argument("inconsistent partition lattice");
        total*=g.rootCount[a];
    }
    if (total<2 || total>UINT32_MAX)
        throw std::invalid_argument("two-device partition requires 2..2^32-1 roots");
    Roots plan;
    plan.codes.reserve(total);
    for (unsigned z=0;z<g.unitCount[2];z+=h)
        for (unsigned y=0;y<g.unitCount[1];y+=h)
            for (unsigned x=0;x<g.unitCount[0];x+=h)
                plan.codes.push_back(morton::encode(x,y,z));
    auto& codes=plan.codes;
    std::sort(codes.begin(),codes.end());
    plan.cut=unsigned(total/2);
    plan.ranges[0]={codes.front(),lastDescendant(g,codes[plan.cut-1],kBaseLevel)};
    plan.ranges[1]={codes[plan.cut],lastDescendant(g,codes.back(),kBaseLevel)};
    return plan;
}

namespace {
struct Components {
    std::unordered_map<std::uint64_t,std::uint64_t> parent;
    std::uint64_t root(std::uint64_t x) {
        parent.try_emplace(x,x);
        while (parent.at(x)!=x) {
            parent.at(x)=parent.at(parent.at(x));
            x=parent.at(x);
        }
        return x;
    }
    void join(std::uint64_t x,std::uint64_t y) {
        x=root(x);
        y=root(y);
        if (x!=y) parent.at(std::max(x,y))=std::min(x,y);
    }
};
std::uint64_t id(unsigned rank,unsigned component) {
    return (std::uint64_t(rank)<<32)|component;
}
}

std::array<Stitch,2> stitch(const GridGeometry& grid,const Range (&ranges)[2],
                            std::array<Border,2>& border) {
    std::array<Stitch,2> result;
    Components sets;
    for (unsigned r=0;r<2;++r) {
        const auto& b=border[r];
        if (b.leaves.empty() || b.labels.size()!=b.leaves.size() || b.leaves.size()>UINT32_MAX)
            throw std::invalid_argument("invalid partition label count");
        for (std::size_t i=0;i<b.leaves.size();++i) {
            const auto& leaf=b.leaves[i];
            if (leaf.level<kBaseLevel || leaf.level>grid.unitLevel || !ranges[r].owns(leaf.code) ||
                (i && (b.leaves[i-1].local>=leaf.local ||
                       lastDescendant(grid,b.leaves[i-1].code,b.leaves[i-1].level)>=leaf.code)))
                throw std::invalid_argument("invalid partition border order");
        }
    }
    std::uint64_t directed=0;
    for (unsigned r=0;r<2;++r) {
        const auto& a=border[r];
        const auto& b=border[1-r];
        auto lookup=[&](MortonCode p) {
            auto it=std::upper_bound(b.leaves.begin(),b.leaves.end(),p,
                [](MortonCode key,const HaloLeaf3D& x) {return key<x.code;});
            if (it==b.leaves.begin()) throw std::invalid_argument("missing partition ghost");
            --it;
            if (p>lastDescendant(grid,it->code,it->level))
                throw std::invalid_argument("incomplete partition ghost");
            return unsigned(it-b.leaves.begin());
        };
        for (unsigned i=0;i<a.leaves.size();++i) {
            const auto& x=a.leaves[i];
            unsigned u[3];
            morton::decode(x.code,u[0],u[1],u[2]);
            const auto h=cellUnits(grid,x.level);
            for (unsigned d=0;d<6;++d) {
                const auto p=probe(grid,u,h,d);
                if (!ranges[1-r].owns(p)) continue;
                const auto j=lookup(p);
                const int delta=int(b.leaves[j].level)-x.level;
                if (delta>1 || delta< -1) throw std::invalid_argument("unbalanced partition face");
                const unsigned parts=delta>0 ? 4 : 1;
                directed+=parts;
                if (delta<0 || (!delta && !(d&1))) continue;
                const bool wrap=d&1 ? u[d/2]+h==grid.unitCount[d/2] : !u[d/2];
                for (unsigned q=0;q<parts;++q) {
                    const auto k=q ? lookup(probe(grid,u,h,d,q)) : j;
                    const auto& y=b.leaves[k];
                    if (y.level!=b.leaves[j].level)
                        throw std::invalid_argument("inconsistent partition fan");
                    if (result[r].faces.size()>=UINT32_MAX)
                        throw std::length_error("partition face count exceeds 32 bits");
                    const auto pair=unsigned(result[r].faces.size());
                    const auto part=std::uint8_t(parts==4 ? q : 4);
                    result[r].faces.push_back({x.local,k,pair,std::uint8_t(d),part,true,wrap});
                    result[1-r].faces.push_back({y.local,i,pair,std::uint8_t(d^1),part,false,wrap});
                    if (!((x.flags|y.flags)&LeafSurface))
                        sets.join(id(r,a.labels[i]),id(1-r,b.labels[k]));
                }
            }
        }
    }
    if (directed!=2*result[0].faces.size()) throw std::invalid_argument("partition face coverage mismatch");
    // Both tables are sorted for local traversal. Recover the peer's index
    // from the temporary common pair number after sorting.
    std::vector<unsigned> index(result[0].faces.size());
    for (auto& side:result) {
        std::sort(side.faces.begin(),side.faces.end(),[](const auto& a,const auto& b) {
            return std::tie(a.local,a.direction,a.quadrant)<std::tie(b.local,b.direction,b.quadrant);
        });
    }
    for (unsigned i=0;i<index.size();++i) index[result[0].faces[i].reverse]=i;
    for (unsigned j=0;j<index.size();++j) {
        const auto i=index[result[1].faces[j].reverse];
        result[0].faces[i].reverse=j;
        result[1].faces[j].reverse=i;
    }
    std::unordered_set<std::uint64_t> fluid;
    for (unsigned r=0;r<2;++r)
        for (auto label:border[r].seeds) fluid.insert(sets.root(id(r,label)));
    for (unsigned r=0;r<2;++r) {
        auto& b=border[r];
        auto& labels=result[r].fluidLabels;
        labels=b.seeds;
        for (std::size_t i=0;i<b.leaves.size();++i) {
            const bool active=fluid.contains(sets.root(id(r,b.labels[i])));
            auto& leaf=b.leaves[i];
            leaf.zone=leaf.flags&LeafSurface ? mesh::CUT_ZONE :
                      active ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
            if (leaf.zone==mesh::FLUID_ZONE) labels.push_back(b.labels[i]);
        }
        std::sort(labels.begin(),labels.end());
        labels.erase(std::unique(labels.begin(),labels.end()),labels.end());
    }
    return result;
}
} // namespace octree::partition
