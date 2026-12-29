#include "PartitionOps.hpp"
#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace octree::partition {

Changes changedBounds(const mesh::Geometry& old,const mesh::Geometry& next,bool all) {
    if (old.positions.size()!=next.positions.size() || old.triangles.size()!=next.triangles.size())
        throw std::invalid_argument("moving surface must retain its connectivity");
    auto differs=[&](unsigned i) {
        const auto& a=old.positions.at(i);
        const auto& b=next.positions.at(i);
        return a.x!=b.x || a.y!=b.y || a.z!=b.z;
    };
    const auto inf=std::numeric_limits<double>::infinity();
    surface::BoxD before{{inf,inf,inf},{-inf,-inf,-inf}},after=before;
    auto include=[](surface::BoxD& box,mesh::Vec3d p) {
        const double v[]={p.x,p.y,p.z};
        for (unsigned k=0;k<3;++k) {
            if (!std::isfinite(v[k])) throw std::invalid_argument("nonfinite moving vertex");
            box.lo[k]=std::min(box.lo[k],v[k]);
            box.hi[k]=std::max(box.hi[k],v[k]);
        }
    };
    for (std::size_t i=0;i<old.triangles.size();++i) {
        const auto& a=old.triangles[i];
        const auto& b=next.triangles[i];
        if (a.v0!=b.v0 || a.v1!=b.v1 || a.v2!=b.v2)
            throw std::invalid_argument("changed moving triangle indices");
        if (!all && !differs(a.v0) && !differs(a.v1) && !differs(a.v2)) continue;
        for (auto j:{a.v0,a.v1,a.v2}) {
            include(before,old.positions[j]);
            include(after,next.positions[j]);
        }
    }
    return {before,after};
}

std::vector<std::uint8_t> changedRoots(const Roots& plan,const GridGeometry& g,
    const mesh::Geometry& old,const mesh::Geometry& next,double support) {
    const auto [before,after]=changedBounds(old,next,support!=0);
    const auto inf=std::numeric_limits<double>::infinity();
    std::vector<std::uint8_t> changed(plan.codes.size());
    for (std::size_t i=0;i<plan.codes.size();++i) {
        const auto root=cellBox(g,plan.codes[i],kBaseLevel);
        auto overlaps=[&](const surface::BoxD& box) {
            double gap[3];
            for (int k=0;k<3;++k) {
                gap[k]=std::max({0.,root.lo[k]-std::nextafter(box.hi[k],inf),
                                     std::nextafter(box.lo[k],-inf)-root.hi[k]});
                if (gap[k]>support*(1+1.e-12)) return false;
            }
            return std::hypot(gap[0],gap[1],gap[2])<=support*(1+1.e-12);
        };
        changed[i]=overlaps(before) || overlaps(after);
    }
    return changed;
}

unsigned owner(std::span<const Range> ranges,MortonCode key) {
    const auto it=std::lower_bound(ranges.begin(),ranges.end(),key,
            [](Range r,MortonCode k) {return r.last<k;});
    if (it==ranges.end() || !it->owns(key)) throw std::out_of_range("unowned Morton key");
    return unsigned(it-ranges.begin());
}

namespace {
void discover(Roots& plan,const GridGeometry& g) {
    const auto& codes=plan.codes;
    const auto h=unitsPerRoot(g);
    const auto ranks=unsigned(plan.first.size()-1);
    plan.ranges.clear();
    plan.peers.resize(ranks);
    for (unsigned r=0;r<ranks;++r) {
        plan.ranges.push_back({codes[plan.first[r]],lastDescendant(g,codes[plan.first[r+1]-1],kBaseLevel),
                               plan.region});
    }
    // Rectangular domains can have holes in the Morton sequence. Discover
    // the actual face and edge partners, including wrapped nonconsecutive ranks.
    for (unsigned r=0;r<ranks;++r) {
        std::unordered_set<unsigned> partners;
        for (unsigned i=plan.first[r];i<plan.first[r+1];++i) {
            unsigned u[3];
            morton::decode(codes[i],u[0],u[1],u[2]);
            for (int a=0;a<3;++a) for (int side=0;side<2;++side) {
                const auto b=(a+1)%3;
                unsigned p[]={u[0],u[1],u[2]};
                p[a]=side ? u[a]+h : u[a]-1;
                if (!g.wrapIndex(p[a],g.unitCount[a],a)) continue;
                for (int edge=-1;edge<=1;++edge) {
                    p[b]=edge<0 ? u[b]-1 : edge>0 ? u[b]+h : u[b];
                    if (!g.wrapIndex(p[b],g.unitCount[b],b)) continue;
                    const auto key=morton::encode(p[0],p[1],p[2]);
                    if (matches(plan.ranges[r],key,true)) partners.insert(owner(plan.ranges,key));
                }
            }
        }
        auto& peers=plan.peers[r];
        peers.assign(partners.begin(),partners.end());
        std::sort(peers.begin(),peers.end());
    }
}
} // namespace

Roots divide(const GridGeometry& g,unsigned ranks,const RootWindow3D* window,bool exterior) {
    if (g.overset || !g.unitLevel || g.unitLevel>morton::kBitsPerAxis+1)
        throw std::invalid_argument("multi-device partition requires an IBM lattice");
    const auto h=unitsPerRoot(g);
    std::uint64_t total=1;
    for (unsigned a=0;a<3;++a) {
        if (!g.rootCount[a] || g.rootCount[a]>(1u<<morton::kBitsPerAxis)/h ||
            g.rootCount[a]*h!=g.unitCount[a])
            throw std::invalid_argument("inconsistent partition lattice");
        total*=g.rootCount[a];
    }
    Roots plan;
    unsigned lo[3]={},hi[3]={g.unitCount[0],g.unitCount[1],g.unitCount[2]};
    if (window) {
        std::uint64_t volume=1;
        unsigned start[3],last[3];
        for (unsigned a=0;a<3;++a) {
            if (window->end[a]>g.rootCount[a] || window->begin[a]>=window->end[a])
                throw std::invalid_argument("invalid root window");
            volume*=window->end[a]-window->begin[a];
            start[a]=window->begin[a]*h;
            last[a]=window->end[a]*h-1;
            if (!exterior) {
                lo[a]=start[a];
                hi[a]=last[a]+1;
            }
        }
        plan.region={morton::encode(start[0],start[1],start[2]),
                     morton::encode(last[0],last[1],last[2]),exterior};
        total=exterior ? total-volume : volume;
    }
    if (!ranks || total<ranks || total>UINT32_MAX)
        throw std::invalid_argument("partition requires at least one root per device and 32-bit root indices");
    plan.codes.reserve(total);
    for (unsigned z=lo[2];z<hi[2];z+=h)
        for (unsigned y=lo[1];y<hi[1];y+=h)
            for (unsigned x=lo[0];x<hi[0];x+=h) {
                const auto code=morton::encode(x,y,z);
                if (!exterior || plan.region.contains(code)) plan.codes.push_back(code);
            }
    auto& codes=plan.codes;
    std::sort(codes.begin(),codes.end());
    for (std::uint64_t i=0;i<=ranks;++i) plan.first.push_back(unsigned(total*i/ranks));
    discover(plan,g);
    return plan;
}

void selectShell(const GridGeometry& g,const Roots& plan,Subdomain& part) {
    const auto& box=*part.window;
    unsigned lo[3],hi[3];
    for (int a=0;a<3;++a) {
        if (!box.begin[a] || box.end[a]>=g.rootCount[a] || box.end[a]-box.begin[a]<3)
            throw std::invalid_argument("root window needs an interior and an exterior guard layer");
        lo[a]=box.begin[a]-part.exterior;
        hi[a]=box.end[a]+part.exterior;
    }
    const auto h=unitsPerRoot(g);
    part.shell.assign(plan.ranges.size(),{});
    // Visit only the six faces. Shrink the tangential ranges after
    // each axis so edges and corners are emitted exactly once.
    unsigned u[3];
    for (int a=0;a<3;++a) {
        const auto b=(a+1)%3,c=(a+2)%3;
        for (auto side:{lo[a],hi[a]-1}) {
            u[a]=side;
            for (u[b]=lo[b];u[b]<hi[b];++u[b]) for (u[c]=lo[c];u[c]<hi[c];++u[c]) {
                const auto code=morton::encode(u[0]*h,u[1]*h,u[2]*h);
                part.shell[owner(plan.ranges,code)].push_back({code,0,0,0,0});
            }
        }
        ++lo[a];
        --hi[a];
    }
}

Migration rebalance(Roots& plan,const GridGeometry& g,std::span<const unsigned> weights) {
    if (weights.size()!=plan.codes.size() || weights.empty() || plan.first.size()<3)
        throw std::invalid_argument("one measured leaf count per root required");
    const unsigned ranks=plan.first.size()-1;
    const auto old=plan.first;
    Migration out;
    out.incoming.resize(ranks);
    std::vector<std::uint64_t> prefix(weights.size()+1);
    unsigned low=0;
    for (std::size_t i=0;i<weights.size();++i) {
        if (!weights[i]) throw std::invalid_argument("empty root");
        prefix[i+1]=prefix[i]+weights[i];
        low=std::max(low,weights[i]);
    }
    for (unsigned r=0;r<ranks;++r) {
        const auto n=prefix[old[r+1]]-prefix[old[r]];
        if (n>UINT32_MAX) throw std::length_error("source rank exceeds local index range");
        out.before=std::max(out.before,unsigned(n));
    }
    // For a fixed capacity, filling each interval as far as possible
    // maximizes the prefix coverable by any given number of ranks.
    auto reach=[&](unsigned first,unsigned cap) {
        auto it=std::upper_bound(prefix.begin()+first,prefix.end(),prefix[first]+cap);
        return unsigned(it-prefix.begin()-1);
    };
    unsigned high=out.before;
    while (low<high) {
        const auto cap=low+(high-low)/2;
        unsigned next=0;
        for (unsigned r=0;r<ranks && next<weights.size();++r) next=reach(next,cap);
        if (next==weights.size()) high=cap;
        else low=cap+1;
    }
    out.after=low;
    if (out.before==out.after) return out;

    // Clamp the old cuts into the feasible interval. This avoids moving
    // prefixes unnecessarily while keeping at least one root per rank.
    std::vector<unsigned> right(ranks);
    for (unsigned r=1;r<ranks;++r) right[r]=reach(right[r-1],low);
    for (unsigned r=ranks-1;r>0;--r) {
        const auto last=plan.first[r+1];
        const auto need=prefix[last]>low ? prefix[last]-low : 0;
        const auto left=std::lower_bound(prefix.begin(),prefix.end(),need)-prefix.begin();
        plan.first[r]=std::clamp(old[r],std::max(unsigned(left),r),std::min(right[r],last-1));
    }
    for (unsigned r=0;r<ranks;++r) {
        if (old[r]==plan.first[r] && old[r+1]==plan.first[r+1]) continue;
        auto start=plan.first[r];
        unsigned src=std::upper_bound(old.begin(),old.end(),start)-old.begin()-1;
        while (start<plan.first[r+1]) {
            const unsigned end=std::min(plan.first[r+1],old[src+1]);
            const unsigned count=prefix[end]-prefix[start];
            out.incoming[r].push_back({src,unsigned(prefix[start]-prefix[old[src]]),count});
            if (src!=r) out.moved+=count;
            start=end;
            ++src;
        }
    }
    discover(plan,g);
    return out;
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

std::vector<Stitch> stitch(const GridGeometry& grid,std::span<const Range> ranges,
                           std::span<Border> border) {
    if (ranges.size()!=border.size() || ranges.empty() || ranges.size()>UINT32_MAX)
        throw std::invalid_argument("invalid interface partition count");
    const unsigned ranks=ranges.size();
    std::vector<Stitch> result(ranks);
    if (ranks==1) {
        auto& labels=result.front().fluidLabels;
        labels=border.front().seeds;
        std::sort(labels.begin(),labels.end());
        labels.erase(std::unique(labels.begin(),labels.end()),labels.end());
        return result;
    }
    Components sets;
    for (unsigned r=0;r<ranks;++r) {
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
    for (unsigned r=0;r<ranks;++r) {
        const auto& a=border[r];
        for (unsigned i=0;i<a.leaves.size();++i) {
            const auto& x=a.leaves[i];
            unsigned u[3];
            morton::decode(x.code,u[0],u[1],u[2]);
            const auto h=cellUnits(grid,x.level);
            for (unsigned d=0;d<6;++d) {
                const auto p=probe(grid,u,h,d);
                if (!matches(ranges[r],p,true)) continue;
                const auto peer=owner(ranges,p);
                const auto& b=border[peer];
                auto lookup=[&](MortonCode key) {
                    auto it=std::upper_bound(b.leaves.begin(),b.leaves.end(),key,
                        [](MortonCode key,const HaloLeaf3D& x) {return key<x.code;});
                    if (it==b.leaves.begin()) throw std::invalid_argument("missing partition ghost");
                    --it;
                    if (key>lastDescendant(grid,it->code,it->level))
                        throw std::invalid_argument("incomplete partition ghost");
                    return unsigned(it-b.leaves.begin());
                };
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
                    if (result[r].faces.size()>=UINT32_MAX || result[peer].faces.size()>=UINT32_MAX)
                        throw std::length_error("partition face count exceeds 32 bits");
                    const auto part=std::uint8_t(parts==4 ? q : 4);
                    result[r].faces.push_back({x.local,k,UINT32_MAX,std::uint8_t(d),part,true,wrap,peer});
                    result[peer].faces.push_back({y.local,i,UINT32_MAX,std::uint8_t(d^1),part,false,wrap,r});
                    if (!((x.flags|y.flags)&LeafSurface))
                        sets.join(id(r,a.labels[i]),id(peer,b.labels[k]));
                }
            }
        }
    }
    std::unordered_set<std::uint64_t> fluid;
    for (unsigned r=0;r<ranks;++r)
        for (auto label:border[r].seeds) fluid.insert(sets.root(id(r,label)));
    for (unsigned r=0;r<ranks;++r) {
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
    auto less=[](const auto& a,const auto& b) {
        return std::tie(a.local,a.direction,a.quadrant)<std::tie(b.local,b.direction,b.quadrant);
    };
    std::uint64_t faces=0;
    for (auto& side:result) {
        faces+=side.faces.size();
        std::sort(side.faces.begin(),side.faces.end(),less);
    }
    if (directed!=faces) throw std::invalid_argument("partition face coverage mismatch");
    // Reverse indices refer to complete, locally sorted tables, never to
    // per-peer slices. Before compaction ghost indexes the peer's border.
    for (unsigned r=0;r<ranks;++r) {
        auto& rows=result[r].faces;
        for (unsigned i=0;i<rows.size();++i) {
            auto& f=rows[i];
            if (!f.owner) continue;
            auto& peer=result[f.peer].faces;
            InterfaceFace3D key{};
            key.local=border[f.peer].leaves[f.ghost].local;
            key.direction=f.direction^1;
            key.quadrant=f.quadrant;
            auto other=std::lower_bound(peer.begin(),peer.end(),key,less);
            if (other==peer.end() || less(key,*other) || other->peer!=r ||
                other->owner || other->reverse!=UINT32_MAX)
                throw std::logic_error("inconsistent cross-partition reverse index");
            f.reverse=unsigned(other-peer.begin());
            other->reverse=i;
        }
    }
    for (auto& side:result) {
        std::unordered_map<std::uint64_t,unsigned> slots;
        for (auto& f:side.faces) {
            if (f.reverse==UINT32_MAX) throw std::logic_error("missing reverse face");
            const auto [it,inserted]=slots.try_emplace(id(f.peer,f.ghost),unsigned(side.ghosts.size()));
            if (inserted) side.ghosts.push_back(border[f.peer].leaves[f.ghost]);
            f.ghost=it->second;
        }
    }
    return result;
}
} // namespace octree::partition
