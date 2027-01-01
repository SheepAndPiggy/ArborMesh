#include "PartitionOps.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace octree::partition {

Changes changedBounds(const mesh::Geometry& old,const mesh::Geometry& next,bool all,
                      std::vector<unsigned>* moved) {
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
        if (!all || moved) {
            const bool changed=differs(a.v0) || differs(a.v1) || differs(a.v2);
            if (!all && !changed) continue;
            if (moved && changed) moved->push_back(unsigned(i));
        }
        for (auto j:{a.v0,a.v1,a.v2}) {
            include(before,old.positions[j]);
            include(after,next.positions[j]);
        }
    }
    return {before,after};
}

namespace {
unsigned visitChanged(const Roots& plan,const GridGeometry& g,Changes bounds,double support,
                      std::uint8_t* marked,unsigned* tested) {
    auto [before,after]=bounds;
    const auto inf=std::numeric_limits<double>::infinity();
    const auto limit=support*(1+1.e-12);
    for (auto box:{&before,&after}) for (int k=0;k<3;++k) {
        box->hi[k]=std::nextafter(box->hi[k],inf);
        box->lo[k]=std::nextafter(box->lo[k],-inf);
    }
    auto overlaps=[&](const surface::BoxD& root,const surface::BoxD& box,bool exact) {
        double gap[3];
        for (int k=0;k<3;++k) {
            gap[k]=std::max({0.,root.lo[k]-box.hi[k],box.lo[k]-root.hi[k]});
            if (gap[k]>limit) return false;
        }
        return !exact || !support || std::hypot(gap[0],gap[1],gap[2])<=limit;
    };
    unsigned count=0,hits=0;
    // A common high-bit prefix bounds all roots in this sorted interval,
    // including when a window or the edge of the domain leaves gaps.
    auto visit=[&](auto&& self,std::size_t first,std::size_t end) -> void {
        if (end-first<=16) {
            count+=end-first;
            for (auto i=first;i<end;++i) {
                const auto root=cellBox(g,plan.codes[i],kBaseLevel);
                const bool hit=overlaps(root,before,true) || overlaps(root,after,true);
                if (marked) marked[i]=hit;
                else hits+=hit;
            }
            return;
        }
        const auto low=plan.codes[first],high=plan.codes[end-1];
        const auto bit=std::bit_floor(low^high);
        const auto mask=bit|(bit-1);
        unsigned lo[3],hi[3];
        morton::decode(low&~mask,lo[0],lo[1],lo[2]);
        morton::decode(high|mask,hi[0],hi[1],hi[2]);
        surface::BoxD bounds;
        for (int a=0;a<3;++a) {
            bounds.lo[a]=worldCoordinate(g,a,lo[a]);
            bounds.hi[a]=worldCoordinate(g,a,std::min(hi[a]+1,g.unitCount[a]));
        }
        if (!overlaps(bounds,before,false) && !overlaps(bounds,after,false)) return;
        const auto mid=std::lower_bound(plan.codes.begin()+first,plan.codes.begin()+end,
                                       (low&~mask)|bit)-plan.codes.begin();
        self(self,first,mid);
        self(self,mid,end);
    };
    visit(visit,0,plan.codes.size());
    if (tested) *tested=count;
    return hits;
}
}

unsigned countChangedRoots(const Roots& plan,const GridGeometry& grid,Changes bounds) {
    return visitChanged(plan,grid,bounds,0.,nullptr,nullptr);
}

std::vector<std::uint8_t> changedRoots(const Roots& plan,const GridGeometry& g,
    const mesh::Geometry& old,const mesh::Geometry& next,double support,std::vector<unsigned>* moved,
    unsigned* tested) {
    const auto bounds=changedBounds(old,next,support!=0,moved);
    std::vector<std::uint8_t> changed(plan.codes.size());
    visitChanged(plan,g,bounds,support,changed.data(),tested);
    return changed;
}

unsigned owner(std::span<const Range> ranges,MortonCode key) {
    const auto it=std::lower_bound(ranges.begin(),ranges.end(),key,
            [](Range r,MortonCode k) {return r.last<k;});
    if (it==ranges.end() || !it->owns(key)) throw std::out_of_range("unowned Morton key");
    return unsigned(it-ranges.begin());
}

namespace {
// A contiguous interval of whole roots is a union of aligned Morton
// octants. Clip out holes in the rectangular lattice. A periodic contact
// can cross one or two axes (IBM edges), but not a corner alone.
bool touching(const RootWindow3D& x,const RootWindow3D& y,const GridGeometry& g) {
    unsigned separated=0;
    for (int a=0;a<3;++a) {
        if (x.begin[a]<y.end[a] && y.begin[a]<x.end[a]) continue;
        if (++separated>2) return false;
        if (x.end[a]==y.begin[a] || y.end[a]==x.begin[a]) continue;
        if (!g.isPeriodic(a) || !((!x.begin[a] && y.end[a]==g.rootCount[a]) ||
                                 (!y.begin[a] && x.end[a]==g.rootCount[a]))) return false;
    }
    return true;
}

bool discoverBoxes(Roots& plan,const GridGeometry& g) {
    // Bound even the worst-case pair count by the 18 probes per root
    // of the direct traversal. Very fragmented layouts retain that path.
    const auto ranks=plan.ranges.size();
    const auto budget=36ull*plan.codes.size();
    if (ranks*ranks>budget) return false;
    const auto shift=3*(g.unitLevel-kBaseLevel);
    std::vector<std::vector<RootWindow3D>> boxes(ranks);
    std::uint64_t count=0;
    // Sorted roots are unique, but a window can leave holes inside a
    // partition. Accept a prefix box only when all its roots are present.
    auto cover=[&](auto&& self,unsigned r,unsigned first,unsigned end) -> bool {
        const auto low=plan.codes[first]>>shift,high=plan.codes[end-1]>>shift;
        const auto bit=std::bit_floor(low^high);
        const auto mask=bit ? bit|(bit-1) : 0;
        RootWindow3D box;
        auto& p=box.begin;
        auto& q=box.end;
        morton::decode(low&~mask,p[0],p[1],p[2]);
        morton::decode(high|mask,q[0],q[1],q[2]);
        std::uint64_t volume=1;
        for (int a=0;a<3;++a) {
            q[a]=std::min(g.rootCount[a],q[a]+1);
            volume*=q[a]-p[a];
        }
        if (volume==end-first) {
            boxes[r].push_back(box);
            ++count;
            return count*count<=budget;
        }
        const auto split=((low&~mask)|bit)<<shift;
        const auto mid=std::lower_bound(plan.codes.begin()+first,plan.codes.begin()+end,split)-plan.codes.begin();
        return self(self,r,first,mid) && self(self,r,mid,end);
    };
    for (unsigned r=0;r<ranks;++r)
        if (!cover(cover,r,plan.first[r],plan.first[r+1])) return false;
    for (auto& peers:plan.peers) peers.clear();
    for (unsigned r=0;r<ranks;++r) for (unsigned s=0;s<r;++s) {
        for (const auto& a:boxes[r]) {
            if (std::any_of(boxes[s].begin(),boxes[s].end(),[&](const auto& b){return touching(a,b,g);})) {
                plan.peers[r].push_back(s);
                plan.peers[s].push_back(r);
                break;
            }
        }
    }
    return true;
}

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
    if (discoverBoxes(plan,g)) return;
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

WindowBlock::WindowBlock(const GridGeometry& g,RootWindow3D box):roots(box) {
    if (!g.unitLevel || g.unitLevel>morton::kBitsPerAxis+1)
        throw std::invalid_argument("invalid window lattice");
    const auto h=unitsPerRoot(g);
    unsigned start[3],last[3];
    for (int a=0;a<3;++a) {
        if (box.end[a]>g.rootCount[a] || box.begin[a]>=box.end[a])
            throw std::invalid_argument("invalid root window");
        start[a]=box.begin[a]*h;
        last[a]=box.end[a]*h-1;
    }
    lo=morton::encode(start[0],start[1],start[2]);
    hi=morton::encode(last[0],last[1],last[2]);
}

namespace {
void appendRoots(const GridGeometry& g,unsigned begin,std::uint64_t end,std::span<const WindowBlock> holes,
                 std::vector<MortonCode>& result) {
    using Shape=std::array<unsigned,3>;
    const Shape size{g.rootCount[0],g.rootCount[1],g.rootCount[2]};
    const unsigned longest=*std::max_element(size.begin(),size.end());
    if (!g.unitLevel || g.unitLevel>morton::kBitsPerAxis+1 ||
        longest>(1u<<morton::kBitsPerAxis)/unitsPerRoot(g) ||
        begin>=end || end>std::uint64_t(size[0])*size[1]*size[2])
        throw std::invalid_argument("invalid local root interval");
    if (holes.empty()) result.reserve(end-begin);
    const unsigned shift=3*(g.unitLevel-kBaseLevel);
    // Each octant is a Morton interval. Its physical intersection with
    // the rectangular root lattice is itself an origin-aligned box.
    // Skip its clipped volume, but advance the code by its full volume.
    auto visit=[&](auto&& self,Shape extent,unsigned width,MortonCode base,
                   std::uint64_t skip,std::uint64_t take,bool checkHoles) -> void {
        bool partial=false;
        if (checkHoles) {
            Shape lo;
            morton::decode(base,lo[0],lo[1],lo[2]);
            // A contained box contributes no exterior roots. A disjoint
            // box will not need the hole tests again in its descendants.
            for (const auto& hole:holes) {
                bool inside=true,disjoint=false;
                for (int a=0;a<3;++a) {
                    const auto hi=lo[a]+extent[a];
                    disjoint|=lo[a]>=hole.roots.end[a] || hi<=hole.roots.begin[a];
                    inside&=lo[a]>=hole.roots.begin[a] && hi<=hole.roots.end[a];
                }
                if (inside) return;
                partial|=!disjoint;
            }
        }
        if (!partial && extent[0]==width && extent[1]==width && extent[2]==width) {
            for (auto i=skip;i<skip+take;++i) result.push_back((base+i)<<shift);
            return;
        }
        const auto half=width/2;
        const auto stride=std::uint64_t(half)*half*half;
        for (unsigned k=0;k<8 && take;++k) {
            Shape part;
            std::uint64_t volume=1;
            for (unsigned a=0;a<3;++a) {
                const auto low=std::min(half,extent[a]);
                part[a]=k&(1u<<a) ? extent[a]-low : low;
                volume*=part[a];
            }
            if (volume<=skip) {skip-=volume;continue;}
            const auto count=std::min(take,volume-skip);
            self(self,part,half,base+k*stride,skip,count,partial);
            take-=count;
            skip=0;
        }
    };
    visit(visit,size,std::bit_ceil(longest),0,begin,end-begin,!holes.empty());
}
}

std::vector<MortonCode> rootInterval(const GridGeometry& g,unsigned begin,unsigned end) {
    std::vector<MortonCode> result;
    appendRoots(g,begin,end,{},result);
    return result;
}

Roots divide(const GridGeometry& g,unsigned ranks,const RootWindow3D* window,bool exterior) {
    if (!window) return divide(g,ranks,std::span<const WindowBlock>{},false);
    const WindowBlock only(g,*window);
    return divide(g,ranks,{&only,1},exterior);
}

Roots divide(const GridGeometry& g,unsigned ranks,std::span<const WindowBlock> blocks,bool exterior,
             const WindowBlock* hole) {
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
    const auto domainRoots=total;
    if (!blocks.empty()) {
        if (blocks.size()>UINT32_MAX) throw std::length_error("too many root windows");
        const auto& first=blocks.front();
        plan.region={first.lo,first.hi,exterior,unsigned(blocks.size()-1),
                     blocks.size()>1 ? blocks.data()+1 : nullptr};
        std::uint64_t volume=0;
        for (unsigned i=0;i<blocks.size();++i) {
            const auto& box=blocks[i].roots;
            for (const auto& prior:blocks.first(i))
                if (!separated(box,prior.roots)) throw std::invalid_argument("root windows touch or overlap");
            std::uint64_t count=1;
            for (int a=0;a<3;++a) count*=box.end[a]-box.begin[a];
            volume+=count;
        }
        total=exterior ? total-volume : volume;
    }
    if (hole) {
        if (blocks.size()!=1 || exterior) throw std::invalid_argument("one enclosing window required");
        const auto& box=blocks.front().roots;
        std::uint64_t volume=1;
        for (unsigned a=0;a<3;++a) {
            if (hole->roots.begin[a]<box.begin[a]+2 || hole->roots.end[a]+2>box.end[a])
                throw std::invalid_argument("two distinct guard layers required");
            volume*=hole->roots.end[a]-hole->roots.begin[a];
        }
        total-=volume;
        plan.region.holeLo=hole->lo;
        plan.region.holeHi=hole->hi;
    }
    if (!ranks || total<ranks || total>UINT32_MAX)
        throw std::invalid_argument("partition requires at least one root per device and 32-bit root indices");
    plan.codes.reserve(total);
    if (blocks.empty() || exterior) appendRoots(g,0,domainRoots,blocks,plan.codes);
    else {
        for (const auto& block:blocks) {
            const auto& box=block.roots;
            for (unsigned z=box.begin[2];z<box.end[2];++z)
                for (unsigned y=box.begin[1];y<box.end[1];++y)
                    for (unsigned x=box.begin[0];x<box.end[0];++x) {
                        const auto key=morton::encode(x*h,y*h,z*h);
                        if (!hole || !Region::covers(key,hole->lo,hole->hi)) plan.codes.push_back(key);
                    }
        }
        std::sort(plan.codes.begin(),plan.codes.end());
    }
    if (plan.codes.size()!=total) throw std::logic_error("incomplete Morton root sequence");
    for (std::uint64_t i=0;i<=ranks;++i) plan.first.push_back(unsigned(total*i/ranks));
    discover(plan,g);
    return plan;
}

namespace {
void appendShell(const GridGeometry& g,const Roots& plan,Subdomain& part,const RootWindow3D& box,bool exterior) {
    unsigned lo[3],hi[3];
    for (int a=0;a<3;++a) {
        if (!box.begin[a] || box.end[a]>=g.rootCount[a] || box.end[a]-box.begin[a]<3)
            throw std::invalid_argument("root window needs an interior and an exterior guard layer");
        lo[a]=box.begin[a]-exterior;
        hi[a]=box.end[a]+exterior;
    }
    const auto h=unitsPerRoot(g);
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
} // namespace

void selectShell(const GridGeometry& g,const Roots& plan,Subdomain& part) {
    part.shell.assign(plan.ranges.size(),{});
    for (const auto& w:part.windows) appendShell(g,plan,part,w.roots,part.exterior);
    if (part.hole) appendShell(g,plan,part,part.hole->roots,true);
    // Two windows with a one-root gap can share exterior guard cells.
    if (part.exterior && part.windows.size()>1) for (auto& rows:part.shell) {
        std::sort(rows.begin(),rows.end(),[](auto a,auto b){return a.code<b.code;});
        rows.erase(std::unique(rows.begin(),rows.end(),[](auto a,auto b){return a.code==b.code;}),rows.end());
    }
}

Migration balanceCuts(std::vector<unsigned>& cuts,std::span<const unsigned> weights) {
    if (weights.empty() || cuts.size()<3 || cuts.front()!=0 || cuts.back()!=weights.size() ||
        std::adjacent_find(cuts.begin(),cuts.end(),std::greater_equal<unsigned>{})!=cuts.end())
        throw std::invalid_argument("one measured leaf count per root required");
    const unsigned ranks=cuts.size()-1;
    const auto old=cuts;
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
        const auto last=cuts[r+1];
        const auto need=prefix[last]>low ? prefix[last]-low : 0;
        const auto left=std::lower_bound(prefix.begin(),prefix.end(),need)-prefix.begin();
        cuts[r]=std::clamp(old[r],std::max(unsigned(left),r),std::min(right[r],last-1));
    }
    for (unsigned r=0;r<ranks;++r) {
        if (old[r]==cuts[r] && old[r+1]==cuts[r+1]) continue;
        auto start=cuts[r];
        unsigned src=std::upper_bound(old.begin(),old.end(),start)-old.begin()-1;
        while (start<cuts[r+1]) {
            const unsigned end=std::min(cuts[r+1],old[src+1]);
            const unsigned count=prefix[end]-prefix[start];
            out.incoming[r].push_back({src,unsigned(prefix[start]-prefix[old[src]]),count});
            if (src!=r) out.moved+=count;
            start=end;
            ++src;
        }
    }
    return out;
}

Migration rebalance(Roots& plan,const GridGeometry& g,std::span<const unsigned> weights) {
    if (weights.size()!=plan.codes.size()) throw std::invalid_argument("one measured leaf count per root required");
    auto out=balanceCuts(plan.first,weights);
    if (out.before!=out.after) discover(plan,g);
    return out;
}

namespace {
struct Components {
    // Only components meeting an interface or a seed need an entry.
    std::unordered_map<std::uint64_t,std::size_t> index;
    std::vector<std::size_t> parent;
    std::vector<std::uint8_t> seeded;
    std::size_t add(unsigned r,unsigned label,bool seed=false) {
        const auto [it,inserted]=index.try_emplace((std::uint64_t(r)<<32)|label,parent.size());
        if (inserted) {
            parent.push_back(parent.size());
            seeded.push_back(seed);
        } else if (seed) seeded[it->second]=1;
        return it->second;
    }
    std::size_t root(std::size_t x) {
        while (parent[x]!=x) {
            parent[x]=parent[parent[x]];
            x=parent[x];
        }
        return x;
    }
    void join(std::size_t x,std::size_t y) {
        x=root(x);
        y=root(y);
        if (x==y) return;
        if (x>y) std::swap(x,y);
        parent[y]=x;
        seeded[x]|=seeded[y];
    }
};

struct BorderIndex {
    std::size_t component=0;
    unsigned first=0,receiver=UINT32_MAX,slot=0;
};
}

std::vector<Stitch> stitch(const GridGeometry& grid,std::span<const Range> ranges,
                           std::span<Border> border,const ForRanks& run,std::span<Border> exterior) {
    if (ranges.size()!=border.size() || ranges.empty() || ranges.size()>UINT32_MAX)
        throw std::invalid_argument("invalid interface partition count");
    if (!exterior.empty() && exterior.size()!=border.size())
        throw std::invalid_argument("invalid exterior partition count");
    const unsigned ranks=ranges.size();
    std::vector<Stitch> result(ranks);
    Components sets;
    std::unordered_map<unsigned,std::size_t> through;
    std::vector<std::vector<BorderIndex>> index(ranks);
    for (unsigned r=0;r<ranks;++r) {
        const auto& b=border[r];
        if ((ranks>1 && b.leaves.empty() && !(b.isolated && ranges[r].region.count)) ||
            b.labels.size()!=b.leaves.size() || b.leaves.size()>UINT32_MAX)
            throw std::invalid_argument("invalid partition label count");
        index[r].resize(b.leaves.size());
        for (auto label:b.seeds) sets.add(r,label,true);
        // Recreate these links every frame. Removing the last open
        // window path must be able to disconnect the component again.
        for (const auto [label,group]:b.through) {
            const auto node=sets.add(r,label);
            const auto [it,first]=through.try_emplace(group,node);
            if (!first) sets.join(node,it->second);
        }
        for (std::size_t i=0;i<b.leaves.size();++i) {
            const auto& leaf=b.leaves[i];
            if (leaf.level<kBaseLevel || leaf.level>grid.unitLevel || !ranges[r].owns(leaf.code) ||
                (i && (b.leaves[i-1].local>=leaf.local ||
                       lastDescendant(grid,b.leaves[i-1].code,b.leaves[i-1].level)>=leaf.code)))
                throw std::invalid_argument("invalid partition border order");
            if (!(leaf.flags&LeafSurface)) index[r][i].component=sets.add(r,b.labels[i]);
        }
    }
    const auto mask=unitsPerRoot(grid)-1;
    const auto rootMask=~lastDescendant(grid,0,kBaseLevel);
    // Each worker writes its own directed rows and reads immutable borders.
    const auto match=[&](unsigned r) {
        // On a fixed root face the shared normal bits are constant up
        // to the shallower leaf. Tangential Morton order survives the
        // step across the face, including a periodic wrap. Restart at
        // each new root, where that ordering need no longer hold.
        struct Cursor {MortonCode root=UINT64_MAX;unsigned peer=0,pos=0;};
        Cursor cursors[6];
        const auto& a=border[r];
        auto& rows=result[r].faces;
        rows.reserve(a.leaves.size());
        for (unsigned i=0;i<a.leaves.size();++i) {
            index[r][i].first=unsigned(rows.size());
            const auto& x=a.leaves[i];
            unsigned u[3];
            morton::decode(x.code,u[0],u[1],u[2]);
            const auto h=cellUnits(grid,x.level);
            for (unsigned d=0;d<6;++d) {
                if ((u[d/2]+(d&1 ? h:0))&mask) continue;
                const auto p=probe(grid,u,h,d);
                if (!matches(ranges[r],p,true)) continue;
                auto& cursor=cursors[d];
                const auto root=p&rootMask;
                if (cursor.root!=root) {
                    cursor.root=root;
                    cursor.peer=owner(ranges,p);
                    const auto& leaves=border[cursor.peer].leaves;
                    auto it=std::upper_bound(leaves.begin(),leaves.end(),p,
                        [](MortonCode key,const HaloLeaf3D& leaf) {return key<leaf.code;});
                    if (it==leaves.begin()) throw std::invalid_argument("missing partition ghost");
                    cursor.pos=unsigned(it-leaves.begin()-1);
                }
                const auto peer=cursor.peer;
                const auto& b=border[peer];
                auto lookup=[&](MortonCode key) {
                    auto& k=cursor.pos;
                    while (k+1<b.leaves.size() && b.leaves[k+1].code<=key) ++k;
                    const auto& leaf=b.leaves[k];
                    if (key<leaf.code || key>lastDescendant(grid,leaf.code,leaf.level))
                        throw std::invalid_argument("incomplete partition ghost");
                    return k;
                };
                const auto j=lookup(p);
                const int delta=int(b.leaves[j].level)-x.level;
                if (delta>1 || delta< -1) throw std::invalid_argument("unbalanced partition face");
                const unsigned parts=delta>0 ? 4 : 1;
                if (rows.size()>UINT32_MAX-parts)
                    throw std::length_error("partition face count exceeds 32 bits");
                const bool home=delta>0 || (!delta && (d&1));
                const bool wrap=d&1 ? u[d/2]+h==grid.unitCount[d/2] : !u[d/2];
                for (unsigned q=0;q<parts;++q) {
                    const auto k=q ? lookup(probe(grid,u,h,d,q)) : j;
                    const auto& y=b.leaves[k];
                    if (y.level!=b.leaves[j].level)
                        throw std::invalid_argument("inconsistent partition fan");
                    const auto part=std::uint8_t(parts==4 ? q : 4);
                    rows.push_back({x.local,k,UINT32_MAX,std::uint8_t(d),part,home,wrap,peer});
                }
            }
        }
    };
    if (run && ranks>1) run(match);
    else for (unsigned r=0;r<ranks;++r) match(r);
    // Both sides are already in (local,direction,quadrant) order. The
    // non-owner has only one row in this direction, even on a hanging face.
    for (unsigned r=0;r<ranks;++r) {
        auto& rows=result[r].faces;
        for (unsigned i=0;i<rows.size();++i) {
            auto& f=rows[i];
            if (!f.owner) continue;
            auto& peer=result[f.peer].faces;
            const auto local=border[f.peer].leaves[f.ghost].local;
            const unsigned d=f.direction^1;
            auto j=index[f.peer][f.ghost].first;
            while (j<peer.size() && peer[j].local==local && peer[j].direction<d) ++j;
            if (j==peer.size() || peer[j].local!=local || peer[j].direction!=d || peer[j].peer!=r ||
                peer[j].owner || peer[j].reverse!=UINT32_MAX || border[r].leaves[peer[j].ghost].local!=f.local)
                throw std::logic_error("inconsistent cross-partition reverse index");
            const auto here=peer[j].ghost;
            if (!((border[r].leaves[here].flags|border[f.peer].leaves[f.ghost].flags)&LeafSurface))
                sets.join(index[r][here].component,index[f.peer][f.ghost].component);
            f.reverse=j;
            peer[j].quadrant=f.quadrant;
            peer[j].reverse=i;
        }
    }
    // Give only unseeded components meeting the window an ID. Other
    // components cannot gain or lose reachability through this window.
    std::unordered_map<std::size_t,unsigned> groups;
    for (unsigned r=0;r<exterior.size();++r) {
        auto& edge=exterior[r];
        if (edge.labels.size()!=edge.leaves.size()) throw std::invalid_argument("missing exterior labels");
        for (unsigned i=0;i<edge.leaves.size();++i) {
            auto& x=edge.leaves[i];
            if (x.flags&LeafSurface) {x.zone=mesh::CUT_ZONE;continue;}
            const auto root=sets.root(sets.add(r,edge.labels[i]));
            x.zone=sets.seeded[root] ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
            if (!sets.seeded[root]) {
                if (groups.size()==UINT32_MAX) throw std::length_error("too many exterior components");
                edge.labels[i]=groups.try_emplace(root,unsigned(groups.size())).first->second;
            }
        }
    }
    for (const auto& [id,c]:sets.index) {
        const auto root=sets.root(c);
        if (sets.seeded[root]) result[id>>32].fluidLabels.push_back(unsigned(id));
        else if (!groups.empty()) {
            const auto it=groups.find(root);
            if (it!=groups.end()) result[id>>32].groups.push_back({unsigned(id),it->second});
        }
    }
    for (unsigned r=0;r<ranks;++r) {
        auto& b=border[r];
        auto& labels=result[r].fluidLabels;
        for (std::size_t i=0;i<b.leaves.size();++i) {
            auto& leaf=b.leaves[i];
            leaf.zone=leaf.flags&LeafSurface ? mesh::CUT_ZONE :
                      sets.seeded[sets.root(index[r][i].component)] ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
        }
        std::sort(labels.begin(),labels.end());
    }
    for (unsigned r=0;r<ranks;++r) {
        auto& side=result[r];
        for (auto& f:side.faces) {
            if (f.reverse==UINT32_MAX) throw std::logic_error("missing reverse face");
            auto& entry=index[f.peer][f.ghost];
            if (entry.receiver!=r) {
                entry.receiver=r;
                entry.slot=unsigned(side.ghosts.size());
                side.ghosts.push_back(border[f.peer].leaves[f.ghost]);
                if (!groups.empty() && side.ghosts.back().zone==mesh::GEOM_ZONE) {
                    const auto it=groups.find(sets.root(entry.component));
                    if (it!=groups.end()) side.ghostGroups.push_back({entry.slot,it->second});
                }
            }
            f.ghost=entry.slot;
        }
    }
    return result;
}
} // namespace octree::partition
