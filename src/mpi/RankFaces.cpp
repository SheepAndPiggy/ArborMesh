#include "RankFaces.hpp"
#include <algorithm>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace octree::partition {
namespace {
using Bytes=std::vector<std::uint8_t>;

// Consecutive entries on a root face often have small index differences.
void put(Bytes& data,unsigned n) {
    while (n>=128) {
        data.push_back(std::uint8_t(n|128));
        n>>=7;
    }
    data.push_back(std::uint8_t(n));
}

struct Reader {
    const Bytes& data;
    std::size_t pos=0;
    unsigned get() {
        unsigned value=0;
        for (unsigned shift=0;shift<=28;shift+=7) {
            const unsigned b=data.at(pos++);
            if (shift==28 && b>15) break;
            value|=(b&127)<<shift;
            if (b<128) return value;
        }
        throw std::invalid_argument("invalid MPI face index");
    }
    void done() const {
        if (pos!=data.size()) throw std::invalid_argument("trailing MPI face records");
    }
};

constexpr unsigned cut=128,changed=64,shared=32;
struct Remote {
    unsigned local,label;
    Level level;
    bool repeated;
};

std::uint64_t id(unsigned rank,unsigned index) {return (std::uint64_t(rank)<<32)|index;}

// Only labels from seeds and open inter-rank contacts enter this graph.
std::unordered_set<std::uint64_t> reachable(std::span<const RankFaces::Link> graph) {
    std::unordered_map<std::uint64_t,std::vector<std::uint64_t>> neighbors;
    std::vector<std::uint64_t> work;
    for (auto [a,b]:graph) {
        if (a==b) work.push_back(a);
        else {
            neighbors[a].push_back(b);
            neighbors[b].push_back(a);
        }
    }
    std::unordered_set<std::uint64_t> open;
    while (!work.empty()) {
        const auto a=work.back();
        work.pop_back();
        if (!open.insert(a).second) continue;
        const auto it=neighbors.find(a);
        if (it!=neighbors.end()) work.insert(work.end(),it->second.begin(),it->second.end());
    }
    return open;
}
} // namespace

RankFaces::RankFaces(const GridGeometry& grid,std::span<const Range> ranges,unsigned rank,const Border& input)
    :grid_(grid),rank_(rank),ranks_(ranges.size()),local_(input) {
    if (rank>=ranks_ || input.labels.size()!=input.leaves.size() || input.leaves.size()>UINT32_MAX)
        throw std::invalid_argument("invalid local MPI border");
    const auto mask=unitsPerRoot(grid)-1;
    const auto rootMask=~lastDescendant(grid,0,kBaseLevel);
    unsigned current[6]{};
    MortonCode root=UINT64_MAX;
    visits_.reserve(input.leaves.size());
    for (unsigned i=0;i<input.leaves.size();++i) {
        const auto& leaf=input.leaves[i];
        if (!ranges[rank].owns(leaf.code) || leaf.level<kBaseLevel || leaf.level>grid.unitLevel ||
            (i && (input.leaves[i-1].local>=leaf.local || input.leaves[i-1].code>=leaf.code)))
            throw std::invalid_argument("unsorted MPI border");
        if (root!=(leaf.code&rootMask)) {
            root=leaf.code&rootMask;
            std::fill_n(current,6,UINT32_MAX);
        }
        unsigned u[3];
        morton::decode(leaf.code,u[0],u[1],u[2]);
        const auto h=cellUnits(grid,leaf.level);
        for (unsigned d=0;d<6;++d) {
            if ((u[d/2]+(d&1 ? h:0))&mask) continue;
            auto& slot=current[d];
            if (slot==UINT32_MAX) {
                const auto p=probe(grid,u,h,d);
                if (!matches(ranges[rank],p,true)) continue;
                slot=strips_.size();
                strips_.push_back({d&1 ? root : (p&rootMask),owner(ranges,p),d,{}});
            }
            if (visits_.size()==UINT32_MAX) throw std::length_error("too many MPI border faces");
            strips_[slot].visits.push_back(visits_.size());
            visits_.push_back({i});
        }
    }
    // The positive side disambiguates the two seams of a two-root
    // periodic line. Both ranks obtain the same order without exchanging keys.
    std::sort(strips_.begin(),strips_.end(),[](const Strip& a,const Strip& b) {
        return std::tuple(a.peer,a.positive,a.direction/2)<std::tuple(b.peer,b.positive,b.direction/2);
    });
}

RankFaces::Packets RankFaces::describe() const {
    Packets out(ranks_);
    const auto width=std::uint64_t(unitsPerRoot(grid_));
    for (const auto& s:strips_) {
        auto& data=out[s.peer];
        put(data,s.visits.size());
        unsigned previous=0,label=UINT32_MAX;
        std::uint64_t area=0;
        for (const auto j:s.visits) {
            const auto i=visits_[j].leaf;
            const auto& leaf=local_.leaves[i];
            const auto h=std::uint64_t(cellUnits(grid_,leaf.level));
            area+=h*h;
            const unsigned tag=leaf.flags&LeafSurface ? cut : local_.labels[i]!=label ? changed : 0;
            // Only leaves touching several root faces can reappear on
            // a different strip. The five low bits suffice up to level 22.
            const bool multiple=(j && visits_[j-1].leaf==i) ||
                (j+1<visits_.size() && visits_[j+1].leaf==i);
            data.push_back(std::uint8_t(tag|(multiple ? shared:0)|leaf.level));
            put(data,leaf.local-previous);
            previous=leaf.local;
            if (tag==changed) put(data,label=local_.labels[i]);
        }
        if (area!=width*width) throw std::invalid_argument("incomplete MPI root face");
    }
    return out;
}

RankFaces::Packets RankFaces::match(const Packets& descriptions) {
    std::vector<Reader> readers;
    for (const auto& data:descriptions) readers.push_back({data});
    std::vector<Remote> remote;
    std::vector<InterfaceFace3D> rows;
    rows.reserve(visits_.size());
    result_.ghosts.reserve(visits_.size());
    labels_.reserve(visits_.size());
    std::unordered_map<std::uint64_t,unsigned> ghosts;
    std::set<Link> unique;
    for (auto seed:local_.seeds) unique.insert({id(rank_,seed),id(rank_,seed)});
    std::uint64_t incoming=0;
    for (auto& s:strips_) {
        auto& read=readers.at(s.peer);
        const auto n=s.incoming=read.get();
        if (!n || n>4ull*s.visits.size() || s.visits.size()>4ull*n || incoming+n>UINT32_MAX)
            throw std::invalid_argument("invalid MPI face count");
        remote.clear();
        unsigned previous=0,label=UINT32_MAX;
        for (unsigned i=0;i<n;++i) {
            const auto tag=read.data.at(read.pos++);
            const Level level=tag&31;
            const auto step=read.get();
            if (tag&changed) label=read.get();
            if (!level || level>grid_.unitLevel || (i && !step) || step>=UINT32_MAX-previous ||
                (!(tag&cut) && label==UINT32_MAX))
                throw std::invalid_argument("invalid MPI face record");
            previous+=step;
            remote.push_back({previous,tag&cut ? UINT32_MAX : label,level,bool(tag&shared)});
        }

        // The projection onto the two tangent axes is a quadtree in
        // Morton order on both sides. At the same unconsumed corner
        // we can only meet 1:1, 1:4 or 4:1. No predecessor search.
        const auto d=s.direction;
        unsigned i=0,j=0;
        while (i<s.visits.size() && j<n) {
            const auto level=local_.leaves[visits_[s.visits[i]].leaf].level;
            const int delta=int(remote[j].level)-level;
            const unsigned left=delta<0 ? 4 : 1,right=delta>0 ? 4 : 1;
            const auto parts=std::max(left,right);
            if (delta< -1 || delta>1 || s.visits.size()-i<left || n-j<right ||
                rows.size()>UINT32_MAX-parts)
                throw std::invalid_argument("unbalanced MPI face");
            const bool home=delta>0 || (!delta && (d&1));
            unsigned ghost=0;
            for (unsigned k=0;k<parts;++k) {
                auto& visit=visits_[s.visits[i+(left==4 ? k:0)]];
                const auto& a=local_.leaves[visit.leaf];
                const auto slot=j+(right==4 ? k:0);
                const auto& b=remote[slot];
                if (a.level!=level || b.level!=remote[j].level)
                    throw std::invalid_argument("inconsistent MPI fan");
                unsigned u[3];
                morton::decode(a.code,u[0],u[1],u[2]);
                const auto h=cellUnits(grid_,a.level);
                const auto p=probe(grid_,u,h,d,right==4 ? k : 0);
                const auto code=p&~lastDescendant(grid_,0,b.level);
                const bool wrap=d&1 ? u[d/2]+h==grid_.unitCount[d/2] : !u[d/2];
                const bool blocked=b.label==UINT32_MAX;
                // Four fine visits see one coarse ghost. Across strips
                // only the repeated edge and corner records need a lookup.
                if (!k || right==4) {
                    ghost=result_.ghosts.size();
                    if (b.repeated) ghost=ghosts.try_emplace(id(s.peer,b.local),ghost).first->second;
                }
                if (ghost==result_.ghosts.size()) {
                    result_.ghosts.push_back({code,b.local,b.level,std::uint8_t(blocked ? LeafSurface : 0),0});
                    labels_.push_back(id(s.peer,b.label));
                } else if (result_.ghosts[ghost].code!=code || result_.ghosts[ghost].level!=b.level ||
                           labels_[ghost]!=id(s.peer,b.label))
                    throw std::invalid_argument("inconsistent MPI ghost");
                if (home && !blocked && !(a.flags&LeafSurface))
                    unique.insert({id(rank_,local_.labels[visit.leaf]),id(s.peer,b.label)});
                if (!visit.count) visit.first=rows.size();
                ++visit.count;
                rows.push_back({a.local,ghost,unsigned(incoming+slot),std::uint8_t(d),
                                std::uint8_t(parts==4 ? k:4),home,wrap,s.peer});
            }
            i+=left;
            j+=right;
        }
        if (i!=s.visits.size() || j!=n) throw std::invalid_argument("incomplete MPI fan");
        incoming+=n;
    }
    for (const auto& r:readers) r.done();
    links_.assign(unique.begin(),unique.end());
    // Restore the public local index order. The peer needs only the
    // starting row of each visit, even for a four-quadrant fan.
    result_.faces.reserve(rows.size());
    for (auto& v:visits_) {
        const auto begin=rows.begin()+v.first;
        v.first=result_.faces.size();
        result_.faces.insert(result_.faces.end(),begin,begin+v.count);
    }
    Packets out(ranks_);
    for (const auto& s:strips_) {
        unsigned previous=0;
        for (const auto j:s.visits) {
            const auto first=visits_[j].first;
            put(out[s.peer],first-previous);
            previous=first;
        }
    }
    return out;
}

Stitch RankFaces::finish(const Packets& starts,std::span<const Link> graph) {
    std::vector<Reader> readers;
    for (const auto& data:starts) readers.push_back({data});
    std::vector<unsigned> reverse;
    reverse.reserve(result_.ghosts.size());
    for (const auto& s:strips_) {
        unsigned offset=0;
        for (unsigned j=0;j<s.incoming;++j) {
            const auto delta=readers.at(s.peer).get();
            if ((j && !delta) || delta>=UINT32_MAX-offset) throw std::invalid_argument("bad MPI face start");
            offset+=delta;
            reverse.push_back(offset);
        }
    }
    for (const auto& r:readers) r.done();
    for (auto& f:result_.faces)
        f.reverse=reverse.at(f.reverse)+(!f.owner && f.quadrant<4 ? f.quadrant:0);

    const auto open=reachable(graph);
    for (const auto node:open) if ((node>>32)==rank_) result_.fluidLabels.push_back(unsigned(node));
    std::sort(result_.fluidLabels.begin(),result_.fluidLabels.end());
    for (unsigned i=0;i<labels_.size();++i) {
        auto& ghost=result_.ghosts[i];
        ghost.zone=ghost.flags&LeafSurface ? mesh::CUT_ZONE :
                   open.contains(labels_[i]) ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
    }
    return std::move(result_);
}
} // namespace octree::partition
