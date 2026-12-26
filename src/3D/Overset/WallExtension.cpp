#include "WallExtension.hpp"
#include "Interface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace overset::extension {
namespace {
using mesh::Vec3d;
using Key = std::array<double,3>;
Key key(Vec3d p) { return {p.x,p.y,p.z}; }

unsigned root(std::vector<unsigned>& parents, unsigned i) {
    while (parents[i]!=i) {
        parents[i]=parents[parents[i]];
        i=parents[i];
    }
    return i;
}

// Build one block at a time. Coincident points in different moving blocks
// are unrelated. Duplicated interface points of one block move together.
void append(const Block& block, unsigned wallBase, std::vector<Pin>& pins,
            std::vector<Pin>& aliases, std::vector<Row>& rows,
            std::vector<unsigned>& column, std::vector<double>& weights) {
    const auto& v=block.volume;
    const auto& wall=block.wall.geometry;
    const auto base=unsigned(pins.size());
    const auto ids=interface::pointIds(v);
    pins.reserve(pins.size()+ids.size());
    for (auto id:ids) pins.push_back({base+id,UINT32_MAX});

    enum : unsigned char { Interior, Wall, Top };
    std::vector<unsigned char> boundary(ids.size(),Interior);
    interface::visit(block,{},[](unsigned){},[](const auto&,Face,Face,int){},
        [&](Face face,bool top) {
            for (unsigned i:interface::corners(v,ids,face)) {
                if (i==UINT32_MAX) continue;
                const auto kind=top ? Top : Wall;
                if (boundary[i] && boundary[i]!=kind)
                    throw std::invalid_argument("wall and Top share a moving volume vertex");
                boundary[i]=kind;
            }
        });

    std::map<Key,unsigned> surface;
    std::vector<bool> referenced(wall.positions.size());
    for (const auto& t:wall.triangles) {
        referenced.at(t.v0)=true;
        referenced.at(t.v1)=true;
        referenced.at(t.v2)=true;
    }
    for (unsigned i=0;i<wall.positions.size();++i) {
        if (!referenced[i]) continue;
        const auto [it,added]=surface.emplace(key(wall.positions[i]),i);
        if (!added) aliases.push_back({wallBase+it->second,wallBase+i});
    }
    for (unsigned i=0;i<ids.size();++i) if (boundary[i]==Wall) {
        const auto it=surface.find(key(v.points[i]));
        if (it==surface.end()) throw std::invalid_argument(
            "deforming OverSet requires matching wall and near-wall boundary vertex coordinates");
        pins[base+i].wall=wallBase+it->second;
        surface.erase(it);
    }
    if (!surface.empty()) throw std::invalid_argument("unmatched moving wall vertex in near-wall volume");

    std::vector<std::uint64_t> edges;
    std::vector<unsigned> parents(ids.size()+1);
    std::iota(parents.begin(),parents.end(),0u);
    const auto fixed=unsigned(ids.size());
    for (unsigned i=0;i<ids.size();++i) if (boundary[i]) parents[i]=fixed;
    auto add=[&](unsigned a,unsigned b) {
        if (a==b) throw std::invalid_argument("collapsed reference volume edge");
        if (!boundary[a]) edges.push_back((std::uint64_t(a)<<32)|b);
        if (!boundary[b]) edges.push_back((std::uint64_t(b)<<32)|a);
    };
    constexpr int hex[12][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},
                              {0,4},{1,5},{2,6},{3,7}};
    for (unsigned i=0;i<v.types.size();++i) {
        const auto* c=v.connectivity.data()+v.offsets[i];
        if (v.types[i]==10) {
            for (int a=0;a<4;++a) for (int b=a+1;b<4;++b) add(ids[c[a]],ids[c[b]]);
        } else {
            for (const auto& e:hex) add(ids[c[e[0]]],ids[c[e[1]]]);
        }
    }
    std::sort(edges.begin(),edges.end());
    edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    if (edges.size()>UINT32_MAX-column.size()) throw std::length_error("too many moving volume edges");
    const auto start=rows.size();
    for (const auto edge:edges) {
        const unsigned a=edge>>32,b=unsigned(edge);
        const auto p=v.points[a],q=v.points[b];
        const double x=p.x-q.x,y=p.y-q.y,z=p.z-q.z;
        const double weight=1/(x*x+y*y+z*z);
        if (rows.empty() || rows.back().point!=base+a)
            rows.push_back({base+a,unsigned(column.size()),0,0});
        auto& row=rows.back();
        column.push_back(base+b);
        weights.push_back(weight);
        row.diagonal+=weight;
        if (!(weight>0 && std::isfinite(row.diagonal))) throw std::invalid_argument("invalid volume edge weight");
        row.end=column.size();
        const auto u=root(parents,a),w=root(parents,b);
        if (u!=w) parents[std::min(u,w)]=std::max(u,w);
    }
    for (auto i=start;i<rows.size();++i) {
        if (root(parents,rows[i].point-base)!=fixed)
            throw std::invalid_argument("unanchored near-wall component");
    }
}
} // namespace

Extension::Extension(const std::vector<Block>& blocks) {
    std::vector<Pin> pins,aliases;
    std::vector<Row> rows;
    std::vector<unsigned> column;
    std::vector<double> weights;
    unsigned offset=0;
    for (const auto& block:blocks) {
        if (block.wall.geometry.positions.size()>UINT32_MAX-offset ||
            block.volume.points.size()>UINT32_MAX-pins.size()) throw std::length_error("too many deformation points");
        append(block,offset,pins,aliases,rows,column,weights);
        offset+=block.wall.geometry.positions.size();
    }
    pins_.upload(pins);
    aliases_.upload(aliases);
    rows_.upload(rows);
    column_.upload(column);
    weights_.upload(weights);
    displacement_.resizeDiscard(pins.size());
    direction_.resizeDiscard(pins.size());
    direction_.fillBytes(0);
    residual_.resizeDiscard(rows.size());
    product_.resizeDiscard(rows.size());
    invalid_.resizeDiscard(1);
    solve_.resizeDiscard(1);
    // Bound the extra storage even for very large blocks.
    if (!rows.empty()) {
        constexpr std::size_t budget=64ull<<20;
        capacity_=std::min<std::size_t>(historyLimit,budget/(rows.size()*sizeof(Mode)));
        history_.resizeDiscard(capacity_*rows.size());
    }
}
} // namespace overset::extension
