#include "AdaptiveMotion2D.hpp"
#include "VolumeMesh.hpp"
#include <fstream>
#include <iomanip>
#include <numeric>
#include <tuple>

namespace mesh2d {
namespace {
using Ring = std::vector<Vec2>;
using Quad = std::array<Vec2,4>;
using Span = std::tuple<double,double,unsigned,bool>; // t0, t1, donor, from history

bool inside(const Ring& ring, Vec2 p) {
    bool result = false;
    Vec2 a = ring.back();
    for (auto b : ring) {
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < a.x + (b.x-a.x)*((p.y-a.y)/(b.y-a.y))) result = !result;
        a = b;
    }
    return result;
}

Quad vertices(const Mesh& mesh, unsigned id) {
    const auto q = mesh.quads[id];
    return {mesh.points[q[0]], mesh.points[q[1]], mesh.points[q[2]], mesh.points[q[3]]};
}

// Clip a receiver edge to the four interior half-planes of a convex donor.
void clip(Vec2 a, Vec2 b, const Quad& q, unsigned donor, std::vector<Span>& spans, bool reused=false) {
    double lo = 0, hi = 1;
    for (int e=0; e<4; ++e) {
        const auto d = q[(e+1)%4]-q[e];
        const double x = cross(d,a-q[e]), y = cross(d,b-q[e]);
        if (x < 0 && y < 0) return;
        if (x < 0) lo = std::max(lo,x/(x-y));
        if (y < 0) hi = std::min(hi,x/(x-y));
    }
    if (hi > lo) spans.emplace_back(lo,hi,donor,reused);
}

std::array<double,4> weights(const Quad& q, Vec2 target) {
    const auto a = q[1]-q[0], b = q[3]-q[0], c = (q[2]-q[3])-a;
    double u = .5, v = .5;
    for (int step=0; step<24; ++step) {
        const auto r = a*u + b*v + c*(u*v) - (target-q[0]);
        if (length(r) <= 1e-12*std::max(length(a),length(b))) {
            if (!(u >= -1e-9 && u <= 1+1e-9 && v >= -1e-9 && v <= 1+1e-9)) break;
            u = std::clamp(u,0.,1.);
            v = std::clamp(v,0.,1.);
            return {(1-u)*(1-v), u*(1-v), u*v, (1-u)*v};
        }
        const auto du = a+c*v, dv = b+c*u;
        const double det = cross(du,dv);
        if (!(det > 0)) break;
        u -= cross(r,dv)/det;
        v -= cross(du,r)/det;
    }
    throw std::runtime_error("Failed 2D donor inverse mapping");
}

// Index only the retained Top strip, not the entire background.
struct Strip {
    struct Node { Box box; unsigned left, right, cell; };
    std::vector<Node> nodes;
    unsigned build(const Mesh& mesh, std::vector<unsigned>& cells, unsigned lo, unsigned hi) {
        const unsigned id = nodes.size();
        auto box = [&](unsigned i) {
            const auto q = mesh.quads[i];
            return Box{mesh.points[q[0]], mesh.points[q[2]]};
        };
        Box b = box(cells[lo]);
        for (unsigned i=lo+1; i<hi; ++i) {
            const Box t = box(cells[i]);
            b.lo = {std::min(b.lo.x,t.lo.x),std::min(b.lo.y,t.lo.y)};
            b.hi = {std::max(b.hi.x,t.hi.x),std::max(b.hi.y,t.hi.y)};
        }
        nodes.push_back({b,0,0,cells[lo]});
        if (hi-lo > 1) {
            const unsigned mid = lo+(hi-lo)/2;
            std::nth_element(cells.begin()+lo,cells.begin()+mid,cells.begin()+hi,[&](unsigned i,unsigned j) {
                return b.hi.x-b.lo.x > b.hi.y-b.lo.y ? box(i).lo.x < box(j).lo.x : box(i).lo.y < box(j).lo.y;
            });
            nodes[id].left = build(mesh,cells,lo,mid);
            nodes[id].right = build(mesh,cells,mid,hi);
        }
        return id;
    }
    template<class F> void visit(Box b, F visitCell, unsigned id=0) const {
        const auto& n = nodes[id];
        if (!overlaps(b,n.box)) return;
        if (!n.left) visitCell(n.cell,n.box);
        else {
            visit(b,visitCell,n.left);
            visit(b,visitCell,n.right);
        }
    }
};
}

OversetInput::OversetInput(const std::vector<std::string>& paths) {
    if (paths.empty() || paths.size()>255) throw std::invalid_argument("Expected 1..255 OverSet blocks");
    for (const auto& path : paths) {
        auto block = readGeometry(path);
        auto& rings = block.loops;
        if (rings.size()<2) throw std::invalid_argument("OverSet requires wall and explicit Top rings");
        for (auto& ring : rings) {
            if (ring.front().x==ring.back().x && ring.front().y==ring.back().y) ring.pop_back();
            if (ring.size()!=rings.front().size()) throw std::invalid_argument("Unequal OverSet ring counts");
        }
        double area = 0;
        for (unsigned i=1; i+1<rings.front().size(); ++i)
            area += cross(rings.front()[i]-rings.front()[0],rings.front()[i+1]-rings.front()[0]);
        if (area<0) for (auto& ring : rings) std::reverse(ring.begin(),ring.end());
        for (unsigned j=1; j<rings.size(); ++j)
            if (!inside(rings[j],rings[j-1][0])) throw std::invalid_argument("Expected nested rings from wall to Top");
        for (const auto& other : top.loops)
            if (inside(other,rings.back()[0]) || inside(rings.back(),other[0]))
                throw std::invalid_argument("2D Top blocks must be disjoint");
        wall.loops.push_back(rings.front());
        top.loops.push_back(rings.back());
        blocks.push_back(std::move(block));
    }
    validateGeometry(top);
}

namespace {
struct History {
    const std::vector<Transfer>& links;
    const std::vector<unsigned>& remap;
    AdaptiveStats& stats;
};

struct Edge {
    unsigned cell, side;
    std::vector<Span> spans;
    bool complete = false;
    std::size_t reused = 0;

    void search(Vec2 a, Vec2 b, const Quad& q, unsigned donor) {
        if (complete) return;
        for (std::size_t i=0;i<reused;++i)
            if (std::get<2>(spans[i])==donor) return;
        clip(a,b,q,donor,spans);
    }
};

// Previous receiver groups are ordered by cell and edge. The Morton merge
// preserves this order even when compact indices change after hole cutting.
void revalidate(const History& old, const Mesh& m, std::vector<Edge>& edges) {
    std::size_t pos=0;
    for (const auto& link : old.links) {
        const unsigned r=old.remap[link.receiver], d=old.remap[link.donor];
        if (r==UINT32_MAX || d==UINT32_MAX) continue;
        while (pos<edges.size() && std::tie(edges[pos].cell,edges[pos].side)<std::tie(r,link.edge)) ++pos;
        if (pos==edges.size()) break;
        auto& e=edges[pos];
        if (e.cell!=r || e.side!=link.edge) continue;
        const auto q=vertices(m,r), donor=vertices(m,d);
        const auto a=q[e.side], b=q[(e.side+1)%4];
        // On a shared donor boundary two cells can cover the same interval.
        // Let the full deterministic ordering select the tie in that case.
        bool aligned=false;
        for (int k=0;k<4;++k) {
            const auto side=donor[(k+1)%4]-donor[k];
            if (cross(side,a-donor[k])==0 && cross(side,b-donor[k])==0) aligned=true;
        }
        if (!aligned) clip(a,b,donor,d,e.spans,true);
    }
    for (auto& edge : edges) {
        edge.reused=edge.spans.size();
        std::sort(edge.spans.begin(),edge.spans.end());
        double end=0;
        for (auto [lo,hi,id,reused] : edge.spans) {
            if (lo>end) break;
            end=std::max(end,hi);
        }
        edge.complete=end==1;
        if (edge.complete) ++old.stats.cachedEdges;
        else ++old.stats.searchedEdges;
    }
}
}

// Static exports compact the background. With a fixed layout the unperforated
// mesh is already available and inactive cells keep their original IDs.
static void connectOverset(OversetMesh& result, const OversetInput& input, const quadtree::HostData& leaves,
                    const quadtree::GridGeometry& grid, std::size_t fixedPoints, History* history=nullptr) {
    result.links.clear();
    auto& m = result.mesh;
    std::vector<unsigned> strip;
    std::vector<Edge> edges;
    std::vector<std::size_t> first;
    quadtree::HostData active;
    for (std::size_t i=0; i<leaves.codes.size(); ++i) {
        if (!fixedPoints && leaves.zones[i]==mesh::GEOM_ZONE) continue;
        const unsigned id = fixedPoints ? i : active.codes.size();
        if (!fixedPoints) {
            active.codes.push_back(leaves.codes[i]);
            active.levels.push_back(leaves.levels[i]);
            active.zones.push_back(mesh::FLUID_ZONE);
        }
        first.push_back(edges.size());
        if (leaves.zones[i]!=mesh::CUT_ZONE) continue;
        strip.push_back(id);
        // Top is uniformly refined to the level cap. No neighbor can be finer.
        unsigned x,y;
        quadtree::decode(leaves.codes[i],x,y);
        const auto h = quadtree::cellUnits(grid,leaves.levels[i]);
        if (!x || !y || x+h==grid.unitCount[0] || y+h==grid.unitCount[1])
            throw std::invalid_argument("Top needs clearance from domain boundary");
        const unsigned xs[] = {x,x+h,x,x-1}, ys[] = {y-1,y,y+h,y};
        for (unsigned e=0;e<4;++e) {
            const auto key = quadtree::encode(xs[e],ys[e]);
            const auto j = std::upper_bound(leaves.codes.begin(),leaves.codes.end(),key)-leaves.codes.begin()-1;
            if (leaves.zones[j]==mesh::GEOM_ZONE) edges.push_back({id,e,{}});
        }
    }
    first.push_back(edges.size());
    if (strip.empty() || edges.empty()) throw std::invalid_argument("No resolved Top hole; increase --level");
    if (!fixedPoints) m = makeMesh(grid,active);
    const auto bgCount = fixedPoints ? leaves.codes.size() : active.codes.size();
    const bool reuse = m.quads.size() > bgCount;
    std::size_t point = fixedPoints ? fixedPoints : m.points.size();
    std::size_t next = bgCount;
    m.oversetState.assign(m.quads.size(),1);
    m.blockId.assign(m.quads.size(),0);
    if (fixedPoints) {
        for (std::size_t i=0;i<bgCount;++i)
            if (leaves.zones[i]==mesh::GEOM_ZONE) m.oversetState[i] = 0;
    }
    for (unsigned i : strip) m.oversetState[i] = 2;
    const auto backgroundEdges=edges.size();
    unsigned blockId = 0;
    for (const auto& block : input.blocks) {
        ++blockId;
        const auto& rings = block.loops;
        const unsigned n = rings.front().size();
        const auto base = point;
        if (base + n*rings.size() >= UINT32_MAX) throw std::length_error("Too many 2D points");
        point += n*rings.size();
        if (!reuse) m.points.resize(point);
        auto dst = m.points.begin()+base;
        for (const auto& ring : rings) dst = std::copy(ring.begin(),ring.end(),dst);
        for (unsigned j=1;j<rings.size();++j) for (unsigned k=0;k<n;++k) {
            const unsigned a = base+(j-1)*n+k, b = base+(j-1)*n+(k+1)%n;
            const unsigned donor = next++;
            if (!reuse) {
                m.quads.push_back({a,a+n,b+n,b});
                m.levels.push_back(0);
                m.boundaryMask.push_back(0);
                m.oversetState.push_back(3);
                m.blockId.push_back(blockId);
            } else {
                m.oversetState[donor] = 3;
                m.blockId[donor] = blockId;
            }
            if (j+1==rings.size()) edges.push_back({donor,1,{}});
        }
    }
    if (history) revalidate(*history,m,edges);
    const bool allCached = history && std::all_of(edges.begin(),edges.begin()+backgroundEdges,
        [](const Edge& e){return e.complete;});
    Strip index;
    index.build(m,strip,0,strip.size());
    std::size_t topEdge = backgroundEdges;
    next = bgCount;
    for (const auto& block : input.blocks) {
        const auto& rings = block.loops;
        const unsigned n = rings.front().size();
        for (unsigned j=1;j<rings.size();++j) for (unsigned k=0;k<n;++k) {
            const unsigned donor = next++;
            const auto q = vertices(m,donor);
            const auto blockId = m.blockId[donor];
            Box box{q[0],q[0]};
            for (int t=0;t<4;++t) {
                if (!(cross(q[(t+1)%4]-q[t],q[(t+2)%4]-q[t])>0))
                    throw std::invalid_argument("Inverted or nonconvex near-wall quad; check ring correspondence");
                box.lo = {std::min(box.lo.x,q[t].x),std::min(box.lo.y,q[t].y)};
                box.hi = {std::max(box.hi.x,q[t].x),std::max(box.hi.y,q[t].y)};
            }
            const bool outer = j+1==rings.size();
            if (allCached && j!=1 && !outer) continue;
            index.visit(box,[&](unsigned cell,Box bounds) {
                if (j==1 && segmentIntersectsBox({q[3],q[0],0,0,{},{}},bounds))
                    throw std::invalid_argument("Wall and Top share a leaf; increase --level");
                auto bg = vertices(m,cell);
                if (outer && segmentIntersectsBox({q[1],q[2],0,0,{},{}},bounds)) {
                    auto& owner = m.blockId[cell];
                    if (owner && owner!=blockId) throw std::invalid_argument("Top blocks share a leaf; increase --level");
                    owner = blockId;
                    edges[topEdge].search(q[1],q[2],bg,cell);
                }
                for (auto i=first[cell]; i<first[cell+1]; ++i) {
                    auto& e = edges[i];
                    e.search(bg[e.side],bg[(e.side+1)%4],q,donor);
                }
            });
            if (outer) ++topEdge;
        }
    }
    for (unsigned i : strip) if (!m.blockId[i])
        throw std::runtime_error("Top cell has no block owner");
    m.zones.resize(m.quads.size(),mesh::FLUID_ZONE);
    std::vector<bool> hasHole(input.blocks.size()+1);
    for (auto& edge : edges) {
        const auto q = vertices(m,edge.cell);
        const auto a = q[edge.side], b = q[(edge.side+1)%4];
        if (!edge.complete) std::sort(edge.spans.begin(),edge.spans.end());
        double start = 0;
        for (auto [lo,hi,donor,reused] : edge.spans) {
            if (hi <= start) continue;
            if (lo > start+1e-10) break;
            const auto mid = a+(b-a)*(.5*(start+hi));
            if (history && reused)
                ++history->stats.reusedLinks;
            if (edge.cell<bgCount) hasHole[m.blockId[donor]]=true;
            result.links.push_back({edge.cell,edge.side,donor,start,hi,weights(vertices(m,donor),mid)});
            start = hi;
        }
        if (start < 1-1e-10) throw std::runtime_error("Uncovered 2D receiver edge; check Top clearance and level");
    }
    if (std::find(hasHole.begin()+1,hasHole.end(),false)!=hasHole.end())
        throw std::invalid_argument("Unresolved OverSet block; increase --level");
}

void AdaptiveMotion2D::reconnect() {
    // Cache keys are the unperforated Morton leaf and the local near-wall
    // ordinal. Never reuse a compact ID directly across frames.
    std::vector<unsigned> remap(frame_.mesh.quads.size(),UINT32_MAX);
    std::vector<unsigned> active(layout_.codes.size(),UINT32_MAX);
    unsigned count=0;
    for (std::size_t i=0;i<active.size();++i) {
        if (layout_.zones[i]==mesh::GEOM_ZONE) continue;
        active[i]=count++;
        const auto old=previous_[i];
        if (layout_.zones[i]==mesh::CUT_ZONE && old!=UINT32_MAX && old<compact_.size() &&
            compact_[old]!=UINT32_MAX) remap[compact_[old]]=active[i];
    }
    for (std::size_t i=backgroundCount_;i<remap.size();++i)
        remap[i]=count+(i-backgroundCount_);
    History history{frame_.links,remap,stats_};
    OversetMesh next;
    connectOverset(next,*posed_,layout_,tree_.grid(),0,&history);
    frame_=std::move(next);
    compact_=std::move(active);
    backgroundCount_=count;
}

void FixedMotion2D::reconnect() {
    connectOverset(frame_,*posed_,layout_,tree_.grid(),fixedPoints_);
}

OversetMesh assembleOverset(const OversetInput& input, const quadtree::QuadTreeData& tree) {
    if (!tree.hasZones()) throw std::invalid_argument("Classify against Top before assembly");
    OversetMesh result;
    connectOverset(result,input,tree.download(),tree.grid(),0);
    return result;
}

void OversetMesh::writeLinks(const std::string& path) const {
    std::ofstream out(path);
    out << "receiver,edge,donor,t0,t1,w0,w1,w2,w3\n" << std::setprecision(17);
    for (const auto& l : links) {
        out << l.receiver << ',' << l.edge << ',' << l.donor << ',' << l.begin << ',' << l.end;
        for (double w : l.weights) out << ',' << w;
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Failed writing 2D OverSet links: "+path);
}
}
