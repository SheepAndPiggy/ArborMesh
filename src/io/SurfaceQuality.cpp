#include "SurfaceQuality.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace mesh {
namespace {
struct Sets {
    std::vector<unsigned> parent;
    explicit Sets(std::size_t n):parent(n) {std::iota(parent.begin(),parent.end(),0u);}
    unsigned root(unsigned i) {
        while (parent[i]!=i) {parent[i]=parent[parent[i]]; i=parent[i];}
        return i;
    }
    void join(unsigned i,unsigned j) {
        const auto a=root(i),b=root(j);
        parent[std::max(a,b)]=std::min(a,b);
    }
};

struct Edge {
    unsigned lo,hi,opposite,corner;
    bool operator<(const Edge& rhs) const {
        return std::tie(lo,hi,opposite,corner)<std::tie(rhs.lo,rhs.hi,rhs.opposite,rhs.corner);
    }
};

unsigned vertex(const Geometry& g,unsigned corner) {
    const auto t=g.triangles[corner/3];
    return corner%3==0 ? t.v0 : corner%3==1 ? t.v1 : t.v2;
}
unsigned next(unsigned i) {return i%3==2 ? i-2 : i+1;}

using V=std::array<long double,3>;
V diff(Vec3d a,Vec3d b) {
    return {static_cast<long double>(a.x)-b.x,static_cast<long double>(a.y)-b.y,
            static_cast<long double>(a.z)-b.z};
}
V cross(const V& u,const V& v) {
    return {u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
}
long double dot(const V& u,const V& v) {return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];}
} // namespace

SurfaceQuality inspectSurface(const Geometry& g) {
    const auto n=g.triangles.size();
    if (!n || n>UINT32_MAX/3 || g.positions.size()>UINT32_MAX)
        throw std::invalid_argument("missing or oversized indexed surface");
    for (const auto& p:g.positions)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("nonfinite surface coordinate");

    SurfaceQuality result;
    std::vector<Edge> edges;
    edges.reserve(3*n);
    std::vector<bool> used(g.positions.size()),defect(g.positions.size()),degenerate(n);
    for (unsigned i=0;i<n;++i) {
        const auto [a,b,c]=g.triangles[i];
        if (std::max({a,b,c})>=g.positions.size())
            throw std::invalid_argument("missing vertex at face "+std::to_string(i));
        used[a]=used[b]=used[c]=true;
        const auto u=diff(g.positions[b],g.positions[a]),v=diff(g.positions[c],g.positions[a]);
        const auto w=diff(g.positions[c],g.positions[b]);
        const auto m=cross(u,v);
        const auto area=std::hypot(m[0],m[1],m[2])*.5L;
        const auto shape=area>0 ? 4*std::sqrt(3.L)*area/(dot(u,u)+dot(v,v)+dot(w,w)) : 0.L;
        if (shape<result.minShape || !i) {
            result.minShape=shape;
            result.worstFace=i;
        }
        result.area+=area;
        if (!(area>0)) {
            ++result.degenerateFaces;
            result.firstDefect=std::min(result.firstDefect,i);
            degenerate[i]=true;
            continue;
        }
        for (unsigned j=3*i;j<3*i+3;++j) {
            const auto x=vertex(g,j),y=vertex(g,next(j));
            edges.push_back({std::min(x,y),std::max(x,y),vertex(g,next(next(j))),j});
        }
    }
    result.unusedVertices=std::count(used.begin(),used.end(),false);
    std::sort(edges.begin(),edges.end());
    Sets components(n),fans(3*n);
    for (std::size_t i=0,j;i<edges.size();i=j) {
        const auto e=edges[i];
        ++result.edges;
        const auto first=e.corner;
        unsigned minFace=first/3;
        const bool forward=vertex(g,first)==e.lo;
        for (j=i+1;j<edges.size() && edges[j].lo==e.lo && edges[j].hi==e.hi;++j) {
            const auto k=edges[j].corner;
            minFace=std::min(minFace,k/3);
            components.join(first/3,k/3);
            const bool same=vertex(g,k)==vertex(g,first);
            fans.join(first,same ? k : next(k));
            fans.join(next(first),same ? next(k) : k);
            // A duplicate triangle is encountered on three edges. Count it
            // once on the edge between its two smallest vertex IDs.
            if (edges[j].opposite>e.hi && edges[j].opposite==edges[j-1].opposite) {
                ++result.duplicateFaces;
                result.firstDefect=std::min(result.firstDefect,k/3);
            }
        }
        if (j-i==1) {
            ++result.boundaryEdges;
            result.firstBoundary=std::min(result.firstBoundary,minFace);
        } else if (j-i>2) {
            ++result.nonManifoldEdges;
            defect[e.lo]=defect[e.hi]=true;
            result.firstDefect=std::min(result.firstDefect,minFace);
        } else if (forward==(vertex(g,edges[i+1].corner)==e.lo)) {
            ++result.windingConflicts;
            result.firstDefect=std::min(result.firstDefect,minFace);
        }
    }
    // Vertex-only contacts can have two disjoint fans even when every
    // undirected edge has exactly two oppositely oriented incident faces.
    std::vector<unsigned> fan(g.positions.size(),UINT32_MAX);
    for (unsigned k=0;k<3*n;++k) if (!degenerate[k/3]) {
        const auto v=vertex(g,k),id=fans.root(k);
        if (fan[v]==UINT32_MAX) fan[v]=id;
        else if (fan[v]!=id) {
            defect[v]=true;
            result.firstDefect=std::min(result.firstDefect,fan[v]/3);
        }
    }
    result.nonManifoldVertices=std::count(defect.begin(),defect.end(),true);
    for (unsigned i=0;i<n;++i)
        if (!degenerate[i] && components.root(i)==i) ++result.components;
    if (!result.closed()) return result;

    // Shift each shell independently to avoid cancellation after translation.
    std::vector<long double> volumes(n);
    for (unsigned i=0;i<n;++i) {
        const auto root=components.root(i);
        const auto origin=g.positions[g.triangles[root].v0];
        const auto [a,b,c]=g.triangles[i];
        volumes[root]+=dot(diff(g.positions[a],origin),
                           cross(diff(g.positions[b],origin),diff(g.positions[c],origin)));
    }
    for (unsigned i=0;i<n;++i) if (components.root(i)==i) {
        const auto value=volumes[i]/6;
        result.signedVolume+=value;
        if (value>0) ++result.positiveShells;
        else if (value<0) ++result.negativeShells;
        else {
            ++result.zeroVolumeShells;
            result.firstDefect=std::min(result.firstDefect,i);
        }
    }
    return result;
}
} // namespace mesh
