#pragma once
#include "LeafMap3D.hpp"
#include "PeriodicPairs3D.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace twin {
using namespace mesh3d;
using namespace octree;

template<class T>
std::vector<T> download(const T* device,std::size_t n) {
    std::vector<T> data(n);
    if (n) gpu::check(cudaMemcpy(data.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost),"read topology audit");
    return data;
}

struct Layout {
    std::vector<MortonCode> codes;
    std::vector<Level> levels;
    MortonCode end(const GridGeometry& g,unsigned i) const {
        return lastDescendant(g,codes[i],levels[i]);
    }
};

// Establish the two rank arrays independently by a linear CPU sweep of
// intersections. Each intersection must cover the smaller of the two leaves.
inline std::array<std::size_t,3> auditMap(const Layout& a,const Layout& b,LeafMapView3D map,
                                          const GridGeometry& grid) {
    const unsigned n=a.codes.size(),m=b.codes.size();
    if (map.oldCount!=n || map.newCount!=m) throw std::runtime_error("wrong transition dimensions");
    std::vector<unsigned> f,r;
    if (map.oldToNew) {
        f=download(map.oldToNew,std::size_t(n)+1);
        r=download(map.newToOld,std::size_t(m)+1);
        map.oldToNew=f.data();
        map.newToOld=r.data();
    }
    unsigned i=0,j=0;
    std::array<std::size_t,3> counts{};
    while (i<n && j<m) {
        const auto x=a.end(grid,i),y=b.end(grid,j);
        const auto s=map.newForOld(i),t=map.oldForNew(j);
        const auto relation=a.levels[i]==b.levels[j] ? LeafChange::Unchanged :
                            a.levels[i]<b.levels[j] ? LeafChange::Refined : LeafChange::Coarsened;
        const auto low=std::max(a.codes[i],b.codes[j]);
        const auto high=std::min(x,y);
        const auto width=MortonCode{1}<<(3*(grid.unitLevel-std::max(a.levels[i],b.levels[j])));
        if (low>high || high-low+1!=width ||
            (low==a.codes[i])!=(s.begin==j) || (low==b.codes[j])!=(t.begin==i) ||
            (x<=y)!=(s.end==j+1) || (y<=x)!=(t.end==i+1) ||
            s.change!=relation || t.change!=relation)
            throw std::runtime_error("wrong bidirectional leaf coverage");
        ++counts[unsigned(relation)];
        i+=x<=y;
        j+=y<=x;
    }
    if (i!=n || j!=m) throw std::runtime_error("incomplete transition");
    return counts;
}

// Verify both sides without relying on the device neighbor probes.
// Every emitted pair is a real, disjoint patch. Their summed areas in
// exact integer lattice units must equal the complete periodic planes.
inline unsigned auditPairs(const Layout& layout,const GridGeometry& g,std::span<const PeriodicPair3D> device) {
    const auto pairs=download(device.data(),device.size());
    std::array<std::uint64_t,3> area{};
    unsigned hanging=0;
    std::array<unsigned,3> key{};
    bool first=true;
    for (const auto& p:pairs) {
        const unsigned a=p.axis,b=a ? 0 : 1,c=a==2 ? 1 : 2;
        const std::array<unsigned,3> next{p.low,a,p.lowPart};
        if (a>=3 || !g.isPeriodic(a) || p.low>=layout.codes.size() || p.high>=layout.codes.size() ||
            (!first && !(key<next))) throw std::runtime_error("unexpected pair ordering");
        key=next;
        first=false;
        unsigned x[3],y[3];
        morton::decode(layout.codes[p.low],x[0],x[1],x[2]);
        morton::decode(layout.codes[p.high],y[0],y[1],y[2]);
        const auto h=cellUnits(g,layout.levels[p.low]),k=cellUnits(g,layout.levels[p.high]);
        const auto size=std::min(h,k);
        if (x[a] || y[a]+k!=g.unitCount[a] || std::max(h,k)>2*size ||
            std::max(x[b],y[b])+size!=std::min(x[b]+h,y[b]+k) ||
            std::max(x[c],y[c])+size!=std::min(x[c]+h,y[c]+k))
            throw std::runtime_error("unbalanced or disjoint periodic patch");
        const auto q=(std::max(x[b],y[b])-std::min(x[b],y[b]))/size+
                   2*(std::max(x[c],y[c])-std::min(x[c],y[c]))/size;
        if (p.lowPart!=(h>k?q:PeriodicPair3D::whole) || p.highPart!=(h<k?q:PeriodicPair3D::whole))
            throw std::runtime_error("wrong periodic subface");
        hanging+=h!=k;
        area[a]+=std::uint64_t(size)*size;
    }
    for (int a=0;a<3;++a)
        if (area[a]!=(g.isPeriodic(a) ? std::uint64_t(g.unitCount[(a+1)%3])*g.unitCount[(a+2)%3] : 0))
            throw std::runtime_error("periodic area mismatch");
    return hanging;
}

struct Topology {
    LeafMap3D map;
    LeafMapView3D transition{};
    PeriodicPairs3D table;
    Layout previous;
    bool ready=false;
    double mapMs=0,pairMs=0;

    void update(OcTreeDeviceView t,bool adaptive,bool tracked,LeafMapView3D current) {
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        if (tracked) transition=current;
        else if (adaptive) {
            if (ready) transition=map.advance(t);
            else map.capture(t);
            gpu::check(cudaDeviceSynchronize(),"finish transition");
        } else transition=LeafMapView3D::identity(t.count);
        const auto middle=Clock::now();
        if (!ready || adaptive) {
            table.build(t);
            gpu::check(cudaDeviceSynchronize(),"finish periodic pairs");
        }
        const auto end=Clock::now();
        mapMs=std::chrono::duration<double,std::milli>(middle-start).count();
        pairMs=std::chrono::duration<double,std::milli>(end-middle).count();
        ready=true;
    }

    void audit(unsigned frame,OcTreeDeviceView t) {
        Layout now{download(t.codes,t.count),download(t.levels,t.count)};
        const auto hanging=auditPairs(now,t.grid,table.pairs());
        std::array<std::size_t,3> counts{};
        if (frame) counts=auditMap(previous,now,transition,t.grid);
        std::cout<<frame<<','<<t.count<<','<<table.pairs().size()<<','<<hanging
                 <<','<<counts[0]<<','<<counts[1]<<','<<counts[2]<<'\n';
        previous=std::move(now);
    }
};
} // namespace twin
