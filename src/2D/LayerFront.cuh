#pragma once
#include "QuadTreeData.hpp"

namespace quadtree::layers {

// A clipped set of complete roots can have Morton gaps. A predecessor
// in a different root does not cover a probe into such a gap.
MESH2D_HD bool localNeighbor(DeviceView tree,unsigned x,unsigned y,unsigned h,
                              int dx,int dy,unsigned& j,bool partial) {
    if (!partial) return neighbor(tree,x,y,h,dx,dy,j);
    // The selected rectangle is strictly inside the physical domain.
    const auto key=encode(dx<0 ? x-1 : dx>0 ? x+h : x,dy<0 ? y-1 : dy>0 ? y+h : y);
    j=findLeaf(tree,key);
    return j<tree.count && key<=lastDescendant(tree.grid,tree.codes[j],tree.levels[j]);
}

// A transient face may have more than two subfaces. Cover each whole
// neighboring interval once, including wrapped and nonuniform cases.
template<class Visit>
MESH2D_HD void across(DeviceView t,unsigned i,unsigned d,bool partial,Visit visit) {
    unsigned x,y;
    decode(t.codes[i],x,y);
    const auto h=cellUnits(t.grid,t.levels[i]);
    const int side=d&1 ? 1 : -1;
    for (unsigned step=0;step<h;) {
        unsigned j;
        if (!localNeighbor(t,x+(d>=2 ? step : 0),y+(d<2 ? step : 0),h,
                           d<2 ? side : 0,d<2 ? 0 : side,j,partial)) break;
        visit(j);
        step+=cellUnits(t.grid,t.levels[j]);
    }
}

// All leaves marked on the preceding pass have split. Projecting a
// face path back to the preceding layout can only shorten it, so any
// new demand has at least one new endpoint. Test both directions.
template<class Mark>
MESH2D_HD void inspect(DeviceView t,unsigned i,bool partial,bool second,unsigned lane,Mark mark) {
    const unsigned d=lane&3;
    const unsigned level=t.levels[i];
    const bool cut=t.flags[i]&LeafSurface;
    auto require=[&](unsigned j) {
        if (cut && t.levels[j]<level) mark(j);
        if ((t.flags[j]&LeafSurface) && level<t.levels[j]) mark(i);
    };
    across(t,i,d,partial,[&](unsigned j) {
        if (lane<4) {
            if (t.levels[j]+1u<level) mark(j);
            if (level+1<t.levels[j]) mark(i);
            require(j);
        }
        if (second) across(t,j,lane/4,partial,require);
    });
    if (lane>=4) return;
    unsigned x,y;
    decode(t.codes[i],x,y);
    const auto h=cellUnits(t.grid,t.levels[i]);
    unsigned j;
    if (localNeighbor(t,x,y,h,d&1 ? 1 : -1,d&2 ? 1 : -1,j,partial) &&
        cut!=bool(t.flags[j]&LeafSurface)) require(j);
}

} // namespace quadtree::layers
