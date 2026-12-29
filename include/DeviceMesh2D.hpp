#pragma once
#include "QuadTreeData.hpp"
#include "VolumeMesh.hpp"
#include <type_traits>

namespace mesh2d {

// Corner order matches VTU. A near-wall quad has edge 1 on the Top when
// outer != UINT32_MAX, and edge 3 on the physical wall when wall is true.
struct DeviceQuad2D {
    Vec2 p[4];
    MESH2D_HD Vec2 operator[](unsigned corner) const { return p[corner&3]; }
};
struct DeviceNear2D {
    DeviceQuad2D quad;
    unsigned block, outer;
    unsigned wall, layer; // wall is 0/1; layers start at 1
    unsigned points[4]; // near-wall node indices, independent of background vertices
    unsigned adjacent[4]; // local near-wall cell IDs or UINT32_MAX on wall/Top
};

// The donor coordinates (u,v) refer to the midpoint of [begin,end].
struct DeviceTransfer2D {
    unsigned receiver, edge, donor, block; // one-based near-wall block
    double begin, end, u, v;
    MESH2D_HD double weight(unsigned corner) const {
        return (corner==1 || corner==2 ? u : 1-u) * (corner>=2 ? v : 1-v);
    }
};

// Borrowed read-only device pointers. The owner must stay alive and may
// not start another update while a consuming kernel is using this view.
struct DeviceMesh2D {
    quadtree::DeviceView leaves{};
    const std::uint8_t* zones = nullptr; // full partition, before hole cutting
    const unsigned* neighbors = nullptr; // direction-major x-, x+, y-, y+
    const unsigned* previous = nullptr; // previous full leaf or UINT32_MAX
    const unsigned* activeLeaves = nullptr;
    const unsigned long long* offsets = nullptr; // low word: active prefix
    const std::uint8_t* owners = nullptr;
    const DeviceNear2D* nearCells = nullptr;
    const DeviceTransfer2D* links = nullptr;
    unsigned backgroundCount = 0, nearCount = 0, linkCount = 0;
    unsigned reusedLinks = 0, cachedEdges = 0, searchedEdges = 0;
    SizeFieldView sizing{}; // current physical wall, even for OverSet
    bool unchanged=false; // same successful pose, identity previous mapping
    MESH2D_HD bool hasSizing() const { return sizing.sizedSegments!=nullptr; }

    MESH2D_HD unsigned cellCount() const { return backgroundCount+nearCount; }
    MESH2D_HD unsigned leafId(unsigned background) const {
        return activeLeaves ? activeLeaves[background] : background;
    }
    MESH2D_HD unsigned cellId(unsigned leaf) const {
        if (!offsets) return leaf;
        return zones[leaf]==mesh::GEOM_ZONE ? UINT32_MAX : static_cast<unsigned>(offsets[leaf]);
    }
    MESH2D_HD DeviceQuad2D quad(unsigned cell) const {
        if (cell>=backgroundCount) return nearCells[cell-backgroundCount].quad;
        const auto i=leafId(cell);
        const auto b=quadtree::cellBox(leaves.grid,leaves.codes[i],leaves.levels[i]);
        return {{b.lo,{b.hi.x,b.lo.y},b.hi,{b.lo.x,b.hi.y}}};
    }
    // Spatial node identity, not a compact VTU point number. The reserved
    // high word cannot collide with an x lattice coordinate (at most 2^31).
    MESH2D_HD std::uint64_t nodeKey(unsigned cell,unsigned corner) const {
        if (cell>=backgroundCount)
            return (std::uint64_t{UINT32_MAX}<<32)|nearCells[cell-backgroundCount].points[corner];
        const auto i=leafId(cell);
        unsigned x,y;
        quadtree::decode(leaves.codes[i],x,y);
        const auto h=quadtree::cellUnits(leaves.grid,leaves.levels[i]);
        if (corner==1 || corner==2) x+=h;
        if (corner>=2) y+=h;
        return (std::uint64_t{x}<<32)|y;
    }
    MESH2D_HD unsigned blockId(unsigned cell) const {
        if (cell>=backgroundCount) return nearCells[cell-backgroundCount].block;
        return owners ? owners[leafId(cell)] : 0;
    }
    // The fixed layout retains masked leaves. Compact OverSet omits them.
    MESH2D_HD bool masked(unsigned cell) const {
        return nearCount && cell<backgroundCount && zones[leafId(cell)]==mesh::GEOM_ZONE;
    }
    // Low tangential corner by default, optional other half of a 2:1 face.
    // Returns full leaf indices, self on physical boundaries. A periodic
    // self-pair has nonzero shift, even if there is just one root.
    MESH2D_HD unsigned neighbor(unsigned leaf,unsigned direction,bool high=false) const {
        const auto j=neighbors[std::size_t(direction)*leaves.count+leaf];
        if (high && leaves.levels[j]>leaves.levels[leaf])
            return neighbors[std::size_t(direction<2 ? 3 : 1)*leaves.count+j];
        return j;
    }
    MESH2D_HD double shift(unsigned leaf,unsigned direction) const {
        return quadtree::edgeShift(leaves.grid,leaves.codes[leaf],leaves.levels[leaf],direction);
    }
};
static_assert(std::is_trivially_copyable_v<DeviceMesh2D>);
}
