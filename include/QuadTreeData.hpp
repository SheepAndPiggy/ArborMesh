#pragma once
#include "SurfaceData2D.hpp"
#include <cstdint>
#include <span>
namespace mesh2d { class AdaptiveMotion2D; namespace motion {class Sizing;} }
namespace quadtree {
using MortonCode = std::uint64_t;
using Level = std::uint8_t;
inline constexpr Level kBaseLevel = 1;
inline constexpr std::uint8_t LeafSurface = 1;
MESH2D_HD MortonCode spread(std::uint32_t x) {
    MortonCode v = x & 0x7fffffffu;
    v = (v | (v << 16)) & 0x0000ffff0000ffffull;
    v = (v | (v << 8)) & 0x00ff00ff00ff00ffull;
    v = (v | (v << 4)) & 0x0f0f0f0f0f0f0f0full;
    v = (v | (v << 2)) & 0x3333333333333333ull;
    return (v | (v << 1)) & 0x5555555555555555ull;
}
MESH2D_HD MortonCode encode(std::uint32_t x, std::uint32_t y) {
    return spread(x) | (spread(y) << 1);
}
MESH2D_HD std::uint32_t compact(MortonCode v) {
    v &= 0x5555555555555555ull;
    v = (v | (v >> 1)) & 0x3333333333333333ull;
    v = (v | (v >> 2)) & 0x0f0f0f0f0f0f0f0full;
    v = (v | (v >> 4)) & 0x00ff00ff00ff00ffull;
    v = (v | (v >> 8)) & 0x0000ffff0000ffffull;
    return static_cast<std::uint32_t>((v | (v >> 16)) & 0x7fffffffull);
}
MESH2D_HD void decode(MortonCode code, std::uint32_t& x, std::uint32_t& y) {
    x = compact(code); y = compact(code >> 1);
}
struct Domain { mesh2d::Vec2 min, max; };
enum class PeriodicAxes : std::uint8_t { None=0, X=1, Y=2, All=3 };
MESH2D_HD constexpr PeriodicAxes operator|(PeriodicAxes a,PeriodicAxes b) {
    return PeriodicAxes(unsigned(a)|unsigned(b));
}
struct GridGeometry {
    mesh2d::Vec2 origin, rootSize;
    std::uint32_t rootCount[2] = {1, 1};
    std::uint32_t unitCount[2] = {1, 1};
    unsigned unitLevel = 1;
    PeriodicAxes periodic = PeriodicAxes::None;
    mesh2d::Vec2 upper{INFINITY,INFINITY}; // optional for hand-built views

    MESH2D_HD bool isPeriodic(unsigned axis) const { return unsigned(periodic)&(1u<<axis); }
    // Neighbor probes are at most one lattice step beyond each endpoint.
    MESH2D_HD bool wrap(unsigned& i,unsigned n,unsigned axis) const {
        if (i<n) return true;
        if (!isPeriodic(axis)) return false;
        if (i==UINT32_MAX) i=n-1;
        else if (i==n) i=0;
        else return false;
        return true;
    }
    MESH2D_HD double coordinate(unsigned axis,unsigned i) const {
        const double hi=axis ? upper.y : upper.x;
        if (i==unitCount[axis] && hi!=INFINITY) return hi;
        const double dx=(axis ? rootSize.y : rootSize.x)/(1u<<(unitLevel-1));
        return fma(double(i),dx,axis ? origin.y : origin.x);
    }
    MESH2D_HD double period(unsigned axis) const {
        return coordinate(axis,unitCount[axis])-(axis ? origin.y : origin.x);
    }
    // For a validated point in the half-open domain. Division alone can
    // round the last interior point to unitCount (2^31 wraps in encode).
    MESH2D_HD unsigned unitIndex(unsigned axis,double x) const {
        unsigned lo=0,hi=unitCount[axis];
        while (hi-lo>1) {
            const unsigned mid=lo+(hi-lo)/2;
            if (coordinate(axis,mid)<=x) lo=mid;
            else hi=mid;
        }
        return lo;
    }
    MESH2D_HD MortonCode pointKey(mesh2d::Vec2 p) const {
        return encode(unitIndex(0,p.x),unitIndex(1,p.y));
    }
};
MESH2D_HD std::uint32_t cellUnits(GridGeometry g, Level level) {
    return 1u << (g.unitLevel - level);
}
MESH2D_HD unsigned boundaryMask(GridGeometry g,MortonCode code,Level level) {
    unsigned x,y;
    decode(code,x,y);
    const auto h=cellUnits(g,level);
    return (!x ? 1u : 0u) | (x+h==g.unitCount[0] ? 2u : 0u) |
           (!y ? 4u : 0u) | (y+h==g.unitCount[1] ? 8u : 0u);
}
MESH2D_HD double edgeShift(GridGeometry g,MortonCode code,Level level,unsigned dir) {
    if (dir>=4 || !g.isPeriodic(dir/2) || !(boundaryMask(g,code,level)&(1u<<dir))) return 0;
    return dir%2 ? g.period(dir/2) : -g.period(dir/2);
}
MESH2D_HD MortonCode lastDescendant(GridGeometry g, MortonCode code, Level level) {
    const unsigned bits = 2 * (g.unitLevel - level);
    return code | ((MortonCode{1} << bits) - 1);
}
MESH2D_HD mesh2d::Box cellBox(GridGeometry g, MortonCode code, Level level) {
    std::uint32_t x, y;
    decode(code, x, y);
    const auto size = cellUnits(g, level);
    return {{g.coordinate(0,x),g.coordinate(1,y)},
            {g.coordinate(0,x+size),g.coordinate(1,y+size)}};
}
struct HostData {
    std::vector<MortonCode> codes;
    std::vector<Level> levels;
    std::vector<std::uint8_t> flags, zones;
};
struct DeviceView {
    const MortonCode* codes;
    const Level* levels;
    const std::uint8_t* flags;
    unsigned count;
    GridGeometry grid;
};

MESH2D_HD unsigned findLeaf(DeviceView view,MortonCode code) {
    unsigned lo=0,hi=view.count;
    while (lo<hi) {
        const unsigned mid=lo+(hi-lo)/2;
        if (view.codes[mid]<=code) lo=mid+1;
        else hi=mid;
    }
    return lo-1;
}

// Low tangential corner of the adjacent face, or the diagonal corner.
MESH2D_HD bool neighbor(DeviceView view,unsigned x,unsigned y,unsigned h,int dx,int dy,unsigned& j) {
    unsigned px=dx<0 ? x-1 : dx>0 ? x+h : x;
    unsigned py=dy<0 ? y-1 : dy>0 ? y+h : y;
    if (!view.grid.wrap(px,view.grid.unitCount[0],0) || !view.grid.wrap(py,view.grid.unitCount[1],1))
        return false;
    j=findLeaf(view,encode(px,py));
    return true;
}

struct EdgeNeighbors2D {
    unsigned leaf[2]{UINT32_MAX,UINT32_MAX};
    unsigned count=0; // zero on a physical edge
    unsigned coarsePart=2; // 0/1 if this edge meets half a coarser edge, 2 otherwise
    double shift=0; // add to the neighbor on the normal axis
};

// Complete, balanced background. Directions -x,+x,-y,+y, independent of VTU edge order.
MESH2D_HD EdgeNeighbors2D adjacent(DeviceView tree,unsigned leaf,unsigned dir) {
    EdgeNeighbors2D result;
    if (leaf>=tree.count || dir>=4) return result;
    unsigned u[2];
    decode(tree.codes[leaf],u[0],u[1]);
    const unsigned h=cellUnits(tree.grid,tree.levels[leaf]),axis=dir/2;
    const int side=dir%2 ? 1 : -1;
    const int dx=axis ? 0 : side,dy=axis ? side : 0;
    if (!neighbor(tree,u[0],u[1],h,dx,dy,result.leaf[0])) return result;
    if (dir%2 ? u[axis]+h==tree.grid.unitCount[axis] : !u[axis])
        result.shift=side*tree.grid.period(axis);
    result.count=1;
    const auto level=tree.levels[result.leaf[0]];
    if (level<tree.levels[leaf]) result.coarsePart=(u[1-axis]&h)!=0;
    if (level>tree.levels[leaf]) {
        u[1-axis]+=h/2;
        neighbor(tree,u[0],u[1],h,dx,dy,result.leaf[1]);
        result.count=2;
    }
    return result;
}
struct ZoneStats { std::size_t fluidCount = 0, cutCount = 0, geomCount = 0; };
struct RefineRegion {
    mesh2d::Box bounds;
    mesh2d::Vec2 center;
    double radius = 0;
    Level level = 1;
    bool circular = false, surfaceOnly = false;
    static RefineRegion box(mesh2d::Box bounds, Level level, bool surfaceOnly = false);
    static RefineRegion circle(mesh2d::Vec2 center, double radius, Level level,
                               bool surfaceOnly = false);
};
class QuadTreeData {
public:
    QuadTreeData(Domain domain, mesh2d::Vec2 baseSize,PeriodicAxes axes=PeriodicAxes::None);
    static GridGeometry describeGrid(Domain domain,mesh2d::Vec2 baseSize,PeriodicAxes axes);
    void refineToSurface(const mesh2d::SurfaceData& surface, Level level);
    // Includes size refinement and balance, followed by exact CUT flags.
    void refineToSizeField(const mesh2d::SurfaceData& surface, const mesh2d::SizeField& field,
                           Level maxLevel);
    void balance(const mesh2d::SurfaceData& surface);
    void refineRegions(const mesh2d::SurfaceData& surface, const std::vector<RefineRegion>& regions);
    // Raise N face-neighbor layers to at least the corresponding CUT level.
    // Finer cells are retained. Run after all other refinement, before zones.
    void refineCutLayers(const mesh2d::SurfaceData& surface, unsigned layers);
    ZoneStats classifyZones(mesh2d::Vec2 seed);
    // Union of all seeded non-CUT components. The span is on the host.
    ZoneStats classifyZonesFromSeeds(std::span<const mesh2d::Vec2> seeds);
    bool hasZones() const noexcept { return zonesValid_; }
    const GridGeometry& grid() const noexcept { return grid_; }
    std::size_t leafCount() const noexcept { return codes_.size(); }
    DeviceView deviceView() const noexcept;
    HostData download() const;
private:
    friend class mesh2d::AdaptiveMotion2D;
    void refine(const mesh2d::SurfaceData& surface, Level level,
                mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions);
    void refineView(mesh2d::SurfaceView surface, Level level,
                    mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions);
    void balanceView(mesh2d::SurfaceView surface);
    void refineMoving(mesh2d::motion::Sizing& sizing,Level level,bool top);
    bool splitMarked(gpu::DeviceArray<unsigned>* fresh=nullptr);
    void propagateLayers(mesh2d::SurfaceView surface, unsigned layers,
                         gpu::DeviceArray<unsigned>* fresh=nullptr,bool partial=false);
    GridGeometry grid_;
    gpu::DeviceArray<MortonCode> codes_, nextCodes_;
    gpu::DeviceArray<Level> levels_, nextLevels_;
    gpu::DeviceArray<std::uint8_t> flags_, nextFlags_, zones_;
    gpu::DeviceArray<std::uint32_t> split_;
    gpu::DeviceArray<std::uint64_t> offsets_;
    gpu::DeviceArray<std::byte> scanScratch_;
    bool zonesValid_ = false;
    bool surfaceFlagsValid_ = false;
};
} // namespace quadtree
