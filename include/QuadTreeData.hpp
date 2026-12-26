#pragma once
#include "SurfaceData2D.hpp"
#include <cstdint>
namespace mesh2d { class AdaptiveMotion2D; }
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
struct GridGeometry {
    mesh2d::Vec2 origin, rootSize;
    std::uint32_t rootCount[2] = {1, 1};
    std::uint32_t unitCount[2] = {1, 1};
    unsigned unitLevel = 1;
};
MESH2D_HD std::uint32_t cellUnits(GridGeometry g, Level level) {
    return 1u << (g.unitLevel - level);
}
MESH2D_HD MortonCode lastDescendant(GridGeometry g, MortonCode code, Level level) {
    const unsigned bits = 2 * (g.unitLevel - level);
    return code | ((MortonCode{1} << bits) - 1);
}
MESH2D_HD mesh2d::Box cellBox(GridGeometry g, MortonCode code, Level level) {
    std::uint32_t x, y;
    decode(code, x, y);
    const auto size = cellUnits(g, level);
    const double units = cellUnits(g, kBaseLevel);
    const mesh2d::Vec2 scale = {g.rootSize.x / units, g.rootSize.y / units};
    return {{g.origin.x + x * scale.x, g.origin.y + y * scale.y},
            {g.origin.x + (x + size) * scale.x, g.origin.y + (y + size) * scale.y}};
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
    QuadTreeData(Domain domain, mesh2d::Vec2 baseSize);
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
    bool hasZones() const noexcept { return zonesValid_; }
    const GridGeometry& grid() const noexcept { return grid_; }
    std::size_t leafCount() const noexcept { return codes_.size(); }
    DeviceView deviceView() const noexcept;
    HostData download() const;
private:
    friend class mesh2d::AdaptiveMotion2D;
    void refine(const mesh2d::SurfaceData& surface, Level level,
                mesh2d::SizeFieldView field, const std::vector<RefineRegion>& regions);
    bool splitMarked();
    void propagateLayers(const mesh2d::SurfaceData* surface, unsigned layers);
    GridGeometry grid_;
    gpu::DeviceArray<MortonCode> codes_, nextCodes_;
    gpu::DeviceArray<Level> levels_, nextLevels_;
    gpu::DeviceArray<std::uint8_t> flags_, nextFlags_, zones_;
    gpu::DeviceArray<std::uint32_t> split_;
    gpu::DeviceArray<std::uint64_t> offsets_;
    bool zonesValid_ = false;
    bool surfaceFlagsValid_ = false;
};
} // namespace quadtree
