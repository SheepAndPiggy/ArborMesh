#pragma once

#include "DeviceArray.hpp"
#include "MeshIR.hpp"
#include "Morton.hpp"
#include "SurfaceData.hpp"
#include "VolumeMesh.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#if defined(__CUDACC__)
#define OCTREE_HD __host__ __device__ __forceinline__
#else
#define OCTREE_HD inline
#endif

namespace feature {
class SizeField;
struct SizeFieldView;
}

namespace octree {
namespace partition { class IbmRank; }

using MortonCode = std::uint64_t;
using Level = std::uint8_t;

enum LeafFlags : std::uint8_t {
    LeafNone = 0,
    // The closed leaf box shares at least one point with the surface.
    LeafSurface = 1u << 0,
    // Bookkeeping for incremental passes, set on every child created by a
    // split: LeafFresh = created since the last clearFlags, LeafPending =
    // not evaluated yet. A child also inherits LeafSurface from its parent
    // as "maybe cut" until updateSurfaceFlags re-tests it.
    LeafFresh = 1u << 1,
    LeafPending = 1u << 2,
};

// Axis-aligned computational domain given by the user. It is independent
// of the surface bounding box.
struct Domain {
    mesh::Vec3d min;
    mesh::Vec3d max;
};

// Level numbering follows Foundation: the whole computational domain is
// level 0 and the cells of the base grid are level kBaseLevel = 1; every
// split adds one level.
inline constexpr Level kBaseLevel = 1;

// Translational identification of opposite background faces.
enum class PeriodicAxes : std::uint8_t { None=0, X=1, Y=2, Z=4, All=7 };

OCTREE_HD constexpr PeriodicAxes operator|(PeriodicAxes a,PeriodicAxes b) {
    return PeriodicAxes(unsigned(a)|unsigned(b));
}

// Integer layout of the anisotropic octree forest.
//
// A level-L cell spans 2^(unitLevel - L) integer units on every axis.
// Roots are uniform in integer space, including the OverSet boundary
// roots whose physical widths can differ. Each subtree is one Morton range.
struct GridGeometry {
    double origin[3] = {0.0, 0.0, 0.0};
    double rootSize[3] = {1.0, 1.0, 1.0};    // uniform or interior root size
    std::uint32_t rootCount[3] = {1, 1, 1};
    std::uint32_t unitCount[3] = {1, 1, 1};  // rootCount * unitsPerRoot
    std::uint32_t unitLevel = 1;              // deepest representable level
    bool overset = false;
    PeriodicAxes periodic = PeriodicAxes::None;
    double firstRootSize[3] = {};
    double lastRootSize[3] = {};
    double upper[3] = {};

    // In particular the upper boundary cannot be reconstructed from a
    // rounded root size when the two domain endpoints have different scales.
    bool operator==(const GridGeometry&) const = default;

    OCTREE_HD bool isPeriodic(unsigned axis) const {
        return (unsigned(periodic)&(1u<<axis))!=0;
    }

    // Probes and split requests can cross one end by exactly one lattice cell.
    OCTREE_HD bool wrapIndex(unsigned& x,unsigned count,unsigned axis) const {
        if (x<count) return true;
        if (!isPeriodic(axis)) return false;
        if (x==UINT32_MAX) x=count-1;
        else if (x==count) x=0;
        else return false;
        return true;
    }

    OCTREE_HD double maxRootSize() const {
        double longest = 0.0;
        for (int a = 0; a < 3; ++a) {
            if (rootSize[a] > longest) longest = rootSize[a];
            if (firstRootSize[a] > longest) longest = firstRootSize[a];
            if (lastRootSize[a] > longest) longest = lastRootSize[a];
        }
        return longest;
    }
};

// Canonical background coordinate for point lookup. A periodic axis uses
// [lo,hi); physical axes, vertex coordinates and rigid poses are untouched.
OCTREE_HD double wrapCoordinate(const GridGeometry& grid,int axis,double x) {
    const double lo=grid.origin[axis],hi=grid.upper[axis];
    if (!grid.isPeriodic(axis) || (x>=lo && x<hi)) return x;
    const double delta=fmod(x>=hi ? x-hi : x-lo,hi-lo);
    const double result=delta<0. ? hi+delta : lo+delta;
    return result==hi ? nextafter(hi,lo) : result;
}

// Integer units spanned by a base (level-1) cell along each axis.
OCTREE_HD std::uint32_t unitsPerRoot(const GridGeometry& grid) {
    return 1u << (grid.unitLevel - kBaseLevel);
}

OCTREE_HD double worldCoordinate(const GridGeometry& grid, int a, std::uint32_t unit) {
    const auto units = unitsPerRoot(grid);
    // One rounding on CPU and GPU. A client may pass a world coordinate
    // produced on either side, including a point one ulp from a face.
    if (unit == grid.unitCount[a] && grid.upper[a]>grid.origin[a]) return grid.upper[a];
    if (!grid.overset) return fma(double(unit),grid.rootSize[a]/units,grid.origin[a]);
    if (unit <= units) return fma(double(unit),grid.firstRootSize[a]/units,grid.origin[a]);
    const auto remaining = grid.unitCount[a] - unit;
    if (remaining < units) return fma(-double(remaining),grid.lastRootSize[a]/units,grid.upper[a]);
    return fma(double(unit-units),grid.rootSize[a]/units,grid.origin[a]+grid.firstRootSize[a]);
}

// Continuous inverse. Snap exact lattice points back to their integer unit
// so floor() selects the high-side leaf even after floating-point cancellation.
OCTREE_HD double unitCoordinate(const GridGeometry& grid, int a, double world) {
    const double units = unitsPerRoot(grid);
    const double x = world - grid.origin[a];
    if (!grid.overset) return x / (grid.rootSize[a] / units);
    double t;
    if (world == grid.upper[a]) return grid.unitCount[a];
    if (x <= grid.firstRootSize[a]) {
        t = x / (grid.firstRootSize[a] / units);
    } else if (grid.upper[a] - world < grid.lastRootSize[a]) {
        t = grid.unitCount[a] - (grid.upper[a] - world) / (grid.lastRootSize[a] / units);
    } else {
        t = units + (x - grid.firstRootSize[a]) / (grid.rootSize[a] / units);
    }
    if (t >= 0.0 && t <= grid.unitCount[a]) {
        const auto nearest = static_cast<std::uint32_t>(t + 0.5);
        if (worldCoordinate(grid, a, nearest) == world) return nearest;
    }
    return t;
}

OCTREE_HD std::uint32_t cellUnits(const GridGeometry& grid, Level level) {
    return 1u << (grid.unitLevel - level);
}

// Use the local root widths, avoiding subtraction of rounded world coordinates.
OCTREE_HD double longestEdge(const GridGeometry& grid, MortonCode code, Level level) {
    double longest = 0.0;
    if (grid.overset) {
        std::uint32_t u[3];
        morton::decode(code, u[0], u[1], u[2]);
        const auto units = unitsPerRoot(grid);
        for (int a = 0; a < 3; ++a) {
            const double width = u[a] < units ? grid.firstRootSize[a] :
                u[a] >= grid.unitCount[a] - units ? grid.lastRootSize[a] : grid.rootSize[a];
            if (width > longest) longest = width;
        }
    } else {
        longest = grid.maxRootSize();
    }
    return longest / (1u << (level - kBaseLevel));
}

// Last finest-unit Morton code covered by the cell.
OCTREE_HD MortonCode lastDescendant(
    const GridGeometry& grid,
    MortonCode code,
    Level level
) {
    const unsigned bits = 3u * (grid.unitLevel - level);
    return bits == 0 ? code : (code | ((MortonCode{1} << bits) - 1u));
}

// Child c in [0, 8): bit 0 selects +x, bit 1 +y, bit 2 +z. Children are
// returned in ascending Morton order.
OCTREE_HD MortonCode childCode(
    const GridGeometry& grid,
    MortonCode code,
    Level level,
    unsigned child
) {
    return code | (MortonCode{child} << (3u * (grid.unitLevel - level - 1u)));
}

// Closed world-space box of a cell.
OCTREE_HD surface::BoxD cellBox(
    const GridGeometry& grid,
    MortonCode code,
    Level level
) {
    std::uint32_t u[3];
    morton::decode(code, u[0], u[1], u[2]);
    const std::uint32_t size = cellUnits(grid, level);
    surface::BoxD box;
    for (int a = 0; a < 3; ++a) {
        box.lo[a] = worldCoordinate(grid, a, u[a]);
        box.hi[a] = worldCoordinate(grid, a, u[a] + size);
    }
    return box;
}

// Non-owning view of the leaves for kernels. Leaves are sorted ascending by
// Morton code and form a complete, non-overlapping partition of the domain.
struct OcTreeDeviceView {
    const MortonCode* codes = nullptr;
    const Level* levels = nullptr;
    const std::uint8_t* flags = nullptr;
    const std::uint8_t* zones = nullptr;  // mesh::Zone; null until classifyZones
    std::uint32_t count = 0;
    GridGeometry grid;
};

// Host copy of the leaves (structure of arrays).
struct OcTreeHostData {
    std::vector<MortonCode> codes;
    std::vector<Level> levels;
    std::vector<std::uint8_t> flags;
    std::vector<std::uint8_t> zones;  // mesh::Zone; empty until classifyZones
};

struct RefineStats {
    std::uint32_t iterations = 0;
    std::size_t leafCount = 0;
    std::size_t surfaceLeafCount = 0;
};

struct BalanceStats {
    std::uint32_t rounds = 0;
    std::size_t splitCount = 0;
    std::size_t leafCount = 0;
};

struct ZoneStats {
    std::size_t fluidCount = 0;
    std::size_t cutCount = 0;
    std::size_t geomCount = 0;
    std::size_t componentCount = 0;  // face-connected groups of non-cut leaves
};

// Linear (leaf-only) Morton octree forest resident on the GPU.
//
// Pipeline: buildBaseGrid -> refineToSurface -> balance -> classifyZones.
// Every pass runs on the GPU; the host only reads back scalar counts to
// drive the loops.
class OcTreeData {
public:
    OcTreeData() = default;
    OcTreeData(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes=PeriodicAxes::None);
    // Query actual root widths and the lattice depth without allocating a tree.
    static GridGeometry describeGrid(const Domain&,const mesh::Vec3d&,bool,PeriodicAxes);

    OcTreeData(const OcTreeData&) = delete;
    OcTreeData& operator=(const OcTreeData&) = delete;
    OcTreeData(OcTreeData&&) noexcept = default;
    OcTreeData& operator=(OcTreeData&&) noexcept = default;

    // Tiles the domain with base (level-1) cells. Along each axis the count
    // is floor(extent / baseSize), at least 1, and the cells split the
    // extent evenly (Foundation convertDx), so they may be slightly larger
    // than the requested size.
    void buildBaseGrid(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes=PeriodicAxes::None);

    // OverSet retains the requested interior spacing and absorbs the
    // remainder at the domain boundaries. Balance uses face neighbors only.
    void buildOversetGrid(const Domain& domain, const mesh::Vec3d& baseSize, PeriodicAxes axes=PeriodicAxes::None);

    // Repeatedly finds leaves that intersect the surface and splits those
    // below targetLevel (>= kBaseLevel), until every intersecting leaf has
    // targetLevel.
    RefineStats refineToSurface(
        const surface::SurfaceData& surface,
        Level targetLevel
    );

    // Refines and balances in one pass. CUT leaves use the clipped surface
    // minimum and all eight corners; other leaves use the center. The field
    // must belong to surface and span the longest edges at maxLevel and at
    // the base level. Existing leaves must be at or below the depth cap.
    RefineStats refineToSizeField(const surface::SurfaceData& surface,
                                  const feature::SizeField& field, Level maxLevel);

    // Face 2:1, plus non-CUT face neighbors at least as fine as the CUT
    // leaf. The IBM grid also applies the latter rule across edges.
    BalanceStats balance();

    // Raise N face-neighbor layers to at least the corresponding CUT level.
    // Re-tests CUT flags and balances after splitting. Run after all other
    // refinement, before zone classification. Zero layers is a no-op.
    BalanceStats refineCutLayers(const surface::SurfaceData& surface, unsigned layers);

    // Classifies every leaf as mesh::CUT_ZONE (intersects the surface),
    // mesh::FLUID_ZONE or mesh::GEOM_ZONE. The cut leaves act as walls: the
    // non-cut leaves are grouped into face-connected components, the
    // component holding the seed point is the fluid and all others are
    // geometry. The seed must lie inside the domain, in a leaf that does
    // not intersect the surface. Any later split invalidates the zones.
    ZoneStats classifyZones(const mesh::Vec3d& seed);
    // Union of all seeded non-CUT components. The span is on the host.
    ZoneStats classifyZonesFromSeeds(std::span<const mesh::Vec3d> seeds);

    // GPU connected components for an arbitrary per-leaf barrier array.
    // Only bit LeafSurface blocks a leaf. Labels live until the next pass/split.
    const std::uint32_t* labelComponents(const std::uint8_t* barriers,
                                         const std::uint32_t* faceCache = nullptr);
    std::uint32_t locateSeed(const mesh::Vec3d& seed) const;

    bool hasZones() const noexcept {
        return zonesValid_;
    }

    // --- Building blocks for incremental passes (e.g. refinement regions).

    // Splits every leaf with split[i] != 0 (device array of leafCount()
    // bytes). Children get LeafFresh | LeafPending (see LeafFlags).
    // Returns the split count. Rejects a null mask or marked maximum-depth
    // leaf before changing any leaves in a nonempty tree.
    std::size_t splitLeaves(const std::uint8_t* split);

    // Repair both balance rules starting from the new leaves carrying any
    // bit of flagMask and the CUT leaves. Requires exact input surface flags
    // and a tree that was balanced before the flagged leaves were created.
    // Re-tests children of any CUT leaf split by the repair.
    BalanceStats balanceFrom(std::uint8_t flagMask, const surface::SurfaceData& surface);

    // Re-tests LeafSurface on the leaves that carry any bit of flagMask and
    // an (inherited) LeafSurface.
    void updateSurfaceFlags(const surface::SurfaceData& surface, std::uint8_t flagMask);

    // Sets / clears the given bits on every leaf.
    void setFlags(std::uint8_t mask);
    void clearFlags(std::uint8_t mask);

    // Device pointer to the per-leaf flags (leafCount() bytes).
    std::uint8_t* deviceFlags() noexcept {
        return flags_.data();
    }

    std::size_t leafCount() const noexcept {
        return codes_.size();
    }
    const GridGeometry& grid() const noexcept {
        return grid_;
    }

    OcTreeDeviceView deviceView() const noexcept;
    OcTreeHostData download() const;

private:
    friend class LocalPartition;
    friend class MotionLeafMap;
    const std::uint32_t* labelGraph(const std::uint8_t* barriers, const std::uint32_t* cache,
                                    const struct LocalGraph* local);
    friend class IbmMotion3D;
    friend class AdaptiveLayout3D;
    friend class Refinement3D;
    friend class MultiGpuIbm3D;
    friend class partition::IbmRank;
    struct LeafLimit {};
    BalanceStats refineLayerView(surface::LbvhView bvh, unsigned layers, Level fieldLimit = 0,
                                 unsigned limit = 0);
    void buildGrid(const Domain& domain, const mesh::Vec3d& baseSize, bool overset, PeriodicAxes axes);

    // Splits every leaf with split[i] != 0 into its eight children, keeping
    // Morton order. In local balance, bvh re-tests children of CUT leaves
    // before the next balance round.
    std::size_t splitMarked(const std::uint8_t* split, const std::uint8_t* keep,
                            surface::LbvhView bvh = {}, unsigned limit = 0, bool primary = false);

    // Uniform-depth IBM on a subset of bare roots, before balance.
    void refinePrimary(const surface::SurfaceData& surface, Level target);

    // Fills front_ with the indices of leaves whose state is non-zero.
    std::size_t collectFront();

    // Runs balance rounds from the leaves whose state is non-zero.
    BalanceStats propagateBalance(surface::LbvhView bvh = {},
                                  const feature::SizeFieldView* field = nullptr,
                                  Level maxLevel = kBaseLevel, bool pendingOnly = false,
                                  unsigned limit = 0);

    GridGeometry grid_;

    gpu::DeviceArray<MortonCode> codes_;
    gpu::DeviceArray<Level> levels_;
    gpu::DeviceArray<std::uint8_t> flags_;
    gpu::DeviceArray<std::uint8_t> state_;  // active-front membership
    gpu::DeviceArray<std::uint8_t> zones_;  // mesh::Zone, valid when zonesValid_
    bool zonesValid_ = false;

    // Scratch buffers reused between passes.
    gpu::DeviceArray<MortonCode> nextCodes_;
    gpu::DeviceArray<Level> nextLevels_;
    gpu::DeviceArray<std::uint8_t> nextFlags_;
    gpu::DeviceArray<std::uint8_t> nextState_;
    gpu::DeviceArray<std::uint64_t> offsets_;
    gpu::DeviceArray<std::uint32_t> front_;
    gpu::DeviceArray<std::uint8_t> split_;
    gpu::DeviceArray<std::uint8_t> keep_;
    gpu::DeviceArray<std::uint32_t> labels_;  // union-find parents
};

}  // namespace octree
