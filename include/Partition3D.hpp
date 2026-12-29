#pragma once
#include "OcTreeData.hpp"
#include <array>

namespace octree {

// Half-open root indices in the original lattice, independent of ownership.
struct RootWindow3D {
    std::array<unsigned,3> begin,end;
};

// Spatial keys are stable only within a fixed GridGeometry. A global array
// index is dense for this layout and can change after any split or merge.
struct LeafKey3D {
    MortonCode code;
    Level level;
    bool operator==(const LeafKey3D&) const = default;
};

struct HaloLeaf3D {
    MortonCode code;
    unsigned local; // index on the sending device
    Level level;
    std::uint8_t flags, zone;
};
static_assert(sizeof(HaloLeaf3D)==16);

// Canonical side is the coarser leaf, or the positive side for equal levels.
// Quadrants are ordered by ascending tangent axis. 4 means a whole face.
struct InterfaceKey3D {
    LeafKey3D leaf;
    std::uint8_t direction, quadrant;
    bool operator==(const InterfaceKey3D&) const = default;
};

struct InterfaceFace3D {
    unsigned local, ghost, reverse; // reverse indexes the other device's face table
    std::uint8_t direction, quadrant;
    bool owner, periodic;
    unsigned peer; // rank in the device list, not a CUDA ordinal

    OCTREE_HD double shift(const GridGeometry& grid) const {
        const auto a=direction/2;
        return periodic ? (direction&1 ? 1. : -1.)*(grid.upper[a]-grid.origin[a]) : 0.;
    }
};

// A partition is not a complete OcTreeDeviceView. Complete-tree algorithms
// must not run on the owned arrays alone. Directions are -X,+X,-Y,+Y,-Z,+Z.
struct PartitionView3D {
    GridGeometry grid;
    const MortonCode* codes=nullptr;
    const Level* levels=nullptr;
    const std::uint8_t* flags=nullptr;
    const std::uint8_t* zones=nullptr;
    const HaloLeaf3D* ghosts=nullptr;
    const InterfaceFace3D* faces=nullptr;
    unsigned count=0, ghostCount=0, faceCount=0, rank=0;
    std::uint64_t base=0, peerBase=0; // peerBase only for two ranks
    const std::uint64_t* offsets=nullptr; // rankCount+1 global leaf prefixes
    unsigned rankCount=0;

    OCTREE_HD std::uint64_t remoteId(const InterfaceFace3D& f) const {
        return offsets[f.peer]+ghosts[f.ghost].local;
    }

    // The returned range is empty for non-interface faces.
    struct Range {unsigned first,count;};
    OCTREE_HD Range interface(unsigned leaf,unsigned dir) const {
        if (leaf>=count || dir>=6) return {};
        unsigned lo=0,hi=faceCount;
        while (lo<hi) {
            const unsigned mid=lo+(hi-lo)/2;
            const auto& f=faces[mid];
            if (f.local<leaf || (f.local==leaf && f.direction<dir)) lo=mid+1;
            else hi=mid;
        }
        unsigned end=lo;
        while (end<faceCount && faces[end].local==leaf && faces[end].direction==dir) ++end;
        return {lo,end-lo};
    }

    OCTREE_HD InterfaceKey3D key(const InterfaceFace3D& f) const {
        if (f.owner) return {{codes[f.local],levels[f.local]},f.direction,f.quadrant};
        const auto& g=ghosts[f.ghost];
        return {{g.code,g.level},std::uint8_t(f.direction^1),f.quadrant};
    }
    OCTREE_HD surface::BoxD rectangle(const InterfaceFace3D& f) const {
        const auto& g=ghosts[f.ghost];
        const auto home=cellBox(grid,codes[f.local],levels[f.local]);
        auto r=levels[f.local]<g.level ? cellBox(grid,g.code,g.level) : home;
        const auto a=f.direction/2;
        r.lo[a]=r.hi[a]=f.direction&1 ? home.hi[a] : home.lo[a];
        return r;
    }
};

} // namespace octree
