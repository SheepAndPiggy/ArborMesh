#pragma once

#include "OversetMotion3D.hpp"
#include <type_traits>
#ifdef __CUDACC__
#include "OctreeNeighbors.cuh"
#endif

namespace mesh3d {
inline constexpr unsigned missing = UINT32_MAX;
enum class Boundary : unsigned char { Interior, Domain, Wall, Top, Hole, Mixed, Unavailable, Periodic };

struct FaceNeighbors {
    Boundary boundary = Boundary::Interior;
    unsigned count = 0;
    // Only active neighbors. Quadrants use increasing tangential axes,
    // first axis in the low bit. A whole-face neighbor has quadrant 0.
    overset::Face cells[4]{};
    unsigned char quadrant[4]{};
    // If the neighbor is coarser, this face covers its indicated quadrant.
    unsigned char coarseQuadrant = 0;
    // Add to the neighbor along the coordinate axis. Nonzero even for
    // a periodic hole or a self-pair.
    double shift = 0.;
};

struct DonorRow {
    const overset::Connection* data = nullptr;
    unsigned count = 0;
};

struct NearFace {
    unsigned adjacent = missing;  // local near-wall ID across all blocks
    int side = -1;
    unsigned topIndex = missing;
};

// Borrowed read-only CUDA view. Cell IDs match this frame's VTU order.
// Valid until the next update. The consumer must finish before then.
struct DeviceMesh3D {
    overset::MotionView view{};
    const unsigned* neighbors = nullptr;
    const NearFace* nearFaces = nullptr;
    feature::SizeFieldView sizing{};

    OCTREE_HD unsigned cellCount() const { return view.backgroundCount+view.nearCount; }
    OCTREE_HD bool hasSizing() const { return sizing.bvh.triangleCount != 0; }
    OCTREE_HD bool hasDonors() const { return view.linkOffsets != nullptr; }
    OCTREE_HD bool hasRegions() const { return view.active || view.tree.zones; }
    OCTREE_HD bool hasAdjacency() const { return neighbors && (!view.nearCount || nearFaces); }
#ifdef __CUDACC__
    __device__ unsigned leafId(unsigned cell) const {
        if (cell >= view.backgroundCount) return missing;
        return view.active ? view.active[cell] : cell;
    }

    __device__ unsigned cellId(unsigned leaf) const {
        if (leaf >= view.tree.count) return missing;
        if (!view.active) return leaf;
        if (view.compact) return view.compact[leaf];
        unsigned lo=0, hi=view.backgroundCount;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            if (view.active[mid]<leaf) lo=mid+1;
            else hi=mid;
        }
        return lo<view.backgroundCount && view.active[lo]==leaf ? lo : missing;
    }

    __device__ unsigned level(unsigned cell) const {
        return cell<view.backgroundCount ? view.tree.levels[leafId(cell)] : 0;
    }
    __device__ unsigned blockId(unsigned cell) const {
        if (cell>=view.backgroundCount) return 1+view.nearCells[cell-view.backgroundCount].block;
        return view.topBlock ? view.topBlock[cell] : 0;
    }
    // IBM returns mesh::Zone or missing for an unclassified background.
    // OverSet returns overset_state (1,2,3).
    __device__ unsigned region(unsigned cell) const {
        if (cell>=cellCount() || !hasRegions()) return missing;
        if (!view.active) return view.tree.zones[cell];
        if (cell>=view.backgroundCount) return 3;
        return view.topBlock[cell] ? 2 : 1;
    }
    __device__ unsigned vertexCount(unsigned cell) const {
        return cell<view.backgroundCount ? 8 : view.nearCells[cell-view.backgroundCount].count;
    }
    __device__ unsigned faceCount(unsigned cell) const { return vertexCount(cell)==4 ? 4 : 6; }

    __device__ mesh::Vec3d vertex(unsigned cell,unsigned corner) const {
        constexpr unsigned order[] = {0,1,3,2,4,5,7,6};
        if (cell>=view.backgroundCount) {
            const auto near = view.nearCells[cell-view.backgroundCount];
            return near[near.tet() ? corner : order[corner]];
        }
        const auto i=leafId(cell);
        const auto b=octree::cellBox(view.tree.grid,view.tree.codes[i],view.tree.levels[i]);
        const auto k=order[corner];
        return {k&1 ? b.hi[0]:b.lo[0], k&2 ? b.hi[1]:b.lo[1], k&4 ? b.hi[2]:b.lo[2]};
    }

    __device__ mesh::Vec3d center(unsigned cell) const {
        if (cell<view.backgroundCount) {
            const auto i=leafId(cell);
            const auto b=octree::cellBox(view.tree.grid,view.tree.codes[i],view.tree.levels[i]);
            return {(b.lo[0]+b.hi[0])*.5,(b.lo[1]+b.hi[1])*.5,(b.lo[2]+b.hi[2])*.5};
        }
        const auto near=view.nearCells[cell-view.backgroundCount];
        mesh::Vec3d p{};
        for (int k=0; k<near.count; ++k) {
            const auto q=near[k];
            p.x+=q.x/near.count; p.y+=q.y/near.count; p.z+=q.z/near.count;
        }
        return p;
    }

    // Face order agrees with receiver CSV: z-, y-, x+, y+, x-, z+ on hexes.
    __device__ FaceNeighbors adjacent(unsigned cell,unsigned side) const {
        FaceNeighbors out;
        if (cell>=cellCount() || side>=faceCount(cell) ||
            (cell>=view.backgroundCount ? !nearFaces : !neighbors)) {
            out.boundary=Boundary::Unavailable;
            return out;
        }
        if (cell>=view.backgroundCount) {
            const auto f = nearFaces[6ull*(cell-view.backgroundCount)+side];
            if (f.adjacent==missing) out.boundary = f.topIndex==missing ? Boundary::Wall : Boundary::Top;
            else {
                out.cells[0]={view.backgroundCount+f.adjacent,f.side};
                out.count=1;
            }
            return out;
        }
        constexpr unsigned directions[] = {4,2,1,3,0,5};
        constexpr int opposite[] = {5,3,4,1,2,0};
        const unsigned i=leafId(cell), dir=directions[side], axis=dir/2;
        const auto& tree=view.tree;
        const auto first=neighbors[std::size_t(dir)*tree.count+i];
        const auto h=octree::cellUnits(tree.grid,tree.levels[i]);
        unsigned u[3];
        if (tree.grid.isPeriodic(axis) || tree.levels[first]!=tree.levels[i])
            morton::decode(tree.codes[i],u[0],u[1],u[2]);
        if (tree.grid.isPeriodic(axis) && (dir%2 ? u[axis]+h==tree.grid.unitCount[axis] : !u[axis])) {
            out.boundary=Boundary::Periodic;
            const auto period=tree.grid.upper[axis]-tree.grid.origin[axis];
            out.shift=dir%2 ? period : -period;
        } else if (first==i) {
            out.boundary=Boundary::Domain;
            return out;
        }
        const unsigned parts=tree.levels[first]>tree.levels[i] ? 4 : 1;
        if (tree.levels[first]<tree.levels[i]) out.coarseQuadrant=octree::faceQuadrant(u,h,axis);
        for (unsigned q=0; q<parts; ++q) {
            unsigned j=first;
            if (q) {
                unsigned probe[3]={u[0],u[1],u[2]};
                if (q&1) probe[axis==0 ? 1 : 0]+=h/2;
                if (q&2) probe[axis==2 ? 1 : 2]+=h/2;
                octree::faceNeighbor(tree.grid,tree.codes,tree.count,probe,h,axis,dir%2,j);
            }
            const auto id=cellId(j);
            if (id==missing) continue;
            out.quadrant[out.count]=q;
            out.cells[out.count++]={id,opposite[side]};
        }
        if (!out.count) out.boundary=Boundary::Hole;
        else if (out.count!=parts) out.boundary=Boundary::Mixed;
        return out;
    }

    __device__ DonorRow donors(unsigned cell,unsigned side) const {
        if (!hasDonors()) return {};
        unsigned row;
        if (cell<view.backgroundCount) {
            const auto mask=view.receiverMasks[cell];
            if (!(mask & (1u<<side))) return {};
            row=view.receiverOffsets[cell]+__popc(mask & ((1u<<side)-1));
        } else {
            const auto top=nearFaces[6ull*(cell-view.backgroundCount)+side].topIndex;
            if (top==missing) return {};
            row=view.backgroundReceivers+top;
        }
        const auto start=view.linkOffsets[row];
        return {view.links+start,unsigned(view.linkOffsets[row+1]-start)};
    }
#endif
};

static_assert(std::is_trivially_copyable_v<DeviceMesh3D>);
} // namespace mesh3d
