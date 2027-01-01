#pragma once
#include "MultiGpuIbm3D.hpp"

namespace octree {

// Accumulate pairs from a known trajectory without retaining the frames.
// The result is a candidate. WindowIbm3D still validates both guard layers.
class MotionBounds3D {
public:
    void include(const mesh::Geometry& before,const mesh::Geometry& after);
    RootWindow3D select(const GridGeometry& grid,Level level,const MultiGpuIbmOptions& options={}) const;
    // Bounds of each vertex over the entire trajectory, in input order.
    // Group incident moving faces, including all their stationary corners.
    static std::vector<MotionBounds3D> components(std::span<const mesh::Triangle> triangles,
        std::span<const mesh::Vec3d> lower,std::span<const mesh::Vec3d> upper);
    // Touching guard layers coalesce before meshing.
    static std::vector<RootWindow3D> selectWindows(std::span<const MotionBounds3D> sweeps,
        const GridGeometry& grid,Level level,const MultiGpuIbmOptions& options={});
private:
    std::optional<surface::BoxD> sweep_;
};

// A face between the two regions. Every row has a reverse row in the
// opposite region, including on the same device. The coarser leaf, or
// positive direction on an equal pair, owns the patch. 4 is a whole face.
struct WindowFace3D {
    unsigned local,peer,remote,reverse;
    std::uint8_t direction,quadrant;
    bool owner;
};

struct WindowFaces3D {
    const WindowFace3D* data;
    unsigned count;
};

struct RootRange3D {
    unsigned rank,first,count; // half-open interval starting at first on this rank
    bool operator==(const RootRange3D&) const = default;
};

struct RootChange3D {
    MortonCode code; // L1 Morton start on the original lattice
    unsigned region;
    RootRange3D before,after;
    unsigned added=0,removed=0,relabeled=0; // relabeled counts surviving keys only
    // Root face bits in -X,+X,-Y,+Y,-Z,+Z order, on both incident roots.
    std::uint8_t topologyFaces=0,labelFaces=0,ownershipFaces=0;
    bool geometry=false; // old/new bounds of a moving input triangle touch this root
};

struct WindowChanges3D {
    std::uint64_t from=0,to=0,comparedLeaves=0,comparisonBytes=0;
    double seconds=0; // interval comparison and root annotations
    bool full=false; // no incremental ranges across a full-domain rebuild
    std::vector<unsigned> movedTriangles; // original input order, zero based
    std::vector<RootChange3D> roots; // Morton sorted, includes index-only changes
};

struct VertexUpdate3D {
    mesh::VertexID vertex; // original input order, zero based
    mesh::Vec3d position;  // absolute world coordinates
};

// A moving IBM mesh with fixed root windows. Region 0 is the retained
// background and region 1 the union of the windows. A single region means
// full-domain fallback. Offsets and interface tables are region-local.
// Reacquire views after each update. A change in exterior reachability
// can replace the background zone and ghost buffers without moving leaves.
class WindowIbm3D {
public:
    WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                RootWindow3D window,PeriodicAxes axes=PeriodicAxes::None,
                const MultiGpuIbmOptions& options={});
    // Each pair must have at least one intervening root along some axis.
    WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                std::span<const RootWindow3D> windows,PeriodicAxes axes=PeriodicAxes::None,
                const MultiGpuIbmOptions& options={});
    // Opt-in nested layout: exterior (0), retained part of window (1),
    // moving patch (2). On guard failure retry the original window.
    WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                RootWindow3D window,RootWindow3D patch,PeriodicAxes axes,
                const MultiGpuIbmOptions& options={});
    ~WindowIbm3D();
    void updateGeometry(const mesh::Geometry& wall);
    // Optional sparse report. A rejected update leaves both the mesh
    // and the caller's last report unchanged.
    void updateGeometry(const mesh::Geometry& wall,WindowChanges3D& changes);
    // Unlisted vertices keep their last position. Reject repeated or
    // out-of-range IDs and non-finite coordinates before publishing.
    void updateVertices(std::span<const VertexUpdate3D> updates);
    void updateVertices(std::span<const VertexUpdate3D> updates,WindowChanges3D& changes);
    unsigned regionCount() const;
    const MultiGpuIbm3D& region(unsigned i) const;
    WindowFaces3D boundary(unsigned i,unsigned rank) const;
    // Reverse rows are in boundary(other, peer, i). Query both sides
    // of region 1 explicitly when consuming a three-region layout.
    WindowFaces3D boundary(unsigned i,unsigned rank,unsigned other) const;
    const MultiGpuIbmStats& stats() const;
    void write(const std::filesystem::path& directory,bool inlineVtu=false) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace octree
