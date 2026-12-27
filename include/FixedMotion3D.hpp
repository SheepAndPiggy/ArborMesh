#pragma once

#include "RefineRegion.hpp"
#include "AdaptiveLayout3D.hpp"
#include "LeafMap3D.hpp"
#include "SizeField.hpp"
#include <optional>
#include <span>

namespace mesh3d { struct DeviceMesh3D; }
namespace surface { class NormalCache3D; }
namespace octree {
class LocalPartition;
class MotionLeafMap;
struct MotionSizing;
class VertexMotion;
class Refinement3D;
struct ContactStats {
    std::size_t rays = 0;
    std::size_t reusedSelf = 0;
    std::size_t previousBounds = 0;
    std::size_t searched = 0;
};
namespace rigid { struct Rigid; }

// Absolute rigid transform of the reference wall. Axis need not be normalized.
struct Pose3D {
    mesh::Vec3d pivot;
    mesh::Vec3d axis{0,0,1};
    double radians = 0;
    mesh::Vec3d translation;
};

enum class VertexMemory { Host, Device };

// Absolute wall coordinates in original point order, before the optional
// rigid pose. The caller owns this storage for the duration of the call.
struct VertexFrame3D {
    std::span<const mesh::Vec3d> points;
    Pose3D pose{};
    VertexMemory memory = VertexMemory::Host;
};

struct MotionGrid3D {
    Domain domain;
    mesh::Vec3d root, seed;
    Level level;
    Domain envelope; // bounds of all posed walls, before padding
    unsigned layers = 0;
    std::optional<feature::SizeFieldOptions> sizing = std::nullopt;
    // IBM only. A topology-only update keeps exact CUT flags and does
    // not require an exterior seed or allocate connected components.
    bool classifyZones = true;
    PeriodicAxes periodic = PeriodicAxes::None;
    // Optional device map between successive completed background layouts.
    bool trackLeafMap = false;
};

void transform(mesh::Geometry& geometry, const Pose3D& pose);
Domain motionEnvelope(const mesh::Geometry& geometry, const std::vector<Pose3D>& poses);
refine::RefineRegion motionRegion(const MotionGrid3D& config, const GridGeometry& grid);

// All device pointers are borrowed until the next update.
class IbmMotion3D {
public:
    IbmMotion3D(const MotionGrid3D& config, const mesh::Geometry& wall, bool adaptive);
    IbmMotion3D(const MotionGrid3D& config, std::span<const mesh::Geometry> bodies, bool adaptive);
    OcTreeDeviceView updateDevice(const Pose3D& pose);
    OcTreeDeviceView updateBodies(std::span<const Pose3D> poses);
    OcTreeDeviceView updateVertices(std::span<const VertexFrame3D> frames);
    // Additional constraints apply to this frame only. A fixed layout
    // reports coverage without changing the prebuilt tree.
    OcTreeDeviceView updateDevice(const Pose3D& pose, Refinement3D& requests);
    OcTreeDeviceView updateBodies(std::span<const Pose3D> poses, Refinement3D& requests);
    OcTreeDeviceView updateVertices(std::span<const VertexFrame3D> frames, Refinement3D& requests);
    OcTreeDeviceView deviceView() const { return tree().deviceView(); }
    mesh3d::DeviceMesh3D deviceMesh() const;
    // Empty on the first frame, borrowed until the next update attempt.
    mesh3d::LeafMapView3D leafMap() const;
    // Posed triangles and boxes in the same order used by refinement.
    // Borrowed until the next update attempt. No normals are computed.
    surface::TriangleView3D surfaceView() const;
    // Opt in to current normals, pseudonormals and edge adjacency.
    surface::TriangleView3D surfaceView(bool normals) const;
    // Geometry-only advances invalidate the previous grid view. Capture
    // its topology before using these on steps without remeshing.
    surface::TriangleView3D poseBodies(std::span<const Pose3D> poses,bool normals=true);
    surface::TriangleView3D poseVertices(std::span<const VertexFrame3D> frames,bool normals=true);
    const OcTreeData& tree() const;
    std::size_t partitionLeafCount() const;
    feature::SizeFieldView sizeField() const;
    ContactStats contactStats() const;

private:
    OcTreeDeviceView update(std::span<const Pose3D> poses, VertexMotion* vertices,
                            Refinement3D* requests=nullptr,const mesh::Vec3d* direct=nullptr);
    OcTreeDeviceView submit(std::span<const VertexFrame3D> frames,Refinement3D* requests);
    surface::LbvhView stage(std::span<const Pose3D> poses,VertexMotion* vertices,
                            const mesh::Vec3d* direct=nullptr);
    MotionGrid3D config_;
    bool adaptive_;
    AdaptiveLayout3D layout_;
    OcTreeData tree_;
    surface::SurfaceData reference_;
    gpu::DeviceArray<surface::TriangleD> posed_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<int> parents_, arrivals_;
    mutable gpu::DeviceArray<unsigned> neighbors_;
    gpu::DeviceArray<unsigned> invalid_;
    gpu::DeviceArray<unsigned> cutBits_;
    std::shared_ptr<LocalPartition> local_;
    std::shared_ptr<MotionLeafMap> leafMap_;
    mutable bool neighborsValid_ = false;
    gpu::DeviceArray<std::uint8_t> nextFlags_;
    unsigned seed_;
    std::size_t bodies_;
    gpu::DeviceArray<unsigned> owners_;
    gpu::DeviceArray<rigid::Rigid> motions_;
    std::shared_ptr<MotionSizing> sizing_;
    std::shared_ptr<VertexMotion> vertices_;
    feature::SizeFieldView currentField_{};
    std::uint64_t geometryRevision_ = 0;
    bool frameReady_ = false, surfaceReady_ = false;
    mutable std::shared_ptr<surface::NormalCache3D> normals_;
};

// Leaf IDs, levels and Morton codes stay fixed in this mode.
class FixedMotion3D : public IbmMotion3D {
public:
    FixedMotion3D(const MotionGrid3D& cfg, const mesh::Geometry& wall)
        : IbmMotion3D(cfg,wall,false) {}
};

class AdaptiveMotion3D : public IbmMotion3D {
public:
    AdaptiveMotion3D(const MotionGrid3D& cfg, const mesh::Geometry& wall)
        : IbmMotion3D(cfg,wall,true) {}
};

} // namespace octree
