#pragma once

#include "RefineRegion.hpp"

namespace octree {

// Absolute rigid transform of the reference wall. Axis need not be normalized.
struct Pose3D {
    mesh::Vec3d pivot;
    mesh::Vec3d axis{0,0,1};
    double radians = 0;
    mesh::Vec3d translation;
};

struct MotionGrid3D {
    Domain domain;
    mesh::Vec3d root, seed;
    Level level;
    Domain envelope; // bounds of all posed walls, before padding
    unsigned layers = 0;
};

void transform(mesh::Geometry& geometry, const Pose3D& pose);
Domain motionEnvelope(const mesh::Geometry& geometry, const std::vector<Pose3D>& poses);
refine::RefineRegion motionRegion(const MotionGrid3D& config, const GridGeometry& grid);

// IBM only. Leaf IDs, levels and Morton codes stay fixed for the lifetime
// of this object. Flags and zones are borrowed until the next update.
class FixedMotion3D {
public:
    FixedMotion3D(const MotionGrid3D& config, const mesh::Geometry& wall);
    OcTreeDeviceView updateDevice(const Pose3D& pose);
    OcTreeDeviceView deviceView() const { return tree().deviceView(); }
    const OcTreeData& tree() const;

private:
    Domain envelope_;
    OcTreeData tree_;
    surface::SurfaceData reference_;
    gpu::DeviceArray<surface::TriangleD> posed_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<int> parents_, arrivals_;
    gpu::DeviceArray<unsigned> neighbors_, invalid_;
    gpu::DeviceArray<std::uint8_t> nextFlags_;
    unsigned seed_;
};

} // namespace octree
