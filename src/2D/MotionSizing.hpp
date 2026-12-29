#pragma once
#include "FixedMotion2D.hpp"

namespace mesh2d::motion {

// The reference curve and its size constraints belong to the same rigid
// frame. Transform the geometry without redoing curvature or gap searches.
class Sizing {
    struct Posed {
        gpu::DeviceArray<Segment> segments;
        gpu::DeviceArray<Box> boxes;
        SurfaceView update(SurfaceView reference,const Pose2D& pose);
    };
    SurfaceData reference_;
    SizeField field_;
    std::optional<SurfaceData> top_;
    Posed wall_,boundary_;
    gpu::DeviceArray<double> samples_;
public:
    Sizing(const MotionGrid& config,quadtree::DeviceView roots,const Geometry& wall,
           const Geometry* top=nullptr);
    SizeFieldView update(const Pose2D& pose);
    SurfaceView interface{};
    SizeFieldView view{};
    gpu::DeviceArray<quadtree::MortonCode> roots;
    void sample(DeviceMesh2D mesh,Mesh& host);
};
} // namespace mesh2d::motion
