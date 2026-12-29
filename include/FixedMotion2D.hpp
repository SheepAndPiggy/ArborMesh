#pragma once
#include "Overset2D.hpp"
#include "DeviceMesh2D.hpp"
#include <memory>
#include <optional>

namespace mesh2d {
namespace motion { struct Donors; class Sizing; }
// Absolute rigid transform, not an increment from the preceding frame.
struct Pose2D {
    Vec2 pivot;
    double radians = 0;
    Vec2 translation;
};
struct MotionGrid {
    quadtree::Domain domain;
    Vec2 root, seed;
    quadtree::Level level;
    Box envelope; // contains every posed wall (IBM) or Top (OverSet)
    unsigned layers = 0;
    quadtree::PeriodicAxes periodic = quadtree::PeriodicAxes::None;
    std::optional<SizeFieldOptions> sizing{};
};

void transform(Geometry& geometry, const Pose2D& pose);
void transform(OversetInput& input, const Pose2D& pose);
quadtree::RefineRegion motionRegion(const MotionGrid& config, quadtree::GridGeometry grid);

// CPU connectivity and device Morton layout are built once. A frame remains
// valid until the next update. Background IDs include masked OverSet cells.
class FixedMotion2D {
public:
    FixedMotion2D(MotionGrid config, Geometry wall);
    FixedMotion2D(MotionGrid config, OversetInput blocks);
    DeviceMesh2D updateDevice(const Pose2D& pose);
    DeviceMesh2D deviceView() const;
    const OversetMesh& download();
    const OversetMesh& update(const Pose2D& pose);
    const quadtree::HostData& layout() const noexcept { return layout_; }
    const std::vector<unsigned>& changedCells() const noexcept { return changed_; }
    const std::vector<unsigned>& exposedCells() const noexcept { return exposed_; }
    const Geometry& wall() const noexcept { return posed_ ? posed_->wall : boundary_; }
private:
    void initialize();
    void classify(const Pose2D* devicePose=nullptr);
    void prepare(const Pose2D& pose,bool device);
    void commitZones();
    void connectDevice(const Pose2D& pose,DeviceMesh2D& view);
    void downloadOverset();
    void reconnect();
    MotionGrid config_;
    Geometry reference_, boundary_;
    std::optional<OversetInput> blocks_, posed_;
    quadtree::QuadTreeData tree_;
    quadtree::HostData layout_;
    OversetMesh frame_;
    std::size_t fixedPoints_ = 0;
    std::vector<std::uint8_t> nextZones_;
    unsigned seed_ = 0;
    bool initialized_ = false;
    std::vector<unsigned> changed_, exposed_;
    std::vector<Segment> segments_;
    gpu::DeviceArray<Segment> deviceSegments_;
    gpu::DeviceArray<unsigned> neighbors_, mask_, parent_;
    gpu::DeviceArray<std::uint8_t> zones_, nextDeviceZones_, deviceFlags_;
    gpu::DeviceArray<unsigned> devicePrevious_;
    std::shared_ptr<motion::Donors> donors_;
    std::shared_ptr<motion::Sizing> sizing_;
    DeviceMesh2D view_;
    Pose2D pose_;
    bool ready_=false, downloaded_=false, skipped_=false;
};
}
