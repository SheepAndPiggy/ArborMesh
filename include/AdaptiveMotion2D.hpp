#pragma once
#include "FixedMotion2D.hpp"
#include "DeviceMesh2D.hpp"

namespace mesh2d {
struct SizeWork2D {
    unsigned long long queries=0,reused=0,outside=0;
    unsigned roots=0; // roots used for sizing, before restoring the dense background
    unsigned long long bounded=0; // center decisions certified by reference samples
};
struct AdaptiveStats {
    std::size_t splits = 0, merges = 0, retained = 0;
    std::size_t reusedLinks = 0, cachedEdges = 0, searchedEdges = 0;
};

// Adaptive Morton layout persists on the GPU between steps.
class AdaptiveMotion2D {
public:
    AdaptiveMotion2D(MotionGrid config, Geometry wall);
    AdaptiveMotion2D(MotionGrid config, OversetInput blocks);
    // update() is the original eager API. Device-only steps leave host
    // accessors at the last download. download() is idempotent per frame.
    DeviceMesh2D updateDevice(const Pose2D& pose);
    DeviceMesh2D deviceView() const;
    const OversetMesh& download();
    const OversetMesh& update(const Pose2D& pose);
    const quadtree::HostData& layout() const noexcept { return layout_; }
    const AdaptiveStats& stats() const noexcept { return stats_; }
    // Optional synchronous diagnostic. Counts decisions, not individual BVH nodes.
    SizeWork2D sizeWork() const;
    // Previous unperforated leaf index for matching (Morton,level), UINT32_MAX otherwise.
    const std::vector<unsigned>& previousIds() const noexcept { return previous_; }
private:
    using Code = quadtree::MortonCode;
    void initialize();
    void advance(const Pose2D& pose);
    void adapt(const Pose2D& pose);
    void reconnect(const Pose2D& pose,DeviceMesh2D& view);
    OversetMesh downloadOverset();
    quadtree::HostData readLayout(const std::uint8_t* packed, unsigned count) const;
    Mesh materialize(const quadtree::HostData& leaves);
    std::vector<Code> pointKeys_;
    std::vector<unsigned> pointSlots_;
    void classify();
    MotionGrid config_;
    Geometry reference_, boundary_;
    std::optional<OversetInput> blocks_;
    quadtree::QuadTreeData tree_;
    quadtree::HostData layout_;
    std::vector<Code> roots_;
    gpu::DeviceArray<unsigned long long> keys_;
    gpu::DeviceArray<unsigned> bits_, descendants_, frontier_, counters_;
    gpu::DeviceArray<std::uint8_t> scratch_, packed_, lastPacked_;
    gpu::DeviceArray<Code> keysNow_, keysLast_;
    gpu::DeviceArray<unsigned> devicePrevious_;
    DeviceMesh2D view_;
    Pose2D pose_;
    unsigned lastCount_ = 0;
    bool ready_ = false, downloaded_ = false, priorOnHost_ = false;
    std::vector<unsigned> previous_;
    std::shared_ptr<motion::Donors> donors_;
    std::shared_ptr<motion::Sizing> sizing_;
    void fitSizing(const Pose2D& pose);
    unsigned hitCapacity_ = 0;
    gpu::DeviceArray<Segment> deviceSegments_;
    gpu::DeviceArray<unsigned> neighbors_, parents_;
    OversetMesh frame_;
    AdaptiveStats stats_;
};
}
