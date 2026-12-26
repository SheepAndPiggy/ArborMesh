#pragma once
#include "FixedMotion2D.hpp"
#include <memory>

namespace mesh2d {
namespace motion { struct Donors; }

struct AdaptiveStats {
    std::size_t splits = 0, merges = 0, retained = 0;
    std::size_t reusedLinks = 0, cachedEdges = 0, searchedEdges = 0;
};

// Adaptive Morton layout persists on the GPU between steps.
class AdaptiveMotion2D {
public:
    AdaptiveMotion2D(MotionGrid config, Geometry wall);
    AdaptiveMotion2D(MotionGrid config, OversetInput blocks);
    const OversetMesh& update(const Pose2D& pose);
    const quadtree::HostData& layout() const noexcept { return layout_; }
    const AdaptiveStats& stats() const noexcept { return stats_; }
    // Previous unperforated leaf index for matching (Morton,level), UINT32_MAX otherwise.
    const std::vector<unsigned>& previousIds() const noexcept { return previous_; }
private:
    using Code = quadtree::MortonCode;
    void initialize();
    void adapt(const Pose2D& pose);
    void reconnect(const Pose2D& pose);
    Mesh materialize(const quadtree::HostData& leaves);
    std::vector<Code> pointKeys_;
    std::vector<unsigned> pointSlots_;
    void classify(quadtree::HostData& current);
    MotionGrid config_;
    Geometry reference_, boundary_;
    std::optional<OversetInput> blocks_, posed_;
    quadtree::QuadTreeData tree_;
    quadtree::HostData layout_;
    std::vector<Code> roots_;
    gpu::DeviceArray<unsigned long long> keys_;
    gpu::DeviceArray<unsigned> bits_, descendants_, frontier_, counters_;
    gpu::DeviceArray<std::uint8_t> scratch_, packed_;
    std::vector<unsigned> previous_;
    std::shared_ptr<motion::Donors> donors_;
    unsigned hitCapacity_ = 0;
    gpu::DeviceArray<Segment> deviceSegments_;
    gpu::DeviceArray<unsigned> neighbors_, parents_;
    OversetMesh frame_;
    AdaptiveStats stats_;
};
}
