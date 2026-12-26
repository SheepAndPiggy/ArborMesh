#pragma once
#include "FixedMotion2D.hpp"
#include <unordered_map>

namespace mesh2d {
struct AdaptiveStats {
    std::size_t splits = 0, merges = 0, retained = 0;
    std::size_t reusedLinks = 0, cachedEdges = 0, searchedEdges = 0;
};

// Reference counts belong to spatial cells, never to transient array indices.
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
    struct Node { unsigned cuts = 0, splits = 0; };
    struct Edit { Code code; unsigned level; };
    void initialize();
    std::vector<Code> rasterize();
    void adjust(unsigned level, unsigned x, unsigned y, int delta, bool cut);
    void adapt(const std::vector<Code>& current);
    void emit(Code code, unsigned level);
    void reconnect();
    void classify(quadtree::HostData& current);
    MotionGrid config_;
    Geometry reference_, boundary_;
    std::optional<OversetInput> blocks_, posed_;
    quadtree::QuadTreeData tree_;
    quadtree::HostData base_, next_, layout_;
    std::vector<std::unordered_map<Code,Node>> nodes_;
    std::vector<Code> cuts_;
    std::vector<Edit> edits_;
    std::vector<unsigned> previous_, compact_;
    unsigned backgroundCount_ = 0;
    std::vector<Segment> segments_;
    gpu::DeviceArray<Segment> deviceSegments_;
    gpu::DeviceArray<Code> hits_;
    gpu::DeviceArray<unsigned> count_, neighbors_, parents_;
    OversetMesh frame_;
    AdaptiveStats stats_;
};
}
