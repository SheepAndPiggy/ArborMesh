#pragma once
#include "OcTreeData.hpp"

namespace octree {

class Refinement3D;

// Sparse Morton requirements for uniform-resolution moving interfaces.
// Retained leaves stay in Morton order. Scratch buffers grow on demand.
class AdaptiveLayout3D {
public:
    void update(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers);
    void update(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers,
                Refinement3D& requests);
    void update(OcTreeData& tree, surface::TriangleView3D wall, Level level, unsigned layers,
                Refinement3D& requests);
    // protectedInterfaces is valid only just after an OverSet update
    // with all wall and Top leaves already at the requested level.
    void fitField(OcTreeData& tree, const feature::SizeFieldView& field, Level level, unsigned layers,
                  bool protectedInterfaces = false);
    // First output rank of each old leaf, valid until the next topology change.
    // Merged leaves can map past the end. Always verify spatial containment.
    const std::uint64_t* previousStarts() const noexcept { return previous_; }

private:
    void updateImpl(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers,
                    Refinement3D* requests);
    const std::uint64_t* previous_ = nullptr;
    gpu::DeviceArray<unsigned long long> keys_;
    gpu::DeviceArray<unsigned> below_, slots_, counters_;
    gpu::DeviceArray<MortonCode> queue_;
    gpu::DeviceArray<Level> depths_;
};

} // namespace octree
