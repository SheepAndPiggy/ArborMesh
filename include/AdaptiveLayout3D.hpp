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
    friend class MotionLeafMap;
    // A later split would overwrite the just-retired input. Its old
    // emission offsets are dead on all such paths. Swap storage once,
    // before any further balancing, without a device copy.
    bool retainInput_=false;
    bool preserveInput(OcTreeData& tree) {
        if (!retainInput_) return false;
        tree.nextCodes_.swap(tree.offsets_);
        retainInput_=false;
        return true;
    }
    void updateImpl(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers,
                    Refinement3D* requests);
    const std::uint64_t* previous_ = nullptr;
    gpu::DeviceArray<unsigned long long> keys_;
    gpu::DeviceArray<unsigned> below_, slots_, counters_;
    gpu::DeviceArray<MortonCode> queue_;
    gpu::DeviceArray<Level> depths_;
};

} // namespace octree
