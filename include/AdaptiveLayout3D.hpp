#pragma once
#include "OcTreeData.hpp"

namespace octree {

// Sparse Morton requirements for uniform-resolution moving interfaces.
// Retained leaves stay in Morton order. Scratch buffers grow on demand.
class AdaptiveLayout3D {
public:
    void update(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers);

private:
    gpu::DeviceArray<unsigned long long> keys_;
    gpu::DeviceArray<unsigned> below_, slots_, counters_;
    gpu::DeviceArray<MortonCode> queue_;
    gpu::DeviceArray<Level> depths_;
};

} // namespace octree
