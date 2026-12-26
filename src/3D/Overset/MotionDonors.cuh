#pragma once
#include "OversetMotion3D.hpp"
#include "../LocalPartition.cuh"
namespace overset {
struct DonorCache;
std::shared_ptr<DonorCache> makeDonorCache(const std::vector<Block>& blocks, const MotionView& view);
void connectFrame(DonorCache& cache, MotionView& view, const unsigned* neighbors,
                  surface::LbvhView volume, const unsigned* ids, const std::uint64_t* previous,
                  octree::LocalGraph graph, gpu::DeviceArray<unsigned>& compact,
                  gpu::DeviceArray<std::byte>& scratch);
}
