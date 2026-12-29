#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace octree {struct OcTreeDeviceView;}
namespace quadtree {struct DeviceView;}

namespace mesh {

struct BackgroundQuality {
    unsigned leaves,minLevel,maxLevel;
    double minEdge,maxEdge,maxAspect;
    unsigned worstLeaf; // first leaf at the maximum aspect ratio
    std::uint64_t hangingSubfaces;
};

// Synchronous, read-only audit of the complete background before hole masking.
// Throws invalid_argument on a gap, overlap, unrepresentable geometry or
// violated 2:1 face balance. Does not assess donor, near-wall or field data.
BackgroundQuality checkBackground(quadtree::DeviceView tree,cudaStream_t stream=nullptr);
BackgroundQuality checkBackground(octree::OcTreeDeviceView tree,cudaStream_t stream=nullptr);

} // namespace mesh
