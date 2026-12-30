#pragma once
#include "SplitClosure.hpp"
#include <filesystem>

namespace octree::partition {

// One complete-root partition on the calling thread's current device.
// Communication is deliberately outside these operations.
class IbmRank {
public:
    OcTreeData tree;
    surface::SurfaceData geometry;
    closure::Requests requests;
    gpu::DeviceArray<HaloLeaf3D> ghosts;
    gpu::DeviceArray<InterfaceFace3D> faces;
    gpu::DeviceArray<std::uint64_t> offsets;

    std::vector<unsigned> forecast(GridGeometry grid,std::span<const MortonCode> roots,Level level);
    void refine(GridGeometry grid,std::span<const MortonCode> roots,Level level);
    void complete(Range range,std::span<const MortonCode> roots,Level level,
                  unsigned rank,std::span<const MortonCode> incoming);
    Border classify(Range range,std::span<const mesh::Vec3d> seeds,bool multiple);
    void publish(const Stitch& result);
};

void writeIndex(const std::filesystem::path& directory,unsigned count);

} // namespace octree::partition
