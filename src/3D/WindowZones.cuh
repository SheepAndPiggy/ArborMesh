#pragma once
#include "WindowChanges3D.cuh"
#include <map>

namespace octree::partition {

// Only the exterior components that touch an opening can switch zones.
// Each nonempty word addresses a subset of 32 consecutive local leaves.
struct ExteriorZones {
    struct Word {unsigned first,mask;};
    struct Impact {unsigned long long code;unsigned count,faces;};
    struct Group {
        unsigned id=0,first=0,count=0,ghostFirst=0,ghostCount=0;
        bool open=false,saved=false;
        std::vector<Impact> impact;
    };
    std::vector<Group> groups;
    gpu::DeviceArray<Word> words;
    gpu::DeviceArray<unsigned> ghostSlots;
    gpu::DeviceArray<std::uint8_t> alternate;
    gpu::DeviceArray<HaloLeaf3D> alternateGhosts;
    bool valid=false,prepared=false;

    void build(const unsigned* labels,unsigned n,const Stitch& links);
    void describe(PartitionView3D view,std::span<const unsigned> target,
                  std::map<MortonCode,RootChange3D>& changed);
    void prepare(PartitionView3D view,std::span<const unsigned> target);
    void publish(gpu::DeviceArray<std::uint8_t>& zones,gpu::DeviceArray<HaloLeaf3D>& ghosts,
                 std::span<const unsigned> target) noexcept;
};
} // namespace octree::partition
