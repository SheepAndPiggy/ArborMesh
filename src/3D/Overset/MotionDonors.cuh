#pragma once
#include "OversetMotion3D.hpp"
#include "../LocalPartition.cuh"
namespace overset {

// Right-first traversal visits Morton leaves in descending order. Keep
// the first node in full, then use exact offsets while they fit. A failed
// insertion invalidates the entire list, even on its second entry.
struct Candidates {
    static constexpr unsigned capacity=8;
    unsigned first;
    std::uint16_t delta[capacity];
    float clearance;
    std::uint8_t count, reused, wholeHole;
    std::uint8_t interiorSlot; // 1-based, zero requires point samples

    OCTREE_HD bool valid() const { return count<=capacity; }
    OCTREE_HD unsigned node(unsigned i) const { return first-delta[i]; }
    OCTREE_HD bool append(unsigned value) {
        if (!count) first=value;
        if (count>=capacity || value>first || first-value>UINT16_MAX) {
            count=capacity+1;
            clearance=0;
            return false;
        }
        delta[count++]=static_cast<std::uint16_t>(first-value);
        return true;
    }
};

struct DonorCache;
std::shared_ptr<DonorCache> makeDonorCache(const std::vector<Block>& blocks, const MotionView& view);
void connectFrame(DonorCache& cache, MotionView& view, const unsigned* neighbors,
                  surface::LbvhView volume, const unsigned* ids, const std::uint64_t* previous,
                  octree::LocalGraph graph, unsigned stationary, gpu::DeviceArray<unsigned>& compact,
                  gpu::DeviceArray<std::byte>& scratch);
}
