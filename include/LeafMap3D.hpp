#pragma once
#include "OcTreeData.hpp"

namespace mesh3d {

// Direction always refers to the transition from old to new, even for
// oldForNew(). These are topological relationships, not field weights.
enum class LeafChange : std::uint8_t { Unchanged, Refined, Coarsened, Invalid };

struct LeafRange3D {
    unsigned begin=0, end=0; // half-open, positive-volume intersections
    LeafChange change=LeafChange::Invalid;
    OCTREE_HD unsigned count() const {return end-begin;}
};

// Both arrays live on the device. Each entry is the first overlapping
// leaf on the other tree. The last entry is the opposite tree's count.
struct LeafMapView3D {
    const unsigned* oldToNew=nullptr;
    const unsigned* newToOld=nullptr;
    unsigned oldCount=0, newCount=0;

    OCTREE_HD LeafRange3D newForOld(unsigned oldLeaf) const {
        if (oldLeaf>=oldCount) return {};
        return range(oldLeaf,oldToNew,newToOld,LeafChange::Refined,LeafChange::Coarsened);
    }
    OCTREE_HD LeafRange3D oldForNew(unsigned newLeaf) const {
        if (newLeaf>=newCount) return {};
        return range(newLeaf,newToOld,oldToNew,LeafChange::Coarsened,LeafChange::Refined);
    }

    // For a known fixed background. Active OverSet cell IDs may still change.
    OCTREE_HD static LeafMapView3D identity(unsigned count) {return {nullptr,nullptr,count,count};}

private:
    OCTREE_HD static LeafRange3D range(unsigned i,const unsigned* forward,const unsigned* reverse,
                                      LeafChange many,LeafChange part) {
        if (!forward) return {i,i+1,LeafChange::Unchanged};
        const auto j=forward[i],next=forward[i+1];
        if (next>j+1) return {j,next,many};
        // Siblings mapping to the same ancestor have equal consecutive
        // starts. The reverse map identifies the entire sibling interval.
        return {j,j+1,reverse[j+1]>reverse[j]+1 ? part : LeafChange::Unchanged};
    }
};

class LeafMap3D {
public:
    // Use two simultaneously live, complete background forests on the
    // same lattice. Results are owned until the next build/advance/capture.
    LeafMapView3D build(octree::OcTreeDeviceView before,octree::OcTreeDeviceView after,
                        cudaStream_t stream=nullptr);

    // For borrowed frames: capture once before changing the producer, then
    // advance after each successful update. Retains only the Morton starts.
    void capture(octree::OcTreeDeviceView before,cudaStream_t stream=nullptr);
    LeafMapView3D advance(octree::OcTreeDeviceView after,cudaStream_t stream=nullptr);

private:
    gpu::DeviceArray<octree::MortonCode> history_;
    octree::GridGeometry grid_{};
    gpu::DeviceArray<unsigned> oldToNew_,newToOld_;
};
} // namespace mesh3d
