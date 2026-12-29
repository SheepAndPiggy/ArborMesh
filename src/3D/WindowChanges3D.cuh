#pragma once
#include "WindowIbm3D.hpp"
#include "PartitionOps.hpp"

namespace octree::partition {

struct RootIndex {
    std::vector<unsigned> cuts; // after migration
    std::vector<RootRange3D> ranges; // only when a report is requested
};

// Both views cover the same ordered root set. Old and new rank cuts
// can differ. The caller holds both layouts alive until this returns.
void compareWindow(const MultiGpuIbm3D& before,const MultiGpuIbm3D& after,
                   std::span<const MortonCode> codes,RootIndex& old,RootIndex& current,
                   bool staged,const ForRanks& run,WindowChanges3D& changes);

} // namespace octree::partition
