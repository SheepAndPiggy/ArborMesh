#pragma once
#include "WindowIbm3D.hpp"

namespace octree::partition {

// Both views cover the same ordered root set. Old and new rank cuts
// can differ. The caller holds both layouts alive until this returns.
void compareWindow(const MultiGpuIbm3D& before,const MultiGpuIbm3D& after,
                   std::span<const MortonCode> codes,bool staged,WindowChanges3D& changes);

} // namespace octree::partition
