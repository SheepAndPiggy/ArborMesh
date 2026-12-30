#pragma once
#include "WindowIbm3D.hpp"
#include "PartitionOps.hpp"

namespace octree::partition {

class PeerBuffers;

OCTREE_HD unsigned touched(const GridGeometry& g,MortonCode code,Level level) {
    unsigned u[3],bits=0;
    morton::decode(code,u[0],u[1],u[2]);
    const auto h=cellUnits(g,level),mask=unitsPerRoot(g)-1;
    for (unsigned a=0;a<3;++a) {
        if (!(u[a]&mask)) bits|=1u<<(2*a);
        if (!((u[a]+h)&mask)) bits|=2u<<(2*a);
    }
    return bits;
}

std::vector<RootRange3D> frozenRanges(PartitionView3D view,std::span<const MortonCode> codes);

struct RootIndex {
    std::vector<unsigned> cuts; // after migration
    std::vector<RootRange3D> ranges; // only when a report is requested
};

// Both views cover the same ordered root set. Old and new rank cuts
// can differ. The caller holds both layouts alive until this returns.
void compareWindow(const MultiGpuIbm3D& before,const MultiGpuIbm3D& after,
                   std::span<const MortonCode> codes,RootIndex& old,RootIndex& current,
                   bool staged,std::span<PeerBuffers* const> buffers,const ForRanks& run,
                   WindowChanges3D& changes);

} // namespace octree::partition
