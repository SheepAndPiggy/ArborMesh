#pragma once
#include "Refinement3D.hpp"

namespace octree::targets {

// One level beyond the lattice denotes a size below representable
// resolution. Compare directly to avoid rounding exact powers of two.
__device__ inline unsigned required(const GridGeometry& g,unsigned level,double size) {
    if (size>0.) {
        unsigned k=1;
        for (double h=g.maxRootSize();h>size && k<=g.unitLevel;h*=.5) ++k;
        level=max(level,k);
    }
    return level;
}

__device__ inline bool valid(const PointTarget3D& q) {
    return isfinite(q.maxEdge) && q.maxEdge>=0 && isfinite(q.point.x) &&
           isfinite(q.point.y) && isfinite(q.point.z);
}

} // namespace octree::targets
