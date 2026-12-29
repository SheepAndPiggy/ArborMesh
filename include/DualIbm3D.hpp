#pragma once
#include "MultiGpuIbm3D.hpp"
#include <array>

namespace octree {
// Source compatibility for the earlier two-device prototype.
using DualIbmStats=MultiGpuIbmStats;
class DualIbm3D final : public MultiGpuIbm3D {
public:
    DualIbm3D(std::array<int,2> devices,const Domain& domain,const mesh::Vec3d& spacing,
              const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
              PeriodicAxes axes=PeriodicAxes::None,bool forceStaging=false)
        : MultiGpuIbm3D({devices[0],devices[1]},domain,spacing,surface,level,seeds,axes,forceStaging) {}
};
} // namespace octree
