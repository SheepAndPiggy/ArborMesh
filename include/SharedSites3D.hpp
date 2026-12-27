#pragma once

#include "SurfaceProximity3D.cuh"

namespace surface {

// An optional index for repeated world coordinates. Only geometric queries
// are shared. Per-cell fields, weights and independent requests stay with
// their original slots. All public spans refer to device storage.
class SharedSites3D {
public:
    // Snapshot a fixed point set in first-occurrence order. Rebuild after
    // changing coordinates or slot order, not after moving only the wall.
    void reset(std::span<const mesh::Vec3d> slots);
    std::span<const mesh::Vec3d> points() const {return {points_.data(),points_.size()};}
    std::span<const unsigned> indices() const {return {indices_.data(),indices_.size()};}

    // Revalidate every unique site at the current pose. hits[indices[i]]
    // corresponds to original slot i. Results last until the next query
    // or reset. Multiple consumers may read the same result.
    std::span<const SurfaceSample3D> query(TriangleView3D wall,QueryOptions3D options={},
                                           cudaStream_t stream=nullptr);
private:
    gpu::DeviceArray<mesh::Vec3d> points_;
    gpu::DeviceArray<unsigned> indices_;
    gpu::DeviceArray<int> hints_;
    gpu::DeviceArray<SurfaceSample3D> samples_;
};

} // namespace surface
