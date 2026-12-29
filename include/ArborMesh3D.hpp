#pragma once

#include "DeviceMesh3D.hpp"
#include "FacePatches3D.hpp"
#include "LeafMap3D.hpp"
#include "PeriodicPairs3D.hpp"
#include "SurfaceQueries3D.cuh"
#include "SurfaceNormals3D.hpp"
#include "SurfaceMap3D.hpp"
#include "SurfaceOutput3D.hpp"
#include "SharedSites3D.hpp"
#include "Refinement3D.hpp"

namespace octree {

// Fill six face anchors per leaf in axis-major order (-x,+x,-y,+y,-z,+z).
// Use DeviceMesh3D::adjacent for all subfaces in receiver-side order.
void indexFaces(OcTreeDeviceView tree, gpu::DeviceArray<unsigned>& neighbors);

} // namespace octree

namespace mesh3d {

// For a balanced, complete IBM tree. Both inputs must outlive the view.
// The caller owns the reusable neighbor buffer. Zone labels are optional.
DeviceMesh3D ibmMesh(octree::OcTreeDeviceView tree, gpu::DeviceArray<unsigned>& neighbors);

// Exact versions, local to one snapshot. capture advances frame even if
// nothing changed. A topology change invalidates the flag indexing too.
struct MeshRevision3D {
    std::uint64_t frame = 0, topology = 0, flags = 0;
};

// Optional owned device copy of a complete IBM layout. Independent of the
// generator's buffer swaps, valid until the next capture or destruction.
// Geometry, sizing and application fields are deliberately not retained.
class IbmSnapshot3D {
public:
    MeshRevision3D capture(octree::OcTreeDeviceView tree);
    MeshRevision3D revision() const noexcept { return revision_; }
    octree::OcTreeDeviceView deviceView() const;
    DeviceMesh3D deviceMesh() const;

private:
    MeshRevision3D revision_{};
    octree::GridGeometry grid_{};
    gpu::DeviceArray<octree::MortonCode> codes_;
    gpu::DeviceArray<octree::Level> levels_;
    gpu::DeviceArray<std::uint8_t> flags_,zones_;
    gpu::DeviceArray<unsigned> changes_;
    mutable gpu::DeviceArray<unsigned> neighbors_;
};

} // namespace mesh3d
