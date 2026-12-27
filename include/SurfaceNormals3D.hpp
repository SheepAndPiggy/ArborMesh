#pragma once
#include "SurfaceData.hpp"

namespace surface {

// One cache per fixed, indexed input connectivity. Faces sharing a position
// but not a vertex ID are intentionally not welded (moving bodies may touch).
// orient() borrows the input and returns additional device arrays owned here.
// Use revision=0 to force a new pose, or a different revision for every update.
class NormalCache3D {
public:
    TriangleView3D orient(TriangleView3D frame);

private:
    void build(TriangleView3D frame);
    const mesh::Triangle* faces_=nullptr;
    const unsigned* ids_=nullptr;
    const TriangleD* pose_=nullptr;
    std::uint64_t revision_=0;
    Orientation3D orientation_=Orientation3D::Unknown;
    gpu::DeviceArray<unsigned> offsets_,fans_,inverse_;
    gpu::DeviceArray<int> adjacent_;
    gpu::DeviceArray<NormalD> normals_,vertex_;
    gpu::DeviceArray<PseudoNormalsD> pseudo_;
};
} // namespace surface
