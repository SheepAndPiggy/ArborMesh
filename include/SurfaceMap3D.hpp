#pragma once

#include "SurfaceProximity3D.cuh"

namespace surface {

// Fixed material attachment to a triangle in a moving indexed surface.
// Vertex IDs use the original concatenated order. Weights are in A,B,C order.
struct VertexStencil3D {
    unsigned vertex[3];
    int triangle; // sorted triangle in the topology passed to bind()
    double weight[3];
};

// Once per reference attachment. The position and field operations do not
// perform a new closest-point search or allocate storage. The caller owns
// all input/output device spans. Each operation overwrites the output.
class SurfaceMap3D {
public:
    // Missing/invalid samples are rejected rather than dropping a load.
    // Keep the input connectivity and triangle permutation fixed. The
    // samples themselves are copied into compact, independent stencils.
    void bind(TriangleView3D frame,std::span<const SurfaceSample3D> samples);
    std::span<const VertexStencil3D> stencils() const { return {rows_.data(),ready_ ? rows_.size() : 0}; }
    void positions(TriangleView3D frame,std::span<mesh::Vec3d> sites,cudaStream_t stream=nullptr) const;

    // G maps vertex data to material sites. G^T sums weighted site data
    // into the vertices in stable site order, including zero for unused vertices.
    void gather(std::span<const double> vertices,std::span<double> sites,cudaStream_t stream=nullptr) const;
    void gather(std::span<const mesh::Vec3d> vertices,std::span<mesh::Vec3d> sites,
                cudaStream_t stream=nullptr) const;
    void transpose(std::span<const double> sites,std::span<double> vertices,cudaStream_t stream=nullptr) const;
    void transpose(std::span<const mesh::Vec3d> sites,std::span<mesh::Vec3d> vertices,
                   cudaStream_t stream=nullptr) const;

private:
    template<class T> void apply(std::span<const T> input,std::span<T> output,bool reverse,
                                 cudaStream_t stream) const;
    gpu::DeviceArray<VertexStencil3D> rows_;
    gpu::DeviceArray<unsigned> corners_,offsets_;
    const mesh::Triangle* faces_=nullptr;
    const unsigned* ids_=nullptr;
    unsigned vertices_=0;
    int triangles_=0;
    bool ready_=false;
};

} // namespace surface
