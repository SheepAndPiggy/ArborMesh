#pragma once

#include "Refinement3D.hpp"
#include "SurfaceProximity3D.cuh"
#include <filesystem>

namespace surface {

// Synchronous binary VTK exports. Finish outstanding writes on nondefault
// streams first. Reference and tags are on the host, other arrays on GPU.
// Optional region_ids and source_face_ids follow concatenated input triangles.
// Vertex arrays follow the original concatenated index order. Unused
// vertices are omitted from the file and input_vertex_id retains the mapping.
void writeSurfaceVtp(const std::filesystem::path& path,TriangleView3D frame,
                     std::span<const mesh::Vec3d> reference={},
                     std::span<const mesh::Vec3d> nodalVectors={});
void writeSurfaceVtp(const std::filesystem::path& path,TriangleView3D frame,
                     std::span<const mesh::Vec3d> reference,
                     std::span<const mesh::Vec3d> nodalVectors,const mesh::Attributes& tags);

// One VTK vertex per query, including misses. Supply matching feedback
// to add cell indices and resolution diagnostics for the same layout.
void writeSamplesVtp(const std::filesystem::path& path,std::span<const mesh::Vec3d> points,
                     std::span<const SurfaceSample3D> samples,
                     std::span<const octree::PointResult3D> feedback={});
void writeSamplesVtp(const std::filesystem::path& path,std::span<const mesh::Vec3d> points,
                     std::span<const SurfaceSample3D> samples,
                     std::span<const octree::PointResult3D> feedback,const mesh::Attributes& tags);

} // namespace surface
