#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace mesh {

using VertexID = std::uint32_t;
using FaceID = std::uint32_t;

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Triangle {
    VertexID v0 = 0;
    VertexID v1 = 0;
    VertexID v2 = 0;
};

struct Geometry {
    std::vector<Vec3d> positions;
    std::vector<Triangle> triangles;
};

struct Attributes {
    std::vector<std::uint32_t> region_ids;
    std::vector<std::uint64_t> source_face_ids;

    // Three entries per triangle.
    std::vector<Vec3d> corner_normals;
};

struct Metadata {
    std::string source_file;
    std::string source_format;

    double length_scale = 1.0;
    // First triangle of each original VTK_QUAD, in increasing order.
    // User-provided source_face_ids need not be unique.
    std::vector<std::size_t> quad_starts;
};

struct MeshIR {
    Geometry geometry;
    Attributes attributes;
    Metadata metadata;
};

}  // namespace mesh
