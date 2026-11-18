#pragma once

#include "MeshIR.hpp"
#include "VolumeMesh.hpp"

#include <cstddef>
#include <string>

namespace iso {

struct IsoSurfaceStats {
    std::size_t cellCount = 0;
    std::size_t hangingPointCount = 0;  // points whose value was constrained
    std::size_t constraintPasses = 0;
    std::size_t triangleCount = 0;
    std::size_t vertexCount = 0;
    std::size_t degenerateDropped = 0;
    double seconds = 0.0;               // wall time of the extraction
};

// Extracts the iso-surface value == iso of the point field
// volume.data().pointDistance on an adaptive (octree, 2:1 or not)
// axis-aligned hexahedral mesh, entirely on the GPU.
//
// Method (adaptive marching tetrahedra, crack-free):
//   1. the integer octree layout is recovered from the hexahedra (the mesh
//      must come from an octree: every cell spans 2^k finest units on each
//      axis and is aligned to its size);
//   2. every hanging point (lying inside an edge or face of a coarser cell)
//      gets the value the coarser cell interpolates there, so both sides of
//      a 2:1 interface describe the same piecewise-linear field;
//   3. each cell is split into the 6 Kuhn tetrahedra, whose face
//      triangulations are nested across refinement levels, and every
//      tetrahedron is polygonized (0, 1 or 2 triangles);
//   4. crossing points are keyed by the smallest mesh edge that contains
//      them, so coarse and fine sides produce bit-identical vertices, which
//      are welded into an indexed, consistently oriented mesh.
// Triangles face the side with value > iso (the fluid side for a signed
// wall distance). The result carries per-corner normals (face normals).
mesh::MeshIR extractIsoSurface(
    const mesh::VolumeMesh& volume,
    double iso = 0.0,
    IsoSurfaceStats* stats = nullptr
);

// Reads a Tecplot .dat volume (point variable "wall_distance" or the given
// variable), extracts the iso-surface and writes it as .stl (binary) or
// .vtu according to the output extension.
IsoSurfaceStats extractIsoSurfaceFromDat(
    const std::string& datPath,
    const std::string& outputPath,
    double iso = 0.0,
    const std::string& variable = "wall_distance"
);

}  // namespace iso
