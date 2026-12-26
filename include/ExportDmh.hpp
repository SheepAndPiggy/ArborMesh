#pragma once

#include <filesystem>

namespace mesh { struct Geometry; }
namespace octree { class OcTreeData; }
namespace surface { class SurfaceData; }

namespace foundation {

// The directory must be new or empty. The tree must be classified and face-balanced.
void exportDmh(const std::filesystem::path& directory, const octree::OcTreeData& tree,
               const mesh::Geometry& geometry, bool writeNative = true, bool ascii = true);

// Writes Foundation solution-point data in the input DMH's cell order.
void exportDat(const std::filesystem::path& dmhPath, const std::filesystem::path& outputPath,
               const surface::SurfaceData& surface, int order);

}  // namespace foundation
