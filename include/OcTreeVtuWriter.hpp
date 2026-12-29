#pragma once

#include "OcTreeData.hpp"
#include "VolumeMesh.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace octree {

struct VtuWriteStats {
    std::size_t cellCount = 0;
    std::size_t pointCount = 0;
    std::uint64_t fileBytes = 0;

    // Phase times in seconds.
    double gpuSeconds = 0.0;       // corner merge, connectivity, points (GPU)
    double downloadSeconds = 0.0;  // device -> host copies
    double writeSeconds = 0.0;     // serialization into the OS page cache
    double syncSeconds = 0.0;      // fsync to the storage device
};

// Writes the leaves as VTK_HEXAHEDRON cells to a binary (appended raw,
// UInt64 headers) VTU file. Coincident corners are merged on the GPU;
// hanging nodes on 2:1 faces are left unconnected.
// Cell data: "level", "surface" (1 when the leaf intersects the surface) and,
// once the tree has been classified, "zone" (mesh::Zone).
VtuWriteStats writeVtu(const std::string& path, const OcTreeData& tree);
VtuWriteStats writeVtu(const std::string& path, const OcTreeData& tree,
                       const std::vector<double>& targets);

// Inline Base64 for XML readers that cannot handle appended raw data.
VtuWriteStats writeVtuInline(const std::string& path, const OcTreeData& tree,
                             const std::vector<double>& targets = {});

// Crinkle slice: writes only the leaves cut by the plane
// coordinate[axis] == value, i.e. lo <= value < hi along that axis (on the
// domain max face the last layer is written). axis: 0 = x, 1 = y, 2 = z.
VtuWriteStats writeVtuSlice(
    const std::string& path,
    const OcTreeData& tree,
    int axis,
    double value
);

// Builds the host-side volume mesh (hexahedra, level, zone, domain boundary
// faces) from a classified tree. Corners are merged on the GPU.
mesh::VolumeMesh toVolumeMesh(const OcTreeData& tree);

// Device-selected active fluid leaves, or all classified leaves for a null selection.
mesh::VolumeMesh extractLeafMesh(const OcTreeData& tree, const std::uint32_t* selected,
                                    std::size_t count);

}  // namespace octree
