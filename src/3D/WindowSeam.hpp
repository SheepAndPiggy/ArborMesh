#pragma once
#include "PartitionOps.hpp"
#include "WindowIbm3D.hpp"

namespace octree::partition {

using WindowRows=std::vector<std::array<std::vector<WindowFace3D>,2>>;

// A fixed exterior is labeled from its real seeds, with the window
// removed. Reopen only the paths certified by its actual uncut faces.
struct WindowSeam {
    std::vector<Range> outside;
    std::vector<Border> frozen;
    WindowRows rows;
    std::vector<unsigned> current,pending; // open, initially unseeded exterior components
    void connect(const GridGeometry& grid,std::span<const Range> inside,
                 std::span<const Border> edge,std::span<Border> ranks);
    void resolve(std::span<const Border> ranks,std::span<const Stitch> result);
};
} // namespace octree::partition
