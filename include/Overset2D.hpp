#pragma once
#include "Mesh2D.hpp"

namespace mesh2d {
// Rings run from the wall to the explicitly supplied Top, in matching order.
struct OversetInput {
    Geometry wall, top;
    std::vector<Geometry> blocks;
    explicit OversetInput(const std::vector<std::string>& paths);
};

struct Transfer {
    unsigned receiver, edge, donor;
    double begin, end;
    std::array<double,4> weights;
};

struct OversetMesh {
    Mesh mesh;
    std::vector<Transfer> links;
    void writeLinks(const std::string& path) const;
};

// The tree must be refined and classified against input.top.
OversetMesh assembleOverset(const OversetInput& input, const quadtree::QuadTreeData& tree);
}
