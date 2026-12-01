#pragma once
#include "QuadTreeData.hpp"
#include <array>
namespace mesh2d {
struct Mesh {
    std::vector<Vec2> points;
    std::vector<std::array<std::uint32_t, 4>> quads;
    std::vector<std::uint8_t> levels, zones, boundaryMask;
    std::vector<double> pointDistance;
    void writeVtu(const std::string& path) const;
    void writeTecplot(const std::string& path) const;
};
Mesh makeMesh(const quadtree::QuadTreeData& tree);
void computeWallDistance(const SurfaceData& surface, Mesh& mesh);
} // namespace mesh2d
