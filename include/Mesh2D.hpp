#pragma once
#include "QuadTreeData.hpp"
#include <array>
namespace mesh2d {
struct Mesh {
    std::vector<Vec2> points;
    std::vector<std::array<std::uint32_t, 4>> quads;
    std::vector<std::uint8_t> levels, zones, boundaryMask;
    std::vector<double> pointDistance;
    std::vector<std::uint8_t> oversetState, blockId;
    std::vector<double> targetSize;
    void writeVtu(const std::string& path) const;
    void writeTecplot(const std::string& path) const;
    void writePeriodic(const std::string& path,quadtree::PeriodicAxes axes) const;
};
Mesh makeMesh(const quadtree::QuadTreeData& tree);
Mesh makeMesh(const quadtree::GridGeometry& grid, const quadtree::HostData& leaves);
void computeWallDistance(const SurfaceData& surface, Mesh& mesh);
} // namespace mesh2d
