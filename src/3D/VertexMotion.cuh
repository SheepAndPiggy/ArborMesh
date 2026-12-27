#pragma once

#include "FixedMotion3D.hpp"

namespace octree {

struct VertexView {
    const mesh::Vec3d* points = nullptr;
    const mesh::Triangle* triangles = nullptr;
    // Original joint wall/Top triangle index -> wall triangle, or
    // UINT32_MAX for an unchanged Top (including its bilinear subfaces).
    const unsigned* wall = nullptr;
};

class VertexMotion {
public:
    struct Summary {
        surface::BoxD box;
        unsigned invalid, changed;
    };
    void addBody(const mesh::Geometry& wall, const mesh::Geometry* top = nullptr);
    // A single device array can be consumed by the producer's next kernel
    // without staging when bounds and previous coordinates aren't needed.
    const mesh::Vec3d* load(std::span<const VertexFrame3D> frames,bool compare,bool allowDirect=false);
    void accept() { previousValid_ = true; }
    void invalidate() { previousValid_ = false; }
    unsigned vertexCount() const { return offsets_.back(); }
    const mesh::Triangle* connectivity() {
        if (triangles_.empty()) triangles_.upload(topology_);
        return triangles_.data();
    }
    VertexView view(const unsigned* map = nullptr) const {
        return {points_.data(),triangles_.data(),map};
    }
    std::vector<mesh::Vec3d> download() const { return points_.download(); }
    std::vector<Pose3D> poses;
    std::vector<surface::BoxD> bounds;
    std::vector<unsigned> changed;
private:
    bool previousValid_ = false;
    std::vector<unsigned> offsets_{0};
    std::vector<mesh::Triangle> topology_;
    std::vector<surface::BoxD> topBounds_;
    gpu::DeviceArray<mesh::Triangle> triangles_;
    gpu::DeviceArray<mesh::Vec3d> points_, last_;
    gpu::DeviceArray<unsigned> starts_;
    gpu::DeviceArray<Summary> summary_;
};
} // namespace octree
