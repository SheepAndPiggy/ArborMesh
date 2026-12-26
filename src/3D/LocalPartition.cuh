#pragma once
#include "FixedMotion3D.hpp"

namespace octree {

// Node zero contracts the connected exterior. A fixed patch is a regular
// brick, so its interior edges only need three strides and a boundary mask.
struct LocalGraph {
    unsigned count = 0;
    const unsigned* leaves = nullptr;
    const unsigned* edges = nullptr;
    const unsigned* strides = nullptr;
    bool separated = false;

    __device__ unsigned neighbor(unsigned i, unsigned f) const {
        if (!i) return 0;
        if (!strides) return edges[std::size_t(f)*count+i];
        const auto info = edges[i];
        if (info & (1u<<f)) return 0;
        const unsigned h = strides[3*(info>>6)+f/2];
        return f&1 ? i+h : i-h;
    }
};

class LocalPartition {
public:
    void addBody(const mesh::Geometry& geometry, const mesh::Geometry* top = nullptr);
    // Returns an empty graph when exterior contraction cannot be proven safe.
    LocalGraph build(OcTreeData& tree, const MotionGrid3D& config,
                     std::span<const Pose3D> poses, bool fixed,
                     std::span<const surface::BoxD> current = {});
    const unsigned* label(OcTreeData& tree, const std::uint8_t* barriers) const;
    static void indexFaces(OcTreeDeviceView tree, gpu::DeviceArray<unsigned>& neighbors);
    static void finishSetup(OcTreeData& tree);
    LocalGraph graph{};
private:
    std::vector<surface::BoxD> bounds_;
    gpu::DeviceArray<unsigned> leaves_, edges_, strides_, invalid_;
};
} // namespace octree
