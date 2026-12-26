#include "Rigid.cuh"
#include "MotionSizing.cuh"
#include "FixedMotion3D.hpp"
#include "DeviceMesh3D.hpp"
#include "OctreeNeighbors.cuh"
#include "Refit.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace octree {
namespace {
using mesh::Vec3d;
constexpr unsigned threads = 128;
unsigned blocks(std::size_t n) { return (n+threads-1)/threads; }

using namespace rigid;

__global__ void indexFaces(OcTreeDeviceView tree, unsigned* cache) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned u[3];
    morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const auto h = cellUnits(tree.grid, tree.levels[i]);
    for (int f = 0; f < 6; ++f) {
        unsigned j = i;
        faceNeighbor(tree.grid, tree.codes, tree.count, u, h, f/2, f%2, j);
        cache[std::size_t(f)*tree.count+i] = j;
    }
}

__global__ void updateCuts(OcTreeDeviceView tree, surface::LbvhView bvh, unsigned seed,
                           std::uint8_t* flags, unsigned* invalid) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto box = cellBox(tree.grid, tree.codes[i], tree.levels[i]);
    const bool cut = surface::boxIntersectsSurface(bvh, box);
    flags[i] = cut ? LeafSurface : LeafNone;
    if (cut && i == seed) atomicOr(invalid, 2u);
}

__global__ void zones(unsigned n, const unsigned* labels, const std::uint8_t* flags,
                      unsigned seed, std::uint8_t* result) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) result[i] = flags[i] ? mesh::CUT_ZONE :
        (labels[i] == labels[seed] ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
}
} // namespace

void transform(mesh::Geometry& geometry, const Pose3D& pose) {
    const auto move = rotation(pose);
    for (auto& p : geometry.positions) p = move(p);
}

Domain motionEnvelope(const mesh::Geometry& wall, const std::vector<Pose3D>& poses) {
    if (poses.empty() || wall.positions.empty()) throw std::invalid_argument("empty motion or wall");
    Domain box;
    box.min = box.max = rotation(poses.front())(wall.positions.front());
    for (const auto& pose : poses) {
        const auto move = rotation(pose);
        for (const auto& p : wall.positions) {
            const auto q = move(p);
            if (!finite(q)) throw std::invalid_argument("non-finite posed vertex");
            box.min = {std::min(box.min.x,q.x),std::min(box.min.y,q.y),std::min(box.min.z,q.z)};
            box.max = {std::max(box.max.x,q.x),std::max(box.max.y,q.y),std::max(box.max.z,q.z)};
        }
    }
    return box;
}

refine::RefineRegion motionRegion(const MotionGrid3D& cfg, const GridGeometry& grid) {
    const auto& [a,b] = cfg.envelope;
    const auto& [lo,hi] = cfg.domain;
    if (!finite(a) || !finite(b) || a.x > b.x || a.y > b.y || a.z > b.z ||
        a.x <= lo.x || a.y <= lo.y || a.z <= lo.z || b.x >= hi.x || b.y >= hi.y || b.z >= hi.z ||
        !cfg.level || cfg.level > grid.unitLevel) {
        throw std::invalid_argument("invalid level or motion envelope outside domain");
    }
    // Include the closed CUT cells and a guard layer for edge balance.
    const double pad = std::ldexp(double(cfg.layers)+1, 1-int(cfg.level));
    const Vec3d h{pad*grid.rootSize[0], pad*grid.rootSize[1], pad*grid.rootSize[2]};
    return refine::RefineRegion::box({{a.x-h.x,a.y-h.y,a.z-h.z},{b.x+h.x,b.y+h.y,b.z+h.z}},
                                      cfg.level, refine::RefineMode::Volume);
}

IbmMotion3D::IbmMotion3D(const MotionGrid3D& cfg, const mesh::Geometry& wall, bool adaptive)
    : IbmMotion3D(cfg, std::span<const mesh::Geometry>(&wall,1), adaptive) {}

IbmMotion3D::IbmMotion3D(const MotionGrid3D& cfg, std::span<const mesh::Geometry> bodies, bool adaptive)
    : config_(cfg), adaptive_(adaptive), tree_(cfg.domain, cfg.root), bodies_(bodies.size()) {
    const auto region = motionRegion(cfg, tree_.grid());
    if (!bodies_ || !finite(cfg.seed)) throw std::invalid_argument("missing wall or invalid seed");
    mesh::Geometry merged;
    std::vector<unsigned> owners;
    for (unsigned i=0; i<bodies_; ++i) {
        const auto& wall = bodies[i];
        if (wall.triangles.empty()) throw std::invalid_argument("empty IBM body");
        if (bodies_ == 1) break;
        if (wall.positions.size() > UINT32_MAX-merged.positions.size()) throw std::length_error("too many wall points");
        const unsigned base = merged.positions.size();
        merged.positions.insert(merged.positions.end(),wall.positions.begin(),wall.positions.end());
        for (auto [a,b,c] : wall.triangles) {
            if (std::max({a,b,c}) >= wall.positions.size()) throw std::invalid_argument("invalid wall index");
            merged.triangles.push_back({a+base,b+base,c+base});
        }
        owners.resize(merged.triangles.size(),i);
    }
    owners_.upload(owners);
    reference_.build(bodies_ == 1 ? bodies.front() : merged, {}, false, owners);
    // Region-only refinement starts from the unmarked base grid. The
    // reference pose need not itself be one of the requested frames.
    if (!adaptive_) refine::applyRefineRegions(tree_,reference_,fixedRegions(cfg,tree_.grid(),region));
    seed_ = tree_.locateSeed(cfg.seed);
    const auto n = tree_.leafCount();
    neighbors_.resizeDiscard(6*n);
    indexFaces<<<blocks(n),threads>>>(tree_.deviceView(), neighbors_.data());
    gpu::check(cudaGetLastError(), "cache fixed IBM neighbors");
    nextFlags_.resizeDiscard(n);
    tree_.zones_.resizeDiscard(n);
    invalid_.resizeDiscard(1);
    const auto count = reference_.triangleCount();
    posed_.resizeDiscard(count);
    boxes_.resizeDiscard(reference_.nodeCount());
    parents_.resizeDiscard(reference_.nodeCount());
    parents_.fillBytes(0xff);
    arrivals_.resizeDiscard(count-1);
    indexParents<<<blocks(count),threads>>>(reference_.view(), parents_.data());
    gpu::check(cudaGetLastError(), "cache surface hierarchy parents");
}

OcTreeDeviceView IbmMotion3D::updateDevice(const Pose3D& pose) {
    return updateBodies({&pose,1});
}

OcTreeDeviceView IbmMotion3D::updateBodies(std::span<const Pose3D> poses) {
    const auto move = prepare(poses,bodies_,motions_);
    currentField_ = {};
    const auto n = tree_.leafCount();
    auto bvh = reference_.view();
    invalid_.fillBytes(0);
    moveWall<<<blocks(bvh.triangleCount),threads>>>(bvh, move, config_.envelope, posed_.data(), invalid_.data(),
        poses.size()>1 ? motions_.data() : nullptr,owners_.data(),reference_.sortedTriangleIds().data());
    gpu::check(cudaGetLastError(), "move IBM wall");
    bvh.triangles = posed_.data();
    bvh.boxes = boxes_.data();
    surface::refitTriangles(bvh, parents_.data(), arrivals_.data(), boxes_.data());
    if (adaptive_) {
        if (invalid_.download().front()) throw std::invalid_argument("wall left adaptive motion envelope");
        if (config_.sizing) {
            currentField_ = movingField(config_,tree_.grid(),reference_.view(),bvh,poses.size()==1,commonField_,field_);
            layout_.fitField(tree_,currentField_,config_.level,config_.layers);
        } else layout_.update(tree_,bvh,config_.level,config_.layers);
        const auto count = tree_.leafCount();
        seed_ = tree_.locateSeed(config_.seed);
        std::uint8_t flag;
        gpu::check(cudaMemcpy(&flag,tree_.deviceFlags()+seed_,1,cudaMemcpyDeviceToHost),"adaptive seed");
        if (flag & LeafSurface) throw std::invalid_argument("moving wall cut the IBM seed cell");
        neighbors_.resizeDiscard(6*count);
        tree_.zones_.resizeDiscard(count);
        indexFaces<<<blocks(count),threads>>>(tree_.deviceView(), neighbors_.data());
        gpu::check(cudaGetLastError(), "adaptive IBM neighbors");
        const auto labels = tree_.labelComponents(tree_.deviceFlags(), neighbors_.data());
        zones<<<blocks(count),threads>>>(count,labels,tree_.deviceFlags(),seed_,tree_.zones_.data());
        gpu::check(cudaGetLastError(), "adaptive IBM zones");
        tree_.zonesValid_ = true;
        return tree_.deviceView();
    }
    updateCuts<<<blocks(n),threads>>>(tree_.deviceView(), bvh, seed_, nextFlags_.data(), invalid_.data());
    gpu::check(cudaGetLastError(), "update IBM CUT flags");
    const auto invalid = invalid_.download().front();
    if (invalid & 1) throw std::invalid_argument("wall left fixed motion envelope");
    if (invalid & 2) throw std::invalid_argument("moving wall cut the IBM seed cell");
    if (config_.sizing) currentField_ = movingField(config_,tree_.grid(),reference_.view(),bvh,
                                                   poses.size()==1,commonField_,field_);
    // A small wall displacement may close a passage far from the seed.
    const auto labels = tree_.labelComponents(nextFlags_.data(), neighbors_.data());
    zones<<<blocks(n),threads>>>(n, labels, nextFlags_.data(), seed_, tree_.zones_.data());
    gpu::check(cudaGetLastError(), "update IBM zones");
    tree_.flags_.swap(nextFlags_);
    tree_.zonesValid_ = true;
    return tree_.deviceView();
}

feature::SizeFieldView IbmMotion3D::sizeField() const {
    tree();
    if (!currentField_.bvh.triangleCount) throw std::logic_error("no size field for this frame");
    return currentField_;
}

mesh3d::DeviceMesh3D IbmMotion3D::deviceMesh() const {
    mesh3d::DeviceMesh3D mesh;
    mesh.view.tree = deviceView();
    mesh.view.backgroundCount = mesh.view.tree.count;
    mesh.neighbors = neighbors_.data();
    mesh.sizing = currentField_;
    return mesh;
}

const OcTreeData& IbmMotion3D::tree() const {
    if (!tree_.hasZones()) throw std::logic_error("call updateDevice before reading a 3D frame");
    return tree_;
}

} // namespace octree
