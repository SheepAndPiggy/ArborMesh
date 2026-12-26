#include "FixedMotion3D.hpp"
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

bool finite(Vec3d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

struct Rigid {
    Vec3d pivot, translation;
    double r[3][3];

    __host__ __device__ double row(int j, double x, double y, double z) const {
        return fma(r[j][0],x,fma(r[j][1],y,fma(r[j][2],z,0.0)));
    }

    __host__ __device__ Vec3d operator()(Vec3d p) const {
        const double x = p.x-pivot.x, y = p.y-pivot.y, z = p.z-pivot.z;
        return {pivot.x + row(0,x,y,z) + translation.x,
                pivot.y + row(1,x,y,z) + translation.y,
                pivot.z + row(2,x,y,z) + translation.z};
    }
};

Rigid rotation(const Pose3D& p) {
    const double length = std::hypot(p.axis.x,p.axis.y,p.axis.z);
    if (!(length > 0) || !std::isfinite(length) || !finite(p.pivot) ||
        !finite(p.translation) || !std::isfinite(p.radians)) {
        throw std::invalid_argument("invalid 3D rigid pose or rotation axis");
    }
    const double x = p.axis.x/length, y = p.axis.y/length, z = p.axis.z/length;
    const double c = std::cos(p.radians), s = std::sin(p.radians), t = 1-c;
    // Avoid cancellation around a distant pivot on translation-only frames.
    return {p.radians == 0 ? Vec3d{} : p.pivot, p.translation, {
        {c+t*x*x, t*x*y-s*z, t*x*z+s*y},
        {t*y*x+s*z, c+t*y*y, t*y*z-s*x},
        {t*z*x-s*y, t*z*y+s*x, c+t*z*z}}};
}

__global__ void indexParents(surface::LbvhView bvh, int* parents) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < bvh.triangleCount-1) {
        parents[bvh.left[i]] = i;
        parents[bvh.right[i]] = i;
    }
}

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

__global__ void moveWall(surface::LbvhView reference, Rigid pose, Domain limits,
                         surface::TriangleD* posed, unsigned* invalid) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= reference.triangleCount) return;
    for (int j = 0; j < 3; ++j) {
        const auto v = reference.triangles[i].v[j];
        const auto q = pose({v[0],v[1],v[2]});
        if (!(q.x >= limits.min.x && q.y >= limits.min.y && q.z >= limits.min.z &&
              q.x <= limits.max.x && q.y <= limits.max.y && q.z <= limits.max.z)) {
            atomicOr(invalid, 1u);
        }
        posed[i].v[j][0] = q.x;
        posed[i].v[j][1] = q.y;
        posed[i].v[j][2] = q.z;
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
        !cfg.level || cfg.level > grid.unitLevel || grid.overset) {
        throw std::invalid_argument("invalid level or motion envelope outside IBM domain");
    }
    // Include the closed CUT cells and a guard layer for edge balance.
    const double pad = std::ldexp(double(cfg.layers)+1, 1-int(cfg.level));
    const Vec3d h{pad*grid.rootSize[0], pad*grid.rootSize[1], pad*grid.rootSize[2]};
    return refine::RefineRegion::box({{a.x-h.x,a.y-h.y,a.z-h.z},{b.x+h.x,b.y+h.y,b.z+h.z}},
                                      cfg.level, refine::RefineMode::Volume);
}

IbmMotion3D::IbmMotion3D(const MotionGrid3D& cfg, const mesh::Geometry& wall, bool adaptive)
    : config_(cfg), adaptive_(adaptive), tree_(cfg.domain, cfg.root) {
    const auto region = motionRegion(cfg, tree_.grid());
    if (wall.triangles.empty() || !finite(cfg.seed)) throw std::invalid_argument("missing wall or invalid seed");
    reference_.build(wall, {}, false);
    // Region-only refinement starts from the unmarked base grid. The
    // reference pose need not itself be one of the requested frames.
    if (!adaptive_) refine::applyRefineRegions(tree_, reference_, {region});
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
    const auto move = rotation(pose);
    const auto n = tree_.leafCount();
    auto bvh = reference_.view();
    invalid_.fillBytes(0);
    moveWall<<<blocks(bvh.triangleCount),threads>>>(bvh, move, config_.envelope, posed_.data(), invalid_.data());
    gpu::check(cudaGetLastError(), "move IBM wall");
    bvh.triangles = posed_.data();
    bvh.boxes = boxes_.data();
    surface::refitTriangles(bvh, parents_.data(), arrivals_.data(), boxes_.data());
    if (adaptive_) {
        if (invalid_.download().front()) throw std::invalid_argument("wall left adaptive motion envelope");
        layout_.update(tree_,bvh,config_.level,config_.layers);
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
    // A small wall displacement may close a passage far from the seed.
    const auto labels = tree_.labelComponents(nextFlags_.data(), neighbors_.data());
    zones<<<blocks(n),threads>>>(n, labels, nextFlags_.data(), seed_, tree_.zones_.data());
    gpu::check(cudaGetLastError(), "update IBM zones");
    tree_.flags_.swap(nextFlags_);
    tree_.zonesValid_ = true;
    return tree_.deviceView();
}

const OcTreeData& IbmMotion3D::tree() const {
    if (!tree_.hasZones()) throw std::logic_error("call updateDevice before reading a 3D frame");
    return tree_;
}

} // namespace octree
