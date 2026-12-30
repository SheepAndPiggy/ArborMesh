#include "Rigid.cuh"
#include "MotionSizing.cuh"
#include "MotionLeafMap.cuh"
#include "LocalPartition.cuh"
#include "FixedMotion3D.hpp"
#include "DeviceMesh3D.hpp"
#include "OctreeNeighbors.cuh"
#include "Refit.cuh"
#include "InterfaceCells.cuh"
#include "Refinement3D.hpp"
#include "SurfaceNormals3D.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace octree {
namespace {
using mesh::Vec3d;
constexpr unsigned threads = 128;
unsigned blocks(std::size_t n) { return (n+threads-1)/threads; }

using namespace rigid;

__global__ void validateVertices(const Vec3d* points,unsigned n,unsigned* invalid) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto p=points[i];
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) atomicOr(invalid,4u);
}

// The fixed envelope is fine where the wall can be. Invert the search
// on dense backgrounds. Any oversized range or nonuniform hit causes the
// entire frame to fall back to the ordinary per-leaf test on device.
__global__ void markFixedCuts(OcTreeDeviceView tree, surface::LbvhView bvh, Level level,
                              unsigned limit, unsigned* bits, unsigned* fallback) {
    const unsigned f=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (f>=unsigned(bvh.triangleCount)) return;
    const bool ok=interfaces::visitCells(tree.grid,level,bvh,f,limit,
        [&](MortonCode code,unsigned,unsigned,unsigned) {
            const auto i=findLeaf(tree.codes,tree.count,code);
            if (tree.levels[i]!=level || tree.codes[i]!=code) atomicExch(fallback,1u);
            else atomicOr(bits+i/32,1u<<(i%32));
        });
    if (!ok && !(threadIdx.x&31)) atomicExch(fallback,1u);
}

__global__ void updateCuts(OcTreeDeviceView tree, surface::LbvhView bvh, unsigned seed,
                           std::uint8_t* flags, unsigned* invalid,const unsigned* bits=nullptr) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    if (bits && !*invalid) {
        flags[i]=(bits[i/32]>>(i%32))&1u;
        return;
    }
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

__global__ void patchCuts(OcTreeDeviceView tree, LocalGraph graph, surface::LbvhView bvh,
                          bool fixed, std::uint8_t* barriers) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=graph.count) return;
    if (!i) { barriers[0]=0; return; }
    const auto j=graph.leaves[i];
    barriers[i]=fixed ? surface::boxIntersectsSurface(bvh,cellBox(tree.grid,tree.codes[j],tree.levels[j]))
                      : (tree.flags[j]&LeafSurface);
}

__global__ void patchZones(LocalGraph graph, const unsigned* labels, const std::uint8_t* barriers,
                           std::uint8_t* flags, std::uint8_t* result) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!i || i>=graph.count) return;
    const auto j=graph.leaves[i];
    if (flags) flags[j]=barriers[i];
    result[j]=barriers[i] ? mesh::CUT_ZONE : (labels[i]==labels[0] ? mesh::FLUID_ZONE : mesh::GEOM_ZONE);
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
    // A topology-only IBM surface can end on a periodic plane. Its
    // triangles still live in the primary domain, with no image copies.
    const auto outside=[&](int axis,double x,double y,double lower,double upper) {
        const bool closed=!grid.overset && !cfg.classifyZones && !cfg.sizing && grid.isPeriodic(axis);
        return closed ? x<lower || y>upper : x<=lower || y>=upper;
    };
    if (!finite(a) || !finite(b) || a.x > b.x || a.y > b.y || a.z > b.z ||
        outside(0,a.x,b.x,lo.x,hi.x) || outside(1,a.y,b.y,lo.y,hi.y) || outside(2,a.z,b.z,lo.z,hi.z) ||
        !cfg.level || cfg.level > grid.unitLevel) {
        throw std::invalid_argument("invalid level or motion envelope outside domain");
    }
    // Include the closed CUT cells and a guard layer for edge balance.
    const double pad = std::ldexp(double(cfg.layers)+1, 1-int(cfg.level));
    const auto extent=[&](int k) {
        return pad*(grid.isPeriodic(k) ? std::max(grid.rootSize[k],grid.firstRootSize[k]) : grid.rootSize[k]);
    };
    const Vec3d h{extent(0),extent(1),extent(2)};
    return refine::RefineRegion::box({{a.x-h.x,a.y-h.y,a.z-h.z},{b.x+h.x,b.y+h.y,b.z+h.z}},
                                      cfg.level, refine::RefineMode::Volume);
}

IbmMotion3D::IbmMotion3D(const MotionGrid3D& cfg, const mesh::Geometry& wall, bool adaptive)
    : IbmMotion3D(cfg, std::span<const mesh::Geometry>(&wall,1), adaptive) {}

IbmMotion3D::IbmMotion3D(const MotionGrid3D& cfg, std::span<const mesh::Geometry> bodies, bool adaptive)
    : config_(cfg), adaptive_(adaptive), tree_(cfg.domain, cfg.root, cfg.periodic), bodies_(bodies.size()) {
    const auto region = motionRegion(cfg, tree_.grid());
    if (!bodies_ || (cfg.classifyZones && !finite(cfg.seed)))
        throw std::invalid_argument("missing wall or invalid seed");
    mesh::Geometry merged;
    local_ = std::make_shared<LocalPartition>();
    if (cfg.trackLeafMap) leafMap_=std::make_shared<MotionLeafMap>();
    vertices_=std::make_shared<VertexMotion>();
    if (cfg.sizing) sizing_=std::make_shared<MotionSizing>();
    std::vector<unsigned> owners;
    for (unsigned i=0; i<bodies_; ++i) {
        const auto& wall = bodies[i];
        if (wall.triangles.empty()) throw std::invalid_argument("empty IBM body");
        if (cfg.classifyZones) local_->addBody(wall);
        vertices_->addBody(wall);
        if (sizing_) sizing_->counts.push_back(wall.triangles.size());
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
    seed_ = cfg.classifyZones ? tree_.locateSeed(cfg.seed) : UINT32_MAX;
    if (!adaptive_) LocalPartition::finishSetup(tree_);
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
    vertices_->invalidate();
    return update(poses,nullptr);
}

OcTreeDeviceView IbmMotion3D::updateVertices(std::span<const VertexFrame3D> frames) {
    return submit(frames,nullptr);
}

OcTreeDeviceView IbmMotion3D::updateDevice(const Pose3D& pose,Refinement3D& requests) {
    return updateBodies({&pose,1},requests);
}

OcTreeDeviceView IbmMotion3D::updateBodies(std::span<const Pose3D> poses,Refinement3D& requests) try {
    vertices_->invalidate();
    return update(poses,nullptr,&requests);
} catch (...) {
    // Failure can precede refinement or follow it during zone classification.
    // Neither the old answers nor results for an unpublished grid are usable.
    requests.ready_=false;
    throw;
}

OcTreeDeviceView IbmMotion3D::updateVertices(std::span<const VertexFrame3D> frames,Refinement3D& requests) try {
    return submit(frames,&requests);
} catch (...) {
    requests.ready_=false;
    throw;
}

OcTreeDeviceView IbmMotion3D::submit(std::span<const VertexFrame3D> frames,Refinement3D* requests) {
    const auto* direct=vertices_->load(frames,config_.sizing.has_value(),!config_.classifyZones);
    auto result=update(vertices_->poses,vertices_.get(),requests,direct);
    if (!direct) vertices_->accept();
    return result;
}

surface::TriangleView3D IbmMotion3D::poseBodies(std::span<const Pose3D> poses,bool normals) {
    vertices_->invalidate();
    stage(poses,nullptr);
    return surfaceView(normals);
}

surface::TriangleView3D IbmMotion3D::poseVertices(std::span<const VertexFrame3D> frames,bool normals) {
    // An unmeshed pose must not become the intrinsic size-field cache key.
    const auto* direct=vertices_->load(frames,false,true);
    stage(vertices_->poses,vertices_.get(),direct);
    return surfaceView(normals);
}

surface::LbvhView IbmMotion3D::stage(std::span<const Pose3D> poses,VertexMotion* vertices,
                                   const Vec3d* direct) {
    const auto move = prepare(poses,bodies_,motions_);
    // Preserve the last valid grid on early rigid pose rejection. A
    // vertex update starts overwriting the posed wall from here on.
    surfaceReady_=false;
    if (vertices) {
        frameReady_=false;
        tree_.zonesValid_=false;
    }
    currentField_ = {};
    auto bvh = reference_.view();
    invalid_.fillBytes(0);
    auto input=vertices ? vertices->view() : VertexView{};
    if (direct) {
        input.points=direct;
        validateVertices<<<blocks(vertices->vertexCount()),threads>>>(direct,vertices->vertexCount(),
                                                                     invalid_.data());
        gpu::check(cudaGetLastError(),"validate borrowed device vertices");
    }
    moveWall<<<blocks(bvh.triangleCount),threads>>>(bvh, move, config_.envelope, posed_.data(), invalid_.data(),
        poses.size()>1 ? motions_.data() : nullptr,owners_.data(),reference_.sortedTriangleIds().data(),
        input);
    gpu::check(cudaGetLastError(), "move IBM wall");
    bvh.triangles = posed_.data();
    bvh.boxes = boxes_.data();
    surface::refitTriangles(bvh, parents_.data(), arrivals_.data(), boxes_.data());
    const auto invalid=invalid_.download().front();
    if (invalid&4) throw std::invalid_argument("non-finite moving vertex");
    if (invalid&1) throw std::invalid_argument("wall left motion envelope");
    if (invalid&2) throw std::invalid_argument("degenerate deformed IBM triangle");
    frameReady_=false;
    tree_.zonesValid_=false;
    surfaceReady_=true;
    ++geometryRevision_;
    return bvh;
}

OcTreeDeviceView IbmMotion3D::update(std::span<const Pose3D> poses,VertexMotion* vertices,
                                    Refinement3D* requests,const Vec3d* direct) {
    const auto bvh=stage(poses,vertices,direct);
    const auto wall=requests && !requests->bands_.empty() ? surfaceView(requests->signedBands_)
                                                         : surface::TriangleView3D{bvh};
    if (sizing_) currentField_=sizing_->update(config_,tree_.grid(),reference_,bvh,owners_.data(),
                                              poses,parents_.data(),arrivals_.data(),
                                              vertices ? std::span<const unsigned>(vertices->changed)
                                                       : std::span<const unsigned>{});
    if (leafMap_) leafMap_->begin(layout_,tree_.deviceView(),adaptive_ && (sizing_ || config_.layers>2 ||
        (requests && requests->needsSecondPass(config_.layers))));
    if (adaptive_) {
        neighborsValid_=false;
        if (config_.sizing) {
            layout_.fitField(tree_,currentField_,config_.level,config_.layers);
            if (requests) requests->refine(tree_,config_.level,wall,config_.layers,&currentField_);
        } else if (requests) {
            layout_.update(tree_,wall,config_.level,config_.layers,*requests);
        } else layout_.update(tree_,bvh,config_.level,config_.layers);
    } else if (requests) requests->assess(tree_.deviceView(),config_.level,wall);
    if (!config_.classifyZones) {
        if (!adaptive_) {
            const auto limit=interfaces::workLimit(tree_.leafCount(),bvh.triangleCount);
            if (limit) {
                cutBits_.resizeDiscard((tree_.leafCount()+31)/32);
                cutBits_.fillBytes(0);
                markFixedCuts<<<blocks(32ull*bvh.triangleCount),threads>>>(
                    tree_.deviceView(),bvh,config_.level,limit,cutBits_.data(),invalid_.data());
                gpu::check(cudaGetLastError(),"mark fixed IBM cells");
            }
            updateCuts<<<blocks(tree_.leafCount()),threads>>>(tree_.deviceView(),bvh,seed_,
                tree_.deviceFlags(),invalid_.data(),limit ? cutBits_.data() : nullptr);
            gpu::check(cudaGetLastError(),"update fixed IBM surface flags");
        }
        if (leafMap_) leafMap_->publish(tree_,adaptive_,layout_);
        frameReady_=true;
        return tree_.deviceView();
    }
    const auto graph=local_->build(tree_,config_,poses,!adaptive_,
        vertices ? std::span<const surface::BoxD>(vertices->bounds) : std::span<const surface::BoxD>{});
    const auto n=tree_.leafCount();
    tree_.zones_.resizeDiscard(n);
    if (graph.count) {
        nextFlags_.resizeDiscard(graph.count);
        patchCuts<<<blocks(graph.count),threads>>>(tree_.deviceView(),graph,bvh,!adaptive_,nextFlags_.data());
        gpu::check(cudaGetLastError(),"test local IBM barriers");
        const auto* labels=local_->label(tree_,nextFlags_.data());
        if (!adaptive_) tree_.flags_.fillBytes(0);
        tree_.zones_.fillBytes(mesh::FLUID_ZONE);
        patchZones<<<blocks(graph.count),threads>>>(graph,labels,nextFlags_.data(),
            adaptive_ ? nullptr : tree_.deviceFlags(),tree_.zones_.data());
        gpu::check(cudaGetLastError(),"scatter local IBM zones");
    } else {
        if (adaptive_) {
            seed_=tree_.locateSeed(config_.seed);
            std::uint8_t flag;
            gpu::check(cudaMemcpy(&flag,tree_.deviceFlags()+seed_,1,cudaMemcpyDeviceToHost),"adaptive seed");
            if (flag & LeafSurface) throw std::invalid_argument("moving wall cut the IBM seed cell");
        } else {
            nextFlags_.resizeDiscard(n);
            updateCuts<<<blocks(n),threads>>>(tree_.deviceView(),bvh,seed_,nextFlags_.data(),invalid_.data());
            gpu::check(cudaGetLastError(),"update IBM CUT flags");
            if (invalid_.download().front()) throw std::invalid_argument("moving wall cut the IBM seed cell");
            tree_.flags_.swap(nextFlags_);
        }
        if (!neighborsValid_) {
            LocalPartition::indexFaces(tree_.deviceView(),neighbors_);
            neighborsValid_=true;
        }
        const auto labels=tree_.labelComponents(tree_.deviceFlags(),neighbors_.data());
        zones<<<blocks(n),threads>>>(n,labels,tree_.deviceFlags(),seed_,tree_.zones_.data());
        gpu::check(cudaGetLastError(),"update IBM zones");
    }
    tree_.zonesValid_ = true;
    if (leafMap_) leafMap_->publish(tree_,adaptive_,layout_);
    frameReady_=true;
    return tree_.deviceView();
}

mesh3d::LeafMapView3D IbmMotion3D::leafMap() const {
    tree();
    if (!leafMap_) throw std::logic_error("enable trackLeafMap before querying a transition");
    return leafMap_->view();
}

surface::TriangleView3D IbmMotion3D::surfaceView() const {
    if (!surfaceReady_) throw std::logic_error("no valid posed IBM surface");
    auto bvh=reference_.view();
    bvh.triangles=posed_.data();
    bvh.boxes=boxes_.data();
    return {bvh,reference_.sortedTriangleIds().data(),owners_.data(),parents_.data(),geometryRevision_,
            vertices_->connectivity(),vertices_->vertexCount(),unsigned(bodies_)};
}

surface::TriangleView3D IbmMotion3D::surfaceView(bool normals) const {
    auto frame=surfaceView();
    if (!normals) return frame;
    if (!normals_) normals_=std::make_shared<surface::NormalCache3D>();
    return normals_->orient(frame);
}

feature::SizeFieldView IbmMotion3D::sizeField() const {
    tree();
    if (!currentField_.bvh.triangleCount) throw std::logic_error("no size field for this frame");
    return currentField_;
}

ContactStats IbmMotion3D::contactStats() const {
    sizeField();
    return sizing_->stats();
}

mesh3d::DeviceMesh3D IbmMotion3D::deviceMesh() const {
    mesh3d::DeviceMesh3D mesh;
    mesh.view.tree = deviceView();
    if (!neighborsValid_) {
        LocalPartition::indexFaces(tree_.deviceView(),neighbors_);
        neighborsValid_=true;
    }
    mesh.view.backgroundCount = mesh.view.tree.count;
    mesh.neighbors = neighbors_.data();
    mesh.sizing = currentField_;
    return mesh;
}

std::size_t IbmMotion3D::partitionLeafCount() const {
    const auto& active=tree();
    if (!config_.classifyZones) return 0;
    return local_->graph.count ? local_->graph.count-1 : active.leafCount();
}

const OcTreeData& IbmMotion3D::tree() const {
    if (!frameReady_) throw std::logic_error("call updateDevice before reading a 3D frame");
    return tree_;
}

} // namespace octree
