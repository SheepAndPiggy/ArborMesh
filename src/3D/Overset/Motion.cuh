// Included by Background.cu to share the exact wall/Top partition kernels.
namespace overset {
namespace {
struct RefitStorage {
    DeviceArray<surface::BoxF> boxes;
    DeviceArray<int> parents, arrivals;
    void init(LbvhView view) {
        const auto n = view.triangleCount;
        boxes.resizeDiscard(2ull*n-1);
        parents.resizeDiscard(boxes.size());
        parents.fillBytes(0xff);
        arrivals.resizeDiscard(n-1);
        octree::rigid::indexParents<<<gridSize(n),threads>>>(view,parents.data());
        gpu::check(cudaGetLastError(),"index moving hierarchy");
    }
};

__global__ void movePoints(const mesh::Vec3d* reference, unsigned count, octree::rigid::Rigid common,
                           mesh::Vec3d* points, octree::Domain domain, unsigned* invalid,
                           const octree::rigid::Rigid* poses, const unsigned* owners) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto p = (poses ? poses[owners[i]] : common)(reference[i]);
    if (!(p.x > domain.min.x && p.y > domain.min.y && p.z > domain.min.z &&
          p.x < domain.max.x && p.y < domain.max.y && p.z < domain.max.z)) atomicOr(invalid,1u);
    points[i] = p;
}

__global__ void volumeBoxes(const coverage::Cell* source, const mesh::Vec3d* points,
                            const uint2* blocks, unsigned count, coverage::Cell* cells,
                            DeviceNearCell* near, BoxD* bounds) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    auto cell = source[i];
    if (cell.kind == coverage::Cuboid) cell.kind = coverage::Hex;
    cells[i] = cell;
    const int nodes = blocks[i].y;
    near[i] = {points,cells[i].index,nodes,blocks[i].x};
    BoxD box;
    for (int k = 0; k < nodes; ++k) {
        const auto p = points[cell.index[k]];
        const double xyz[] = {p.x,p.y,p.z};
        for (int a = 0; a < 3; ++a) {
            box.lo[a] = k ? fmin(box.lo[a],xyz[a]) : xyz[a];
            box.hi[a] = k ? fmax(box.hi[a],xyz[a]) : xyz[a];
        }
    }
    bounds[i] = box;
}
} // namespace

struct Motion3D::State {
    octree::MotionGrid3D grid;
    std::vector<Block> blocks;
    bool adaptive, ready = false;
    octree::OcTreeData tree;
    octree::AdaptiveLayout3D layout;
    surface::SurfaceData interfaces;
    DeviceArray<Tag> tags;
    DeviceArray<surface::TriangleD> posed;
    DeviceArray<unsigned> invalid;
    DeviceArray<uint2> blockIds;
    RefitStorage walls, volume;
    std::unique_ptr<surface::BoxTree> index;
    std::unique_ptr<coverage::Data> reference;
    DeviceArray<coverage::Cell> cells;
    DeviceArray<mesh::Vec3d> points;
    DeviceArray<DeviceNearCell> near;
    DeviceArray<BoxD> bounds;
    Partition partition;
    std::shared_ptr<DonorCache> cache;
    MotionView view;
    std::vector<octree::Pose3D> poses;
    DeviceArray<octree::rigid::Rigid> motions;
    DeviceArray<unsigned> triangleOwners, pointOwners;

    State(const octree::MotionGrid3D& cfg, std::vector<Block> input, bool local)
        : grid(cfg), blocks(std::move(input)), adaptive(local) {
        if (blocks.empty()) throw std::invalid_argument("missing moving blocks");
        tree.buildOversetGrid(cfg.domain,cfg.root);
        const auto region = octree::motionRegion(cfg,tree.grid());
        const auto& root = tree.grid().rootSize;
        const double tol = std::ldexp(std::min({root[0],root[1],root[2]}),1-int(cfg.level))*.01;
        mesh::Geometry all;
        std::vector<Tag> host;
        std::vector<BoxD> boxes;
        std::vector<uint2> ids;
        std::vector<unsigned> triangles, vertices;
        for (unsigned b = 0; b < blocks.size(); ++b) {
            const auto& v = blocks[b].volume;
            for (const auto type : v.types) {
                if (type != 12 && type != 10)
                    throw std::invalid_argument("moving OverSet requires linear HEX8 or TET4");
                ids.push_back({b,type == 10 ? 4u : 8u});
            }
            appendSurface(all,host,blocks[b].wall,b+1,false);
            appendSurface(all,host,blocks[b].top,b+1,true,tol);
            if (blocks.size()>1) {
                triangles.resize(host.size(),b);
                vertices.insert(vertices.end(),v.points.size(),b);
            }
            appendVolume(boxes,v);
        }
        interfaces.build(all,{},false);
        if (!adaptive) refine::applyRefineRegions(tree,interfaces,{region});
        posed.resizeDiscard(interfaces.triangleCount());
        tags.upload(host);
        walls.init(interfaces.view());
        index = std::make_unique<surface::BoxTree>(boxes);
        volume.init(index->view());
        reference = std::make_unique<coverage::Data>(blocks);
        points.resizeDiscard(reference->points.size());
        cells.resizeDiscard(boxes.size());
        near.resizeDiscard(boxes.size());
        bounds.resizeDiscard(boxes.size());
        blockIds.upload(ids);
        triangleOwners.upload(triangles);
        pointOwners.upload(vertices);
        invalid.resizeDiscard(1);
    }

    MotionView update(std::span<const octree::Pose3D> next, bool connect) {
        const auto move = octree::rigid::prepare(next,blocks.size(),motions);
        const auto transforms = next.size()>1 ? motions.data() : nullptr;
        const bool consecutive = ready && view.links;
        ready = false;
        invalid.fillBytes(0);
        auto bvh = interfaces.view();
        octree::rigid::moveWall<<<gridSize(posed.size()),threads>>>(
            bvh,move,grid.envelope,posed.data(),invalid.data(),transforms,triangleOwners.data(),
            interfaces.sortedTriangleIds().data());
        gpu::check(cudaGetLastError(),"move OverSet interfaces");
        movePoints<<<gridSize(points.size()),threads>>>(reference->points.data(),points.size(),move,
            points.data(),grid.domain,invalid.data(),transforms,pointOwners.data());
        gpu::check(cudaGetLastError(),"move near-wall points");
        if (invalid.download().front()) throw std::invalid_argument("OverSet motion outside envelope or domain");
        bvh.triangles = posed.data();
        bvh.boxes = walls.boxes.data();
        surface::refitTriangles(bvh,walls.parents.data(),walls.arrivals.data(),walls.boxes.data());
        volumeBoxes<<<gridSize(cells.size()),threads>>>(reference->cells.data(),points.data(),blockIds.data(),
            cells.size(),cells.data(),near.data(),bounds.data());
        gpu::check(cudaGetLastError(),"update near-wall boxes");
        coverage::validate<<<gridSize(cells.size()),threads>>>(cells.data(),points.data(),cells.size());
        gpu::check(cudaGetLastError(),"check moving coverage");
        surface::refitBoxes(*index,bounds.data(),volume.parents.data(),volume.arrivals.data(),volume.boxes.data());
        auto volumes = index->view();
        volumes.boxes = volume.boxes.data();
        if (adaptive) layout.update(tree,bvh,grid.level,grid.layers);
        Timings times;
        partition.compute(tree,{bvh,interfaces.sortedTriangleIds().data(),tags.data()},blocks.size(),
                          {grid.seed},{volumes,index->sortedIds(),bounds.data()},
                          {cells.data(),points.data()},times,!adaptive);
        if (partition.active.size()+cells.size() >= UINT32_MAX)
            throw std::length_error("moving OverSet exceeds cell index limit");
        view = {tree.deviceView(),partition.active.data(),partition.selected.data(),
                unsigned(partition.active.size()),near.data(),unsigned(near.size())};
        if (connect) {
            if (!cache) cache = makeDonorCache(blocks,view);
            connectFrame(*cache,view,partition.neighbors.data(),volumes,index->sortedIds(),
                         consecutive ? layout.previousStarts() : nullptr);
        }
        poses.assign(next.begin(),next.end());
        ready = true;
        return view;
    }
};

Motion3D::Motion3D(const octree::MotionGrid3D& grid, std::vector<Block> blocks, bool adaptive)
    : state_(std::make_unique<State>(grid,std::move(blocks),adaptive)) {}
Motion3D::~Motion3D() = default;
MotionView Motion3D::updateDevice(const octree::Pose3D& pose, bool connect) {
    return state_->update({&pose,1},connect);
}
MotionView Motion3D::updateBodies(std::span<const octree::Pose3D> poses, bool connect) {
    return state_->update(poses,connect);
}
MotionView Motion3D::deviceView() const {
    if (!state_->ready) throw std::logic_error("no completed OverSet frame");
    return state_->view;
}
const octree::OcTreeData& Motion3D::tree() const {
    deviceView();
    return state_->tree;
}
Background Motion3D::downloadBackground() const {
    return state_->partition.download(tree(),false);
}
std::vector<Block> Motion3D::downloadBlocks() const {
    deviceView();
    auto result = state_->blocks;
    for (std::size_t i=0; i<result.size(); ++i) {
        auto& block = result[i];
        const auto& pose = state_->poses[state_->poses.size()==1 ? 0 : i];
        const auto move = octree::rigid::rotation(pose);
        for (auto* surface : {&block.wall,&block.top}) {
            octree::transform(surface->geometry,pose);
            surface->attributes.corner_normals.clear();
        }
        for (auto& p : block.volume.points) p = move(p);
    }
    return result;
}
std::vector<Connection> Motion3D::downloadConnections() const {
    const auto frame = deviceView();
    if (!frame.links) throw std::logic_error("request donors when updating the frame");
    std::vector<Connection> result(frame.linkCount);
    gpu::check(cudaMemcpy(result.data(),frame.links,result.size()*sizeof(Connection),cudaMemcpyDeviceToHost),
               "download requested OverSet connections");
    return result;
}
} // namespace overset
