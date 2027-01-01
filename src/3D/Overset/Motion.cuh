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
                           const octree::rigid::Rigid* poses, const unsigned* owners,
                           const extension::Pin* pins, const mesh::Vec3d* displacement,
                           const mesh::Vec3d* wall) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    auto local=reference[i];
    if (pins) {
        const auto j=pins[i].master;
        if (pins[j].wall!=UINT32_MAX) local=wall[pins[j].wall];
        else {
            const auto d=displacement[j];
            local.x+=d.x;
            local.y+=d.y;
            local.z+=d.z;
        }
    }
    const auto p = (poses ? poses[owners[i]] : common)(local);
    if (!(p.x > domain.min.x && p.y > domain.min.y && p.z > domain.min.z &&
          p.x < domain.max.x && p.y < domain.max.y && p.z < domain.max.z)) atomicOr(invalid,1u);
    points[i] = p;
}

__global__ void volumeBoxes(const coverage::Cell* source, const mesh::Vec3d* points,
                            const uint2* blocks, unsigned count, coverage::Cell* cells,
                            DeviceNearCell* near, BoxD* bounds, bool deformed) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    auto cell = source[i];
    if (deformed) cell.kind=blocks[i].y==4 ? coverage::Tet : coverage::Hex;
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
__global__ void resolveGroups(LbvhView tree, Group* groups, unsigned count) {
    const auto i=threadIdx.x;
    if (i<count) groups[i].root=surface::groupRoot(tree,groups[i].first,groups[i].last);
}
} // namespace

struct Motion3D::State {
    octree::MotionGrid3D grid;
    std::vector<Block> blocks;
    bool adaptive, ready = false;
    octree::OcTreeData tree;
    octree::AdaptiveLayout3D layout;
    surface::SurfaceData interfaces;
    surface::SurfaceData physical;
    RefitStorage physicalIndex;
    DeviceArray<surface::TriangleD> physicalPosed;
    DeviceArray<unsigned> physicalOwners;
    octree::MotionSizing sizing;
    feature::SizeFieldView currentField{};
    DeviceArray<Tag> tags;
    DeviceArray<Group> groups;
    DeviceArray<surface::TriangleD> posed;
    DeviceArray<unsigned> invalid;
    DeviceArray<uint2> blockIds;
    RefitStorage walls, volume;
    std::unique_ptr<surface::BoxTree> index;
    std::unique_ptr<coverage::Data> reference;
    DeviceArray<coverage::Cell> cells;
    DeviceArray<mesh::Vec3d> points;
    DeviceArray<DeviceNearCell> near;
    DeviceArray<mesh3d::NearFace> nearFaces;
    DeviceArray<BoxD> bounds;
    Partition partition;
    octree::LocalPartition local;
    bool neighborsValid = false;
    std::shared_ptr<DonorCache> cache;
    std::unique_ptr<octree::MotionLeafMap> transitions;
    MotionView view;
    std::vector<octree::Pose3D> poses;
    DeviceArray<octree::rigid::Rigid> motions;
    DeviceArray<unsigned> triangleOwners, pointOwners;
    std::unique_ptr<extension::Extension> solver;
    octree::VertexMotion vertices;
    std::vector<unsigned> wallStarts;
    DeviceArray<unsigned> wallMap;
    bool deformed = false;

    State(const octree::MotionGrid3D& cfg, std::vector<Block> input, bool localLayout)
        : grid(cfg), blocks(std::move(input)), adaptive(localLayout) {
        if (blocks.empty()) throw std::invalid_argument("missing moving blocks");
        tree.buildOversetGrid(cfg.domain,cfg.root,cfg.periodic);
        if (cfg.trackLeafMap) transitions=std::make_unique<octree::MotionLeafMap>();
        tree.locateSeed(cfg.seed);
        const auto region = octree::motionRegion(cfg,tree.grid());
        const auto& root = tree.grid().rootSize;
        const double tol = std::ldexp(std::min({root[0],root[1],root[2]}),1-int(cfg.level))*.01;
        mesh::Geometry all;
        std::vector<Tag> host;
        std::vector<BoxD> boxes;
        std::vector<uint2> ids;
        std::vector<unsigned> triangles, vertices, cellOwners;
        std::vector<unsigned> roles;
        std::vector<Group> ranges;
        for (unsigned b = 0; b < blocks.size(); ++b) {
            const auto& v = blocks[b].volume;
            for (const auto type : v.types) {
                if (type != 12 && type != 10)
                    throw std::invalid_argument("moving OverSet requires linear HEX8 or TET4");
                ids.push_back({b,type == 10 ? 4u : 8u});
            }
            wallStarts.push_back(all.triangles.size());
            appendSurface(all,host,blocks[b].wall,b+1,false);
            const unsigned middle=host.size();
            appendSurface(all,host,blocks[b].top,b+1,true,tol);
            if (blocks.size()<=16) {
                roles.resize(middle,2*b);
                roles.resize(host.size(),2*b+1);
                ranges.push_back({wallStarts.back(),middle});
                ranges.push_back({middle,unsigned(host.size())});
            }
            local.addBody(blocks[b].wall.geometry,&blocks[b].top.geometry);
            if (blocks.size()>1) {
                triangles.resize(host.size(),b);
                vertices.insert(vertices.end(),v.points.size(),b);
                cellOwners.insert(cellOwners.end(),v.types.size(),b);
            }
            appendVolume(boxes,v);
        }
        interfaces.build(all,{},false,roles.empty() ? triangles : roles);
        if (!ranges.empty()) {
            groups.upload(ranges);
            resolveGroups<<<1,32>>>(interfaces.view(),groups.data(),groups.size());
            gpu::check(cudaGetLastError(),"index wall and Top subtrees");
        }
        if (!adaptive) {
            refine::applyRefineRegions(tree,interfaces,octree::fixedRegions(cfg,tree.grid(),region));
            octree::LocalPartition::finishSetup(tree);
        }
        if (cfg.sizing) {
            // Top is not a physical wall and must not create artificial gaps.
            mesh::Geometry real;
            std::vector<Tag> labels;
            std::vector<unsigned> owners;
            for (unsigned i=0; i<blocks.size(); ++i) {
                appendSurface(real,labels,blocks[i].wall,i+1,false);
                sizing.counts.push_back(blocks[i].wall.geometry.triangles.size());
                owners.resize(real.triangles.size(),i);
            }
            physical.build(real,{},false,owners);
            physicalOwners.upload(owners);
            physicalPosed.resizeDiscard(physical.triangleCount());
            physicalIndex.init(physical.view());
        }
        posed.resizeDiscard(interfaces.triangleCount());
        tags.upload(host);
        walls.init(interfaces.view());
        index = std::make_unique<surface::BoxTree>(boxes,cellOwners);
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

    MotionView warp(std::span<const octree::VertexFrame3D> frames, bool connect) {
        if (!solver) {
            auto system=std::make_unique<extension::Extension>(blocks);
            std::vector<unsigned> map(interfaces.triangleCount(),UINT32_MAX);
            unsigned offset=0;
            for (unsigned i=0;i<blocks.size();++i) {
                const auto& wall=blocks[i].wall.geometry;
                vertices.addBody(wall,&blocks[i].top.geometry);
                for (unsigned t=0;t<wall.triangles.size();++t) map[wallStarts[i]+t]=offset++;
            }
            wallMap.upload(map);
            solver=std::move(system);
        }
        try {
            vertices.load(frames,true);
            const auto result=update(vertices.poses,connect,true);
            vertices.accept();
            return result;
        } catch (...) {
            ready=false;
            throw;
        }
    }

    MotionView update(std::span<const octree::Pose3D> next, bool connect, bool warpFrame=false) {
        const auto move = octree::rigid::prepare(next,blocks.size(),motions);
        const auto transforms = next.size()>1 ? motions.data() : nullptr;
        const bool consecutive = ready && view.links;
        unsigned stationary=0;
        if (consecutive && !deformed && !warpFrame && blocks.size()<=16) {
            const auto same=[](mesh::Vec3d a,mesh::Vec3d b){return a.x==b.x && a.y==b.y && a.z==b.z;};
            for (unsigned b=0;b<blocks.size();++b) {
                const auto& a=poses[poses.size()==1 ? 0:b];
                const auto& p=next[next.size()==1 ? 0:b];
                if (same(a.pivot,p.pivot) && same(a.axis,p.axis) && a.radians==p.radians &&
                    same(a.translation,p.translation)) stationary|=1u<<b;
            }
        }
        ready = false;
        deformed=warpFrame;
        if (!deformed) vertices.invalidate();
        const auto shape=deformed ? vertices.view(wallMap.data()) : octree::VertexView{};
        invalid.fillBytes(0);
        auto bvh = interfaces.view();
        octree::rigid::moveWall<<<gridSize(posed.size()),threads>>>(
            bvh,move,grid.envelope,posed.data(),invalid.data(),transforms,triangleOwners.data(),
            interfaces.sortedTriangleIds().data(),shape);
        gpu::check(cudaGetLastError(),"move OverSet interfaces");
        extension::Solve solution{};
        if (deformed) {
            const unsigned error=invalid.download().front();
            if (error&1) throw std::invalid_argument("deformed OverSet wall outside motion envelope");
            if (error&2) throw std::invalid_argument("degenerate deformed OverSet triangle");
            solution=solver->solve(reference->points.data(),shape.points);
        }
        movePoints<<<gridSize(points.size()),threads>>>(reference->points.data(),points.size(),move,
            points.data(),grid.domain,invalid.data(),transforms,pointOwners.data(),
            deformed ? solver->pins() : nullptr,deformed ? solver->displacement() : nullptr,shape.points);
        gpu::check(cudaGetLastError(),"move near-wall points");
        if (invalid.download().front()) throw std::invalid_argument("OverSet motion outside envelope or domain");
        bvh.triangles = posed.data();
        bvh.boxes = walls.boxes.data();
        surface::refitTriangles(bvh,walls.parents.data(),walls.arrivals.data(),walls.boxes.data());
        volumeBoxes<<<gridSize(cells.size()),threads>>>(reference->cells.data(),points.data(),blockIds.data(),
            cells.size(),cells.data(),near.data(),bounds.data(),deformed);
        gpu::check(cudaGetLastError(),"update near-wall boxes");
        coverage::validate<<<gridSize(cells.size()),threads>>>(cells.data(),points.data(),cells.size());
        gpu::check(cudaGetLastError(),"check moving coverage");
        if (deformed) {
            invalid.fillBytes(0xff);
            extension::checkCells<<<gridSize(cells.size()),threads>>>(near.data(),cells.data(),
                                                                      cells.size(),invalid.data());
            gpu::check(cudaGetLastError(),"check deformed volume Jacobians");
            unsigned bad=invalid.download().front();
            if (bad!=UINT32_MAX) {
                unsigned b=0;
                while (bad>=blocks[b].volume.types.size()) bad-=blocks[b++].volume.types.size();
                throw std::invalid_argument("nonpositive or unresolved deformed Jacobian in block "+
                    std::to_string(b+1)+" cell "+std::to_string(bad));
            }
        }
        surface::refitBoxes(*index,bounds.data(),volume.parents.data(),volume.arrivals.data(),volume.boxes.data());
        auto volumes = index->view();
        volumes.boxes = volume.boxes.data();
        if (transitions) transitions->begin(layout,tree.deviceView(),adaptive && (grid.sizing || grid.layers>2));
        if (adaptive) layout.update(tree,bvh,grid.level,grid.layers);
        if (grid.sizing) {
            auto wall = physical.view();
            octree::rigid::moveWall<<<gridSize(physicalPosed.size()),threads>>>(
                wall,move,grid.envelope,physicalPosed.data(),invalid.data(),transforms,physicalOwners.data(),
                physical.sortedTriangleIds().data(),deformed ? vertices.view() : octree::VertexView{});
            gpu::check(cudaGetLastError(),"move sizing walls");
            wall.triangles = physicalPosed.data();
            wall.boxes = physicalIndex.boxes.data();
            surface::refitTriangles(wall,physicalIndex.parents.data(),physicalIndex.arrivals.data(),
                                    physicalIndex.boxes.data());
            currentField = sizing.update(grid,tree.grid(),physical,wall,physicalOwners.data(),next,
                                         physicalIndex.parents.data(),physicalIndex.arrivals.data(),
                                         deformed ? std::span<const unsigned>(vertices.changed) : std::span<const unsigned>{});
            if (adaptive) layout.fitField(tree,currentField,grid.level,grid.layers,true);
        }
        Timings times;
        const auto graph=local.build(tree,grid,next,!adaptive,
            deformed ? std::span<const BoxD>(vertices.bounds) : std::span<const BoxD>{});
        if (adaptive) neighborsValid=false;
        partition.compute(tree,{bvh,interfaces.sortedTriangleIds().data(),tags.data(),
                          groups.data(),unsigned(groups.size())},blocks.size(),
                          {grid.seed},{volumes,index->sortedIds(),bounds.data()},
                          {cells.data(),points.data()},times,!adaptive,&local);
        if (!graph.count) neighborsValid=true;
        if (partition.active.size()+cells.size() >= UINT32_MAX)
            throw std::length_error("moving OverSet exceeds cell index limit");
        view = {tree.deviceView(),partition.active.data(),partition.selected.data(),
                unsigned(partition.active.size()),near.data(),unsigned(near.size())};
        view.partitionLeaves=graph.count ? graph.count-1 : view.tree.count;
        view.displacementIterations=solution.iterations;
        if (solution.initial>0) view.displacementResidual=std::sqrt(solution.rho/solution.initial);
        if (connect) {
            if (!cache) cache = makeDonorCache(blocks,view);
            // The full owner array is dead after gather. Reuse it as the
            // inverse active map, valid up to the next frame.
            connectFrame(*cache,view,neighborsValid ? partition.neighbors.data() : nullptr,
                         volumes,index->sortedIds(),consecutive ? layout.previousStarts() : nullptr,
                         partition.fullFaces ? LocalGraph{} : graph,stationary,partition.owners,partition.scratch);
        }
        poses.assign(next.begin(),next.end());
        if (transitions) transitions->publish(tree,adaptive,layout);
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
MotionView Motion3D::updateVertices(std::span<const octree::VertexFrame3D> frames, bool connect) {
    return state_->warp(frames,connect);
}
MotionView Motion3D::deviceView() const {
    if (!state_->ready) throw std::logic_error("no completed OverSet frame");
    return state_->view;
}
mesh3d::LeafMapView3D Motion3D::leafMap() const {
    deviceView();
    if (!state_->transitions) throw std::logic_error("enable trackLeafMap before querying a transition");
    return state_->transitions->view();
}
mesh3d::DeviceMesh3D Motion3D::deviceMesh() const {
    const auto frame = deviceView();
    if (!state_->neighborsValid) {
        octree::LocalPartition::indexFaces(frame.tree,state_->partition.neighbors);
        state_->neighborsValid=true;
    }
    // Connectivity within a rigid block is invariant. Index it only once,
    // on demand, so the standalone VTU path never pays the matching cost.
    if (!state_->nearFaces.size()) {
        std::vector<mesh3d::NearFace> rows(6ull*frame.nearCount);
        unsigned base = 0, top = 0;
        for (const auto& block : state_->blocks) {
            auto row = [&](Face f) -> mesh3d::NearFace& {
                return rows[6ull*(base+f.cell)+f.side];
            };
            interface::visit(block,{},[](unsigned){},
                [&](const auto&,Face a,Face b,int) {
                    row(a) = {base+b.cell,b.side,mesh3d::missing};
                    row(b) = {base+a.cell,a.side,mesh3d::missing};
                },
                [&](Face f,bool onTop) { if (onTop) row(f).topIndex = top++; });
            base += block.volume.types.size();
        }
        if (frame.links && frame.backgroundReceivers+top!=frame.receiverCount)
            throw std::logic_error("inconsistent Top receiver index");
        state_->nearFaces.upload(rows);
    }
    return {frame,state_->partition.neighbors.data(),state_->nearFaces.data(),state_->currentField};
}
feature::SizeFieldView Motion3D::sizeField() const {
    deviceView();
    if (!state_->currentField.bvh.triangleCount) throw std::logic_error("motion sizing is disabled");
    return state_->currentField;
}
octree::ContactStats Motion3D::contactStats() const {
    sizeField();
    return state_->sizing.stats();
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
    std::vector<mesh::Vec3d> wallPoints,volumePoints;
    std::size_t surfaceBase=0,volumeBase=0;
    if (state_->deformed) {
        wallPoints=state_->vertices.download();
        volumePoints=state_->points.download();
    }
    for (std::size_t i=0; i<result.size(); ++i) {
        auto& block = result[i];
        if (state_->deformed) {
            auto& points=block.wall.geometry.positions;
            std::copy_n(wallPoints.begin()+surfaceBase,points.size(),points.begin());
            surfaceBase+=points.size();
        }
        const auto& pose = state_->poses[state_->poses.size()==1 ? 0 : i];
        const auto move = octree::rigid::rotation(pose);
        for (auto* surface : {&block.wall,&block.top}) {
            octree::transform(surface->geometry,pose);
            surface->attributes.corner_normals.clear();
        }
        if (state_->deformed) {
            auto& points=block.volume.points;
            std::copy_n(volumePoints.begin()+volumeBase,points.size(),points.begin());
            volumeBase+=points.size();
            block.volume.pointDistance.clear();
        } else for (auto& p : block.volume.points) p = move(p);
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
