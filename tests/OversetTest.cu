#include "Overset.hpp"
#include "OversetMotion3D.hpp"
#include "DeviceMesh3D.hpp"
#include "../src/3D/Overset/MotionDonors.cuh"
#ifdef ARBORMESH_FOUNDATION_EXPORT
#include "dmx_mesh_api.h"
#include "DmhHexAudit.hpp"
#include "ExportDmh.hpp"
#include <memory>
#include <set>
#include <map>
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

__global__ void consume(mesh3d::DeviceMesh3D grid, unsigned* result) {
    using mesh3d::Boundary;
    const auto i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= grid.cellCount()) return;
    bool valid = true;
    const bool bg = i < grid.view.backgroundCount;
    if (bg) {
        valid &= grid.cellId(grid.leafId(i)) == i && grid.level(i)>0;
        if (grid.view.active) valid &= grid.region(i) == (grid.blockId(i) ? 2 : 1);
        else valid &= grid.region(i) == grid.view.tree.zones[i];
    } else {
        valid &= grid.level(i)==0 && grid.region(i)==3 && grid.blockId(i)>0;
        if (grid.vertexCount(i)==4) atomicAdd(result+3,1u);
    }
    const auto center = grid.center(i);
    mesh::Vec3d mean{};
    for (unsigned v=0; v<grid.vertexCount(i); ++v) {
        const auto p = grid.vertex(i,v);
        mean.x += p.x/grid.vertexCount(i);
        mean.y += p.y/grid.vertexCount(i);
        mean.z += p.z/grid.vertexCount(i);
    }
    valid &= fabs(mean.x-center.x)+fabs(mean.y-center.y)+fabs(mean.z-center.z)<1e-12;
    if (grid.hasSizing()) {
        const double p[] = {center.x,center.y,center.z};
        const auto h = grid.sizing.at(p);
        valid &= h>=grid.sizing.hMin && h<=grid.sizing.hMax;
    }
    for (unsigned f=0; f<grid.faceCount(i); ++f) {
        const auto neighbors = grid.adjacent(i,f);
        const auto row = grid.donors(i,f);
        if (neighbors.count==4) atomicAdd(result+2,1u);
        if (neighbors.boundary==Boundary::Wall) atomicAdd(result+4,1u);
        if (neighbors.boundary==Boundary::Top) atomicAdd(result+5,1u);
        if (neighbors.boundary==Boundary::Interior) valid &= neighbors.count>0;
        if (grid.hasDonors() && (neighbors.boundary==Boundary::Hole ||
            neighbors.boundary==Boundary::Top || neighbors.boundary==Boundary::Mixed)) valid &= row.count>0;
        unsigned mask = 0;
        for (unsigned j=0; j<neighbors.count; ++j) {
            const auto n=neighbors.cells[j];
            if (n.cell>=grid.cellCount() || n.cell==i || unsigned(n.side)>=grid.faceCount(n.cell)) {
                valid=false;
                continue;
            }
            const unsigned bit=1u<<neighbors.quadrant[j];
            valid &= (mask&bit)==0;
            mask |= bit;
            const auto reverse=grid.adjacent(n.cell,n.side);
            unsigned hits=0;
            for (unsigned k=0; k<reverse.count; ++k)
                hits += reverse.cells[k].cell==i && unsigned(reverse.cells[k].side)==f;
            valid &= hits==1;
        }
        for (unsigned j=0; j<row.count; ++j) {
            const auto link=row.data[j];
            valid &= link.receiver.cell==i && unsigned(link.receiver.side)==f &&
                     link.donor<grid.cellCount() && link.donor!=i;
        }
        if (row.count) atomicAdd(result+1,row.count);
    }
    if (!valid) atomicAdd(result,1u);
}

void verifyView(mesh3d::DeviceMesh3D grid, bool sizing, bool donors) {
    check(grid.hasSizing()==sizing && grid.hasDonors()==donors,"unexpected optional GPU arrays");
    gpu::DeviceArray<unsigned> counters(6);
    counters.fillBytes(0);
    consume<<<(grid.cellCount()+127)/128,128>>>(grid,counters.data());
    gpu::check(cudaGetLastError(),"external mesh consumer");
    const auto result = counters.download();
    check(!result[0] && result[1]==grid.view.linkCount,"invalid device neighbor or donor row");
    check(result[2]>0,"missing four-way neighbor fan");
    if (grid.view.nearCount) check(result[3]==156 && result[4]==18 && result[5]==162,"near-wall topology");
}

mesh::MeshIR cube(double x, double r) {
    mesh::MeshIR result;
    for (int i = 0; i < 8; ++i) {
        result.geometry.positions.push_back({x + (i & 1 ? r : -r), i & 2 ? r : -r, i & 4 ? r : -r});
    }
    constexpr unsigned faces[][4] = {{0,2,3,1}, {4,5,7,6}, {0,1,5,4},
                                     {2,6,7,3}, {0,4,6,2}, {1,3,7,5}};
    for (const auto& face : faces) {
        result.geometry.triangles.push_back({face[0], face[1], face[2]});
        result.geometry.triangles.push_back({face[0], face[2], face[3]});
    }
    return result;
}

overset::Block shell(double x, double inner = 0.35, double outer = 0.85) {
    overset::Block block{cube(x, inner), {}, cube(x, outer)};
    auto& v = block.volume;
    const double t[] = {-outer, -inner, inner, outer};
    for (double c : t) for (double b : t) for (double a : t) v.points.push_back({x+a,b,c});
    for (unsigned k = 0; k < 3; ++k) for (unsigned j = 0; j < 3; ++j) {
        for (unsigned i = 0; i < 3; ++i) {
            if (i == 1 && j == 1 && k == 1) continue;
            for (unsigned d : {0,1,5,4,16,17,21,20}) v.connectivity.push_back(16*k+4*j+i+d);
            v.offsets.push_back(v.connectivity.size());
            v.types.push_back(12);
        }
    }
    return block;
}

void verify(const std::vector<overset::Block>& blocks) {
    octree::OcTreeData tree({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8},{2.8,1.8,1.8}}, {5});
    const auto data = tree.download();
    check(bg.mesh.cellCount() == bg.leaves.size(), "incorrect compacted count");
    check(bg.leaves.size()+bg.cut+bg.embedded+bg.solid == tree.leafCount(), "lost leaves");
    check(bg.embedded && bg.cut && bg.solid, "missing hole regions");
    check(std::is_sorted(bg.leaves.begin(), bg.leaves.end()), "lost Morton order");
    std::size_t active = 0;
    for (std::size_t i = 0; i < data.codes.size(); ++i) {
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        bool hole = false;
        unsigned top = 0;
        for (unsigned j = 0; j < blocks.size(); ++j) {
            const double x = blocks[j].wall.geometry.positions[0].x + 0.35;
            bool inside = true, outside = false;
            for (int a=0; a<3; ++a) {
                const double c = a == 0 ? x : 0;
                inside &= box.lo[a] > c-0.85 && box.hi[a] < c+0.85;
                outside |= box.hi[a] < c-0.85 || box.lo[a] > c+0.85;
            }
            hole |= inside;
            if (!inside && !outside && !top) top = j+1;
        }
        if (hole) continue;
        check(active < bg.leaves.size() && bg.leaves[active] == i, "incorrect hole");
        check(bg.topBlock[active] == top, "wrong top owner");
        if (top) check(data.levels[i] >= 3, "top under-refined");
        ++active;
    }
    check(active == bg.leaves.size(), "retained covered leaves");
}

#ifdef ARBORMESH_FOUNDATION_EXPORT
void verifyDmh() {
    octree::OcTreeData tree({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const std::vector<overset::Block> blocks{shell(0)};
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8}}, {5,0,0,4,true});
    char scratch[] = "/tmp/arbormesh-overset.XXXXXX";
    check(mkdtemp(scratch) != nullptr, "temporary directory");
    const auto file = std::filesystem::path(scratch) / "mesh.dmh";
    overset::writeDmh(file, tree, bg, blocks);
    std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        dmxReadMeshObjectFromFile(file.c_str()), dmxDestroyMeshObject);
    const auto mesh = object.get();
    check(mesh && dmxGetMeshObjHexK1Number(mesh) == 26, "missing near-wall cells");
    check(dmxGetMeshObjCuboidsNumber(mesh) == static_cast<long long>(bg.leaves.size()), "hole count");
    std::set<DmxObjId> background, near;
    for (long long i=0; i<dmxGetMeshObjCuboidsNumber(mesh); ++i) {
        background.insert(dmxGetCellId(dmxGetMeshObjCuboid(mesh, i)));
    }
    for (long long i=0; i<26; ++i) near.insert(dmxGetCellId(dmxGetMeshObjHexK1(mesh, i)));
    std::set<std::pair<DmxObjId,int>> inner, outer;
    for (long long i=0; i<dmxGetMeshObjOversetConnectivityNumber(mesh); ++i) {
        DmxObjId receiver, donor;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(mesh, i), &receiver, &side, &donor);
        check(side >= 0 && side < 6, "invalid receiver face");
        if (background.contains(receiver)) {
            check(near.contains(donor), "background must receive from near-wall");
            inner.emplace(receiver,side);
        } else {
            check(near.contains(receiver) && background.contains(donor), "missing background donor");
            outer.emplace(receiver,side);
        }
    }
    // Inner hole is six by six cells per face. A 3x3x3 shell has 54 Top faces.
    check(inner.size() == 216 && outer.size() == 54, "missing OverSet receiver");
    unsigned walls = 0;
    for (long long i=0; i<dmxGetMeshObjBoundaryConnectivityNumber(mesh); ++i) {
        DmxObjId id;
        int side, type, bc;
        dmxGetBoundaryConnectivityParam(dmxGetMeshObjBoundaryConnectivity(mesh, i), &id, &side, &type, &bc);
        if (near.contains(id)) {
            check(bc == 7 && !outer.contains({id,side}), "incorrect wall BC");
            ++walls;
        }
    }
    check(walls == 6, "wrong number of physical walls");
    const auto datPath = file.string() + ".dat";
    foundation::exportDat(file, datPath, surface::SurfaceData(blocks[0].wall), 1);
    std::unique_ptr<void, decltype(&dmhDestroyDat)> dat(dmhReadDatFromFile(datPath.c_str()), dmhDestroyDat);
    check(dat && dmhGetElemLocalNum(dat.get()) == dmxGetMeshObjTotalCellNumber(mesh), "DAT cell count");
    for (long long i = 0; i < dmhGetElemLocalNum(dat.get()); ++i) {
        const auto cell = dmxGetMeshObjCell(mesh, i);
        for (int j = 0; j < 8; ++j) {
            double x, y, z, h;
            dmhGetCellSolutionPointLocation(dat.get(), cell, j, &x, &y, &z);
            dmhGetCellSolutionPointEquationData(dat.get(), i, j, 0, &h);
            const auto d = [](double u) { return std::max(0.0, std::abs(u) - 0.35); };
            check(std::abs(h - std::hypot(d(x), d(y), d(z))) < 1e-6, "incorrect OverSet DAT wall distance");
        }
    }
}

void verifyRepair() {
    octree::OcTreeData tree;
    tree.buildOversetGrid({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const std::vector<overset::Block> blocks{shell(0)};
    const auto region = refine::RefineRegion::box({{-1,-1,-1},{1,1,1}}, 5, refine::RefineMode::Surface);
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8}}, {5,0,0,4,true}, nullptr, {region});
    char scratch[] = "/tmp/arbormesh-repair.XXXXXX";
    check(mkdtemp(scratch) != nullptr, "temporary directory");
    const auto file = std::filesystem::path(scratch) / "mesh.dmh";
    bool rejected = false;
    try {
        overset::writeDmh(file, tree, bg, blocks);
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("--repair-overlap") != std::string::npos;
    }
    check(rejected && !std::filesystem::exists(file), "overloaded donor published");
    overset::exportFoundation(scratch, tree, bg, blocks, true, true);
    auto fluid = overset::readVolume(file.parent_path() / "FluidZone.vtu");
    check(blocks[0].volume.types.size() == 26 && fluid.types.size() == bg.leaves.size()+208,
          "repair must subdivide the output block only");
    std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        dmxReadMeshObjectFromFile(file.c_str()), dmxDestroyMeshObject);
    const auto mesh = object.get();
    check(mesh && dmxGetMeshObjHexK1Number(mesh) == 208, "missing repaired near-wall cells");
    std::map<DmxObjId, unsigned> fanIn;
    std::set<std::pair<DmxObjId,int>> receivers;
    for (long long i = 0; i < dmxGetMeshObjOversetConnectivityNumber(mesh); ++i) {
        DmxObjId receiver, donor;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(mesh, i), &receiver, &side, &donor);
        check(++fanIn[donor] <= 128, "donor still overloaded");
        receivers.emplace(receiver, side);
    }
    check(receivers.size() == 6*26*26 + 4*54, "lost receiver faces during repair");
}

void verifyLocalRepair() {
    for (bool rotate:{false,true}) {
        auto block=shell(0);
        if (rotate) {
            auto& ids=block.volume.connectivity;
            for (unsigned c:{5u,13u,22u}) for (unsigned z:{0u,4u}) {
                const auto corner=ids.begin()+8*c+z;
                std::rotate(corner,corner+1,corner+4);
            }
        }
        const std::vector<overset::Block> blocks{block};
        octree::OcTreeData tree;
        tree.buildOversetGrid({{-3,-2,-2},{3,2,2}}, {1,1,1});
        const double start=rotate ? -.75 : -.35;
        const auto region=refine::RefineRegion::box({{.8,start,start},{.9,.35,.35}},5,refine::RefineMode::Surface);
        const auto bg=overset::generate(tree,blocks,{{-2.8,1.8,1.8}},{5,0,0,4,true},nullptr,{region});
        char scratch[]="/tmp/arbormesh-local-XXXXXX";
        check(mkdtemp(scratch)!=nullptr,"test directory");
        overset::Timings times;
        overset::exportFoundation(scratch,tree,bg,blocks,true,overset::OverlapRepair::Local,&times);
        auto result=dmh_audit::verify(std::filesystem::path(scratch)/"mesh.dmh");
        const auto expected=26+7*(rotate ? 3u:1u);
        check(result.near==expected && result.fans && result.wall==9 &&
              result.top==(rotate ? 69u:57u),"incorrect localized repair");
        check(times.nearCells==expected && times.peakReceivers==result.peak && times.repairedBlocks==1,
              "inconsistent local export counters");
        check(blocks.front().volume.connectivity==block.volume.connectivity,"local repair changed original mesh");
        auto output=overset::readVolume(std::filesystem::path(scratch)/"FluidZone.vtu");
        check(output.types.size()==bg.leaves.size()+expected,"near-wall VTU and DMH differ");
    }
}
#endif

void candidateRanges() {
    overset::Candidates list{};
    list.clearance=1;
    check(list.append(100000) && list.append(100000-65535) &&
          list.node(0)==100000 && list.node(1)==100000-65535,"candidate offset limit");
    check(!list.append(100000-65536) && !list.valid() && !list.clearance,
          "candidate distance overflow retained a partial list");
    list={};
    for (unsigned k=0;k<list.capacity;++k)
        check(list.append(1000-k) && list.node(k)==1000-k,"candidate order");
    check(!list.append(900) && !list.valid(),"candidate count overflow");
    list={};
    check(list.append(1) && !list.append(2) && !list.valid(),"candidate offset underflow");
}

void taperedDonors() {
    // x' = x(1+t*y) preserves planar boundaries. With t=.2 the
    // normalized XY term is between .044 and .071 in every HEX8.
    // With t=.6 some cells exceed the certified range and need Newton.
    const octree::MotionGrid3D cfg{{{-3,-3,-3},{3,3,3}},{1,1,1},{-2.6,2.6,2.6},
                                  5,{{-1.8,-1.8,-1.8},{1.8,1.8,1.8}},1};
    for (double taper:{.2,.6}) {
        auto block=shell(0);
        for (auto* points:{&block.wall.geometry.positions,&block.volume.points,&block.top.geometry.positions})
            for (auto& p:*points) p.x*=1.+taper*p.y;
        overset::Motion3D motion(cfg,{block},true);
        const octree::Pose3D pose{{},{1,2,3},.13,{.02,-.01,.04}};
        for (const auto& p:{octree::Pose3D{},pose,pose}) {
            const auto view=motion.updateDevice(p);
            if (taper==.2) check(view.interiorFaces>0,"tapered HEX8 certificates not used");
            const auto actual=motion.downloadConnections();
            const auto full=overset::connectivity(motion.tree(),motion.downloadBackground(),motion.downloadBlocks());
            check(actual.size()==full.size(),"tapered block donor count");
            for (std::size_t i=0;i<full.size();++i)
                check(actual[i].receiver.cell==full[i].receiver.cell &&
                      actual[i].receiver.side==full[i].receiver.side && actual[i].donor==full[i].donor,
                      "tapered block donor mismatch");
        }
    }
}

void movingBlocks() {
    auto left = shell(-1.1), right = shell(1.1);
    // Split the right shell along a consistent body diagonal.
    const auto hex = right.volume;
    right.volume = {};
    right.volume.points = hex.points;
    constexpr int ring[] = {1,2,3,7,4,5,1};
    for (auto start = 0u; start < hex.connectivity.size(); start += 8) {
        for (int j = 0; j < 6; ++j) {
            for (int corner : {0,ring[j],ring[j+1],6})
                right.volume.connectivity.push_back(hex.connectivity[start+corner]);
            right.volume.types.push_back(10);
            right.volume.offsets.push_back(right.volume.connectivity.size());
        }
    }
    const octree::MotionGrid3D cfg{{{-4,-3,-3},{4,3,3}},{1,1,1},{-2.8,1.8,1.8},
                                  4,{{-2.5,-1.6,-1.6},{2.5,1.6,1.6}},1};
    for (bool adaptive : {false,true}) {
        overset::Motion3D motion(cfg,{left,right},adaptive);
        const octree::Pose3D jump{{},{0,0,1},.13,{.22,.08,.1}};
        motion.updateDevice({});
        motion.updateDevice(jump,false);
        verifyView(motion.deviceMesh(),false,false);
        unsigned direct=0;
        for (const auto& pose : {jump,octree::Pose3D{},octree::Pose3D{}}) {
            const auto view = motion.updateDevice(pose);
            check(view.interiorFaces<=view.backgroundReceivers,"invalid whole-face donor count");
            direct+=view.interiorFaces;
            const auto actual = motion.downloadConnections();
            const auto cold = overset::connectivity(motion.tree(),motion.downloadBackground(),motion.downloadBlocks());
            check(view.nearCount == 182 && actual.size() == cold.size(),"mixed moving block count");
            for (std::size_t j = 0; j < cold.size(); ++j) {
                check(actual[j].receiver.cell == cold[j].receiver.cell &&
                      actual[j].receiver.side == cold[j].receiver.side && actual[j].donor == cold[j].donor,
                      "mixed moving block link");
            }
        }
        check(direct>0,"mixed block did not exercise whole-face donors");
        check(motion.deviceView().reusedSamples > 0,"repeated pose lost all donors");
        unsigned replayed=0;
        auto inspect=[&](const std::array<octree::Pose3D,2>& pair) {
            const auto v=motion.updateBodies(pair);
            check(v.replayedFaces+v.interiorFaces<=v.backgroundReceivers,"invalid reused face count");
            const auto links=motion.downloadConnections();
            const auto expected=overset::connectivity(motion.tree(),motion.downloadBackground(),motion.downloadBlocks());
            check(links.size()==expected.size(),"stationary fan count");
            for (std::size_t j=0;j<links.size();++j)
                check(links[j].receiver.cell==expected[j].receiver.cell &&
                      links[j].receiver.side==expected[j].receiver.side &&
                      links[j].donor==expected[j].donor,"stationary block donor or numbering changed");
            return v.replayedFaces;
        };
        std::array<octree::Pose3D,2> pair{};
        for (unsigned b:{0u,1u}) for (double dy:{.12,-.07,.06,0.}) {
            pair[b].translation.y=dy;
            replayed+=inspect(pair);
        }
        check(replayed,"stationary block did not reuse a donor row");
        motion.updateBodies(pair,false);
        check(!inspect(pair),"disconnected frame supplied donor rows");
        pair[0].translation.y=2.;
        bool rejected=false;
        try {motion.updateBodies(pair);}
        catch (const std::invalid_argument&) {rejected=true;}
        pair[0].translation.y=0.;
        check(rejected && !inspect(pair),"failed frame supplied donor rows");
        const std::array<octree::Pose3D,2> poses{{
            {{-1.1,0,0},{0,0,1},.12,{-.12,.07,.02}},
            {{1.1,0,0},{0,1,0},-.17,{.1,-.09,.04}}
        }};
        motion.updateBodies(poses);
        verifyView(motion.deviceMesh(),false,true);
        const auto moved = motion.downloadBlocks();
        const auto actual = motion.downloadConnections();
        const auto cold = overset::connectivity(motion.tree(),motion.downloadBackground(),moved);
        check(actual.size()==cold.size(),"independent donor count");
        for (unsigned j=0; j<actual.size(); ++j) {
            check(actual[j].receiver.cell==cold[j].receiver.cell &&
                  actual[j].receiver.side==cold[j].receiver.side && actual[j].donor==cold[j].donor,
                  "independent donor mismatch");
        }
        std::array<mesh::Geometry,2> walls{left.wall.geometry,right.wall.geometry};
        octree::IbmMotion3D ibm(cfg,walls,adaptive);
        ibm.updateBodies(poses);
        verifyView(ibm.deviceMesh(),false,false);
        auto merged = moved[0].wall.geometry;
        const auto& other = moved[1].wall.geometry;
        const unsigned base = merged.positions.size();
        merged.positions.insert(merged.positions.end(),other.positions.begin(),other.positions.end());
        for (auto [a,b,c] : other.triangles) merged.triangles.push_back({a+base,b+base,c+base});
        octree::IbmMotion3D reference(cfg,merged,adaptive);
        reference.updateDevice({});
        const auto a = ibm.tree().download(), b = reference.tree().download();
        check(a.codes==b.codes && a.levels==b.levels && a.zones==b.zones,"independent IBM geometry");
        check(std::abs(moved[0].wall.geometry.positions[0].z+0.33)<1e-12 &&
              std::abs(moved[1].wall.geometry.positions[0].y+0.44)<1e-12,"wrong body transform");
        auto sized = cfg;
        sized.sizing = feature::SizeFieldOptions{};
        sized.sizing->gradation = 2;
        overset::Motion3D fieldMotion(sized,{left,right},adaptive);
        fieldMotion.updateDevice({});
        for (int step=0; step<2; ++step) {
            if (step) fieldMotion.updateDevice({});
            else fieldMotion.updateBodies(poses);
            verifyView(fieldMotion.deviceMesh(),true,true);
            check(fieldMotion.sizeField().bvh.triangleCount == 24,"unexpected Top sizing faces");
            const auto full = overset::connectivity(fieldMotion.tree(),fieldMotion.downloadBackground(),
                                                    fieldMotion.downloadBlocks());
            const auto links = fieldMotion.downloadConnections();
            check(full.size()==links.size(),"moving field donor count");
            for (std::size_t i=0; i<full.size(); ++i)
                check(full[i].receiver.cell==links[i].receiver.cell && full[i].receiver.side==links[i].receiver.side &&
                      full[i].donor==links[i].donor,"moving field donor mismatch");
        }
    }
}

void changingWindows() {
    // Disjoint, overlapping, near the domain boundary, then disjoint again.
    // Use the static partitioner on an identical layout as the oracle.
    const octree::MotionGrid3D cfg{{{-4,-3,-3},{4,3,3}},{1,1,1},{-3.5,2.5,2.5},
                                  4,{{-2.3,-1,-1},{3.99,1,1}},1};
    for (bool adaptive : {false,true}) {
        overset::Motion3D motion(cfg,{shell(0),shell(0)},adaptive);
        for (const double x : {1.3,.8,3.12,1.3}) {
            std::array<octree::Pose3D,2> poses{};
            poses[0].translation.x = x>3 ? -1.3 : -x;
            poses[1].translation.x = x;
            const auto view=motion.updateBodies(poses);
            check((view.partitionLeaves==view.tree.count)==(x>3),"unexpected partition fallback");
            const auto blocks=motion.downloadBlocks();
            octree::OcTreeData reference;
            reference.buildOversetGrid(cfg.domain,cfg.root);
            const auto region=adaptive ? refine::RefineRegion::box({cfg.domain.min,cfg.domain.max},
                cfg.level,refine::RefineMode::Surface) : octree::motionRegion(cfg,reference.grid());
            const auto expected=overset::generate(reference,blocks,{cfg.seed},{cfg.level,0,cfg.layers},
                                                   nullptr,{region});
            const auto bg=motion.downloadBackground();
            check(bg.leaves==expected.leaves && bg.topBlock==expected.topBlock &&
                  bg.solid==expected.solid && bg.cut==expected.cut && bg.embedded==expected.embedded,
                  "moving OverSet partition differs from full domain");
            const auto links=motion.downloadConnections();
            const auto cold=overset::connectivity(reference,expected,blocks);
            check(links.size()==cold.size(),"changing window link count");
            for (std::size_t i=0;i<links.size();++i)
                check(links[i].receiver.cell==cold[i].receiver.cell && links[i].receiver.side==cold[i].receiver.side &&
                      links[i].donor==cold[i].donor,"changing window donor mismatch");
        }
    }
}

void movingOwnership() {
    // The 16th Top occupies the high bit of a dense mask. The 17th
    // block forces the general traversal. Use an independent box oracle
    // with closed contacts, including both sides of grid-aligned faces.
    for (unsigned count:{1u,3u,16u,17u}) for (bool adaptive:{false,true}) {
        const double extent=3*count+3;
        const double extra=count==3 ? .31 : 0.;
        octree::MotionGrid3D cfg{{{-3,-3,-3},{extent+extra,3,3}},{1,1,1},{-2.6,2.6,2.6},
                                 3,{{-1,-1,-1},{extent-2,1,1}},2};
        std::vector<overset::Block> walls;
        for (unsigned i=0;i<count;++i) walls.push_back(shell(3.*i,.25,.75));
        overset::Motion3D motion(cfg,walls,adaptive);
        for (double shift:{0.,.043,0.}) {
            octree::Pose3D pose{};
            pose.translation.x=shift;
            motion.updateDevice(pose,false);
            const auto tree=motion.tree().download();
            const auto bg=motion.downloadBackground();
            const auto& grid=motion.tree().grid();
            std::vector<unsigned> owners(count);
            unsigned active=0;
            for (unsigned i=0;i<tree.codes.size();++i) {
                const auto box=octree::cellBox(grid,tree.codes[i],tree.levels[i]);
                unsigned top=0;
                bool touches=false;
                for (unsigned b=0;b<count;++b) for (double r:{.25,.75}) {
                    bool outside=false,inside=true;
                    for (int d=0;d<3;++d) {
                        const double c=d==0 ? 3.*b+shift : 0.;
                        outside|=box.hi[d]<c-r || box.lo[d]>c+r;
                        inside&=box.lo[d]>c-r && box.hi[d]<c+r;
                    }
                    if (!outside && !inside) {
                        touches=true;
                        if (r==.75) top=b+1;
                    }
                }
                check(tree.flags[i]==unsigned(touches),"lost interface flag");
                if (active<bg.leaves.size() && bg.leaves[active]==i) {
                    check(bg.topBlock[active]==top,"wrong moving Top owner");
                    if (top) ++owners.at(top-1);
                    ++active;
                }
            }
            for (auto n:owners) check(n>0,"missing active Top");
        }
    }
    const octree::MotionGrid3D cfg{{{-3,-3,-3},{3,3,3}},{1,1,1},{-2.5,2.5,2.5},
                                  4,{{-1,-1,-1},{1,1,1}},1};
    for (bool adaptive : {false,true}) {
        for (auto blocks : {std::vector{shell(0),shell(0)},std::vector{shell(0,.35,.36)}}) {
            overset::Motion3D motion(cfg,blocks,adaptive);
            bool conflict=false;
            try { motion.updateDevice({},false); }
            catch (const std::runtime_error& e) {
                conflict=std::string(e.what()).find("unresolved wall/Top")!=std::string::npos;
            }
            check(conflict,"overlapping walls or wall/Top conflict missed");
        }
    }
}

// A rotated large face spans more candidate cells than the per-triangle
// budget. Recheck every interface flag with direct triangle/box tests.
void largeFaceFallback() {
    const octree::MotionGrid3D cfg{{{-3,-3,-3},{3,3,3}},{1,1,1},{-2.6,-2.6,-2.6},5,
        {{-1.65,-1.65,-1.65},{1.65,1.65,1.65}},2,feature::SizeFieldOptions{20,4,1.5,45}};
    const octree::Pose3D pose{{},{1,2,3},.76,{}};
    for (bool adaptive:{false,true}) {
        overset::Motion3D motion(cfg,{shell(0)},adaptive);
        motion.updateDevice({},false);
        motion.updateDevice(pose,false);
        const auto block=motion.downloadBlocks().front();
        const auto tree=motion.tree().download();
        std::vector<surface::TriangleD> triangles;
        for (const auto* g:{&block.wall.geometry,&block.top.geometry})
            for (auto [a,b,c]:g->triangles) {
                surface::TriangleD tri{};
                unsigned j=0;
                for (auto k:{a,b,c}) {
                    const auto v=g->positions[k];
                    tri.v[j][0]=v.x;
                    tri.v[j][1]=v.y;
                    tri.v[j++][2]=v.z;
                }
                triangles.push_back(tri);
            }
        for (unsigned i=0;i<tree.codes.size();++i) {
            const auto box=octree::cellBox(motion.tree().grid(),tree.codes[i],tree.levels[i]);
            bool expected=false;
            for (const auto& tri:triangles) if (surface::triangleIntersectsBox(tri,box)) {
                expected=true;
                break;
            }
            check(tree.flags[i]==unsigned(expected),"incorrect interface after large-face fallback");
        }
    }
}

void verifyWarpedTop() {
    // The diagonal is at z=0.95 but the bilinear face crosses the
    // z=[0.8125,0.875] cell at its center, independently of diagonal.
    auto block = shell(0);
    for (auto* points : {&block.top.geometry.positions, &block.volume.points}) {
        for (auto& p : *points) {
            if (p.z == 0.85) p.z += 0.1 * p.x * p.y / (0.85*0.85);
        }
    }
    block.top.metadata.quad_starts.push_back(2);
    for (bool reverse : {false, true}) {
        if (reverse) {
            block.top.geometry.triangles[2] = {5,7,6};
            block.top.geometry.triangles[3] = {5,6,4};
        }
        octree::OcTreeData tree({{-2,-2,-2},{2,2,2}}, {1,1,1});
        const auto region = refine::RefineRegion::box({{-0.1,-0.1,0.7},{0.1,0.1,1}}, 5,
                                                      refine::RefineMode::Volume);
        const auto bg = overset::generate(tree, {block}, {{1.8,1.8,1.8}}, {5}, nullptr, {region});
        const auto i = tree.locateSeed({0.01,0.01,0.85});
        const auto it = std::lower_bound(bg.leaves.begin(), bg.leaves.end(), i);
        check(it != bg.leaves.end() && *it == i && bg.topBlock[it-bg.leaves.begin()] == 1,
              "bilinear Top lost at a warped quad");
    }
}

void verifyDonorClearance() {
    // h=0.25. The wall misses x=0.5, but lies between the receiver
    // face and its outward donor probes. The opposite wall is symmetric.
    for (double radius : {0.5 - 1e-8, 0.5 - 0.001}) {
        octree::OcTreeData tree;
        tree.buildOversetGrid({{-2,-2,-2},{2,2,2}}, {1,1,1});
        const std::vector<overset::Block> blocks{shell(0, radius, 0.68)};
        overset::Timings times;
        const auto bg = overset::generate(tree, blocks, {{1.8,1.8,1.8}}, {3,2,0,4,true}, nullptr, {}, &times);
        const auto inner = tree.locateSeed({0.51,0.05,0.05});
        const auto outer = tree.locateSeed({0.67,0.05,0.05});
        const auto retained = [&](unsigned i) {
            return std::binary_search(bg.leaves.begin(), bg.leaves.end(), i);
        };
        check(retained(inner) == (radius < 0.4999), "incorrect clearance at grid-aligned wall");
        check(retained(outer) && times.partitions == 1, "lost Top or restarted hole cutting");
#ifdef ARBORMESH_FOUNDATION_EXPORT
        char scratch[] = "/tmp/arbormesh-clearance.XXXXXX";
        check(mkdtemp(scratch) != nullptr, "temporary directory");
        overset::writeDmh(std::filesystem::path(scratch) / "mesh.dmh", tree, bg, blocks);
#endif
    }
}

void verifyNarrowOverlap() {
    // Put both Top surfaces in a single leaf across x=0. In the second
    // configuration the same leaf contains a real 0.01-wide fluid slit.
    for (double separation : {1.6, 1.71}) {
        octree::OcTreeData tree;
        tree.buildOversetGrid({{-3.125,-2,-2},{2.875,2,2}}, {1,1,1});
        const std::vector<overset::Block> blocks{shell(-separation/2), shell(separation/2)};
        overset::Timings times;
        const auto bg = overset::generate(tree, blocks, {{-2.8,1.5,1.5}}, {3}, nullptr, {}, &times);
        const auto center = tree.locateSeed({0,0.1,0.1});
        const bool active = std::binary_search(bg.leaves.begin(), bg.leaves.end(), center);
        check(active == (separation > 1.7), "wrong coverage at thin overlap or slit");
        check(times.covered == (active ? 0u : 36u), "unexpected union coverage count");
    }
}

void verifyPartialFaces() {
    // Unlike r=0.78 below, the first retained layer starts at 0.75 at L4
    // and 0.8125 at L5. A local split therefore exposes a mixed coarse face.
    octree::OcTreeData tree;
    tree.buildOversetGrid({{-2,-2,-2},{2,2,2}}, {1,1,1});
    const auto patch = refine::RefineRegion::box({{0.84,-0.1,-0.1},{0.86,0.1,0.1}}, 5,
                                                  refine::RefineMode::Surface);
    overset::Timings times;
    const std::vector<overset::Block> blocks{shell(0)};
    const auto bg = overset::generate(tree, blocks, {{1.8,1.8,1.8}}, {5,0,0,4,true}, nullptr, {patch}, &times);
    const auto data = tree.download();
    double volume = 0;
    unsigned top = 0;
    for (std::size_t k = 0; k < bg.leaves.size(); ++k) {
        const auto i = bg.leaves[k];
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        double cell = 1;
        bool outside = false, touches = true;
        for (int a = 0; a < 3; ++a) {
            cell *= box.hi[a]-box.lo[a];
            outside |= box.lo[a] >= 0.75 || box.hi[a] <= -0.75;
            touches &= box.lo[a] <= 0.85 && box.hi[a] >= -0.85;
        }
        check(outside && bg.topBlock[k] == unsigned(touches), "wrong shell boundary or Top owner");
        if (touches && box.hi[0] < 0) check(data.levels[i] < 5, "local refinement spread to opposite side");
        volume += cell;
        top += bg.topBlock[k] != 0;
    }
    // Only the 0.25 x 0.25 patch moves the hole boundary out by one L5 cell.
    check(volume == 64 - 1.5*1.5*1.5 - 0.25*0.25*0.0625, "wrong mixed-face volume");
    check(times.partitions == 1 && top == 320 && bg.leaves.size() == 1456, "unexpected repartition");
    const auto links = overset::connectivity(tree,bg,blocks);
    check(std::count_if(links.begin(),links.end(),[&](auto link) {
        return link.receiver.cell < bg.leaves.size() && link.donor < bg.leaves.size();
    }) == 32, "native mixed-face links");
#ifdef ARBORMESH_FOUNDATION_EXPORT
    char scratch[] = "/tmp/arbormesh-mixed.XXXXXX";
    check(mkdtemp(scratch) != nullptr, "temporary directory");
    overset::exportFoundation(scratch, tree, bg, blocks, true, false, &times);
    check(times.mixedFaces == 8, "expected two coarse faces per patch edge");
    const auto file = std::filesystem::path(scratch) / "mesh.dmh";
    std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        dmxReadMeshObjectFromFile(file.c_str()), dmxDestroyMeshObject);
    auto mesh = object.get();
    check(mesh && dmxGetMeshObjCuboidsNumber(mesh) == 1456, "DMH changed the background");
    std::set<DmxObjId> background;
    for (long long i=0; i<dmxGetMeshObjCuboidsNumber(mesh); ++i)
        background.insert(dmxGetCellId(dmxGetMeshObjCuboid(mesh, i)));
    using Side = std::pair<DmxObjId,int>;
    std::map<Side, std::set<DmxObjId>> neighbors;
    std::set<Side> near;
    const auto id = [&](unsigned i) {
        return dmxGetCellId(i < bg.leaves.size() ? dmxGetMeshObjCuboid(mesh,i)
                                                 : dmxGetMeshObjHexK1(mesh,i-bg.leaves.size()));
    };
    std::set<std::tuple<DmxObjId,int,DmxObjId>> native;
    for (const auto& link : links) native.emplace(id(link.receiver.cell),link.receiver.side,id(link.donor));
    check(native.size() == links.size(), "duplicate native links");
    for (long long i=0; i<dmxGetMeshObjOversetConnectivityNumber(mesh); ++i) {
        DmxObjId r, d;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(mesh, i), &r, &side, &d);
        check(native.erase({r,side,d}) == 1, "DMH link missing from native output");
        if (!background.contains(r)) continue;
        if (background.contains(d)) {
            check(r != d && neighbors[{r,side}].insert(d).second, "duplicate or self link");
        } else near.emplace(r,side);
    }
    // Each coarse face overlaps two fine faces and two removed quadrants.
    constexpr int opposite[] = {5,3,4,1,2,0};
    unsigned coarse = 0;
    for (const auto& [face, donors] : neighbors) {
        const auto [cell, side] = face;
        check(side >= 0 && side < 6, "invalid mixed face");
        const bool mixed = near.contains(face);
        coarse += mixed;
        check(donors.size() == (mixed ? 2u : 1u), "wrong mixed-face donor count");
        for (auto d : donors)
            check(neighbors.at({d,opposite[side]}).contains(cell), "nonreciprocal background link");
    }
    check(coarse == 8 && neighbors.size() == 24, "missing mixed-face receivers");
    check(native.empty(), "additional native links");
    for (long long i=0; i<dmxGetMeshObjNonConformalConnectivityNumber(mesh); ++i) {
        DmxObjId a, b;
        int s, t, position;
        dmxGetNonConformalConnectivityParam(dmxGetMeshObjNonConformalConnectivity(mesh, i),
                                             &a, &s, &b, &t, &position);
        check(!neighbors.contains({a,s}) && !neighbors.contains({b,t}), "mixed face registered twice");
    }
#endif
}

void verifyRegion() {
    octree::OcTreeData tree({{-2,-2,-2},{2,2,2}}, {1,1,1});
    // With r=0.78 the hole boundary is x=0.75 at both L4 and L5.
    const auto region = refine::RefineRegion::box({{0.76,-0.2,-0.2},{0.8,0.2,0.2}}, 5,
                                                   refine::RefineMode::Surface);
    const auto bg = overset::generate(tree, {shell(0,0.35,0.78)}, {{1.8,1.8,1.8}}, {5}, nullptr, {region});
    const auto data = tree.download();
    unsigned refined = 0, coarse = 0;
    for (std::size_t k = 0; k < bg.leaves.size(); ++k) {
        if (!bg.topBlock[k]) continue;
        const auto i = bg.leaves[k];
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        if (box.hi[0] >= 0.76 && box.lo[1] <= 0.2 && box.hi[1] >= -0.2 &&
            box.lo[2] <= 0.2 && box.hi[2] >= -0.2) {
            check(data.levels[i] == 5, "surface region missed a Top leaf");
            ++refined;
        }
        if (box.hi[0] < 0 && data.levels[i] < 5) ++coarse;
    }
    check(refined && coarse, "surface refinement must stay local");
}

template<class F>
void mustFail(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid OverSet input accepted");
}
}

int main(int argc,char** argv) {
    try {
#ifdef ARBORMESH_FOUNDATION_EXPORT
        if (argc==3 && std::string_view(argv[1])=="--check-hex-dmh") {
            dmh_audit::verify(argv[2]);
            return 0;
        }
        verifyDmh();
        verifyRepair();
        verifyLocalRepair();
#endif
        (void)argc;
        (void)argv;
        verify({shell(0)});
        verifyRegion();
        verifyDonorClearance();
        verifyWarpedTop();
        candidateRanges();
        taperedDonors();
        movingBlocks();
        changingWindows();
        movingOwnership();
        largeFaceFallback();
        verifyPartialFaces();
        verifyNarrowOverlap();
        verify({shell(-1.25), shell(1.25)});
        // A single Top inside another shell is removed. Cells at the
        // intersection of two Top surfaces are retained exactly once.
        verify({shell(-0.72), shell(0.72)});
        auto run = [](const overset::Block& b, double seed, unsigned extra) {
            octree::OcTreeData tree({{-2,-2,-2},{2,2,2}}, {1,1,1});
            return overset::generate(tree, {b}, {{seed,0,0}}, {2,extra});
        };
        auto missing = shell(0);
        missing.top = {};
        mustFail([&] { run(missing, 1.75, 0); });
        mustFail([&] { run(shell(0), 0.8, 0); });
        mustFail([&] { run(shell(0,0.35,0.46), 1.75, 0); });
        check(run(shell(0,0.35,0.46), 1.75, 4).mesh.cellCount() > 0, "extra level failed");
        std::cout << "OverSet hole and ownership checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
