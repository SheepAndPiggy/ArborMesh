// A consumer with no private include paths.
#include <ArborMesh3D.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace octree;

void check(bool ok,const char* error) {
    if (!ok) throw std::runtime_error(error);
}

template<class E,class F> void rejects(F run) {
    try { run(); } catch (const E&) { return; }
    throw std::runtime_error("invalid mesh accepted");
}

__global__ void inspect(mesh3d::DeviceMesh3D mesh, surface::TriangleView3D wall, unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=mesh.cellCount()) return;
    const auto p=mesh.center(i);
    const double xyz[]{p.x,p.y,p.z};
    auto hit=surface::nearestSurfacePoint(wall.bvh,xyz);
    if (hit.sign || hit.triangle<0 || wall.inputIds[hit.triangle]>=unsigned(wall.bvh.triangleCount) ||
        !isfinite(hit.distance) || mesh.region(i)!=mesh3d::missing) atomicAdd(errors,1u);
    for (unsigned s=0;s<6;++s) {
        auto face=mesh.adjacent(i,s);
        if (face.boundary==mesh3d::Boundary::Domain) continue;
        if (face.count!=1 && face.count!=4) atomicAdd(errors,1u);
        for (unsigned j=0;j<face.count;++j) {
            bool reverse=false;
            auto other=mesh.adjacent(face.cells[j].cell,face.cells[j].side);
            for (unsigned k=0;k<other.count;++k) reverse|=other.cells[k].cell==i;
            if (!reverse) atomicAdd(errors,1u);
        }
    }
    mesh.neighbors=nullptr;
    if (mesh.adjacent(i,0).boundary!=mesh3d::Boundary::Unavailable) atomicAdd(errors,1u);
}

void testMotion(bool adaptive,bool sized) {
    mesh::Geometry body;
    body.positions={{-.16,-.14,-.18},{.18,-.15,-.12},{-.09,.18,-.11},{-.07,-.08,.23}};
    body.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    MotionGrid3D cfg{{{-1,-1,-1},{1,1,1}},{.5,.5,.5},{-.8,-.8,-.8},4,
                     {{-.54,-.5,-.5},{.54,.5,.5}},2};
    if (sized) cfg.sizing=feature::SizeFieldOptions{20,4,1.5,45};
    IbmMotion3D full(cfg,body,adaptive);
    cfg.seed={99,99,99};
    cfg.classifyZones=false;
    IbmMotion3D only(cfg,body,adaptive);
    rejects<std::logic_error>([&]{ only.deviceView(); });
    rejects<std::logic_error>([&]{ only.surfaceView(); });
    mesh3d::IbmSnapshot3D cache;
    rejects<std::logic_error>([&]{ cache.deviceMesh(); });
    const Pose3D move{{},{1,2,3},.23,{.18,.11,0}};
    unsigned sequence=0;
    for (auto p:{Pose3D{},move,move}) {
        full.updateDevice(p);
        auto tree=only.updateDevice(p);
        auto ref=full.tree().download(), actual=only.tree().download();
        check(tree.zones==nullptr && !only.tree().hasZones() && only.partitionLeafCount()==0,
              "topology-only frame published zones");
        check(full.deviceMesh().hasRegions() && !ref.zones.empty(),"default lost zones");
        check(actual.codes==ref.codes && actual.levels==ref.levels && actual.flags==ref.flags,
              "different CUT layout without zones");
        auto wall=only.surfaceView();
        check(wall.revision==++sequence && wall.parents && !wall.bodyIds,"posed surface identity");
        gpu::DeviceArray<surface::BoxF> boxes(7);
        gpu::DeviceArray<int> arrivals(3);
        surface::refitTriangles(wall.bvh,wall.parents,arrivals.data(),boxes.data());
        const auto computed=boxes.download();
        surface::BoxF root;
        gpu::check(cudaMemcpy(&root,wall.bvh.boxes,sizeof(root),cudaMemcpyDeviceToHost),"read root");
        check(root.lo[1]==computed[0].lo[1] && root.hi[2]==computed[0].hi[2],"refit API mismatch");
        const auto old=cache.revision();
        const auto now=cache.capture(tree);
        check(now.frame==sequence,"frame revision");
        if (sequence==2) check((old.topology!=now.topology)==adaptive && now.flags>old.flags,
                               "revision did not match moved geometry");
        if (sequence==3) check(old.topology==now.topology && old.flags==now.flags,"identical frame changed");
        const auto mesh=cache.deviceMesh();
        check(mesh.hasAdjacency() && !mesh.hasRegions() && mesh.view.tree.codes!=tree.codes,
              "snapshot ownership");
        gpu::DeviceArray<unsigned> errors(1);
        errors.fillBytes(0);
        inspect<<<(tree.count+127)/128,128>>>(mesh,wall,errors.data());
        gpu::check(cudaGetLastError(),"inspect public mesh");
        check(!errors.download()[0],"invalid device view");
        gpu::DeviceArray<unsigned> anchors;
        auto raw=mesh3d::ibmMesh(tree,anchors);
        check(raw.neighbors==anchors.data() && anchors.size()==6ull*tree.count,"raw face view");
        octree::indexFaces(tree,anchors);
    }
    const auto saved=cache.deviceView();
    auto bad=body.positions;
    bad[0]=bad[1];
    const VertexFrame3D frame{bad};
    rejects<std::invalid_argument>([&]{ only.updateVertices({&frame,1}); });
    rejects<std::logic_error>([&]{ only.deviceView(); });
    rejects<std::logic_error>([&]{ only.surfaceView(); });
    only.updateDevice({});
    check(cache.deviceView().codes==saved.codes && cache.deviceView().count==saved.count,
          "snapshot affected by producer update");
    check(cache.capture(full.deviceView()).flags>2 && cache.deviceMesh().hasRegions(),"zone addition");
}

void sameSize() {
    const Domain domain{{0,0,0},{1,1,1}};
    OcTreeData a(domain,{.5,.5,.5}),b(domain,{.5,.5,.5});
    gpu::DeviceArray<std::uint8_t> flags;
    flags.upload({1,0,0,0,0,0,0,0});
    a.splitLeaves(flags.data());
    flags.upload({0,0,0,0,0,0,0,1});
    b.splitLeaves(flags.data());
    mesh3d::IbmSnapshot3D cache;
    const auto one=cache.capture(a.deviceView());
    const auto two=cache.capture(b.deviceView());
    check(a.leafCount()==b.leafCount() && two.topology>one.topology,"same count hid new topology");
    auto v=b.deviceView(); v.flags=nullptr;
    auto three=cache.capture(v);
    check(three.flags>two.flags && three.topology==two.topology && !cache.deviceView().flags,
          "optional flag invalidation");
    v.grid.overset=true;
    rejects<std::invalid_argument>([&]{ cache.capture(v); });
    v.grid.overset=false;
    v.grid.origin[1]-=1;
    check(cache.capture(v).topology>three.topology,"grid translation not detected");
    // These valid domains have the same rounded extent and root spacing.
    OcTreeData left({{-3,0,0},{1,1,1}},{1,1,1});
    OcTreeData right({{-3,0,0},{std::nextafter(1.,2.),1,1}},{1,1,1});
    const auto first=cache.capture(left.deviceView());
    check(left.grid().rootSize[0]==right.grid().rootSize[0] &&
          cache.capture(right.deviceView()).topology>first.topology,"upper domain face not detected");
}

void largeTriangles() {
    mesh::Geometry wall;
    wall.positions={{-.8,-.8,-.8},{.8,.8,-.8},{.8,-.8,.8}};
    wall.triangles={{0,1,2}};
    surface::SurfaceData reference(wall);
    check(reference.view().normals && reference.view().pseudoNormals,"missing oriented data");
    reference.build(wall,{},false);
    check(!reference.view().normals && !reference.view().pseudoNormals,"stale normals after rebuild");
    MotionGrid3D cfg{{{-1,-1,-1},{1,1,1}},{1,1,1},{},5,{{-.9,-.9,-.9},{.9,.9,.9}},1};
    cfg.classifyZones=false;
    FixedMotion3D motion(cfg,wall);
    const auto tree=motion.updateDevice({});
    // This face's dense range exceeds the traversal budget. No voxel
    // may be dropped even when a corner lies on a dyadic boundary.
    const auto leaves=motion.tree().download();
    const surface::TriangleD tri={{{-.8,-.8,-.8},{.8,.8,-.8},{.8,-.8,.8}}};
    for (unsigned i=0;i<tree.count;++i)
        check(leaves.flags[i]==surface::triangleIntersectsBox(tri,
            cellBox(tree.grid,leaves.codes[i],leaves.levels[i])),"large-triangle CUT fallback");
}
}

int main() try {
    for (bool adaptive:{false,true}) for (bool sizing:{false,true}) testMotion(adaptive,sizing);
    sameSize();
    largeTriangles();
    std::cout<<"public 3D motion views, independent snapshots and refit passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
