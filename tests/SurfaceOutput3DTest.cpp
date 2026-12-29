#include "ArborMesh3D.hpp"

#include <array>
#include <stdexcept>

namespace {
template<class T>
std::span<T> view(gpu::DeviceArray<T>& a) { return {a.data(),a.size()}; }

template<class F>
void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid export to fail");
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const std::filesystem::path out(argv[1]);
    using mesh::Vec3d;
    using namespace octree;
    // Unused vertex, opposite spatial vs input order, two independent bodies.
    mesh::Geometry panel{{{0,0,0},{8,8,8},{1,0,0},{0,1,0}},{{0,2,3}}};
    const std::array walls{panel,panel};
    MotionGrid3D cfg{{{-3,-3,-3},{3,3,3}},{1,1,1},{},4,{{-2,-2,-2},{2,2,2}}};
    cfg.classifyZones=false;
    IbmMotion3D motion(cfg,walls,true);
    std::array<Pose3D,2> poses{};
    poses[0].translation={.5,0,.25};
    poses[1].translation={-1,0,-.25};
    const auto frame=motion.poseBodies(poses);
    std::vector<Vec3d> ref,values;
    for (const auto& wall:walls)
        ref.insert(ref.end(),wall.positions.begin(),wall.positions.end());
    for (double i=0;i<ref.size();++i) values.push_back({i,2*i,3*i});
    gpu::DeviceArray<Vec3d> vectors,queries;
    vectors.upload(values);
    queries.upload({{.75,.25,.375},{-.75,.25,-.375},{2,2,2}});
    gpu::DeviceArray<surface::SurfaceSample3D> hits(queries.size());
    surface::querySurface(frame,view(queries),view(hits),{.25});
    const auto path=out/"wall.vtp";
    surface::writeSurfaceVtp(path,frame,ref,view(vectors));
    surface::writeSamplesVtp(out/"samples.vtp",view(queries),view(hits));
    surface::writeSamplesVtp(out/"empty.vtp",{},{});
    mesh::Attributes tags;
    tags.region_ids={0,UINT32_MAX};
    tags.source_face_ids={UINT64_MAX,42};
    surface::writeSurfaceVtp(out/"groups.vtp",frame,ref,{},tags);
    surface::writeSamplesVtp(out/"group_hits.vtp",view(queries),view(hits),{},tags);
    tags.source_face_ids.pop_back();
    reject([&]{surface::writeSurfaceVtp(path,frame,ref,{},tags);});
    reject([&]{surface::writeSamplesVtp(path,view(queries),view(hits),{},tags);});
    // All input errors are caught before truncating an existing file.
    reject([&]{surface::writeSurfaceVtp(path,frame,ref,view(vectors).first(1));});
    reject([&]{surface::writeSurfaceVtp(path,{},ref);});
    reject([&]{surface::writeSamplesVtp(path,view(queries),view(hits).first(1));});
    auto bad=frame;
    gpu::DeviceArray<unsigned> ids;
    ids.upload({1,1});
    bad.inputIds=ids.data();
    reject([&]{surface::writeSurfaceVtp(path,bad);});
}
