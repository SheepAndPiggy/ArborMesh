#include "FixedMotion3D.hpp"
#include "VtuReader.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace octree;
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

__global__ void sample(feature::SizeFieldView field, OcTreeDeviceView view, double* values,
                       double c, double s) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= view.count) return;
    const auto box = cellBox(view.grid,view.codes[i],view.levels[i]);
    double p[3];
    for (int a=0; a<3; ++a) p[a] = (box.lo[a]+box.hi[a])*.5;
    const double x = p[0]-.25, y = p[1];
    p[0] = .25+c*x+s*y;
    p[1] = -s*x+c*y;
    values[i] = field.at(p);
}

std::vector<double> evaluate(feature::SizeFieldView field, const OcTreeData& tree, double angle=0) {
    gpu::DeviceArray<double> values(tree.leafCount());
    sample<<<(tree.leafCount()+127)/128,128>>>(field,tree.deviceView(),values.data(),std::cos(angle),std::sin(angle));
    gpu::check(cudaGetLastError(),"sample dynamic sizing");
    return values.download();
}

void gapTest() {
    mesh::Geometry panel;
    panel.positions = {{-.75,-.5,0},{.75,-.5,0},{0,1,0}};
    panel.triangles = {{0,1,2}};
    const std::array<mesh::Geometry,2> walls{panel,panel};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.8,-1.8,-1.8},6,
                     {{-.8,-.6,-.5},{.8,1.1,.5}},0,feature::SizeFieldOptions{20,4,1.8,45}};
    for (bool adaptive : {false,true}) {
        IbmMotion3D moving(cfg,walls,adaptive);
        std::size_t initial = 0;
        for (const double gap : {.8,.2,.8}) {
            std::array<Pose3D,2> poses{};
            poses[0].translation.z = -gap/2;
            poses[1].translation.z = gap/2;
            const auto view = moving.updateBodies(poses);
            const auto field = moving.sizeField();
            const auto stats = moving.contactStats();
            check(stats.rays==4 && stats.searched<=4 && stats.reusedSelf==4,"wrong contact counters");
            double h[2];
            gpu::check(cudaMemcpy(h,field.gapH,sizeof(h),cudaMemcpyDeviceToHost),"read changing gap");
            for (const auto v : h) check(std::abs(v-gap/4)<1.e-10,"stale inter-body gap");
            if (!initial) initial = view.count;
            if (!adaptive || gap==.8) check(initial==view.count,"layout drift");
            else check(view.count>initial,"closing gap did not refine");
        }
    }
}

void vertexInput() {
    mesh::Geometry patch;
    patch.positions={{0,0,0},{.7,0,0},{0,.7,0},{.1,.1,.7}};
    patch.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.7,-1.7,-1.7},5,
                     {{-1.5,-1.5,-1.5},{1.5,1.5,1.5}},2,feature::SizeFieldOptions{20,4,1.6,45}};
    for (bool adaptive : {false,true}) {
        IbmMotion3D motion(cfg,patch,adaptive);
        gpu::DeviceArray<mesh::Vec3d> input;
        const Pose3D pose{{.25,0,0},{1,2,3},.19,{.08,.06,-.15}};
        for (double x : {.25,-.35,-.35,.1}) {
            auto geometry=patch;
            geometry.positions[3].x=x;
            geometry.positions[2].z=x*x;
            input.upload(geometry.positions);
            const VertexFrame3D frame{{input.data(),input.size()},pose,VertexMemory::Device};
            motion.updateVertices({&frame,1});
            const auto active=motion.tree().download();
            const feature::SizeField cold(motion.sizeField().bvh,1./16,1,*cfg.sizing);
            const auto u=evaluate(motion.sizeField(),motion.tree()), v=evaluate(cold.view(),motion.tree());
            for (std::size_t i=0;i<u.size();++i)
                check(std::abs(u[i]-v[i])<1.e-10,"deformed field mismatch");
            transform(geometry,pose);
            IbmMotion3D fresh(cfg,geometry,adaptive);
            fresh.updateDevice({});
            const auto ref=fresh.tree().download();
            check(active.codes==ref.codes && active.levels==ref.levels && active.zones==ref.zones,
                  "deformed mesh mismatch");
        }
        auto bad=patch.positions;
        bad[1]=bad[2];
        const VertexFrame3D invalid{bad};
        bool rejected=false;
        try { motion.updateVertices({&invalid,1}); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"degenerate triangle accepted");
        rejected=false;
        try { motion.deviceView(); } catch (const std::logic_error&) { rejected=true; }
        check(rejected,"invalid IBM frame remained readable");
        motion.updateDevice({});
        const auto ref=motion.tree().download();
        const VertexFrame3D restore{patch.positions};
        motion.updateVertices({&restore,1});
        check(motion.tree().download().zones==ref.zones,"stale deformed geometry after rigid frame");
        rejected=false;
        try { motion.updateBodies({}); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"missing IBM pose accepted");
        check(motion.tree().download().zones==ref.zones,"early rejection damaged valid IBM grid");
        motion.updateVertices({&restore,1});
        check(motion.tree().download().zones==ref.zones,"IBM motion did not recover");
    }
}

void changingCompetitor() {
    mesh::Geometry panel;
    panel.positions={{-.4,-.4,0},{.4,-.4,0},{0,.8,0}};
    panel.triangles={{0,1,2}};
    // A stationary two-sided part faces two independent moving sheets.
    // The closer foreign candidate swaps, then leaves the intrinsic
    // thickness as the first constraint. All reference planes overlap.
    auto pair=panel;
    for (auto p:panel.positions) { p.z=.6; pair.positions.push_back(p); }
    pair.triangles.push_back({3,5,4});
    const std::array walls{pair,panel,panel};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.7,-1.7,-1.7},6,
                     {{-1.6,-1.6,-1.6},{1.6,1.6,1.6}},1,feature::SizeFieldOptions{20,4,2,45}};
    IbmMotion3D motion(cfg,walls,true);
    for (const auto z : std::array<std::array<double,2>,5>{{{.2,.45},{.48,.17},{1.4,-1.1},{.48,.17},{.2,.45}}}) {
        std::array<Pose3D,3> poses{};
        poses[1].translation.z=z[0];
        poses[2].translation.z=z[1];
        motion.updateBodies(poses);
        const auto field=motion.sizeField();
        const feature::SizeField cold(field.bvh,field.hMin,field.hMax,*cfg.sizing);
        const auto actual=evaluate(field,motion.tree()), full=evaluate(cold.view(),motion.tree());
        for (std::size_t i=0;i<actual.size();++i)
            check(std::abs(actual[i]-full[i])<1e-10,"stale competing contact");
    }
}

void grazingWitness() {
    mesh::Geometry panel, lip;
    panel.positions={{-.3,-.3,0},{.3,-.3,0},{0,.6,0}};
    lip.positions={{.6,-.5,0},{.6,.5,0},{.8,0,-.1}};
    panel.triangles=lip.triangles={{0,1,2}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.8,-1.8,-1.8},5,
                     {{-1,-1,-1},{1,1,1}},1,feature::SizeFieldOptions{20,4,1.5,45}};
    IbmMotion3D motion(cfg,std::array{panel,lip},true);
    // A tiny height makes the sphere far larger than the domain, even
    // though the active chord is short. The same lip then crosses the plane.
    for (const double z : {2.e-12,1.e-12,-1.e-12,0.,2.e-12}) {
        lip.positions[0].z=lip.positions[1].z=z;
        const std::array frame{VertexFrame3D{panel.positions},VertexFrame3D{lip.positions}};
        motion.updateVertices(frame);
        const auto view=motion.sizeField();
        const feature::SizeField cold(view.bvh,view.hMin,view.hMax,*cfg.sizing);
        double a[2], b[2];
        gpu::check(cudaMemcpy(a,view.gapH,sizeof(a),cudaMemcpyDeviceToHost),"moving grazing gap");
        gpu::check(cudaMemcpy(b,cold.view().gapH,sizeof(b),cudaMemcpyDeviceToHost),"reference grazing gap");
        for (int i=0;i<2;++i) check(std::abs(a[i]-b[i])<1e-12,"grazing witness mismatch");
        if (z>0) check(a[0]<.2,"grazing constraint discarded");
    }
}

void layerRepair() {
    mesh::Geometry original;
    original.positions={{-.83,-.64,-.19},{.76,-.51,-.08},{.17,.72,-.14},{-.32,.28,.27}};
    original.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    for (const unsigned layers : {0u,1u,2u,4u}) {
        MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.7,-1.7,-1.7},6,
                         {{-1.5,-1.5,-1.5},{1.5,1.5,1.5}},layers,
                         feature::SizeFieldOptions{20,4,layers==1 ? 1.5 : 2.6,45}};
        IbmMotion3D motion(cfg,original,true);
        for (double shift : {.04,.43,-.29,.04}) {
            auto shape=original;
            for (auto& p:shape.positions) { p.x+=shift; p.z*=1.+1.4*shift; }
            const VertexFrame3D frame{shape.positions};
            motion.updateVertices({&frame,1});
            const surface::SurfaceData surface(shape);
            const feature::SizeField field(surface,1./32,1,*cfg.sizing);
            OcTreeData cold(cfg.domain,cfg.root);
            do {
                cold.refineToSizeField(surface,field,cfg.level);
            } while (cold.refineCutLayers(surface,layers).splitCount);
            cold.classifyZones(cfg.seed);
            const auto a=motion.tree().download(), b=cold.download();
            check(a.codes==b.codes && a.levels==b.levels && a.flags==b.flags && a.zones==b.zones,
                  "incremental field or CUT layers differ from cold mesh");
        }
    }
}

void rotatedCap() {
    // All vertices lie on one reference support plane, but rotating more
    // than two rows can move a fourth point a few ulps off a triangle.
    mesh::Geometry sheet;
    for (unsigned k=0;k<=6;++k) for (unsigned j=0;j<=4;++j) {
        sheet.positions.push_back({.004,(int(j)-2)*.00548,.05*(int(k)-3)});
        if (j && k) {
            const unsigned i=5*k+j;
            sheet.triangles.push_back({i-6,i-5,i});
            sheet.triangles.push_back({i-6,i,i-1});
        }
    }
    MotionGrid3D cfg{{{-1,-1,-1},{1,1,1}},{.5,.5,.5},{-.9,-.9,-.9},8,
                     {{-.7,-.7,-.5},{.7,.7,.5}},0,feature::SizeFieldOptions{20,4,1.5,45}};
    IbmMotion3D motion(cfg,std::array{sheet,sheet},true);
    bool sawGrazing=false;
    for (const double angle : {0.,.047,.1,-.047,.19,0.}) {
        std::array<Pose3D,2> poses{{{{.25,0,0},{0,0,1},angle,{.024,-.44,0}},
                                    {{0,0,0},{1,2,3},-angle,{0,.46,0}}}};
        motion.updateBodies(poses);
        const auto v=motion.sizeField();
        const feature::SizeField full(v.bvh,v.hMin,v.hMax,*cfg.sizing);
        std::vector<double> a(v.bvh.triangleCount),b(a.size());
        gpu::check(cudaMemcpy(a.data(),v.gapH,a.size()*sizeof(double),cudaMemcpyDeviceToHost),"cap sizing");
        gpu::check(cudaMemcpy(b.data(),full.view().gapH,b.size()*sizeof(double),cudaMemcpyDeviceToHost),"cold cap");
        for (unsigned i=0;i<a.size();++i)
            check(std::abs(a[i]-b[i])<1.e-10,"stale support-plane constraint");
        for (const auto& ball:full.medialBalls().download())
            sawGrazing |= ball.radius>1.e8 && ball.contactDistance<.1;
    }
    check(sawGrazing,"missing grazing cap fixture");
}

void alternatingShapes() {
    mesh::Geometry wall;
    wall.positions={{-.3,-.21,-.18},{.32,-.25,-.18},{.1,.19,-.1},{.07,.09,.28}};
    wall.triangles={{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    MotionGrid3D cfg{{{-2,-2,-2},{2,2,2}},{1,1,1},{-1.8,-1.8,-1.8},5,
                     {{-1.5,-1.5,-1.5},{1.5,1.5,1.5}},2,feature::SizeFieldOptions{20,4,1.6,45}};
    cfg.sizing->stableContacts=true;
    IbmMotion3D motion(cfg,std::array{wall,wall},true);
    for (int k=0;k<10;++k) {
        auto a=wall.positions, b=a;
        a[1].z+=k<4 ? .09 : .002*k;
        b[3].x+=k<4 ? .015*k : k<8 ? -.1 : .09*k-.75;
        const std::array frame{
            VertexFrame3D{a,{{},{0,0,1},.013*k,{-.55,.02*k,0}}},
            VertexFrame3D{b,{{},{1,2,3},-.027*k,{.6,-.01*k,0}}}};
        motion.updateVertices(frame);
        const bool reusable=k==2 || k==3 || k==6 || k==7;
        check((motion.contactStats().reusedSelf>0)==reusable,"incorrect per-body cache lifetime");
        const auto v=motion.sizeField();
        const feature::SizeField full(v.bvh,v.hMin,v.hMax,*cfg.sizing,v.tieOrder);
        const auto x=evaluate(v,motion.tree()), y=evaluate(full.view(),motion.tree());
        for (unsigned j=0;j<x.size();++j)
            check(std::abs(x[j]-y[j])<1.e-10,"stale stationary-block size");
    }
}

void pitch(const mesh::Geometry& wall, unsigned level, unsigned steps) {
    std::vector<Pose3D> poses;
    for (unsigned i=0; i<=steps; ++i) {
        const double theta = 2*std::numbers::pi*i/steps;
        const double angle = (2*i)%steps == 0 ? 0 : std::sin(theta)*std::numbers::pi/18;
        poses.push_back({{.25,0,0},{0,0,1},angle,{}});
    }
    MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{-.9,-.9,-.9},Level(level),
                     motionEnvelope(wall,poses),2,feature::SizeFieldOptions{20,4,1.5,45}};
    AdaptiveMotion3D motion(cfg,wall);
    const surface::SurfaceData original(wall);
    const feature::SizeField anchor(original,std::ldexp(.5,1-int(level)),.5,*cfg.sizing);
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](auto t) {
        gpu::check(cudaDeviceSynchronize(),"finish dynamic sizing");
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    };
    std::cout << "frame,adaptive_ms,rebuild_ms,cells,reference_cells,rigid_error,rebuild_delta\n";
    for (unsigned i=0; i<poses.size(); ++i) {
        auto start = Clock::now();
        motion.updateDevice(poses[i]);
        const auto local = elapsed(start);
        start = Clock::now();
        auto g = wall;
        transform(g,poses[i]);
        surface::SurfaceData surface(g);
        OcTreeData reference(cfg.domain,cfg.root);
        feature::SizeField cold(surface,std::ldexp(.5,1-int(level)),.5,*cfg.sizing);
        reference.refineToSizeField(surface,cold,cfg.level);
        while (reference.refineCutLayers(surface,cfg.layers).splitCount)
            reference.refineToSizeField(surface,cold,cfg.level);
        reference.classifyZones(cfg.seed);
        const auto rebuild = elapsed(start);
        const auto a = motion.tree().download(), b = reference.download();
        const auto u = evaluate(motion.sizeField(),motion.tree());
        const auto v = evaluate(cold.view(),motion.tree());
        const auto w = evaluate(anchor.view(),motion.tree(),poses[i].radians);
        double error = 0, delta = 0;
        for (std::size_t j=0; j<u.size(); ++j) {
            check(std::isfinite(u[j]) && std::isfinite(v[j]) && std::isfinite(w[j]),"invalid target");
            error = std::max(error,std::abs(u[j]-w[j]));
            delta = std::max(delta,std::abs(u[j]-v[j]));
        }
        std::cout << i << ',' << local << ',' << rebuild << ',' << u.size() << ',' << b.codes.size()
                  << ',' << error << ',' << delta << '\n';
        check(error<1.e-10,"moving sizes violate rigid invariance");
        check(a.codes==b.codes && a.levels==b.levels && a.zones==b.zones,"moving layout differs from rebuild");
    }
}
}

int main(int argc, char** argv) {
    try {
        gapTest();
        changingCompetitor();
        grazingWitness();
        layerRepair();
        rotatedCap();
        alternatingShapes();
        vertexInput();
        if (argc==4) {
            const auto level = std::stoul(argv[2]), steps = std::stoul(argv[3]);
            check(level>0 && level<=22 && steps>0 && steps<UINT32_MAX,"invalid pitch settings");
            pitch(mesh::readVtu(argv[1]).geometry,level,steps);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
