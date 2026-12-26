#include "FixedMotion3D.hpp"
#include "VtuReader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace octree;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class F>
double timed(F fn) {
    const auto start = Clock::now();
    fn();
    gpu::check(cudaDeviceSynchronize(), "complete pitch step");
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

template<class F>
void mustFail(F fn) {
    try { fn(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid motion accepted");
}

// Walk the common refinement without rasterizing the entire domain.
void compare(const OcTreeHostData& a, const OcTreeHostData& b, const GridGeometry& grid) {
    std::size_t i = 0, j = 0;
    while (i < a.codes.size() && j < b.codes.size()) {
        const auto x = lastDescendant(grid, a.codes[i], a.levels[i]);
        const auto y = lastDescendant(grid, b.codes[j], b.levels[j]);
        check(a.codes[i] <= y && b.codes[j] <= x, "different Morton coverage");
        check(a.zones[i] == b.zones[j], "zone mismatch");
        check((a.flags[i] & LeafSurface) == (b.flags[j] & LeafSurface), "CUT mismatch");
        if (a.zones[i] == mesh::CUT_ZONE) {
            check(a.codes[i] == b.codes[j] && a.levels[i] == b.levels[j], "CUT layout mismatch");
        }
        i += x <= y;
        j += y <= x;
    }
    check(i == a.codes.size() && j == b.codes.size(), "truncated layout");
}

// Moving just the lid changes the label of the stationary cavity. Checking
// only cells near the lid would leave a stale zone at the center.
void movingLid() {
    mesh::Geometry shell;
    for (int i=0;i<8;++i)
        shell.positions.push_back({i&1?.65:-.65,i&2?.65:-.65,i&4?.65:-.65});
    shell.triangles={{0,2,3},{0,3,1},{0,1,5},{0,5,4},{2,6,7},{2,7,3},
                     {0,4,6},{0,6,2},{1,3,7},{1,7,5}};
    mesh::Geometry lid{shell.positions,{{4,5,7},{4,7,6}}};
    const std::array bodies{shell,lid};
    for (bool local : {false,true}) for (bool inside : {false,true}) {
        MotionGrid3D cfg{{{-3,-2,-2},{4,2,2}},{1,1,1},inside?mesh::Vec3d{}:mesh::Vec3d{-2.8,1.8,1.8},
                         4,{{-.7,-.7,-.7},{3.99,.7,.7}},1};
        IbmMotion3D motion(cfg,bodies,local);
        for (double x : {0.,.45,3.32,0.}) {
            std::array<Pose3D,2> poses{};
            poses[1].translation.x=x;
            motion.updateBodies(poses);
            const auto& tree=motion.tree();
            const auto data=tree.download();
            const auto probe=tree.locateSeed(inside?mesh::Vec3d{-2.8,1.8,1.8}:mesh::Vec3d{});
            check(data.zones[probe]==(x==0?mesh::GEOM_ZONE:mesh::FLUID_ZONE),"stale cavity zone");
            if (inside || x>3) check(motion.partitionLeafCount()==tree.leafCount(),"missing global fallback");
            else check(motion.partitionLeafCount()<tree.leafCount(),"missed local partition");
        }
    }
}

void otherPoses(const mesh::Geometry& wall) {
    const Pose3D pose{{.25,0,0},{1,1,1},2*std::numbers::pi/3,{.125,.125,.125}};
    // A 120 degree turn about (1,1,1) cyclically permutes the axes.
    auto rotated = wall;
    transform(rotated,pose);
    for (std::size_t i = 0; i < wall.positions.size(); ++i) {
        const auto a = wall.positions[i], b = rotated.positions[i];
        check(std::abs(b.x-(a.z+.375)) < 1e-14 && std::abs(b.y-(a.x-.125)) < 1e-14 &&
              std::abs(b.z-(a.y+.125)) < 1e-14, "incorrect rigid transform");
    }
    MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}}, {.5,.5,.5}, {-.9,-.9,-.9}, 5,
                     motionEnvelope(wall,{pose}), 0};
    FixedMotion3D fixed(cfg,wall);
    fixed.updateDevice(pose);
    OcTreeData rebuilt(cfg.domain,cfg.root);
    surface::SurfaceData surface(rotated);
    rebuilt.refineToSurface(surface,cfg.level);
    rebuilt.balance();
    rebuilt.classifyZones(cfg.seed);
    compare(fixed.tree().download(),rebuilt.download(),rebuilt.grid());
    for (const unsigned layers : {0u,1u,3u}) {
        cfg.layers = layers;
        AdaptiveMotion3D local(cfg,wall);
        local.updateDevice(pose);
        rebuilt.refineCutLayers(surface,layers);
        rebuilt.classifyZones(cfg.seed);
        const auto actual = local.tree().download(), reference = rebuilt.download();
        compare(actual,reference,rebuilt.grid());
        check(actual.codes == reference.codes && actual.levels == reference.levels, "adaptive layer layout");
    }
    cfg.seed = rotated.positions.front();
    FixedMotion3D blocked(cfg,wall);
    mustFail([&] { blocked.updateDevice(pose); });
    mustFail([&] { blocked.deviceView(); });
}

void run(const mesh::Geometry& wall, const std::vector<Pose3D>& poses, Level level, int repeats) {
    const auto start = Clock::now();
    const MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}}, {.5,.5,.5}, {-.9,-.9,-.9}, level,
                          motionEnvelope(wall,poses), 2};
    FixedMotion3D motion(cfg,wall);
    gpu::check(cudaDeviceSynchronize(), "complete fixed setup");
    std::cerr << "setup_ms=" << std::chrono::duration<double,std::milli>(Clock::now()-start).count() << '\n';
    mustFail([&] { motion.deviceView(); });
    const auto view = motion.updateDevice(poses.front());
    const auto first = motion.tree().download();
    auto invalid = poses.front();
    invalid.translation.x = 3;
    mustFail([&] { motion.updateDevice(invalid); });
    invalid.axis = {};
    mustFail([&] { motion.updateDevice(invalid); });
    check(first.zones == motion.tree().download().zones, "rejected pose damaged frame");
    AdaptiveMotion3D adaptive(cfg,wall);
    std::cout << "repeat,frame,fixed_ms,rebuild_ms,fixed_cells,rebuild_cells,cut,zone_mismatches,adaptive_ms,adaptive_cells\n";
    for (int pass = -1; pass < repeats; ++pass) {
        const auto steps = pass < 0 ? std::size_t{1} : poses.size();
        for (std::size_t k = 0; k < steps; ++k) {
            const auto pose = poses[k];
            OcTreeData tree;
            ZoneStats stats;
            const auto rebuild = timed([&] {
                auto g = wall;
                transform(g,pose);
                surface::SurfaceData surface;
                surface.build(g,{},false);
                tree.buildBaseGrid(cfg.domain,cfg.root);
                tree.refineToSurface(surface,level);
                tree.balance();
                tree.refineCutLayers(surface,cfg.layers);
                stats = tree.classifyZones(cfg.seed);
            });
            const auto fixed = timed([&] {
                const auto current = motion.updateDevice(pose);
                check(current.codes == view.codes && current.levels == view.levels &&
                      current.count == view.count && current.zones, "changed fixed layout");
            });
            const auto local = timed([&] { adaptive.updateDevice(pose); });
            if (pass < 0) continue;
            const auto frame = motion.tree().download();
            check(first.codes == frame.codes && first.levels == frame.levels, "fixed topology changed");
            const auto reference = tree.download();
            const auto adapted = adaptive.tree().download();
            compare(frame, reference, tree.grid());
            compare(adapted, reference, tree.grid());
            check(adapted.codes == reference.codes && adapted.levels == reference.levels &&
                  adapted.zones == reference.zones, "adaptive tree does not match rebuild");
            check(stats.cutCount && stats.geomCount && stats.fluidCount, "empty zones");
            if (k == steps-1) check(frame.zones == first.zones, "cycle did not close");
            std::cout << pass << ',' << k << ',' << fixed << ',' << rebuild << ',' << view.count
                      << ',' << tree.leafCount() << ',' << stats.cutCount << ",0," << local << ','
                      << adapted.codes.size() << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 5, "usage: pitch3d wing.vtu poses.txt level repeats");
        const auto wall = mesh::readVtu(argv[1]).geometry;
        std::ifstream input(argv[2]);
        std::vector<octree::Pose3D> poses;
        double time, degrees;
        mesh::Vec3d offset;
        while (input >> time >> degrees >> offset.x >> offset.y >> offset.z) {
            poses.push_back({{.25,0,0},{0,0,1},degrees*(std::numbers::pi/180),offset});
        }
        check(poses.size() >= 5 && input.eof(), "invalid pitch data");
        movingLid();
        otherPoses(wall);
        const auto level = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
        check(level > 0 && level <= 255 && repeats > 0, "invalid pitch benchmark settings");
        run(wall, poses, level, repeats);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
