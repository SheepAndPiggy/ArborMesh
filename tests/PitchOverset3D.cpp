#include "OversetMotion3D.hpp"
#include "VtuReader.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace overset;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class F>
double timed(F fn) {
    const auto start = Clock::now();
    fn();
    gpu::check(cudaDeviceSynchronize(),"complete moving OverSet frame");
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

// Independent full search on the materialized current geometry. No previous
// IDs or samples go into this path. Compare every ordered receptor and donor.
void verifyLinks(const Motion3D& motion, const Background& bg, const std::vector<Block>& blocks) {
    const auto actual = motion.downloadConnections();
    const auto expected = connectivity(motion.tree(),bg,blocks);
    check(!actual.empty() && actual.size() == expected.size(),"wrong moving link count");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto& a = actual[i];
        const auto& b = expected[i];
        check(a.receiver.cell == b.receiver.cell && a.receiver.side == b.receiver.side &&
              a.donor == b.donor && a.receiver.cell != a.donor,"wrong cached donor");
    }
}

using Range = std::tuple<octree::MortonCode,octree::MortonCode,unsigned>;
std::vector<Range> regions(const octree::OcTreeData& tree, const Background& bg) {
    auto data = tree.download();
    std::vector<Range> out;
    for (std::size_t j = 0; j < bg.leaves.size(); ++j) {
        const auto i = bg.leaves[j];
        const auto code = data.codes[i];
        const auto last = octree::lastDescendant(tree.grid(),code,data.levels[i]);
        if (!out.empty() && std::get<1>(out.back())+1 == code && std::get<2>(out.back()) == bg.topBlock[j])
            std::get<1>(out.back()) = last;
        else out.emplace_back(code,last,bg.topBlock[j]);
    }
    return out;
}

void run(const Block& block, const std::vector<octree::Pose3D>& poses, int level, int repeats) {
    const octree::MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{-.9,-.9,-.9},
        static_cast<octree::Level>(level),octree::motionEnvelope(block.top.geometry,poses),2};
    Motion3D fixed(cfg,{block},false), local(cfg,{block},true);
    auto warm = local.updateDevice(poses.front(),false);
    check(!warm.links && !warm.linkCount,"unexpected automatic connectivity");
    fixed.updateDevice(poses.front());
    local.updateDevice(poses.front());
    std::size_t reused = 0;
    std::vector<Range> first;
    std::cout << "repeat,frame,fixed_ms,adaptive_ms,rebuild_ms,fixed_cells,adaptive_cells,rebuild_cells,"
                 "fixed_reused,adaptive_reused,samples,links\n";
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t k = 0; k < poses.size(); ++k) {
            const auto pose = poses[k];
            MotionView a,b;
            const auto tf = timed([&] { a = fixed.updateDevice(pose); });
            const auto ta = timed([&] { b = local.updateDevice(pose); });
            octree::OcTreeData tree;
            Background rebuilt;
            std::vector<Connection> links;
            const auto tr = timed([&] {
                auto current = block;
                octree::transform(current.top.geometry,pose);
                octree::transform(current.wall.geometry,pose);
                mesh::Geometry volume;
                volume.positions.swap(current.volume.points);
                octree::transform(volume,pose);
                volume.positions.swap(current.volume.points);
                const std::vector<Block> blocks{std::move(current)};
                tree.buildOversetGrid(cfg.domain,cfg.root);
                const auto region = refine::RefineRegion::box({cfg.domain.min,cfg.domain.max},cfg.level,
                                                             refine::RefineMode::Surface);
                rebuilt = generate(tree,blocks,{cfg.seed},{unsigned(level),0,2},nullptr,{region});
                links = connectivity(tree,rebuilt,blocks);
            });
            const auto fixedBg = fixed.downloadBackground(), localBg = local.downloadBackground();
            const auto posed = local.downloadBlocks();
            verifyLinks(fixed,fixedBg,posed);
            verifyLinks(local,localBg,posed);
            const auto reference = regions(tree,rebuilt);
            check(regions(fixed.tree(),fixedBg) == reference,"fixed active or Top volume mismatch");
            check(regions(local.tree(),localBg) == reference,"adaptive active or Top volume mismatch");
            if (!k) first = reference;
            if (k+1 == poses.size()) check(first == reference,"cycle not closed");
            if (k) reused += b.reusedSamples;
            check(b.reusedSamples <= b.totalSamples && a.reusedSamples <= a.totalSamples,"invalid reuse count");
            check(!links.empty(),"missing rebuilt links");
            std::cout << repeat << ',' << k << ',' << tf << ',' << ta << ',' << tr << ','
                      << a.backgroundCount+a.nearCount << ',' << b.backgroundCount+b.nearCount << ','
                      << rebuilt.leaves.size()+block.volume.types.size() << ',' << a.reusedSamples << ','
                      << b.reusedSamples << ',' << b.totalSamples << ',' << b.linkCount << '\n';
        }
    }
    check(reused > 0,"no donor reuse while moving");
}
}

int main(int argc, char** argv) {
    try {
        check(argc == 4,"usage: pitch_overset3d directory level repeats");
        const std::filesystem::path dir(argv[1]);
        const overset::Block block{mesh::readVtu((dir/"wall.vtu").string()),overset::readVolume(dir/"volume.vtu"),
                                   mesh::readVtu((dir/"top.vtu").string())};
        std::ifstream file(dir/"poses.txt");
        std::vector<octree::Pose3D> poses;
        double t, degrees;
        mesh::Vec3d translation;
        while (file >> t >> degrees >> translation.x >> translation.y >> translation.z) {
            poses.push_back({{.25,0,0},{0,0,1},degrees*(std::numbers::pi/180),translation});
        }
        check(poses.size() >= 5 && file.eof(),"bad pitch data");
        run(block,poses,std::stoi(argv[2]),std::stoi(argv[3]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
