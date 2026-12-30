#pragma once
#include "AdaptiveMotion2D.hpp"
#include "CheckBackground.hpp"
#include "CutOutput2D.hpp"
#include "MotionCollection.hpp"
#include <type_traits>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>

namespace {
struct TimedPose {
    double time;
    mesh2d::Pose2D pose;
};

std::vector<TimedPose> readMotion(const std::string& path, mesh2d::Vec2 pivot) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read motion file: "+path);
    std::vector<TimedPose> poses;
    std::string line;
    while (std::getline(file,line)) {
        std::istringstream row(line.substr(0,line.find('#')));
        row >> std::ws;
        if (row.eof()) continue;
        double t, degrees, dx, dy;
        std::string extra;
        if (!(row >> t >> degrees >> dx >> dy) || (row >> extra) ||
            !(std::isfinite(t) && std::isfinite(degrees) && std::isfinite(dx) && std::isfinite(dy)) ||
            (!poses.empty() && t<=poses.back().time))
            throw std::invalid_argument("Motion rows require increasing time, angle (degrees), dx, dy");
        poses.push_back({t,{pivot,degrees*(std::numbers::pi/180),{dx,dy}}});
    }
    if (!file.eof() || poses.empty()) throw std::runtime_error("Empty or unreadable motion file");
    return poses;
}

template<class Grid>
void runMotion(mesh2d::MotionGrid config, const std::vector<TimedPose>& poses,
               const mesh2d::Geometry& wall, const mesh2d::OversetInput* blocks,
               const std::filesystem::path& directory, bool distance, bool tecplot, unsigned exportEvery,
               bool checkBackground,bool cutFaces,const std::string& edgeRegions) {
    using namespace mesh2d;
    if (std::filesystem::exists(directory) && !std::filesystem::is_empty(directory))
        throw std::invalid_argument("Motion output must be a new or empty directory");
    const auto& boundary = blocks ? blocks->top : wall;
    auto& box = config.envelope;
    box = {config.domain.max,config.domain.min};
    for (const auto& step : poses) {
        auto g = boundary;
        transform(g,step.pose);
        for (const auto& ring : g.loops) for (auto p : ring) {
            box.lo = {std::min(box.lo.x,p.x),std::min(box.lo.y,p.y)};
            box.hi = {std::max(box.hi.x,p.x),std::max(box.hi.y,p.y)};
        }
    }
    constexpr bool adaptive = std::is_same_v<Grid,AdaptiveMotion2D>;
    auto grid = blocks ? Grid(config,*blocks) : Grid(config,wall);
    std::optional<SurfaceData> reference;
    if (distance || cutFaces) reference.emplace(wall);
    mesh_io::CutOutput2D contacts;
    if (cutFaces) contacts.readRegions(edgeRegions,reference->hostSegments().size());
    const bool device=exportEvery || checkBackground || cutFaces;
    std::filesystem::create_directories(directory);
    motion_io::Collection pvd(directory/"motion.pvd",true);
    std::ofstream log(directory/"steps.csv");
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log << std::setprecision(17) << "frame,time,update_ms,";
    if constexpr (adaptive) {
        log << "leaves,cells,splits,merges,retained,links,reused_links,cached_edges,searched_edges";
        if (config.sizing) log << ",size_queries,certified,outside,sizing_roots,bounded";
        log << '\n';
    }
    else log << "changed,exposed,links\n";
    for (std::size_t i=0;i<poses.size();++i) {
        const auto& step = poses[i];
        const auto start = std::chrono::steady_clock::now();
        double diagnostics=0;
        if (device) {
            const auto frame=grid.updateDevice(step.pose);
            if (checkBackground) {
                const auto before=std::chrono::steady_clock::now();
                mesh_io::checkBackground(frame.leaves,"frame_"+std::to_string(i));
                diagnostics=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count();
            }
            if (exportEvery && i%exportEvery && i+1<poses.size()) continue;
        }
        const auto& frame = device ? grid.download() : grid.update(step.pose);
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()-diagnostics;
        const auto name = "frame_"+std::to_string(i);
        const auto prefix = (directory/name).string();
        auto write = [&](const Mesh& mesh) {
            mesh.writeVtu(prefix+".vtu");
            if (tecplot) mesh.writeTecplot(prefix+".dat");
        };
        if (cutFaces) contacts.save(prefix,grid.deviceView().leaves,reference->view(),step.pose);
        if (distance) {
            // Query the reference wall in body coordinates; its LBVH stays fixed.
            auto output = frame.mesh;
            Geometry local{{output.points}};
            const auto& p = step.pose;
            transform(local,{p.pivot+p.translation,-p.radians,p.translation*(-1)});
            output.pointDistance = reference->signedDistances(local.loops.front());
            write(output);
        } else write(frame.mesh);
        if (blocks) frame.writeLinks(prefix+"_links.csv");
        if (config.periodic!=quadtree::PeriodicAxes::None)
            frame.mesh.writePeriodic(prefix+"_periodic.csv",config.periodic);
        log << i << ',' << step.time << ',' << ms << ',';
        if constexpr (adaptive) {
            const auto& stats = grid.stats();
            log << grid.layout().codes.size() << ',' << frame.mesh.quads.size() << ','
                << stats.splits << ',' << stats.merges << ',' << stats.retained << ','
                << frame.links.size() << ',' << stats.reusedLinks << ',' << stats.cachedEdges << ','
                << stats.searchedEdges;
            if (config.sizing) {
                const auto work=grid.sizeWork();
                log<<','<<work.queries<<','<<work.reused<<','<<work.outside<<','<<work.roots<<','<<work.bounded;
            }
            log<<'\n';
        } else {
            log << grid.changedCells().size() << ',' << grid.exposedCells().size()
                << ',' << frame.links.size() << '\n';
        }
        log.flush();
        pvd.add(step.time,name+".vtu");
    }
    pvd.close();
    log.close();
    std::cout << (adaptive ? "Final adaptive background: " : "Fixed background: ") << grid.layout().codes.size() << " leaves, "
              << poses.size() << " frames, " << (directory/"motion.pvd") << '\n';
}
}
