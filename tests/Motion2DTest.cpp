#include "AdaptiveMotion2D.hpp"
#include "VolumeMesh.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace mesh2d;
using Clock = std::chrono::steady_clock;
using quadtree::HostData;
using quadtree::QuadTreeData;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Compare the two complete partitions on their common Morton refinement.
void compare(const FixedMotion2D& motion, const OversetMesh& frame,
             const QuadTreeData& tree, const OversetMesh& rebuilt, bool fixed, double& error) {
    const auto& a = motion.layout();
    const auto b = tree.download();
    if (fixed) require(a.codes==b.codes && a.levels==b.levels, "fixed layout changed");
    std::size_t i=0, j=0;
    while (i<a.codes.size() && j<b.codes.size()) {
        require(a.zones[i]==b.zones[j] && a.flags[i]==b.flags[j], "zone or CUT mismatch");
        const auto x = quadtree::lastDescendant(tree.grid(),a.codes[i],a.levels[i]);
        const auto y = quadtree::lastDescendant(tree.grid(),b.codes[j],b.levels[j]);
        if (x<=y) ++i;
        if (y<=x) ++j;
    }
    require(i==a.codes.size() && j==b.codes.size(), "domain mismatch");
    const auto& m = frame.mesh;
    if (m.oversetState.empty()) {
        if (fixed) require(m.quads==rebuilt.mesh.quads && m.zones==rebuilt.mesh.zones, "IBM mismatch");
        return;
    }
    // Static OverSet omits inactive cells. Compare links in fixed IDs.
    std::vector<unsigned> ids;
    for (std::size_t k=0; k<b.codes.size(); ++k) {
        if (b.zones[k]==mesh::GEOM_ZONE) continue;
        const auto id = std::lower_bound(a.codes.begin(),a.codes.end(),b.codes[k])-a.codes.begin();
        ids.push_back(id);
        if (fixed || b.zones[k]==mesh::CUT_ZONE) {
            require(id < std::ptrdiff_t(a.codes.size()) && a.codes[id]==b.codes[k] &&
                    a.levels[id]==b.levels[k], "interface geometry mismatch");
        }
    }
    for (std::size_t k=a.codes.size(); k<m.quads.size(); ++k) ids.push_back(k);
    require(ids.size()==rebuilt.mesh.quads.size(), "near-wall count mismatch");
    if (fixed) for (std::size_t k=0; k<ids.size(); ++k) {
        const auto id = ids[k];
        require(m.oversetState[id]==rebuilt.mesh.oversetState[k] &&
                m.blockId[id]==rebuilt.mesh.blockId[k], "OverSet state mismatch");
        for (int p=0;p<4;++p)
            require(length(m.points[m.quads[id][p]]-rebuilt.mesh.points[rebuilt.mesh.quads[k][p]])<1e-12,
                    "quad geometry mismatch");
    }
    require(frame.links.size()==rebuilt.links.size(), "span count mismatch");
    for (std::size_t k=0;k<frame.links.size();++k) {
        const auto &u=frame.links[k], &v=rebuilt.links[k];
        require(u.receiver==ids.at(v.receiver) && u.edge==v.edge && u.donor==ids.at(v.donor),
                "donor or receiver mismatch");
        error = std::max({error,std::abs(u.begin-v.begin),std::abs(u.end-v.end)});
        Vec2 p{};
        double sum = 0;
        for (int c=0;c<4;++c) {
            error = std::max(error,std::abs(u.weights[c]-v.weights[c]));
            p = p+m.points[m.quads[u.donor][c]]*u.weights[c];
            sum += u.weights[c];
        }
        const auto q = m.quads[u.receiver];
        const auto t = (u.begin+u.end)/2;
        const auto mid = m.points[q[u.edge]]*(1-t)+m.points[q[(u.edge+1)%4]]*t;
        require(std::abs(sum-1)<1e-12 && length(mid-p)<1e-10, "linear reconstruction failed");
        require(error<1e-10, "interpolation mismatch");
    }
}

void compareLocal(const HostData& layout, const OversetMesh& local, const QuadTreeData& tree,
                  const OversetMesh& rebuilt, double& error) {
    const auto ref=tree.download();
    if (layout.codes!=ref.codes || layout.levels!=ref.levels) {
        std::cerr<<"local "<<layout.codes.size()<<" ref "<<ref.codes.size()<<'\n';
        for (std::size_t i=0;i<std::min(layout.codes.size(),ref.codes.size());++i) {
            if (layout.levels[i]==ref.levels[i] && layout.codes[i]==ref.codes[i]) continue;
            const auto box=quadtree::cellBox(tree.grid(),layout.codes[i],layout.levels[i]);
            std::cerr<<"mismatch "<<i<<" x "<<box.lo.x<<" y "<<box.lo.y<<" level "
                     <<int(layout.levels[i])<<" vs "<<int(ref.levels[i])<<'\n';
            break;
        }
        throw std::runtime_error("local topology mismatch");
    }
    require(layout.flags==ref.flags && layout.zones==ref.zones,"local partition mismatch");
    const auto& a=local.mesh;
    const auto& b=rebuilt.mesh;
    require(a.quads==b.quads && a.zones==b.zones && a.levels==b.levels &&
            a.blockId==b.blockId && a.oversetState==b.oversetState && a.boundaryMask==b.boundaryMask &&
            a.points.size()==b.points.size(),"local mesh mismatch");
    for (std::size_t i=0;i<a.points.size();++i)
        require(length(a.points[i]-b.points[i])<=1e-12,"local point mismatch");
    require(local.links.size()==rebuilt.links.size(),"local link count mismatch");
    for (std::size_t i=0;i<local.links.size();++i) {
        const auto &x=local.links[i], &y=rebuilt.links[i];
        require(x.receiver==y.receiver && x.edge==y.edge && x.donor==y.donor,"local donor mismatch");
        error=std::max({error,std::abs(x.begin-y.begin),std::abs(x.end-y.end)});
        for (unsigned j=0;j<4;++j) error=std::max(error,std::abs(x.weights[j]-y.weights[j]));
    }
    require(error<1e-10,"local weight mismatch");
}

void run(const std::filesystem::path& dir, bool overset, unsigned level, int repeats, unsigned layers) {
    const MotionGrid cfg{{{-1.5,-1.5},{2.5,1.5}}, {.25,.25}, {-1,1},
                         static_cast<quadtree::Level>(level), {{-.15,-.34},{1.15,.34}}, layers};
    const auto wall = readGeometry((dir/"wall.xy").string());
    const OversetInput blocks({(dir/"layers.xy").string()});
    std::ifstream poses(dir/"poses.txt");
    std::vector<Pose2D> path;
    double time, angle, dx, dy;
    while (poses>>time>>angle>>dx>>dy)
        path.push_back({{.25,0},angle*(std::numbers::pi/180),{dx,dy}});
    require(path.size()>=5,"missing trajectory");
    std::ofstream csv(dir/(overset ? "overset.csv" : "ibm.csv"));
    csv << "repeat,frame,setup_ms,update_ms,fixed_ms,adaptive_ms,fixed_cells,adaptive_cells,"
           "changed,exposed,links,max_error,local_setup_ms,local_ms,local_cells,local_output,"
           "fixed_output,rebuilt_output,splits,merges,retained,reused_links,cached_edges,"
           "searched_edges,local_error,fixed_active,local_active\n";
    // Warm up CUDA and all update/rebuild paths before collecting timings.
    for (int rep=-1; rep<repeats; ++rep) {
        auto start = Clock::now();
        auto motion = overset ? FixedMotion2D(cfg,blocks) : FixedMotion2D(cfg,wall);
        const double setup = elapsed(start);
        start = Clock::now();
        auto local = overset ? AdaptiveMotion2D(cfg,blocks) : AdaptiveMotion2D(cfg,wall);
        const double localSetup = elapsed(start);
        std::vector<std::uint8_t> prev;
        HostData previousLayout;
        const auto frames = rep<0 ? 2u : path.size();
        for (std::size_t step=0;step<frames;++step) {
            const auto& pose = path[step];
            start = Clock::now();
            const auto& frame = motion.update(pose);
            const double update = elapsed(start);
            start = Clock::now();
            const auto& adapted = local.update(pose);
            const double localTime=elapsed(start);
            const auto& now=local.layout();
            if (step) {
                require(previousLayout.codes.size()+3*local.stats().splits ==
                        now.codes.size()+3*local.stats().merges,"unbalanced split/merge count");
                std::size_t kept=0;
                for (std::size_t i=0;i<now.codes.size();++i) {
                    const auto j=local.previousIds().at(i);
                    if (j==UINT32_MAX) continue;
                    require(previousLayout.codes.at(j)==now.codes[i] &&
                            previousLayout.levels.at(j)==now.levels[i],"stale leaf ID");
                    ++kept;
                }
                require(kept==local.stats().retained,"retained count mismatch");
            }
            previousLayout=now;
            require(local.stats().reusedLinks<=adapted.links.size(),"invalid link statistics");
            double localError=0;
            std::size_t output=0;
            const auto& zones = motion.layout().zones;
            if (step) {
                std::vector<unsigned> diff, exposed;
                for (unsigned i=0;i<zones.size();++i) if (prev[i]!=zones[i]) {
                    diff.push_back(i);
                    if (prev[i]==mesh::GEOM_ZONE) exposed.push_back(i);
                }
                require(diff==motion.changedCells() && exposed==motion.exposedCells(),"incorrect state transition");
            }
            prev = zones;
            double error = 0, timings[2]{};
            std::size_t adaptive = 0;
            for (bool fixed : {true,false}) {
                start = Clock::now();
                Geometry moved;
                std::optional<OversetInput> input;
                if (overset) {
                    input = blocks;
                    transform(*input,pose);
                } else {
                    moved = wall;
                    transform(moved,pose);
                }
                const SurfaceData surface(overset ? input->top : moved);
                QuadTreeData tree(cfg.domain,cfg.root);
                if (fixed) tree.refineRegions(surface,{motionRegion(cfg,tree.grid())});
                else {
                    tree.refineToSurface(surface,cfg.level);
                    tree.refineCutLayers(surface,cfg.layers);
                    adaptive = tree.leafCount();
                }
                tree.classifyZones(cfg.seed);
                OversetMesh ref;
                if (overset) ref=assembleOverset(*input,tree);
                else ref.mesh=makeMesh(tree);
                timings[fixed] = elapsed(start);
                if (!fixed) {
                    compareLocal(local.layout(),adapted,tree,ref,localError);
                    output=ref.mesh.quads.size();
                }
                compare(motion,frame,tree,ref,fixed,error);
            }
            if (rep>=0) csv << rep << ',' << step << ',' << setup << ',' << update << ','
                << timings[1] << ',' << timings[0] << ',' << zones.size() << ',' << adaptive << ','
                << motion.changedCells().size() << ',' << motion.exposedCells().size() << ','
                << frame.links.size() << ',' << error << ',' << localSetup << ',' << localTime << ','
                << local.layout().codes.size() << ',' << adapted.mesh.quads.size() << ',' << frame.mesh.quads.size()
                << ',' << output << ',' << local.stats().splits << ',' << local.stats().merges << ','
                << local.stats().retained << ',' << local.stats().reusedLinks << ',' << local.stats().cachedEdges << ',' << local.stats().searchedEdges
                << ',' << localError << ','
                << frame.mesh.quads.size()-std::count(zones.begin(),zones.end(),mesh::GEOM_ZONE) << ','
                << adapted.mesh.quads.size()-std::count(adapted.mesh.zones.begin(),adapted.mesh.zones.end(),mesh::GEOM_ZONE)
                << '\n';
        }
        bool rejected=false;
        try { motion.update({{},0,{10,0}}); } catch (const std::invalid_argument&) { rejected=true; }
        require(rejected,"out-of-envelope pose accepted");
        rejected=false;
        try { local.update({{},0,{10,0}}); } catch (const std::invalid_argument&) { rejected=true; }
        require(rejected,"adaptive out-of-envelope pose accepted");
    }
    csv.close();
    require(bool(csv),"timing output failed");
}
}

int main(int argc, char** argv) {
    try {
        if (argc!=4 && argc!=5) throw std::invalid_argument("motion2d_test case-dir level repeats [layers]");
        const int level=std::stoi(argv[2]), repeats=std::stoi(argv[3]);
        require(level>=1 && level<=32 && repeats>0,"invalid benchmark parameters");
        const int layers = argc==5 ? std::stoi(argv[4]) : 2;
        require(layers>=0,"invalid layer count");
        for (bool overset : {false,true}) run(argv[1],overset,level,repeats,layers);
        std::cout << "IBM and OverSet match fixed and adaptive rebuilds\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
