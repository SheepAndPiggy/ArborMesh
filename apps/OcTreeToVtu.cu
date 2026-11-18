// STL -> GPU LBVH -> base grid -> surface refinement -> 2:1 balance
// -> zone classification -> VTU export, with a wall-clock time per stage.
//
// Usage:
//   octree_to_vtu --stl <surface.stl> --level <L>
//                 --domain <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>
//                 --root <dx> <dy> <dz> --out <prefix>
//                 [--seed <x> <y> <z>]      classify FLUID/CUT/GEOM zones
//                 [--parts]                 write <prefix>_{fluid,cut,geom,xmin..zmax}.vtu
//                 [--no-full]               skip <prefix>.vtu (whole mesh)
//                 [--slice <axis> <value>]  write <prefix>_slice.vtu

#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "StlReader.hpp"
#include "SurfaceData.hpp"
#include "VolumeMesh.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Synchronizes the device so a stage's time includes all of its GPU work.
double lap(Clock::time_point& mark) {
    gpu::check(cudaDeviceSynchronize(), "stage sync");
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - mark).count();
    mark = now;
    return seconds;
}

void row(const char* name, double seconds, const std::string& detail = "") {
    std::printf("  %-30s %10.4f s  %s\n", name, seconds, detail.c_str());
}

struct Options {
    std::string stl;
    int level = -1;
    double domain[6] = {};
    double root[3] = {};
    std::string out;
    std::optional<mesh::Vec3d> seed;
    bool parts = false;
    bool full = true;
    std::optional<std::pair<int, double>> slice;
};

[[noreturn]] void usage(const char* program) {
    std::fprintf(
        stderr,
        "usage: %s --stl <surface.stl> --level <L>\n"
        "          --domain <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>\n"
        "          --root <dx> <dy> <dz> --out <prefix>\n"
        "          [--seed <x> <y> <z>] [--parts] [--no-full] [--slice <axis> <value>]\n",
        program
    );
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    bool hasDomain = false;
    bool hasRoot = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need = [&](int count) {
            if (i + count >= argc) {
                throw std::invalid_argument("missing values after " + key);
            }
        };
        auto number = [&]() { return std::stod(argv[++i]); };
        if (key == "--stl") {
            need(1);
            o.stl = argv[++i];
        } else if (key == "--level") {
            need(1);
            o.level = std::stoi(argv[++i]);
        } else if (key == "--domain") {
            need(6);
            for (double& v : o.domain) v = number();
            hasDomain = true;
        } else if (key == "--root") {
            need(3);
            for (double& v : o.root) v = number();
            hasRoot = true;
        } else if (key == "--out") {
            need(1);
            o.out = argv[++i];
        } else if (key == "--seed") {
            need(3);
            mesh::Vec3d s;
            s.x = number();
            s.y = number();
            s.z = number();
            o.seed = s;
        } else if (key == "--parts") {
            o.parts = true;
        } else if (key == "--no-full") {
            o.full = false;
        } else if (key == "--slice") {
            need(2);
            const int axis = std::stoi(argv[++i]);
            o.slice = std::make_pair(axis, number());
        } else {
            throw std::invalid_argument("unknown option " + key);
        }
    }
    if (o.stl.empty() || o.out.empty() || o.level < 0 || !hasDomain || !hasRoot) {
        usage(argv[0]);
    }
    if (o.level > 255) {
        throw std::invalid_argument("level must be in [0, 255]");
    }
    if (o.parts && !o.seed) {
        throw std::invalid_argument("--parts needs --seed");
    }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const Clock::time_point start = Clock::now();
        Clock::time_point mark = start;
        const octree::Domain domain{
            {o.domain[0], o.domain[1], o.domain[2]},
            {o.domain[3], o.domain[4], o.domain[5]},
        };
        const mesh::Vec3d rootSize{o.root[0], o.root[1], o.root[2]};

        gpu::check(cudaFree(nullptr), "CUDA context");
        const double tContext = lap(mark);

        const mesh::MeshIR surfaceMesh = mesh::readStl(o.stl);
        const double tRead = lap(mark);

        const surface::SurfaceData surfaceData(surfaceMesh.geometry);
        const double tLbvh = lap(mark);

        octree::OcTreeData tree(domain, rootSize);
        const double tBase = lap(mark);
        const std::size_t roots = tree.leafCount();

        const octree::RefineStats refine =
            tree.refineToSurface(surfaceData, static_cast<octree::Level>(o.level));
        const double tRefine = lap(mark);

        const octree::BalanceStats balance = tree.balance();
        const double tBalance = lap(mark);

        octree::ZoneStats zones;
        double tZones = 0.0;
        if (o.seed) {
            zones = tree.classifyZones(*o.seed);
            tZones = lap(mark);
        }

        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        gpu::check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");

        octree::VtuWriteStats full;
        double tFull = 0.0;
        if (o.full) {
            full = octree::writeVtu(o.out + ".vtu", tree);
            tFull = lap(mark);
        }
        octree::VtuWriteStats slice;
        double tSlice = 0.0;
        if (o.slice) {
            slice = octree::writeVtuSlice(o.out + "_slice.vtu", tree, o.slice->first, o.slice->second);
            tSlice = lap(mark);
        }
        std::vector<std::string> partFiles;
        double tVolume = 0.0;
        double tParts = 0.0;
        if (o.parts) {
            const mesh::VolumeMesh volume = octree::toVolumeMesh(tree);
            tVolume = lap(mark);
            partFiles = volume.writeParts(o.out);
            tParts = lap(mark);
        }
        const double tTotal = std::chrono::duration<double>(mark - start).count();

        const surface::BoxD& b = surfaceData.bounds();
        std::printf("input:  %s\n", o.stl.c_str());
        std::printf("        %zu triangles, bounds [%g, %g, %g] - [%g, %g, %g]\n",
                    surfaceData.triangleCount(), b.lo[0], b.lo[1], b.lo[2],
                    b.hi[0], b.hi[1], b.hi[2]);
        std::printf("domain: [%g, %g, %g] - [%g, %g, %g], root size %g x %g x %g, "
                    "target level %d\n",
                    domain.min.x, domain.min.y, domain.min.z,
                    domain.max.x, domain.max.y, domain.max.z,
                    rootSize.x, rootSize.y, rootSize.z, o.level);
        if (o.seed) {
            std::printf("seed:   (%g, %g, %g)\n", o.seed->x, o.seed->y, o.seed->z);
        }
        std::printf("\nstage timings (wall clock, GPU synchronized after each stage)\n");
        row("CUDA context init", tContext);
        row("read STL", tRead);
        row("build LBVH (GPU)", tLbvh, std::to_string(surfaceData.nodeCount()) + " nodes");
        row("base grid (GPU)", tBase, std::to_string(roots) + " roots");
        row("surface refine (GPU)", tRefine,
            std::to_string(refine.iterations) + " iterations, " +
            std::to_string(refine.leafCount) + " leaves, " +
            std::to_string(refine.surfaceLeafCount) + " surface leaves");
        row("2:1 balance (GPU)", tBalance,
            std::to_string(balance.rounds) + " rounds, " +
            std::to_string(balance.splitCount) + " splits, " +
            std::to_string(balance.leafCount) + " leaves");
        if (o.seed) {
            row("zone classification (GPU)", tZones,
                "fluid " + std::to_string(zones.fluidCount) + ", cut " +
                std::to_string(zones.cutCount) + ", geom " + std::to_string(zones.geomCount) +
                ", " + std::to_string(zones.componentCount) + " non-cut components");
        }
        if (o.full) {
            row("write full VTU", tFull,
                std::to_string(full.cellCount) + " cells, " + std::to_string(full.pointCount) +
                " points, " + std::to_string(full.fileBytes) + " bytes");
            row("  - merge corners (GPU)", full.gpuSeconds);
            row("  - device -> host copy", full.downloadSeconds);
            row("  - serialize to file", full.writeSeconds);
            row("  - fsync to disk", full.syncSeconds);
        }
        if (o.slice) {
            row("write slice VTU", tSlice, std::to_string(slice.cellCount) + " cells");
        }
        if (o.parts) {
            row("build volume mesh", tVolume);
            row("write zone/boundary parts", tParts, std::to_string(partFiles.size()) + " files");
        }
        row("TOTAL", tTotal);
        row("  octree only (LBVH..zones)", tLbvh + tBase + tRefine + tBalance + tZones);
        std::printf("\nGPU memory in use after balance: %.0f MiB of %.0f MiB (whole device)\n",
                    (totalBytes - freeBytes) / 1048576.0, totalBytes / 1048576.0);
        for (const std::string& path : partFiles) {
            std::printf("wrote %s\n", path.c_str());
        }
    } catch (const std::exception& error) {
        std::cerr << "octree_to_vtu failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
