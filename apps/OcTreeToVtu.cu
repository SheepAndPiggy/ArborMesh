// STL -> GPU LBVH -> base grid -> surface refinement -> 2:1 balance -> VTU,
// with a wall-clock time for every stage.
//
// Usage:
//   octree_to_vtu <surface.stl> <level> <xmin> <ymin> <zmin>
//                 <xmax> <ymax> <zmax> <dx> <dy> <dz> <output.vtu> [slice_axis slice_value]

#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "StlReader.hpp"
#include "SurfaceData.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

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
    std::printf("  %-28s %10.4f s  %s\n", name, seconds, detail.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 13 && argc != 15) {
        std::cerr << "usage: " << argv[0]
                  << " <surface.stl> <level> <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>"
                     " <dx> <dy> <dz> <output.vtu> [slice_axis slice_value]\n";
        return 2;
    }
    try {
        const Clock::time_point start = Clock::now();
        Clock::time_point mark = start;

        const int level = std::stoi(argv[2]);
        if (level < 0 || level > 255) {
            throw std::invalid_argument("level must be in [0, 255]");
        }
        auto arg = [&](int i) { return std::stod(argv[i]); };
        const octree::Domain domain{{arg(3), arg(4), arg(5)}, {arg(6), arg(7), arg(8)}};
        const mesh::Vec3d rootSize{arg(9), arg(10), arg(11)};
        const std::string output = argv[12];

        gpu::check(cudaFree(nullptr), "CUDA context");
        const double tContext = lap(mark);

        const mesh::MeshIR mesh = mesh::readStl(argv[1]);
        const double tRead = lap(mark);

        const surface::SurfaceData surfaceData(mesh.geometry);
        const double tLbvh = lap(mark);

        octree::OcTreeData tree(domain, rootSize);
        const double tBase = lap(mark);
        const std::size_t roots = tree.leafCount();

        const octree::RefineStats refine =
            tree.refineToSurface(surfaceData, static_cast<octree::Level>(level));
        const double tRefine = lap(mark);

        const octree::BalanceStats balance = tree.balance();
        const double tBalance = lap(mark);

        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        gpu::check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");

        octree::VtuWriteStats vtu;
        if (argc == 15) {
            vtu = octree::writeVtuSlice(output, tree, std::stoi(argv[13]), std::stod(argv[14]));
        } else {
            vtu = octree::writeVtu(output, tree);
        }
        const double tVtu = lap(mark);
        const double tTotal = std::chrono::duration<double>(mark - start).count();

        const surface::BoxD& b = surfaceData.bounds();
        std::printf("input:  %s\n", argv[1]);
        std::printf("        %zu triangles, bounds [%g, %g, %g] - [%g, %g, %g]\n",
                    surfaceData.triangleCount(), b.lo[0], b.lo[1], b.lo[2],
                    b.hi[0], b.hi[1], b.hi[2]);
        std::printf("domain: [%g, %g, %g] - [%g, %g, %g], root size %g x %g x %g, "
                    "target level %d\n",
                    domain.min.x, domain.min.y, domain.min.z,
                    domain.max.x, domain.max.y, domain.max.z,
                    rootSize.x, rootSize.y, rootSize.z, level);
        std::printf("output: %s\n", output.c_str());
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
        row("write VTU", tVtu,
            std::to_string(vtu.cellCount) + " cells, " + std::to_string(vtu.pointCount) +
            " points, " + std::to_string(vtu.fileBytes) + " bytes");
        row("  - merge corners (GPU)", vtu.gpuSeconds);
        row("  - device -> host copy", vtu.downloadSeconds);
        row("  - serialize to file", vtu.writeSeconds);
        row("  - fsync to disk", vtu.syncSeconds);
        row("TOTAL", tTotal);
        row("  octree only (LBVH..balance)", tLbvh + tBase + tRefine + tBalance);
        std::printf("\nGPU memory in use after balance: %.0f MiB of %.0f MiB (whole device)\n",
                    (totalBytes - freeBytes) / 1048576.0, totalBytes / 1048576.0);
    } catch (const std::exception& error) {
        std::cerr << "octree_to_vtu failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
