// STL -> GPU LBVH -> base grid -> surface refinement -> wavefront 2:1 balance.
//
// Usage:
//   octree_pipeline <surface.stl> <level> <xmin> <ymin> <zmin>
//                   <xmax> <ymax> <zmax> <dx> <dy> <dz>

#include "OcTreeData.hpp"
#include "StlReader.hpp"
#include "SurfaceData.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

double secondsSince(std::chrono::steady_clock::time_point start) {
    gpu::check(cudaDeviceSynchronize(), "timer sync");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 12) {
        std::cerr << "usage: " << argv[0]
                  << " <surface.stl> <level> <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>"
                     " <dx> <dy> <dz>\n";
        return 2;
    }
    try {
        const int level = std::stoi(argv[2]);
        if (level < octree::kBaseLevel || level > 255) {
            throw std::invalid_argument("level must be in [1, 255] (1 = base grid)");
        }
        auto arg = [&](int i) { return std::stod(argv[i]); };
        const octree::Domain domain{{arg(3), arg(4), arg(5)}, {arg(6), arg(7), arg(8)}};
        const mesh::Vec3d rootSize{arg(9), arg(10), arg(11)};

        gpu::check(cudaFree(nullptr), "CUDA context");  // exclude context setup

        auto start = std::chrono::steady_clock::now();
        const mesh::MeshIR mesh = mesh::readStl(argv[1]);
        const double readTime = secondsSince(start);

        start = std::chrono::steady_clock::now();
        const surface::SurfaceData surfaceData(mesh.geometry);
        const double bvhTime = secondsSince(start);

        start = std::chrono::steady_clock::now();
        octree::OcTreeData tree(domain, rootSize);
        const double gridTime = secondsSince(start);
        const std::size_t rootLeaves = tree.leafCount();

        start = std::chrono::steady_clock::now();
        const octree::RefineStats refine =
            tree.refineToSurface(surfaceData, static_cast<octree::Level>(level));
        const double refineTime = secondsSince(start);

        start = std::chrono::steady_clock::now();
        const octree::BalanceStats balance = tree.balance();
        const double balanceTime = secondsSince(start);

        const surface::BoxD& b = surfaceData.bounds();
        std::cout << "surface: " << surfaceData.triangleCount() << " triangles, bounds ["
                  << b.lo[0] << ", " << b.lo[1] << ", " << b.lo[2] << "] - ["
                  << b.hi[0] << ", " << b.hi[1] << ", " << b.hi[2] << "]\n"
                  << "read STL:   " << readTime << " s\n"
                  << "build LBVH: " << bvhTime << " s\n"
                  << "base grid:  " << gridTime << " s, " << rootLeaves << " roots, unit level "
                  << tree.grid().unitLevel << "\n"
                  << "refine:     " << refineTime << " s, " << refine.iterations
                  << " iterations, " << refine.leafCount << " leaves, "
                  << refine.surfaceLeafCount << " surface leaves\n"
                  << "balance:    " << balanceTime << " s, " << balance.rounds << " rounds, "
                  << balance.splitCount << " splits, " << balance.leafCount << " leaves\n";
    } catch (const std::exception& error) {
        std::cerr << "octree_pipeline failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
