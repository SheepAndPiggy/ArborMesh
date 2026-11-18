// Extracts the zero (or any) iso-surface of a point field from a Tecplot
// ASCII .dat volume written by octree_to_vtu --dat, on the GPU.
//
// Usage:
//   dat_isosurface <input.dat> <output.stl|output.vtu> [--iso <value>]
//                  [--variable <name>]   (default wall_distance)

#include "IsoSurface.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <input.dat> <output.stl|output.vtu> [--iso <value>] [--variable <name>]\n",
                     argv[0]);
        return 2;
    }
    try {
        const std::string input = argv[1];
        const std::string output = argv[2];
        double isoValue = 0.0;
        std::string variable = "wall_distance";
        for (int i = 3; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--iso" && i + 1 < argc) {
                isoValue = std::stod(argv[++i]);
            } else if (key == "--variable" && i + 1 < argc) {
                variable = argv[++i];
            } else {
                throw std::invalid_argument("unknown option " + key);
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const iso::IsoSurfaceStats stats = iso::extractIsoSurfaceFromDat(input, output, isoValue, variable);
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("input:   %s (%zu cells)\n", input.c_str(), stats.cellCount);
        std::printf("iso:     %s = %g\n", variable.c_str(), isoValue);
        std::printf("output:  %s\n", output.c_str());
        std::printf("  hanging points constrained   %zu (%zu passes)\n", stats.hangingPointCount, stats.constraintPasses);
        std::printf("  triangles / vertices         %zu / %zu (%zu degenerate dropped)\n",
                    stats.triangleCount, stats.vertexCount, stats.degenerateDropped);
        std::printf("  extraction (GPU + weld)      %.4f s\n", stats.seconds);
        std::printf("  total incl. read/write       %.4f s\n", total);
    } catch (const std::exception& error) {
        std::cerr << "dat_isosurface failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
