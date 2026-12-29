#include "ExportDmh.hpp"
#include "StlReader.hpp"
#include "SurfaceData.hpp"
#include "VtuReader.hpp"

#include <charconv>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    const bool resolve=argc==7 && std::string_view(argv[6])=="--resolve-quad-diagonals";
    if ((!resolve && argc != 6) || std::string_view(argv[4]) != "--order") {
        const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
        (help ? std::cout : std::cerr) << "usage: arbormesh_dmh_dat <mesh.dmh> <wall.stl|wall.vtu> <output.dmh.dat> --order <1|3|4|7> [--resolve-quad-diagonals]\n";
        return help ? 0 : 2;
    }
    try {
        const std::string_view number(argv[5]);
        int order = 0;
        const auto end = number.data() + number.size();
        const auto result = std::from_chars(number.data(), end, order);
        if (result.ec != std::errc{} || result.ptr != end || (order != 1 && order != 3 && order != 4 && order != 7)) {
            throw std::invalid_argument("--order must be one of 1, 3, 4, 7");
        }
        const std::filesystem::path wall(argv[2]);
        mesh::MeshIR input;
        if (wall.extension() == ".stl") input = mesh::readStl(wall.string());
        else if (wall.extension() == ".vtu") input = mesh::readVtu(wall.string(),
            resolve ? mesh::QuadSplit::ResolveConflicts : mesh::QuadSplit::First);
        else throw std::invalid_argument("wall surface must be .stl or .vtu");
        const surface::SurfaceData surface(input);
        foundation::exportDat(argv[1], argv[3], surface, order);
        std::cout << "wrote " << argv[3] << '\n';
    } catch (const std::exception& error) {
        std::cerr << "arbormesh_dmh_dat failed: " << error.what() << '\n';
        return 1;
    }
}
