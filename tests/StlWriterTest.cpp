#include "StlReader.hpp"
#include "StlWriter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double maximumCoordinateError(
    const mesh::MeshIR& expected,
    const mesh::MeshIR& actual
) {
    check(expected.geometry.triangles.size() ==
              actual.geometry.triangles.size(),
          "triangle count changed during Binary STL conversion");

    double maximum = 0.0;
    for (std::size_t triangleIndex = 0;
         triangleIndex < expected.geometry.triangles.size();
         ++triangleIndex) {
        const mesh::Triangle& left =
            expected.geometry.triangles[triangleIndex];
        const mesh::Triangle& right =
            actual.geometry.triangles[triangleIndex];
        const std::array<std::size_t, 3> leftIds{
            left.v0,
            left.v1,
            left.v2,
        };
        const std::array<std::size_t, 3> rightIds{
            right.v0,
            right.v1,
            right.v2,
        };
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const mesh::Vec3d& a =
                expected.geometry.positions[leftIds[corner]];
            const mesh::Vec3d& b =
                actual.geometry.positions[rightIds[corner]];
            maximum = std::max({
                maximum,
                std::abs(a.x - b.x),
                std::abs(a.y - b.y),
                std::abs(a.z - b.z),
            });
        }
    }
    return maximum;
}

mesh::MeshIR makeMesh() {
    mesh::MeshIR mesh;
    mesh.geometry.positions = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
    };
    mesh.geometry.triangles = {
        {0, 1, 2},
    };
    mesh.attributes.corner_normals = {
        {0.0, 0.0, 1.0},
        {0.0, 0.0, 1.0},
        {0.0, 0.0, 1.0},
    };
    return mesh;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3) {
            const mesh::MeshIR source = mesh::readStl(argv[1]);
            mesh::writeBinaryStl(argv[2], source);
            const mesh::MeshIR converted = mesh::readStl(argv[2]);
            const double error = maximumCoordinateError(source, converted);
            const std::uintmax_t fileSize =
                std::filesystem::file_size(argv[2]);
            std::cout << "format=" << converted.metadata.source_format
                      << " vertices=" << converted.geometry.positions.size()
                      << " triangles=" << converted.geometry.triangles.size()
                      << " max_coordinate_error=" << error
                      << " file_size=" << fileSize << '\n';
            return 0;
        }

        const auto suffix = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        const std::filesystem::path outputPath =
            std::filesystem::temp_directory_path() /
            ("stl_writer_" + suffix + ".stl");
        mesh::writeBinaryStl(outputPath.string(), makeMesh());
        const mesh::MeshIR loaded = mesh::readStl(outputPath.string());
        check(loaded.metadata.source_format == "STL Binary",
              "written STL was not detected as binary");
        check(loaded.geometry.triangles.size() == 1,
              "written STL triangle count is wrong");
        std::filesystem::remove(outputPath);
        std::cout << "StlWriter binary round trip passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "StlWriter test failed: " << error.what() << '\n';
        return 1;
    }
}
