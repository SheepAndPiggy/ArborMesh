#include "VtuReader.hpp"
#include "VtuWriter.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool near(double left, double right) {
    return std::abs(left - right) < 1.0e-12;
}

mesh::MeshIR makeMesh() {
    mesh::MeshIR mesh;
    mesh.metadata.length_scale = 0.01;
    mesh.geometry.positions = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {1.0, 1.0, 0.0},
        {0.0, 1.0, 0.0},
    };
    mesh.geometry.triangles = {
        {0, 1, 2},
        {0, 2, 3},
    };
    mesh.attributes.region_ids = {3, 4};
    mesh.attributes.source_face_ids = {100, 101};
    mesh.attributes.corner_normals = {
        {0.0, 0.0, 1.0},
        {0.0, 1.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    return mesh;
}

// The surface reader accepts legacy PolyData and header-inclusive lengths.
// Check the VTU container separately so a round trip cannot mask either bug.
void checkVtu(const std::filesystem::path& path, bool raw) {
    std::ifstream input(path, std::ios::binary);
    const std::string xml{std::istreambuf_iterator<char>(input), {}};
    check(xml.find(R"(<VTKFile type="UnstructuredGrid")") != std::string::npos &&
          xml.find("<Cells>") != std::string::npos &&
          xml.find(R"(Name="types")") != std::string::npos, "expected VTU cells");
    if (raw) {
        const auto marker = xml.find("<AppendedData encoding=\"raw\">\n_");
        check(marker != std::string::npos, "missing appended data");
        const auto start = xml.find('_', marker) + 1;
        check(xml.substr(start, 4) == std::string("\x60\0\0\0", 4),
              "expected 4 points x 3 coordinates x 8 bytes, excluding header");
    }
}

void compare(const mesh::MeshIR& original, const mesh::MeshIR& loaded) {
    check(original.geometry.positions.size() ==
              loaded.geometry.positions.size(),
          "round-trip position count changed");
    for (std::size_t index = 0;
         index < original.geometry.positions.size();
         ++index) {
        const mesh::Vec3d& left = original.geometry.positions[index];
        const mesh::Vec3d& right = loaded.geometry.positions[index];
        check(near(left.x, right.x) && near(left.y, right.y) &&
                  near(left.z, right.z),
              "round-trip position value changed");
    }

    check(original.geometry.triangles.size() ==
              loaded.geometry.triangles.size(),
          "round-trip triangle count changed");
    for (std::size_t index = 0;
         index < original.geometry.triangles.size();
         ++index) {
        const mesh::Triangle& left = original.geometry.triangles[index];
        const mesh::Triangle& right = loaded.geometry.triangles[index];
        check(left.v0 == right.v0 && left.v1 == right.v1 &&
                  left.v2 == right.v2,
              "round-trip connectivity changed");
    }

    check(original.attributes.region_ids == loaded.attributes.region_ids,
          "round-trip region_ids changed");
    check(original.attributes.source_face_ids ==
              loaded.attributes.source_face_ids,
          "round-trip source_face_ids changed");
    check(original.attributes.corner_normals.size() ==
              loaded.attributes.corner_normals.size(),
          "round-trip corner normal count changed");
    for (std::size_t index = 0;
         index < original.attributes.corner_normals.size();
         ++index) {
        const mesh::Vec3d& left =
            original.attributes.corner_normals[index];
        const mesh::Vec3d& right =
            loaded.attributes.corner_normals[index];
        check(near(left.x, right.x) && near(left.y, right.y) &&
                  near(left.z, right.z),
              "round-trip corner normal changed");
    }
    check(near(original.metadata.length_scale,
               loaded.metadata.length_scale),
          "round-trip length_scale changed");
}

}  // namespace

int main() {
    try {
        const mesh::MeshIR original = makeMesh();
        const auto suffix = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        const std::filesystem::path directory =
            std::filesystem::temp_directory_path();
        const std::filesystem::path asciiPath =
            directory / ("vtu_writer_ascii_" + suffix + ".vtu");
        const std::filesystem::path rawPath =
            directory / ("vtu_writer_raw_" + suffix + ".vtu");

        mesh::writeVtu(
            asciiPath.string(),
            original,
            mesh::VtuOutputEncoding::Ascii
        );
        checkVtu(asciiPath, false);
        const mesh::MeshIR asciiLoaded = mesh::readVtu(asciiPath.string());
        check(asciiLoaded.metadata.source_format == "VTU ASCII",
              "ASCII output was not detected");
        compare(original, asciiLoaded);

        mesh::writeVtu(
            rawPath.string(),
            original,
            mesh::VtuOutputEncoding::AppendedRaw
        );
        checkVtu(rawPath, true);
        const mesh::MeshIR rawLoaded = mesh::readVtu(rawPath.string());
        check(rawLoaded.metadata.source_format == "VTU Appended Raw",
              "appended-raw output was not detected");
        compare(original, rawLoaded);

        std::filesystem::remove(asciiPath);
        std::filesystem::remove(rawPath);
        std::cout << "VtuWriter ASCII and appended-raw round trips passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VtuWriter test failed: " << error.what() << '\n';
        return 1;
    }
}
