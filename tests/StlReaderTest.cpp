#include "StlReader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool near(double left, double right) {
    return std::abs(left - right) < 1.0e-12;
}

void writeFile(const std::filesystem::path& path, std::string_view contents) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to create test file");
    }
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!output) {
        throw std::runtime_error("Unable to write test file");
    }
}

void appendLittleEndian(std::vector<char>& output, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    output.push_back(static_cast<char>(bits & 0xff));
    output.push_back(static_cast<char>((bits >> 8) & 0xff));
    output.push_back(static_cast<char>((bits >> 16) & 0xff));
    output.push_back(static_cast<char>((bits >> 24) & 0xff));
}

void appendLittleEndian(std::vector<char>& output, std::uint32_t value) {
    output.push_back(static_cast<char>(value & 0xff));
    output.push_back(static_cast<char>((value >> 8) & 0xff));
    output.push_back(static_cast<char>((value >> 16) & 0xff));
    output.push_back(static_cast<char>((value >> 24) & 0xff));
}

void checkCommon(const mesh::MeshIR& loaded, std::string_view expectedFormat) {
    check(loaded.metadata.source_format == expectedFormat,
          "STL source format is wrong");
    check(loaded.attributes.region_ids.size() ==
              loaded.geometry.triangles.size(),
          "STL region_ids count is wrong");
    check(loaded.attributes.source_face_ids.size() ==
              loaded.geometry.triangles.size(),
          "STL source_face_ids count is wrong");
    check(loaded.attributes.corner_normals.size() ==
              loaded.geometry.triangles.size() * 3,
          "STL corner normal count is wrong");
}

void testAsciiStl(const std::filesystem::path& path) {
    const std::string contents = R"(solid shared_quad
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 1 1 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 1 0
      vertex 0 1 0
    endloop
  endfacet
endsolid shared_quad
)";

    writeFile(path, contents);
    const mesh::MeshIR loaded = mesh::readStl(path.string());
    checkCommon(loaded, "STL ASCII");
    check(loaded.geometry.triangles.size() == 2,
          "ASCII STL facet count is wrong");
    check(loaded.geometry.positions.size() == 4,
          "ASCII STL vertices were not deduplicated");
    check(loaded.attributes.source_face_ids ==
              std::vector<std::uint64_t>({0, 1}),
          "ASCII STL source facet IDs are wrong");
    for (const mesh::Vec3d& normal : loaded.attributes.corner_normals) {
        check(near(normal.x, 0.0) && near(normal.y, 0.0) &&
                  near(normal.z, 1.0),
              "ASCII STL corner normal is wrong");
    }
}

void testBinaryStl(const std::filesystem::path& path) {
    std::vector<char> contents(80, '\0');
    const std::string header = "solid binary STL with misleading ASCII header";
    std::memcpy(contents.data(), header.data(), header.size());
    appendLittleEndian(contents, std::uint32_t{1});

    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 1.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 1.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 0.0F);
    appendLittleEndian(contents, 1.0F);
    appendLittleEndian(contents, 0.0F);
    contents.push_back('\0');
    contents.push_back('\0');

    std::ofstream output(path, std::ios::binary);
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.close();
    check(static_cast<bool>(output), "Unable to write binary STL test file");

    const mesh::MeshIR loaded = mesh::readStl(path.string());
    checkCommon(loaded, "STL Binary");
    check(loaded.geometry.triangles.size() == 1,
          "Binary STL facet count is wrong");
    check(loaded.geometry.positions.size() == 3,
          "Binary STL point count is wrong");
    check(loaded.geometry.triangles[0].v0 == 0 &&
              loaded.geometry.triangles[0].v1 == 1 &&
              loaded.geometry.triangles[0].v2 == 2,
          "Binary STL connectivity is wrong");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const mesh::MeshIR loaded = mesh::readStl(argv[1]);
            double minX = loaded.geometry.positions.front().x;
            double minY = loaded.geometry.positions.front().y;
            double minZ = loaded.geometry.positions.front().z;
            double maxX = minX;
            double maxY = minY;
            double maxZ = minZ;
            for (const mesh::Vec3d& position : loaded.geometry.positions) {
                minX = std::min(minX, position.x);
                minY = std::min(minY, position.y);
                minZ = std::min(minZ, position.z);
                maxX = std::max(maxX, position.x);
                maxY = std::max(maxY, position.y);
                maxZ = std::max(maxZ, position.z);
            }

            std::size_t repeatedVertexTriangles = 0;
            for (const mesh::Triangle& triangle : loaded.geometry.triangles) {
                if (triangle.v0 == triangle.v1 ||
                    triangle.v1 == triangle.v2 ||
                    triangle.v2 == triangle.v0) {
                    ++repeatedVertexTriangles;
                }
            }

            std::size_t zeroNormals = 0;
            for (const mesh::Vec3d& normal :
                 loaded.attributes.corner_normals) {
                if (normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0) {
                    ++zeroNormals;
                }
            }

            std::cout << "format=" << loaded.metadata.source_format
                      << " vertices=" << loaded.geometry.positions.size()
                      << " triangles=" << loaded.geometry.triangles.size()
                      << " repeated_vertex_triangles="
                      << repeatedVertexTriangles
                      << " zero_corner_normals=" << zeroNormals << '\n'
                      << "bounds=["
                      << minX << ", " << maxX << "] x ["
                      << minY << ", " << maxY << "] x ["
                      << minZ << ", " << maxZ << "]\n";
            return loaded.geometry.triangles.empty() ? 1 : 0;
        }

        const auto suffix = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        const std::filesystem::path directory =
            std::filesystem::temp_directory_path();
        const std::filesystem::path asciiPath =
            directory / ("meshrefine_ascii_" + suffix + ".stl");
        const std::filesystem::path binaryPath =
            directory / ("meshrefine_binary_" + suffix + ".stl");

        testAsciiStl(asciiPath);
        testBinaryStl(binaryPath);

        std::filesystem::remove(asciiPath);
        std::filesystem::remove(binaryPath);
        std::cout << "StlReader ASCII and binary tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "StlReader test failed: " << error.what() << '\n';
        return 1;
    }
}
