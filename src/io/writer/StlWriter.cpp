#include "StlWriter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("StlWriter: " + path + ": " + message);
}

void requireFinite(
    const Vec3d& value,
    const std::string& path,
    const char* description
) {
    if (!std::isfinite(value.x) ||
        !std::isfinite(value.y) ||
        !std::isfinite(value.z)) {
        fail(path, std::string(description) + " contains a non-finite value");
    }
}

Vec3d normalize(Vec3d value) {
    const double length = std::sqrt(
        value.x * value.x + value.y * value.y + value.z * value.z
    );
    if (length == 0.0) {
        return {};
    }
    return {value.x / length, value.y / length, value.z / length};
}

Vec3d triangleNormal(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    const Vec3d ab{b.x - a.x, b.y - a.y, b.z - a.z};
    const Vec3d ac{c.x - a.x, c.y - a.y, c.z - a.z};
    return normalize({
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    });
}

float coordinateToFloat(double value, const std::string& path) {
    if (!std::isfinite(value)) {
        fail(path, "coordinate is not finite");
    }
    if (std::abs(value) > std::numeric_limits<float>::max()) {
        fail(path, "coordinate is outside the Binary STL float range");
    }
    return static_cast<float>(value);
}

void writeUInt16(std::ostream& output, std::uint16_t value) {
    for (std::size_t index = 0; index < 2; ++index) {
        output.put(static_cast<char>((value >> (index * 8)) & 0xff));
    }
}

void writeUInt32(std::ostream& output, std::uint32_t value) {
    for (std::size_t index = 0; index < 4; ++index) {
        output.put(static_cast<char>((value >> (index * 8)) & 0xff));
    }
}

void writeFloat(std::ostream& output, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    writeUInt32(output, bits);
}

void writeVertex(
    std::ostream& output,
    const Vec3d& vertex,
    const std::string& path
) {
    writeFloat(output, coordinateToFloat(vertex.x, path));
    writeFloat(output, coordinateToFloat(vertex.y, path));
    writeFloat(output, coordinateToFloat(vertex.z, path));
}

}  // namespace

void writeBinaryStl(const std::string& path, const MeshIR& mesh) {
    if (path.empty()) {
        fail(path, "output path is empty");
    }
    if (mesh.geometry.triangles.empty()) {
        fail(path, "cannot write an empty surface mesh");
    }
    if (mesh.geometry.triangles.size() >
        std::numeric_limits<std::uint32_t>::max()) {
        fail(path, "facet count exceeds the Binary STL limit");
    }
    if (!mesh.attributes.corner_normals.empty() &&
        mesh.attributes.corner_normals.size() !=
            mesh.geometry.triangles.size() * 3) {
        fail(path, "corner_normals count does not match triangle count");
    }

    std::ofstream output(path, std::ios::binary);
    if (!output) {
        fail(path, "unable to open output file");
    }

    std::array<char, 80> header{};
    constexpr char description[] = "MeshRefineCUDA Binary STL";
    std::copy(
        description,
        description + sizeof(description) - 1,
        header.begin()
    );
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    writeUInt32(output, static_cast<std::uint32_t>(
        mesh.geometry.triangles.size()
    ));

    for (std::size_t triangleIndex = 0;
         triangleIndex < mesh.geometry.triangles.size();
         ++triangleIndex) {
        const Triangle& triangle = mesh.geometry.triangles[triangleIndex];
        if (triangle.v0 >= mesh.geometry.positions.size() ||
            triangle.v1 >= mesh.geometry.positions.size() ||
            triangle.v2 >= mesh.geometry.positions.size()) {
            fail(path, "triangle references a vertex outside the position array");
        }

        const Vec3d& a = mesh.geometry.positions[triangle.v0];
        const Vec3d& b = mesh.geometry.positions[triangle.v1];
        const Vec3d& c = mesh.geometry.positions[triangle.v2];
        requireFinite(a, path, "vertex");
        requireFinite(b, path, "vertex");
        requireFinite(c, path, "vertex");

        Vec3d normal;
        if (!mesh.attributes.corner_normals.empty()) {
            const Vec3d& n0 =
                mesh.attributes.corner_normals[triangleIndex * 3];
            const Vec3d& n1 =
                mesh.attributes.corner_normals[triangleIndex * 3 + 1];
            const Vec3d& n2 =
                mesh.attributes.corner_normals[triangleIndex * 3 + 2];
            requireFinite(n0, path, "corner normal");
            requireFinite(n1, path, "corner normal");
            requireFinite(n2, path, "corner normal");
            normal = normalize({
                n0.x + n1.x + n2.x,
                n0.y + n1.y + n2.y,
                n0.z + n1.z + n2.z,
            });
        }
        if (normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0) {
            normal = triangleNormal(a, b, c);
        }

        writeFloat(output, coordinateToFloat(normal.x, path));
        writeFloat(output, coordinateToFloat(normal.y, path));
        writeFloat(output, coordinateToFloat(normal.z, path));
        writeVertex(output, a, path);
        writeVertex(output, b, path);
        writeVertex(output, c, path);
        writeUInt16(output, 0);
    }

    output.close();
    if (!output) {
        fail(path, "failed while writing the Binary STL file");
    }
}

}  // namespace mesh
