#include "VtuWriter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("VtuWriter: " + path + ": " + message);
}

void requireFinite(
    const Vec3d& value,
    const std::string& path,
    std::string_view description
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

struct PreparedSurface {
    std::vector<double> points;
    std::vector<std::uint64_t> connectivity;
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint32_t> regionIds;
    std::vector<std::uint64_t> sourceFaceIds;
    std::vector<double> cornerNormals;
    double lengthScale = 1.0;
};

PreparedSurface prepareSurface(
    const MeshIR& mesh,
    const std::string& path
) {
    if (mesh.geometry.triangles.empty()) {
        fail(path, "cannot write a surface mesh without triangles");
    }
    if (!std::isfinite(mesh.metadata.length_scale)) {
        fail(path, "length_scale is not finite");
    }

    const std::size_t triangleCount = mesh.geometry.triangles.size();
    if (!mesh.attributes.region_ids.empty() &&
        mesh.attributes.region_ids.size() != triangleCount) {
        fail(path, "region_ids count does not match triangle count");
    }
    if (!mesh.attributes.source_face_ids.empty() &&
        mesh.attributes.source_face_ids.size() != triangleCount) {
        fail(path, "source_face_ids count does not match triangle count");
    }
    if (!mesh.attributes.corner_normals.empty() &&
        mesh.attributes.corner_normals.size() != triangleCount * 3) {
        fail(path, "corner_normals count does not match triangle count");
    }

    PreparedSurface prepared;
    prepared.lengthScale = mesh.metadata.length_scale;
    prepared.points.reserve(mesh.geometry.positions.size() * 3);
    prepared.connectivity.reserve(triangleCount * 3);
    prepared.offsets.reserve(triangleCount);
    prepared.regionIds.reserve(triangleCount);
    prepared.sourceFaceIds.reserve(triangleCount);
    prepared.cornerNormals.reserve(triangleCount * 3);

    for (const Vec3d& position : mesh.geometry.positions) {
        requireFinite(position, path, "position");
        prepared.points.push_back(position.x);
        prepared.points.push_back(position.y);
        prepared.points.push_back(position.z);
    }

    const bool writeRegions = !mesh.attributes.region_ids.empty();
    const bool writeSourceIds = !mesh.attributes.source_face_ids.empty();
    const bool writeNormals = !mesh.attributes.corner_normals.empty();
    for (std::size_t triangleIndex = 0;
         triangleIndex < triangleCount;
         ++triangleIndex) {
        const Triangle& triangle = mesh.geometry.triangles[triangleIndex];
        if (triangle.v0 >= mesh.geometry.positions.size() ||
            triangle.v1 >= mesh.geometry.positions.size() ||
            triangle.v2 >= mesh.geometry.positions.size()) {
            fail(path, "triangle references a vertex outside the position array");
        }

        prepared.connectivity.push_back(triangle.v0);
        prepared.connectivity.push_back(triangle.v1);
        prepared.connectivity.push_back(triangle.v2);
        prepared.offsets.push_back(prepared.connectivity.size());

        prepared.regionIds.push_back(
            writeRegions ? mesh.attributes.region_ids[triangleIndex] : 0
        );
        prepared.sourceFaceIds.push_back(
            writeSourceIds
                ? mesh.attributes.source_face_ids[triangleIndex]
                : static_cast<std::uint64_t>(triangleIndex)
        );

        if (writeNormals) {
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const Vec3d& normal =
                    mesh.attributes.corner_normals[triangleIndex * 3 + corner];
                requireFinite(normal, path, "corner normal");
                prepared.cornerNormals.push_back(normal.x);
                prepared.cornerNormals.push_back(normal.y);
                prepared.cornerNormals.push_back(normal.z);
            }
        } else {
            const Vec3d computed = triangleNormal(
                mesh.geometry.positions[triangle.v0],
                mesh.geometry.positions[triangle.v1],
                mesh.geometry.positions[triangle.v2]
            );
            for (std::size_t corner = 0; corner < 3; ++corner) {
                prepared.cornerNormals.push_back(computed.x);
                prepared.cornerNormals.push_back(computed.y);
                prepared.cornerNormals.push_back(computed.z);
            }
        }
    }

    return prepared;
}

template <typename Value>
void writeAsciiArray(
    std::ostream& output,
    std::string_view type,
    std::string_view name,
    std::size_t components,
    const std::vector<Value>& values
) {
    output << "      <DataArray type=\"" << type << '"';
    if (!name.empty()) {
        output << " Name=\"" << name << '"';
    }
    output << " NumberOfComponents=\"" << components
           << "\" NumberOfTuples=\"" << values.size() / components << "\" format=\"ascii\">\n";

    for (std::size_t index = 0; index < values.size(); ++index) {
        output << "        " << +values[index];
        if ((index + 1) % components == 0) {
            output << '\n';
        } else {
            output << ' ';
        }
    }

    output << "      </DataArray>\n";
}

void appendUInt32(std::vector<char>& output, std::uint32_t value) {
    for (std::size_t index = 0; index < 4; ++index) {
        output.push_back(static_cast<char>((value >> (index * 8)) & 0xff));
    }
}

void appendUInt64(std::vector<char>& output, std::uint64_t value) {
    for (std::size_t index = 0; index < 8; ++index) {
        output.push_back(static_cast<char>((value >> (index * 8)) & 0xff));
    }
}

template <typename Value>
void appendValue(std::vector<char>& output, Value value) {
    if constexpr (sizeof(Value) == 1) {
        output.push_back(static_cast<char>(value));
    } else if constexpr (sizeof(Value) == 4) {
        appendUInt32(output, static_cast<std::uint32_t>(value));
    } else {
        appendUInt64(output, static_cast<std::uint64_t>(value));
    }
}

void appendDouble(std::vector<char>& output, double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    appendUInt64(output, bits);
}

template <typename Value>
std::uint64_t appendRawArray(
    std::vector<char>& output,
    const std::vector<Value>& values,
    const std::string& path,
    std::string_view description
) {
    const std::uint64_t blockSize =
        static_cast<std::uint64_t>(values.size()) * sizeof(Value);
    if (blockSize > std::numeric_limits<std::uint32_t>::max()) {
        fail(path, std::string(description) +
            " is too large for UInt32 VTU appended blocks");
    }

    const std::uint64_t offset = output.size();
    appendUInt32(output, static_cast<std::uint32_t>(blockSize));
    for (const Value value : values) {
        if constexpr (std::is_same_v<Value, double>) {
            appendDouble(output, value);
        } else {
            appendValue(output, value);
        }
    }
    return offset;
}

}  // namespace

std::string_view vtuOutputEncodingName(VtuOutputEncoding encoding) noexcept {
    switch (encoding) {
    case VtuOutputEncoding::Ascii:
        return "ASCII";
    case VtuOutputEncoding::AppendedRaw:
        return "AppendedRaw";
    }
    return "Unknown";
}

void writeVtu(
    const std::string& path,
    const MeshIR& mesh,
    VtuOutputEncoding encoding
) {
    if (path.empty()) {
        fail(path, "output path is empty");
    }

    const PreparedSurface prepared = prepareSurface(mesh, path);
    const std::size_t triangleCount = mesh.geometry.triangles.size();
    constexpr std::uint8_t vtkTriangle = 5;
    const std::vector<std::uint8_t> types(triangleCount, vtkTriangle);
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        fail(path, "unable to open output file");
    }
    output << std::setprecision(std::numeric_limits<double>::max_digits10);

    if (encoding == VtuOutputEncoding::Ascii) {
        output << "<?xml version=\"1.0\"?>\n"
               << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
                  "byte_order=\"LittleEndian\" header_type=\"UInt32\">\n"
               << "  <UnstructuredGrid>\n"
               << "    <FieldData>\n";
        writeAsciiArray(
            output,
            "Float64",
            "length_scale",
            1,
            std::vector<double>{prepared.lengthScale}
        );
        output << "    </FieldData>\n"
               << "    <Piece NumberOfPoints=\""
               << mesh.geometry.positions.size()
               << "\" NumberOfCells=\"" << triangleCount << "\">\n"
               << "      <PointData/>\n"
               << "      <CellData>\n";
        writeAsciiArray(
            output,
            "UInt32",
            "region_ids",
            1,
            prepared.regionIds
        );
        writeAsciiArray(
            output,
            "UInt64",
            "source_face_ids",
            1,
            prepared.sourceFaceIds
        );
        writeAsciiArray(
            output,
            "Float64",
            "corner_normals",
            9,
            prepared.cornerNormals
        );
        output << "      </CellData>\n"
               << "      <Points>\n";
        writeAsciiArray(
            output,
            "Float64",
            {},
            3,
            prepared.points
        );
        output << "      </Points>\n"
               << "      <Cells>\n";
        writeAsciiArray(
            output,
            "Int64",
            "connectivity",
            1,
            prepared.connectivity
        );
        writeAsciiArray(
            output,
            "Int64",
            "offsets",
            1,
            prepared.offsets
        );
        writeAsciiArray(output, "UInt8", "types", 1, types);
        output << "      </Cells>\n"
               << "    </Piece>\n"
               << "  </UnstructuredGrid>\n"
               << "</VTKFile>\n";
    } else {
        std::vector<char> appendedData;
        const std::uint64_t pointsOffset = appendRawArray(
            appendedData,
            prepared.points,
            path,
            "points"
        );
        const std::uint64_t cornerNormalsOffset = appendRawArray(
            appendedData,
            prepared.cornerNormals,
            path,
            "corner_normals"
        );
        const std::uint64_t regionsOffset = appendRawArray(
            appendedData,
            prepared.regionIds,
            path,
            "region_ids"
        );
        const std::uint64_t sourceFacesOffset = appendRawArray(
            appendedData,
            prepared.sourceFaceIds,
            path,
            "source_face_ids"
        );
        const std::uint64_t connectivityOffset = appendRawArray(
            appendedData,
            prepared.connectivity,
            path,
            "connectivity"
        );
        const std::uint64_t offsetsOffset = appendRawArray(
            appendedData,
            prepared.offsets,
            path,
            "offsets"
        );
        const auto typesOffset = appendRawArray(appendedData, types, path, "types");
        const std::uint64_t lengthScaleOffset = appendRawArray(
            appendedData,
            std::vector<double>{prepared.lengthScale},
            path,
            "length_scale"
        );

        output << "<?xml version=\"1.0\"?>\n"
               << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
                  "byte_order=\"LittleEndian\" header_type=\"UInt32\">\n"
               << "  <UnstructuredGrid>\n"
               << "    <FieldData>\n"
               << "      <DataArray type=\"Float64\" Name=\"length_scale\" "
                  "NumberOfComponents=\"1\" NumberOfTuples=\"1\" format=\"appended\" offset=\""
               << lengthScaleOffset << "\"/>\n"
               << "    </FieldData>\n"
               << "    <Piece NumberOfPoints=\""
               << mesh.geometry.positions.size()
               << "\" NumberOfCells=\"" << triangleCount << "\">\n"
               << "      <PointData/>\n"
               << "      <CellData>\n"
               << "        <DataArray type=\"UInt32\" Name=\"region_ids\" "
                  "format=\"appended\" offset=\""
               << regionsOffset << "\"/>\n"
               << "        <DataArray type=\"UInt64\" "
                  "Name=\"source_face_ids\" format=\"appended\" offset=\""
               << sourceFacesOffset << "\"/>\n"
               << "        <DataArray type=\"Float64\" "
                  "Name=\"corner_normals\" NumberOfComponents=\"9\" "
                  "format=\"appended\" offset=\""
               << cornerNormalsOffset << "\"/>\n"
               << "      </CellData>\n"
               << "      <Points>\n"
               << "        <DataArray type=\"Float64\" "
                  "NumberOfComponents=\"3\" format=\"appended\" offset=\""
               << pointsOffset << "\"/>\n"
               << "      </Points>\n"
               << "      <Cells>\n"
               << "        <DataArray type=\"Int64\" Name=\"connectivity\" "
                  "format=\"appended\" offset=\""
               << connectivityOffset << "\"/>\n"
               << "        <DataArray type=\"Int64\" Name=\"offsets\" "
                  "format=\"appended\" offset=\""
               << offsetsOffset << "\"/>\n"
               << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\""
               << typesOffset << "\"/>\n"
               << "      </Cells>\n"
               << "    </Piece>\n"
               << "  </UnstructuredGrid>\n"
               << "  <AppendedData encoding=\"raw\">\n_";

        output.write(
            appendedData.data(),
            static_cast<std::streamsize>(appendedData.size())
        );
        output << "\n  </AppendedData>\n"
               << "</VTKFile>\n";
    }

    output.close();
    if (!output) {
        fail(path, "failed while writing the VTU file");
    }
}

}  // namespace mesh
