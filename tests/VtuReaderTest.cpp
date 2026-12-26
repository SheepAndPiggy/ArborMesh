#include "VtuReader.hpp"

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

template <typename Value>
void appendLittleEndian(std::vector<char>& output, Value value) {
    std::array<unsigned char, sizeof(Value)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(Value));

    const std::uint16_t endianProbe = 1;
    unsigned char firstByte = 0;
    std::memcpy(&firstByte, &endianProbe, 1);
    if (firstByte != 1) {
        std::reverse(bytes.begin(), bytes.end());
    }
    output.insert(output.end(), bytes.begin(), bytes.end());
}

class RawDataBuilder {
public:
    template <typename Value>
    std::uint64_t append(const std::vector<Value>& values) {
        const std::uint64_t offset = data_.size();
        const std::uint32_t blockSize = static_cast<std::uint32_t>(
            sizeof(std::uint32_t) + values.size() * sizeof(Value)
        );
        appendLittleEndian(data_, blockSize);
        for (const Value value : values) {
            appendLittleEndian(data_, value);
        }
        return offset;
    }

    const std::vector<char>& data() const {
        return data_;
    }

private:
    std::vector<char> data_;
};

void testAsciiPolyData(const std::filesystem::path& path) {
    const std::string contents = R"(<?xml version="1.0"?>
<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">
  <PolyData>
    <FieldData>
      <DataArray type="Float64" Name="length_scale" format="ascii">
        0.001
      </DataArray>
    </FieldData>
    <Piece NumberOfPoints="4" NumberOfCells="2">
      <PointData>
        <DataArray type="Float64" Name="Normals" NumberOfComponents="3" format="ascii">
          0 0 1
          0 0 1
          0 0 1
          0 0 1
        </DataArray>
      </PointData>
      <CellData>
        <DataArray type="Int32" Name="region_ids" format="ascii">
          3 4
        </DataArray>
        <DataArray type="UInt64" Name="source_face_ids" format="ascii">
          10 11
        </DataArray>
      </CellData>
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          0 0 0
          1 0 0
          1 1 0
          0 1 0
        </DataArray>
      </Points>
      <Polys>
        <DataArray type="Int32" Name="connectivity" format="ascii">
          0 1 2 0 2 3
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
          0 3 6
        </DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
)";

    writeFile(path, contents);
    const mesh::MeshIR loaded = mesh::readVtu(path.string());

    check(loaded.metadata.source_format == "VTU ASCII",
          "ASCII source format was not detected");
    check(near(loaded.metadata.length_scale, 0.001),
          "ASCII length_scale was not parsed");
    check(loaded.geometry.positions.size() == 4,
          "ASCII point count is wrong");
    check(loaded.geometry.triangles.size() == 2,
          "ASCII triangle count is wrong");
    check(loaded.geometry.triangles[1].v0 == 0 &&
              loaded.geometry.triangles[1].v1 == 2 &&
              loaded.geometry.triangles[1].v2 == 3,
          "ASCII connectivity is wrong");
    check(loaded.attributes.region_ids ==
              std::vector<std::uint32_t>({3, 4}),
          "ASCII region_ids are wrong");
    check(loaded.attributes.source_face_ids ==
              std::vector<std::uint64_t>({10, 11}),
          "ASCII source_face_ids are wrong");
    check(loaded.attributes.corner_normals.size() == 6,
          "ASCII corner normal count is wrong");
    for (const mesh::Vec3d& normal : loaded.attributes.corner_normals) {
        check(near(normal.x, 0.0) && near(normal.y, 0.0) &&
                  near(normal.z, 1.0),
              "ASCII point normals were not mapped to triangle corners");
    }
}

void testQuadProvenance(const std::filesystem::path& path) {
    writeFile(path, R"(<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="3">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">
0 0 0  1 0 0  1 1 0.1  0 1 0
</DataArray></Points><Cells>
<DataArray type="Int32" Name="connectivity" format="ascii">0 1 2  0 2 3  0 1 2 3</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">3 6 10</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">5 5 9</DataArray>
</Cells><CellData>
<DataArray type="UInt64" Name="source_face_ids" format="ascii">7 7 7</DataArray>
</CellData></Piece></UnstructuredGrid></VTKFile>)");
    const auto loaded = mesh::readVtu(path.string());
    check(loaded.metadata.quad_starts == std::vector<std::size_t>{2},
          "reused source IDs must not merge independent triangles into a quad");
}

void testAppendedRawUnstructuredGrid(const std::filesystem::path& path) {
    RawDataBuilder raw;
    const std::uint64_t pointsOffset = raw.append(std::vector<double>({
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
    }));
    const std::uint64_t connectivityOffset =
        raw.append(std::vector<std::int32_t>({0, 1, 2}));
    const std::uint64_t offsetsOffset =
        raw.append(std::vector<std::int32_t>({0, 3}));
    const std::uint64_t typesOffset =
        raw.append(std::vector<std::uint8_t>({5}));
    const std::uint64_t regionOffset =
        raw.append(std::vector<std::int32_t>({7}));
    const std::uint64_t sourceFaceOffset =
        raw.append(std::vector<std::uint64_t>({42}));

    const std::string header =
        R"(<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="1">
      <CellData>
        <DataArray type="Int32" Name="region_ids" format="appended" offset=")" +
        std::to_string(regionOffset) +
        R"("/>
        <DataArray type="UInt64" Name="source_face_ids" format="appended" offset=")" +
        std::to_string(sourceFaceOffset) +
        R"("/>
      </CellData>
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="appended" offset=")" +
        std::to_string(pointsOffset) +
        R"("/>
      </Points>
      <Cells>
        <DataArray type="Int32" Name="connectivity" format="appended" offset=")" +
        std::to_string(connectivityOffset) +
        R"("/>
        <DataArray type="Int32" Name="offsets" format="appended" offset=")" +
        std::to_string(offsetsOffset) +
        R"("/>
        <DataArray type="UInt8" Name="types" format="appended" offset=")" +
        std::to_string(typesOffset) +
        R"("/>
      </Cells>
    </Piece>
  </UnstructuredGrid>
  <AppendedData encoding="raw">
_)";
    const std::string footer = "</AppendedData>\n</VTKFile>\n";

    std::vector<char> fileData;
    fileData.insert(fileData.end(), header.begin(), header.end());
    fileData.insert(fileData.end(), raw.data().begin(), raw.data().end());
    fileData.insert(fileData.end(), footer.begin(), footer.end());

    std::ofstream output(path, std::ios::binary);
    output.write(fileData.data(), static_cast<std::streamsize>(fileData.size()));
    output.close();
    check(static_cast<bool>(output), "Unable to write appended test file");

    const mesh::MeshIR loaded = mesh::readVtu(path.string());
    check(loaded.metadata.source_format == "VTU Appended Raw",
          "appended raw source format was not detected");
    check(loaded.geometry.positions.size() == 3,
          "appended raw point count is wrong");
    check(loaded.geometry.triangles.size() == 1,
          "appended raw triangle count is wrong");
    check(loaded.geometry.triangles[0].v0 == 0 &&
              loaded.geometry.triangles[0].v1 == 1 &&
              loaded.geometry.triangles[0].v2 == 2,
          "appended raw connectivity is wrong");
    check(loaded.attributes.region_ids ==
              std::vector<std::uint32_t>({7}),
          "appended raw region_ids are wrong");
    check(loaded.attributes.source_face_ids ==
              std::vector<std::uint64_t>({42}),
          "appended raw source_face_ids are wrong");
    check(loaded.attributes.corner_normals.size() == 3,
          "appended raw corner normal count is wrong");
    for (const mesh::Vec3d& normal : loaded.attributes.corner_normals) {
        check(near(normal.x, 0.0) && near(normal.y, 0.0) &&
                  near(normal.z, 1.0),
              "geometric normals were not generated");
    }
}

}  // namespace

int main() {
    try {
        const auto suffix = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        const std::filesystem::path directory =
            std::filesystem::temp_directory_path();
        const std::filesystem::path asciiPath =
            directory / ("arbormesh_ascii_" + suffix + ".vtu");
        const std::filesystem::path rawPath =
            directory / ("arbormesh_raw_" + suffix + ".vtu");

        testAsciiPolyData(asciiPath);
        testQuadProvenance(asciiPath);
        testAppendedRawUnstructuredGrid(rawPath);

        std::filesystem::remove(asciiPath);
        std::filesystem::remove(rawPath);
        std::cout << "VtuReader ASCII and appended-raw tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VtuReader test failed: " << error.what() << '\n';
        return 1;
    }
}
