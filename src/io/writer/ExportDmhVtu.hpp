#pragma once

#include "MeshIR.hpp"
#include "VolumeMesh.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace foundation {
namespace ascii_vtu_detail {

constexpr int kVtkTriangle = 5;
constexpr int kVtkQuad = 9;
constexpr int kVtkHexahedron = 12;

template <typename WritePoints, typename WriteConnectivity>
void writePart(
    const std::filesystem::path& path,
    std::size_t pointCount,
    std::size_t cellCount,
    std::size_t nodesPerCell,
    int vtkType,
    const char* connectivityType,
    WritePoints writePoints,
    WriteConnectivity writeConnectivity
) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Foundation VTU: cannot open " + path.string());
    }
    try {
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.imbue(std::locale::classic());
        out.precision(std::numeric_limits<double>::max_digits10);
        out << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
            << "  <UnstructuredGrid>\n"
            << "    <Piece NumberOfPoints=\"" << pointCount << "\" NumberOfCells=\"" << cellCount
            << "\">\n"
            << "      <Points>\n"
            << "        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" "
               "format=\"ascii\">\n";
        writePoints(out);
        out << "        </DataArray>\n"
            << "      </Points>\n"
            << "      <Cells>\n"
            << "        <DataArray type=\"" << connectivityType
            << "\" Name=\"connectivity\" format=\"ascii\">\n";
        writeConnectivity(out);
        out << "        </DataArray>\n"
            << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
        for (std::size_t cell = 0; cell < cellCount; ++cell) {
            out << (cell + 1) * nodesPerCell << '\n';
        }
        out << "        </DataArray>\n"
            << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
        for (std::size_t cell = 0; cell < cellCount; ++cell) {
            out << vtkType << '\n';
        }
        out << "        </DataArray>\n"
            << "      </Cells>\n"
            << "    </Piece>\n"
            << "  </UnstructuredGrid>\n"
            << "</VTKFile>\n";
        out.close();
    } catch (const std::ios_base::failure& error) {
        throw std::runtime_error(
            "Foundation VTU: cannot write " + path.string() + ": " + error.what()
        );
    }
}

inline void writeFlatPart(
    const std::filesystem::path& path,
    const std::vector<double>& points,
    const std::vector<std::int32_t>& connectivity,
    std::size_t nodesPerCell,
    int vtkType
) {
    writePart(
        path, points.size() / 3, connectivity.size() / nodesPerCell, nodesPerCell, vtkType, "Int32",
        [&points](std::ostream& out) {
            for (std::size_t i = 0; i < points.size(); i += 3) {
                out << points[i] << ' ' << points[i + 1] << ' ' << points[i + 2] << '\n';
            }
        },
        [&connectivity, nodesPerCell](std::ostream& out) {
            for (std::size_t cell = 0; cell < connectivity.size(); cell += nodesPerCell) {
                out << connectivity[cell];
                for (std::size_t node = 1; node < nodesPerCell; ++node) {
                    out << ' ' << connectivity[cell + node];
                }
                out << '\n';
            }
        }
    );
}

}  // namespace ascii_vtu_detail

// The export caller owns the output directory.
inline void writeAsciiParts(
    const std::filesystem::path& directory,
    const mesh::VolumeMesh& volume,
    const mesh::Geometry& geometry
) {
    using ascii_vtu_detail::writeFlatPart;

    constexpr struct {
        mesh::Zone zone;
        const char* filename;
    } zones[] = {
        {mesh::FLUID_ZONE, "FluidZone.vtu"},
        {mesh::CUT_ZONE, "CutZone.vtu"},
        {mesh::GEOM_ZONE, "SolidZone.vtu"},
    };
    for (const auto& zone : zones) {
        const mesh::VolumeMesh part = volume.extractZone(zone.zone);
        writeFlatPart(
            directory / zone.filename, part.data().points, part.data().connectivity,
            8, ascii_vtu_detail::kVtkHexahedron
        );
    }
    for (int face = 0; face < mesh::kDomainBoundaryCount; ++face) {
        const auto patch = volume.extractBoundary(static_cast<mesh::DomainBoundary>(face));
        writeFlatPart(
            directory / (patch.name + ".vtu"), patch.points, patch.quads, 4, ascii_vtu_detail::kVtkQuad
        );
    }
    ascii_vtu_detail::writePart(
        directory / "geom.vtu", geometry.positions.size(), geometry.triangles.size(),
        3, ascii_vtu_detail::kVtkTriangle, "UInt32",
        [&geometry](std::ostream& out) {
            for (const mesh::Vec3d& point : geometry.positions) {
                out << point.x << ' ' << point.y << ' ' << point.z << '\n';
            }
        },
        [&geometry](std::ostream& out) {
            for (const mesh::Triangle& triangle : geometry.triangles) {
                out << triangle.v0 << ' ' << triangle.v1 << ' ' << triangle.v2 << '\n';
            }
        }
    );
}

}  // namespace foundation
