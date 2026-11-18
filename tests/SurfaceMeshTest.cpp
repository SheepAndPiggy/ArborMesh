#include "SurfaceMesh.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void writeFile(const std::filesystem::path& path, std::string_view contents) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to create SurfaceMesh test file");
    }
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!output) {
        throw std::runtime_error("Unable to write SurfaceMesh test file");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const mesh::ObjectSurfaceMesh object(argv[1]);
            std::cout << "kind="
                      << mesh::surfaceMeshKindName(object.kind())
                      << " file_type="
                      << mesh::meshFileTypeName(object.fileType())
                      << " format=" << object.metadata().source_format
                      << " vertices=" << object.vertexCount()
                      << " triangles=" << object.triangleCount()
                      << '\n';
            return object.empty() ? 1 : 0;
        }
        if (argc == 3) {
            const mesh::ObjectSurfaceMesh object(argv[1]);
            object.writeVtu(
                argv[2],
                mesh::VtuOutputEncoding::AppendedRaw
            );
            const mesh::SurfaceMesh loaded(argv[2]);
            std::cout << "wrote=" << argv[2]
                      << " format=" << loaded.metadata().source_format
                      << " vertices=" << loaded.vertexCount()
                      << " triangles=" << loaded.triangleCount()
                      << '\n';
            return loaded.empty() ? 1 : 0;
        }

        const auto suffix = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        const std::filesystem::path directory =
            std::filesystem::temp_directory_path();
        const std::filesystem::path stlPath =
            directory / ("surface_mesh_" + suffix + ".stl");
        const std::filesystem::path vtuPath =
            directory / ("surface_mesh_" + suffix + ".vtu");

        writeFile(
            stlPath,
            R"(solid surface
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid surface
)"
        );
        writeFile(
            vtuPath,
            R"(<?xml version="1.0"?>
<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="3" NumberOfCells="1">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          0 0 0
          1 0 0
          0 1 0
        </DataArray>
      </Points>
      <Polys>
        <DataArray type="Int32" Name="connectivity" format="ascii">
          0 1 2
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
          0 3
        </DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
)"
        );

        const mesh::SurfaceMesh base(stlPath.string());
        check(base.kind() == mesh::SurfaceMeshKind::Generic,
              "base SurfaceMesh kind is wrong");
        check(base.fileType() == mesh::MeshFileType::Stl,
              "STL auto-detection failed");
        check(base.vertexCount() == 3 && base.triangleCount() == 1,
              "base SurfaceMesh counts are wrong");
        check(!base.empty(), "loaded SurfaceMesh is unexpectedly empty");

        const mesh::ObjectSurfaceMesh object(
            stlPath.string(),
            mesh::MeshFileType::Stl
        );
        check(object.kind() == mesh::SurfaceMeshKind::Object,
              "ObjectSurfaceMesh kind is wrong");
        check(object.metadata().source_format == "STL ASCII",
              "ObjectSurfaceMesh STL format is wrong");

        const std::filesystem::path objectVtuPath =
            directory / ("surface_mesh_object_" + suffix + ".vtu");
        object.writeVtu(
            objectVtuPath.string(),
            mesh::VtuOutputEncoding::AppendedRaw
        );
        const mesh::SurfaceMesh objectRoundTrip(objectVtuPath.string());
        check(objectRoundTrip.fileType() == mesh::MeshFileType::Vtu,
              "SurfaceMesh writeVtu output type is wrong");
        check(objectRoundTrip.vertexCount() == object.vertexCount() &&
                  objectRoundTrip.triangleCount() == object.triangleCount(),
              "SurfaceMesh writeVtu round trip changed counts");

        const mesh::RefinementRegionSurfaceMesh refinement(vtuPath.string());
        check(
            refinement.kind() ==
                mesh::SurfaceMeshKind::RefinementRegion,
            "RefinementRegionSurfaceMesh kind is wrong"
        );
        check(refinement.fileType() == mesh::MeshFileType::Vtu,
              "VTU auto-detection failed");
        check(
            refinement.metadata().source_format == "VTU ASCII",
            "RefinementRegionSurfaceMesh VTU format is wrong"
        );

        const mesh::ObjectSurfaceMesh emptyObject;
        check(emptyObject.kind() == mesh::SurfaceMeshKind::Object,
              "empty ObjectSurfaceMesh kind is wrong");
        check(emptyObject.empty(), "empty ObjectSurfaceMesh is not empty");

        bool unsupportedExtensionRejected = false;
        try {
            const mesh::SurfaceMesh invalid(
                directory / ("surface_mesh_" + suffix + ".obj")
            );
            (void)invalid;
        } catch (const std::invalid_argument&) {
            unsupportedExtensionRejected = true;
        }
        check(unsupportedExtensionRejected,
              "unsupported mesh extension was not rejected");

        std::filesystem::remove(stlPath);
        std::filesystem::remove(vtuPath);
        std::filesystem::remove(objectVtuPath);
        std::cout << "SurfaceMesh reader dispatch tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SurfaceMesh test failed: " << error.what() << '\n';
        return 1;
    }
}
