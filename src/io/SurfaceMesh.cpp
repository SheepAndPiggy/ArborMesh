#include "SurfaceMesh.hpp"

#include "StlReader.hpp"
#include "VtuReader.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace mesh {
namespace {

std::string lowercaseExtension(const std::string& path) {
    std::string extension =
        std::filesystem::path(path).extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        }
    );
    return extension;
}

MeshIR readMeshFile(const std::string& path, MeshFileType fileType) {
    switch (fileType) {
    case MeshFileType::Stl:
        return readStl(path);
    case MeshFileType::Vtu:
        return readVtu(path);
    case MeshFileType::Auto:
        break;
    }
    throw std::invalid_argument("SurfaceMesh: unresolved mesh file type");
}

}  // namespace

std::string_view meshFileTypeName(MeshFileType type) noexcept {
    switch (type) {
    case MeshFileType::Auto:
        return "Auto";
    case MeshFileType::Stl:
        return "STL";
    case MeshFileType::Vtu:
        return "VTU";
    }
    return "Unknown";
}

std::string_view surfaceMeshKindName(SurfaceMeshKind kind) noexcept {
    switch (kind) {
    case SurfaceMeshKind::Generic:
        return "Generic";
    case SurfaceMeshKind::Object:
        return "Object";
    case SurfaceMeshKind::RefinementRegion:
        return "RefinementRegion";
    }
    return "Unknown";
}

MeshFileType detectMeshFileType(const std::string& path) {
    const std::string extension = lowercaseExtension(path);
    if (extension == ".stl") {
        return MeshFileType::Stl;
    }
    if (extension == ".vtu") {
        return MeshFileType::Vtu;
    }
    throw std::invalid_argument(
        "SurfaceMesh: unsupported mesh file extension '" + extension +
        "'; expected .stl or .vtu"
    );
}

SurfaceMesh::SurfaceMesh(
    const std::string& path,
    MeshFileType fileType
) {
    load(path, fileType);
}

void SurfaceMesh::load(
    const std::string& path,
    MeshFileType fileType
) {
    if (path.empty()) {
        throw std::invalid_argument("SurfaceMesh: input path is empty");
    }

    const MeshFileType resolvedType = fileType == MeshFileType::Auto
        ? detectMeshFileType(path)
        : fileType;

    MeshIR loaded = readMeshFile(path, resolvedType);
    mesh_ = std::move(loaded);
    fileType_ = resolvedType;
}

void SurfaceMesh::writeVtu(
    const std::string& path,
    VtuOutputEncoding encoding
) const {
    mesh::writeVtu(path, mesh_, encoding);
}

bool SurfaceMesh::empty() const noexcept {
    return mesh_.geometry.triangles.empty();
}

std::size_t SurfaceMesh::vertexCount() const noexcept {
    return mesh_.geometry.positions.size();
}

std::size_t SurfaceMesh::triangleCount() const noexcept {
    return mesh_.geometry.triangles.size();
}

MeshFileType SurfaceMesh::fileType() const noexcept {
    return fileType_;
}

SurfaceMeshKind SurfaceMesh::kind() const noexcept {
    return SurfaceMeshKind::Generic;
}

const MeshIR& SurfaceMesh::mesh() const noexcept {
    return mesh_;
}

MeshIR& SurfaceMesh::mesh() noexcept {
    return mesh_;
}

const Geometry& SurfaceMesh::geometry() const noexcept {
    return mesh_.geometry;
}

Geometry& SurfaceMesh::geometry() noexcept {
    return mesh_.geometry;
}

const Attributes& SurfaceMesh::attributes() const noexcept {
    return mesh_.attributes;
}

Attributes& SurfaceMesh::attributes() noexcept {
    return mesh_.attributes;
}

const Metadata& SurfaceMesh::metadata() const noexcept {
    return mesh_.metadata;
}

Metadata& SurfaceMesh::metadata() noexcept {
    return mesh_.metadata;
}

}  // namespace mesh
