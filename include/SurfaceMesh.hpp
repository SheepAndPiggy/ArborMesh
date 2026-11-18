#pragma once

#include "MeshIR.hpp"
#include "VtuWriter.hpp"

#include <cstddef>
#include <string>
#include <string_view>

namespace mesh {

enum class MeshFileType {
    Auto,
    Stl,
    Vtu,
};

enum class SurfaceMeshKind {
    Generic,
    Object,
    RefinementRegion,
};

std::string_view meshFileTypeName(MeshFileType type) noexcept;
std::string_view surfaceMeshKindName(SurfaceMeshKind kind) noexcept;

MeshFileType detectMeshFileType(const std::string& path);

class SurfaceMesh {
public:
    SurfaceMesh() = default;
    explicit SurfaceMesh(
        const std::string& path,
        MeshFileType fileType = MeshFileType::Auto
    );
    virtual ~SurfaceMesh() = default;

    SurfaceMesh(const SurfaceMesh&) = default;
    SurfaceMesh& operator=(const SurfaceMesh&) = default;
    SurfaceMesh(SurfaceMesh&&) noexcept = default;
    SurfaceMesh& operator=(SurfaceMesh&&) noexcept = default;

    void load(
        const std::string& path,
        MeshFileType fileType = MeshFileType::Auto
    );

    void writeVtu(
        const std::string& path,
        VtuOutputEncoding encoding = VtuOutputEncoding::Ascii
    ) const;

    bool empty() const noexcept;
    std::size_t vertexCount() const noexcept;
    std::size_t triangleCount() const noexcept;

    MeshFileType fileType() const noexcept;
    virtual SurfaceMeshKind kind() const noexcept;

    const MeshIR& mesh() const noexcept;
    MeshIR& mesh() noexcept;

    const Geometry& geometry() const noexcept;
    Geometry& geometry() noexcept;

    const Attributes& attributes() const noexcept;
    Attributes& attributes() noexcept;

    const Metadata& metadata() const noexcept;
    Metadata& metadata() noexcept;

private:
    MeshIR mesh_;
    MeshFileType fileType_ = MeshFileType::Auto;
};

class ObjectSurfaceMesh final : public SurfaceMesh {
public:
    ObjectSurfaceMesh() = default;

    explicit ObjectSurfaceMesh(
        const std::string& path,
        MeshFileType fileType = MeshFileType::Auto
    )
        : SurfaceMesh(path, fileType) {
    }

    SurfaceMeshKind kind() const noexcept override {
        return SurfaceMeshKind::Object;
    }
};

class RefinementRegionSurfaceMesh final : public SurfaceMesh {
public:
    RefinementRegionSurfaceMesh() = default;

    explicit RefinementRegionSurfaceMesh(
        const std::string& path,
        MeshFileType fileType = MeshFileType::Auto
    )
        : SurfaceMesh(path, fileType) {
    }

    SurfaceMeshKind kind() const noexcept override {
        return SurfaceMeshKind::RefinementRegion;
    }
};

}  // namespace mesh
