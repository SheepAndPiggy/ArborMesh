#pragma once
#include "SurfaceMesh.hpp"
#include "SurfaceQuality.hpp"
#include "VtuReader.hpp"
#include "StlReader.hpp"

#include <iomanip>
#include <iostream>

namespace mesh_io {
inline mesh::MeshIR readBoundary(const std::string& path,mesh::QuadSplit split,
                                 mesh::QuadSplitReport* report=nullptr) {
    return mesh::detectMeshFileType(path)==mesh::MeshFileType::Vtu
        ? mesh::readVtu(path,split,report) : mesh::readStl(path);
}

inline int checkSurface(const std::string& path,bool requireClosed,mesh::QuadSplit split) {
    mesh::QuadSplitReport report;
    const auto wall=readBoundary(path,split,&report);
    const auto q=mesh::inspectSurface(wall.geometry);
    const auto& tags=wall.attributes;
    const char* status=!q.valid() ? "invalid" : q.closed() ? "closed" : "open";
    if (!wall.metadata.quad_starts.empty())
        std::cout<<"original_nonmanifold_edges="<<report.nonManifoldInputEdges
                 <<" diagonal_conflicts="<<report.diagonalConflicts
                 <<" rotated_quads="<<report.rotatedQuads<<'\n';
    std::cout<<std::setprecision(17)<<"surface="<<status<<" vertices="<<wall.geometry.positions.size()
             <<" triangles="<<wall.geometry.triangles.size()<<" edges="<<q.edges<<" components="<<q.components
             <<" unused_vertices="<<q.unusedVertices<<'\n'
             <<"boundary_edges="<<q.boundaryEdges<<" nonmanifold_edges="<<q.nonManifoldEdges
             <<" nonmanifold_vertices="<<q.nonManifoldVertices<<" winding_conflicts="<<q.windingConflicts
             <<" duplicate_faces="<<q.duplicateFaces<<" degenerate_faces="<<q.degenerateFaces<<'\n'
             <<"area="<<q.area<<" min_shape="<<q.minShape<<'\n';
    auto face=[&](const char* what,unsigned i) {
        if (i==UINT32_MAX) return;
        std::cout<<what<<" input_face_id="<<i;
        if (!tags.region_ids.empty()) std::cout<<" region_id="<<tags.region_ids.at(i);
        if (!tags.source_face_ids.empty()) std::cout<<" source_face_id="<<tags.source_face_ids.at(i);
        std::cout<<'\n';
    };
    face("worst_shape",q.worstFace);
    face("first_boundary",q.firstBoundary);
    face("first_defect",q.firstDefect);
    if (q.closed() || q.zeroVolumeShells)
        std::cout<<"signed_volume="<<q.signedVolume<<" positive_shells="<<q.positiveShells
                 <<" negative_shells="<<q.negativeShells<<" zero_volume_shells="<<q.zeroVolumeShells<<'\n';
    if (requireClosed && !q.closed()) std::cerr<<"closed surface required\n";
    return q.valid() && (!requireClosed || q.closed()) ? 0 : 1;
}
} // namespace mesh_io
