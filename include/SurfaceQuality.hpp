#pragma once
#include "MeshIR.hpp"

namespace mesh {

// Read-only host preflight. Topology follows vertex IDs, never a welding tolerance.
struct SurfaceQuality {
    std::size_t edges=0,components=0,unusedVertices=0;
    std::size_t boundaryEdges=0,nonManifoldEdges=0,nonManifoldVertices=0;
    std::size_t windingConflicts=0,duplicateFaces=0,degenerateFaces=0;
    std::size_t positiveShells=0,negativeShells=0,zeroVolumeShells=0;
    long double area=0,signedVolume=0; // volume only defined for closed inputs
    long double minShape=1; // 4 sqrt(3) area / sum of squared edge lengths
    unsigned worstFace=UINT32_MAX,firstDefect=UINT32_MAX,firstBoundary=UINT32_MAX;

    bool valid() const {
        return !(nonManifoldEdges || nonManifoldVertices || windingConflicts ||
                 duplicateFaces || degenerateFaces || zeroVolumeShells);
    }
    bool closed() const {return valid() && !boundaryEdges && components;}
};

// Checks indexed triangle topology and metrics, not self-intersection or nesting.
SurfaceQuality inspectSurface(const Geometry& geometry);

} // namespace mesh
