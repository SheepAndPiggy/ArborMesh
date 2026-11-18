#pragma once

#include "OcTreeData.hpp"
#include "SurfaceData.hpp"
#include "VolumeMesh.hpp"

#include <cstddef>
#include <vector>

namespace walldist {

struct WallDistanceStats {
    std::size_t pointCount = 0;
    std::size_t negativeCount = 0;   // points on the inside (GEOM side)
    double minDistance = 0.0;        // most negative value
    double maxDistance = 0.0;
    double seconds = 0.0;            // GPU time of the query kernel
};

// Signed wall distance at every point of `points` (x, y, z triples):
// |value| is the exact Euclidean distance to the nearest surface triangle,
// the sign is + on the side the surface normals point to (outside / fluid)
// and - on the other side. One LBVH nearest-point query per point, all on
// the GPU. The result has points.size() / 3 entries.
std::vector<double> computeSignedDistance(
    const surface::SurfaceData& surface,
    const std::vector<double>& points,
    WallDistanceStats* stats = nullptr
);

// Same for the corners of a volume mesh: fills mesh.data().pointDistance.
WallDistanceStats computeCornerWallDistance(
    const surface::SurfaceData& surface,
    mesh::VolumeMesh& volume
);

}  // namespace walldist
