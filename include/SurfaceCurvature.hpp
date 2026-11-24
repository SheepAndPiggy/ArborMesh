#pragma once

#include "SurfaceData.hpp"

namespace feature {

// Device outputs follow bvh.triangles order. Bit e denotes edge (e,(e+1)%3).
// A manifold edge is sharp when its winding-normal angle exceeds the threshold.
// Open boundaries terminate fans; edges with >2 valid faces are sharp.
// Degenerate faces do not participate. All copies of a sharp endpoint get hMin.
void computeCurvature(surface::LbvhView bvh, double sharpAngleDegrees, double pointsPerCircle,
                      double hMin, double hMax, double* cornerH, unsigned char* sharpEdges);

}  // namespace feature
