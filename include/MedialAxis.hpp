#pragma once

#include "SurfaceData.hpp"
#include "MedialContact.hpp"

namespace feature {

struct MedialBall {
    double center[3];
    double radius;
    int contact;  // Morton-sorted witness triangle, or -1 for an invalid sample
    double contactDistance;  // Euclidean chord from the anchor to the witness
    medial::ContactClass classification = medial::ContactClass::Uncertain;
    double contactAngleDegrees = 0;
};

// Writes 2*triangleCount device records on the default stream. Slots 2*i
// and 2*i+1 sample the centroid along the positive and negative geometric
// winding normal of sorted face i. The cap is inclusive (+infinity allowed).
// A missing contact within the cap, a degenerate anchor, or zero clearance
// gives radius 0 and contact -1. Contact points at the anchor itself do not
// constitute a second tangency. The raw sphere is preserved independently of contact classification.
// Only SmoothLocal contacts are omitted from gap sizing.
void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls);

struct FaceAdjacency;
// Reuses curvature's exact-welded manifold adjacency when already available.
void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls,
                       const FaceAdjacency* adjacency, double sharpAngleDegrees,
                       const unsigned* tieOrder = nullptr);

}  // namespace feature
