#pragma once
#include "SurfaceData.hpp"

namespace surface {
// Refit a triangle hierarchy without changing its ordering or topology.
void refitTriangles(LbvhView posed, const int* parents, int* arrivals, BoxF* boxes);
}
