#pragma once
#include "SurfaceData.hpp"

namespace surface {
void refitBoxes(const BoxTree& tree, const BoxD* bounds, const int* parents, int* arrivals, BoxF* boxes);
}
