#pragma once

#include "MedialContact.hpp"
#include <array>
#include <string>
#include <vector>

namespace medial {
struct Point {
    std::array<double, 3> center;
    double radius, chord, featureSize, targetSize, contactAngleDegrees;
    ContactClass classification;
};

void writePointsVtp(const std::string& path, const std::vector<Point>& points);
} // namespace medial
