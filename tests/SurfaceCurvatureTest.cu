#include "SurfaceCurvature.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using mesh::Vec3d;
constexpr double pi = 3.14159265358979323846;
constexpr double hMin = 0.01, hMax = 8.0;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Each corner is a separate STL-style vertex, including across the cylinder seam.
void append(mesh::Geometry& g, Vec3d a, Vec3d b, Vec3d c) {
    auto first = static_cast<mesh::VertexID>(g.positions.size());
    g.positions.insert(g.positions.end(), {a, b, c});
    g.triangles.push_back({first, first + 1, first + 2});
}

struct Result {
    unsigned char mask;
    std::array<double, 3> h;
};

std::vector<Result> evaluate(const mesh::Geometry& geometry, double angle = 45, double density = 20,
                             double lo = hMin, double hi = hMax) {
    surface::SurfaceData data(geometry);
    gpu::DeviceArray<double> sizes(3 * data.triangleCount());
    gpu::DeviceArray<unsigned char> edges(data.triangleCount());
    sizes.fillBytes(0xff);
    edges.fillBytes(0xff);
    feature::computeCurvature(data.view(), angle, density, lo, hi, sizes.data(), edges.data());
    auto ids = data.sortedTriangleIds().download();
    auto h = sizes.download();
    auto mask = edges.download();
    std::vector<Result> results(ids.size());
    for (size_t t = 0; t < ids.size(); ++t) {
        results[ids[t]] = {mask[t], {h[3 * t], h[3 * t + 1], h[3 * t + 2]}};
        for (double value : results[ids[t]].h) check(value >= lo && value <= hi, "invalid corner size");
    }
    return results;
}

void checkFace(Result actual, int mask, std::array<double, 3> expected) {
    check(actual.mask == mask, "sharp edge bit in wrong position");
    check(actual.h == expected, "incorrect sharp endpoint or fan contamination");
}

void testFold() {
    mesh::Geometry g;
    append(g, {0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    append(g, {-0., 0, 0}, {1, -1, 0}, {1, 0, 0});  // shared edge 2 (vs edge 0)
    for (auto face : evaluate(g)) checkFace(face, 0, {hMax, hMax, hMax});
    g.positions[4] = {1, 0, 1};
    // The third triangle touches the crease at a point only.
    append(g, {3, 0, 0}, {2, 1, 0}, {1, 0, 0});
    auto folded = evaluate(g);
    checkFace(folded[0], 1, {hMin, hMin, hMax});
    checkFace(folded[1], 4, {hMin, hMax, hMin});
    checkFace(folded[2], 0, {hMax, hMax, hMin});
    // Equality at the specified 90-degree threshold is smooth.
    for (auto face : evaluate(g, 90)) check(face.mask == 0, "angle threshold ignored");
}

void testTiltedPlane() {
    mesh::Geometry g;
    append(g, {1, 2, 3}, {3, 1, 8}, {1, 3, 1});
    append(g, {3, 1, 8}, {3, 3, 4}, {1, 3, 1});
    for (auto face : evaluate(g, 0)) checkFace(face, 0, {hMax, hMax, hMax});
}

void testNonmanifoldAndDegenerate() {
    mesh::Geometry g;
    append(g, {0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    append(g, {2, -1, 0}, {1, 0, 0}, {0, 0, 0});
    append(g, {0, 0, 0}, {1, 0, 0}, {0, 0, 0});  // collapsed face along the shared edge
    append(g, {3, 0, 0}, {4, 0, 0}, {5, 0, 0});  // collinear
    for (auto face : evaluate(g)) checkFace(face, 0, {hMax, hMax, hMax});
    append(g, {0, 0, 0}, {1, 0, 1}, {1, 0, 0});
    auto result = evaluate(g, 180);
    checkFace(result[0], 1, {hMin, hMin, hMax});
    checkFace(result[1], 2, {hMax, hMin, hMin});
    checkFace(result[2], 0, {hMin, hMin, hMin});
    checkFace(result[3], 0, {hMax, hMax, hMax});
    checkFace(result[4], 4, {hMin, hMax, hMin});
}

void testCylinder() {
    constexpr int sides = 12, layers = 6;
    constexpr double radius = 2.3, density = 32;
    // Rotate the cylinder off all coordinate axes, and vary axial edge lengths.
    auto point = [&](int i, int j) -> Vec3d {
        double angle = 2 * pi * (i % sides) / sides;
        double x = radius * std::cos(angle), y = radius * std::sin(angle), z = j * (0.4 + 0.1 * j);
        return {0.8 * x + 0.6 * z, -0.48 * x + 0.6 * y + 0.64 * z, -0.36 * x - 0.8 * y + 0.48 * z};
    };
    mesh::Geometry g;
    for (int j = 0; j < layers; ++j) {
        for (int i = 0; i < sides; ++i) {
            auto a = point(i, j), b = point(i + 1, j), c = point(i + 1, j + 1), d = point(i, j + 1);
            append(g, a, b, c);
            append(g, a, c, d);
        }
    }
    // Attach a disconnected flat fan at one interior vertex (a bow tie).
    Vec3d p = point(0, 3);
    append(g, p, {p.x + 0.01, p.y, p.z}, {p.x, p.y + 0.02, p.z});
    auto result = evaluate(g, 45, density);
    checkFace(result.back(), 0, {hMax, hMax, hMax});
    double expected = 2 * pi * radius / density, maxError = 0;
    for (auto face : result) check(face.mask == 0, "spurious sharp edge on smooth cylinder");
    // Two rings of clearance exclude the open rims' one-sided normal estimates.
    for (int t = 2 * 2 * sides; t < (layers - 2) * 2 * sides; ++t) {
        for (double h : result[t].h) maxError = std::max(maxError, std::abs(h - expected));
    }
    std::printf("Cylinder h = %.12g, max interior absolute error %.3g\n", expected, maxError);
    check(maxError < expected * 1e-10, "transported cylinder tensor disagrees with 1/R");
    auto clamped = evaluate(g, 45, density, expected * 1.1, hMax);
    check(clamped[4 * sides].h[0] == expected * 1.1, "smooth lower bound ignored");
    clamped = evaluate(g, 45, density, hMin, expected * 0.9);
    check(clamped[4 * sides].h[0] == expected * 0.9, "smooth upper bound ignored");
}

}  // namespace

int main() {
    try {
        feature::computeCurvature({}, 45, 20, hMin, hMax, nullptr, nullptr);
        testFold();
        testTiltedPlane();
        testNonmanifoldAndDegenerate();
        testCylinder();
        std::puts("SurfaceCurvatureTest passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SurfaceCurvatureTest: %s\n", error.what());
        return 1;
    }
}
