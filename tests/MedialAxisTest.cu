#include "MedialAxis.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using feature::MedialBall;
using mesh::Vec3d;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, double tol, const std::string& message) {
    check(std::abs(actual - expected) <= tol, message + ": got " + std::to_string(actual)
          + ", expected " + std::to_string(expected));
}

void append(mesh::Geometry& g, Vec3d a, Vec3d b, Vec3d c) {
    const auto i = static_cast<mesh::VertexID>(g.positions.size());
    g.positions.insert(g.positions.end(), {a, b, c});
    g.triangles.push_back({i, i+1, i+2});
}

// Remap both ends to input order so expectations do not depend on Morton keys.
std::vector<MedialBall> sample(const mesh::Geometry& g, double cap) {
    surface::SurfaceData surface;
    surface.build(g, std::vector<Vec3d>(3*g.triangles.size(), {1, 0, 0}));
    gpu::DeviceArray<MedialBall> device(2*surface.triangleCount());
    feature::computeMedialAxis(surface.view(), cap, device.data());
    auto balls = device.download();
    auto ids = surface.sortedTriangleIds().download();
    auto ordered = balls;
    for (size_t i = 0; i < ids.size(); ++i) {
        for (int s = 0; s < 2; ++s) {
            MedialBall b = balls[2*i+s];
            if (b.contact != -1) {
                check(b.contact >= 0 && static_cast<size_t>(b.contact) < ids.size(), "bad witness id");
                check(static_cast<size_t>(b.contact) != i, "self contact");
                b.contact = ids[b.contact];
            } else {
                check(b.radius == 0, "invalid radius");
            }
            ordered[2*ids[i]+s] = b;
        }
    }
    return ordered;
}

constexpr double inf = std::numeric_limits<double>::infinity();

void parallelPlates() {
    // Tilt both long thin plates together. Centroids have large world
    // coordinates, and no vertex is near the opposing contact point.
    mesh::Geometry g;
    const Vec3d corners[] = {{-2.e4, -0.002, 0}, {2.e4, -0.002, 0}, {0, 0.004, 0}};
    constexpr double gap = 0.0002;
    for (double z : {0., gap}) {
        Vec3d p[3];
        for (int i = 0; i < 3; ++i) {
            const Vec3d a = corners[i];
            p[i] = {1.e5 + 0.8*a.x + 0.6*z, 2.e5 + a.y, 3.e5 - 0.6*a.x + 0.8*z};
        }
        append(g, p[0], p[1], p[2]);
    }
    const auto balls = sample(g, inf);
    check(balls[0].contact == 1 && balls[3].contact == 0, "parallel face witness");
    check(balls[1].contact == -1 && balls[2].contact == -1, "outer direction bounded");
    for (const int i : {0, 3}) {
        near(balls[i].radius, gap/2, 5.e-11, "parallel radius");
        near(balls[i].center[0], 1.e5 + 0.6*gap/2, 5.e-11, "parallel center x");
        near(balls[i].center[1], 2.e5, 5.e-11, "parallel center y");
        near(balls[i].center[2], 3.e5 + 0.8*gap/2, 8.e-11, "parallel center z");
    }
}

void almostCoplanar() {
    // A few ULPs above x=z. All input coordinates and their vertical
    // translation are exactly representable, including at the far vertex.
    constexpr double dz = 0x1p-50;
    mesh::Geometry g;
    for (double z : {0., dz}) append(g, {-2,-1,-2+z}, {2,-1,2+z}, {0,2,z});
    auto b = sample(g, inf);
    const double r = dz / (2 * std::sqrt(2.0));
    check(b[0].contact == 1 && b[3].contact == 0, "near-coplanar face witness");
    check(b[1].contact == -1 && b[2].contact == -1, "near-coplanar outer direction");
    near(b[0].radius, r, 1.e-14*r, "near-coplanar gap");
    near(b[3].radius, r, 1.e-14*r, "reverse near-coplanar gap");
    near(b[0].center[0], -dz/4, 1.e-14*r, "near-coplanar center x");
    near(b[0].center[2], dz/4, 1.e-14*r, "near-coplanar center z");
}

mesh::Geometry base() {
    mesh::Geometry g;
    append(g, {-2,-1,0}, {2,-1,0}, {0,2,0});
    return g;
}

void firstContacts() {
    auto g = base();
    const double gap = 1.e-7, slope = 0.25;
    append(g, {-1,-1,gap-slope}, {1,-1,gap+slope}, {0,2,gap});
    const double r = gap / (1 + std::sqrt(1 + slope*slope));
    auto balls = sample(g, inf);
    check(balls[0].contact == 1, "slanted face missed");
    near(balls[0].radius, r, 2.e-16, "slanted face radius");
    // Slanted cap triangle lies to the side of the normal ray. Its
    // horizontal bottom edge is grazed in its interior at (1,0,0.5).
    g = base();
    append(g, {1,-9,0.5}, {1,11,0.5}, {4,0,0.25});
    balls = sample(g, 1.25);
    check(balls[0].contact == 1, "edge contact at cap");
    near(balls[0].radius, 1.25, 1.e-14, "interior edge");
    check(sample(g, 1.249)[0].contact == -1, "cap created a false contact");
    g = base();
    append(g, {1,0,1}, {2,3,1}, {2,-3,1});
    balls = sample(g, inf);
    check(balls[0].contact == 1, "vertex witness");
    near(balls[0].radius, 1, 1.e-14, "vertex radius");
}

void invalidSamples() {
    feature::computeMedialAxis({}, inf, nullptr);
    auto g = base();
    append(g, {0,0,0}, {1,0,0}, {2,0,0});
    append(g, {-2,-1,0}, {2,-1,0}, {0,2,0});
    for (auto b : sample(g, inf)) check(b.contact == -1, "coplanar or degenerate anchor");
    g = base();
    append(g, {0,-1,-1}, {0,1,-1}, {0,0,2});
    auto balls = sample(g, inf);
    check(balls[0].contact == -1 && balls[1].contact == -1, "intersecting anchor");
    for (auto b : sample(g, 0)) check(b.contact == -1, "zero cap");
}

// Independent oracle for ordinary triangles: at each proposed radius,
// project the center onto every other triangle, then bisect the empty /
// occupied interval. Also check the returned center and witness directly.
void compareBruteForce() {
    mesh::Geometry g;
    std::mt19937 rng(4312);
    std::uniform_real_distribution<double> pos(-1, 1);
    std::vector<surface::TriangleD> tris;
    for (int i = 0; i < 48; ++i) {
        const Vec3d c = {pos(rng),pos(rng),pos(rng)};
        Vec3d p[3];
        surface::TriangleD tri;
        for (int j = 0; j < 3; ++j) {
            p[j] = {c.x + 0.2*pos(rng), c.y + 0.2*pos(rng), c.z + 0.2*pos(rng)};
            tri.v[j][0] = p[j].x; tri.v[j][1] = p[j].y; tri.v[j][2] = p[j].z;
        }
        append(g, p[0], p[1], p[2]);
        tris.push_back(tri);
    }
    const double cap = 5;
    const auto balls = sample(g, cap);
    for (size_t i = 0; i < balls.size(); ++i) {
        auto& tri = tris[i/2];
        double a[3], ab[3], ac[3], n[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = (tri.v[0][k]+tri.v[1][k]+tri.v[2][k])/3;
            ab[k] = tri.v[1][k]-tri.v[0][k]; ac[k] = tri.v[2][k]-tri.v[0][k];
        }
        for (int k = 0; k < 3; ++k) {
            int j=(k+1)%3, l=(k+2)%3;
            n[k] = ab[j]*ac[l]-ab[l]*ac[j];
        }
        const double len = std::hypot(n[0], n[1], n[2]);
        for (double& v : n) v *= (i%2 ? -1.0 : 1.0)/len;
        auto distance = [](const surface::TriangleD& t, const double center[3]) {
            double q[3];
            surface::closestPointOnTriangle(t, center, q);
            return std::hypot(q[0]-center[0], q[1]-center[1], q[2]-center[2]);
        };
        auto empty = [&](double r) {
            double c[3];
            for (int k = 0; k < 3; ++k) c[k] = a[k]+r*n[k];
            for (size_t t = 0; t < tris.size(); ++t) {
                if (t != i/2 && distance(tris[t], c) < r) return false;
            }
            return true;
        };
        const auto& b = balls[i];
        if (empty(cap)) {
            check(b.contact == -1, "oracle found no ball within cap");
            continue;
        }
        double lo=0, hi=cap;
        for (int j=0; j<50; ++j) {
            const double mid=(lo+hi)/2;
            if (empty(mid)) lo=mid; else hi=mid;
        }
        check(b.contact >= 0, "missing oracle contact");
        near(b.radius, lo, 2.e-11, "brute force radius");
        for (int k=0; k<3; ++k) near(b.center[k], a[k]+lo*n[k], 2.e-11, "brute force center");
        near(distance(tris[b.contact], b.center), b.radius, 2.e-11, "witness tangency");
        double contact[3];
        surface::closestPointOnTriangle(tris[b.contact], b.center, contact);
        near(b.contactDistance, std::hypot(contact[0] - a[0], contact[1] - a[1], contact[2] - a[2]),
             2.e-11, "anchor-to-contact chord");
    }
}
}  // namespace

int main() {
    try {
        parallelPlates();
        almostCoplanar();
        firstContacts();
        invalidSamples();
        compareBruteForce();
    } catch (const std::exception& e) {
std::cerr << "medial_axis_test failed: " << e.what() << std::endl;
        return 1;
    }
std::cout << "medial_axis_test passed" << std::endl;
}
