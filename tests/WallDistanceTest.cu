#include "IsoSurface.hpp"
#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "SurfaceData.hpp"
#include "TecplotDat.hpp"
#include "VolumeMesh.hpp"
#include "WallDistance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

constexpr double kPi = 3.14159265358979323846;

// UV sphere with outward corner normals.
mesh::MeshIR sphereMesh(const double c[3], double r, int rings, int segments) {
    mesh::MeshIR m;
    m.geometry.positions.push_back({c[0], c[1], c[2] + r});
    for (int i = 1; i < rings; ++i) {
        const double theta = kPi * i / rings;
        for (int j = 0; j < segments; ++j) {
            const double phi = 2.0 * kPi * j / segments;
            m.geometry.positions.push_back({
                c[0] + r * std::sin(theta) * std::cos(phi),
                c[1] + r * std::sin(theta) * std::sin(phi),
                c[2] + r * std::cos(theta),
            });
        }
    }
    m.geometry.positions.push_back({c[0], c[1], c[2] - r});
    const auto ring = [&](int i, int j) {
        return static_cast<mesh::VertexID>(1 + (i - 1) * segments + (j % segments));
    };
    const auto bottom = static_cast<mesh::VertexID>(m.geometry.positions.size() - 1);
    for (int j = 0; j < segments; ++j) {
        m.geometry.triangles.push_back({0, ring(1, j), ring(1, j + 1)});
        for (int i = 1; i < rings - 1; ++i) {
            m.geometry.triangles.push_back({ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)});
            m.geometry.triangles.push_back({ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)});
        }
        m.geometry.triangles.push_back({ring(rings - 1, j), bottom, ring(rings - 1, j + 1)});
    }
    for (const mesh::Triangle& t : m.geometry.triangles) {
        const mesh::Vec3d& a = m.geometry.positions[t.v0];
        const mesh::Vec3d& b = m.geometry.positions[t.v1];
        const mesh::Vec3d& d = m.geometry.positions[t.v2];
        double n[3] = {
            (b.y - a.y) * (d.z - a.z) - (b.z - a.z) * (d.y - a.y),
            (b.z - a.z) * (d.x - a.x) - (b.x - a.x) * (d.z - a.z),
            (b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x),
        };
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (double& v : n) v /= len;
        const double centroid[3] = {(a.x + b.x + d.x) / 3 - c[0], (a.y + b.y + d.y) / 3 - c[1], (a.z + b.z + d.z) / 3 - c[2]};
        check(n[0] * centroid[0] + n[1] * centroid[1] + n[2] * centroid[2] > 0, "sphere winding is inward");
        for (int k = 0; k < 3; ++k) {
            m.attributes.corner_normals.push_back({n[0], n[1], n[2]});
        }
    }
    return m;
}

std::vector<surface::TriangleD> hostTriangles(const mesh::Geometry& g) {
    std::vector<surface::TriangleD> out;
    for (const mesh::Triangle& t : g.triangles) {
        surface::TriangleD tri;
        const mesh::VertexID ids[3] = {t.v0, t.v1, t.v2};
        for (int k = 0; k < 3; ++k) {
            tri.v[k][0] = g.positions[ids[k]].x;
            tri.v[k][1] = g.positions[ids[k]].y;
            tri.v[k][2] = g.positions[ids[k]].z;
        }
        out.push_back(tri);
    }
    return out;
}

// Brute-force unsigned distance to a triangle soup.
double bruteDistance(const std::vector<surface::TriangleD>& tris, const double p[3]) {
    double best = 1e300;
    for (const surface::TriangleD& t : tris) {
        double q[3];
        surface::closestPointOnTriangle(t, p, q);
        const double d = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
        best = std::min(best, d);
    }
    return std::sqrt(best);
}

// Exact signed distance check against brute force at random points and at
// points very close to vertices and edges (where the sign is subtle).
void testSignedDistance() {
    const double c[3] = {0.1, -0.2, 0.3};
    const double r = 0.7;
    const mesh::MeshIR sphere = sphereMesh(c, r, 24, 48);
    const surface::SurfaceData surfaceData(sphere);
    const std::vector<surface::TriangleD> tris = hostTriangles(sphere.geometry);

    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(-1.5, 1.5);
    std::normal_distribution<double> jitter(0.0, 1.0e-4);
    std::vector<double> points;
    for (int i = 0; i < 20000; ++i) {
        points.push_back(c[0] + u(rng));
        points.push_back(c[1] + u(rng));
        points.push_back(c[2] + u(rng));
    }
    for (const mesh::Vec3d& v : sphere.geometry.positions) {  // near vertices
        points.push_back(v.x + jitter(rng));
        points.push_back(v.y + jitter(rng));
        points.push_back(v.z + jitter(rng));
    }
    walldist::WallDistanceStats stats;
    const std::vector<double> d = walldist::computeSignedDistance(surfaceData, points, &stats);
    check(d.size() == points.size() / 3, "distance count is wrong");
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double* p = &points[3 * i];
        const double expected = bruteDistance(tris, p);
        check(std::abs(std::abs(d[i]) - expected) <= 1e-12 * std::max(1.0, expected),
              "unsigned distance differs from brute force at point " + std::to_string(i));
        // Sign from the true sphere (the polyhedron is inscribed: sample
        // only where the two agree, i.e. away from the thin gap).
        const double radial = std::sqrt((p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) +
                                        (p[2] - c[2]) * (p[2] - c[2]));
        if (std::abs(radial - r) > 0.01) {
            check((d[i] < 0) == (radial < r), "wrong sign at point " + std::to_string(i));
        }
    }
    std::cout << "  signed distance: " << d.size() << " points vs brute force, kernel "
              << stats.seconds * 1e3 << " ms\n";
}

// Points whose nearest surface feature is an edge or a vertex of a convex
// and a concave corner: the sign must follow the true inside, which a
// single-face normal gets wrong. Surface: a closed L-shaped prism (one
// reflex edge) made of axis-aligned quads.
void testEdgeVertexSigns() {
    // L-shaped profile in xy extruded along z: (0,0)-(2,0)-(2,1)-(1,1)-(1,2)-(0,2).
    const double profile[6][2] = {{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    mesh::MeshIR m;
    for (int z = 0; z < 2; ++z) {
        for (const auto& p : profile) {
            m.geometry.positions.push_back({p[0], p[1], static_cast<double>(z)});
        }
    }
    auto quad = [&](mesh::VertexID a, mesh::VertexID b, mesh::VertexID c, mesh::VertexID d) {
        m.geometry.triangles.push_back({a, b, c});
        m.geometry.triangles.push_back({a, c, d});
    };
    for (mesh::VertexID i = 0; i < 6; ++i) {
        const mesh::VertexID j = (i + 1) % 6;
        quad(i, j, j + 6, i + 6);  // side walls (counter-clockwise profile -> outward)
    }
    // Caps: fan from vertex 0 (the profile is star-shaped from (0,0)... use
    // two rectangles instead to stay convex).
    m.geometry.triangles.push_back({0, 2, 1});
    m.geometry.triangles.push_back({0, 3, 2});
    m.geometry.triangles.push_back({0, 5, 4});
    m.geometry.triangles.push_back({0, 4, 3});
    m.geometry.triangles.push_back({6, 7, 8});
    m.geometry.triangles.push_back({6, 8, 9});
    m.geometry.triangles.push_back({6, 10, 11});
    m.geometry.triangles.push_back({6, 9, 10});
    const surface::SurfaceData surfaceData(m.geometry);  // winding normals

    auto insideL = [](const double p[3]) {
        if (p[2] <= 0.0 || p[2] >= 1.0) return false;
        const bool a = p[0] > 0.0 && p[0] < 2.0 && p[1] > 0.0 && p[1] < 1.0;
        const bool b = p[0] > 0.0 && p[0] < 1.0 && p[1] > 0.0 && p[1] < 2.0;
        return a || b;
    };
    std::vector<double> points;
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u(-0.5, 2.5);
    for (int i = 0; i < 40000; ++i) {
        points.push_back(u(rng));
        points.push_back(u(rng));
        points.push_back(u(rng) * 0.6 - 0.1);
    }
    // Near the reflex edge x = y = 1 and its end vertices.
    for (int i = 0; i < 2000; ++i) {
        const double t = (i % 100) / 100.0;
        const double a = 0.02 * std::cos(0.1 + i * 0.37);
        const double b = 0.02 * std::sin(0.1 + i * 0.37);
        points.insert(points.end(), {1.0 + a, 1.0 + b, t});
        points.insert(points.end(), {1.0 + a, 1.0 + b, (i % 2) ? 1.0 + 0.01 * t : -0.01 * t});
    }
    const std::vector<double> d = walldist::computeSignedDistance(surfaceData, points);
    std::size_t checked = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double* p = &points[3 * i];
        if (std::abs(d[i]) < 1e-9) continue;  // on the surface
        check((d[i] < 0.0) == insideL(p), "wrong sign near an edge/vertex at point " + std::to_string(i));
        ++checked;
    }
    std::cout << "  edge/vertex signs: " << checked << " points on an L-prism (reflex edge)\n";
}

struct EdgeStats {
    std::size_t boundaryEdges = 0;
    std::size_t nonManifoldEdges = 0;
    std::size_t inconsistentEdges = 0;  // same directed edge used twice
};

EdgeStats edgeStats(const mesh::MeshIR& m) {
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> directed;
    for (const mesh::Triangle& t : m.geometry.triangles) {
        const std::uint32_t v[3] = {t.v0, t.v1, t.v2};
        for (int k = 0; k < 3; ++k) {
            ++directed[{v[k], v[(k + 1) % 3]}];
        }
    }
    EdgeStats s;
    for (const auto& [edge, count] : directed) {
        if (count > 1) ++s.inconsistentEdges;
        const auto reverse = directed.find({edge.second, edge.first});
        const int back = reverse == directed.end() ? 0 : reverse->second;
        if (back == 0) ++s.boundaryEdges;
        if (count + back > 2) ++s.nonManifoldEdges;
    }
    return s;
}

// Signed volume (divergence theorem).
double enclosedVolume(const mesh::MeshIR& m) {
    double v = 0.0;
    for (const mesh::Triangle& t : m.geometry.triangles) {
        const mesh::Vec3d& a = m.geometry.positions[t.v0];
        const mesh::Vec3d& b = m.geometry.positions[t.v1];
        const mesh::Vec3d& c = m.geometry.positions[t.v2];
        v += (a.x * (b.y * c.z - b.z * c.y) - a.y * (b.x * c.z - b.z * c.x) + a.z * (b.x * c.y - b.y * c.x)) / 6.0;
    }
    return v;
}

void testPipelineAndIso(bool uniform) {
    const double c[3] = {0.0137, 0.0211, -0.0093};
    const double r = 0.6;
    const mesh::MeshIR sphere = sphereMesh(c, r, 64, 128);
    const surface::SurfaceData surfaceData(sphere);

    const octree::Domain domain{{-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0}};
    octree::OcTreeData tree(domain, {1.0, 1.0, 1.0});
    if (uniform) {
        // Surface leaves at level 5 (Foundation numbering: base grid = level 1).
        tree.refineToSurface(surfaceData, 5);
        tree.balance();
    } else {
        tree.refineToSurface(surfaceData, 6);
        tree.balance();
    }
    tree.classifyZones({-0.95, -0.95, -0.95});
    mesh::VolumeMesh volume = octree::toVolumeMesh(tree);
    const walldist::WallDistanceStats ws = walldist::computeCornerWallDistance(surfaceData, volume);
    check(volume.hasPointDistance(), "volume has no distance");
    check(ws.negativeCount > 0 && ws.negativeCount < ws.pointCount, "distance has no sign change");

    // Corner signs agree with the zones: points of GEOM cells are inside,
    // points of FLUID cells outside (cut cells straddle the surface).
    const mesh::VolumeData& d = volume.data();
    for (std::size_t cell = 0; cell < volume.cellCount(); ++cell) {
        if (d.zone[cell] == mesh::CUT_ZONE) continue;
        for (int k = 0; k < 8; ++k) {
            const double v = d.pointDistance[static_cast<std::size_t>(d.connectivity[8 * cell + k])];
            if (d.zone[cell] == mesh::GEOM_ZONE) check(v <= 0.0, "GEOM corner with positive distance");
            if (d.zone[cell] == mesh::FLUID_ZONE) check(v >= 0.0, "FLUID corner with negative distance");
        }
    }

    // DAT round trip.
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "meshrefine_walldistance_test";
    std::filesystem::create_directories(dir);
    const std::string dat = (dir / (uniform ? "uniform.dat" : "adaptive.dat")).string();
    mesh::writeTecplotDat(dat, mesh::toTecplotZone(volume));
    const mesh::VolumeMesh back = mesh::fromTecplotZone(mesh::readTecplotDat(dat));
    check(back.data().points == d.points, "DAT points differ after the round trip");
    check(back.data().connectivity == d.connectivity, "DAT connectivity differs");
    check(back.data().pointDistance == d.pointDistance, "DAT wall distance differs");
    check(back.data().level == d.level && back.data().zone == d.zone, "DAT level/zone differ");

    // Iso-surface from the DAT.
    iso::IsoSurfaceStats is;
    const mesh::MeshIR surfaceOut = iso::extractIsoSurface(back, 0.0, &is);
    check(is.triangleCount > 0, "empty iso-surface");
    const EdgeStats es = edgeStats(surfaceOut);
    const double volumeIso = enclosedVolume(surfaceOut);
    const double exact = 4.0 / 3.0 * kPi * r * r * r;
    double maxError = 0.0;
    const std::vector<surface::TriangleD> tris = hostTriangles(sphere.geometry);
    for (const mesh::Vec3d& v : surfaceOut.geometry.positions) {
        const double p[3] = {v.x, v.y, v.z};
        maxError = std::max(maxError, bruteDistance(tris, p));
    }
    const double h = 2.0 / (1 << (uniform ? 4 : 5));  // level 5 / 6 cells
    std::cout << "  " << (uniform ? "uniform " : "adaptive") << ": " << volume.cellCount() << " cells, "
              << ws.pointCount << " points, wall distance " << ws.seconds * 1e3 << " ms; iso "
              << is.triangleCount << " triangles, " << is.vertexCount << " vertices, "
              << is.hangingPointCount << " hanging points, boundary edges " << es.boundaryEdges
              << ", non-manifold " << es.nonManifoldEdges << ", inconsistent " << es.inconsistentEdges
              << ", volume " << volumeIso << " (sphere " << exact << "), max |d| " << maxError
              << " (h " << h << ")\n";
    check(es.inconsistentEdges == 0, "iso-surface orientation is inconsistent");
    check(es.nonManifoldEdges == 0, "iso-surface has non-manifold edges");
    check(volumeIso > 0.0, "iso-surface faces inward");
    check(std::abs(volumeIso - exact) < 0.05 * exact, "iso-surface volume is off");
    check(maxError < 0.5 * h, "iso-surface vertex far from the wall");
    if (uniform) {
        check(es.boundaryEdges == 0, "uniform iso-surface is not closed");
    }
}

}  // namespace

int main() {
    try {
        testSignedDistance();
        testEdgeVertexSigns();
        testPipelineAndIso(true);
        testPipelineAndIso(false);
    } catch (const std::exception& error) {
        std::cerr << "wall_distance_test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "wall_distance_test passed\n";
    return 0;
}
