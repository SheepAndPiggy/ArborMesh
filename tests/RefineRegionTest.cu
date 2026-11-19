#include "OcTreeData.hpp"
#include "RefineRegion.hpp"
#include "SurfaceData.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using octree::GridGeometry;
using octree::Level;
using octree::MortonCode;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Closed box surface with outward corner normals (or inward when flip).
mesh::MeshIR boxMesh(const double lo[3], const double hi[3], bool flip = false) {
    mesh::MeshIR m;
    for (int k = 0; k < 8; ++k) {
        m.geometry.positions.push_back({
            (k & 1) ? hi[0] : lo[0],
            (k & 2) ? hi[1] : lo[1],
            (k & 4) ? hi[2] : lo[2],
        });
    }
    // Counter-clockwise seen from outside.
    const mesh::VertexID quads[6][4] = {
        {0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
        {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6},
    };
    const mesh::Vec3d normals[6] = {
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1},
    };
    for (int f = 0; f < 6; ++f) {
        const auto& q = quads[f];
        mesh::Vec3d n = normals[f];
        if (flip) {
            n = {-n.x, -n.y, -n.z};
        }
        m.geometry.triangles.push_back({q[0], q[1], q[2]});
        m.geometry.triangles.push_back({q[0], q[2], q[3]});
        for (int k = 0; k < 6; ++k) {
            m.attributes.corner_normals.push_back(n);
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

bool hitsTriangles(const std::vector<surface::TriangleD>& tris, const surface::BoxD& box) {
    for (const surface::TriangleD& t : tris) {
        if (surface::triangleIntersectsBox(t, box)) {
            return true;
        }
    }
    return false;
}

bool boxOverlapsBox(const surface::BoxD& a, const double lo[3], const double hi[3]) {
    for (int k = 0; k < 3; ++k) {
        if (a.lo[k] > hi[k] || lo[k] > a.hi[k]) {
            return false;
        }
    }
    return true;
}

bool boxOverlapsSphere(const surface::BoxD& b, const double c[3], double r) {
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double d = std::max({b.lo[k] - c[k], 0.0, c[k] - b.hi[k]});
        d2 += d * d;
    }
    return d2 <= r * r;
}

struct Cylinder {
    double p0[3];
    double p1[3];
    double radius;

    void project(const double x[3], double out[3]) const {
        double axis[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        for (double& v : axis) v /= length;
        const double rel[3] = {x[0] - p0[0], x[1] - p0[1], x[2] - p0[2]};
        double t = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
        const double radial[3] = {rel[0] - t * axis[0], rel[1] - t * axis[1], rel[2] - t * axis[2]};
        const double rl = std::sqrt(radial[0] * radial[0] + radial[1] * radial[1] + radial[2] * radial[2]);
        t = std::clamp(t, 0.0, length);
        const double s = rl > radius ? radius / rl : 1.0;
        for (int k = 0; k < 3; ++k) out[k] = p0[k] + t * axis[k] + s * radial[k];
    }

    bool contains(const double x[3]) const {
        double q[3];
        project(x, q);
        return std::abs(q[0] - x[0]) + std::abs(q[1] - x[1]) + std::abs(q[2] - x[2]) < 1e-15;
    }

    // Smallest distance from the axis over the points of the box that lie
    // between the cap planes (inf when none does), by dense sampling of the
    // box followed by a local pattern search. Used as the reference: the
    // cylinder overlaps the box iff the value is <= radius.
    double radialDistance(const surface::BoxD& b) const {
        double axis[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        for (double& v : axis) v /= length;
        auto eval = [&](const double x[3]) {
            const double rel[3] = {x[0] - p0[0], x[1] - p0[1], x[2] - p0[2]};
            const double t = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
            if (t < 0.0 || t > length) {
                return 1e300;
            }
            double r2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double d = rel[k] - t * axis[k];
                r2 += d * d;
            }
            return std::sqrt(r2);
        };
        const int n = 8;
        double best = 1e300;
        double x[3] = {0, 0, 0};
        for (int i = 0; i <= n; ++i) {
            for (int j = 0; j <= n; ++j) {
                for (int k = 0; k <= n; ++k) {
                    const double q[3] = {
                        b.lo[0] + (b.hi[0] - b.lo[0]) * i / n,
                        b.lo[1] + (b.hi[1] - b.lo[1]) * j / n,
                        b.lo[2] + (b.hi[2] - b.lo[2]) * k / n,
                    };
                    const double v = eval(q);
                    if (v < best) {
                        best = v;
                        for (int m = 0; m < 3; ++m) x[m] = q[m];
                    }
                }
            }
        }
        if (best >= 1e300) {
            return best;
        }
        double step[3];
        for (int m = 0; m < 3; ++m) step[m] = (b.hi[m] - b.lo[m]) / n;
        for (int it = 0; it < 200; ++it) {
            bool improved = false;
            for (int m = 0; m < 3; ++m) {
                for (const double sgn : {-1.0, 1.0}) {
                    double q[3] = {x[0], x[1], x[2]};
                    q[m] = std::clamp(q[m] + sgn * step[m], b.lo[m], b.hi[m]);
                    const double v = eval(q);
                    if (v < best) {
                        best = v;
                        for (int c = 0; c < 3; ++c) x[c] = q[c];
                        improved = true;
                    }
                }
            }
            if (!improved) {
                for (double& v : step) v *= 0.5;
            }
        }
        return best;
    }

    // Lower bound of the overlap test: some sample of the box lies inside.
    bool sampledOverlap(const surface::BoxD& b) const {
        const int n = 7;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    const double x[3] = {
                        b.lo[0] + (b.hi[0] - b.lo[0]) * i / (n - 1),
                        b.lo[1] + (b.hi[1] - b.lo[1]) * j / (n - 1),
                        b.lo[2] + (b.hi[2] - b.lo[2]) * k / (n - 1),
                    };
                    if (contains(x)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
};

std::size_t findLeaf(const std::vector<MortonCode>& codes, MortonCode p) {
    return static_cast<std::size_t>(std::upper_bound(codes.begin(), codes.end(), p) - codes.begin()) - 1;
}

void checkPartitionAndBalance(const GridGeometry& grid, const octree::OcTreeHostData& h) {
    long double volume = 0.0L;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const MortonCode last = octree::lastDescendant(grid, h.codes[i], h.levels[i]);
        if (i + 1 < h.codes.size()) {
            check(h.codes[i + 1] > last, "leaves overlap or are unsorted");
        }
        const std::uint32_t s = octree::cellUnits(grid, h.levels[i]);
        volume += static_cast<long double>(s) * s * s;
        std::uint32_t u[3];
        morton::decode(h.codes[i], u[0], u[1], u[2]);
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = 0; side < 2; ++side) {
                std::uint32_t p[3];
                for (int a = 0; a < 3; ++a) p[a] = u[a] + s / 2;
                if (side == 0) {
                    if (u[axis] == 0) continue;
                    p[axis] = u[axis] - 1;
                } else {
                    if (u[axis] + s >= grid.unitCount[axis]) continue;
                    p[axis] = u[axis] + s;
                }
                const std::size_t j = findLeaf(h.codes, morton::encode(p[0], p[1], p[2]));
                const int d = int(h.levels[i]) - int(h.levels[j]);
                check(d <= 1 && d >= -1, "face 2:1 violation");
            }
        }
        if ((h.flags[i] & octree::LeafSurface) != 0) {
            // Probe the midpoint of each incident face/edge in lattice units.
            for (int x = -1; x <= 1; ++x) {
                for (int y = -1; y <= 1; ++y) {
                    for (int z = -1; z <= 1; ++z) {
                        const int n = (x != 0) + (y != 0) + (z != 0);
                        if (n == 0 || n == 3) continue;
                        const int direction[3] = {x, y, z};
                        std::uint32_t p[3];
                        bool inside = true;
                        for (int a = 0; a < 3; ++a) {
                            const auto q = std::int64_t{u[a]} +
                                (direction[a] < 0 ? -1 : std::int64_t{direction[a] > 0 ? s : s / 2});
                            inside = inside && q >= 0 && q < grid.unitCount[a];
                            p[a] = static_cast<std::uint32_t>(q);
                        }
                        if (!inside) continue;
                        const auto j = findLeaf(h.codes, morton::encode(p[0], p[1], p[2]));
                        check((h.flags[j] & octree::LeafSurface) != 0 || h.levels[j] >= h.levels[i],
                              "coarser non-CUT face/edge neighbor after region refinement");
                    }
                }
            }
        }
    }
    const long double expected =
        static_cast<long double>(grid.unitCount[0]) * grid.unitCount[1] * grid.unitCount[2];
    check(volume == expected, "leaves do not cover the domain");
}

surface::BoxD parentBox(const GridGeometry& grid, MortonCode code, Level level) {
    const unsigned bits = 3u * (grid.unitLevel - level + 1);
    const MortonCode parent = code & ~((MortonCode{1} << bits) - 1u);
    return octree::cellBox(grid, parent, static_cast<Level>(level - 1));
}

const octree::Domain kDomain{{0.0, 0.0, 0.0}, {4.0, 3.0, 2.0}};
const mesh::Vec3d kRoot{2.0, 1.0, 0.5};
const double kObjLo[3] = {1.1371, 0.8123, 0.4317};
const double kObjHi[3] = {2.6519, 2.1377, 1.3911};
constexpr Level kObjectLevel = 4;

// Volume regions of every shape.
void testVolumeRegions() {
    const mesh::MeshIR object = boxMesh(kObjLo, kObjHi);
    surface::SurfaceData objectSurface(object);
    octree::OcTreeData tree(kDomain, kRoot);
    tree.refineToSurface(objectSurface, kObjectLevel);
    tree.balance();

    const double boxLo[3] = {0.2, 0.2, 0.2};
    const double boxHi[3] = {1.0, 1.4, 0.9};
    const double sphereC[3] = {3.3, 2.2, 1.2};
    const double sphereR = 0.45;
    const Cylinder cyl{{0.3, 2.6, 0.3}, {3.6, 1.9, 1.7}, 0.12};
    const double meshLo[3] = {2.9, 0.15, 0.15};
    const double meshHi[3] = {3.8, 0.75, 0.65};

    std::vector<refine::RefineRegion> regions;
    regions.push_back(refine::RefineRegion::box({{boxLo[0], boxLo[1], boxLo[2]}, {boxHi[0], boxHi[1], boxHi[2]}},
                                                5, refine::RefineMode::Volume));
    regions.push_back(refine::RefineRegion::sphere({{sphereC[0], sphereC[1], sphereC[2]}, sphereR},
                                                   6, refine::RefineMode::Volume));
    regions.push_back(refine::RefineRegion::mesh(boxMesh(meshLo, meshHi), 6, refine::RefineMode::Volume));
    regions.push_back(refine::RefineRegion::cylinder(
        {{cyl.p0[0], cyl.p0[1], cyl.p0[2]}, {cyl.p1[0], cyl.p1[1], cyl.p1[2]}, cyl.radius},
        8, refine::RefineMode::Volume));

    const refine::RegionRefineStats stats = refine::applyRefineRegions(tree, objectSurface, regions);
    const GridGeometry& grid = tree.grid();
    const octree::OcTreeHostData h = tree.download();
    checkPartitionAndBalance(grid, h);
    check(stats.leafCount == h.codes.size(), "stats leaf count is wrong");

    const std::vector<surface::TriangleD> tris = hostTriangles(object.geometry);
    std::size_t topLevel = 0;
    MortonCode lastParent = ~MortonCode{0};
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const Level level = h.levels[i];
        const surface::BoxD box = octree::cellBox(grid, h.codes[i], level);
        const bool cut = hitsTriangles(tris, box);
        check(cut == ((h.flags[i] & octree::LeafSurface) != 0), "surface flag is wrong after regions");
        check((h.flags[i] & (octree::LeafFresh | octree::LeafPending)) == 0, "bookkeeping flags left set");
        Level required = cut ? kObjectLevel : octree::kBaseLevel;
        if (boxOverlapsBox(box, boxLo, boxHi)) required = std::max<Level>(required, 5);
        if (boxOverlapsSphere(box, sphereC, sphereR)) required = std::max<Level>(required, 6);
        if (boxOverlapsBox(box, meshLo, meshHi)) required = std::max<Level>(required, 6);
        if (cyl.sampledOverlap(box)) required = std::max<Level>(required, 8);
        check(level >= required, "leaf " + std::to_string(i) + " is below its required level");
        check(level <= 8, "leaf refined beyond the deepest region");
        if (level == 8) {
            // CUT-neighbor repair may also create level-8 cells outside the cylinder.
            const MortonCode parentCode = h.codes[i] & ~((MortonCode{1} << (3u * (grid.unitLevel - level + 1))) - 1u);
            if (parentCode == lastParent) {
                continue;
            }
            lastParent = parentCode;
            const double d = cyl.radialDistance(parentBox(grid, h.codes[i], level));
            if (d <= cyl.radius * (1.0 + 1e-9)) ++topLevel;
        }
    }
    check(topLevel > 0, "the cylinder refined nothing");
    check(tree.balance().splitCount == 0, "tree not balanced after the regions");

    // Zones still work after the regions.
    const octree::ZoneStats zones = tree.classifyZones({0.05, 0.05, 1.95});
    check(zones.fluidCount > 0 && zones.geomCount > 0 && zones.cutCount > 0, "zones after regions");

    std::cout << "  volume regions: " << stats.iterations << " iterations, " << stats.regionSplits
              << " region splits, balance " << stats.balanceRounds << " rounds / "
              << stats.balanceSplits << " splits, " << stats.leafCount << " leaves\n";
}

// Surface-mode region: only object-cut leaves inside it are refined.
void testSurfaceRegion() {
    const mesh::MeshIR object = boxMesh(kObjLo, kObjHi);
    surface::SurfaceData objectSurface(object);
    octree::OcTreeData tree(kDomain, kRoot);
    tree.refineToSurface(objectSurface, kObjectLevel);
    tree.balance();

    const double lo[3] = {0.5, 0.5, 0.2};
    const double hi[3] = {1.9, 2.5, 1.8};  // covers the -x half of the object
    const std::vector<refine::RefineRegion> regions{
        refine::RefineRegion::box({{lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}}, 8, refine::RefineMode::Surface),
    };
    const refine::RegionRefineStats stats = refine::applyRefineRegions(tree, objectSurface, regions);
    const GridGeometry& grid = tree.grid();
    const octree::OcTreeHostData h = tree.download();
    checkPartitionAndBalance(grid, h);

    const std::vector<surface::TriangleD> tris = hostTriangles(object.geometry);
    std::size_t top = 0;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const Level level = h.levels[i];
        const surface::BoxD box = octree::cellBox(grid, h.codes[i], level);
        const bool cut = hitsTriangles(tris, box);
        check(cut == ((h.flags[i] & octree::LeafSurface) != 0), "surface flag is wrong");
        Level required = cut ? kObjectLevel : octree::kBaseLevel;
        if (cut && boxOverlapsBox(box, lo, hi)) required = 8;
        check(level >= required, "surface-region leaf below its required level");
        if (level == 8) {
            const surface::BoxD parent = parentBox(grid, h.codes[i], level);
            if (cut && boxOverlapsBox(parent, lo, hi) && hitsTriangles(tris, parent)) ++top;
        }
    }
    check(top > 0, "the surface region refined nothing");
    std::cout << "  surface region: " << stats.iterations << " iterations, " << stats.regionSplits
              << " region splits, balance " << stats.balanceRounds << " rounds / "
              << stats.balanceSplits << " splits, " << stats.leafCount << " leaves\n";
}

void testInvalidRegions() {
    const double lo[3] = {0.0, 0.0, 0.0};
    const double hi[3] = {1.0, 1.0, 1.0};
    bool threw = false;
    try {
        refine::RefineRegion::mesh(boxMesh(lo, hi, true), 3, refine::RefineMode::Volume);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "inward normals must be rejected");

    mesh::MeshIR noNormals = boxMesh(lo, hi);
    noNormals.attributes.corner_normals.clear();
    threw = false;
    try {
        refine::RefineRegion::mesh(noNormals, 3, refine::RefineMode::Volume);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a region mesh without normals must be rejected");

    threw = false;
    try {
        refine::RefineRegion::cylinder({{0, 0, 0}, {0, 0, 0}, 1.0}, 3, refine::RefineMode::Volume);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a zero-length cylinder must be rejected");
}

}  // namespace

int main() {
    try {
        testInvalidRegions();
        testVolumeRegions();
        testSurfaceRegion();
    } catch (const std::exception& error) {
        std::cerr << "refine_region_test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "refine_region_test passed\n";
    return 0;
}
