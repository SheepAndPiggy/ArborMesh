#include "RefineRegion.hpp"

#include "SurfaceMesh.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace refine {
namespace {

constexpr unsigned kBlockSize = 256;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

void checkLaunch(const char* kernel) {
    gpu::check(cudaGetLastError(), kernel);
}

// Flat device description of one region.
struct RegionGpu {
    std::uint8_t shape;
    std::uint8_t mode;
    octree::Level level;
    double lo[3];  // conservative bounds
    double hi[3];
    double a[3];   // box: min, sphere: center, cylinder: p0
    double b[3];   // box: max, cylinder: p1
    double radius;
    surface::LbvhView bvh;  // mesh regions
};

__device__ bool boxesOverlap(const surface::BoxD& box, const double lo[3], const double hi[3]) {
    return box.lo[0] <= hi[0] && lo[0] <= box.hi[0] &&
           box.lo[1] <= hi[1] && lo[1] <= box.hi[1] &&
           box.lo[2] <= hi[2] && lo[2] <= box.hi[2];
}

__device__ bool sphereOverlapsBox(const RegionGpu& r, const surface::BoxD& box) {
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double c = r.a[k];
        const double d = c < box.lo[k] ? box.lo[k] - c : (c > box.hi[k] ? c - box.hi[k] : 0.0);
        d2 += d * d;
    }
    return d2 <= r.radius * r.radius;
}

// Exact test: closed finite cylinder versus closed box.
//
// Let s(x) = (x - p0) . axis. The cylinder overlaps the box iff some point
// of P = box with 0 <= s <= L lies within the radius of the axis line.
// P is a convex polytope whose vertices are the box corners inside the slab
// plus the crossings of the box edges with the two cap planes. Projecting
// along the axis maps P to the convex hull H of those vertices in the cap
// plane, and the axis to the origin, so the test is dist(origin, H) <= r:
// either the origin lies inside H (no angular gap of pi or more between
// the projected points) or some hull edge - a segment between two of the
// points - comes within r.
__host__ __device__ bool cylinderOverlapsBox(const RegionGpu& r, const surface::BoxD& box) {
    double axis[3] = {r.b[0] - r.a[0], r.b[1] - r.a[1], r.b[2] - r.a[2]};
    const double length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    for (double& v : axis) v /= length;
    // Orthonormal basis (e1, e2) of the cap plane.
    double e1[3];
    if (fabs(axis[0]) < 0.9) {
        e1[0] = 0.0; e1[1] = axis[2]; e1[2] = -axis[1];
    } else {
        e1[0] = -axis[2]; e1[1] = 0.0; e1[2] = axis[0];
    }
    const double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    for (double& v : e1) v /= l1;
    const double e2[3] = {
        axis[1] * e1[2] - axis[2] * e1[1],
        axis[2] * e1[0] - axis[0] * e1[2],
        axis[0] * e1[1] - axis[1] * e1[0],
    };

    double corner[8][3];
    double s[8];
    for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < 3; ++k) {
            corner[c][k] = ((c >> k) & 1) ? box.hi[k] : box.lo[k];
        }
        s[c] = (corner[c][0] - r.a[0]) * axis[0] + (corner[c][1] - r.a[1]) * axis[1] +
               (corner[c][2] - r.a[2]) * axis[2];
    }

    constexpr int kMaxPoints = 8 + 24;
    double px[kMaxPoints];
    double py[kMaxPoints];
    int count = 0;
    auto add = [&](const double x[3]) {
        const double d[3] = {x[0] - r.a[0], x[1] - r.a[1], x[2] - r.a[2]};
        px[count] = d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2];
        py[count] = d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2];
        ++count;
    };
    for (int c = 0; c < 8; ++c) {
        if (s[c] >= 0.0 && s[c] <= length) {
            add(corner[c]);
        }
    }
    // Box edges: corner pairs differing in exactly one bit.
    for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < 3; ++k) {
            const int d = c | (1 << k);
            if (d == c) {
                continue;
            }
            for (int cap = 0; cap < 2; ++cap) {
                const double plane = cap == 0 ? 0.0 : length;
                const double f0 = s[c] - plane;
                const double f1 = s[d] - plane;
                if ((f0 < 0.0 && f1 > 0.0) || (f0 > 0.0 && f1 < 0.0)) {
                    const double t = f0 / (f0 - f1);
                    double x[3];
                    for (int m = 0; m < 3; ++m) {
                        x[m] = corner[c][m] + t * (corner[d][m] - corner[c][m]);
                    }
                    add(x);
                }
            }
        }
    }
    if (count == 0) {
        return false;  // the box misses the slab between the caps
    }

    const double r2 = r.radius * r.radius;
    // Any point or segment within the radius.
    for (int i = 0; i < count; ++i) {
        if (px[i] * px[i] + py[i] * py[i] <= r2) {
            return true;
        }
        for (int j = i + 1; j < count; ++j) {
            const double dx = px[j] - px[i];
            const double dy = py[j] - py[i];
            const double dd = dx * dx + dy * dy;
            double t = dd > 0.0 ? -(px[i] * dx + py[i] * dy) / dd : 0.0;
            t = fmin(fmax(t, 0.0), 1.0);
            const double qx = px[i] + t * dx;
            const double qy = py[i] + t * dy;
            if (qx * qx + qy * qy <= r2) {
                return true;
            }
        }
    }
    // No hull point lies within the radius, so the origin is not on the
    // hull. It is outside iff a tangent line through the origin exists;
    // such a line touches the hull at a vertex p_i and leaves every point
    // on one closed side of it.
    for (int i = 0; i < count; ++i) {
        bool left = false;
        bool right = false;
        const double ni = sqrt(px[i] * px[i] + py[i] * py[i]);
        for (int j = 0; j < count; ++j) {
            if (j == i) {
                continue;
            }
            // Relative tolerance: on the GPU the two products may be fused
            // (FMA), so an exactly-zero cross product is not guaranteed. A
            // point within the tolerance of the line is treated as on it;
            // the origin is then within that distance of the hull, which the
            // segment test above already covers for any useful radius.
            const double nj = sqrt(px[j] * px[j] + py[j] * py[j]);
            const double tolerance = 1.0e-12 * ni * nj;
            const double cr = px[i] * py[j] - py[i] * px[j];
            left = left || cr > tolerance;
            right = right || cr < -tolerance;
        }
        if (!(left && right)) {
            return false;
        }
    }
    return true;
}

// Closed solid bounded by an outward-oriented surface mesh.
__device__ bool meshOverlapsBox(const RegionGpu& r, const surface::BoxD& box) {
    if (surface::boxIntersectsSurface(r.bvh, box)) {
        return true;
    }
    // The box does not touch the boundary, so it is entirely inside or
    // entirely outside: test its center.
    const double c[3] = {
        0.5 * (box.lo[0] + box.hi[0]),
        0.5 * (box.lo[1] + box.hi[1]),
        0.5 * (box.lo[2] + box.hi[2]),
    };
    return surface::nearestSurfacePoint(r.bvh, c).sign < 0;
}

__device__ bool regionOverlapsBox(const RegionGpu& r, const surface::BoxD& box) {
    if (!boxesOverlap(box, r.lo, r.hi)) {
        return false;
    }
    switch (static_cast<RegionShape>(r.shape)) {
    case RegionShape::Box:
        return true;  // the bounds are the box itself
    case RegionShape::Sphere:
        return sphereOverlapsBox(r, box);
    case RegionShape::Cylinder:
        return cylinderOverlapsBox(r, box);
    case RegionShape::Mesh:
        return meshOverlapsBox(r, box);
    }
    return false;
}

// Required level of every pending leaf; leaves below it are marked for
// splitting. Pending is cleared once a leaf has been evaluated.
__global__ void evaluateRegions(
    octree::GridGeometry grid,
    const octree::MortonCode* codes,
    const octree::Level* levels,
    std::uint32_t count,
    const RegionGpu* regions,
    int regionCount,
    std::uint8_t* flags,
    std::uint8_t* split
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || (flags[i] & octree::LeafPending) == 0) {
        return;
    }
    const std::uint8_t f = flags[i];
    const octree::Level level = levels[i];
    const bool onSurface = (f & octree::LeafSurface) != 0;
    const surface::BoxD box = octree::cellBox(grid, codes[i], level);
    octree::Level required = level;
    for (int k = 0; k < regionCount; ++k) {
        const RegionGpu& r = regions[k];
        if (r.level <= required) {
            continue;
        }
        if (static_cast<RefineMode>(r.mode) == RefineMode::Surface && !onSurface) {
            continue;
        }
        if (regionOverlapsBox(r, box)) {
            required = r.level;
        }
    }
    split[i] = required > level ? 1 : 0;
    flags[i] = static_cast<std::uint8_t>(f & ~octree::LeafPending);
}

surface::BoxD emptyBounds() {
    surface::BoxD b;
    for (int k = 0; k < 3; ++k) {
        b.lo[k] = std::numeric_limits<double>::infinity();
        b.hi[k] = -std::numeric_limits<double>::infinity();
    }
    return b;
}

void requireFinite(const mesh::Vec3d& v, const char* what) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw std::invalid_argument(std::string("RefineRegion: ") + what + " is not finite");
    }
}

}  // namespace

RefineRegion RefineRegion::box(const BoxShape& shape, octree::Level level, RefineMode mode) {
    requireFinite(shape.min, "box min");
    requireFinite(shape.max, "box max");
    if (!(shape.min.x < shape.max.x && shape.min.y < shape.max.y && shape.min.z < shape.max.z)) {
        throw std::invalid_argument("RefineRegion: box min must be below box max on every axis");
    }
    RefineRegion r;
    r.shape_ = RegionShape::Box;
    r.mode_ = mode;
    r.level_ = level;
    r.box_ = shape;
    r.bounds_ = {{shape.min.x, shape.min.y, shape.min.z}, {shape.max.x, shape.max.y, shape.max.z}};
    r.name_ = "box";
    return r;
}

RefineRegion RefineRegion::sphere(const SphereShape& shape, octree::Level level, RefineMode mode) {
    requireFinite(shape.center, "sphere center");
    if (!(shape.radius > 0.0) || !std::isfinite(shape.radius)) {
        throw std::invalid_argument("RefineRegion: sphere radius must be positive");
    }
    RefineRegion r;
    r.shape_ = RegionShape::Sphere;
    r.mode_ = mode;
    r.level_ = level;
    r.sphere_ = shape;
    const double c[3] = {shape.center.x, shape.center.y, shape.center.z};
    for (int k = 0; k < 3; ++k) {
        r.bounds_.lo[k] = c[k] - shape.radius;
        r.bounds_.hi[k] = c[k] + shape.radius;
    }
    r.name_ = "sphere";
    return r;
}

RefineRegion RefineRegion::cylinder(const CylinderShape& shape, octree::Level level, RefineMode mode) {
    requireFinite(shape.p0, "cylinder p0");
    requireFinite(shape.p1, "cylinder p1");
    if (!(shape.radius > 0.0) || !std::isfinite(shape.radius)) {
        throw std::invalid_argument("RefineRegion: cylinder radius must be positive");
    }
    const double p0[3] = {shape.p0.x, shape.p0.y, shape.p0.z};
    const double p1[3] = {shape.p1.x, shape.p1.y, shape.p1.z};
    double axis[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (!(length > 0.0)) {
        throw std::invalid_argument("RefineRegion: cylinder end points must differ");
    }
    RefineRegion r;
    r.shape_ = RegionShape::Cylinder;
    r.mode_ = mode;
    r.level_ = level;
    r.cylinder_ = shape;
    for (int k = 0; k < 3; ++k) {
        const double a = axis[k] / length;
        // Extent of the cap disc along axis k.
        const double e = shape.radius * std::sqrt(std::max(0.0, 1.0 - a * a));
        r.bounds_.lo[k] = std::min(p0[k], p1[k]) - e;
        r.bounds_.hi[k] = std::max(p0[k], p1[k]) + e;
    }
    r.name_ = "cylinder";
    return r;
}

RefineRegion RefineRegion::meshFile(const std::string& path, octree::Level level, RefineMode mode) {
    const mesh::SurfaceMesh surfaceMesh(path);
    RefineRegion r = mesh(surfaceMesh.mesh(), level, mode);
    r.name_ = path;
    return r;
}

RefineRegion RefineRegion::mesh(const mesh::MeshIR& surfaceMesh, octree::Level level, RefineMode mode) {
    const mesh::Geometry& g = surfaceMesh.geometry;
    const std::vector<mesh::Vec3d>& normals = surfaceMesh.attributes.corner_normals;
    if (g.triangles.empty()) {
        throw std::invalid_argument("RefineRegion: the region mesh has no triangles");
    }
    if (normals.size() != 3 * g.triangles.size()) {
        throw std::invalid_argument(
            "RefineRegion: the region mesh needs normals (three corner normals per triangle)"
        );
    }
    // Divergence theorem: with outward normals the enclosed volume
    // (1/3) sum(centroid . n * area) is positive.
    double volume = 0.0;
    surface::BoxD bounds = emptyBounds();
    for (std::size_t t = 0; t < g.triangles.size(); ++t) {
        const mesh::Triangle& tri = g.triangles[t];
        const mesh::Vec3d& a = g.positions.at(tri.v0);
        const mesh::Vec3d& b = g.positions.at(tri.v1);
        const mesh::Vec3d& c = g.positions.at(tri.v2);
        const double u[3] = {b.x - a.x, b.y - a.y, b.z - a.z};
        const double v[3] = {c.x - a.x, c.y - a.y, c.z - a.z};
        const double cr[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        const double area = 0.5 * std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        double n[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < 3; ++k) {
            n[0] += normals[3 * t + k].x;
            n[1] += normals[3 * t + k].y;
            n[2] += normals[3 * t + k].z;
        }
        const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (nl > 0.0) {
            const double centroid[3] = {
                (a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0, (a.z + b.z + c.z) / 3.0,
            };
            volume += (centroid[0] * n[0] + centroid[1] * n[1] + centroid[2] * n[2]) / nl * area / 3.0;
        }
        for (const mesh::Vec3d* p : {&a, &b, &c}) {
            const double xyz[3] = {p->x, p->y, p->z};
            for (int k = 0; k < 3; ++k) {
                bounds.lo[k] = std::min(bounds.lo[k], xyz[k]);
                bounds.hi[k] = std::max(bounds.hi[k], xyz[k]);
            }
        }
    }
    if (!(volume > 0.0)) {
        throw std::invalid_argument(
            "RefineRegion: the region mesh encloses no positive volume with its normals; "
            "the normals must point outward and the surface must be closed"
        );
    }
    RefineRegion r;
    r.shape_ = RegionShape::Mesh;
    r.mode_ = mode;
    r.level_ = level;
    r.bounds_ = bounds;
    r.surface_ = std::make_shared<const surface::SurfaceData>(surfaceMesh);
    r.name_ = "mesh";
    return r;
}

RegionRefineStats applyRefineRegions(
    octree::OcTreeData& tree,
    const surface::SurfaceData& object,
    const std::vector<RefineRegion>& regions
) {
    RegionRefineStats stats;
    if (regions.empty() || tree.leafCount() == 0) {
        stats.leafCount = tree.leafCount();
        return stats;
    }
    std::vector<RegionGpu> host(regions.size());
    for (std::size_t k = 0; k < regions.size(); ++k) {
        const RefineRegion& r = regions[k];
        if (r.level() < octree::kBaseLevel) {
            throw std::invalid_argument(
                "applyRefineRegions: region '" + r.name() + "' level must be >= 1 (base grid)"
            );
        }
        if (r.level() > tree.grid().unitLevel) {
            throw std::invalid_argument(
                "applyRefineRegions: region '" + r.name() + "' level " +
                std::to_string(r.level()) + " exceeds the deepest representable level " +
                std::to_string(tree.grid().unitLevel)
            );
        }
        RegionGpu& g = host[k];
        g = RegionGpu{};
        g.shape = static_cast<std::uint8_t>(r.shape());
        g.mode = static_cast<std::uint8_t>(r.mode());
        g.level = r.level();
        const surface::BoxD b = r.bounds();
        for (int a = 0; a < 3; ++a) {
            g.lo[a] = b.lo[a];
            g.hi[a] = b.hi[a];
        }
        switch (r.shape()) {
        case RegionShape::Box: {
            const BoxShape& s = r.boxShape();
            g.a[0] = s.min.x; g.a[1] = s.min.y; g.a[2] = s.min.z;
            g.b[0] = s.max.x; g.b[1] = s.max.y; g.b[2] = s.max.z;
            break;
        }
        case RegionShape::Sphere: {
            const SphereShape& s = r.sphereShape();
            g.a[0] = s.center.x; g.a[1] = s.center.y; g.a[2] = s.center.z;
            g.radius = s.radius;
            break;
        }
        case RegionShape::Cylinder: {
            const CylinderShape& s = r.cylinderShape();
            g.a[0] = s.p0.x; g.a[1] = s.p0.y; g.a[2] = s.p0.z;
            g.b[0] = s.p1.x; g.b[1] = s.p1.y; g.b[2] = s.p1.z;
            g.radius = s.radius;
            break;
        }
        case RegionShape::Mesh:
            g.bvh = r.surface()->view();
            break;
        }
    }
    gpu::DeviceArray<RegionGpu> deviceRegions;
    deviceRegions.upload(host);

    // 1. Mark and split until every leaf reaches its required level. Only
    // the children created in a round are evaluated in the next one.
    tree.clearFlags(octree::LeafFresh);
    tree.setFlags(octree::LeafPending);
    gpu::DeviceArray<std::uint8_t> split;
    while (true) {
        if (stats.iterations > 0) {
            // New children inherited "maybe cut" from their parent.
            tree.updateSurfaceFlags(object, octree::LeafPending);
        }
        const std::size_t n = tree.leafCount();
        split.resizeDiscard(n);
        split.fillBytes(0);
        const octree::OcTreeDeviceView v = tree.deviceView();
        evaluateRegions<<<blocksFor(n), kBlockSize>>>(
            v.grid, v.codes, v.levels, static_cast<std::uint32_t>(n),
            deviceRegions.data(), static_cast<int>(host.size()),
            tree.deviceFlags(), split.data()
        );
        checkLaunch("evaluateRegions");
        ++stats.iterations;
        const std::size_t splits = tree.splitLeaves(split.data());
        if (splits == 0) {
            break;
        }
        stats.regionSplits += splits;
    }

    // 2. Local 2:1 repair spreading out from the new leaves only.
    const octree::BalanceStats balance = tree.balanceFrom(octree::LeafFresh);
    stats.balanceRounds = balance.rounds;
    stats.balanceSplits = balance.splitCount;
    tree.updateSurfaceFlags(object, octree::LeafPending);
    tree.clearFlags(octree::LeafFresh | octree::LeafPending);
    gpu::check(cudaDeviceSynchronize(), "applyRefineRegions");
    stats.leafCount = tree.leafCount();
    return stats;
}

}  // namespace refine
