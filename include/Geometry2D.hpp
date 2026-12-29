#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#ifdef __CUDACC__
#define MESH2D_HD __host__ __device__ inline
#else
#define MESH2D_HD inline
#endif
namespace mesh2d {
struct Vec2 { double x = 0, y = 0; };
struct Box { Vec2 lo, hi; };
struct Segment {
    Vec2 a, b;
    double h0 = 0, h1 = 0;
    Vec2 before, after;
    int previous = -1, next = -1, ring = -1;
    int inputId = -1; // segment before BVH sorting, concatenated across rings
};
struct Geometry { std::vector<std::vector<Vec2>> loops; };
MESH2D_HD Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
MESH2D_HD Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
MESH2D_HD Vec2 operator*(Vec2 a, double b) { return {a.x * b, a.y * b}; }
MESH2D_HD double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
MESH2D_HD double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
MESH2D_HD double length(Vec2 a) { return hypot(a.x, a.y); }
MESH2D_HD bool contains(Box b, Vec2 p) {
    return p.x >= b.lo.x && p.x <= b.hi.x && p.y >= b.lo.y && p.y <= b.hi.y;
}
MESH2D_HD bool overlaps(Box a, Box b) {
    return a.lo.x <= b.hi.x && b.lo.x <= a.hi.x && a.lo.y <= b.hi.y && b.lo.y <= a.hi.y;
}
MESH2D_HD Box bounds(Segment s) {
    return {{fmin(s.a.x, s.b.x), fmin(s.a.y, s.b.y)},
            {fmax(s.a.x, s.b.x), fmax(s.a.y, s.b.y)}};
}
MESH2D_HD Vec2 closestPoint(Segment s, Vec2 p) {
    const Vec2 d = s.b - s.a;
    const double scale = fmax(fabs(d.x), fabs(d.y));
    const Vec2 unit = {d.x / scale, d.y / scale};
    const Vec2 relative = {(p.x - s.a.x) / scale, (p.y - s.a.y) / scale};
    const double t = fmax(0., fmin(1., dot(relative, unit) / dot(unit, unit)));
    return s.a + d * t;
}
MESH2D_HD double boxDistance(Box b, Vec2 p) {
    return hypot(fmax(0., fmax(b.lo.x - p.x, p.x - b.hi.x)),
                 fmax(0., fmax(b.lo.y - p.y, p.y - b.hi.y)));
}
MESH2D_HD bool clipSegment(Segment s, Box b, double& first, double& last) {
    first = 0; last = 1;
    const double origin[2] = {s.a.x, s.a.y};
    const double delta[2] = {s.b.x - s.a.x, s.b.y - s.a.y};
    const double lo[2] = {b.lo.x, b.lo.y}, hi[2] = {b.hi.x, b.hi.y};
    for (int axis = 0; axis < 2; ++axis) {
        if (delta[axis] == 0) {
            if (origin[axis] < lo[axis] || origin[axis] > hi[axis]) return false;
        } else {
            const double t0 = (lo[axis] - origin[axis]) / delta[axis];
            const double t1 = (hi[axis] - origin[axis]) / delta[axis];
            first = fmax(first, fmin(t0, t1));
            last = fmin(last, fmax(t0, t1));
            if (first > last) return false;
        }
    }
    return true;
}
MESH2D_HD bool segmentIntersectsBox(Segment s, Box b) {
    double first, last;
    return clipSegment(s, b, first, last);
}
Geometry readGeometry(const std::string& path);
std::vector<Segment> validateGeometry(const Geometry& geometry);
} // namespace mesh2d
