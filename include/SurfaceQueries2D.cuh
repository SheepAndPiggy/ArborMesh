#pragma once
#include "SurfaceData2D.hpp"
#include <math_constants.h>
namespace mesh2d {
inline constexpr int kStackSize = 96;
__device__ inline bool intersectsSurface(SurfaceView view, Box box) {
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        if (!overlaps(view.boxes[node], box)) continue;
        if (node >= view.count - 1) {
            if (segmentIntersectsBox(view.segments[node - view.count + 1], box)) return true;
        } else {
            stack[top++] = view.left[node]; stack[top++] = view.right[node];
        }
    }
    return false;
}
__device__ inline double signedDistance(SurfaceView view, Vec2 point) {
    double best = CUDART_INF;
    int parity = 0;
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        const Box box = view.boxes[node];
        const bool ray = point.y >= box.lo.y && point.y < box.hi.y && point.x < box.hi.x;
        if (!ray && boxDistance(box, point) > best) continue;
        if (node < view.count - 1) {
            stack[top++] = view.left[node]; stack[top++] = view.right[node];
            continue;
        }
        const auto s = view.segments[node - view.count + 1];
        best = fmin(best, length(point - closestPoint(s, point)));
        if ((s.a.y > point.y) != (s.b.y > point.y)) {
            const double fraction = (point.y - s.a.y) / (s.b.y - s.a.y);
            const double crossing = s.a.x + fraction * (s.b.x - s.a.x);
            if (point.x < crossing) parity ^= 1;
        }
    }
    return parity ? -best : best;
}
// Exact minimum of a linear size plus Euclidean distance along a segment.
__device__ inline double segmentEnvelope(Segment s, Vec2 point, double gradient,
                                         double first = 0, double last = 1) {
    const Vec2 d = s.b - s.a;
    const double extent = length(d);
    const Vec2 axis = d * (1 / extent), offset = point - s.a;
    const double along = dot(offset, axis);
    const double normal = fabs(cross(axis, offset));
    const double slope = (s.h1 - s.h0) / extent;
    double where;
    if (slope >= gradient) where = first * extent;
    else if (slope <= -gradient) where = last * extent;
    else where = along - slope * normal / sqrt(gradient * gradient - slope * slope);
    where = fmax(first * extent, fmin(last * extent, where));
    return s.h0 + slope * where + gradient * hypot(where - along, normal);
}
__device__ inline double fieldAt(SizeFieldView field, Vec2 point) {
    double best = field.hMax;
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        if (field.nodeMin[node] + field.gradient * boxDistance(field.surface.boxes[node], point) >= best) continue;
        if (node < field.surface.count - 1) {
            stack[top++] = field.surface.left[node]; stack[top++] = field.surface.right[node];
        } else {
            best = fmin(best, segmentEnvelope(field.sizedSegments[node - field.surface.count + 1], point, field.gradient));
        }
    }
    return best;
}
__device__ inline double fieldInBox(SizeFieldView field, Box box) {
    double best = field.hMax;
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        if (!overlaps(field.surface.boxes[node], box) || field.nodeMin[node] >= best) continue;
        if (node < field.surface.count - 1) {
            stack[top++] = field.surface.left[node]; stack[top++] = field.surface.right[node];
        } else {
            const auto s = field.sizedSegments[node - field.surface.count + 1];
            double first, last;
            if (clipSegment(s, box, first, last)) {
                best = fmin(best, fmin(s.h0 + first * (s.h1 - s.h0), s.h0 + last * (s.h1 - s.h0)));
            }
        }
    }
    return best;
}
} // namespace mesh2d
