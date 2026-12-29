#pragma once
#include "SurfaceData.hpp"

namespace surface::clip_detail {
struct Vertex {
    double xyz[3], h;
};

// Clip a convex triangle against six planes. The result in buffers[0]
// has at most nine vertices. Carry an optional scalar with each vertex.
// Guard both writes even if floating-point roundoff spoils convexity.
SURFACE_HD int polygon(const TriangleD& tri,const BoxD& box,Vertex (&buffers)[2][10],
                       const double* h=nullptr) {
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            buffers[0][i].xyz[k] = tri.v[i][k];
        }
        buffers[0][i].h = h ? h[i] : 0.;
    }
    int count = 3;
    for (int side = 0; side < 6 && count; ++side) {
        const int axis = side / 2;
        const double limit = side % 2 ? box.hi[axis] : box.lo[axis];
        auto* in = buffers[side % 2];
        auto* out = buffers[1 - side % 2];
        int next = 0;
        for (int j = 0; j < count; ++j) {
            const auto& a = in[(j + count - 1) % count];
            const auto& b = in[j];
            double da = a.xyz[axis] - limit, db = b.xyz[axis] - limit;
            if (side % 2) {
                da = -da;
                db = -db;
            }
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                const double t = da / (da - db);
                if (next==10) return -1;
                auto& q = out[next++];
                for (int k = 0; k < 3; ++k) {
                    q.xyz[k] = a.xyz[k] + t * (b.xyz[k] - a.xyz[k]);
                }
                q.xyz[axis] = limit;
                q.h = a.h + t * (b.h - a.h);
            }
            if (db >= 0) {
                if (next==10) return -1;
                out[next++] = b;
            }
        }
        count = next;
    }
    return count;
}
} // namespace surface::clip_detail
