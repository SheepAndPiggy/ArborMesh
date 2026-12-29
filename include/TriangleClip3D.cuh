#pragma once
#include "SurfaceData.hpp"
#include <type_traits>

namespace surface {
struct TrianglePoint3D {
    double xyz[3];
    double barycentric[3]; // ordered like TriangleD::v
};
}

namespace surface::clip_detail {
struct Vertex {
    double xyz[3], h;
};

// Clip a convex triangle against six planes. The result in buffers[0]
// has at most nine vertices. Carry an optional scalar with each vertex.
// Guard both writes even if floating-point roundoff spoils convexity.
template<class Point>
SURFACE_HD int clip(const TriangleD& tri,const BoxD& box,Point (&first)[10],Point (&scratch)[10],
                    const double* h=nullptr) {
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            first[i].xyz[k] = tri.v[i][k];
            if constexpr (std::is_same_v<Point,TrianglePoint3D>)
                first[i].barycentric[k] = double(i==k);
        }
        if constexpr (std::is_same_v<Point,Vertex>) first[i].h = h ? h[i] : 0.;
    }
    int count = 3;
    for (int side = 0; side < 6 && count; ++side) {
        const int axis = side / 2;
        const double limit = side % 2 ? box.hi[axis] : box.lo[axis];
        auto* in = side%2 ? scratch : first;
        auto* out = side%2 ? first : scratch;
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
                    if constexpr (std::is_same_v<Point,TrianglePoint3D>)
                        q.barycentric[k]=a.barycentric[k]+t*(b.barycentric[k]-a.barycentric[k]);
                }
                q.xyz[axis] = limit;
                if constexpr (std::is_same_v<Point,Vertex>) q.h = a.h + t * (b.h - a.h);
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

SURFACE_HD int polygon(const TriangleD& tri,const BoxD& box,Vertex (&buffers)[2][10],
                       const double* h=nullptr) {
    return clip(tri,box,buffers[0],buffers[1],h);
}
} // namespace surface::clip_detail
