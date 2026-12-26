#pragma once
#include "FixedMotion3D.hpp"
#include "VertexMotion.cuh"
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace octree::rigid {
using mesh::Vec3d;
inline bool finite(Vec3d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

struct Rigid {
    Vec3d pivot, translation;
    double r[3][3];

    __host__ __device__ double row(int j, double x, double y, double z) const {
        return fma(r[j][0],x,fma(r[j][1],y,fma(r[j][2],z,0.0)));
    }

    __host__ __device__ Vec3d operator()(Vec3d p) const {
        const double x = p.x-pivot.x, y = p.y-pivot.y, z = p.z-pivot.z;
        return {pivot.x + row(0,x,y,z) + translation.x,
                pivot.y + row(1,x,y,z) + translation.y,
                pivot.z + row(2,x,y,z) + translation.z};
    }
};

inline Rigid rotation(const Pose3D& p) {
    const double length = std::hypot(p.axis.x,p.axis.y,p.axis.z);
    if (!(length > 0) || !std::isfinite(length) || !finite(p.pivot) ||
        !finite(p.translation) || !std::isfinite(p.radians)) {
        throw std::invalid_argument("invalid 3D rigid pose or rotation axis");
    }
    const double x = p.axis.x/length, y = p.axis.y/length, z = p.axis.z/length;
    const double c = std::cos(p.radians), s = std::sin(p.radians), t = 1-c;
    // Avoid cancellation around a distant pivot on translation-only frames.
    return {p.radians == 0 ? Vec3d{} : p.pivot, p.translation, {
        {c+t*x*x, t*x*y-s*z, t*x*z+s*y},
        {t*y*x+s*z, c+t*y*y, t*y*z-s*x},
        {t*z*x-s*y, t*z*y+s*x, c+t*z*z}}};
}

__global__ static void indexParents(surface::LbvhView bvh, int* parents) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < bvh.triangleCount-1) {
        parents[bvh.left[i]] = i;
        parents[bvh.right[i]] = i;
    }
}

inline Rigid prepare(std::span<const Pose3D> poses, std::size_t count, gpu::DeviceArray<Rigid>& buffer) {
    if (poses.size() == 1) return rotation(poses.front());
    if (poses.size() != count) throw std::invalid_argument("pose count must match body count");
    std::vector<Rigid> transforms;
    transforms.reserve(count);
    for (const auto& pose : poses) transforms.push_back(rotation(pose));
    buffer.upload(transforms);
    return transforms.front();
}

__device__ inline bool validTriangle(const surface::TriangleD& tri) {
    double u[3], v[3], scale=0;
    for (int a=0;a<3;++a) {
        u[a]=tri.v[1][a]-tri.v[0][a];
        v[a]=tri.v[2][a]-tri.v[0][a];
        scale=fmax(scale,fmax(fabs(u[a]),fabs(v[a])));
    }
    if (!(scale>0 && isfinite(scale))) return false;
    for (int a=0;a<3;++a) { u[a]/=scale; v[a]/=scale; }
    double area=0;
    for (int a=0;a<3;++a) {
        const int b=(a+1)%3,c=(a+2)%3;
        const double d=u[b]*v[c]-u[c]*v[b];
        area+=d*d;
    }
    return area>(32*DBL_EPSILON)*(32*DBL_EPSILON);
}

__global__ static void moveWall(surface::LbvhView reference, Rigid common, Domain limits,
                         surface::TriangleD* posed, unsigned* invalid,
                         const Rigid* poses, const unsigned* owners, const unsigned* sorted,
                         VertexView vertices = {}) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= reference.triangleCount) return;
    const auto pose = poses ? poses[owners[sorted[i]]] : common;
    const auto face = vertices.points ? (vertices.wall ? vertices.wall[sorted[i]] : sorted[i]) : UINT32_MAX;
    const auto tri = face==UINT32_MAX ? mesh::Triangle{} : vertices.triangles[face];
    for (int j = 0; j < 3; ++j) {
        const auto v = reference.triangles[i].v[j];
        const auto q = pose(face==UINT32_MAX ? Vec3d{v[0],v[1],v[2]} :
                            vertices.points[j==0 ? tri.v0 : j==1 ? tri.v1 : tri.v2]);
        if (!(q.x >= limits.min.x && q.y >= limits.min.y && q.z >= limits.min.z &&
              q.x <= limits.max.x && q.y <= limits.max.y && q.z <= limits.max.z)) {
            atomicOr(invalid, 1u);
        }
        posed[i].v[j][0] = q.x;
        posed[i].v[j][1] = q.y;
        posed[i].v[j][2] = q.z;
    }
    if (face!=UINT32_MAX && !validTriangle(posed[i])) atomicOr(invalid,2u);
}

} // namespace octree::rigid
