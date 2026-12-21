#include "MedialAxis.hpp"
#include "SurfaceCurvature.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <stdexcept>

namespace feature {
namespace {

using surface::TriangleD;

__device__ double3 load(const double p[3]) { return {p[0], p[1], p[2]}; }
__device__ double3 sub(double3 a, double3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ double3 add(double3 a, double3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ double3 scale(double3 a, double s) { return {a.x*s, a.y*s, a.z*s}; }
__device__ double dot(double3 a, double3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

// Compensated 2x2 determinant: nearly parallel edges of a sliver can have
// large products but a very small nonzero difference.
__device__ double det(double a, double b, double c, double d) {
    const double cd = __dmul_rn(c, d);
    return fma(a, b, -cd) - fma(c, d, -cd);
}

__device__ double3 cross(double3 a, double3 b) {
    return {det(a.y,b.z,a.z,b.y), det(a.z,b.x,a.x,b.z), det(a.x,b.y,a.y,b.x)};
}

// High and low parts for the anchor-plane predicate. Cheap ordinary dots
// handle well-separated vertices. Near cancellation, retain the residuals
// of the world-coordinate differences, cross products and dot product.
struct Wide { double hi, lo; };

__device__ Wide sumParts(double a, double b) {
    const double s = a + b, v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

__device__ Wide sum(Wide a, Wide b) {
    const Wide s = sumParts(a.hi, b.hi);
    return sumParts(s.hi, s.lo + (a.lo + b.lo));
}

__device__ Wide product(Wide a, Wide b) {
    const double p = __dmul_rn(a.hi, b.hi);
    return sumParts(p, fma(a.hi, b.hi, -p) + (a.hi*b.lo + a.lo*b.hi));
}

struct Frame {
    double3 base, centroid, centroidTail;
    double3 x, y, n;
    Wide area[3];
    double signedInvArea;
};

__device__ double3 localPoint(const Frame& frame, const double vertex[3]) {
    const double3 d = sub(load(vertex), frame.base);
    const double3 q = sub(sub(load(vertex), frame.centroid), frame.centroidTail);
    const double3 n = frame.n;
    const double z = dot(n, d); // centroid lies on the anchor plane
    const double err = 16 * DBL_EPSILON * (fabs(n.x*d.x) + fabs(n.y*d.y) + fabs(n.z*d.z));
    double height = z;
    if (fabs(z) <= err && err > 0) {
        // Normalization and a plain dot can erase a small real separation
        // (or invent one between coplanar facets). Re-evaluate using the
        // unnormalized plane, compensating all three products and both sums.
        Wide heightSum = {};
        for (int k = 0; k < 3; ++k) {
            const double base = k == 0 ? frame.base.x : (k == 1 ? frame.base.y : frame.base.z);
            heightSum = sum(heightSum, product(frame.area[k], sumParts(vertex[k], -base)));
        }
        height = heightSum.hi * frame.signedInvArea;
        if (fabs(height) <= 16 * DBL_EPSILON * err) height = 0;
    }
    return {dot(frame.x, q), dot(frame.y, q), height};
}

// Any point q above the anchor plane bounds the empty radius by |q|^2/(2*q.z).
// Minimize this over the whole triangle. For the face and each edge, the
// first tangent ball of its supporting plane/line is a candidate only when
// the perpendicular foot belongs to that feature.
__device__ double triangleRadius(const TriangleD& tri, const Frame& frame, double& chord) {
    chord = 0;
    double3 p[3];
    for (int i = 0; i < 3; ++i) p[i] = localPoint(frame, tri.v[i]);
    if (fmax(p[0].z, fmax(p[1].z, p[2].z)) <= 0) return CUDART_INF;

    const double3 normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    const double length = sqrt(dot(normal, normal));
    if (length > 0) {
        const double3 unit = scale(normal, 1.0 / length);
        const double distance = dot(unit, p[0]);
        const double3 toward = distance >= 0 ? unit : scale(unit, -1);
        // At tangency q = r*(n + toward), with n the local +z axis.
        const double denom = toward.z < 0
            ? (toward.x*toward.x + toward.y*toward.y) / (1 - toward.z)
            : 1 + toward.z;
        if (denom > 0) {
            const double r = fabs(distance) / denom;
            const double3 q = {r*toward.x, r*toward.y, fabs(distance)};
            bool inside = true;
            for (int i = 0; i < 3; ++i) {
                const double3 edge = sub(p[(i+1)%3], p[i]);
                inside &= dot(cross(edge, sub(q, p[i])), unit) >= 0;
            }
            if (inside) {
                chord = sqrt(dot(q, q));
                return r;
            }
        }
    }

    double best = CUDART_INF;
    for (int i = 0; i < 3; ++i) {
        const double3 a = p[i], b = p[(i+1)%3];
        if (a.z > 0) {
            const double r = 0.5 * dot(a, a) / a.z;
            if (r < best) {
                best = r;
                chord = sqrt(dot(a, a));
            }
        }
        if (fmax(a.z, b.z) <= 0) continue;
        const double3 edge = sub(b, a);
        const double len = sqrt(dot(edge, edge));
        if (!(len > 0)) continue;
        const double3 u = scale(edge, 1.0 / len);
        // w = foot of the anchor on the infinite line. Solving
        // distance(r*n,line)^2 = r^2 gives u.z^2*r^2 + 2*w.z*r = |w|^2.
        const double3 w = cross(u, cross(a, u));
        const double w2 = dot(w, w);
        const double disc = sqrt(w.z*w.z + u.z*u.z*w2);
        double r;
        if (w2 == 0) r = 0;
        else if (w.z >= 0 && disc + w.z > 0) r = w2 / (disc + w.z);
        else if (u.z != 0) r = (disc - w.z) / (u.z*u.z);
        else continue;
        const double t = fma(r, u.z, -dot(a, u));
        if (t >= 0 && t <= len && r < best) {
            best = r;
            const double3 q = add(a, scale(u, t));
            chord = sqrt(dot(q, q));
        }
    }
    return best;
}

// Lower bound the same ratio over a box: minimum squared anchor distance
// divided by twice the maximum height. This remains usable with an infinite
// initial radius and also rejects boxes wholly behind the anchor plane.
__device__ double boxBound(const surface::BoxF& box, const Frame& frame) {
    const double3 lo = sub({box.lo[0], box.lo[1], box.lo[2]}, frame.base);
    const double3 hi = sub({box.hi[0], box.hi[1], box.hi[2]}, frame.base);
    const double3 n = frame.n;
    const double3 support = {n.x < 0 ? lo.x : hi.x, n.y < 0 ? lo.y : hi.y,
                             n.z < 0 ? lo.z : hi.z};
    const double maxZ = dot(n, support) + 16 * DBL_EPSILON *
        (fabs(n.x*support.x) + fabs(n.y*support.y) + fabs(n.z*support.z));
    if (maxZ <= 0) return CUDART_INF;
    const double3 a = sub(sub({box.lo[0], box.lo[1], box.lo[2]}, frame.centroid), frame.centroidTail);
    const double3 b = add(sub(frame.centroid, {box.hi[0], box.hi[1], box.hi[2]}), frame.centroidTail);
    const double3 d = {fmax(0., fmax(a.x,b.x)), fmax(0., fmax(a.y,b.y)),
                       fmax(0., fmax(a.z,b.z))};
    return (0.5 - 16 * DBL_EPSILON) * dot(d, d) / maxZ;
}

__device__ MedialBall shrink(surface::LbvhView bvh, int anchor, const Frame& frame, double cap) {
    double best = cap;
    double contactDistance = 0;
    int witness = -1;
    int stack[surface::kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int node = stack[--top];
        const double bound = boxBound(bvh.boxes[node], frame);
        if (!isfinite(bound) || bound > best) continue;
        const int leaf = node - (bvh.triangleCount - 1);
        if (leaf >= 0) {
            if (leaf == anchor) continue;
            double chord;
            const double r = triangleRadius(bvh.triangles[leaf], frame, chord);
            if (isfinite(r) && (r < best || (r == best && (witness < 0 || leaf < witness)))) {
                best = r;
                witness = leaf;
                contactDistance = chord;
                if (best == 0) break;
            }
        } else {
            const int left = bvh.left[node], right = bvh.right[node];
            const double dl = boxBound(bvh.boxes[left], frame);
            const double dr = boxBound(bvh.boxes[right], frame);
            const int near = dl <= dr ? left : right, far = dl <= dr ? right : left;
            if (isfinite(fmax(dl,dr)) && fmax(dl,dr) <= best) stack[top++] = far;
            if (isfinite(fmin(dl,dr)) && fmin(dl,dr) <= best) stack[top++] = near;
        }
    }
    if (witness < 0 || best == 0) return {{}, 0, -1, 0};
    const double3 c = add(frame.centroid, {fma(frame.n.x, best, frame.centroidTail.x),
                                          fma(frame.n.y, best, frame.centroidTail.y),
                                          fma(frame.n.z, best, frame.centroidTail.z)});
    return {{c.x, c.y, c.z}, best, witness, contactDistance};
}

__device__ double3 faceNormal(const TriangleD& tri) {
    const double3 a = sub(load(tri.v[1]), load(tri.v[0]));
    const double3 b = sub(load(tri.v[2]), load(tri.v[0]));
    const double extent = fmax(fmax(fabs(a.x), fmax(fabs(a.y), fabs(a.z))),
                               fmax(fabs(b.x), fmax(fabs(b.y), fabs(b.z))));
    if (!(extent > 0)) return {};
    const double3 n = cross(scale(a, 1 / extent), scale(b, 1 / extent));
    const double length = sqrt(dot(n,n));
    return length > 0 ? scale(n, 1 / length) : double3{};
}

__device__ medial::ContactClass classifyContact(surface::LbvhView bvh,
                                                const FaceAdjacency* adjacency,
                                                int anchor, int witness,
                                                double contactAngle, double chord,
                                                const double center[3], double sharpAngle) {
    constexpr int budget = 64;
    int faces[budget], depth[budget];
    double largestTurn[budget], pathLength[budget];
    double3 pathPoint[budget];
    pathPoint[0] = {};
    for (int corner = 0; corner < 3; ++corner)
        pathPoint[0] = add(pathPoint[0],scale(load(bvh.triangles[anchor].v[corner]),1./3));
    faces[0] = anchor;
    depth[0] = 0;
    largestTurn[0] = 0;
    pathLength[0] = 0;
    int count = 1, target = -1;
    bool incomplete = false, abnormal = false;
    for (int head = 0; head < count; ++head) {
        if (depth[head] == medial::kLocalHops) continue;
        const auto& links = adjacency[faces[head]];
        for (int e = 0; e < 3; ++e) {
            const int neighbor = links.neighbor[e];
            if (neighbor < 0) { incomplete = true; abnormal |= neighbor == -2; continue; }
            int known = 0;
            while (known < count && faces[known] != neighbor) ++known;
            if (known < count) {
                // All shortest local routes must be smooth. A sharp edge on
                // an alternative shortest route keeps the constraint.
                if (depth[known] == depth[head] + 1)
                    largestTurn[known] = fmax(largestTurn[known],
                        fmax(largestTurn[head],links.turnDegrees[e]));
                continue;
            }
            if (count == budget) return medial::ContactClass::Uncertain;
            faces[count] = neighbor;
            depth[count] = depth[head] + 1;
            largestTurn[count] = fmax(largestTurn[head], links.turnDegrees[e]);
            const auto& current = bvh.triangles[faces[head]];
            const double3 edgeStart = load(current.v[e]);
            const double3 edge = sub(load(current.v[(e+1)%3]),edgeStart);
            const double t = fmin(1.,fmax(0.,dot(sub(pathPoint[head],edgeStart),edge)/dot(edge,edge)));
            pathPoint[count] = add(edgeStart,scale(edge,t));
            const double3 step = sub(pathPoint[head],pathPoint[count]);
            pathLength[count] = pathLength[head] + sqrt(dot(step,step));
            if (neighbor == witness) target = count;
            ++count;
        }
    }
    if (target < 0) return abnormal ? medial::ContactClass::Uncertain : medial::ContactClass::Gap;
    if (largestTurn[target] > sharpAngle + 1e-10) return medial::ContactClass::SharpFeature;
    double witnessPoint[3];
    surface::closestPointOnTriangle(bvh.triangles[witness],center,witnessPoint);
    const double3 finalStep = sub(load(witnessPoint),pathPoint[target]);
    if (incomplete || pathLength[target] + sqrt(dot(finalStep,finalStep)) > 4 * chord ||
        !(contactAngle < medial::kSmallContactDegrees) ||
        largestTurn[target] > medial::kSmoothTurnDegrees + 1e-10)
        return medial::ContactClass::Uncertain;

    const double3 na = faceNormal(bvh.triangles[anchor]);
    const double3 nb = faceNormal(bvh.triangles[witness]);
    const double3 delta = sub(nb,na);
    const double delta2 = dot(delta,delta);
    // A single shallow crease has only two normal directions. Require smooth
    // continuing rotation beyond both contact planes in the reachable patch.
    if (!(delta2 > 1e-16)) return medial::ContactClass::Uncertain;
    bool before = false, after = false;
    for (int i = 1; i < count; ++i) {
        if (largestTurn[i] > medial::kSmoothTurnDegrees + 1e-10) continue;
        const double3 n = faceNormal(bvh.triangles[faces[i]]);
        const double3 offset = sub(n,na);
        const double position = dot(offset,delta) / delta2;
        const double3 transverse = sub(offset, scale(delta,position));
        // Curved continuation may depart slightly from the chord in normal
        // space. A large unrelated fold is insufficient evidence of smoothness.
        if (dot(transverse,transverse) > 0.04 * delta2) continue;
        before |= position < -0.1;
        after |= position > 1.1;
    }
    return before && after ? medial::ContactClass::SmoothLocal : medial::ContactClass::Uncertain;
}

// A selected smooth contact can tie a second constraint. Keep the sample
// whenever another tangent feature lacks the same local smooth evidence.
__device__ bool hasOtherConstraint(surface::LbvhView bvh, const FaceAdjacency* adjacency,
                                   int anchor, const MedialBall& ball, double sharpAngle) {
    const auto& tri = bvh.triangles[anchor];
    double3 origin{};
    for (int c = 0; c < 3; ++c) origin = add(origin,scale(load(tri.v[c]),1./3));
    double q[3];
    if (surface::closestPointOnTriangle(bvh.triangles[ball.contact],ball.center,q) !=
        surface::FeatureFace)
        return true;
    const double tolerance = 128 * DBL_EPSILON * (ball.radius +
        fmax(fabs(ball.center[0]),fmax(fabs(ball.center[1]),fabs(ball.center[2]))));
    const double reach = ball.radius + tolerance;
    int stack[surface::kLbvhStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        const auto& box = bvh.boxes[node];
        double distance2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double d = fmax(0.,fmax(double(box.lo[k])-ball.center[k],
                                          ball.center[k]-double(box.hi[k])));
            distance2 += d*d;
        }
        if (distance2 > reach*reach) continue;
        const int face = node - (bvh.triangleCount - 1);
        if (face < 0) {
            stack[top++] = bvh.left[node];
            stack[top++] = bvh.right[node];
            continue;
        }
        if (face == anchor || face == ball.contact) continue;
        const int feature = surface::closestPointOnTriangle(bvh.triangles[face],ball.center,q);
        const double3 offset = sub(load(q),load(ball.center));
        if (sqrt(dot(offset,offset)) > reach) continue;
        const double3 chordVector = sub(load(q),origin);
        const double chord = sqrt(dot(chordVector,chordVector));
        if (!(chord > tolerance) || feature != surface::FeatureFace) return true;
        const double angle = 2 * asin(fmin(1.,0.5*chord/ball.radius)) * (180 / 3.14159265358979323846);
        if (classifyContact(bvh,adjacency,anchor,face,angle,chord,ball.center,sharpAngle) !=
            medial::ContactClass::SmoothLocal)
            return true;
    }
    return false;
}

__global__ void classifyKernel(surface::LbvhView bvh, const FaceAdjacency* adjacency,
                                double sharpAngle, MedialBall* balls) {
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= 2u * bvh.triangleCount) return;
    auto& ball = balls[i];
    if (ball.contact < 0) return;
    const double ratio = fmin(1., fmax(0., 0.5 * ball.contactDistance / ball.radius));
    ball.contactAngleDegrees = 2 * asin(ratio) * (180 / 3.14159265358979323846);
    ball.classification = classifyContact(bvh, adjacency, i / 2, ball.contact,
                                           ball.contactAngleDegrees, ball.contactDistance,
                                           ball.center, sharpAngle);
    if (ball.classification == medial::ContactClass::SmoothLocal &&
        hasOtherConstraint(bvh,adjacency,i/2,ball,sharpAngle))
        ball.classification = medial::ContactClass::Uncertain;
}

__global__ void medialKernel(surface::LbvhView bvh, double cap, MedialBall* balls) {
    // Nearby Morton faces on the same side tend to traverse similar BVH
    // branches. Keep opposite directions in separate warps while retaining
    // the interleaved output order used by classification and sizing.
    const int face = blockDim.x * blockIdx.x + threadIdx.x;
    if (face >= bvh.triangleCount) return;
    const unsigned i = 2u * face + blockIdx.y;
    const TriangleD& tri = bvh.triangles[face];
    Frame frame;
    frame.base = load(tri.v[0]);
    Wide u[3], v[3];
    double centroid[3], tail[3];
    for (int k = 0; k < 3; ++k) {
        const Wide total = sum(sumParts(tri.v[0][k], tri.v[1][k]), {tri.v[2][k], 0});
        centroid[k] = total.hi / 3.0;
        tail[k] = (fma(-3., centroid[k], total.hi) + total.lo) / 3.0;
        u[k] = sumParts(tri.v[1][k], -tri.v[0][k]);
        v[k] = sumParts(tri.v[2][k], -tri.v[0][k]);
    }
    for (int k = 0; k < 3; ++k) {
        const int j = (k + 1) % 3, l = (k + 2) % 3;
        const Wide other = product(u[l], v[j]);
        frame.area[k] = sum(product(u[j], v[l]), {-other.hi, -other.lo});
    }
    frame.centroid = load(centroid);
    frame.centroidTail = load(tail);
    const double3 normal = {frame.area[0].hi, frame.area[1].hi, frame.area[2].hi};
    const double len = sqrt(dot(normal, normal));
    if (!(len > 0) || !isfinite(len) || !(cap > 0)) {
        balls[i] = {{}, 0, -1, 0};
        return;
    }
    frame.signedInvArea = (i % 2 == 0 ? 1.0 : -1.0) / len;
    frame.n = scale(normal, frame.signedInvArea);
    const double3 axis = fabs(frame.n.x) < 0.75 ? double3{1,0,0} : double3{0,1,0};
    const double3 tangent = cross(frame.n, axis);
    frame.x = scale(tangent, 1.0 / sqrt(dot(tangent, tangent)));
    frame.y = cross(frame.n, frame.x);
    balls[i] = shrink(bvh, face, frame, cap);
}

}  // namespace

void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls) {
    if (bvh.triangleCount == 0) return;
    gpu::DeviceArray<FaceAdjacency> adjacency(bvh.triangleCount);
    computeFaceAdjacency(bvh, adjacency.data());
    computeMedialAxis(bvh, radiusCap, balls, adjacency.data(), 45.0);
}

void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls,
                       const FaceAdjacency* adjacency, double sharpAngleDegrees) {
    if (bvh.triangleCount == 0) return;
    if (!balls || !adjacency || !(sharpAngleDegrees >= 0 && sharpAngleDegrees <= 180))
        throw std::invalid_argument("computeMedialAxis: invalid output, adjacency or sharp angle");
    constexpr unsigned block = 128;
    const unsigned count = 2u * bvh.triangleCount;
    // Host downloads include struct padding around the classification enum.
    gpu::check(cudaMemset(balls, 0, static_cast<std::size_t>(count) * sizeof(MedialBall)),
               "initialize medial records");
    const dim3 grid((bvh.triangleCount + block - 1) / block, 2);
    medialKernel<<<grid, block>>>(bvh, radiusCap, balls);
    gpu::check(cudaGetLastError(), "medialKernel");
    classifyKernel<<<(count + block - 1) / block, block>>>(bvh, adjacency, sharpAngleDegrees, balls);
    gpu::check(cudaGetLastError(), "classify medial contacts");
}

}  // namespace feature
