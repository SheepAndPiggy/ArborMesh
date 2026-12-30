#include "MedialAxis.hpp"
#include "MovingContacts.cuh"
#include "SurfaceCurvature.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <limits>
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
template<class Box>
__device__ double boxBound(const Box& box, const Frame& frame) {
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

struct Winner {
    double radius;
    const unsigned* order = nullptr;
    double chord = 0;
    int face = -1;

    __device__ void consider(surface::LbvhView bvh, int candidate, const Frame& frame) {
        double length;
        const double r = triangleRadius(bvh.triangles[candidate],frame,length);
        // Only exact ties may change ownership. Nearer witnesses always
        // win, including a competitor on a different moving body.
        if (isfinite(r) && (r<radius || (r==radius && (face<0 ||
            (order ? order[candidate]<order[face] : candidate<face))))) {
            radius=r;
            face=candidate;
            chord=length;
        }
    }
};

// All balls on this oriented ray are nested. A box disjoint from the
// current ball cannot supply a smaller tangent. Round the reach outwards.
template<class Box>
__device__ bool outsideBall(const Box& box, const Frame& frame, double r) {
    if (!isfinite(r)) return false;
    const double p[] = {fma(r,frame.n.x,frame.centroid.x), fma(r,frame.n.y,frame.centroid.y),
                        fma(r,frame.n.z,frame.centroid.z)};
    const double scale = fmax(fabs(frame.centroid.x),fmax(fabs(frame.centroid.y),fabs(frame.centroid.z)));
    const double limit = r+2048*DBL_EPSILON*(scale+r);
    double distance=0;
    for (int k=0;k<3;++k) {
        const double d=fmax(0.,fmax(double(box.lo[k])-p[k],p[k]-double(box.hi[k])));
        distance+=d*d;
    }
    return distance>limit*limit;
}

// AABB overlap alone is very loose for a nearly tangent long triangle.
// Use the projected point to choose a separating direction only. Reject
// only if all three vertices are strictly beyond the sphere in it.
__device__ bool separated(const TriangleD& tri, const Frame& frame, double r) {
    const double p[] = {fma(r,frame.n.x,frame.centroid.x), fma(r,frame.n.y,frame.centroid.y),
                        fma(r,frame.n.z,frame.centroid.z)};
    double q[3];
    surface::closestPointOnTriangle(tri,p,q);
    const double3 d = sub(load(p),load(q));
    const double norm = sqrt(dot(d,d));
    const double tolerance = 4096*DBL_EPSILON*(r+fabs(p[0])+fabs(p[1])+fabs(p[2]));
    const double reach=(r+tolerance)*norm;
    for (int k=0;k<3;++k)
        if (!(dot(d,sub(load(p),load(tri.v[k])))>reach)) return false;
    return true;
}

enum SearchSet : unsigned { Stationary=0, Moving=1, Stopped=2 };

__device__ unsigned flatAxis(const TriangleD& t) {
    for (unsigned a=0;a<3;++a)
        if (t.v[0][a]==t.v[1][a] && t.v[0][a]==t.v[2][a]) return a;
    return 3;
}

__device__ unsigned planeSlot(unsigned n,unsigned axis,float bound) {
    const auto bits=bound==0.f ? 0u : __float_as_uint(bound);
    const auto width=(n-1)/3;
    return axis*width+__umulhi((bits^(bits>>16))*0x9e3779b9u,width);
}

// A slot holds one representative vertex, or a permanent conflict.
// Different exact coordinates sharing a rounded bound (or merely a
// hash collision) always disable the shortcut for the entire slot.
__global__ void indexPlanes(surface::LbvhView bvh,unsigned* tags) {
    const unsigned face=blockIdx.x*blockDim.x+threadIdx.x;
    if (face>=unsigned(bvh.triangleCount)) return;
    for (unsigned axis=0;axis<3;++axis) for (unsigned k=0;k<3;++k) {
        const auto x=bvh.triangles[face].v[k][axis];
        const float bounds[]={__double2float_rd(x),__double2float_ru(x)};
        for (const float f:bounds) {
            auto* slot=tags+planeSlot(bvh.triangleCount,axis,f);
            const auto old=atomicCAS(slot,0u,3*face+k+1);
            if (old && old!=UINT32_MAX && bvh.triangles[(old-1)/3].v[(old-1)%3][axis]!=x)
                atomicExch(slot,UINT32_MAX);
        }
    }
}

template<bool moving = false, bool buildingCache = false, bool incremental = false>
__device__ Winner search(surface::LbvhView bvh, int anchor, const Frame& frame, Winner best,
                         int root=0, int omit=-1, unsigned* visits=nullptr,const unsigned* changed=nullptr,
                         SearchSet subset=Stationary,const unsigned* planes=nullptr) {
    auto axis=planes ? flatAxis(bvh.triangles[anchor]) : 3u;
    bool positive=false;
    float boundary=0.f;
    if (axis<3) {
        const double normal[]={frame.n.x,frame.n.y,frame.n.z};
        positive=normal[axis]>0;
        const auto x=bvh.triangles[anchor].v[0][axis];
        boundary=positive ? __double2float_ru(x) : __double2float_rd(x);
        const auto tag=planes[planeSlot(bvh.triangleCount,axis,boundary)];
        if (!tag || tag==UINT32_MAX) axis=3;
    }
    int stack[surface::kLbvhStackSize];
    int top = 0;
    stack[top++] = root;
    // At a grazing tangency the radius may exceed the entire geometry by
    // many orders of magnitude. In that regime the centre-distance test
    // loses discrimination. Keep the candidate but use anchor-plane bounds.
    const auto& global=bvh.boxes[0];
    const double extent=fmax(global.hi[0]-global.lo[0],
                        fmax(global.hi[1]-global.lo[1],global.hi[2]-global.lo[2]));
    bool seeded = moving && best.face>=0 && best.radius<extent*1.e7;
    while (top > 0) {
        const int node = stack[--top];
        if constexpr (incremental) {
            if (subset==Stationary) {
                if (node>=bvh.triangleCount-1 && (changed[node]&Moving)) continue;
            } else if (!(changed[node]&subset)) continue;
        }
        // A vertex strictly beyond the anchor but inside this bound
        // would have the same outward rounding and caused a conflict.
        if (axis<3) {
            const auto& box=bvh.boxes[node];
            if ((positive ? box.hi[axis] : box.lo[axis])==boundary) continue;
        }
        if (moving && (node==omit || outsideBall(bvh.boxes[node],frame,best.radius))) continue;
        if (!seeded) {
            const double bound = boxBound(bvh.boxes[node], frame);
            if (!isfinite(bound) || bound > best.radius) continue;
        }
        const int leaf = node - (bvh.triangleCount - 1);
        if (leaf >= 0) {
            if (leaf == anchor) continue;
            if (seeded && (leaf==best.face || separated(bvh.triangles[leaf],frame,best.radius))) continue;
            if (moving && visits) ++*visits;
            best.consider(bvh,leaf,frame);
            if (best.radius==0) break;
            // A ray missing a previous witness can acquire a useful
            // sphere during traversal. Keep near-first descent for the
            // initial cache, where every direction starts without one.
            if (moving && !buildingCache && !seeded && best.face>=0 && best.radius<extent*1.e7)
                seeded=true;
        } else {
            const int left = bvh.left[node], right = bvh.right[node];
            if (seeded) {
                stack[top++]=right;
                stack[top++]=left;
                continue;
            }
            const double dl = boxBound(bvh.boxes[left], frame);
            const double dr = boxBound(bvh.boxes[right], frame);
            const int near = dl <= dr ? left : right, far = dl <= dr ? right : left;
            if (isfinite(fmax(dl,dr)) && fmax(dl,dr) <= best.radius) stack[top++] = far;
            if (isfinite(fmin(dl,dr)) && fmin(dl,dr) <= best.radius) stack[top++] = near;
        }
    }
    return best;
}

__device__ MedialBall finish(const Frame& frame, Winner winner) {
    const double best=winner.radius, contactDistance=winner.chord;
    const int witness=winner.face;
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

__device__ bool makeFrame(const TriangleD& tri, int side, double cap, Frame& frame) {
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
        return false;
    }
    frame.signedInvArea = (side == 0 ? 1.0 : -1.0) / len;
    frame.n = scale(normal, frame.signedInvArea);
    const double3 axis = fabs(frame.n.x) < 0.75 ? double3{1,0,0} : double3{0,1,0};
    const double3 tangent = cross(frame.n, axis);
    frame.x = scale(tangent, 1.0 / sqrt(dot(tangent, tangent)));
    frame.y = cross(frame.n, frame.x);
    return true;
}

__global__ void invertOrder(const unsigned* order,unsigned n,unsigned* inverse) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) inverse[order[i]]=i;
}

__global__ void markPaths(unsigned n,const unsigned* inverse,const int* parent,const unsigned* moved,
                          unsigned count,unsigned* changed,SearchSet group) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int node=n-1+inverse[moved[i]];
    while (node>=0 && !(atomicOr(changed+node,unsigned(group))&group)) node=parent[node];
}

struct History {
    const unsigned* previous=nullptr;
    const unsigned* inverse=nullptr;
    const unsigned* changed=nullptr;
    unsigned* next=nullptr;
    bool stopped=false;
    const unsigned* planes=nullptr;
};

template<bool incremental>
__global__ void medialKernel(surface::LbvhView bvh,double cap,MedialBall* balls,const unsigned* order,
                             History history) {
    const int face = blockDim.x * blockIdx.x + threadIdx.x;
    if (face >= bvh.triangleCount) return;
    const unsigned i = 2u * face + blockIdx.y;
    const unsigned slot=incremental ? 2u*order[face]+blockIdx.y : i;
    Frame frame;
    if (!makeFrame(bvh.triangles[face],blockIdx.y,cap,frame)) {
        balls[i] = {{},0,-1,0};
        if constexpr (incremental) history.next[slot]=UINT32_MAX;
        return;
    }
    Winner best{cap,order};
    if constexpr (incremental) {
        const int base=bvh.triangleCount-1;
        if (history.previous && !(history.changed[base+face]&Moving)) {
            const auto old=history.previous[slot];
            // Reuse the best stationary competitor, even when a moving
            // face won the last frame. Newly stationary faces must join
            // the comparison before the new stationary winner is saved.
            auto subset=[&](SearchSet set) {
                return search<false,false,true>(bvh,face,frame,best,0,-1,nullptr,history.changed,set,history.planes);
            };
            if (old==UINT32_MAX || !(history.changed[base+history.inverse[old]]&Moving)) {
                if (old!=UINT32_MAX) best.consider(bvh,history.inverse[old],frame);
                if (history.stopped) best=subset(Stopped);
                atomicAdd(history.next+2u*bvh.triangleCount,1u);
            } else best=subset(Stationary);
            history.next[slot]=best.face<0 ? UINT32_MAX : order[best.face];
            balls[i]=finish(frame,subset(Moving));
            return;
        }
    }
    best=search(bvh,face,frame,best,0,-1,nullptr,nullptr,Stationary,history.planes);
    // Keep the actual zero-radius witness too. finish() intentionally
    // presents both a zero clearance and no candidate as invalid balls.
    if constexpr (incremental) history.next[slot]=best.face<0 ? UINT32_MAX : order[best.face];
    balls[i]=finish(frame,best);
}

__global__ void initRoots(surface::LbvhView reference, motion::Segment* bodies, unsigned count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) bodies[i].root=surface::groupRoot(reference,bodies[i].begin,bodies[i].end);
}

// Float LBVH boxes are intentionally inflated. Use actual double bounds
// at body roots, particularly for broad planar caps at the same height.
struct HeldViews { const motion::Self* data[16]{}; };
__global__ void bodyBounds(surface::LbvhView posed, motion::Segment* bodies, HeldViews held) {
    auto& body=bodies[blockIdx.x];
    __shared__ surface::BoxD tile[128];
    const unsigned t=threadIdx.x;
    surface::BoxD box;
    for (int k=0; k<3; ++k) { box.lo[k]=CUDART_INF; box.hi[k]=-CUDART_INF; }
    for (unsigned i=body.begin+t; i<body.end; i+=blockDim.x) {
        const auto& tri=posed.triangles[i];
        for (int v=0;v<3;++v) for (int k=0;k<3;++k) {
            box.lo[k]=fmin(box.lo[k],tri.v[v][k]);
            box.hi[k]=fmax(box.hi[k],tri.v[v][k]);
        }
    }
    tile[t]=box;
    for (unsigned step=blockDim.x/2; step; step/=2) {
        __syncthreads();
        if (t<step) for (int k=0;k<3;++k) {
            tile[t].lo[k]=fmin(tile[t].lo[k],tile[t+step].lo[k]);
            tile[t].hi[k]=fmax(tile[t].hi[k],tile[t+step].hi[k]);
        }
    }
    if (!t) {
        body.box=tile[0];
        body.held=held.data[blockIdx.x];
    }
}

// In a sliver, coordinate rounding can rotate the normal enough to
// change the set of competitors. Restrict reuse to well-resolved faces
// in both frames. The fallback has no radius cutoff.
__device__ bool wellResolved(const TriangleD& t, const Frame& frame) {
    const double3 a=load(t.v[0]);
    const double3 u=sub(load(t.v[1]),a), v=sub(load(t.v[2]),a);
    const double edge=sqrt(fmax(dot(u,u),dot(v,v)));
    const double scale=fmax(edge,fmax(fabs(a.x),fmax(fabs(a.y),fabs(a.z))));
    return scale*edge*fabs(frame.signedInvArea)*DBL_EPSILON < 1.e-10;
}

// An unbounded ray has no finite witness to recheck. A rigid transform
// preserves a support plane in exact arithmetic, but rounding can put a
// coplanar fourth point just above it, creating a very large radius with
// a small, relevant chord. Record which axis-preserving poses keep every
// near-plane vertex exactly coincident with the anchor in projection.
constexpr unsigned sharedOnly=8;
__device__ unsigned supportDirections(surface::LbvhView tree, int root, int face, const Frame& frame) {
    const auto& anchor=tree.triangles[face];
    unsigned along=0, normal=0;
    for (int k=0;k<3;++k) {
        if (anchor.v[0][k]==anchor.v[1][k] && anchor.v[0][k]==anchor.v[2][k]) normal|=1u<<k;
        for (int i=0;i<3;++i) {
            const auto* a=anchor.v[i];
            const auto* b=anchor.v[(i+1)%3];
            if (a[(k+1)%3]==b[(k+1)%3] && a[(k+2)%3]==b[(k+2)%3]) along|=1u<<k;
        }
    }
    const auto& box=tree.boxes[root];
    double span=0.;
    for (int k=0;k<3;++k) span=fmax(span,double(box.hi[k])-box.lo[k]);
    const double guard=1.e-8*span;
    const double n[]={frame.n.x,frame.n.y,frame.n.z};
    // Bits 0..2 test projection along a triangle edge. Bits 4..6
    // additionally test a constant coordinate normal to the plane.
    unsigned mask=sharedOnly|along|(normal<<4);
    int stack[surface::kLbvhStackSize], top=0;
    stack[top++]=root;
    while (top && mask) {
        const int node=stack[--top];
        const auto& bounds=tree.boxes[node];
        double high=0;
        for (int k=0;k<3;++k) {
            const double x=n[k]<0 ? bounds.lo[k] : bounds.hi[k];
            high+=n[k]*(x-anchor.v[0][k]);
        }
        if (high < -guard) continue;
        const int t=node-(tree.triangleCount-1);
        if (t<0) {
            stack[top++]=tree.left[node];
            stack[top++]=tree.right[node];
        } else if (t!=face) {
            for (const auto& v:tree.triangles[t].v) {
                if (dot(frame.n,sub(load(v),frame.base)) < -guard) continue;
                unsigned same=0;
                for (int k=0;k<3;++k)
                    if (v[k]==anchor.v[0][k]) same|=16u<<k;
                for (const auto& a:anchor.v) {
                    const bool x=v[0]==a[0], y=v[1]==a[1], z=v[2]==a[2];
                    if (x && y && z) same|=sharedOnly;
                    same|=unsigned(y && z) | (unsigned(x && z)<<1) | (unsigned(x && y)<<2);
                }
                mask &= same;
            }
        }
    }
    return (mask&15u)|(mask>>4);
}

__global__ void intrinsicKernel(surface::LbvhView reference, const motion::Segment* bodies,
                                const unsigned* owners, const unsigned* sorted, motion::Self* records,
                                unsigned first, unsigned end, unsigned body=0, const int* previous=nullptr) {
    const unsigned face=first+blockIdx.x*blockDim.x+threadIdx.x;
    if (face>=end) return;
    const auto owner=owners ? owners[sorted[face]] : body;
    auto& cached=records[2u*(face-first)+blockIdx.y];
    cached={};
    cached.root=bodies[owner].root;
    Frame frame;
    if (cached.root<0 || !makeFrame(reference.triangles[face],blockIdx.y,CUDART_INF,frame) ||
        !wellResolved(reference.triangles[face],frame)) {
        cached.count=-1;
        return;
    }
    Winner bound{CUDART_INF};
    if (previous) {
        const int hint=previous[2u*face+blockIdx.y];
        if (unsigned(hint)>=first && unsigned(hint)<end) bound.consider(reference,hint,frame);
    }
    // A supporting projection also proves that no vertex is above the
    // plane in this frame. Avoid a second, unbounded radius traversal.
    if (bound.face<0) {
        const auto directions=supportDirections(reference,cached.root,face,frame);
        if (directions) {
            cached.radius=CUDART_INF;
            cached.plane={owner,directions};
            return;
        }
    }
    const auto best=search<true,true>(reference,face,frame,bound,cached.root);
    cached.radius=best.radius;
    if (best.face<0) {
        cached.plane={owner,0};
        return;
    }
    if (!(best.radius>0)) {
        cached.count=-1;
        return;
    }
    // Retain co-tangent faces, including ties at common edges/vertices.
    // A crowded tie must go through the unrestricted search.
    const double reach=best.radius*(1+1.e-8);
    int stack[surface::kLbvhStackSize], top=0;
    stack[top++]=cached.root;
    while (top) {
        const int node=stack[--top];
        if (outsideBall(reference.boxes[node],frame,reach) ||
            boxBound(reference.boxes[node],frame)>reach) continue;
        const int other=node-(reference.triangleCount-1);
        if (other<0) {
            stack[top++]=reference.left[node];
            stack[top++]=reference.right[node];
        } else if (unsigned(other)!=face && !separated(reference.triangles[other],frame,reach)) {
            double chord;
            if (triangleRadius(reference.triangles[other],frame,chord)<=reach) {
                if (cached.count==4) { cached.count=-1; return; }
                cached.faces[cached.count++]=other;
            }
        }
    }
    if (!cached.count) cached.count=-1;
}

__global__ void movingKernel(surface::LbvhView bvh, const motion::Segment* bodies, unsigned count,
                             const motion::Self* records, int* witnesses, motion::Limits limits,
                             unsigned* counts, bool mixed) {
    const int face=blockIdx.x*blockDim.x+threadIdx.x;
    if (face>=bvh.triangleCount) return;
    const unsigned i=2u*face+blockIdx.y;
    Frame frame;
    if (!makeFrame(bvh.triangles[face],blockIdx.y,CUDART_INF,frame)) {
        witnesses[i]=-1;
        return;
    }
    // A changed shape has no invariant self-contact radius. The previous
    // witness may still bound the new search after exact reevaluation.
    unsigned origin=0;
    if (mixed) {
        unsigned b=0;
        while (bodies[b].end<=unsigned(face)) ++b;
        origin=2u*bodies[b].begin;
        records=bodies[b].held;
    }
    const auto cached=records ? records[i-origin] : motion::Self{};
    Winner best{CUDART_INF,limits.tieOrder};
    for (int j=0;j<cached.count;++j) best.consider(bvh,cached.faces[j],frame);
    bool reuse=records && wellResolved(bvh.triangles[face],frame);
    if (records && !cached.count) {
        const auto p=cached.plane;
        const auto axes=p.owner<16 ? limits.axes.preserved[p.owner] : 0u;
        reuse &= (p.directions & (axes|sharedOnly))!=0;
    } else reuse &= cached.count>0 && best.face>=0 &&
                    fabs(best.radius-cached.radius)<=1.e-9*cached.radius;
    if (reuse) atomicAdd(counts,1u);
    else best=Winner{CUDART_INF,limits.tieOrder};
    // The previous contact is an upper bound only after evaluating it at
    // this pose. All other bodies still compete with the intrinsic result.
    const int previous=witnesses[i];
    if (previous>=0 && previous!=best.face) {
        best.consider(bvh,previous,frame);
        if (best.face==previous) atomicAdd(counts+1,1u);
    }
    unsigned visits=0;
    if (count<=16) {
        for (unsigned b=0;b<count;++b) {
            const auto& body=bodies[b];
            if (reuse && body.root==cached.root) continue;
            if (body.root<0) {
                best=search<true>(bvh,face,frame,best,0,reuse ? cached.root : -1,&visits);
                break;
            }
            const double lower=boxBound(body.box,frame);
            if (isfinite(lower) && lower<=best.radius && !outsideBall(body.box,frame,best.radius))
                best=search<true>(bvh,face,frame,best,body.root,-1,&visits);
        }
    } else best=search<true>(bvh,face,frame,best,0,reuse ? cached.root : -1,&visits);
    if (visits) atomicAdd(counts+2,1u);
    if (best.face<0 || !(best.radius>0)) { witnesses[i]=-1; return; }
    // Only small angles can ever be classified as SmoothLocal. Keep
    // just a signed witness index per ray, not two full sphere records.
    const double angle=2*asin(fmin(1.,0.5*best.chord/best.radius))*(180/CUDART_PI);
    if (angle<medial::kSmallContactDegrees) witnesses[i]=-2-best.face;
    else {
        witnesses[i]=best.face;
        limits.apply(face,best.face,best.chord);
    }
}

__global__ void resolveSmall(surface::LbvhView bvh, const FaceAdjacency* adjacency,
                             int* witnesses, double sharpAngle, motion::Limits limits) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=2u*bvh.triangleCount || witnesses[i]>=-1) return;
    const int face=i/2, other=-2-witnesses[i];
    witnesses[i]=other;
    Frame frame;
    if (!makeFrame(bvh.triangles[face],i%2,CUDART_INF,frame)) return;
    Winner best{CUDART_INF};
    best.consider(bvh,other,frame);
    const auto ball=finish(frame,best);
    if (ball.contact<0) return;
    const double angle=2*asin(fmin(1.,0.5*best.chord/best.radius))*(180/CUDART_PI);
    if (classifyContact(bvh,adjacency,face,other,angle,best.chord,ball.center,sharpAngle)!=
        medial::ContactClass::SmoothLocal || hasOtherConstraint(bvh,adjacency,face,ball,sharpAngle))
        limits.apply(face,other,best.chord);
}

}  // namespace

void motion::prepare(surface::LbvhView reference, Segment* bodies, unsigned count, const unsigned* owners,
                     const unsigned* sorted, Self* intrinsic) {
    initRoots<<<(count+127)/128,128>>>(reference,bodies,count);
    gpu::check(cudaGetLastError(),"resolve body subtrees");
    if (!intrinsic) return;
    const dim3 grid((reference.triangleCount+127)/128,2);
    intrinsicKernel<<<grid,128>>>(reference,bodies,owners,sorted,intrinsic,0,reference.triangleCount);
    gpu::check(cudaGetLastError(),"cache intrinsic contacts");
}

void motion::Field::updateContacts(surface::LbvhView posed, std::span<const unsigned> changed,
                                    RigidAxes axes) {
    const unsigned count=segments.size();
    // A deforming sequence may contain rigid blocks or intervals with
    // constant local shape. Ignore isolated duplicate endpoints. Invalidate
    // on the first changed vertex, before any witness is reused.
    bool mixed=false;
    HeldViews views;
    for (unsigned b=0;b<held.size();++b) {
        auto& shape=held[b];
        if (changed[b]) {
            shape.repeated=0;
            shape.contacts.reset();
            continue;
        }
        if (shape.repeated<2 && ++shape.repeated==2) {
            const auto range=segments[b];
            const unsigned n=range.end-range.begin;
            shape.contacts.resizeDiscard(2ull*n);
            shape.referenceAxes=axes.preserved[b];
            intrinsicKernel<<<dim3((n+127)/128,2),128>>>(posed,bodies.data(),nullptr,nullptr,
                shape.contacts.data(),range.begin,range.end,b,witness.data());
            gpu::check(cudaGetLastError(),"cache unchanged wall shape");
        }
        if (shape.contacts.empty()) continue;
        axes.preserved[b]&=shape.referenceAxes;
        views.data[b]=shape.contacts.data();
        mixed=true;
    }
    if (count && count<=16) {
        bodyBounds<<<count,128>>>(posed,bodies.data(),views);
        gpu::check(cudaGetLastError(),"refit body bounds");
    }
    const Limits limits{minimum,maximum,options.layersPerGap,gap.data(),tieOrder,axes};
    movingKernel<<<dim3((posed.triangleCount+127)/128,2),128>>>(posed,bodies.data(),count,intrinsic.data(),
        witness.data(),limits,counters.data(),mixed);
    gpu::check(cudaGetLastError(),"update moving contacts");
    resolveSmall<<<(2u*posed.triangleCount+127)/128,128>>>(posed,adjacency.data(),witness.data(),
                                                           options.sharpAngleDegrees,limits);
    gpu::check(cudaGetLastError(),"classify moving contacts");
}

void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls) {
    if (bvh.triangleCount == 0) return;
    gpu::DeviceArray<FaceAdjacency> adjacency(bvh.triangleCount);
    computeFaceAdjacency(bvh, adjacency.data());
    computeMedialAxis(bvh, radiusCap, balls, adjacency.data(), 45.0);
}

void computeMedialAxis(surface::LbvhView bvh, double radiusCap, MedialBall* balls,
                       const FaceAdjacency* adjacency, double sharpAngleDegrees, const unsigned* tieOrder) {
    if (bvh.triangleCount == 0) return;
    if (!balls || !adjacency || !(sharpAngleDegrees >= 0 && sharpAngleDegrees <= 180))
        throw std::invalid_argument("computeMedialAxis: invalid output, adjacency or sharp angle");
    constexpr unsigned block = 128;
    const unsigned count = 2u * bvh.triangleCount;
    // Host downloads include struct padding around the classification enum.
    gpu::check(cudaMemset(balls, 0, static_cast<std::size_t>(count) * sizeof(MedialBall)),
               "initialize medial records");
    const dim3 grid((bvh.triangleCount + block - 1) / block, 2);
    medialKernel<false><<<grid, block>>>(bvh,radiusCap,balls,tieOrder,History{});
    gpu::check(cudaGetLastError(), "medialKernel");
    classifyKernel<<<(count + block - 1) / block, block>>>(bvh, adjacency, sharpAngleDegrees, balls);
    gpu::check(cudaGetLastError(), "classify medial contacts");
}

void motion::fieldContacts(surface::LbvhView wall,const FaceAdjacency* adjacency,double angle,
                           const unsigned* order,const int* parents,int* scratch,MedialBall* balls,
                           ContactUpdate* update) {
    constexpr unsigned block=128;
    const unsigned n=wall.triangleCount;
    gpu::check(cudaMemset(balls,0,2ull*n*sizeof(MedialBall)),"initialize updated contact records");
    History history;
    // With identical motion sets only the moving anchors search the
    // full tree. Avoid indexing every vertex for just one block of work.
    const bool few=update && update->sameMovingSet && update->moved.size()<=block;
    if (n>block && !few) {
        // Borrow the internal-node counters until the size refit. The
        // curvature builder bounds the face count by INT_MAX/3.
        auto* tags=reinterpret_cast<unsigned*>(scratch);
        gpu::check(cudaMemset(tags,0,(n-1)*sizeof(unsigned)),"clear support coordinates");
        indexPlanes<<<(n+block-1)/block,block>>>(wall,tags);
        gpu::check(cudaGetLastError(),"index exact support coordinates");
        history.planes=tags;
    }
    gpu::DeviceArray<unsigned> inverse,changed,ids;
    if (update) {
        if (update->previous && (update->previous==&update->next || update->previous->size()!=2ull*n+1))
            throw std::invalid_argument("changed contact history layout");
        for (auto id:update->moved) if (id>=n) throw std::invalid_argument("invalid moving contact face");
        for (auto id:update->stopped) if (id>=n) throw std::invalid_argument("invalid stopped contact face");
        update->next.resizeDiscard(2ull*n+1);
        history.next=update->next.data();
        gpu::check(cudaMemset(history.next+2ull*n,0,sizeof(unsigned)),"reset contact counter");
    }
    if (update && update->previous && update->moved.size()<n) {
        inverse.resizeDiscard(n);
        changed.resizeDiscard(2ull*n-1);
        changed.fillBytes(0);
        invertOrder<<<(n+block-1)/block,block>>>(order,n,inverse.data());
        gpu::check(cudaGetLastError(),"invert updated face order");
        auto mark=[&](std::span<const unsigned> faces,SearchSet group) {
            if (faces.empty()) return;
            ids.upload(faces.data(),faces.size());
            markPaths<<<(faces.size()+block-1)/block,block>>>(n,inverse.data(),parents,ids.data(),
                                                             faces.size(),changed.data(),group);
            gpu::check(cudaGetLastError(),"mark moving contact paths");
        };
        mark(update->moved,Moving);
        mark(update->stopped,Stopped);
        history.previous=update->previous->data();
        history.inverse=inverse.data();
        history.changed=changed.data();
        history.stopped=!update->stopped.empty();
    }
    const dim3 grid((n+block-1)/block,2);
    constexpr auto cap=std::numeric_limits<double>::infinity();
    if (update) medialKernel<true><<<grid,block>>>(wall,cap,balls,order,history);
    else medialKernel<false><<<grid,block>>>(wall,cap,balls,order,history);
    gpu::check(cudaGetLastError(),"update medial samples");
    classifyKernel<<<(2*n+block-1)/block,block>>>(wall,adjacency,angle,balls);
    gpu::check(cudaGetLastError(),"reclassify updated contacts");
}

}  // namespace feature
