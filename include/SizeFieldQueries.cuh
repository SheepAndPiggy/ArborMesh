#pragma once

#include <math_constants.h>
#include <cfloat>

namespace feature::detail {

__device__ inline double dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Minimize a linear size along the segment plus g times distance to p.
// The 1-D convex function attains its minimum at an endpoint or where its
// derivative vanishes. This also handles a projection onto the edge itself.
__device__ inline double edgeEnvelope(const double* a, const double* b, double ha, double hb,
                                      const double* p, double g) {
    double v[3], d[3];
    for (int k = 0; k < 3; ++k) {
        v[k] = b[k] - a[k];
        d[k] = p[k] - a[k];
    }
    const double len = sqrt(dot3(v, v));
    if (len == 0) {
        return fmin(ha, hb) + g * sqrt(dot3(d, d));
    }
    for (int k = 0; k < 3; ++k) {
        v[k] /= len;
    }
    const double proj = dot3(d, v), slope = (hb - ha) / len;
    double t;
    if (ha == hb) {
        // The gap contribution is constant along each edge.
        t = fmin(len, fmax(0., proj));
    } else if (slope >= g) {
        t = 0;
    } else if (slope <= -g) {
        t = len;
    } else {
        double perp[3];
        for (int k = 0; k < 3; ++k) {
            perp[k] = d[k] - proj * v[k];
        }
        t = fmin(len, fmax(0., proj - slope * sqrt(dot3(perp, perp) / ((g - slope) * (g + slope)))));
    }
    for (int k = 0; k < 3; ++k) {
        d[k] -= t * v[k];
    }
    return ha + (hb - ha) * (t / len) + g * sqrt(dot3(d, d));
}

// Keep the same FP contraction choices for sampling and for the last
// ulp of a split decision, including at an exactly equal threshold.
static __device__ __noinline__ double triangleEnvelope(const surface::TriangleD& tri,
        const double* h, double gap, const double* p, double g) {
    // For collapsed triangles the segment envelopes cover the whole face.
    const auto edges = [&](bool varying) {
        double best = CUDART_INF;
        for (int e = 0; e < 3; ++e) {
            const int next = (e + 1) % 3;
            const double ha = varying ? h[e] : 0., hb = varying ? h[next] : 0.;
            best = fmin(best, edgeEnvelope(tri.v[e], tri.v[next], ha, hb, p, g));
        }
        return best;
    };
    // Interior minimizer in an orthonormal frame in the triangle plane.
    double u[3], b[3], d[3];
    for (int k = 0; k < 3; ++k) {
        u[k] = tri.v[1][k] - tri.v[0][k];
        b[k] = tri.v[2][k] - tri.v[0][k];
        d[k] = p[k] - tri.v[0][k];
    }
    const double length = sqrt(dot3(u, u));
    if (length == 0) {
        return fmin(edges(true), gap + edges(false));
    }
    for (int k = 0; k < 3; ++k) {
        u[k] /= length;
    }
    double normal[3] = {u[1] * b[2] - u[2] * b[1], u[2] * b[0] - u[0] * b[2],
                        u[0] * b[1] - u[1] * b[0]};
    const double bx = dot3(b, u);
    double height = sqrt(dot3(normal, normal));
    if (height <= fabs(bx) / 256.) {
        // A nearly parallel pair loses at least eight bits here. Normalizing
        // the first edge before the cross product can tilt the plane enough
        // to move even a point on the face. Recover the product residuals
        // on the original edges and scale only after the subtraction.
        for (int k = 0; k < 3; ++k) {
            const int i = (k+1)%3, j = (k+2)%3;
            const double x = tri.v[1][i]-tri.v[0][i], y = tri.v[1][j]-tri.v[0][j];
            const double rounded = __dmul_rn(y, b[i]);
            normal[k] = (fma(x, b[j], -rounded) + fma(-y, b[i], rounded)) / length;
        }
        height = sqrt(dot3(normal, normal));
    }
    if (height == 0) {
        return fmin(edges(true), gap + edges(false));
    }
    for (int k = 0; k < 3; ++k) {
        normal[k] /= height;
    }
    const double v[3] = {normal[1] * u[2] - normal[2] * u[1], normal[2] * u[0] - normal[0] * u[2],
                         normal[0] * u[1] - normal[1] * u[0]};
    const double px = dot3(d, u), py = dot3(d, v), z = fabs(dot3(d, normal));
    // Test the projection in the triangle frame, preserving a sliver's altitude.
    const double sProj = py / height, tProj = (px - sProj * bx) / length;
    const double gradedDistance = sProj >= 0 && tProj >= 0 && sProj + tProj <= 1 ? g * z : edges(false);
    const double minH = fmin(h[0], fmin(h[1], h[2]));
    if (gap <= minH || (h[0] == h[1] && h[0] == h[2])) {
        return fmin(gap, minH) + gradedDistance;
    }
    double best = fmin(gap + gradedDistance, edges(true));
    const double gx = (h[1] - h[0]) / length, gy = (h[2] - h[0] - bx * gx) / height;
    const double remainder = g * g - (gx * gx + gy * gy);
    if (remainder > 0) {
        const double offset = z / sqrt(remainder);
        const double s = (py - offset * gy) / height, t = (px - offset * gx - s * bx) / length;
        if (s >= 0 && t >= 0 && s + t <= 1) {
            best = fmin(best, h[0] + px * gx + py * gy + z * sqrt(remainder));
        }
    }
    return fmax(minH, best);
}

// The closest point supplies an upper bound even when the minimum of
// the graded field is elsewhere. A separating plane through the query
// gives a lower bound by linearity at all three corners. Only decisive
// bounds bypass the full interpolant, including on very skinny faces.
// In value queries, keep the current best on rejection and always
// evaluate the interpolant for a possible improvement. A threshold
// query only needs a value strictly below edge for a certified hit.
__device__ inline double triangleCandidate(const surface::TriangleD& tri, const double* h,
                                            double gap, const double* p, double g, double edge,
                                            bool decisionOnly) {
    double q[3], d[3];
    surface::closestPointOnTriangle(tri,p,q);
    double scale=0;
    for (int k=0;k<3;++k) {
        d[k]=p[k]-q[k];
        scale+=fabs(p[k])+fabs(tri.v[0][k])+fabs(tri.v[1][k])+fabs(tri.v[2][k]);
    }
    const double radius=sqrt(dot3(d,d));
    const double margin=1024*DBL_EPSILON*(g*scale+edge);
    const double upper=fmin(gap,fmax(h[0],fmax(h[1],h[2])));
    if (upper+g*radius < edge-margin)
        return decisionOnly ? 0. : triangleEnvelope(tri,h,gap,p,g);
    bool separated=radius>0, awayFromGap=radius>0;
    for (int i=0;i<3;++i) {
        double v[3];
        for (int k=0;k<3;++k) v[k]=p[k]-tri.v[i][k];
        const auto projection=g*dot3(d,v);
        separated &= projection > radius*((edge-h[i])+margin);
        awayFromGap &= projection > radius*((edge-gap)+margin);
    }
    if (awayFromGap || gap>=edge) {
        if (separated) return edge;
        // Curvature may increase steeply away from an edge. Use an
        // independent supporting direction for the linear interpolant.
        // The edge opposite the largest value only chooses a direction.
        // All three vertices must still pass the separating-plane test.
        int hi=h[1]>h[0] ? 1 : 0;
        if (h[2]>h[hi]) hi=2;
        const auto* a=tri.v[(hi+1)%3];
        const auto* b=tri.v[(hi+2)%3];
        double ab[3];
        for (int k=0;k<3;++k) { d[k]=p[k]-a[k]; ab[k]=b[k]-a[k]; }
        const double norm2=dot3(ab,ab);
        const double t=norm2>0 ? fmin(1.,fmax(0.,dot3(ab,d)/norm2)) : 0.;
        for (int k=0;k<3;++k) d[k]-=t*ab[k];
        const double length=sqrt(dot3(d,d));
        bool reject=length>0;
        for (int i=0;i<3;++i) {
            double v[3];
            for (int k=0;k<3;++k) v[k]=p[k]-tri.v[i][k];
            reject &= g*dot3(d,v)>length*((edge-h[i])+margin);
        }
        if (reject) return edge;
    }
    return triangleEnvelope(tri,h,gap,p,g);
}

struct SizedPoint {
    double xyz[3], h;
};

// A linear interpolant attains its minimum at a vertex of the clipped
// polygon. Sutherland-Hodgman adds at most one vertex per clipping plane.
__device__ inline double clippedMinimum(const surface::TriangleD& tri, const double* h,
                                        const surface::BoxD& box, double gap) {
    SizedPoint buffers[2][10];
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            buffers[0][i].xyz[k] = tri.v[i][k];
        }
        buffers[0][i].h = h[i];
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
                auto& q = out[next++];
                for (int k = 0; k < 3; ++k) {
                    q.xyz[k] = a.xyz[k] + t * (b.xyz[k] - a.xyz[k]);
                }
                q.xyz[axis] = limit;
                q.h = a.h + t * (b.h - a.h);
            }
            if (db >= 0) {
                out[next++] = b;
            }
        }
        count = next;
    }
    // SAT already confirmed the intersection. At numerical tangency use
    // the conservative triangle lower bound if clipping lost the polygon.
    if (count == 0) {
        return fmin(gap, fmin(h[0], fmin(h[1], h[2])));
    }
    for (int j = 0; j < count; ++j) {
        gap = fmin(gap, buffers[0][j].h);
    }
    return gap;
}
} // namespace feature::detail

namespace feature {
__device__ inline double SizeFieldView::at(const double p[3]) const {
    return queryPoint(p, hMax, false);
}

__device__ inline bool SizeFieldView::requiresSplit(const double p[3], double edge) const {
    return queryPoint(p, edge, true) < edge;
}

__device__ inline double SizeFieldView::queryPoint(const double p[3], double cutoff,
                                                   bool decisionOnly) const {
    double best = fmin(hMax, cutoff);
    // In a threshold query only boxes within (cutoff-nodeMin)/gradient
    // can affect the answer. Enlarge this radius by the L1 conversion
    // error of the centre and round it up. Round squared box distances
    // down. Even an exact tangency continues to the double-precision test.
    // A rounded box distance can be a few ulps above the analytic
    // triangle result. Include that uncertainty in *both* traversals,
    // never in the final strict comparison with the requested edge.
    float point[3]{};
    double scale=0, error=0;
    for (int a=0;a<3;++a) {
        const auto& bounds=bvh.boxes[0];
        scale+=fabs(p[a])+fabs(double(bounds.lo[a]))+fabs(double(bounds.hi[a]));
        point[a]=__double2float_rn(p[a]);
        error=__dadd_ru(error,fabs(p[a]-double(point[a])));
    }
    const double margin=128*DBL_EPSILON*(gradient*scale+best);
    const double inverse=decisionOnly ? __ddiv_ru(1.,gradient) : 0.;
    const auto priority = [&](int node) {
        const double h=nodeMin[node];
        if (h>=best) return best;
        const auto& box=bvh.boxes[node];
        float d2=0;
        for (int k=0;k<3;++k) {
            const auto d=fmaxf(0.f,fmaxf(__fsub_rd(box.lo[k],point[k]),__fsub_rd(point[k],box.hi[k])));
            d2=__fmaf_rd(d,d,d2);
        }
        // Subtract the conversion error from the distance to get a
        // lower bound for the original double-precision query point.
        if (!decisionOnly) return h+gradient*fmax(0.,double(__fsqrt_rd(d2))-error)-margin;
        const double r=__dmul_ru(__dadd_ru(__dsub_ru(best,h),margin),inverse);
        const auto rad=__double2float_ru(__dadd_ru(r,error));
        const auto radius2=__fmul_ru(rad,rad);
        if (d2>radius2) return best;
        // A nonpositive score retains the node. Visit the larger overlap
        // first, handling infinite or equal bounds without subtracting them.
        return d2<radius2 ? double(d2-radius2) : 0.;
    };
    const auto visitOrder = [&](int node, double bound) {
        if (decisionOnly) return bound;
        // Overlapping boxes often share the same minimum. A small
        // preference for the closer centre finds a tight cutoff early
        // on rotated surfaces. This score is never used for pruning.
        const auto& box=bvh.boxes[node];
        float d=0;
        for (int k=0;k<3;++k)
            d+=fabsf(point[k]-(.5f*box.lo[k]+.5f*box.hi[k]));
        return bound+.25*gradient*d;
    };
    int stack[surface::kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
    while (top && best > hMin) {
        const int node = stack[--top];
        // In decision mode we exit on the first improvement, so the
        // lower bound already checked when pushing a child is still valid.
        if ((!decisionOnly || node == 0) && priority(node) >= best) {
            continue;
        }
        const int t = node - (bvh.triangleCount - 1);
        if (t >= 0) {
            const auto value=detail::triangleCandidate(bvh.triangles[t],curvatureH+3ull*t,
                                                        gapH[t],p,gradient,best,decisionOnly);
            if (decisionOnly && value<cutoff) return hMin;
            best=fmin(best,value);
        } else {
            const int l = bvh.left[node], r = bvh.right[node];
            const double ll = priority(l), rr = priority(r);
            if (visitOrder(l,ll) < visitOrder(r,rr)) {
                if (rr < best) {
                    stack[top++] = r;
                }
                if (ll < best) {
                    stack[top++] = l;
                }
            } else {
                if (ll < best) {
                    stack[top++] = l;
                }
                if (rr < best) {
                    stack[top++] = r;
                }
            }
        }
    }
    return fmax(hMin, best);
}

__device__ inline double SizeFieldView::onSurfaceInBox(const surface::BoxD& box, bool& cut) const {
    return queryBox(box, cut, 0.);
}

__device__ inline bool SizeFieldView::requiresSurfaceSplit(const surface::BoxD& box, bool& cut,
                                                            double edge) const {
    return queryBox(box, cut, edge) < edge;
}

__device__ inline double SizeFieldView::queryBox(const surface::BoxD& box, bool& cut,
                                                double stopBelow) const {
    double best = hMax;
    cut = false;
    int stack[surface::kLbvhStackSize];
    int top = 0;
    stack[top++] = 0;
    const auto query = surface::toBoxF(box);
    while (top) {
        const int node = stack[--top];
        if (!surface::overlaps(query, bvh.boxes[node]) ||
            (cut && nodeMin[node] >= (stopBelow > 0. ? stopBelow : best))) {
            continue;
        }
        const int t = node - (bvh.triangleCount - 1);
        if (t < 0) {
            stack[top++] = bvh.left[node];
            stack[top++] = bvh.right[node];
            continue;
        }
        const auto& tri = bvh.triangles[t];
        if (!surface::triangleIntersectsBox(tri, box)) {
            continue;
        }
        cut = true;
        // Still need the intersection flag even if this face cannot
        // refine. Clip only when the threshold straddles the vertex sizes.
        if (nodeMin[node] >= stopBelow && stopBelow > 0.) continue;
        const double* h = curvatureH + 3ull * t;
        if (gapH[t] < stopBelow || fmax(h[0], fmax(h[1],h[2])) < stopBelow)
            return hMin;
        const double lower = fmin(h[0], fmin(h[1], h[2]));
        if (gapH[t] <= lower || (h[0] == h[1] && h[0] == h[2])) {
            best = fmin(best, fmin(gapH[t], lower));
        } else {
            best = fmin(best, detail::clippedMinimum(tri, h, box, gapH[t]));
        }
        if (best <= hMin || best < stopBelow) return hMin;
    }
    return best;
}
} // namespace feature
