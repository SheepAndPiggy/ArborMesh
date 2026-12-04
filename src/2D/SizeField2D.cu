#include "SurfaceQueries2D.cuh"
#include <cfloat>
#include <limits>

namespace mesh2d {
namespace {
constexpr unsigned block = 128;
__device__ double vertexSize(Vec2 previous, Vec2 point, Vec2 next, double hMin,
                              double hMax, SizeFieldOptions options) {
    const Vec2 a = point - previous, b = next - point;
    const double la = length(a), lb = length(b);
    const double angle = acos(fmax(-1., fmin(1., dot(a * (1 / la), b * (1 / lb)))));
    if (angle > options.sharpAngleDegrees * CUDART_PI / 180.) return hMin;
    // Circumcircle curvature of three consecutive polyline vertices.
    const double curvature = 2 * fabs(cross(a * (1 / la), b * (1 / lb))) / length(next - previous);
    return curvature > 0 ? fmax(hMin, fmin(hMax, 2 * CUDART_PI / (options.pointsPerCircle * curvature))) : hMax;
}
__global__ void initialSizes(SurfaceView view, Segment* output, double* gap,
                              double hMin, double hMax, SizeFieldOptions options) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    auto s = view.segments[i];
    s.h0 = vertexSize(s.before, s.a, s.b, hMin, hMax, options);
    s.h1 = vertexSize(s.a, s.b, s.after, hMin, hMax, options);
    output[i] = s;
    gap[i] = hMax;
}

struct Contact { double radius = std::numeric_limits<double>::infinity(), chord = 0; };
__device__ double determinant(Vec2 a, Vec2 b) {
    const double product = __dmul_rn(a.y, b.x);
    return fma(a.x, b.y, -product) - fma(a.y, b.x, -product);
}
__device__ Contact circleContact(Segment s, Segment anchor, int side) {
    const Vec2 edgeAnchor = anchor.b - anchor.a;
    const double anchorLength = length(edgeAnchor);
    const Vec2 tangent = edgeAnchor * (1 / anchorLength);
    const Vec2 origin = anchor.a * 0.5 + anchor.b * 0.5;
    const double sign = side ? -1 : 1;
    const Vec2 a = {dot(s.a - origin, tangent), sign * determinant(edgeAnchor, s.a - anchor.a) / anchorLength};
    const Vec2 b = {dot(s.b - origin, tangent), sign * determinant(edgeAnchor, s.b - anchor.a) / anchorLength};
    const Vec2 normal = {0, 1};
    Contact best;
    for (Vec2 q : {a, b}) {
        const double height = dot(q, normal);
        if (height > 0) {
            const double r = dot(q, q) / (2 * height);
            if (r < best.radius) best = {r, length(q)};
        }
    }
    const Vec2 edge = b - a;
    const double extent = length(edge);
    const Vec2 u = edge * (1 / extent), w = a - u * dot(a, u);
    const double wn = dot(w, normal), un = dot(u, normal), w2 = dot(w, w);
    const double disc = sqrt(wn * wn + un * un * w2);
    double r = CUDART_INF;
    if (w2 == 0) r = 0;
    else if (wn >= 0 && disc + wn > 0) r = w2 / (disc + wn);
    else if (un != 0) r = (disc - wn) / (un * un);
    const double along = r * un - dot(a, u);
    if (along >= 0 && along <= extent && r < best.radius) {
        const Vec2 q = a + u * along;
        best = {r, length(q)};
    }
    return best;
}
__device__ double radiusBound(Box b, Vec2 origin, Vec2 normal) {
    const Vec2 support = {normal.x < 0 ? b.lo.x : b.hi.x, normal.y < 0 ? b.lo.y : b.hi.y};
    const double height = dot(support - origin, normal);
    if (height <= 0) return CUDART_INF;
    const double distance = boxDistance(b, origin);
    return (0.5 - 16 * DBL_EPSILON) * distance * distance / height;
}
__device__ double turnAtStart(const Segment& s) {
    const Vec2 a = s.a - s.before, b = s.b - s.a;
    const Vec2 u = a * (1 / length(a)), v = b * (1 / length(b));
    return atan2(cross(u, v), dot(u, v)) * (180 / CUDART_PI);
}

__device__ bool regularTurn(SurfaceView view, int corner) {
    const auto s = view.segments[corner];
    if (s.previous < 0 || s.next < 0 || s.previous >= view.count || s.next >= view.count) return false;
    const double angle = turnAtStart(s);
    if (fabs(angle) <= 1e-8 || fabs(angle) > medial::kSmoothTurnDegrees) return false;
    // A lone small crease bordered by flat edges is deliberately uncertain.
    for (int neighbor : {s.previous, s.next}) {
        const double other = turnAtStart(view.segments[neighbor]);
        const double ratio = other / angle;
        if (!(ratio >= 0.5 && ratio <= 2 && fabs(other) <= medial::kSmoothTurnDegrees)) return false;
    }
    return true;
}

__device__ medial::ContactClass classifyContact(SurfaceView view, int anchor, int witness,
                                                 Vec2 contact, double chord, double angle,
                                                 double sharpAngle) {
    using medial::ContactClass;
    const auto start = view.segments[anchor];
    if (!isfinite(chord) || !(chord > 0) || !isfinite(angle) ||
        !isfinite(contact.x) || !isfinite(contact.y)) return ContactClass::Uncertain;
    if (start.ring < 0 || start.previous < 0 || start.next < 0) return ContactClass::Uncertain;
    if (start.ring != view.segments[witness].ring) return ContactClass::Gap;
    bool local = false, smooth = false;
    for (int direction : {-1, 1}) {
        int corners[medial::kLocalHops];
        unsigned count = 0;
        int current = anchor;
        double arcLength = 0.5 * length(start.b - start.a);
        bool found = false;
        for (unsigned hop = 0; hop < medial::kLocalHops; ++hop) {
            const auto s = view.segments[current];
            const int next = direction > 0 ? s.next : s.previous;
            if (next < 0 || next >= view.count) return ContactClass::Uncertain;
            if (next == anchor) break;
            corners[count++] = direction > 0 ? next : current;
            const auto target = view.segments[next];
            if (next == witness) {
                arcLength += length(contact - (direction > 0 ? target.a : target.b));
                found = true;
                break;
            }
            arcLength += length(target.b - target.a);
            current = next;
        }
        if (!found || arcLength > 4 * chord * (1 + 64 * DBL_EPSILON)) continue;
        local = true;
        bool regular = true;
        double totalTurn = 0;
        for (unsigned k = 0; k < count; ++k) {
            const double turn = fabs(turnAtStart(view.segments[corners[k]]));
            if (turn > sharpAngle + 64 * DBL_EPSILON) return ContactClass::SharpFeature;
            totalTurn += turn;
            regular &= regularTurn(view, corners[k]);
        }
        smooth |= regular && totalTurn <= medial::kSmallContactDegrees;
    }
    if (!local) return ContactClass::Gap;
    if (angle < medial::kSmallContactDegrees && smooth) return ContactClass::SmoothLocal;
    return ContactClass::Uncertain;
}

// Keep ambiguous multi-contact circles: a local witness alone cannot rule
// out a simultaneous contact with a different wall or a protected feature.
__device__ bool hasOtherContact(SurfaceView view, int anchor, int witness, int side,
                                 Vec2 origin, Vec2 normal, double radius, double sharpAngle) {
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        const double lower = radiusBound(view.boxes[node], origin, normal);
        if (!isfinite(lower) || lower > radius * (1 + 4096 * DBL_EPSILON)) continue;
        if (node < view.count - 1) {
            stack[top++] = view.left[node]; stack[top++] = view.right[node];
            continue;
        }
        const int j = node - view.count + 1;
        if (j == anchor || j == witness) continue;
        const auto candidate = circleContact(view.segments[j], view.segments[anchor], side);
        if (!isfinite(candidate.radius) || fabs(candidate.radius - radius) >
            4096 * DBL_EPSILON * fmax(radius, candidate.radius)) continue;
        const Vec2 contact = closestPoint(view.segments[j], origin + normal * radius);
        const double angle = 2 * asin(fmin(1., 0.5 * (candidate.chord / radius))) * (180 / CUDART_PI);
        if (classifyContact(view, anchor, j, contact, candidate.chord, angle, sharpAngle) !=
            medial::ContactClass::SmoothLocal) return true;
    }
    return false;
}

__global__ void medialSizes(SurfaceView view, double hMin, double hMax, double layers,
                            double sharpAngle, double* gap, MedialSample* samples = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    const auto s = view.segments[i];
    const Vec2 origin = s.a * 0.5 + s.b * 0.5, edge = s.b - s.a;
    const Vec2 unitNormal = Vec2{-edge.y, edge.x} * (1 / length(edge));
    for (int side = 0; side < 2; ++side) {
        const Vec2 normal = unitNormal * (side ? -1 : 1);
        Contact best;
        int witness = -1;
        int stack[kStackSize], top = 0;
        stack[top++] = 0;
        while (top) {
            const int node = stack[--top];
            const double lower = radiusBound(view.boxes[node], origin, normal);
            if (!isfinite(lower) || lower > best.radius * (1 + 4096 * DBL_EPSILON)) continue;
            if (node < view.count - 1) {
                stack[top++] = view.left[node]; stack[top++] = view.right[node];
            } else {
                const int j = node - view.count + 1;
                if (j == i) continue;
                const Contact contact = circleContact(view.segments[j], s, side);
                if (!isfinite(contact.radius)) continue;
                const double tolerance = 4096 * DBL_EPSILON * fmax(best.radius, contact.radius);
                if (witness < 0 || contact.radius < best.radius - tolerance) {
                    best = contact; witness = j;
                } else if (fabs(contact.radius - best.radius) <= tolerance) {
                    // A polygonal circle can touch many edges at the same
                    // radius. Use its widest contact chord deterministically.
                    best.radius = fmin(best.radius, contact.radius);
                    if (contact.chord > best.chord) { best.chord = contact.chord; witness = j; }
                }
            }
        }
        if (witness < 0 || best.radius <= 0) continue;
        const Vec2 center = origin + normal * best.radius;
        const Vec2 contact = closestPoint(view.segments[witness], center);
        const double angle = 2 * asin(fmin(1., 0.5 * (best.chord / best.radius))) * (180 / CUDART_PI);
        auto classification = classifyContact(view, i, witness, contact, best.chord, angle, sharpAngle);
        if (classification == medial::ContactClass::SmoothLocal &&
            hasOtherContact(view, i, witness, side, origin, normal, best.radius, sharpAngle)) {
            classification = medial::ContactClass::Uncertain;
        }
        if (samples) {
            samples[2 * i + side] = {center, origin, contact, best.radius, best.chord, i, witness, side,
                                     classification, angle};
        }
        if (!gap || classification == medial::ContactClass::SmoothLocal) continue;
        const double h = fmax(hMin, fmin(hMax, best.chord / layers));
        const auto bits = static_cast<unsigned long long>(__double_as_longlong(h));
        atomicMin(reinterpret_cast<unsigned long long*>(gap + i), bits);
        atomicMin(reinterpret_cast<unsigned long long*>(gap + witness), bits);
    }
}
__global__ void setParents(SurfaceView view, int* parent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) parent[0] = -1;
    if (i < view.count - 1) {
        parent[view.left[i]] = i; parent[view.right[i]] = i;
    }
}
__global__ void finishSizes(SurfaceView view, Segment* segments, const double* gap,
                             const int* parent, int* arrivals, double* minima) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    segments[i].h0 = fmin(segments[i].h0, gap[i]);
    segments[i].h1 = fmin(segments[i].h1, gap[i]);
    int node = view.count - 1 + i;
    minima[node] = fmin(segments[i].h0, segments[i].h1);
    while ((node = parent[node]) >= 0) {
        __threadfence();
        if (atomicAdd(arrivals + node, 1) == 0) return;
        minima[node] = fmin(minima[view.left[node]], minima[view.right[node]]);
    }
}
}
std::vector<MedialSample> computeMedialSamples(const SurfaceData& surface, const SizeFieldOptions& options) {
    if (!(options.sharpAngleDegrees >= 0 && options.sharpAngleDegrees <= 180)) {
        throw std::invalid_argument("invalid medial sharp-angle threshold");
    }
    const auto view = surface.view();
    gpu::DeviceArray<MedialSample> samples(2ull * view.count);
    samples.fillBytes(0);
    medialSizes<<<(view.count + block - 1) / block, block>>>(view, 0, 0, 1, options.sharpAngleDegrees, nullptr, samples.data());
    gpu::check(cudaGetLastError(), "2D medial samples");
    auto output = samples.download();
    output.erase(std::remove_if(output.begin(), output.end(), [](const auto& sample) {
        return !(sample.radius > 0 && std::isfinite(sample.radius));
    }), output.end());
    return output;
}
SizeField::SizeField(const SurfaceData& surface, double hMin, double hMax,
                     const SizeFieldOptions& options) {
    if (!(hMin > 0 && hMin <= hMax && std::isfinite(hMax)) ||
        !(options.gradation > 1 && std::isfinite(options.gradation)) ||
        !(options.pointsPerCircle > 0 && std::isfinite(options.pointsPerCircle)) ||
        !(options.layersPerGap > 0 && std::isfinite(options.layersPerGap)) ||
        !(options.sharpAngleDegrees >= 0 && options.sharpAngleDegrees <= 180)) {
        throw std::invalid_argument("Invalid 2D size-field parameters");
    }
    const auto view = surface.view();
    const unsigned blocks = (view.count + block - 1) / block;
    segments_.resizeDiscard(view.count);
    segments_.fillBytes(0);
    nodeMin_.resizeDiscard(2ull * view.count - 1);
    gpu::DeviceArray<double> gap(view.count);
    gpu::DeviceArray<int> parent(2ull * view.count - 1), arrivals(view.count - 1);
    arrivals.fillBytes(0);
    initialSizes<<<blocks, block>>>(view, segments_.data(), gap.data(), hMin, hMax, options);
    medialSizes<<<blocks, block>>>(view, hMin, hMax, options.layersPerGap, options.sharpAngleDegrees, gap.data());
    setParents<<<blocks, block>>>(view, parent.data());
    finishSizes<<<blocks, block>>>(view, segments_.data(), gap.data(), parent.data(), arrivals.data(), nodeMin_.data());
    gpu::check(cudaGetLastError(), "2D feature size field");
    gpu::check(cudaDeviceSynchronize(), "2D feature size field completion");
    view_ = {view, segments_.data(), nodeMin_.data(), hMin, hMax, options.gradation - 1};
}
} // namespace mesh2d
