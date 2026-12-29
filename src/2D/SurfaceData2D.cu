#include "QuadTreeData.hpp"
#include "SurfaceQueries2D.cuh"
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <limits>
#include <mutex>

namespace mesh2d {
namespace {
constexpr unsigned block = 256;
unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + block - 1) / block); }

__global__ void computeKeys(const Segment* input, unsigned count, Box box,
                             std::uint64_t* keys, std::uint32_t* ids) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto center = input[i].a * 0.5 + input[i].b * 0.5;
    const double x = fmax(0., fmin(1., (center.x - box.lo.x) / (box.hi.x - box.lo.x)));
    const double y = fmax(0., fmin(1., (center.y - box.lo.y) / (box.hi.y - box.lo.y)));
    keys[i] = quadtree::encode(static_cast<std::uint32_t>(x * 2147483647.),
                               static_cast<std::uint32_t>(y * 2147483647.));
    ids[i] = i;
}
__global__ void gather(const Segment* input, const std::uint32_t* ids, int n, Segment* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[ids[i]];
}
__global__ void invertOrder(const std::uint32_t* ids, int n, std::uint32_t* inverse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) inverse[ids[i]] = i;
}
__global__ void remapNeighbors(Segment* segments, int n, const std::uint32_t* inverse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        segments[i].previous = inverse[segments[i].previous];
        segments[i].next = inverse[segments[i].next];
    }
}
__device__ __forceinline__ int commonPrefix(
    const std::uint64_t* keys,
    int count,
    int i,
    int j
) {
    if (j < 0 || j >= count) {
        return -1;
    }
    const std::uint64_t a = keys[i];
    const std::uint64_t b = keys[j];
    if (a != b) {
        return __clzll(static_cast<long long>(a ^ b));
    }
    return 64 + __clz(static_cast<int>(static_cast<unsigned>(i) ^ static_cast<unsigned>(j)));
}

__global__ void buildInternalNodes(
    const std::uint64_t* keys,
    int count,
    std::int32_t* left,
    std::int32_t* right,
    std::int32_t* parent
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count - 1) {
        return;
    }
    const int leafBase = count - 1;

    // Direction of the range covered by node i.
    const int d =
        commonPrefix(keys, count, i, i + 1) - commonPrefix(keys, count, i, i - 1) > 0
            ? 1
            : -1;
    const int minPrefix = commonPrefix(keys, count, i, i - d);

    // Upper bound for the range length, then binary search for the end.
    int maxLength = 2;
    while (commonPrefix(keys, count, i, i + maxLength * d) > minPrefix) {
        maxLength *= 2;
    }
    int length = 0;
    for (int step = maxLength / 2; step >= 1; step /= 2) {
        if (commonPrefix(keys, count, i, i + (length + step) * d) > minPrefix) {
            length += step;
        }
    }
    const int j = i + length * d;

    // Binary search for the split position.
    const int nodePrefix = commonPrefix(keys, count, i, j);
    int split = 0;
    int step = length;
    do {
        step = (step + 1) >> 1;
        if (commonPrefix(keys, count, i, i + (split + step) * d) > nodePrefix) {
            split += step;
        }
    } while (step > 1);
    const int gamma = i + split * d + (d < 0 ? d : 0);

    const int first = i < j ? i : j;
    const int last = i < j ? j : i;
    const std::int32_t leftChild = first == gamma ? leafBase + gamma : gamma;
    const std::int32_t rightChild = last == gamma + 1 ? leafBase + gamma + 1 : gamma + 1;

    left[i] = leftChild;
    right[i] = rightChild;
    parent[leftChild] = i;
    parent[rightChild] = i;
}

__global__ void refit(SurfaceView view, const int* parent, int* arrivals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    auto* boxes = const_cast<Box*>(view.boxes);
    int node = view.count - 1 + i;
    boxes[node] = bounds(view.segments[i]);
    while ((node = parent[node]) >= 0) {
        __threadfence();
        if (atomicAdd(arrivals + node, 1) == 0) return;
        const Box a = boxes[view.left[node]], b = boxes[view.right[node]];
        boxes[node] = {{fmin(a.lo.x, b.lo.x), fmin(a.lo.y, b.lo.y)},
                       {fmax(a.hi.x, b.hi.x), fmax(a.hi.y, b.hi.y)}};
    }
}
__global__ void distances(SurfaceView view, const Vec2* points, unsigned n, double* values) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] = signedDistance(view, points[i]);
}

struct Ring {
    Vec2 point;
    double side; // +1 if the positive-distance side is on the right
};

// The half-open y test counts shared vertices only once and excludes
// horizontal segments. Use the same convention as signedDistance().
__device__ bool onRay(Box box, Vec2 p) {
    return p.y >= box.lo.y && p.y < box.hi.y && p.x < box.hi.x;
}

__device__ bool crossesRay(const Segment& s, Vec2 p) {
    const double t = (p.y - s.a.y) / (s.b.y - s.a.y);
    return p.x < s.a.x + t * (s.b.x - s.a.x);
}

// Validated rings never cross or touch. Test one vertex against the other
// rings, so the orientation does not depend on an arbitrary probe offset.
__global__ void nesting(SurfaceView view, Ring* rings, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto p = rings[i].point;
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    bool inside = false;
    while (top) {
        const int node = stack[--top];
        const auto box = view.boxes[node];
        if (!onRay(box, p)) continue;
        if (node < view.count - 1) {
            stack[top++] = view.left[node];
            stack[top++] = view.right[node];
        } else {
            const auto& s = view.segments[node - view.count + 1];
            if (s.ring != static_cast<int>(i) && crossesRay(s, p)) inside = !inside;
        }
    }
    if (inside) rings[i].side = -rings[i].side;
}

struct Feature {
    Vec2 normal;
    double curvature;
};

__device__ Vec2 unit(Vec2 v) {
    const double norm = length(v);
    return {v.x / norm, v.y / norm};
}

__global__ void prepareFeatures(SurfaceView view, const Ring* rings, Feature* features, int* parents) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    if (i < view.count - 1) {
        parents[view.left[i]] = i;
        parents[view.right[i]] = i;
    }
    const auto& s = view.segments[i];
    const auto u = unit(s.a - s.before), v = unit(s.b - s.a);
    // Normalize before the cross product to avoid underflow/overflow in
    // the product of three edge lengths. Store curvature at the start.
    const double sine = __dmul_rn(u.x, v.y) - __dmul_rn(u.y, v.x);
    features[i] = {Vec2{v.y, -v.x} * rings[s.ring].side, 2 * fabs(sine) / length(s.b - s.before)};
}

// Mark paths to convex turns of at least 45 degrees. Stop at an ancestor
// already covered by another corner. Empty subtrees need no corner search.
__global__ void markCorners(SurfaceView view, const Feature* features, const int* parents, int* sharp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    const auto& s = view.segments[i];
    const auto a = features[s.previous].normal, b = features[i].normal;
    if (dot(a, b) > 0.7071067811865476 || dot(s.b - s.a, a) >= 0) return;
    int node = view.count - 1 + i;
    while (atomicExch(sharp + node, 1) == 0 && node != 0) node = parents[node];
}

__global__ void queryOrder(const Vec2* points, unsigned n, const Box* boxes, unsigned* keys, unsigned* ids) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Box b = boxes[0];
    const auto axis = [](double x, double lo, double hi) {
        return unsigned(65535. * fmin(1., fmax(0., (x - lo) / (hi - lo))));
    };
    keys[i] = unsigned(quadtree::encode(axis(points[i].x, b.lo.x, b.hi.x), axis(points[i].y, b.lo.y, b.hi.y)));
    ids[i] = i;
}

__global__ void geometryQueries(SurfaceView view, const Vec2* points, unsigned count, const unsigned* order,
                                const Feature* features, const int* sharp, GeometrySample* samples) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = order ? order[i] : i;
    const Vec2 p = points[id];
    GeometrySample sample;
    double best = CUDART_INF;
    sample.cornerDistance = CUDART_INF;
    double radius2 = CUDART_INF, corner2 = CUDART_INF;
    // Keep the bounds conservative even if squaring would underflow or
    // overflow. The actual distances still use double-precision hypot.
    const auto lowerBound = [p](Box box) {
        const double dx = fmax(0., fmax(__dsub_rd(box.lo.x, p.x), __dsub_rd(p.x, box.hi.x)));
        const double dy = fmax(0., fmax(__dsub_rd(box.lo.y, p.y), __dsub_rd(p.y, box.hi.y)));
        return __fma_rd(dx, dx, __dmul_rd(dy, dy));
    };
    // Equal-distance segments use the original right-first traversal
    // order. Sharp vertices use increasing Morton index as before.
    int corner = -1;
    bool inside = false;
    int stack[kStackSize], top = 0;
    stack[top++] = 0;
    while (top) {
        const int node = stack[--top];
        const auto box = view.boxes[node];
        const bool ray = onRay(box, p);
        const double lower = lowerBound(box);
        if (!ray && lower > radius2 && (!sharp[node] || lower > corner2)) continue;
        if (node < view.count - 1) {
            const int l = view.left[node], r = view.right[node];
            const bool leftFirst = lowerBound(view.boxes[l]) < lowerBound(view.boxes[r]);
            stack[top++] = leftFirst ? r : l;
            stack[top++] = leftFirst ? l : r;
            continue;
        }
        const int index = node - view.count + 1;
        const auto& s = view.segments[index];
        if (ray && crossesRay(s, p)) inside = !inside;
        if (lower <= radius2) {
            const auto q = closestPoint(s, p);
            const double distance = length(p - q);
            if (distance < best || (distance == best && index > sample.segment)) {
                best = distance;
                radius2 = __dmul_ru(best, best);
                sample.closest = q;
                sample.segment = index;
            }
        }
        if (sharp[node]) {
            const double distance = length(p - s.a);
            if (distance < sample.cornerDistance || (distance == sample.cornerDistance && index < corner)) {
                sample.cornerDistance = distance;
                corner2 = __dmul_ru(distance, distance);
                corner = index;
            }
        }
    }
    const auto& s = view.segments[sample.segment];
    sample.inputSegment=s.inputId;
    // Interpolate from a canonical endpoint using the unrounded projection
    // parameter. A large translation can round the stored foot to a vertex.
    const bool flip = s.a.x > s.b.x || (s.a.x == s.b.x && s.a.y > s.b.y);
    const Vec2 a = flip ? s.b : s.a, b = flip ? s.a : s.b;
    const auto d = b - a;
    const double t = fmin(1., fmax(0., dot(p - a, unit(d)) / length(d)));
    const double k0 = features[flip ? s.next : sample.segment].curvature;
    const double k1 = features[flip ? sample.segment : s.next].curvature;
    sample.curvature = (1 - t) * k0 + t * k1;
    sample.normal = features[sample.segment].normal;
    sample.distance = inside ? -best : best;
    if (corner >= 0) {
        const auto& edge = view.segments[corner];
        sample.corner = edge.a;
        sample.cornerNormal1 = features[edge.previous].normal;
        sample.cornerNormal2 = features[corner].normal;
    }
    samples[id] = sample;
}
}

struct SurfaceData::QueryCache {
    std::mutex mutex;
    gpu::DeviceArray<Feature> features;
    gpu::DeviceArray<int> sharp;
    gpu::DeviceArray<unsigned> keys, ids;
    gpu::DeviceArray<Vec2> input;
    gpu::DeviceArray<GeometrySample> output;

    void prepare(SurfaceView view, const std::vector<Segment>& segments) {
        std::vector<Ring> rings;
        for (std::size_t i = 0; i < segments.size();) {
            const auto& first = segments[i];
            const auto origin = first.a;
            long double area = 0;
            do {
                const auto& s = segments[i++];
                const long double ax = static_cast<long double>(s.a.x) - origin.x;
                const long double ay = static_cast<long double>(s.a.y) - origin.y;
                const long double bx = static_cast<long double>(s.b.x) - origin.x;
                const long double by = static_cast<long double>(s.b.y) - origin.y;
                area += ax * by - ay * bx;
            } while (i < segments.size() && segments[i].ring == first.ring);
            rings.push_back({origin, area > 0 ? 1. : -1.});
        }
        gpu::DeviceArray<Ring> directions;
        directions.upload(rings);
        if (rings.size() > 1) {
            nesting<<<blocks(rings.size()), block>>>(view, directions.data(), rings.size());
            gpu::check(cudaGetLastError(), "classify 2D ring nesting");
        }
        gpu::DeviceArray<int> parents(2 * segments.size() - 1);
        gpu::DeviceArray<Feature> prepared(segments.size());
        sharp.resizeDiscard(parents.size());
        sharp.fillBytes(0);
        prepareFeatures<<<blocks(segments.size()), block>>>(view, directions.data(), prepared.data(), parents.data());
        markCorners<<<blocks(segments.size()), block>>>(view, prepared.data(), parents.data(), sharp.data());
        gpu::check(cudaGetLastError(), "prepare 2D geometry queries");
        features.swap(prepared);
    }
};

SurfaceData::SurfaceData(const Geometry& geometry)
    : queries_(std::make_shared<QueryCache>()), host_(validateGeometry(geometry)) {
    const auto n = host_.size();
    Box box = bounds(host_[0]);
    for (auto s : host_) {
        const auto b = bounds(s);
        box.lo.x = std::min(box.lo.x, b.lo.x); box.lo.y = std::min(box.lo.y, b.lo.y);
        box.hi.x = std::max(box.hi.x, b.hi.x); box.hi.y = std::max(box.hi.y, b.hi.y);
    }
    if (!std::isfinite(box.hi.x - box.lo.x) || !std::isfinite(box.hi.y - box.lo.y)) {
        throw std::invalid_argument("2D geometry extent overflow");
    }
    gpu::DeviceArray<Segment> input;
    input.upload(host_);
    gpu::DeviceArray<std::uint64_t> keys(n);
    gpu::DeviceArray<std::uint32_t> ids(n);
    computeKeys<<<blocks(n), block>>>(input.data(), n, box, keys.data(), ids.data());
    gpu::check(cudaGetLastError(), "2D Morton keys");
    thrust::stable_sort_by_key(thrust::device, keys.data(), keys.data() + n, ids.data());
    segments_.resizeDiscard(n);
    segments_.fillBytes(0);
    gather<<<blocks(n), block>>>(input.data(), ids.data(), n, segments_.data());
    gpu::DeviceArray<std::uint32_t> inverse(n);
    invertOrder<<<blocks(n), block>>>(ids.data(), n, inverse.data());
    remapNeighbors<<<blocks(n), block>>>(segments_.data(), n, inverse.data());
    boxes_.resizeDiscard(2 * n - 1);
    left_.resizeDiscard(n - 1); right_.resizeDiscard(n - 1);
    gpu::DeviceArray<int> parent(2 * n - 1), arrivals(n - 1);
    parent.fillBytes(0xff); arrivals.fillBytes(0);
    buildInternalNodes<<<blocks(n - 1), block>>>(keys.data(), n, left_.data(), right_.data(), parent.data());
    refit<<<blocks(n), block>>>(view(), parent.data(), arrivals.data());
    gpu::check(cudaGetLastError(), "2D BVH build");
    gpu::check(cudaDeviceSynchronize(), "2D BVH completion");
}
SurfaceView SurfaceData::view() const noexcept {
    return {segments_.data(), boxes_.data(), left_.data(), right_.data(), static_cast<int>(segments_.size())};
}
std::vector<double> SurfaceData::signedDistances(const std::vector<Vec2>& points) const {
    if (points.empty()) return {};
    if (points.size() > std::numeric_limits<unsigned>::max()) throw std::length_error("Too many query points");
    for (auto p : points) if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        throw std::invalid_argument("Nonfinite query point");
    }
    gpu::DeviceArray<Vec2> input;
    input.upload(points);
    gpu::DeviceArray<double> values(points.size());
    distances<<<blocks(points.size()), block>>>(view(), input.data(), points.size(), values.data());
    gpu::check(cudaGetLastError(), "2D signed distances");
    return values.download();
}

std::vector<GeometrySample> SurfaceData::queryGeometry(const std::vector<Vec2>& points) const {
    if (points.empty()) return {};
    for (const auto p : points) if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite query point");
    if (!queries_) throw std::logic_error("No 2D surface for geometry queries");
    auto& cache = *queries_;
    std::lock_guard lock(cache.mutex); // Shared scratch for this immutable surface.
    if (cache.features.empty()) cache.prepare(view(), host_);
    // Bound retained scratch even for domain-sized batches.
    constexpr std::size_t batch = 65536;
    std::vector<GeometrySample> result;
    for (std::size_t start = 0; start < points.size(); start += batch) {
        const auto n = std::min(batch, points.size() - start);
        cache.input.upload(points.data() + start, n);
        if (n > cache.output.size()) {
            cache.output.resizeDiscard(n);
            cache.output.fillBytes(0); // Also initialize GeometrySample alignment padding.
        }
        const unsigned* order = nullptr;
        // Group spatially nearby queries in a warp only for large
        // batches. Each thread writes to the original input index.
        if (n >= 4096 && host_.size() >= 128) {
            cache.keys.resizeDiscard(n);
            cache.ids.resizeDiscard(n);
            queryOrder<<<blocks(n), block>>>(cache.input.data(), n, view().boxes, cache.keys.data(), cache.ids.data());
            gpu::check(cudaGetLastError(), "order 2D geometry probes");
            thrust::sort_by_key(thrust::device, cache.keys.data(), cache.keys.data() + n, cache.ids.data());
            order = cache.ids.data();
        }
        geometryQueries<<<blocks(n), block>>>(view(), cache.input.data(), n, order, cache.features.data(),
                                             cache.sharp.data(), cache.output.data());
        gpu::check(cudaGetLastError(), "2D geometry queries");
        // Initialize host output while the first batch is on the GPU.
        if (!start) result.resize(points.size());
        gpu::check(cudaMemcpy(result.data() + start, cache.output.data(), n * sizeof(GeometrySample),
                               cudaMemcpyDeviceToHost), "read 2D geometry samples");
    }
    return result;
}
} // namespace mesh2d
