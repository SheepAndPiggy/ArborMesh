#include "QuadTreeData.hpp"
#include "SurfaceQueries2D.cuh"
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <limits>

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
}
SurfaceData::SurfaceData(const Geometry& geometry) : host_(validateGeometry(geometry)) {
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
} // namespace mesh2d
