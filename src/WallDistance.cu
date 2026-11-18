#include "WallDistance.hpp"

#include "Morton.hpp"

#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace walldist {
namespace {

constexpr unsigned kBlockSize = 128;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

// Morton key of every point inside the bounding box of all points, so that
// consecutive threads query nearby points and walk similar LBVH paths.
__global__ void pointMortonKeys(
    const double* xyz,
    std::size_t count,
    surface::BoxD bounds,
    std::uint64_t* keys,
    std::uint32_t* order
) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    constexpr double kCells = static_cast<double>(1u << morton::kBitsPerAxis);
    std::uint32_t q[3];
    for (int a = 0; a < 3; ++a) {
        const double extent = bounds.hi[a] - bounds.lo[a];
        double t = extent > 0.0 ? (xyz[3 * i + a] - bounds.lo[a]) / extent : 0.5;
        t = fmin(fmax(t, 0.0), 1.0);
        q[a] = static_cast<std::uint32_t>(fmin(t * kCells, kCells - 1.0));
    }
    keys[i] = morton::encode(q[0], q[1], q[2]);
    order[i] = static_cast<std::uint32_t>(i);
}

__global__ void signedDistanceKernel(
    surface::LbvhView bvh,
    const double* xyz,
    const std::uint32_t* order,
    std::size_t count,
    double* distance
) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= count) {
        return;
    }
    const std::uint32_t i = order[k];
    const double p[3] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    const surface::NearestResult nearest = surface::nearestSurfacePoint(bvh, p);
    distance[i] = nearest.sign < 0 ? -nearest.distance : nearest.distance;
}

}  // namespace

std::vector<double> computeSignedDistance(
    const surface::SurfaceData& surface,
    const std::vector<double>& points,
    WallDistanceStats* stats
) {
    if (points.size() % 3 != 0) {
        throw std::invalid_argument("computeSignedDistance: points must be x, y, z triples");
    }
    if (surface.empty()) {
        throw std::invalid_argument("computeSignedDistance: the surface has no triangles");
    }
    const std::size_t n = points.size() / 3;
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("computeSignedDistance: too many points");
    }
    std::vector<double> result(n);
    if (n == 0) {
        return result;
    }

    surface::BoxD bounds;
    for (int a = 0; a < 3; ++a) {
        bounds.lo[a] = std::numeric_limits<double>::infinity();
        bounds.hi[a] = -std::numeric_limits<double>::infinity();
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (int a = 0; a < 3; ++a) {
            bounds.lo[a] = std::min(bounds.lo[a], points[3 * i + a]);
            bounds.hi[a] = std::max(bounds.hi[a], points[3 * i + a]);
        }
    }

    gpu::DeviceArray<double> xyz;
    xyz.upload(points);
    gpu::DeviceArray<std::uint64_t> keys(n);
    gpu::DeviceArray<std::uint32_t> order(n);
    pointMortonKeys<<<blocksFor(n), kBlockSize>>>(xyz.data(), n, bounds, keys.data(), order.data());
    gpu::check(cudaGetLastError(), "pointMortonKeys");
    thrust::sort_by_key(thrust::device, keys.data(), keys.data() + n, order.data());
    keys.reset();

    gpu::DeviceArray<double> distance(n);
    cudaEvent_t start;
    cudaEvent_t stop;
    gpu::check(cudaEventCreate(&start), "cudaEventCreate");
    gpu::check(cudaEventCreate(&stop), "cudaEventCreate");
    gpu::check(cudaEventRecord(start), "cudaEventRecord");
    signedDistanceKernel<<<blocksFor(n), kBlockSize>>>(
        surface.view(), xyz.data(), order.data(), n, distance.data()
    );
    gpu::check(cudaGetLastError(), "signedDistanceKernel");
    gpu::check(cudaEventRecord(stop), "cudaEventRecord");
    gpu::check(cudaEventSynchronize(stop), "signedDistanceKernel");
    float milliseconds = 0.0f;
    gpu::check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    result = distance.download();
    if (stats != nullptr) {
        *stats = WallDistanceStats{};
        stats->pointCount = n;
        stats->seconds = milliseconds / 1000.0;
        stats->minDistance = std::numeric_limits<double>::infinity();
        stats->maxDistance = -std::numeric_limits<double>::infinity();
        for (const double d : result) {
            stats->negativeCount += d < 0.0 ? 1 : 0;
            stats->minDistance = std::min(stats->minDistance, d);
            stats->maxDistance = std::max(stats->maxDistance, d);
        }
    }
    return result;
}

WallDistanceStats computeCornerWallDistance(
    const surface::SurfaceData& surface,
    mesh::VolumeMesh& volume
) {
    WallDistanceStats stats;
    std::vector<double> distance = computeSignedDistance(surface, volume.data().points, &stats);
    volume.setPointDistance(std::move(distance));
    return stats;
}

}  // namespace walldist
