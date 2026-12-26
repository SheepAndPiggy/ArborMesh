#include "SizeField.hpp"
#include "SurfaceCurvature.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace feature {
namespace {
constexpr int threads = 128;

__global__ void initLeaves(int n, double hMax, double* gap, int* parent, const int* left,
                           const int* right) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    gap[i] = hMax;
    if (i == 0) {
        parent[0] = -1;
    }
    if (i < n - 1) {
        parent[left[i]] = i;
        parent[right[i]] = i;
    }
}

__global__ void applyMedialContacts(const MedialBall* balls, int n, double hMin, double hMax,
                                    double layers, double* gap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    for (int side = 0; side < 2; ++side) {
        const auto& ball = balls[2ull * i + side];
        if (ball.contact < 0 || ball.classification == medial::ContactClass::SmoothLocal) {
            continue;
        }
        const double h = fmax(hMin, fmin(hMax, ball.contactDistance / layers));
        // IEEE-754 positive doubles sort like unsigned integers. Contribute
        // on both contact faces, even if the witness is in a large face interior.
        const auto bits = static_cast<unsigned long long>(__double_as_longlong(h));
        atomicMin(reinterpret_cast<unsigned long long*>(gap + i), bits);
        atomicMin(reinterpret_cast<unsigned long long*>(gap + ball.contact), bits);
    }
}

__global__ void refitSizes(int n, const int* parent, const int* left, const int* right,
                           const double* corners, const double* gap, int* arrivals, double* minima) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    auto* h = corners + 3ull * i;
    int node = n - 1 + i;
    minima[node] = fmin(gap[i], fmin(h[0], fmin(h[1], h[2])));
    while ((node = parent[node]) >= 0) {
        __threadfence();
        if (atomicAdd(arrivals + node, 1) == 0) {
            return;
        }
        minima[node] = fmin(__ldcg(minima + left[node]), __ldcg(minima + right[node]));
    }
}
} // namespace

SizeField::SizeField(const surface::SurfaceData& surface, double hMin, double hMax,
                     const SizeFieldOptions& options)
    : SizeField(surface.view(),hMin,hMax,options) {}

SizeField::SizeField(surface::LbvhView surface, double hMin, double hMax,
                     const SizeFieldOptions& options)
    : bvh_(surface), hMin_(hMin), hMax_(hMax), gradient_(options.gradation - 1.) {
    if (surface.triangleCount <= 0 || !surface.triangles || !surface.boxes ||
        !(hMin > 0. && hMin <= hMax && std::isfinite(hMax)) ||
        !(options.gradation > 1. && std::isfinite(options.gradation)) ||
        !(options.sharpAngleDegrees >= 0. && options.sharpAngleDegrees <= 180.) ||
        !(options.layersPerGap > 0. && std::isfinite(options.layersPerGap)) ||
        !(options.pointsPerCircle > 0. && std::isfinite(options.pointsPerCircle))) {
        throw std::invalid_argument(
            "SizeField: invalid surface, physical size bounds or feature parameters");
    }
    const auto n = std::size_t(surface.triangleCount);
    balls_.resizeDiscard(2 * n);
    curvatureH_.resizeDiscard(3 * n);
    sharpEdges_.resizeDiscard(n);
    nodeMin_.resizeDiscard(2*n-1);
    gapH_.resizeDiscard(n);
    gpu::DeviceArray<FaceAdjacency> adjacency(n);
    computeCurvature(bvh_, options.sharpAngleDegrees, options.pointsPerCircle, hMin, hMax,
                     curvatureH_.data(), sharpEdges_.data(), adjacency.data());
    // A short chord can belong to an arbitrarily large tangent ball. A
    // radius cap derived from hMax would discard valid gap constraints.
    computeMedialAxis(bvh_, std::numeric_limits<double>::infinity(), balls_.data(),
                       adjacency.data(), options.sharpAngleDegrees);
    gpu::DeviceArray<int> parent(2*n-1), arrivals(n - 1);
    arrivals.fillBytes(0);
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    initLeaves<<<blocks, threads>>>(bvh_.triangleCount, hMax, gapH_.data(), parent.data(), bvh_.left,
                                    bvh_.right);
    gpu::check(cudaGetLastError(), "initialize size-field tree");
    applyMedialContacts<<<blocks, threads>>>(balls_.data(), bvh_.triangleCount, hMin, hMax,
                                             options.layersPerGap, gapH_.data());
    gpu::check(cudaGetLastError(), "apply medial contacts");
    refitSizes<<<blocks, threads>>>(bvh_.triangleCount, parent.data(), bvh_.left, bvh_.right,
                                    curvatureH_.data(), gapH_.data(), arrivals.data(), nodeMin_.data());
    gpu::check(cudaGetLastError(), "refit size-field minima");
    gpu::check(cudaDeviceSynchronize(), "build GPU feature size field");
}

SizeFieldView SizeField::view() const noexcept {
    return {bvh_, curvatureH_.data(), gapH_.data(), nodeMin_.data(), hMin_, hMax_, gradient_};
}
} // namespace feature
