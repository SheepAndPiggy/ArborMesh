#include "SizeField.hpp"
#include "MovingContacts.cuh"
#include "SurfaceCurvature.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace feature {
namespace {
constexpr int threads = 128;

__global__ void translateNeighbors(FaceAdjacency* faces, int offset, int count) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) for (auto& j:faces[offset+i].neighbor) if (j>=0) j+=offset;
}

__global__ void initLeaves(int n, double hMax, double* gap, int* parent, const int* left,
                           const int* right) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    gap[i] = hMax;
    if (!parent) return;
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
        motion::Limits{hMin,hMax,layers,gap}.apply(i,ball.contact,ball.contactDistance);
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
    : SizeField(surface.view(),hMin,hMax,options,surface.sortedTriangleIds().data()) {}

SizeField::SizeField(surface::LbvhView surface, double hMin, double hMax,
                     const SizeFieldOptions& options, const unsigned* inputIds)
    : SizeField(surface,hMin,hMax,options,inputIds,nullptr) {}

SizeField motion::ContactUpdate::build(const surface::SurfaceData& wall,double minimum,double maximum,
                                       const SizeFieldOptions& options) {
    if (!options.stableContacts) throw std::invalid_argument("cached contacts require stable input order");
    return SizeField(wall.view(),minimum,maximum,options,wall.sortedTriangleIds().data(),this);
}

SizeField::SizeField(surface::LbvhView surface,double hMin,double hMax,
                     const SizeFieldOptions& options,const unsigned* inputIds,motion::ContactUpdate* update)
    : bvh_(surface), hMin_(hMin), hMax_(hMax), gradient_(options.gradation - 1.),
      tieOrder_(options.stableContacts ? inputIds : nullptr) {
    if (options.stableContacts && !tieOrder_)
        throw std::invalid_argument("stable contacts require input triangle indices");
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
    gpu::DeviceArray<int> parent(2*n-1), arrivals(n - 1);
    arrivals.fillBytes(0);
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    initLeaves<<<blocks, threads>>>(bvh_.triangleCount, hMax, gapH_.data(), parent.data(), bvh_.left,
                                    bvh_.right);
    gpu::check(cudaGetLastError(), "initialize size-field tree");
    // A short chord can belong to an arbitrarily large tangent ball. A
    // radius cap derived from hMax would discard valid gap constraints.
    if (update) update->compute(bvh_,adjacency.data(),options.sharpAngleDegrees,tieOrder_,parent.data(),
                                balls_.data());
    else computeMedialAxis(bvh_, std::numeric_limits<double>::infinity(), balls_.data(),
                           adjacency.data(), options.sharpAngleDegrees, tieOrder_);
    applyMedialContacts<<<blocks, threads>>>(balls_.data(), bvh_.triangleCount, hMin, hMax,
                                             options.layersPerGap, gapH_.data());
    gpu::check(cudaGetLastError(), "apply medial contacts");
    refitSizes<<<blocks, threads>>>(bvh_.triangleCount, parent.data(), bvh_.left, bvh_.right,
                                    curvatureH_.data(), gapH_.data(), arrivals.data(), nodeMin_.data());
    gpu::check(cudaGetLastError(), "refit size-field minima");
    if (update) gpu::check(cudaMemcpy(&update->restricted,update->next.data()+2*n,sizeof(unsigned),
                                      cudaMemcpyDeviceToHost),"read updated contact count");
    else gpu::check(cudaDeviceSynchronize(), "build GPU feature size field");
}

SizeFieldView SizeField::view() const noexcept {
    return {bvh_, curvatureH_.data(), gapH_.data(), nodeMin_.data(), hMin_, hMax_, gradient_,tieOrder_};
}

motion::Field::Field(surface::LbvhView reference, const std::vector<unsigned>& counts,
                     const unsigned* owners, const unsigned* sorted, double hMin, double hMax,
                     const SizeFieldOptions& settings, bool deforming)
    : options(settings), minimum(hMin), maximum(hMax), tieOrder(settings.stableContacts ? sorted : nullptr) {
    if (!(minimum>0 && maximum>=minimum && std::isfinite(maximum)) ||
        !(options.gradation>1 && std::isfinite(options.gradation)) ||
        !(options.layersPerGap>0 && std::isfinite(options.layersPerGap)) ||
        (settings.stableContacts && !tieOrder) || (!deforming && (!sorted || !owners)))
        throw std::invalid_argument("invalid motion field parameters");
    const unsigned n=reference.triangleCount;
    curvature.resizeDiscard(3ull*n);
    adjacency.resizeDiscard(n);
    unsigned first=0;
    for (unsigned size:counts) {
        if (!size || size>n-first) throw std::invalid_argument("invalid sizing body range");
        segments.push_back({first,first+size});
        first+=size;
    }
    if (first!=n) throw std::invalid_argument("missing sizing body range");
    if (!deforming) {
        refresh(reference,{});
        intrinsic.resizeDiscard(2ull*n);
    } else if (segments.size()<=16) held.resize(segments.size());
    bodies.upload(segments);
    prepare(reference,bodies.data(),bodies.size(),owners,sorted,intrinsic.data());
    witness.resizeDiscard(2ull*n);
    witness.fillBytes(0xff);
    gap.resizeDiscard(n);
    minima.resizeDiscard(2ull*n-1);
    counters.resizeDiscard(3);
}

void motion::Field::refresh(surface::LbvhView wall, std::span<const unsigned> changed) {
    gpu::DeviceArray<unsigned char> edges;
    // Weld within each body, including when reference copies coincide.
    for (std::size_t i=0;i<segments.size();++i) {
        if (!changed.empty() && !changed[i]) continue;
        const auto first=segments[i].begin, size=segments[i].end-first;
        auto part=wall;
        part.triangles+=first;
        part.triangleCount=size;
        edges.resizeDiscard(size);
        computeCurvature(part,options.sharpAngleDegrees,options.pointsPerCircle,minimum,maximum,
            curvature.data()+3ull*first,edges.data(),adjacency.data()+first);
        if (first) {
            translateNeighbors<<<(size+threads-1)/threads,threads>>>(adjacency.data(),first,size);
            gpu::check(cudaGetLastError(),"translate body adjacency");
        }
    }
}

SizeFieldView motion::Field::advance(surface::LbvhView posed, const int* parents, int* arrivals,
                                     std::span<const unsigned> changed, RigidAxes axes) {
    const unsigned n=posed.triangleCount, blocks=(n+threads-1)/threads;
    if (!changed.empty()) refresh(posed,changed);
    counters.fillBytes(0);
    // Clear both ends of every constraint each frame: a separating pair
    // must be able to release a smaller target on either witness.
    initLeaves<<<blocks,threads>>>(n,maximum,gap.data(),nullptr,nullptr,nullptr);
    gpu::check(cudaGetLastError(),"initialize dynamic size bounds");
    updateContacts(posed,changed,axes);
    // The geometry refit is complete on this stream. Reuse its hierarchy
    // and arrival counters rather than allocating a second copy.
    if (n>1) gpu::check(cudaMemset(arrivals,0,(n-1)*sizeof(int)),"reset moving size counters");
    refitSizes<<<blocks,threads>>>(n,parents,posed.left,posed.right,curvature.data(),gap.data(),
                                   arrivals,minima.data());
    gpu::check(cudaGetLastError(),"refit dynamic sizing");
    return {posed,curvature.data(),gap.data(),minima.data(),minimum,maximum,options.gradation-1,tieOrder};
}
} // namespace feature
