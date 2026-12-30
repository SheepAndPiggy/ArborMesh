#include "SurfaceData.hpp"
#include "Refit.cuh"
#include "WorkerScratch.cuh"

#include "Morton.hpp"

#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace surface {
namespace {

constexpr unsigned kBlockSize = 256;

unsigned blocksFor(std::size_t count) {
    return static_cast<unsigned>((count + kBlockSize - 1) / kBlockSize);
}

void checkLaunch(const char* kernel) {
    gpu::check(cudaGetLastError(), kernel);
}

struct TriangleBounds {
    __host__ __device__ BoxD operator()(const TriangleD& tri) const {
        BoxD box;
        for (int a = 0; a < 3; ++a) {
            box.lo[a] = fmin(tri.v[0][a], fmin(tri.v[1][a], tri.v[2][a]));
            box.hi[a] = fmax(tri.v[0][a], fmax(tri.v[1][a], tri.v[2][a]));
        }
        return box;
    }
};

struct BoxUnion {
    __host__ __device__ BoxD operator()(const BoxD& a, const BoxD& b) const {
        BoxD box;
        for (int k = 0; k < 3; ++k) {
            box.lo[k] = fmin(a.lo[k], b.lo[k]);
            box.hi[k] = fmax(a.hi[k], b.hi[k]);
        }
        return box;
    }
};

template <typename Primitive>
__global__ void computeMortonKeys(
    const Primitive* triangles,
    std::uint32_t count,
    BoxD scene,
    std::uint64_t* keys,
    std::uint32_t* ids
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const Primitive& tri = triangles[i];
    constexpr double kCells = static_cast<double>(1u << morton::kBitsPerAxis);
    std::uint32_t q[3];
    for (int a = 0; a < 3; ++a) {
        double centroid;
        if constexpr (std::is_same_v<Primitive, BoxD>) {
            centroid = 0.5 * (tri.lo[a] + tri.hi[a]);
        } else {
            centroid = (tri.v[0][a] + tri.v[1][a] + tri.v[2][a]) / 3.0;
        }
        const double extent = scene.hi[a] - scene.lo[a];
        double t = extent > 0.0 ? (centroid - scene.lo[a]) / extent : 0.5;
        t = fmin(fmax(t, 0.0), 1.0);
        q[a] = static_cast<std::uint32_t>(
            fmin(t * kCells, kCells - 1.0)
        );
    }
    keys[i] = morton::encode(q[0], q[1], q[2]);
    ids[i] = i;
}

// Identical reference geometries otherwise interleave in Morton order.
// Once they move apart almost every node would span both objects.
__global__ void prependGroup(std::uint64_t* keys, const unsigned* group, unsigned n, unsigned bits) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) keys[i] = (std::uint64_t(group[i]) << (64-bits)) | (keys[i] >> (bits-1));
}

void groupKeys(gpu::DeviceArray<std::uint64_t>& keys, const std::vector<unsigned>& groups) {
    if (groups.empty()) return;
    if (groups.size()!=keys.size()) throw std::invalid_argument("LBVH group count mismatch");
    const unsigned bits = std::bit_width(*std::max_element(groups.begin(),groups.end()));
    if (!bits) return;
    gpu::DeviceArray<unsigned> ids;
    ids.upload(groups);
    prependGroup<<<blocksFor(keys.size()),kBlockSize>>>(keys.data(),ids.data(),keys.size(),bits);
    checkLaunch("group moving Morton keys");
}

template <typename T>
__global__ void gatherByIds(
    const T* input,
    const std::uint32_t* ids,
    std::uint32_t count,
    T* output
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = input[ids[i]];
    }
}

// Length of the common prefix of keys i and j; equal keys are
// disambiguated by their indices (Karras 2012, section 4).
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

__global__ void computeLeafBoxes(
    const TriangleD* triangles,
    std::uint32_t count,
    BoxF* boxes
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        boxes[count - 1 + i] = toBoxF(TriangleBounds{}(triangles[i]));
    }
}

__device__ __forceinline__ BoxF loadBoxCoherent(const BoxF* box) {
    BoxF out;
    for (int a = 0; a < 3; ++a) {
        out.lo[a] = __ldcg(&box->lo[a]);
        out.hi[a] = __ldcg(&box->hi[a]);
    }
    return out;
}

// Bottom-up refit: the second child to arrive at a node merges both boxes.
__global__ void refitInternalBoxes(
    const std::int32_t* parent,
    const std::int32_t* left,
    const std::int32_t* right,
    std::int32_t* arrivals,
    std::uint32_t count,
    BoxF* boxes
) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    std::int32_t node = parent[count - 1 + i];
    while (node >= 0) {
        __threadfence();
        if (atomicAdd(&arrivals[node], 1) == 0) {
            return;
        }
        const BoxF a = loadBoxCoherent(&boxes[left[node]]);
        const BoxF b = loadBoxCoherent(&boxes[right[node]]);
        BoxF merged;
        for (int k = 0; k < 3; ++k) {
            merged.lo[k] = fminf(a.lo[k], b.lo[k]);
            merged.hi[k] = fmaxf(a.hi[k], b.hi[k]);
        }
        boxes[node] = merged;
        node = parent[node];
    }
}

__global__ void gatherBoxes(const BoxD* bounds, const std::uint32_t* ids, unsigned n, BoxF* boxes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) boxes[n - 1 + i] = toBoxF(bounds[ids[i]]);
}

void buildHierarchy(unsigned n, const gpu::DeviceArray<std::uint64_t>& keys,
                    const TriangleD* triangles, const BoxD* bounds, const std::uint32_t* ids,
                    gpu::DeviceArray<BoxF>& boxes_, gpu::DeviceArray<int>& left_,
                    gpu::DeviceArray<int>& right_) {
    // 3. Hierarchy (Karras 2012): internal nodes [0, n-1), leaves after.
    const std::size_t nodes = 2 * n - 1;
    boxes_.resizeDiscard(nodes);
    left_.resizeDiscard(n - 1);
    right_.resizeDiscard(n - 1);
    gpu::DeviceArray<std::int32_t> parent(nodes);
    parent.fillBytes(0xff);  // -1: the root has no parent.
    if (n > 1) {
        buildInternalNodes<<<blocksFor(n - 1), kBlockSize>>>(
            keys.data(),
            static_cast<int>(n),
            left_.data(),
            right_.data(),
            parent.data()
        );
        checkLaunch("buildInternalNodes");
    }

    // 4. Conservative float boxes, refitted bottom-up.
    if (triangles) {
        computeLeafBoxes<<<blocksFor(n), kBlockSize>>>(triangles, n, boxes_.data());
    } else {
        gatherBoxes<<<blocksFor(n), kBlockSize>>>(bounds, ids, n, boxes_.data());
    }
    checkLaunch("computeLeafBoxes");
    if (n > 1) {
        gpu::DeviceArray<std::int32_t> arrivals(n - 1);
        arrivals.fillBytes(0);
        refitInternalBoxes<<<blocksFor(n), kBlockSize>>>(
            parent.data(), left_.data(), right_.data(), arrivals.data(), n, boxes_.data()
        );
        checkLaunch("refitInternalBoxes");
    }
}

// Unit normal per triangle: normalized sum of the corner normals, or the
// winding normal when no usable corner normals are given.
std::vector<NormalD> toNormals(
    const std::vector<TriangleD>& triangles,
    const std::vector<mesh::Vec3d>& cornerNormals
) {
    if (!cornerNormals.empty() && cornerNormals.size() != 3 * triangles.size()) {
        throw std::invalid_argument("SurfaceData: expected three corner normals per triangle");
    }
    std::vector<NormalD> normals(triangles.size());
    for (std::size_t t = 0; t < triangles.size(); ++t) {
        double n[3] = {0.0, 0.0, 0.0};
        if (!cornerNormals.empty()) {
            for (int k = 0; k < 3; ++k) {
                const mesh::Vec3d& c = cornerNormals[3 * t + k];
                n[0] += c.x;
                n[1] += c.y;
                n[2] += c.z;
            }
        }
        double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(length > 0.0) || !std::isfinite(length)) {
            const double* a = triangles[t].v[0];
            const double* b = triangles[t].v[1];
            const double* c = triangles[t].v[2];
            const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const double v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            n[0] = u[1] * v[2] - u[2] * v[1];
            n[1] = u[2] * v[0] - u[0] * v[2];
            n[2] = u[0] * v[1] - u[1] * v[0];
            length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        }
        for (int k = 0; k < 3; ++k) {
            normals[t].v[k] = length > 0.0 ? n[k] / length : 0.0;
        }
    }
    return normals;
}

// Angle-weighted pseudonormals of every vertex and edge, gathered per
// triangle. Vertices are shared by index (the STL reader welds them); the
// face normals are the outward normals.
std::vector<PseudoNormalsD> toPseudoNormals(
    const mesh::Geometry& geometry,
    const std::vector<NormalD>& faceNormals
) {
    const std::size_t triangles = geometry.triangles.size();
    std::vector<double> vertex(3 * geometry.positions.size(), 0.0);
    std::unordered_map<std::uint64_t, std::array<double, 3>> edge;
    edge.reserve(3 * triangles);
    const auto edgeKey = [](mesh::VertexID a, mesh::VertexID b) {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | b;
    };
    for (std::size_t t = 0; t < triangles; ++t) {
        const mesh::Triangle& tri = geometry.triangles[t];
        const mesh::VertexID ids[3] = {tri.v0, tri.v1, tri.v2};
        const double* n = faceNormals[t].v;
        for (int k = 0; k < 3; ++k) {
            const mesh::Vec3d& p = geometry.positions[ids[k]];
            const mesh::Vec3d& q = geometry.positions[ids[(k + 1) % 3]];
            const mesh::Vec3d& r = geometry.positions[ids[(k + 2) % 3]];
            double u[3] = {q.x - p.x, q.y - p.y, q.z - p.z};
            double v[3] = {r.x - p.x, r.y - p.y, r.z - p.z};
            const double lu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            const double lv = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            double angle = 0.0;
            if (lu > 0.0 && lv > 0.0) {
                const double c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv);
                angle = std::acos(std::max(-1.0, std::min(1.0, c)));
            }
            for (int a = 0; a < 3; ++a) {
                vertex[3 * ids[k] + a] += angle * n[a];
            }
            std::array<double, 3>& e = edge[edgeKey(ids[k], ids[(k + 1) % 3])];
            for (int a = 0; a < 3; ++a) {
                e[a] += n[a];
            }
        }
    }
    std::vector<PseudoNormalsD> out(triangles);
    for (std::size_t t = 0; t < triangles; ++t) {
        const mesh::Triangle& tri = geometry.triangles[t];
        const mesh::VertexID ids[3] = {tri.v0, tri.v1, tri.v2};
        for (int k = 0; k < 3; ++k) {
            for (int a = 0; a < 3; ++a) {
                out[t].n[k][a] = vertex[3 * ids[k] + a];
            }
        }
        const std::array<double, 3>& ab = edge[edgeKey(ids[0], ids[1])];
        const std::array<double, 3>& ac = edge[edgeKey(ids[0], ids[2])];
        const std::array<double, 3>& bc = edge[edgeKey(ids[1], ids[2])];
        for (int a = 0; a < 3; ++a) {
            out[t].n[FeatureEdgeAB][a] = ab[a];
            out[t].n[FeatureEdgeAC][a] = ac[a];
            out[t].n[FeatureEdgeBC][a] = bc[a];
        }
    }
    return out;
}

std::vector<TriangleD> toTriangles(const mesh::Geometry& geometry) {
    const std::size_t vertexCount = geometry.positions.size();
    std::vector<TriangleD> triangles(geometry.triangles.size());
    for (std::size_t t = 0; t < geometry.triangles.size(); ++t) {
        const mesh::Triangle& source = geometry.triangles[t];
        const mesh::VertexID ids[3] = {source.v0, source.v1, source.v2};
        for (int k = 0; k < 3; ++k) {
            if (ids[k] >= vertexCount) {
                throw std::out_of_range(
                    "SurfaceData: triangle " + std::to_string(t) +
                    " references a missing vertex"
                );
            }
            const mesh::Vec3d& p = geometry.positions[ids[k]];
            triangles[t].v[k][0] = p.x;
            triangles[t].v[k][1] = p.y;
            triangles[t].v[k][2] = p.z;
        }
    }
    return triangles;
}

}  // namespace

void refitTriangles(LbvhView posed, const int* parents, int* arrivals, BoxF* boxes) {
    const auto n = posed.triangleCount;
    if (n<=0 || !posed.triangles || !boxes ||
        (n>1 && (!parents || !arrivals || !posed.left || !posed.right)))
        throw std::invalid_argument("invalid triangle hierarchy or refit storage");
    computeLeafBoxes<<<blocksFor(n), kBlockSize>>>(posed.triangles, n, boxes);
    checkLaunch("compute posed triangle boxes");
    if (n > 1) {
        gpu::check(cudaMemset(arrivals, 0, (n-1)*sizeof(int)), "reset refit arrivals");
        refitInternalBoxes<<<blocksFor(n), kBlockSize>>>(
            parents, posed.left, posed.right, arrivals, n, boxes);
        checkLaunch("refit posed hierarchy");
    }
}

void refitBoxes(const BoxTree& tree, const BoxD* bounds, const int* parents, int* arrivals, BoxF* boxes) {
    const auto bvh = tree.view();
    const auto n = bvh.triangleCount;
    gatherBoxes<<<blocksFor(n), kBlockSize>>>(bounds, tree.sortedIds(), n, boxes);
    checkLaunch("gather moving volume boxes");
    if (n > 1) {
        gpu::check(cudaMemset(arrivals, 0, (n-1)*sizeof(int)), "reset volume arrivals");
        refitInternalBoxes<<<blocksFor(n), kBlockSize>>>(parents,bvh.left,bvh.right,arrivals,n,boxes);
        checkLaunch("refit moving volume boxes");
    }
}

BoxTree::BoxTree(const std::vector<BoxD>& bounds, const std::vector<unsigned>& groups) {
    if (bounds.empty() || bounds.size() > std::numeric_limits<int>::max() / 2) {
        throw std::invalid_argument("BoxTree: invalid number of volume cells");
    }
    BoxD scene = bounds.front();
    for (const auto& box : bounds) scene = BoxUnion{}(scene, box);
    const auto n = static_cast<unsigned>(bounds.size());
    gpu::DeviceArray<BoxD> input;
    input.upload(bounds);
    gpu::DeviceArray<std::uint64_t> keys(n);
    ids_.resizeDiscard(n);
    computeMortonKeys<<<blocksFor(n), kBlockSize>>>(input.data(), n, scene, keys.data(), ids_.data());
    checkLaunch("volume Morton keys");
    groupKeys(keys,groups);
    thrust::sort_by_key(thrust::device, keys.data(), keys.data() + n, ids_.data());
    buildHierarchy(n, keys, nullptr, input.data(), ids_.data(), boxes_, left_, right_);
}

SurfaceData::SurfaceData(const mesh::Geometry& geometry) {
    build(geometry);
}

SurfaceData::SurfaceData(const mesh::MeshIR& mesh) {
    build(mesh.geometry, mesh.attributes.corner_normals);
}

void SurfaceData::build(
    const mesh::Geometry& geometry,
    const std::vector<mesh::Vec3d>& cornerNormals,
    bool computeNormals,
    const std::vector<unsigned>& groups
) {
    const std::vector<TriangleD> hostTriangles = toTriangles(geometry);
    if (hostTriangles.size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() / 2)) {
        throw std::length_error("SurfaceData: too many triangles for the LBVH");
    }

    triangleCount_ = hostTriangles.size();
    bounds_ = BoxD{};
    sortedIds_.resizeDiscard(0);
    triangles_.resizeDiscard(0);
    normals_.resizeDiscard(0);
    pseudoNormals_.resizeDiscard(0);
    boxes_.resizeDiscard(0);
    left_.resizeDiscard(0);
    right_.resizeDiscard(0);
    if (triangleCount_ == 0) {
        return;
    }

    const auto n = static_cast<std::uint32_t>(triangleCount_);
    gpu::DeviceArray<TriangleD> unsorted;
    unsorted.upload(hostTriangles);

    // 1. Scene bounds (parallel reduction).
    BoxD empty;
    for (int a = 0; a < 3; ++a) {
        empty.lo[a] = std::numeric_limits<double>::infinity();
        empty.hi[a] = -std::numeric_limits<double>::infinity();
    }
    bounds_ = gpu::detail::withScratch([&](auto exec) {
        return thrust::transform_reduce(exec,unsorted.data(),unsorted.data()+n,TriangleBounds{},empty,BoxUnion{});
    });

    // 2. Morton keys of triangle centroids, sorted with their ids.
    gpu::DeviceArray<std::uint64_t> keys(n);
    sortedIds_.resizeDiscard(n);
    computeMortonKeys<<<blocksFor(n), kBlockSize>>>(
        unsorted.data(), n, bounds_, keys.data(), sortedIds_.data()
    );
    checkLaunch("computeMortonKeys");
    groupKeys(keys,groups);
    gpu::detail::withScratch([&](auto exec) {
        thrust::sort_by_key(exec,keys.data(),keys.data()+n,sortedIds_.data());
    });

    triangles_.resizeDiscard(n);
    gatherByIds<<<blocksFor(n), kBlockSize>>>(
        unsorted.data(), sortedIds_.data(), n, triangles_.data()
    );
    checkLaunch("gather triangles");
    if (computeNormals) {
        const auto hostNormals = toNormals(hostTriangles, cornerNormals);
        const auto hostPseudo = toPseudoNormals(geometry, hostNormals);
        gpu::DeviceArray<NormalD> unsortedNormals;
        unsortedNormals.upload(hostNormals);
        normals_.resizeDiscard(n);
        gatherByIds<<<blocksFor(n), kBlockSize>>>(
            unsortedNormals.data(), sortedIds_.data(), n, normals_.data()
        );
        checkLaunch("gather normals");
        gpu::DeviceArray<PseudoNormalsD> unsortedPseudo;
        unsortedPseudo.upload(hostPseudo);
        pseudoNormals_.resizeDiscard(n);
        gatherByIds<<<blocksFor(n), kBlockSize>>>(
            unsortedPseudo.data(), sortedIds_.data(), n, pseudoNormals_.data()
        );
        checkLaunch("gather pseudonormals");
        gpu::check(cudaDeviceSynchronize(), "gather normals");
    }

    buildHierarchy(n, keys, triangles_.data(), nullptr, nullptr, boxes_, left_, right_);
    gpu::check(cudaDeviceSynchronize(), "SurfaceData::build");
}

LbvhView SurfaceData::view() const noexcept {
    LbvhView result;
    result.boxes = boxes_.data();
    result.left = left_.data();
    result.right = right_.data();
    result.triangles = triangles_.data();
    result.normals = normals_.empty() ? nullptr : normals_.data();
    result.pseudoNormals = pseudoNormals_.empty() ? nullptr : pseudoNormals_.data();
    result.triangleCount = static_cast<std::int32_t>(triangleCount_);
    return result;
}

}  // namespace surface
