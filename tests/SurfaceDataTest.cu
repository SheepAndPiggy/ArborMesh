#include "SurfaceData.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

__global__ void queryBvh(
    surface::LbvhView bvh,
    const surface::BoxD* boxes,
    int count,
    std::uint8_t* hits,
    int root = 0
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        hits[i] = surface::boxIntersectsSurface(bvh, boxes[i], root) ? 1 : 0;
    }
}

__global__ void queryBruteForce(
    surface::LbvhView bvh,
    const surface::BoxD* boxes,
    int count,
    std::uint8_t* hits
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    std::uint8_t hit = 0;
    for (int t = 0; t < bvh.triangleCount && hit == 0; ++t) {
        hit = surface::triangleIntersectsBox(bvh.triangles[t], boxes[i]) ? 1 : 0;
    }
    hits[i] = hit;
}

mesh::Geometry randomSoup(std::size_t triangles, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> center(-1.0, 1.0);
    std::uniform_real_distribution<double> offset(-0.05, 0.05);
    mesh::Geometry geometry;
    for (std::size_t t = 0; t < triangles; ++t) {
        const double cx = center(rng);
        const double cy = center(rng);
        const double cz = center(rng);
        const auto base = static_cast<mesh::VertexID>(geometry.positions.size());
        for (int k = 0; k < 3; ++k) {
            geometry.positions.push_back({cx + offset(rng), cy + offset(rng), cz + offset(rng)});
        }
        geometry.triangles.push_back({base, base + 1, base + 2});
    }
    return geometry;
}

// Every leaf must be reachable exactly once and every child box must lie
// inside its parent box.
void checkTopology(const surface::SurfaceData& data) {
    const surface::LbvhView v = data.view();
    const int n = v.triangleCount;
    std::vector<surface::BoxF> boxes(data.nodeCount());
    std::vector<std::int32_t> left(n > 1 ? n - 1 : 0);
    std::vector<std::int32_t> right(left.size());
    gpu::check(cudaMemcpy(boxes.data(), v.boxes, boxes.size() * sizeof(surface::BoxF), cudaMemcpyDeviceToHost), "copy boxes");
    if (n > 1) {
        gpu::check(cudaMemcpy(left.data(), v.left, left.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "copy left");
        gpu::check(cudaMemcpy(right.data(), v.right, right.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "copy right");
    }

    std::vector<int> visits(data.nodeCount(), 0);
    std::vector<std::int32_t> stack{0};
    while (!stack.empty()) {
        const std::int32_t node = stack.back();
        stack.pop_back();
        check(node >= 0 && static_cast<std::size_t>(node) < visits.size(), "LBVH child index out of range");
        ++visits[node];
        if (node >= n - 1) {
            continue;
        }
        for (const std::int32_t child : {left[node], right[node]}) {
            for (int a = 0; a < 3; ++a) {
                check(boxes[child].lo[a] >= boxes[node].lo[a] && boxes[child].hi[a] <= boxes[node].hi[a],
                      "LBVH child box is not inside its parent");
            }
            stack.push_back(child);
        }
    }
    for (std::size_t i = 0; i < visits.size(); ++i) {
        check(visits[i] == 1, "LBVH node " + std::to_string(i) + " visited " + std::to_string(visits[i]) + " times");
    }
}

void checkQueries(const surface::SurfaceData& data, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> center(-1.2, 1.2);
    std::uniform_real_distribution<double> half(0.001, 0.2);
    const int count = 20000;
    std::vector<surface::BoxD> boxes(count);
    for (surface::BoxD& box : boxes) {
        for (int a = 0; a < 3; ++a) {
            const double c = center(rng);
            const double h = half(rng);
            box.lo[a] = c - h;
            box.hi[a] = c + h;
        }
    }
    gpu::DeviceArray<surface::BoxD> deviceBoxes;
    deviceBoxes.upload(boxes);
    gpu::DeviceArray<std::uint8_t> bvhHits(count);
    gpu::DeviceArray<std::uint8_t> bruteHits(count);
    const int blocks = (count + 127) / 128;
    queryBvh<<<blocks, 128>>>(data.view(), deviceBoxes.data(), count, bvhHits.data());
    queryBruteForce<<<blocks, 128>>>(data.view(), deviceBoxes.data(), count, bruteHits.data());
    gpu::check(cudaDeviceSynchronize(), "query kernels");

    const std::vector<std::uint8_t> a = bvhHits.download();
    const std::vector<std::uint8_t> b = bruteHits.download();
    int hits = 0;
    for (int i = 0; i < count; ++i) {
        check(a[i] == b[i], "LBVH query differs from brute force at box " + std::to_string(i));
        hits += a[i];
    }
    check(hits > 0 && hits < count, "query test is degenerate");
}

void testTriangleBoxPredicate() {
    const surface::TriangleD tri{{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}};
    // Box crossing the plane, box touching the edge, box separated by the
    // hypotenuse, box above the plane.
    check(surface::triangleIntersectsBox(tri, {{0.1, 0.1, -0.1}, {0.2, 0.2, 0.1}}), "crossing box missed");
    check(surface::triangleIntersectsBox(tri, {{1.0, -0.5, -0.5}, {2.0, 0.5, 0.5}}), "touching box missed");
    check(!surface::triangleIntersectsBox(tri, {{0.6, 0.6, -0.1}, {0.9, 0.9, 0.1}}), "box beyond hypotenuse reported");
    check(!surface::triangleIntersectsBox(tri, {{0.1, 0.1, 0.01}, {0.2, 0.2, 0.1}}), "box above plane reported");
}

void testClosedContact() {
    const auto verify=[](const surface::TriangleD& tri,const std::vector<surface::BoxD>& boxes,
                         const std::vector<std::uint8_t>& expected) {
        mesh::Geometry g;
        for (auto& v:tri.v) g.positions.push_back({v[0],v[1],v[2]});
        for (auto winding:{mesh::Triangle{0,1,2},mesh::Triangle{2,1,0}}) {
            g.triangles={winding};
            surface::SurfaceData surface(g);
            gpu::DeviceArray<surface::BoxD> d;
            d.upload(boxes);
            gpu::DeviceArray<std::uint8_t> hit(boxes.size());
            queryBvh<<<(boxes.size()+127)/128,128>>>(surface.view(),d.data(),boxes.size(),hit.data());
            gpu::check(cudaGetLastError(),"closed triangle contact");
            check(hit.download()==expected,"GPU contact or single-ulp gap");
        }
        for (unsigned i=0;i<boxes.size();++i)
            check(surface::triangleIntersectsBox(tri,boxes[i])==expected[i],"CPU closed contact");
    };
    std::vector<surface::BoxD> boxes;
    std::vector<std::uint8_t> expected;
    // This triangle is exactly x=.8+y+z, y,z>=-.8 and y+z<=0.
    // Intersect the allowed range of y+z directly, independently of SAT.
    for (int i=-16;i<16;++i) for (int j=-16;j<16;++j) for (int k=-16;k<16;++k) {
        const double x=i/16., y=j/16., z=k/16., h=1./16;
        boxes.push_back({{x,y,z},{x+h,y+h,z+h}});
        const double lo=std::max(-.8,y)+std::max(-.8,z), hi=std::min(0.,y+z+2*h);
        expected.push_back(y+h>=-.8 && z+h>=-.8 && lo<=hi && x<=.8+hi && x+h>=.8+lo);
    }
    verify({{{-.8,-.8,-.8},{.8,.8,-.8},{.8,-.8,.8}}},boxes,expected);
    const double next=std::nextafter(.5,1.);
    verify({{{0,0,0},{1,0,0},{0,1,0}}},
        {{{.5,.5,-1},{1,1,1}},{{next,.5,-1},{1,1,1}}},{1,0});
    verify({{{0,0,1},{1,0,0},{0,1,0}}},
        {{{.5,.25,.25},{1,1,1}},{{next,.25,.25},{1,1,1}}},{1,0});
    verify({{{0,0,0},{1,1,0},{0,1,0}}},
        {{{0,0,0},{0,0,0}},{{std::nextafter(0.,1.),0,0},{.5,0,0}}},{1,0});
}

// Deliberately deeper than a generated Morton tree. All boxes overlap,
// so the right spine exhausts the traversal stack even for a miss.
void testDeepSubtree() {
    constexpr int n = surface::kLbvhStackSize + 12, base = n - 1;
    std::vector<int> left(base), right(base);
    for (int i = 0; i < base; ++i) {
        left[i] = base + i;
        right[i] = i + 1 == base ? base + i + 1 : i + 1;
    }
    gpu::DeviceArray<int> l, r;
    l.upload(left);
    r.upload(right);
    gpu::DeviceArray<surface::BoxF> boxes;
    boxes.upload(std::vector<surface::BoxF>(2*n-1, {{0,0,0},{1,1,1}}));
    std::vector<surface::TriangleD> triangles(n, {{{0,0,0},{1,0,0},{0,1,0}}});
    triangles.front() = {{{0,0,.25},{1,0,.25},{0,1,.25}}};
    triangles.back() = {{{0,0,.75},{1,0,.75},{0,1,.75}}};
    gpu::DeviceArray<surface::TriangleD> faces;
    faces.upload(triangles);
    const surface::LbvhView tree{boxes.data(),l.data(),r.data(),faces.data(),nullptr,nullptr,n};
    gpu::DeviceArray<surface::BoxD> points;
    points.upload({{{.25,.25,.25},{.25,.25,.25}},{{.25,.25,.75},{.25,.25,.75}},
                   {{.25,.25,.5},{.25,.25,.5}}});
    gpu::DeviceArray<std::uint8_t> hits(3);
    for (int root : {0, 1}) {
        queryBvh<<<1,32>>>(tree,points.data(),3,hits.data(),root);
        gpu::check(cudaGetLastError(),"deep subtree traversal");
        check(hits.download()==std::vector<std::uint8_t>{std::uint8_t(!root),1,0},
              "deep traversal missed a triangle or escaped the requested subtree");
    }
}

void testDegenerateSizes() {
    surface::SurfaceData none(mesh::Geometry{});
    check(none.empty() && none.nodeCount() == 0, "empty surface is wrong");

    surface::SurfaceData one(randomSoup(1, 7));
    check(one.nodeCount() == 1, "single triangle LBVH must be one leaf");
    checkTopology(one);

    // Identical triangles produce identical Morton keys.
    mesh::Geometry duplicate;
    duplicate.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    for (int i = 0; i < 64; ++i) {
        duplicate.triangles.push_back({0, 1, 2});
    }
    surface::SurfaceData same(duplicate);
    checkTopology(same);
}

}  // namespace

int main() {
    try {
        testTriangleBoxPredicate();
        testClosedContact();
        testDeepSubtree();
        testDegenerateSizes();
        for (const std::size_t size : {2u, 3u, 17u, 1000u, 50000u}) {
            surface::SurfaceData data(randomSoup(size, static_cast<unsigned>(size)));
            check(data.triangleCount() == size, "triangle count is wrong");
            checkTopology(data);
            checkQueries(data, static_cast<unsigned>(size) + 11u);
        }
    } catch (const std::exception& error) {
        std::cerr << "surface_data_test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "surface_data_test passed\n";
    return 0;
}
