#include "SizeField.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
__global__ void queryAPlane(feature::SizeFieldView view, double* results) {
    const double p[3] = {0.3, 0.3, 0.4};
    results[0] = view.at(p);
    bool cut = false;
    results[1] = view.onSurfaceInBox({{0.2, 0.2, -0.1}, {0.4, 0.4, 0.1}}, cut);
    results[2] = cut;
    results[3] = view.onSurfaceInBox({{0.2, 0.2, 0.1}, {0.4, 0.4, 0.2}}, cut);
    results[4] = cut;
    const double q[3] = {0.31, 0.32, 0.42};
    results[5] = view.at(q);
    results[6] = view.requiresSplit(p, results[0] - 1e-8);
    results[7] = view.requiresSplit(p, results[0] + 1e-8);
    const surface::BoxD patch{{0.2, 0.2, -0.1}, {0.4, 0.4, 0.1}};
    results[8] = view.requiresSurfaceSplit(patch,cut,results[1]) || !cut;
    results[9] = view.requiresSurfaceSplit(patch,cut,results[1]+1.e-8) && cut;
    results[10] = view.requiresSurfaceSplit(patch,cut,.05) || !cut;
    results[11] = view.requiresSurfaceSplit({{0.2,0.2,.1},{.4,.4,.2}},cut,1.) || cut;
}
void near(double a, double b) {
    if (std::abs(a - b) > 1e-10 || !std::isfinite(a)) {
        throw std::runtime_error("size-field discrepancy: " + std::to_string(a) + " expected " +
                                 std::to_string(b));
    }
}

__global__ void queryThinFace(double* result) {
    // Orthogonal projection lies in the face interior. Forming barycentric
    // coordinates by subtracting squared edge dot products loses the width.
    const surface::TriangleD tri = {{{-1e9, 0, 0}, {1e9, 0, 0}, {0, 1, 0}}};
    const double h[3] = {1, 1, 1}, p[3] = {0, 0.4, 0.01};
    *result = feature::detail::triangleEnvelope(tri, h, 0.1, p, 0.5);
}

// (3,6,-5) is normal to both (1,2,3) and (2,-1,0). The projection
// has barycentric weights (3/8,1/8,1/2), including the collapsed limit.
__global__ void checkObliqueSliver(unsigned* errors) {
    const int i=threadIdx.x;
    const double v=i%52 ? ldexp(1.,-(i%52)) : 0.;
    const double w=(i/52-1)/128.;
    const surface::TriangleD tri={{{0.,0.,0.},{1.,2.,3.},{.5+2*v,1.-v,1.5}}};
    const double p[]={.375+v+3*w,.75-.5*v+6*w,1.125-5*w};
    const double h[]={.25,.25,.25};
    const double exact=.01+.5*fabs(w)*sqrt(70.);
    const double sampled=feature::detail::triangleEnvelope(tri,h,.01,p,.5);
    if (!(fabs(sampled-exact)<1.e-13) ||
        feature::detail::triangleCandidate(tri,h,.01,p,.5,sampled,true)<sampled ||
        feature::detail::triangleCandidate(tri,h,.01,p,.5,nextafter(sampled,CUDART_INF),false)!=sampled)
        atomicAdd(errors,1u);
}

__global__ void checkDecision(unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const double width=i%8==0 ? 1.e-10 : .07*(i%17+1);
    const surface::TriangleD tri={{{-.7,0,0},{.9,0,0},{-.37,width,.25*width}}};
    const double p[]={.07*(int(i%43)-20),.03*(int(i/43%41)-19),.02*(int(i/1763)-12)};
    const double h[]={.01,.04*(i%12+1),.02*(i%8+1)};
    const double gap=i%3==0 ? .002 : .3;
    const double g=.1*(i%20+1);
    const double exact=feature::detail::triangleEnvelope(tri,h,gap,p,g);
    const double thresholds[]={exact,nextafter(exact,CUDART_INF),nextafter(exact,0.),.05,.5,1.};
    for (double edge:thresholds) {
        const double candidate=feature::detail::triangleCandidate(tri,h,gap,p,g,edge,false);
        const double decision=feature::detail::triangleCandidate(tri,h,gap,p,g,edge,true);
        if (!isfinite(candidate) || fmin(candidate,edge)!=fmin(exact,edge) ||
            (decision<edge)!=(exact<edge))
            atomicAdd(errors,1u);
    }
}

// Compare the fast threshold traversal with the double-precision field,
// including the two representable values adjacent to the answer.
__global__ void checkHierarchy(feature::SizeFieldView view, double origin, double scale,
                               unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const double p[]={origin+scale*(.041*(int(i%61)-31)),
                      -origin+scale*(.037*(int(i/61%59)-28)),
                      origin+scale*(.053*(int(i/3599)-6))};
    double h=view.hMax;
    for (int t=0;t<view.bvh.triangleCount;++t)
        h=fmin(h,feature::detail::triangleEnvelope(view.bvh.triangles[t],view.curvatureH+3*t,
                                                  view.gapH[t],p,view.gradient));
    h=fmax(h,view.hMin);
    if (!isfinite(h) || view.at(p)!=h || view.requiresSplit(p,h) ||
        view.requiresSplit(p,nextafter(h,0.)) || !view.requiresSplit(p,nextafter(h,CUDART_INF)))
        atomicAdd(errors,1u);
}

void testHierarchyDecisions() {
    gpu::DeviceArray<unsigned> errors(1);
    errors.fillBytes(0);
    for (const auto& [origin,scale]:{std::pair{0.,1.},std::pair{1.e9,1.},
                                    std::pair{-17.,1.e-6},std::pair{0.,1.e20}}) {
        mesh::Geometry g;
        for (const double z:{0.,.25}) {
            for (double x:{-1.,0.,1.}) for (double y:{-1.,1.})
                g.positions.push_back({origin+x*scale,-origin+y*scale,origin+z*scale});
        }
        for (unsigned k:{0u,2u,6u,8u}) {
            g.triangles.push_back({k,k+2,k+3});
            g.triangles.push_back({k,k+3,k+1});
        }
        surface::SurfaceData surface(g);
        feature::SizeField field(surface,.01*scale,scale);
        for (double gradient:{.01,.5,2.}) {
            auto view=field.view();
            view.gradient=gradient;
            checkHierarchy<<<256,256>>>(view,origin,scale,errors.data());
            gpu::check(cudaGetLastError(),"compare hierarchy thresholds");
        }
    }
    if (errors.download().front()) throw std::runtime_error("threshold traversal disagrees with sampled size");
}

// A tiny patch faces the interior of a much larger triangle. Its witness
// is far from all three vertices and the large face's own centroid.
void testMedialSizeAtBothContacts() {
    mesh::Geometry geom;
    geom.positions = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {-2, -2, 0.4}, {20, -2, 0.4}, {-2, 20, 0.4}};
    geom.triangles = {{0, 1, 2}, {3, 4, 5}};
    surface::SurfaceData surface(geom);
    feature::SizeField field(surface, 0.01, 1.0);
    double gaps[2];
    gpu::check(cudaMemcpy(gaps, field.view().gapH, sizeof(gaps), cudaMemcpyDeviceToHost),
               "read contact size constraints");
    near(gaps[0], 0.1);
    near(gaps[1], 0.1);
}

void testOffNormalContactSize() {
    for (double height : {0.5, 0.05}) {
        mesh::Geometry geom;
        geom.positions = {{-2, -1, 0}, {2, -1, 0}, {0, 2, 0},
                          {1, -100, height}, {1, 100, height}, {100, 0, height - 0.25}};
        geom.triangles = {{0, 1, 2}, {3, 4, 5}};
        surface::SurfaceData surface(geom);
        feature::SizeField field(surface, 0.001, 0.4);
        const auto ids = surface.sortedTriangleIds().download();
        const auto balls = field.medialBalls().download();
        std::vector<double> gaps(2);
        gpu::check(cudaMemcpy(gaps.data(), field.view().gapH, 2 * sizeof(double),
                              cudaMemcpyDeviceToHost), "read off-normal contact sizes");
        const std::size_t anchor = ids[0] == 0 ? 0 : 1;
        if (balls[2 * anchor].contact < 0) {
            throw std::runtime_error("radius cap discarded a short contact chord");
        }
        near(gaps[anchor], std::hypot(1.0, height) / 4.0);
    }
}

void testSharedEdgeOwnership() {
    // The sphere from triangle 0 lands on the common diagonal. Triangle
    // 1 has the smaller input index, but triangle 2 sorts before it.
    mesh::Geometry geom;
    geom.positions={{-1,-1,0},{1,-1,0},{0,2,0},{-1,-1,.4},{1,-1,.4},{1,1,.4},{-1,1,.4}};
    geom.triangles={{0,1,2},{4,5,6},{3,4,6}};
    const surface::SurfaceData surface(geom);
    const auto ids=surface.sortedTriangleIds().download();
    for (const bool stable:{false,true}) {
        feature::SizeFieldOptions options;
        options.stableContacts=stable;
        const feature::SizeField field(surface,.01,1,options);
        const auto balls=field.medialBalls().download();
        for (unsigned i=0;i<ids.size();++i) if (!ids[i]) {
            const auto& ball=balls[2*i];
            if (ball.contact<0 || ids.at(ball.contact)!=(stable ? 1u : 2u))
                throw std::runtime_error("wrong shared-edge witness");
            near(ball.radius,.2);
            near(ball.contactDistance,.4);
        }
    }
    // A strictly closer face must still win regardless of input priority.
    geom.positions.push_back({-1,-1,.3999});
    geom.positions.push_back({1,-1,.3999});
    geom.positions.push_back({-1,1,.3999});
    geom.triangles[2]={7,8,9};
    const surface::SurfaceData closer(geom);
    feature::SizeFieldOptions options;
    options.stableContacts=true;
    const feature::SizeField field(closer,.01,1,options);
    const auto order=closer.sortedTriangleIds().download();
    const auto balls=field.medialBalls().download();
    for (unsigned i=0;i<order.size();++i) if (!order[i]) {
        const auto& ball=balls[2*i];
        if (ball.contact<0 || order.at(ball.contact)!=2)
            throw std::runtime_error("ordering changed the nearest contact");
    }
}
void testSmoothContactsDoNotContribute() {
    mesh::Geometry geom;
    constexpr double pi = 3.14159265358979323846;
    constexpr int panels = 240, rows = 12;
    double theta[panels + 1]{};
    for (int i = 0; i < panels; ++i) theta[i+1] = theta[i] + (i % 2 ? 1.8 : 0.2)*2*pi/panels;
    auto point = [&](int i, int row) {
        const double a = i == panels ? 0 : theta[i];
        return mesh::Vec3d{std::cos(a),std::sin(a),0.05*row};
    };
    auto append = [&](mesh::Vec3d a, mesh::Vec3d b, mesh::Vec3d c) {
        const auto first = static_cast<mesh::VertexID>(geom.positions.size());
        geom.positions.insert(geom.positions.end(), {a,b,c});
        geom.triangles.push_back({first,first+1,first+2});
    };
    for (int row = 0; row < rows; ++row) for (int i = 0; i < panels; ++i) {
        append(point(i,row),point(i+1,row),point(i+1,row+1));
        append(point(i,row),point(i+1,row+1),point(i,row+1));
    }
    surface::SurfaceData surface(geom);
    feature::SizeField field(surface,0.0001,0.5);
    const auto balls = field.medialBalls().download();
    std::vector<double> expected(geom.triangles.size(),0.5), raw = expected, actual = expected;
    gpu::check(cudaMemcpy(actual.data(),field.view().gapH,actual.size()*sizeof(double),
                          cudaMemcpyDeviceToHost), "read smooth contact sizes");
    int smooth = 0;
    for (std::size_t i = 0; i < balls.size(); ++i) {
        const auto& ball = balls[i];
        if (ball.contact < 0) continue;
        const double h = std::fmax(0.0001,std::fmin(0.5,ball.contactDistance/4));
        raw[i/2] = std::fmin(raw[i/2],h);
        raw[ball.contact] = std::fmin(raw[ball.contact],h);
        if (ball.classification == medial::ContactClass::SmoothLocal) { ++smooth; continue; }
        expected[i/2] = std::fmin(expected[i/2],h);
        expected[ball.contact] = std::fmin(expected[ball.contact],h);
    }
    int improved = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        near(actual[i],expected[i]);
        improved += actual[i] > raw[i]+1e-8;
    }
    if (smooth < 100 || improved < 100)
        throw std::runtime_error("smooth-cylinder filtering did not relax gap sizing");
}
} // namespace
int main() {
    try {
        gpu::DeviceArray<unsigned> errors(1);
        errors.fillBytes(0);
        checkObliqueSliver<<<1,3*52>>>(errors.data());
        gpu::check(cudaGetLastError(),"check oblique sliver distances");
        if (errors.download().front()) throw std::runtime_error("oblique sliver projection error");
        checkDecision<<<256,256>>>(errors.data());
        gpu::check(cudaGetLastError(),"compare triangle split decisions");
        if (errors.download().front()) throw std::runtime_error("triangle decision disagrees with envelope");
        testHierarchyDecisions();
        testSmoothContactsDoNotContribute();
        testMedialSizeAtBothContacts();
        testOffNormalContactSize();
        testSharedEdgeOwnership();
        mesh::Geometry geom;
        geom.positions = {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}};
        geom.triangles = {{0, 1, 2}};
        surface::SurfaceData surface(geom);
        feature::SizeFieldOptions options;
        options.gradation = 1.25;
        feature::SizeField field(surface, 0.01, 2.0, options);
        // A linear curvature-size patch h=0.1+0.1*x+0.1*y; isolate the
        // continuous triangle query from the surface-size estimator.
        gpu::DeviceArray<double> corners, gap, minima;
        corners.upload(std::vector<double>{0.1, 0.3, 0.3});
        gap.upload(std::vector<double>{2.0});
        minima.upload(std::vector<double>{0.1});
        auto view = field.view();
        view.curvatureH = corners.data();
        view.gapH = gap.data();
        view.nodeMin = minima.data();
        gpu::DeviceArray<double> out(12);
        queryAPlane<<<1, 1>>>(view, out.data());
        auto values = out.download();
        near(values[0], 0.16 + 0.4 * std::sqrt(0.25 * 0.25 - 0.02));
        near(values[1], 0.14);
        near(values[2], 1);
        near(values[3], 2);
        near(values[4], 0);
        if (std::abs(values[5] - values[0]) > field.view().gradient * 0.03 + 1e-12) {
            throw std::runtime_error("size gradient exceeds gradation-1");
        }
        near(values[6], 0);
        near(values[7], 1);
        near(values[8], 0);
        near(values[9], 1);
        near(values[10], 0);
        near(values[11], 0);
        queryThinFace<<<1, 1>>>(out.data());
        near(out.download()[0], 0.105);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
