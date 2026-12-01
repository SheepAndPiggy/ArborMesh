#pragma once
#include "DeviceArray.hpp"
#include "Geometry2D.hpp"
namespace mesh2d {
struct SurfaceView {
    const Segment* segments = nullptr;
    const Box* boxes = nullptr;
    const int* left = nullptr;
    const int* right = nullptr;
    int count = 0;
};
class SurfaceData {
public:
    explicit SurfaceData(const Geometry& geometry);
    SurfaceView view() const noexcept;
    const std::vector<Segment>& hostSegments() const noexcept { return host_; }
    std::vector<double> signedDistances(const std::vector<Vec2>& points) const;
private:
    std::vector<Segment> host_;
    gpu::DeviceArray<Segment> segments_;
    gpu::DeviceArray<Box> boxes_;
    gpu::DeviceArray<int> left_, right_;
};
struct SizeFieldOptions {
    double pointsPerCircle = 20;
    double layersPerGap = 4;
    double gradation = 1.1;
    double sharpAngleDegrees = 45;
};
struct SizeFieldView {
    SurfaceView surface;
    const Segment* sizedSegments = nullptr;
    const double* nodeMin = nullptr;
    double hMin = 0, hMax = 0, gradient = 0;
};
class SizeField {
public:
    // The surface owns the BVH and must outlive this field and its views.
    SizeField(const SurfaceData& surface, double hMin, double hMax,
              const SizeFieldOptions& options = {});
    SizeFieldView view() const noexcept { return view_; }
private:
    gpu::DeviceArray<Segment> segments_;
    gpu::DeviceArray<double> nodeMin_;
    SizeFieldView view_;
};
} // namespace mesh2d
