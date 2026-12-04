#pragma once
#include "DeviceArray.hpp"
#include "Geometry2D.hpp"
#include "MedialContact.hpp"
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
struct MedialSample {
    Vec2 center, anchor, contact;
    double radius = 0, chord = 0;
    int anchorSegment = -1, contactSegment = -1, side = 0;
    medial::ContactClass classification = medial::ContactClass::Uncertain;
    double contactAngleDegrees = 0;
};
// Sample both sides of every segment using the size field's contact search.
std::vector<MedialSample> computeMedialSamples(const SurfaceData& surface,
                                              const SizeFieldOptions& options = {});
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
