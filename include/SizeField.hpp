#pragma once

#include "MedialAxis.hpp"

namespace feature {

namespace motion {struct ContactUpdate;}

struct SizeFieldOptions {
    double pointsPerCircle = 20.0;
    double layersPerGap = 4.0;
    double gradation = 1.1;
    double sharpAngleDegrees = 45.0;
    bool stableContacts = false; // break exact radius ties in input triangle order
};

// Raw sizing on a face is min(linear corner-curvature interpolant, gapH).
// at(p) extends these surface constraints by a Euclidean gradient bound.
struct SizeFieldView {
    surface::LbvhView bvh;
    const double* curvatureH;
    const double* gapH;
    const double* nodeMin;
    double hMin, hMax, gradient;
    const unsigned* tieOrder = nullptr; // sorted face -> input index, borrowed
#ifdef __CUDACC__
    __device__ double at(const double p[3]) const;
    __device__ bool requiresSplit(const double p[3], double edge) const;
    __device__ double onSurfaceInBox(const surface::BoxD& box, bool& cut) const;
    __device__ bool requiresSurfaceSplit(const surface::BoxD& box, bool& cut, double edge) const;

private:
    __device__ double queryPoint(const double p[3], double cutoff, bool decisionOnly) const;
    __device__ double queryBox(const surface::BoxD& box, bool& cut, double stopBelow) const;
#endif
};

// The original SurfaceData owns the resident BVH and must outlive the field.
class SizeField {
public:
    SizeField(const surface::SurfaceData& surface, double hMin, double hMax,
              const SizeFieldOptions& options = {});
    // Raw views need the original device index map for stableContacts.
    SizeField(surface::LbvhView surface, double hMin, double hMax,
              const SizeFieldOptions& options = {}, const unsigned* inputIds = nullptr);
    SizeFieldView view() const noexcept;
    const gpu::DeviceArray<MedialBall>& medialBalls() const noexcept { return balls_; }
    const gpu::DeviceArray<unsigned char>& sharpEdges() const noexcept { return sharpEdges_; }

private:
    friend struct motion::ContactUpdate;
    SizeField(surface::LbvhView surface,double hMin,double hMax,const SizeFieldOptions& options,
              const unsigned* inputIds,motion::ContactUpdate* update);
    surface::LbvhView bvh_;
    double hMin_, hMax_, gradient_;
    const unsigned* tieOrder_;
    gpu::DeviceArray<MedialBall> balls_;
    gpu::DeviceArray<unsigned char> sharpEdges_;
    gpu::DeviceArray<double> curvatureH_, gapH_, nodeMin_;
};

} // namespace feature

#ifdef __CUDACC__
#include "SizeFieldQueries.cuh"
#endif
