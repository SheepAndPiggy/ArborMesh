#pragma once

#include "SizeField.hpp"
#include "SurfaceCurvature.hpp"

namespace feature::motion {
// A rigid transform preserves the intrinsic first contact. Several incident
// triangles may share it. Never freeze a single rounded winner at an edge.
struct Self {
    double radius;
    int faces[4];
    int count;
    int root;
};

struct Segment {
    unsigned begin, end;
    int root = -1;
    surface::BoxD box{};
};

void prepare(surface::LbvhView reference, Segment* bodies, unsigned count, const unsigned* owners,
             const unsigned* sorted, Self* intrinsic);

struct Limits {
    double hMin, hMax, layers;
    double* gap;
#ifdef __CUDACC__
    __device__ void apply(unsigned face, unsigned other, double chord) const {
        const double h=fmax(hMin,fmin(hMax,chord/layers));
        // Positive IEEE-754 doubles have unsigned integer ordering.
        const auto bits=static_cast<unsigned long long>(__double_as_longlong(h));
        atomicMin(reinterpret_cast<unsigned long long*>(gap+face),bits);
        atomicMin(reinterpret_cast<unsigned long long*>(gap+other),bits);
    }
#endif
};

void update(surface::LbvhView posed, Segment* bodies, unsigned count, const Self* intrinsic, int* witness,
            const FaceAdjacency* adjacency, double sharpAngle, Limits limits, unsigned* counters);

struct Field {
    Field(surface::LbvhView reference, const std::vector<unsigned>& counts, const unsigned* owners,
          const unsigned* sorted, double minimum, double maximum, const SizeFieldOptions& options);
    SizeFieldView advance(surface::LbvhView posed, const int* parents, int* arrivals);
    SizeFieldOptions options;
    double minimum, maximum;
    gpu::DeviceArray<FaceAdjacency> adjacency;
    gpu::DeviceArray<Self> intrinsic;
    gpu::DeviceArray<Segment> bodies;
    gpu::DeviceArray<int> witness;
    gpu::DeviceArray<double> curvature, gap, minima;
    gpu::DeviceArray<unsigned> counters;
};
} // namespace feature::motion
