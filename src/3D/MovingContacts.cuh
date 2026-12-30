#pragma once

#include "SizeField.hpp"
#include "SurfaceCurvature.hpp"
#include <span>

namespace feature::motion {
// Consecutive surfaces have identical input topology. A fixed anchor
// retains its best stationary candidate and a moving anchor its global
// candidate, both in input order. Adjacency and gap limits are rebuilt.
struct ContactUpdate {
    const gpu::DeviceArray<unsigned>* previous;
    std::span<const unsigned> moved;
    gpu::DeviceArray<unsigned>& next;
    std::span<const unsigned> stopped{}; // moved on the previous step, fixed on this one
    bool sameMovingSet=false;
    unsigned restricted=0;

    SizeField build(const surface::SurfaceData& wall,double minimum,double maximum,
                    const SizeFieldOptions& options);
};

void fieldContacts(surface::LbvhView wall,const FaceAdjacency* adjacency,double sharpAngle,
                   const unsigned* inputIds,const int* parents,int* scratch,MedialBall* balls,
                   ContactUpdate* update);

// A rigid transform preserves the intrinsic first contact. Several incident
// triangles may share it. Never freeze a single rounded winner at an edge.
struct Self {
    double radius;
    struct Support { unsigned owner, directions; };
    union { int faces[4]; Support plane; };
    int count;
    int root;
};

// Coordinate directions that stay parallel to their original axes.
struct RigidAxes {
    unsigned char preserved[16]{};
};

struct Segment {
    unsigned begin, end;
    int root = -1;
    surface::BoxD box{};
    const Self* held=nullptr;
};

void prepare(surface::LbvhView reference, Segment* bodies, unsigned count, const unsigned* owners,
             const unsigned* sorted, Self* intrinsic);

struct Limits {
    double hMin, hMax, layers;
    double* gap;
    const unsigned* tieOrder = nullptr;
    RigidAxes axes{};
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

struct Field {
    Field(surface::LbvhView reference, const std::vector<unsigned>& counts, const unsigned* owners,
          const unsigned* sorted, double minimum, double maximum, const SizeFieldOptions& options,
          bool deforming);
    SizeFieldView advance(surface::LbvhView posed, const int* parents, int* arrivals,
                          std::span<const unsigned> changed, RigidAxes axes);
    void refresh(surface::LbvhView wall, std::span<const unsigned> changed);
    void updateContacts(surface::LbvhView posed, std::span<const unsigned> changed, RigidAxes axes);
    struct HeldShape {
        unsigned repeated=0;
        unsigned char referenceAxes=0;
        gpu::DeviceArray<Self> contacts;
    };
    std::vector<HeldShape> held;
    SizeFieldOptions options;
    double minimum, maximum;
    const unsigned* tieOrder;
    std::vector<Segment> segments;
    gpu::DeviceArray<FaceAdjacency> adjacency;
    gpu::DeviceArray<Self> intrinsic;
    gpu::DeviceArray<Segment> bodies;
    gpu::DeviceArray<int> witness;
    gpu::DeviceArray<double> curvature, gap, minima;
    gpu::DeviceArray<unsigned> counters;
};
} // namespace feature::motion
