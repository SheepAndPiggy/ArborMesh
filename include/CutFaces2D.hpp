#pragma once
#include "FixedMotion2D.hpp"

namespace mesh2d {

// One closed segment/leaf contact. Parameter t runs from input a to b.
// A segment on a shared edge contributes length only on the high side.
struct CutFace2D {
    unsigned leaf,segment,inputId,ring;
    double begin,end,length;
    Vec2 centroid; // defined for positive length
};

struct CutFaceView2D {
    const std::uint64_t* offsets=nullptr;
    const CutFace2D* faces=nullptr;
    std::uint64_t count=0;
    unsigned leaves=0;
};

class CutFaces2D {
public:
    // Same reference geometry and pose used for the IBM leaf flags.
    // Both remain borrowed through the last operation on stream. The view
    // is valid until the next build attempt or destruction.
    CutFaceView2D build(quadtree::DeviceView tree,SurfaceView reference,Pose2D pose={},
                        cudaStream_t stream=nullptr);
    CutFaceView2D view() const {
        if (!leaves_ || offsets_.empty()) return {};
        return {offsets_.data(),faces_.data(),faces_.size(),leaves_};
    }
private:
    unsigned leaves_=0;
    gpu::DeviceArray<std::uint64_t> offsets_;
    gpu::DeviceArray<CutFace2D> faces_;
    gpu::DeviceArray<std::byte> scratch_;
};
} // namespace mesh2d
