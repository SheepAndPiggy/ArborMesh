#pragma once
#include "FixedMotion2D.hpp"

namespace mesh2d {
struct DevicePose {
    Vec2 pivot, shift;
    double cosine, sine;
    DevicePose() = default;
    explicit DevicePose(const Pose2D& p)
        : pivot(p.pivot), shift(p.translation), cosine(std::cos(p.radians)), sine(std::sin(p.radians)) {}
    __device__ Vec2 operator()(Vec2 p) const {
        if (sine==0 && cosine==1) return p+shift;
        const auto a=p-pivot;
        // Match the reference host transform at grid-line contacts.
        return pivot + Vec2{__dmul_rn(cosine,a.x)-__dmul_rn(sine,a.y),
                            __dmul_rn(sine,a.x)+__dmul_rn(cosine,a.y)} + shift;
    }
};
}
