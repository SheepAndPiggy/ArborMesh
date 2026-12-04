#pragma once

#include <cstdint>

namespace medial {

enum class ContactClass : std::uint8_t {
    Uncertain = 0,
    SmoothLocal = 1,
    SharpFeature = 2,
    Gap = 3,
};

inline const char* contactClassName(ContactClass value) {
    switch (value) {
    case ContactClass::SmoothLocal: return "smooth_local";
    case ContactClass::SharpFeature: return "sharp_feature";
    case ContactClass::Gap: return "gap";
    default: return "uncertain";
    }
}

// Classification tolerances, independent of mesh units and sizing hMin.
inline constexpr double kSmallContactDegrees = 10.0;
inline constexpr double kSmoothTurnDegrees = 5.0;
inline constexpr unsigned kLocalHops = 4;

} // namespace medial
