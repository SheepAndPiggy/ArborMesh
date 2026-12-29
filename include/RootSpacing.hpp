#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mesh {

// Request exactly 'count' roots from the spacing-based constructors.
// An evenly divided grid will use extent/count for its actual root width.
// Do not change floor(extent/request) for explicit spacing requests.
inline double rootSpacing(double extent,std::uint32_t count) {
    if (!count || !(extent>0.) || !std::isfinite(extent))
        throw std::invalid_argument("root counts and finite domain extents must be positive");
    double dx=extent/count;
    if (dx>0. && extent/dx<count) dx=std::nextafter(dx,0.);
    if (!(dx>0.) || std::floor(extent/dx)!=count)
        throw std::invalid_argument("requested root spacing is not representable");
    return dx;
}

} // namespace mesh
