#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mesh {

// First allowed level whose largest root edge meets the requested length.
// Compare binary scalings directly, including values one ulp below a boundary.
inline unsigned levelForEdge(double longest,double target,unsigned limit) {
    if (!(longest>0 && std::isfinite(longest) && target>0 && std::isfinite(target)))
        throw std::invalid_argument("root and finest edge lengths must be positive and finite");
    for (unsigned level=1;level<=limit;++level) {
        const auto h=std::ldexp(longest,1-int(level));
        if (!(h>0)) break;
        if (h<=target) return level;
    }
    throw std::invalid_argument("requested --finest-edge exceeds representable grid depth");
}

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
