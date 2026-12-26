#pragma once

namespace overset {
// DMH hex samples use [-1,1] reference coordinates. A receiver needs
// half the excess over one in physical cell widths beyond its face.
inline constexpr double kHexProbe = 1.001;
inline constexpr double kProbeWidth = (kHexProbe - 1.0) * 0.5;
} // namespace overset
