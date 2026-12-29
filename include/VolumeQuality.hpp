#pragma once
#include "Overset.hpp"

namespace overset {

// Host-side checks on the VTK connectivity, before donor search. A positive
// sampled high-order element is not a certificate over its whole interior.
struct VolumeQuality {
    std::size_t cells=0,negativeVolume=0,flipped=0,folded=0,degenerate=0,unresolved=0;
    std::size_t sampledHighOrder=0,belowThreshold=0;
    long double signedVolume=0,minVolume=0,minJacobian=0,minScaledJacobian=0,maxStretch=0;
    unsigned firstBad=UINT32_MAX,worstScaled=UINT32_MAX;
    bool valid() const {return firstBad==UINT32_MAX;}
};

VolumeQuality inspectVolume(const Volume& mesh,double minScaledJacobian=0.);
} // namespace overset
