#pragma once
#include "AdaptiveLayout3D.hpp"
#include "LeafMap3D.hpp"

namespace octree {

// Pair completed background layouts. A one-pass update swaps the original
// keys into the tree's spare buffer. Multi-pass layouts can overwrite that
// buffer before final balance, so preserve the starts only for those paths.
class MotionLeafMap {
public:
    void begin(AdaptiveLayout3D& layout,OcTreeDeviceView old,bool preserve) {
        view_={};
        previous_={};
        if (published_) previous_={old.codes,nullptr,nullptr,nullptr,old.count,old.grid};
        published_=false;
        layout.retainInput_=previous_.count && preserve;
    }

    void publish(OcTreeData& tree,bool adaptive,const AdaptiveLayout3D& layout);

    mesh3d::LeafMapView3D view() const {return view_;}
private:
    mesh3d::LeafMapView3D view_{};
    OcTreeDeviceView previous_{};
    bool published_=false;
};

} // namespace octree
