#pragma once
#include "AdaptiveLayout3D.hpp"
#include "LeafMap3D.hpp"

namespace octree {

// Pair completed background layouts. A one-pass update swaps the original
// keys into the tree's spare buffer. Multi-pass layouts can overwrite that
// buffer before final balance, so preserve the starts only for those paths.
class MotionLeafMap {
public:
    void begin(OcTreeDeviceView old,bool preserve) {
        view_={};
        previous_={};
        if (published_) previous_={old.codes,nullptr,nullptr,nullptr,old.count,old.grid};
        published_=false;
        saved_=preserve;
        if (previous_.count && preserve) {
            keys_.resizeDiscard(old.count);
            gpu::check(cudaMemcpyAsync(keys_.data(),old.codes,keys_.size()*sizeof(MortonCode),
                                       cudaMemcpyDeviceToDevice),"preserve multi-pass leaf starts");
            previous_.codes=keys_.data();
        }
    }

    void publish(OcTreeDeviceView current,bool adaptive,const AdaptiveLayout3D& layout) {
        if (previous_.count) {
            if (!adaptive) view_=mesh3d::LeafMapView3D::identity(current.count);
            else {
                if (!saved_ && !layout.previousStarts())
                    throw std::logic_error("old leaf storage is no longer available");
                view_=index_.build(previous_,current);
            }
        }
        published_=true;
    }

    mesh3d::LeafMapView3D view() const {return view_;}
private:
    mesh3d::LeafMap3D index_;
    mesh3d::LeafMapView3D view_{};
    OcTreeDeviceView previous_{};
    gpu::DeviceArray<MortonCode> keys_;
    bool published_=false, saved_=false;
};

} // namespace octree
