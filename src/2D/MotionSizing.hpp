#pragma once
#include "AdaptiveMotion2D.hpp"

namespace mesh2d::motion {

inline bool same(const Pose2D& a,const Pose2D& b) {
    return a.radians==b.radians && a.pivot.x==b.pivot.x && a.pivot.y==b.pivot.y &&
           a.translation.x==b.translation.x && a.translation.y==b.translation.y;
}

// The reference curve and its size constraints belong to the same rigid
// frame. Transform the geometry without redoing curvature or gap searches.
class Sizing {
    struct Posed {
        gpu::DeviceArray<Segment> segments;
        gpu::DeviceArray<Box> boxes;
        SurfaceView update(SurfaceView reference,const Pose2D& pose);
    };
    SurfaceData reference_;
    SizeField field_;
    std::optional<SurfaceData> top_;
    Posed wall_,boundary_;
    gpu::DeviceArray<double> samples_;
    gpu::DeviceArray<unsigned> identity_;
    Box referenceBox_{};
    Pose2D last_{};
public:
    struct Metric {
        Vec2 a,axis;
        double h,extent,slope,denominator;

        MESH2D_HD static Metric make(const Segment& s,double gradient) {
            const auto delta=s.b-s.a;
            const auto len=length(delta);
            const auto slope=(s.h1-s.h0)/len;
            return {s.a,delta*(1./len),s.h0,len,slope,
                    fabs(slope)<gradient ? sqrt(gradient*gradient-slope*slope) : 0.};
        }
        // Same arithmetic as segmentEnvelope over the entire segment.
        MESH2D_HD double value(Vec2 point,double gradient) const {
            const auto d=point-a;
            const double along=dot(d,axis),normal=fabs(cross(axis,d));
            double t=0.;
            if (slope<=-gradient) t=extent;
            else if (slope<gradient) t=fmax(0.,fmin(extent,along-slope*normal/denominator));
            return h+slope*t+gradient*hypot(t-along,normal);
        }
    };
    gpu::DeviceArray<Metric> metrics;
    struct Decision {
        quadtree::MortonCode key;
        double margin;
    };
    std::vector<gpu::DeviceArray<Decision>> history;
    gpu::DeviceArray<Decision> scratch;
    gpu::DeviceArray<unsigned> fresh;
    gpu::DeviceArray<SizeWork2D> work;
    double change=0;
    bool valid=false;
    struct Window {
        unsigned lo[2],hi[2]; // half-open integer lattice bounds
        MESH2D_HD bool operator()(quadtree::MortonCode code) const {
            unsigned x,y;
            quadtree::decode(code,x,y);
            return lo[0]<=x && x<hi[0] && lo[1]<=y && y<hi[1];
        }
    } window{};
    gpu::DeviceArray<quadtree::MortonCode> outside;
    void selectWindow(const MotionGrid& config,quadtree::GridGeometry grid);
    void begin(const Pose2D& pose);
    Sizing(const MotionGrid& config,quadtree::DeviceView roots,const Geometry& wall,
           const Geometry* top=nullptr);
    SizeFieldView update(const Pose2D& pose);
    SurfaceView interface{};
    SizeFieldView view{};
    gpu::DeviceArray<quadtree::MortonCode> roots;
    void sample(DeviceMesh2D mesh,Mesh& host);
    void reserveIdentity(unsigned count);
    void hold(DeviceMesh2D& m) const {
        m.unchanged=true;
        m.previous=identity_.data();
        m.reusedLinks=m.linkCount;
        m.cachedEdges+=m.searchedEdges;
        m.searchedEdges=0;
    }
};
} // namespace mesh2d::motion
