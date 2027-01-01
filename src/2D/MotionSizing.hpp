#pragma once
#include "AdaptiveMotion2D.hpp"
#include <cfloat>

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
    struct Samples {
        static constexpr unsigned side=128;
        Vec2 origin,step,pivot,translation;
        double cosine,sine,pad;
        const double* values=nullptr;
        MESH2D_HD Vec2 center(unsigned x,unsigned y) const {
            return {origin.x+(x+.5)*step.x,origin.y+(y+.5)*step.y};
        }
        // Rigid motion preserves each material segment's size function.
        // Its minimum with the distance cones obeys the same gradient
        // bound. A certified margin must use the nearer interval end.
        MESH2D_HD bool decide(Vec2 p,double gradient,double edge,double& result) const {
            if (!values) return false;
            const auto d=p-pivot-translation;
            const auto q=pivot+Vec2{cosine*d.x+sine*d.y,cosine*d.y-sine*d.x};
            const auto x=(q.x-origin.x)/step.x,y=(q.y-origin.y)/step.y;
            if (!(x>=0 && x<side && y>=0 && y<side)) return false;
            const auto h=values[unsigned(y)*side+unsigned(x)];
            const auto slack=gradient*length(q-center(unsigned(x),unsigned(y)))+pad;
            constexpr double factor=1+8*DBL_EPSILON;
            if (edge>(h+slack)*factor) result=h+slack;
            else if (edge<(h-slack)*factor) result=h-slack;
            else return false;
            return true;
        }
    } samples{};
    gpu::DeviceArray<double> table;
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
    // Outside a guarded window every root is a single leaf. Keep its
    // dense index directly, and store sorted keys only for active leaves.
    struct LayoutIndex {
        gpu::DeviceArray<unsigned> roots,slots;
        unsigned count=0;
    } previous,pending;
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
