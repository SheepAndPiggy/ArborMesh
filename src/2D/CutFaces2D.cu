#include "CutFaces2D.hpp"
#include "SurfaceQueries2D.cuh"
#include "MotionPose.cuh"
#include "../tools/CutRows.cuh"

namespace mesh2d {
namespace {
struct Segments {
    SurfaceView wall;
    DevicePose pose;
    Vec2 upper;

    // Use the same arithmetic as the moving raster. Each component of the
    // rigid transform attains its min and max at two opposite box corners.
    __device__ Box world(Box b) const {
        if (pose.sine==0 && pose.cosine==1) return {b.lo+pose.shift,b.hi+pose.shift};
        const Vec2 p=pose.cosine>=0 ? b.lo : b.hi;
        const Vec2 q=pose.cosine>=0 ? b.hi : b.lo;
        const Vec2 r=pose.sine>=0 ? b.lo : b.hi;
        const Vec2 s=pose.sine>=0 ? b.hi : b.lo;
        return {{pose({p.x,s.y}).x,pose({r.x,p.y}).y},
                {pose({q.x,r.y}).x,pose({s.x,q.y}).y}};
    }

    template<bool emit>
    __device__ unsigned contacts(Box box,unsigned leaf,CutFace2D* out,unsigned long long* status) const {
        return cut_rows::traverse<kStackSize>(wall.count,wall.left,wall.right,
            [&](int node) {return overlaps(world(wall.boxes[node]),box);},
            [&](unsigned j,unsigned count) {
                auto edge=wall.segments[j];
                edge.a=pose(edge.a);
                edge.b=pose(edge.b);
                double first,last;
                if (!clipSegment(edge,box,first,last)) return false;
                if constexpr (emit) {
                    const bool shared=(box.hi.x!=upper.x && edge.a.x==box.hi.x && edge.b.x==box.hi.x) ||
                                      (box.hi.y!=upper.y && edge.a.y==box.hi.y && edge.b.y==box.hi.y);
                    const Vec2 d=edge.b-edge.a;
                    const double span=shared ? 0. : length(d)*(last-first);
                    out[count]={leaf,j,unsigned(edge.inputId),unsigned(edge.ring),first,last,span,
                                span>0 ? edge.a+d*(.5*(first+last)) : Vec2{}};
                } else if (edge.inputId<0 || edge.inputId>=wall.count || edge.ring<0) {
                    atomicOr(status,2ull);
                }
                return true;
            });
    }
};
} // namespace

CutFaceView2D CutFaces2D::build(quadtree::DeviceView tree,SurfaceView reference,Pose2D pose,
                                cudaStream_t stream) {
    leaves_=0;
    if (!tree.count || !tree.codes || !tree.levels || !tree.flags ||
        reference.count<1 || !reference.segments || !reference.boxes ||
        (reference.count>1 && (!reference.left || !reference.right)))
        throw std::invalid_argument("CUT edges require a complete IBM background and matching contour");
    for (auto v:{pose.radians,pose.pivot.x,pose.pivot.y,pose.translation.x,pose.translation.y})
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite CUT edge pose");
    const auto& g=tree.grid;
    const Vec2 upper{g.coordinate(0,g.unitCount[0]),g.coordinate(1,g.unitCount[1])};
    cut_rows::build(tree,Segments{reference,DevicePose(pose),upper},offsets_,faces_,scratch_,stream);
    leaves_=tree.count;
    return view();
}
} // namespace mesh2d
