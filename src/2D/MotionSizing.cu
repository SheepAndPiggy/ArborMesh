#include "MotionSizing.hpp"
#include "AdaptiveMotion2D.hpp"
#include "MotionPose.cuh"
#include "SurfaceQueries2D.cuh"
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <limits>

namespace mesh2d {
namespace {
constexpr unsigned threads=128;
__global__ void checkSeed(quadtree::DeviceView tree,quadtree::MortonCode key,unsigned* result) {
    *result=tree.flags[quadtree::findLeaf(tree,key)]&quadtree::LeafSurface;
}
__global__ void transformGeometry(SurfaceView ref,DevicePose pose,Segment* out,Box* boxes) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<unsigned(ref.count)) {
        auto s=ref.segments[i];
        s.a=pose(s.a); s.b=pose(s.b);
        s.before=pose(s.before); s.after=pose(s.after);
        out[i]=s;
    }
    if (i>=2u*ref.count-1) return;
    // The rotated rectangle encloses every transformed descendant. The
    // leaf test below the BVH still uses the actual posed segment.
    const auto a=ref.boxes[i];
    const auto p=pose(a.lo);
    Box b{p,p};
    for (unsigned k=1;k<4;++k) {
        const auto v=pose({k&1 ? a.hi.x : a.lo.x,k&2 ? a.hi.y : a.lo.y});
        b.lo={fmin(b.lo.x,v.x),fmin(b.lo.y,v.y)};
        b.hi={fmax(b.hi.x,v.x),fmax(b.hi.y,v.y)};
    }
    boxes[i]=b;
}
__global__ void sampleSizes(DeviceMesh2D m,double* sizes) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=m.cellCount()) return;
    const auto q=m.quad(i);
    const auto center=i<m.backgroundCount ? q[0]*.5+q[2]*.5 :
        (q[0]*.25+q[1]*.25)+(q[2]*.25+q[3]*.25);
    sizes[i]=fieldAt(m.sizing,center);
}
}

motion::Sizing::Sizing(const MotionGrid& cfg,quadtree::DeviceView base,const Geometry& wall,
                       const Geometry* top)
    :reference_(wall),field_(reference_,
        std::ldexp(std::max(base.grid.rootSize.x,base.grid.rootSize.y),1-int(cfg.level)),
        std::max(base.grid.rootSize.x,base.grid.rootSize.y),*cfg.sizing) {
    if (top) top_.emplace(*top);
    referenceBox_=bounds(reference_.hostSegments().front());
    for (const auto& edge:reference_.hostSegments()) {
        const auto b=bounds(edge);
        referenceBox_.lo={std::min(referenceBox_.lo.x,b.lo.x),std::min(referenceBox_.lo.y,b.lo.y)};
        referenceBox_.hi={std::max(referenceBox_.hi.x,b.hi.x),std::max(referenceBox_.hi.y,b.hi.y)};
    }
    roots.resizeDiscard(base.count);
    gpu::check(cudaMemcpy(roots.data(),base.codes,base.count*sizeof(*base.codes),
                          cudaMemcpyDeviceToDevice),"keep motion roots");
}

void motion::Sizing::begin(const Pose2D& pose) {
    work.resizeDiscard(1);
    work.fillBytes(0);
    change=std::numeric_limits<double>::infinity();
    if (valid) {
        // Rigid displacement is affine. Its maximum norm on the bounding
        // rectangle is attained at a corner, even for a changed pivot.
        auto moved=[](const DevicePose& t,Vec2 p) {
            const auto u=p-t.pivot;
            return t.pivot+Vec2{t.cosine*u.x-t.sine*u.y,t.sine*u.x+t.cosine*u.y}+t.shift;
        };
        const DevicePose a(last_),b(pose);
        double d=0,scale=view.hMax;
        for (unsigned k=0;k<4;++k) {
            const auto& box=referenceBox_;
            const Vec2 p{k&1 ? box.hi.x : box.lo.x,k&2 ? box.hi.y : box.lo.y};
            const auto x=moved(a,p),y=moved(b,p);
            d=std::max(d,length(y-x));
            scale=std::max({scale,length(p),length(x),length(y),length(a.pivot),length(b.pivot),
                            length(a.shift),length(b.shift)});
        }
        change=view.gradient*d+8192*std::numeric_limits<double>::epsilon()*scale*(1+view.gradient);
    }
    valid=false;
    last_=pose;
}

SurfaceView motion::Sizing::Posed::update(SurfaceView ref,const Pose2D& pose) {
    segments.resizeDiscard(ref.count);
    boxes.resizeDiscard(2ull*ref.count-1);
    transformGeometry<<<(boxes.size()+threads-1)/threads,threads>>>(ref,DevicePose(pose),segments.data(),boxes.data());
    gpu::check(cudaGetLastError(),"transform 2D field geometry");
    return {segments.data(),boxes.data(),ref.left,ref.right,ref.count};
}

SizeFieldView motion::Sizing::update(const Pose2D& pose) {
    view=field_.view();
    view.surface.segments=view.sizedSegments;
    view.surface=wall_.update(view.surface,pose);
    view.sizedSegments=view.surface.segments;
    interface=top_ ? boundary_.update(top_->view(),pose) : view.surface;
    return view;
}

void motion::Sizing::sample(DeviceMesh2D mesh,Mesh& host) {
    if (mesh.cellCount()!=host.quads.size()) throw std::logic_error("motion size count mismatch");
    samples_.resizeDiscard(mesh.cellCount());
    sampleSizes<<<(samples_.size()+threads-1)/threads,threads>>>(mesh,samples_.data());
    gpu::check(cudaGetLastError(),"sample 2D motion sizes");
    host.targetSize=samples_.download();
}

void motion::Sizing::reserveIdentity(unsigned count) {
    if (identity_.size()>=count) return;
    identity_.resizeDiscard(std::min<std::size_t>(UINT32_MAX,count+std::size_t(count)/4));
    thrust::sequence(thrust::device,identity_.data(),identity_.data()+identity_.size());
}

void AdaptiveMotion2D::fitSizing(const Pose2D& pose) {
    sizing_->update(pose);
    sizing_->begin(pose);
    const auto n=sizing_->roots.size();
    tree_.codes_.resizeDiscard(n);
    tree_.levels_.resizeDiscard(n);
    tree_.flags_.resizeDiscard(n);
    gpu::check(cudaMemcpyAsync(tree_.codes_.data(),sizing_->roots.data(),n*sizeof(Code),
                               cudaMemcpyDeviceToDevice),"reset adaptive size roots");
    tree_.levels_.fillBytes(quadtree::kBaseLevel);
    tree_.refineMoving(*sizing_,config_.level,false);
    if (blocks_) tree_.refineMoving(*sizing_,config_.level,true);
    tree_.propagateLayers(sizing_->interface,config_.layers,&sizing_->fresh);
    counters_.resizeDiscard(1);
    const auto t=tree_.deviceView();
    checkSeed<<<1,1>>>(t,t.grid.pointKey(config_.seed),counters_.data());
    gpu::check(cudaGetLastError(),"check sized motion seed");
    if (counters_.download()[0]) throw std::invalid_argument("Moving interface crossed seed");
    sizing_->valid=true;
}

SizeWork2D AdaptiveMotion2D::sizeWork() const {
    if (!ready_) throw std::logic_error("No valid device frame");
    if (!sizing_ || view_.unchanged) return {};
    SizeWork2D result;
    gpu::check(cudaMemcpy(&result,sizing_->work.data(),sizeof(result),cudaMemcpyDeviceToHost),
               "read size work");
    return result;
}
} // namespace mesh2d
