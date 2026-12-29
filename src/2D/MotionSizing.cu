#include "MotionSizing.hpp"
#include "AdaptiveMotion2D.hpp"
#include "MotionPose.cuh"
#include "SurfaceQueries2D.cuh"
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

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
    roots.resizeDiscard(base.count);
    gpu::check(cudaMemcpy(roots.data(),base.codes,base.count*sizeof(*base.codes),
                          cudaMemcpyDeviceToDevice),"keep motion roots");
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
    const auto field=sizing_->update(pose);
    const auto n=sizing_->roots.size();
    tree_.codes_.resizeDiscard(n);
    tree_.levels_.resizeDiscard(n);
    tree_.flags_.resizeDiscard(n);
    gpu::check(cudaMemcpyAsync(tree_.codes_.data(),sizing_->roots.data(),n*sizeof(Code),
                               cudaMemcpyDeviceToDevice),"reset adaptive size roots");
    tree_.levels_.fillBytes(quadtree::kBaseLevel);
    tree_.refineView(field.surface,config_.level,field,{});
    if (blocks_) tree_.refineView(sizing_->interface,config_.level,{},{});
    tree_.propagateLayers(sizing_->interface,config_.layers);
    counters_.resizeDiscard(1);
    const auto t=tree_.deviceView();
    checkSeed<<<1,1>>>(t,t.grid.pointKey(config_.seed),counters_.data());
    gpu::check(cudaGetLastError(),"check sized motion seed");
    if (counters_.download()[0]) throw std::invalid_argument("Moving interface crossed seed");
}
} // namespace mesh2d
