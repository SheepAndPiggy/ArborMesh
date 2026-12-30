#include "MotionSizing.hpp"
#include "AdaptiveMotion2D.hpp"
#include "MotionPose.cuh"
#include "SurfaceQueries2D.cuh"
#include <cuda/std/tuple>
#include <thrust/execution_policy.h>
#if __has_include(<cuda/iterator>)
#include <cuda/iterator>
#else
#include <thrust/iterator/constant_iterator.h>
#endif
#include <thrust/iterator/zip_iterator.h>
#include <thrust/merge.h>
#include <thrust/partition.h>
#include <thrust/sequence.h>
#include <limits>

namespace mesh2d {
namespace {
#if __has_include(<cuda/iterator>)
using cuda::make_constant_iterator;
#else
using thrust::make_constant_iterator;
#endif
constexpr unsigned threads=128;
__global__ void prepareMetrics(SizeFieldView field,motion::Sizing::Metric* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=unsigned(field.surface.count)) return;
    out[i]=motion::Sizing::Metric::make(field.sizedSegments[i],field.gradient);
}
__global__ void sampleReference(SizeFieldView field,motion::Sizing::Samples grid,double* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=grid.side*grid.side) return;
    // Keep headroom above the bulk value. Otherwise no sample could
    // prove that the unclamped field stays above the root threshold.
    field.hMax*=2.;
    out[i]=fieldAt(field,grid.center(i%grid.side,i/grid.side));
}
__global__ void checkSeed(quadtree::DeviceView tree,quadtree::MortonCode key,unsigned* result) {
    *result=tree.flags[quadtree::findLeaf(tree,key)]&quadtree::LeafSurface;
}

__global__ void checkWindow(quadtree::DeviceView t,motion::Sizing::Window w,SizeFieldView field,
                            SurfaceView boundary,unsigned* invalid) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    if (!i) {
        const auto g=t.grid;
        const auto lo=Vec2{g.coordinate(0,w.lo[0]),g.coordinate(1,w.lo[1])};
        const auto hi=Vec2{g.coordinate(0,w.hi[0]),g.coordinate(1,w.hi[1])};
        const auto wall=field.surface.boxes[0],top=boundary.boxes[0];
        const auto radius=field.hMax/field.gradient+1.e-12*(length(lo)+length(hi)+field.hMax);
        if (!(wall.lo.x>lo.x+radius && wall.lo.y>lo.y+radius &&
              wall.hi.x<hi.x-radius && wall.hi.y<hi.y-radius &&
              top.lo.x>lo.x && top.lo.y>lo.y && top.hi.x<hi.x && top.hi.y<hi.y))
            atomicExch(invalid,1u);
    }
    if (t.levels[i]==quadtree::kBaseLevel && !t.flags[i]) return;
    unsigned x,y;
    quadtree::decode(t.codes[i],x,y);
    const auto h=quadtree::cellUnits(t.grid,quadtree::kBaseLevel);
    if (x<w.lo[0]+h || x>=w.hi[0]-h || y<w.lo[1]+h || y>=w.hi[1]-h)
        atomicExch(invalid,1u);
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

void motion::Sizing::selectWindow(const MotionGrid& cfg,quadtree::GridGeometry grid) {
    const auto field=field_.view();
    const auto radius=field.hMax/field.gradient;
    const auto h=quadtree::cellUnits(grid,quadtree::kBaseLevel);
    std::size_t count=1;
    for (int a=0;a<2;++a) {
        const auto root=a ? grid.rootSize.y : grid.rootSize.x;
        const auto margin=std::max(radius,(1.+cfg.layers)*root)+2.*root;
        const auto lo=(a ? cfg.envelope.lo.y : cfg.envelope.lo.x)-margin;
        const auto hi=(a ? cfg.envelope.hi.y : cfg.envelope.hi.x)+margin;
        if (!(lo>grid.coordinate(a,h) && hi<grid.coordinate(a,grid.unitCount[a]-h))) return;
        window.lo[a]=grid.unitIndex(a,lo)/h*h;
        window.hi[a]=(grid.unitIndex(a,hi)/h+1)*h;
        count*=(window.hi[a]-window.lo[a])/h;
    }
    if (count>roots.size()/2) return;
    gpu::DeviceArray<quadtree::MortonCode> active(count);
    outside.resizeDiscard(roots.size()-count);
    thrust::stable_partition_copy(thrust::device,roots.data(),roots.data()+roots.size(),
                                  active.data(),outside.data(),window);
    roots.swap(active);
}

void motion::Sizing::begin(const Pose2D& pose) {
    const auto radius=view.hMax/view.gradient;
    if (table.empty() && std::isfinite(radius) && view.hMin<view.hMax &&
        view.hMax<=std::numeric_limits<double>::max()/2) {
        samples.origin=referenceBox_.lo-Vec2{radius,radius};
        samples.step=(referenceBox_.hi+Vec2{radius,radius}-samples.origin)*(1./samples.side);
        if (samples.step.x>0 && samples.step.y>0 && std::isfinite(length(samples.step))) {
            gpu::DeviceArray<double> values(samples.side*samples.side);
            sampleReference<<<(values.size()-1)/threads+1,threads>>>(field_.view(),samples,values.data());
            gpu::check(cudaGetLastError(),"build reference size samples");
            table.swap(values);
            samples.values=table.data();
        }
    }
    samples.pivot=pose.pivot;
    samples.translation=pose.translation;
    samples.cosine=std::cos(pose.radians);
    samples.sine=std::sin(pose.radians);
    const auto scale=view.hMax+radius+length(referenceBox_.lo)+length(referenceBox_.hi)+
                     length(pose.pivot)+length(pose.translation);
    samples.pad=8192*std::numeric_limits<double>::epsilon()*scale*(1+view.gradient);
    metrics.resizeDiscard(view.surface.count);
    prepareMetrics<<<(metrics.size()-1)/threads+1,threads>>>(view,metrics.data());
    gpu::check(cudaGetLastError(),"prepare moving segment metrics");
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
    counters_.resizeDiscard(1);
    auto& s=*sizing_;
    for (;;) {
        const auto n=s.roots.size();
        tree_.codes_.resizeDiscard(n);
        tree_.levels_.resizeDiscard(n);
        tree_.flags_.resizeDiscard(n);
        gpu::check(cudaMemcpyAsync(tree_.codes_.data(),s.roots.data(),n*sizeof(Code),
                                   cudaMemcpyDeviceToDevice),"reset adaptive size roots");
        tree_.levels_.fillBytes(quadtree::kBaseLevel);
        tree_.refineMoving(s,config_.level,false);
        if (blocks_) tree_.refineMoving(s,config_.level,true);
        tree_.propagateLayers(s.interface,config_.layers,&s.fresh,!s.outside.empty());
        if (s.outside.empty()) break;
        // The outer root layer must still be uncut and unsplit. Refinement
        // is monotone within a frame, so it never emitted an outward demand.
        counters_.fillBytes(0);
        const auto local=tree_.deviceView();
        checkWindow<<<(local.count-1)/threads+1,threads>>>(local,s.window,s.view,s.interface,counters_.data());
        gpu::check(cudaGetLastError(),"check adaptive size window");
        const auto* outside=s.outside.data();
        if (counters_.download()[0]) {
            gpu::DeviceArray<Code> all(n+s.outside.size());
            thrust::merge(thrust::device,s.roots.data(),s.roots.data()+n,outside,outside+s.outside.size(),all.data());
            s.roots.swap(all);
            s.outside.reset();
            s.history.clear();
            s.work.fillBytes(0);
            continue;
        }
        const auto total=local.count+s.outside.size();
        if (total>UINT32_MAX) throw std::length_error("2D moving leaf index overflow");
        tree_.nextCodes_.resizeDiscard(total);
        tree_.nextLevels_.resizeDiscard(total);
        tree_.nextFlags_.resizeDiscard(total);
        auto zip=[](auto& level,auto& flags) {
            return thrust::make_zip_iterator(level.data(),flags.data());
        };
        thrust::merge_by_key(thrust::device,local.codes,local.codes+local.count,outside,outside+s.outside.size(),
            zip(tree_.levels_,tree_.flags_),
            make_constant_iterator(cuda::std::make_tuple(quadtree::kBaseLevel,std::uint8_t{0})),
            tree_.nextCodes_.data(),zip(tree_.nextLevels_,tree_.nextFlags_));
        tree_.codes_.swap(tree_.nextCodes_);
        tree_.levels_.swap(tree_.nextLevels_);
        tree_.flags_.swap(tree_.nextFlags_);
        break;
    }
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
    result.roots=sizing_->roots.size();
    return result;
}
} // namespace mesh2d
