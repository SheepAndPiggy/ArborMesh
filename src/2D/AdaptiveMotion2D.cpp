#include "AdaptiveMotion2D.hpp"
#include "MotionSizing.hpp"
#include <numeric>

namespace mesh2d {
using namespace quadtree;

AdaptiveMotion2D::AdaptiveMotion2D(MotionGrid config, Geometry wall)
    : config_(config), reference_(std::move(wall)), tree_(config.domain,config.root,config.periodic) {
    initialize();
}

AdaptiveMotion2D::AdaptiveMotion2D(MotionGrid config, OversetInput blocks)
    : config_(config), reference_(blocks.top), blocks_(std::move(blocks)),
      tree_(config.domain,config.root,config.periodic) {
    initialize();
}

void AdaptiveMotion2D::initialize() {
    const auto& grid = tree_.grid();
    motionRegion(config_,grid); // same level and envelope contract as fixed motion
    const auto seed=config_.seed;
    if (!(seed.x>=config_.domain.min.x && seed.y>=config_.domain.min.y &&
          seed.x<config_.domain.max.x && seed.y<config_.domain.max.y))
        throw std::invalid_argument("Seed outside motion domain");
    const auto h = std::ldexp(1.,1-config_.level);
    for (int axis=0;axis<2;++axis) {
        const auto origin = axis ? grid.origin.y : grid.origin.x;
        const auto root = axis ? grid.rootSize.y : grid.rootSize.x;
        const auto upper = origin + root*grid.rootCount[axis];
        if (origin+h*root==origin || upper-h*root==upper)
            throw std::invalid_argument("Motion level exceeds coordinate precision");
    }
    const auto segments = validateGeometry(reference_);
    double bound = 0;
    for (const auto& s : segments)
        bound += 5*(4+std::ceil(length(s.b-s.a)/(h*std::min(grid.rootSize.x,grid.rootSize.y))));
    if (!(bound < UINT32_MAX)) throw std::length_error("Motion raster exceeds index range");
    hitCapacity_ = static_cast<unsigned>(bound);
    deviceSegments_.upload(segments);
    if (config_.sizing) {
        sizing_=std::make_shared<motion::Sizing>(config_,tree_.deviceView(),
            blocks_ ? blocks_->wall : reference_,blocks_ ? &reference_ : nullptr);
        sizing_->selectWindow(config_,tree_.grid());
    }
}

const OversetMesh& AdaptiveMotion2D::update(const Pose2D& pose) {
    advance(pose);
    return download();
}

DeviceMesh2D AdaptiveMotion2D::deviceView() const {
    if (!ready_) throw std::logic_error("No valid device frame");
    return view_;
}

DeviceMesh2D AdaptiveMotion2D::updateDevice(const Pose2D& pose) {
    advance(pose);
    // OverSet already synchronizes to check its final validation status.
    if (!blocks_ && !view_.unchanged) gpu::check(cudaStreamSynchronize(nullptr),"complete device frame");
    return view_;
}

void AdaptiveMotion2D::advance(const Pose2D& pose) {
    if (sizing_ && ready_ && motion::same(pose,pose_)) {
        sizing_->hold(view_);
        lastCount_=view_.leaves.count;
        priorOnHost_=downloaded_;
        downloaded_=false;
        return;
    }
    // Validate just the moving interface. The volume block stays in its
    // original coordinates on the host until an export is requested.
    ready_=false;
    boundary_=reference_;
    transform(boundary_,pose);
    std::size_t i=0;
    bool inside=false;
    const auto seed=config_.seed;
    for (const auto& ring : boundary_.loops) {
        for (std::size_t j=0;j<ring.size();++j) {
            const auto a=ring[j], b=ring[(j+1)%ring.size()];
            if (!contains(config_.envelope,a)) throw std::invalid_argument("Pose outside motion envelope");
            if (a.x==b.x && a.y==b.y) continue;
            if ((a.y>seed.y)!=(b.y>seed.y) && seed.x<a.x+(b.x-a.x)*((seed.y-a.y)/(b.y-a.y)))
                inside=!inside;
            ++i;
        }
    }
    if (i!=deviceSegments_.size() || inside) throw std::invalid_argument("Invalid moving interface or interior seed");
    if (sizing_) fitSizing(pose);
    else {
        adapt(pose);
        // Wider belts can cross several coarse levels.
        if (config_.layers>2) tree_.propagateLayers({},config_.layers);
    }
    classify();
    DeviceMesh2D next;
    next.leaves=tree_.deviceView();
    next.zones=tree_.zones_.data();
    next.neighbors=neighbors_.data();
    next.previous=devicePrevious_.data();
    next.backgroundCount=next.leaves.count;
    if (sizing_) {
        next.sizing=sizing_->view;
        sizing_->reserveIdentity(next.leaves.count);
    }
    if (blocks_) reconnect(pose,next);
    lastCount_=view_.leaves.count;
    priorOnHost_=downloaded_;
    keysLast_.swap(keysNow_);
    if (sizing_) std::swap(sizing_->previous,sizing_->pending);
    lastPacked_.swap(packed_);
    view_=next;
    pose_=pose;
    downloaded_=false;
    ready_=true;
}

const OversetMesh& AdaptiveMotion2D::download() {
    if (!ready_) throw std::logic_error("No valid device frame");
    if (downloaded_) return frame_;
    if (view_.unchanged && priorOnHost_) {
        stats_={};
        stats_.retained=view_.leaves.count;
        stats_.reusedLinks=view_.linkCount;
        stats_.cachedEdges=view_.cachedEdges;
        std::iota(previous_.begin(),previous_.end(),0u);
        downloaded_=true;
        return frame_;
    }
    if (roots_.empty()) {
        const auto grid=tree_.grid();
        const auto h=cellUnits(grid,1);
        for (unsigned y=0;y<grid.rootCount[1];++y)
            for (unsigned x=0;x<grid.rootCount[0];++x) roots_.push_back(encode(x*h,y*h));
        std::sort(roots_.begin(),roots_.end());
    }
    auto current=readLayout(lastPacked_.data(),view_.leaves.count);
    // Sparse exports still report changes from the immediately preceding
    // successful device update, not from the last exported frame.
    HostData prior;
    if (!view_.unchanged && lastCount_ && !priorOnHost_) prior=readLayout(packed_.data(),lastCount_);
    const auto& old=view_.unchanged ? current : priorOnHost_ ? layout_ : prior;
    stats_={};
    stats_.reusedLinks=view_.reusedLinks;
    stats_.cachedEdges=view_.cachedEdges;
    stats_.searchedEdges=view_.searchedEdges;
    previous_.assign(current.codes.size(),UINT32_MAX);
    std::size_t j=0;
    for (std::size_t k=0;k<current.codes.size();++k) {
        const auto code=current.codes[k];
        while (j<old.codes.size() && old.codes[j]<code) ++j;
        if (j<old.codes.size() && old.codes[j]==code && old.levels[j]==current.levels[k]) {
            previous_[k]=j;
            ++stats_.retained;
        }
    }
    if (!old.codes.empty()) {
        // Count internal nodes created and retired, including multi-level edits.
        std::size_t a=0,b=0;
        while (a<old.codes.size() && b<current.codes.size()) {
            auto x=lastDescendant(tree_.grid(),old.codes[a],old.levels[a]);
            auto y=lastDescendant(tree_.grid(),current.codes[b],current.levels[b]);
            if (x<y) ++stats_.merges;
            if (y<x) ++stats_.splits;
            if (x<=y) ++a;
            if (y<=x) ++b;
        }
        stats_.splits/=3;
        stats_.merges/=3;
    }
    std::swap(layout_,current);
    try {
        if (blocks_) frame_=downloadOverset();
        else frame_.mesh=materialize(layout_);
        if (sizing_) sizing_->sample(view_,frame_.mesh);
    } catch (...) {
        // Keep the last valid layout paired with its donor history.
        std::swap(layout_,current);
        throw;
    }
    downloaded_=true;
    return frame_;
}

} // namespace mesh2d
