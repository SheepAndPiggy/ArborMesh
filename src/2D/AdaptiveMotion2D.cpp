#include "AdaptiveMotion2D.hpp"

namespace mesh2d {
using namespace quadtree;

AdaptiveMotion2D::AdaptiveMotion2D(MotionGrid config, Geometry wall)
    : config_(config), reference_(std::move(wall)), tree_(config.domain,config.root) {
    initialize();
}

AdaptiveMotion2D::AdaptiveMotion2D(MotionGrid config, OversetInput blocks)
    : config_(config), reference_(blocks.top), blocks_(std::move(blocks)),
      tree_(config.domain,config.root) {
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
    roots_ = tree_.codes_.download();
}

const OversetMesh& AdaptiveMotion2D::update(const Pose2D& pose) {
    if (blocks_) {
        posed_ = *blocks_;
        transform(*posed_,pose);
    } else {
        boundary_ = reference_;
        transform(boundary_,pose);
    }
    const auto& g = posed_ ? posed_->top : boundary_;
    std::size_t i=0;
    bool inside=false;
    const auto seed=config_.seed;
    for (const auto& ring : g.loops) {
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
    adapt(pose);
    // Wider belts can cross several coarse levels. Use the existing exact
    // graph propagation on the updated base, never accumulating old belts.
    if (config_.layers>2) tree_.propagateLayers(nullptr,config_.layers);
    HostData current;
    classify(current);
    stats_={};
    previous_.assign(current.codes.size(),UINT32_MAX);
    std::size_t j=0;
    for (std::size_t k=0;k<current.codes.size();++k) {
        const auto code=current.codes[k];
        while (j<layout_.codes.size() && layout_.codes[j]<code) ++j;
        if (j<layout_.codes.size() && layout_.codes[j]==code && layout_.levels[j]==current.levels[k]) {
            previous_[k]=j;
            ++stats_.retained;
        }
    }
    if (!layout_.codes.empty()) {
        // Count internal nodes created and retired, including multi-level edits.
        std::size_t a=0,b=0;
        while (a<layout_.codes.size() && b<current.codes.size()) {
            auto x=lastDescendant(tree_.grid(),layout_.codes[a],layout_.levels[a]);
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
        if (posed_) reconnect();
        else frame_.mesh=makeMesh(tree_.grid(),layout_);
    } catch (...) {
        // Keep the last valid layout paired with its donor history.
        std::swap(layout_,current);
        throw;
    }
    return frame_;
}

} // namespace mesh2d
