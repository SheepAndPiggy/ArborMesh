#include "FixedMotion2D.hpp"
#include "VolumeMesh.hpp"

namespace mesh2d {
void transform(Geometry& g, const Pose2D& pose) {
    const auto c = std::cos(pose.radians), s = std::sin(pose.radians);
    for (auto& ring : g.loops) for (auto& p : ring) {
        if (pose.radians == 0) {
            p = p+pose.translation;
            continue;
        }
        const auto a = p-pose.pivot;
        p = pose.pivot + Vec2{c*a.x-s*a.y, s*a.x+c*a.y} + pose.translation;
    }
}

void transform(OversetInput& blocks, const Pose2D& pose) {
    transform(blocks.wall, pose);
    transform(blocks.top, pose);
    for (auto& g : blocks.blocks) transform(g, pose);
}

quadtree::RefineRegion motionRegion(const MotionGrid& cfg, quadtree::GridGeometry grid) {
    const auto level = cfg.level;
    if (level < 1 || level > grid.unitLevel) throw std::invalid_argument("Invalid motion level");
    auto box = cfg.envelope;
    const double pad = std::ldexp(1.0 + cfg.layers, 1-level);
    const auto margin = grid.rootSize*pad;
    if (!(box.hi.x > box.lo.x && box.hi.y > box.lo.y &&
          box.lo.x > cfg.domain.min.x && box.lo.y > cfg.domain.min.y &&
          box.hi.x < cfg.domain.max.x && box.hi.y < cfg.domain.max.y))
        throw std::invalid_argument("Motion envelope must be strictly inside the domain");
    return quadtree::RefineRegion::box({box.lo-margin,box.hi+margin},level);
}

FixedMotion2D::FixedMotion2D(MotionGrid config, Geometry wall)
    : config_(config), reference_(std::move(wall)), tree_(config.domain,config.root) {
    initialize();
}
FixedMotion2D::FixedMotion2D(MotionGrid config, OversetInput blocks)
    : config_(config), reference_(blocks.top), blocks_(std::move(blocks)),
      tree_(config.domain,config.root) {
    initialize();
}

void FixedMotion2D::initialize() {
    const auto grid = tree_.grid();
    const auto region = motionRegion(config_,grid);
    const auto seed = config_.seed;
    if (!(seed.x >= config_.domain.min.x && seed.y >= config_.domain.min.y &&
          seed.x < config_.domain.max.x && seed.y < config_.domain.max.y))
        throw std::invalid_argument("Seed outside motion domain");
    // Refine independently of the initial body pose. The extra ring keeps
    // every CUT neighbor at the requested resolution, even at a grid vertex.
    SurfaceData surface(reference_);
    tree_.refineRegions(surface,{region});
    layout_ = tree_.download();
    layout_.zones.assign(tree_.leafCount(),mesh::FLUID_ZONE);
    frame_.mesh = makeMesh(grid,layout_);
    fixedPoints_ = frame_.mesh.points.size();
    nextZones_.resize(tree_.leafCount());
    const double units = quadtree::cellUnits(grid,1);
    const auto key = quadtree::encode((seed.x-grid.origin.x)/grid.rootSize.x*units,
                                      (seed.y-grid.origin.y)/grid.rootSize.y*units);
    seed_ = std::upper_bound(layout_.codes.begin(),layout_.codes.end(),key)-layout_.codes.begin()-1;
    segments_ = surface.hostSegments();
}

const OversetMesh& FixedMotion2D::update(const Pose2D& pose) {
    if (blocks_) {
        posed_ = *blocks_;
        transform(*posed_,pose);
    } else {
        boundary_ = reference_;
        transform(boundary_,pose);
    }
    const auto& g = posed_ ? posed_->top : boundary_;
    std::size_t i = 0;
    bool inside = false;
    const auto seed = config_.seed;
    for (const auto& ring : g.loops) {
        for (std::size_t j=0; j<ring.size(); ++j) {
            const auto a = ring[j], b = ring[(j+1)%ring.size()];
            if (!contains(config_.envelope,a)) throw std::invalid_argument("Pose outside motion envelope");
            if (a.x == b.x && a.y == b.y) continue; // optional repeated closing point
            if ((a.y > seed.y) != (b.y > seed.y) &&
                seed.x < a.x+(b.x-a.x)*((seed.y-a.y)/(b.y-a.y))) inside = !inside;
            auto& segment = segments_.at(i++);
            segment.a = a;
            segment.b = b;
        }
    }
    if (i != segments_.size()) throw std::invalid_argument("Collapsed segment after rigid transform");
    if (inside) throw std::invalid_argument("Motion requires an exterior fluid seed at every frame");
    classify();
    if (nextZones_[seed_] == mesh::CUT_ZONE) throw std::invalid_argument("Moving interface crossed seed");
    layout_.zones.swap(nextZones_);
    if (posed_) {
        try {
            reconnect();
        } catch (...) {
            layout_.zones.swap(nextZones_);
            frame_ = {};
            frame_.mesh = makeMesh(tree_.grid(),layout_);
            throw;
        }
    }
    changed_.clear();
    exposed_.clear();
    for (unsigned j=0; j<tree_.leafCount(); ++j) {
        const auto next = layout_.zones[j];
        frame_.mesh.zones[j] = posed_ && next==mesh::CUT_ZONE ? std::uint8_t(mesh::FLUID_ZONE) : next;
        if (!initialized_ || next != nextZones_[j]) {
            changed_.push_back(j);
            if (initialized_ && nextZones_[j] == mesh::GEOM_ZONE && next != mesh::GEOM_ZONE)
                exposed_.push_back(j);
            layout_.flags[j] = next == mesh::CUT_ZONE;
        }
    }
    initialized_ = true;
    return frame_;
}
}
