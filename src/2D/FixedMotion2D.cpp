#include "FixedMotion2D.hpp"
#include "MotionSizing.hpp"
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
    : config_(config), reference_(std::move(wall)), tree_(config.domain,config.root,config.periodic) {
    initialize();
}
FixedMotion2D::FixedMotion2D(MotionGrid config, OversetInput blocks)
    : config_(config), reference_(blocks.top), blocks_(std::move(blocks)),
      tree_(config.domain,config.root,config.periodic) {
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
    std::vector<quadtree::RefineRegion> regions{region};
    if (config_.sizing) {
        sizing_=std::make_shared<motion::Sizing>(config_,tree_.deviceView(),
            blocks_ ? blocks_->wall : reference_);
        const auto bulk=std::max(grid.rootSize.x,grid.rootSize.y);
        const auto minimum=std::ldexp(bulk,1-int(config_.level));
        for (int k=2;k<=config_.level;++k) {
            const double r=(std::ldexp(bulk,2-k)-minimum)/(config_.sizing->gradation-1);
            const auto lo=config_.envelope.lo-Vec2{r,r},hi=config_.envelope.hi+Vec2{r,r};
            regions.push_back(quadtree::RefineRegion::box({lo,hi},k));
        }
    }
    tree_.refineRegions(surface,regions);
    layout_ = tree_.download();
    layout_.zones.assign(tree_.leafCount(),mesh::FLUID_ZONE);
    frame_.mesh = makeMesh(grid,layout_);
    fixedPoints_ = frame_.mesh.points.size();
    nextZones_.resize(tree_.leafCount());
    const auto key = grid.pointKey(seed);
    seed_ = std::upper_bound(layout_.codes.begin(),layout_.codes.end(),key)-layout_.codes.begin()-1;
    segments_ = surface.hostSegments();
}

void FixedMotion2D::prepare(const Pose2D& pose,bool device) {
    if (blocks_ && !device) {
        posed_ = *blocks_;
        transform(*posed_,pose);
    } else {
        boundary_ = reference_;
        transform(boundary_,pose);
    }
    const auto& g = !device && posed_ ? posed_->top : boundary_;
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
            if (!device) {
                segments_.at(i).a=a;
                segments_[i].b=b;
            }
            ++i;
        }
    }
    if (i != segments_.size()) throw std::invalid_argument("Collapsed segment after rigid transform");
    if (inside) throw std::invalid_argument("Motion requires an exterior fluid seed at every frame");
}

const OversetMesh& FixedMotion2D::update(const Pose2D& pose) {
    if (sizing_ || view_.leaves.count) {
        updateDevice(pose);
        return download();
    }
    prepare(pose,false);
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
    commitZones();
    return frame_;
}

void FixedMotion2D::commitZones() {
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
}

DeviceMesh2D FixedMotion2D::updateDevice(const Pose2D& pose) {
    if (sizing_ && ready_ && motion::same(pose,pose_)) {
        sizing_->hold(view_);
        if (downloaded_) {
            changed_.clear();
            exposed_.clear();
        }
        return view_;
    }
    ready_=false;
    prepare(pose,true);
    classify(&pose);
    DeviceMesh2D next;
    next.leaves=tree_.deviceView();
    next.leaves.flags=deviceFlags_.data();
    next.zones=nextDeviceZones_.data();
    next.neighbors=neighbors_.data();
    next.previous=devicePrevious_.data();
    next.backgroundCount=next.leaves.count;
    if (sizing_) {
        next.sizing=sizing_->update(pose);
        sizing_->reserveIdentity(next.leaves.count);
    }
    if (blocks_) connectDevice(pose,next);
    skipped_=view_.leaves.count && !downloaded_;
    zones_.swap(nextDeviceZones_);
    pose_=pose;
    view_=next;
    downloaded_=false;
    ready_=true;
    return view_;
}

DeviceMesh2D FixedMotion2D::deviceView() const {
    if (!ready_) throw std::logic_error("No valid device frame");
    return view_;
}

const OversetMesh& FixedMotion2D::download() {
    if (!ready_) throw std::logic_error("No valid device frame");
    if (downloaded_) return frame_;
    if (skipped_ && !view_.unchanged) {
        nextZones_=nextDeviceZones_.download();
        // commitZones patches the last host flags. After skipped frames
        // start from the immediately preceding device classification.
        for (std::size_t i=0;i<nextZones_.size();++i)
            layout_.flags[i]=nextZones_[i]==mesh::CUT_ZONE;
        initialized_=true;
    } else nextZones_=layout_.zones;
    layout_.zones=zones_.download();
    if (view_.unchanged) {
        nextZones_=layout_.zones;
        for (std::size_t i=0;i<nextZones_.size();++i)
            layout_.flags[i]=nextZones_[i]==mesh::CUT_ZONE;
        initialized_=true;
    }
    if (blocks_) {
        posed_=*blocks_;
        transform(*posed_,pose_);
        downloadOverset();
    }
    commitZones();
    if (sizing_) sizing_->sample(view_,frame_.mesh);
    downloaded_=true;
    return frame_;
}
}
