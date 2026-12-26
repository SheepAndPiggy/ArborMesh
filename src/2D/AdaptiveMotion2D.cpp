#include "AdaptiveMotion2D.hpp"
#include <iterator>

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
    segments_ = validateGeometry(reference_);
    nodes_.resize(config_.level+1);
    base_ = tree_.download();
}

// At level k a CUT cell needs its Moore neighbors to exist. They belong
// to four parents, including its own. An internal node needs only its
// face neighbors to exist for 2:1 balance (three parents). A requirement
// propagates upward only when its count crosses zero.
void AdaptiveMotion2D::adjust(unsigned k, unsigned x, unsigned y, int delta, bool cut) {
    const auto& grid = tree_.grid();
    const auto h = cellUnits(grid,k);
    if (x>=grid.unitCount[0]/h || y>=grid.unitCount[1]/h) return;
    const auto key = encode(x,y);
    auto& map = nodes_[k];
    auto& node = map[key];
    auto& count = cut ? node.cuts : node.splits;
    if (delta<0 && !count) throw std::logic_error("Unbalanced motion dependency");
    const bool changed = delta>0 ? count++==0 : --count==0;
    if (!changed) return;
    if (!cut) edits_.push_back({key << (2*(grid.unitLevel-k)),k});
    if (!node.cuts && !node.splits) map.erase(key);
    if (k==1) return;

    const unsigned px=x/2, py=y/2;
    const int sx=(x&1) ? 1 : -1, sy=(y&1) ? 1 : -1;
    adjust(k-1,px,py,delta,false);
    adjust(k-1,px+sx,py,delta,false);
    adjust(k-1,px,py+sy,delta,false);
    if (cut) {
        adjust(k-1,px,py,delta,true);
        adjust(k-1,px+sx,py+sy,delta,false);
        if (config_.layers==2 && k==config_.level) {
            // The first face ring already has level k. The second ring
            // can require two more parents across the opposite faces.
            adjust(k-1,px-sx,py,delta,false);
            adjust(k-1,px,py-sy,delta,false);
        }
    }
}

void AdaptiveMotion2D::emit(Code code, unsigned level) {
    const unsigned shift = 2*(tree_.grid().unitLevel-level);
    const auto& map = nodes_[level];
    const auto it = map.find(code >> shift);
    if (it!=map.end() && it->second.splits) {
        for (unsigned c=0;c<4;++c) emit(code | (Code{c}<<(shift-2)),level+1);
    } else {
        next_.codes.push_back(code);
        next_.levels.push_back(level);
    }
}

void AdaptiveMotion2D::adapt(const std::vector<Code>& current) {
    edits_.clear();
    // Add before removing to keep common dependencies alive.
    std::vector<Code> delta;
    auto apply = [&](const auto& a, const auto& b, int sign) {
        delta.clear();
        std::set_difference(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(delta));
        for (Code code : delta) {
            unsigned x,y;
            decode(code,x,y);
            adjust(config_.level,x,y,sign,true);
        }
    };
    apply(current,cuts_,1);
    apply(cuts_,current,-1);
    cuts_ = current;

    // Rewrite only changed subtrees, copying intervening Morton runs intact.
    // A removed split consumes its entire sibling family at once.
    if (!edits_.empty()) {
        std::sort(edits_.begin(),edits_.end(),[](Edit a, Edit b) {
            return a.code!=b.code ? a.code<b.code : a.level<b.level;
        });
        next_.codes.clear();
        next_.levels.clear();
        std::size_t pos=0;
        auto copyUntil = [&](Code end) {
            const auto begin = pos;
            while (pos<base_.codes.size() && base_.codes[pos]<end) ++pos;
            next_.codes.insert(next_.codes.end(),base_.codes.begin()+begin,base_.codes.begin()+pos);
            next_.levels.insert(next_.levels.end(),base_.levels.begin()+begin,base_.levels.begin()+pos);
        };
        Code end=0;
        for (auto [code,level] : edits_) {
            if (code<end) continue;
            copyUntil(code);
            end = lastDescendant(tree_.grid(),code,level)+1;
            while (pos<base_.codes.size() && base_.codes[pos]<end) ++pos;
            emit(code,level);
        }
        copyUntil(UINT64_MAX);
        if (next_.codes.size()>UINT32_MAX) throw std::length_error("Too many moving leaves");
        base_.codes.swap(next_.codes);
        base_.levels.swap(next_.levels);
    }
    base_.flags.assign(base_.codes.size(),0);
    const unsigned shift = 2*(tree_.grid().unitLevel-config_.level);
    std::size_t pos=0;
    for (Code key : current) {
        const auto code = key<<shift;
        while (pos<base_.codes.size() && base_.codes[pos]<code) ++pos;
        if (pos==base_.codes.size() || base_.codes[pos]!=code || base_.levels[pos]!=config_.level)
            throw std::logic_error("Missing adaptive interface cell");
        base_.flags[pos] = LeafSurface;
    }
    tree_.zonesValid_ = false;
    if (!edits_.empty() || config_.layers>2) {
        tree_.codes_.upload(base_.codes);
        tree_.levels_.upload(base_.levels);
    }
    tree_.flags_.upload(base_.flags);
    tree_.surfaceFlagsValid_ = true;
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
            auto& s=segments_.at(i++);
            s.a=a;
            s.b=b;
        }
    }
    if (i!=segments_.size() || inside) throw std::invalid_argument("Invalid moving interface or interior seed");
    adapt(rasterize());
    // Wider belts can cross several coarse levels. Use the existing exact
    // graph propagation on the updated base, never accumulating old belts.
    if (config_.layers>2) tree_.refineCutLayers(SurfaceData(g),config_.layers);
    auto current = config_.layers>2 ? tree_.download() : base_;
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
