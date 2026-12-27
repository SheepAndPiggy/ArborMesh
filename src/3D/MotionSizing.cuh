#pragma once

#include "FixedMotion3D.hpp"
#include "MovingContacts.cuh"
#include <cmath>
#include <stdexcept>

namespace octree {

struct MotionSizing {
    std::vector<unsigned> counts;
    std::optional<feature::SizeField> common;
    std::optional<feature::motion::Field> independent;

    feature::SizeFieldView update(const MotionGrid3D& cfg, const GridGeometry& grid,
            const surface::SurfaceData& reference, surface::LbvhView posed,
            const unsigned* owners, std::span<const Pose3D> poses, const int* parent, int* arrivals,
            std::span<const unsigned> changed = {}) {
        const auto bulk = grid.maxRootSize();
        const auto minimum=std::ldexp(bulk,1-int(cfg.level));
        const bool deforming=!changed.empty();
        if (poses.size()>1 || deforming) {
            common.reset();
            if (!independent || independent->intrinsic.empty()!=deforming) {
                independent.emplace(reference.view(),counts,owners,reference.sortedTriangleIds().data(),
                                    minimum,bulk,*cfg.sizing,deforming);
            }
            feature::motion::RigidAxes axes;
            for (unsigned i=0;i<poses.size() && i<16;++i) {
                const auto a=poses[i].axis;
                axes.preserved[i]=poses[i].radians==0. ? 7u :
                    (!a.y && !a.z ? 1u : !a.x && !a.z ? 2u : !a.x && !a.y ? 4u : 0u);
            }
            return independent->advance(posed,parent,arrivals,changed,axes);
        }
        independent.reset();
        if (!common) common.emplace(reference,minimum,bulk,*cfg.sizing);
        auto view=common->view();
        view.bvh=posed;
        return view;
    }

    ContactStats stats() const {
        if (!independent) return {};
        const auto values=independent->counters.download();
        return {independent->witness.size(),values[0],values[1],values[2]};
    }
};

// A fixed layout must be fine enough for all poses. Outside the envelope,
// hMin + gradient * distance-to-envelope is a lower bound on target size.
inline std::vector<refine::RefineRegion> fixedRegions(const MotionGrid3D& cfg,
        const GridGeometry& grid, const refine::RefineRegion& band) {
    std::vector<refine::RefineRegion> regions{band};
    // The padded CUT envelope can straddle a periodic seam even though
    // the physical surface stays inside. Include corner images as well.
    for (int a=0;a<3;++a) if (grid.isPeriodic(a)) {
        const auto n=regions.size();
        for (std::size_t i=0;i<n;++i) {
            auto box=regions[i].bounds();
            const bool low=box.lo[a]<=grid.origin[a], high=box.hi[a]>=grid.upper[a];
            if (low==high) continue;
            const double shift=(low ? 1. : -1.)*(grid.upper[a]-grid.origin[a]);
            box.lo[a]+=shift;
            box.hi[a]+=shift;
            regions.push_back(refine::RefineRegion::box(
                {{box.lo[0],box.lo[1],box.lo[2]},{box.hi[0],box.hi[1],box.hi[2]}},
                cfg.level,refine::RefineMode::Volume));
        }
    }
    if (!cfg.sizing) return regions;
    const auto gradient = cfg.sizing->gradation-1;
    if (!(gradient > 0 && std::isfinite(gradient))) throw std::invalid_argument("invalid motion gradation");
    const auto& [a,b] = cfg.envelope;
    const auto bulk = grid.maxRootSize();
    const auto minimum = std::ldexp(bulk,1-int(cfg.level));
    for (unsigned k = 2; k <= cfg.level; ++k) {
        const auto r = (std::ldexp(bulk,2-int(k))-minimum)/gradient;
        regions.push_back(refine::RefineRegion::box({{a.x-r,a.y-r,a.z-r},{b.x+r,b.y+r,b.z+r}},
                                                  k,refine::RefineMode::Volume));
    }
    return regions;
}

} // namespace octree
