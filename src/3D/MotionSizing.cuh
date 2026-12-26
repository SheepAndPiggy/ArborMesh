#pragma once

#include "FixedMotion3D.hpp"
#include <cmath>
#include <stdexcept>

namespace octree {

// A rigid transform preserves both surface constraints and subtree minima.
// Independent bodies can change each other's second medial contact.
inline feature::SizeFieldView movingField(const MotionGrid3D& cfg, const GridGeometry& grid,
        surface::LbvhView reference, surface::LbvhView posed, bool common, bool& wasCommon,
        std::optional<feature::SizeField>& field) {
    if (!common || !wasCommon || !field) {
        const auto bulk = grid.maxRootSize();
        // Tied witnesses at shared edges must not depend on the first
        // requested pose. Rigid motion preserves the reference face order.
        field.emplace(common ? reference : posed,std::ldexp(bulk,1-int(cfg.level)),bulk,*cfg.sizing);
    }
    wasCommon = common;
    auto view = field->view();
    view.bvh = posed;
    return view;
}

// A fixed layout must be fine enough for all poses. Outside the envelope,
// hMin + gradient * distance-to-envelope is a lower bound on target size.
inline std::vector<refine::RefineRegion> fixedRegions(const MotionGrid3D& cfg,
        const GridGeometry& grid, const refine::RefineRegion& band) {
    std::vector<refine::RefineRegion> regions{band};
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
