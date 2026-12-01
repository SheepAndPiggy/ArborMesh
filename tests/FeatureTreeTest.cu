#include "OcTreeData.hpp"
#include "RefineRegion.hpp"
#include "SizeField.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// For the two parallel patches the gap divided by four is below hMin.
// The isolated third patch is flat and has no contact within the radius cap.
// Thus each face size is constant and its extension uses distance to that face.
void checkPatchSizes(const octree::OcTreeData& tree, const feature::SizeFieldView& field,
                     const std::vector<surface::TriangleD>& triangles) {
    const double sizes[3] = {field.hMin, field.hMin, field.hMax};
    const auto at = [&](const double p[3]) {
        double target = field.hMax;
        for (std::size_t t = 0; t < triangles.size(); ++t) {
            double q[3];
            surface::closestPointOnTriangle(triangles[t], p, q);
            const double d = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
            target = std::min(target, sizes[t] + field.gradient * d);
        }
        return target;
    };
    const auto h = tree.download();
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const auto box = octree::cellBox(tree.grid(), h.codes[i], h.levels[i]);
        double target = field.hMax;
        if (h.flags[i] & octree::LeafSurface) {
            for (std::size_t t = 0; t < triangles.size(); ++t) {
                if (surface::triangleIntersectsBox(triangles[t], box)) target = std::min(target, sizes[t]);
            }
            for (double x : {box.lo[0], box.hi[0]}) {
                for (double y : {box.lo[1], box.hi[1]}) {
                    for (double z : {box.lo[2], box.hi[2]}) {
                        const double p[3] = {x, y, z};
                        target = std::min(target, at(p));
                    }
                }
            }
        } else {
            const double p[3] = {(box.lo[0] + box.hi[0]) / 2, (box.lo[1] + box.hi[1]) / 2,
                                 (box.lo[2] + box.hi[2]) / 2};
            target = at(p);
        }
        const double edge = std::max({box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]});
        check(edge <= target + 1e-14, "unmet size requirement");
    }
}

std::size_t audit(const octree::OcTreeData& tree, octree::Level cap,
                  const std::vector<surface::TriangleD>& triangles) {
    const auto h = tree.download();
    std::vector<surface::BoxD> boxes;
    std::size_t cutCount = 0;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        check(h.levels[i] <= cap, "depth cap exceeded");
        const auto box = octree::cellBox(tree.grid(), h.codes[i], h.levels[i]);
        bool cut = false;
        for (const auto& tri : triangles) cut |= surface::triangleIntersectsBox(tri, box);
        check(h.flags[i] == (cut ? octree::LeafSurface : octree::LeafNone), "wrong final flags");
        cutCount += cut;
        // All pairs, independent of the wavefront's Morton probes.
        for (std::size_t j = 0; j < i; ++j) {
            const auto& other = boxes[j];
            int touchingAxes = 0;
            for (int a = 0; a < 3; ++a) {
                const double overlap = std::min(box.hi[a], other.hi[a]) -
                                       std::max(box.lo[a], other.lo[a]);
                if (overlap < 0.0) { touchingAxes = -1; break; }
                touchingAxes += overlap == 0.0;
            }
            if (touchingAxes != 1 && touchingAxes != 2) continue;
            const int diff = int(h.levels[i]) - int(h.levels[j]);
            if (touchingAxes == 1) check(std::abs(diff) <= 1, "face 2:1 violation");
            if (cut && !h.flags[j]) check(diff <= 0, "coarse non-CUT neighbor");
            if (!cut && h.flags[j]) check(diff >= 0, "coarse non-CUT neighbor");
        }
        boxes.push_back(box);
    }
    return cutCount;
}

mesh::Geometry geometryFor(const std::vector<surface::TriangleD>& triangles) {
    mesh::Geometry geometry;
    for (const auto& tri : triangles) {
        const auto base = static_cast<mesh::VertexID>(geometry.positions.size());
        for (const auto& v : tri.v) geometry.positions.push_back({v[0], v[1], v[2]});
        geometry.triangles.push_back({base, base + 1, base + 2});
    }
    return geometry;
}

void testDelayedCutNeighbor() {
    // The two CUT roots meet across an edge. Split three quadrants, so
    // the untouched CUT root is forced to split by ordinary face balance.
    // Only its diagonal fine CUT neighbor can force the newly exposed
    // non-CUT child all the way to level 4.
    const std::vector<surface::TriangleD> triangles = {
        {{{0.94, 0.94, 0.06}, {0.98, 0.94, 0.06}, {0.94, 0.98, 0.06}}},
        {{{1.74, 1.74, 0.56}, {1.78, 1.74, 0.56}, {1.74, 1.78, 0.56}}},
    };
    surface::SurfaceData surface(geometryFor(triangles));
    octree::OcTreeData tree({{0, 0, 0}, {2, 2, 1}}, {1, 1, 1});
    tree.refineToSurface(surface, 1);
    for (int round = 0; round < 3; ++round) {
        const auto h = tree.download();
        std::vector<std::uint8_t> marks(h.codes.size());
        for (std::size_t i = 0; i < marks.size(); ++i) {
            const auto box = octree::cellBox(tree.grid(), h.codes[i], h.levels[i]);
            marks[i] = box.lo[0] < 1 || box.lo[1] < 1;
        }
        gpu::DeviceArray<std::uint8_t> split;
        split.upload(marks);
        tree.splitLeaves(split.data());
        tree.updateSurfaceFlags(surface, octree::LeafPending);
    }
    tree.balanceFrom(octree::LeafFresh, surface);
    tree.clearFlags(octree::LeafFresh | octree::LeafPending);
    audit(tree, 4, triangles);
}

void testFeatureTree() {
    // Two close opposing patches and a distant patch. The longest actual
    // root edge is 1 although the requested x size is 0.9.
    const std::vector<surface::TriangleD> triangles = {
        {{{0.75, 0.125, 0.25}, {0.99, 0.125, 0.25}, {0.99, 0.49, 0.25}}},
        {{{0.75, 0.125, 0.27}, {0.99, 0.49, 0.27}, {0.99, 0.125, 0.27}}},
        {{{2.75, 0.125, 0.25}, {2.99, 0.125, 0.25}, {2.99, 0.49, 0.25}}},
    };
    surface::SurfaceData surface(geometryFor(triangles));
    octree::OcTreeData tree({{0, 0, 0}, {3, 1, 1}}, {0.9, 0.5, 0.5});
    constexpr octree::Level maxLevel = 4;
    const feature::SizeField field(surface, 0.125, 1.0);
    bool rejected = false;
    try {
        tree.refineToSizeField(surface, field, maxLevel - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && tree.leafCount() == 12, "inconsistent depth accepted or tree modified");
    const auto stats = tree.refineToSizeField(surface, field, maxLevel);
    check(stats.surfaceLeafCount == audit(tree, maxLevel, triangles), "wrong CUT count");
    check(stats.leafCount == tree.leafCount(), "wrong total leaf count");
    checkPatchSizes(tree, field.view(), triangles);
    const auto h = tree.download();
    bool coarseCut = false, fineCut = false;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        if (h.flags[i] & octree::LeafSurface) {
            coarseCut |= h.levels[i] < maxLevel;
            fineCut |= h.levels[i] == maxLevel;
        }
    }
    check(coarseCut && fineCut, "expected mixed CUT levels");
    check(tree.refineToSizeField(surface, field, maxLevel).leafCount == stats.leafCount,
          "adaptive result is not stable");
    std::size_t previousCount;
    do {
        previousCount = tree.leafCount();
        tree.refineCutLayers(surface, 2);
        tree.refineToSizeField(surface, field, maxLevel);
    } while (tree.leafCount() != previousCount);
    audit(tree, maxLevel, triangles);
    checkPatchSizes(tree, field.view(), triangles);
    check(tree.refineCutLayers(surface, 2).splitCount == 0, "field and CUT layers did not converge");

    // Force a later split through the distant CUT patch. Check every child
    // and every face/edge pair again after local balance repairs the tree.
    const auto region = refine::RefineRegion::box({{2.8, 0.14, 0.24}, {2.95, 0.18, 0.26}},
                                                  5, refine::RefineMode::Volume);
    const auto repair = refine::applyRefineRegions(tree, surface, {region});
    check(repair.regionSplits > 0, "region missed the patch");
    audit(tree, 5, triangles);
}

void testFlatSurfaceAtMaxSize() {
    // One flat triangle has no medial witness or curvature constraint. A
    // clipped size of hMax still denotes a CUT, including a face-only touch.
    const std::vector<surface::TriangleD> triangles = {
        {{{1, 0.25, 0.25}, {1, 0.75, 0.25}, {1, 0.25, 0.75}}},
    };
    surface::SurfaceData surface(geometryFor(triangles));
    octree::OcTreeData tree({{0, 0, 0}, {2, 1, 1}}, {1, 1, 1});
    const feature::SizeField field(surface, 0.125, 1.0);
    const auto stats = tree.refineToSizeField(surface, field, 4);
    check(stats.leafCount == 2 && stats.surfaceLeafCount == 2, "flat CUT should stay at hMax");
    audit(tree, 4, triangles);
}

}  // namespace

int main() {
    try {
        testFeatureTree();
        testDelayedCutNeighbor();
        testFlatSurfaceAtMaxSize();
    } catch (const std::exception& e) {
        std::cerr << "feature_tree_test failed: " << e.what() << '\n';
        return 1;
    }
    std::cout << "feature_tree_test passed\n";
    return 0;
}
