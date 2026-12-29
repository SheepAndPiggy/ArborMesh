#include "QuadTreeData.hpp"
#include "CutFaces2D.hpp"
#include "AdaptiveMotion2D.hpp"
#include "Mesh2D.hpp"
#include "SurfaceQueries2D.cuh"
#include "VolumeMesh.hpp"
#include <algorithm>
#include <random>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

mesh2d::Geometry square() {
    return {{{{0.31, 0.32}, {0.69, 0.32}, {0.69, 0.68}, {0.31, 0.68}}}};
}

void audit(const quadtree::QuadTreeData& tree, const mesh2d::SurfaceData& surface) {
    const auto leaves = tree.download();
    const auto grid = tree.grid();
    double area = 0;
    for (std::size_t i = 0; i < leaves.codes.size(); ++i) {
        if (i) require(leaves.codes[i] > quadtree::lastDescendant(
            grid, leaves.codes[i - 1], leaves.levels[i - 1]), "overlapping leaves");
        const auto box = quadtree::cellBox(grid, leaves.codes[i], leaves.levels[i]);
        area += (box.hi.x - box.lo.x) * (box.hi.y - box.lo.y);
        bool cut = false;
        for (const auto& segment : surface.hostSegments()) {
            cut |= mesh2d::segmentIntersectsBox(segment, box);
        }
        require(cut == bool(leaves.flags[i] & quadtree::LeafSurface), "inexact CUT flag");
        for (std::size_t j = 0; j < i; ++j) {
            const auto b = quadtree::cellBox(grid, leaves.codes[j], leaves.levels[j]);
            const bool xTouch = box.lo.x == b.hi.x || box.hi.x == b.lo.x;
            const bool yTouch = box.lo.y == b.hi.y || box.hi.y == b.lo.y;
            const bool xOverlap = box.lo.x < b.hi.x && b.lo.x < box.hi.x;
            const bool yOverlap = box.lo.y < b.hi.y && b.lo.y < box.hi.y;
            const bool face = (xTouch && yOverlap) || (yTouch && xOverlap);
            if (face) require(std::abs(int(leaves.levels[i]) - int(leaves.levels[j])) <= 1,
                              "face balance violation");
            if (face || (xTouch && yTouch)) {
                const bool aCut = leaves.flags[i] & quadtree::LeafSurface;
                const bool bCut = leaves.flags[j] & quadtree::LeafSurface;
                if (aCut != bCut) require(
                    aCut ? leaves.levels[j] >= leaves.levels[i] : leaves.levels[i] >= leaves.levels[j],
                    "CUT neighbor violation");
            }
        }
    }
    require(std::abs(area - 1) < 1e-12, "domain area changed");
}

template <typename Action>
void rejects(Action action, const char* message) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    require(rejected, message);
}

void cutContacts() {
    using namespace mesh2d;
    SurfaceData ref(square());
    const auto samples=ref.queryGeometry({{.5,.2},{.82,.5},{.5,.9},{.2,.5}});
    for (unsigned i=0;i<4;++i) require(samples[i].inputSegment==int(i),"query lost original edge ID");
    CutFaces2D table;
    const MotionGrid grid{{{-2,-2},{2,2}},{.5,.5},{-1.8,1.8},5,{{-1,-1},{1.5,1.5}},1};
    AdaptiveMotion2D motion(grid,square());
    for (double angle:{0.,1.2,2.4,3.8,5.1}) {
        const Pose2D pose{{.5,.5},angle,{.15,-.2}};
        const auto t=motion.updateDevice(pose).leaves;
        const auto result=table.build(t,ref.view(),pose);
        auto g=square();
        transform(g,pose);
        const auto segments=validateGeometry(g);
        motion.download();
        const auto& leaves=motion.layout();
        std::vector<std::uint64_t> offsets(t.count+1);
        std::vector<CutFace2D> rows(result.count);
        gpu::check(cudaMemcpy(offsets.data(),result.offsets,offsets.size()*sizeof(offsets[0]),
                              cudaMemcpyDeviceToHost),"read edge offsets");
        gpu::check(cudaMemcpy(rows.data(),result.faces,rows.size()*sizeof(rows[0]),
                              cudaMemcpyDeviceToHost),"read edge contacts");
        require(offsets[0]==0 && offsets.back()==result.count,"invalid 2D row bounds");
        for (unsigned i=0;i<t.count;++i) {
            const auto b=quadtree::cellBox(t.grid,leaves.codes[i],leaves.levels[i]);
            unsigned expected=0,actual=0;
            for (const auto& s:segments)
                if (segmentIntersectsBox(s,b)) expected|=1u<<s.inputId;
            for (auto k=offsets[i];k<offsets[i+1];++k) {
                const auto& r=rows.at(k);
                require(r.leaf==i && r.ring==0 && r.inputId<4 && !(actual&(1u<<r.inputId)),
                        "invalid or duplicate edge");
                actual|=1u<<r.inputId;
            }
            require(expected==actual,"2D contact set differs from direct search");
        }
    }
    rejects([&]{table.build({},ref.view());},"empty tree accepted for contacts");
    require(!table.view().leaves,"stale 2D contacts");
}

void holesAndValidation() {
    mesh2d::Geometry geometry{{{{0.15, 0.15}, {0.85, 0.15}, {0.85, 0.85}, {0.15, 0.85}},
                              {{0.38, 0.38}, {0.62, 0.38}, {0.62, 0.62}, {0.38, 0.62}}}};
    mesh2d::SurfaceData surface(geometry);
    auto values = surface.signedDistances({{0.5, 0.5}, {0.25, 0.5}, {0.05, 0.5}});
    require(values[0] > 0 && values[1] < 0 && values[2] > 0, "hole sign");
    quadtree::QuadTreeData tree({{0, 0}, {1, 1}}, {0.3, 0.4});
    tree.refineToSurface(surface, 5);
    audit(tree, surface);
    auto stats = tree.classifyZones({0.03, 0.03});
    require(stats.fluidCount && stats.geomCount, "hole components");
    const auto leaves = tree.download();
    for (std::size_t i = 0; i < leaves.codes.size(); ++i) {
        const auto box = quadtree::cellBox(tree.grid(), leaves.codes[i], leaves.levels[i]);
        if (mesh2d::contains(box, {0.5, 0.5})) require(leaves.zones[i] == mesh::GEOM_ZONE, "isolated hole connected to exterior");
    }
    tree.classifyZones({0.5, 0.5});
    const auto inside = tree.download();
    require(std::count(inside.zones.begin(), inside.zones.end(), mesh::FLUID_ZONE) > 0, "hole seed");
    const mesh2d::Vec2 both[]={{.03,.03},{.5,.5},{.03,.03}};
    auto unionStats=tree.classifyZonesFromSeeds(both);
    const auto combined=tree.download();
    for (std::size_t i=0;i<combined.codes.size();++i)
        require(combined.zones[i]==std::min(inside.zones[i],leaves.zones[i]),"two-seed union");
    require(unionStats.geomCount>0 && unionStats.fluidCount>stats.fluidCount &&
            unionStats.cutCount==stats.cutCount,"unselected shell lost");
    rejects([&]{tree.classifyZonesFromSeeds({});},"no seeds accepted");
    const mesh2d::Vec2 invalid[]={{.15,.15},{.5,.5}};
    rejects([&]{tree.classifyZonesFromSeeds(invalid);},"bad seed in batch accepted");
    require(tree.download().zones==combined.zones,"failed selection discarded valid 2D zones");
    rejects([&] { tree.classifyZones({2, 2}); }, "outside seed accepted");
    rejects([&] { tree.classifyZones({0.15, 0.15}); }, "CUT seed accepted");
    rejects([] { mesh2d::SurfaceData bad({{{{0, 0}, {1, 1}, {0, 1}, {1, 0}}}}); }, "self intersection accepted");
    rejects([] { mesh2d::SurfaceData bad({{{{0, 0}, {1, 0}, {1, 0}, {0, 1}}}}); }, "zero edge accepted");
    rejects([] { quadtree::QuadTreeData bad({{0, 0}, {0, 1}}, {1, 1}); }, "zero domain accepted");
    rejects([&] { tree.refineToSurface(surface, 33); }, "excessive depth accepted");
    auto reversed = geometry;
    for (auto& ring : reversed.loops) std::reverse(ring.begin(), ring.end());
    mesh2d::SurfaceData reverseSurface(reversed);
    const auto reverseValues = reverseSurface.signedDistances({{0.5, 0.5}, {0.25, 0.5}, {0.05, 0.5}});
    for (int i = 0; i < 3; ++i) require(std::abs(reverseValues[i] - values[i]) < 1e-12, "winding affects distance");
}

void geometryQueries() {
    using namespace mesh2d;
    const auto close=[](double a,double b) { return std::abs(a-b)<1.e-12; };
    const auto same=[&](Vec2 a,Vec2 b) { return close(a.x,b.x) && close(a.y,b.y); };
    for (const double offset : {0.,1.e6}) {
        const double gap=1.e-8;
        Geometry narrow{{{{offset,0},{offset+1,0},{offset+1,1},{offset,1}},
                         {{offset+1+gap,0},{offset+2,0},{offset+2,1},{offset+1+gap,1}}}};
        for (int pass = 0; pass < 2; ++pass) {
            const auto q=SurfaceData(narrow).queryGeometry({{offset+1+.25*gap,.5},{offset+1+.75*gap,.5}});
            require(q[0].distance>0 && q[1].distance>0 && same(q[0].normal,{1,0}) &&
                    same(q[1].normal,{-1,0}),"narrow gap normal crossed a wall");
            for (auto& ring : narrow.loops) std::reverse(ring.begin(),ring.end());
        }
    }

    // The two ends of this edge have different three-point curvatures.
    Geometry unequal{{{{0,0},{2,0},{2,1},{0,1},{0,.5}}}};
    const double ka=2/std::hypot(2.,.5), kb=2/std::sqrt(5.);
    for (int pass = 0; pass < 2; ++pass) {
        SurfaceData wall(unequal);
        const auto q=wall.queryGeometry({{.2,-.1},{1.6,-.1},{2,0}});
        require(same(q[0].closest,{.2,0}) && same(q[0].normal,{0,-1}) &&
                close(q[0].curvature,.9*ka+.1*kb) && close(q[1].curvature,.2*ka+.8*kb) &&
                close(q[2].curvature,kb),"curvature depends on edge winding or endpoint");
        require(same(q[0].corner,{0,0}) && close(q[0].cornerDistance,std::hypot(.2,.1)) &&
                same(q[0].cornerNormal1+q[0].cornerNormal2,{-1,-1}),"convex corner geometry");
        require(wall.queryGeometry({}).empty(),"nonempty geometry result for empty input");
        rejects([&] { wall.queryGeometry({{NAN,0}}); },"accepted nonfinite probe");
        std::reverse(unequal.loops[0].begin(),unequal.loops[0].end());
    }

    Geometry nested{{{{0,0},{8,0},{8,8},{0,8}},{{1,1},{7,1},{7,7},{1,7}},
                      {{3,3},{5,3},{5,5},{3,5}}}};
    for (int pass = 0; pass < 2; ++pass) {
        SurfaceData wall(nested);
        std::vector<Vec2> points={{-.1,2},{1.1,4},{2.9,4},{4,4},{.9,1.1}};
        const auto q=wall.queryGeometry(points);
        require(same(q[0].normal,{-1,0}) && same(q[1].normal,{1,0}) && same(q[2].normal,{-1,0}),
                "nested ring normals");
        require(q[1].distance>0 && q[3].distance<0 && same(q[4].corner,{0,0}),
                "concave hole corner accepted");
        const auto second=wall.queryGeometry(points);
        const auto d=wall.signedDistances(points);
        for (std::size_t i=0;i<points.size();++i)
            require(close(q[i].distance,d[i]) && second[i].segment==q[i].segment &&
                    same(q[i].normal,second[i].normal),"inconsistent repeated geometry query");
        for (auto& ring:nested.loops) std::reverse(ring.begin(),ring.end());
    }
    // More than one batch, with enough corners to exercise spatial pruning.
    Geometry islands;
    for (int i=0; i<32; ++i) {
        double x = 3*i;
        islands.loops.push_back({{x,0},{x+1,0},{x+1,1},{x,1}});
    }
    SurfaceData walls(islands);
    std::vector<Vec2> probes(65539);
    for (std::size_t i=0; i<probes.size(); ++i)
        probes[i] = {double((i*13)%32)*3 + .25, -double(1+i%11)/16};
    const auto result = walls.queryGeometry(probes);
    require(result.size() == probes.size(), "incomplete geometry batch");
    for (std::size_t i=0; i<result.size(); ++i) {
        const auto& q = result[i];
        const auto p = probes[i];
        require(close(q.distance,-p.y) && same(q.closest,{p.x,0}) &&
                same(q.corner,{p.x-.25,0}) && close(q.cornerDistance,std::hypot(.25,p.y)),
                "geometry result order or nearest corner");
    }

    for (double size : {1.e-170,1.e160}) {
        SurfaceData wall({{{{0,0},{size,0},{size,size},{0,size}}}});
        const auto q=wall.queryGeometry({{.25*size,-.125*size}}).front();
        require(close(q.curvature*size,std::sqrt(2.)) && same(q.normal,{0,-1}) &&
                close(q.cornerDistance/size,std::hypot(.25,.125)),"scaled geometry sample");
    }
}

void parallelGap() {
    mesh2d::Geometry geometry{{{{-1, -1}, {-0.01, -1}, {-0.01, 1}, {-1, 1}},
                              {{0.01, -1}, {1, -1}, {1, 1}, {0.01, 1}}}};
    mesh2d::SurfaceData surface(geometry);
    mesh2d::SizeFieldOptions options;
    options.sharpAngleDegrees = 180;
    mesh2d::SizeField field(surface, 0.0001, 1, options);
    std::vector<mesh2d::Segment> segments(surface.view().count);
    gpu::check(cudaMemcpy(segments.data(), field.view().sizedSegments,
                          segments.size() * sizeof(mesh2d::Segment), cudaMemcpyDeviceToHost),
               "read parallel-gap sizes");
    unsigned walls = 0;
    for (auto s : segments) {
        if (std::abs(s.a.x) == 0.01 && s.a.x == s.b.x) {
            require(std::abs(s.h0 - 0.005) < 1e-12 && std::abs(s.h1 - 0.005) < 1e-12,
                    "parallel gap does not use contact distance divided by layers");
            ++walls;
        }
    }
    require(walls == 2, "missing gap walls");
    const auto samples = mesh2d::computeMedialSamples(surface);
    unsigned gapSamples = 0;
    for (const auto& sample : samples) {
        require(sample.radius > 0, "invalid medial radius");
        require(std::abs(mesh2d::length(sample.center - sample.anchor) - sample.radius) < 1e-12,
                "medial circle misses anchor");
        require(std::abs(mesh2d::length(sample.center - sample.contact) - sample.radius) < 1e-12,
                "medial circle misses contact");
        require(std::abs(mesh2d::length(sample.anchor - sample.contact) - sample.chord) < 1e-12,
                "medial contact chord differs");
        for (const auto& segment : surface.hostSegments()) {
            require(mesh2d::length(sample.center - mesh2d::closestPoint(segment, sample.center)) >=
                        sample.radius - 1e-12, "medial circle contains an edge");
        }
        if (std::abs(sample.center.x) < 1e-12 && std::abs(sample.radius - 0.01) < 1e-12) {
            ++gapSamples;
        }
    }
    require(gapSamples == 2, "missing parallel-gap medial centers");
}

void extremeScaleDistances() {
    for (double size : {1e-170, 1e160}) {
        mesh2d::SurfaceData surface({{{{0, 0}, {size, 0}, {size, size}, {0, size}}}});
        const auto values = surface.signedDistances({{0.5 * size, -0.1 * size},
                                                      {0.5 * size, 0.5 * size}});
        require(std::abs(values[0] / size - 0.1) < 1e-12, "extreme-scale outside distance");
        require(std::abs(values[1] / size + 0.5) < 1e-12, "extreme-scale inside distance");
    }
}

void localMedialClassification() {
    mesh2d::Geometry geometry;
    std::vector<mesh2d::Vec2> ring;
    const double pi = std::acos(-1.);
    for (int i = 0; i < 128; ++i) for (double offset : {0., 0.0279}) {
        const double a = (i + offset) * 2 * pi / 128;
        ring.push_back({std::cos(a), std::sin(a)});
    }
    geometry.loops.push_back(ring);
    mesh2d::SurfaceData surface(geometry);
    const auto samples = mesh2d::computeMedialSamples(surface);
    unsigned smooth = 0;
    for (const auto& sample : samples) {
        if (sample.contactAngleDegrees < 5) {
            require(sample.classification == medial::ContactClass::SmoothLocal, "smooth near contact not classified");
            ++smooth;
        }
        require(std::abs(mesh2d::length(sample.anchor - sample.center) - sample.radius) < 1e-12, "classified circle changed");
    }
    require(smooth > 0, "missing local smooth samples");
    const auto chosen = std::find_if(samples.begin(), samples.end(), [](const auto& sample) {
        return sample.classification == medial::ContactClass::SmoothLocal;
    });
    const auto inward = chosen->center * (-1 / mesh2d::length(chosen->center));
    const mesh2d::Vec2 tangent = {-inward.y, inward.x};
    const auto contact = chosen->center + inward * chosen->radius;
    const double width = chosen->radius * 0.01;
    auto tiedGeometry = geometry;
    tiedGeometry.loops.push_back({contact - tangent * width, contact + tangent * width,
                                  contact + inward * width});
    mesh2d::SurfaceData tiedSurface(tiedGeometry);
    bool tiedFound = false;
    for (const auto& sample : mesh2d::computeMedialSamples(tiedSurface)) {
        if (mesh2d::length(sample.anchor - chosen->anchor) < 1e-12 && sample.side == chosen->side) {
            require(std::abs(sample.radius - chosen->radius) < 1e-12, "tied circle radius changed");
            require(sample.classification != medial::ContactClass::SmoothLocal, "independent tied contact discarded");
            tiedFound = true;
        }
    }
    require(tiedFound, "missing independent tied circle");
    mesh2d::SizeField field(surface, 0.0001, 1.0);
    std::vector<mesh2d::Segment> sizes(surface.view().count);
    gpu::check(cudaMemcpy(sizes.data(), field.view().sizedSegments, sizes.size() * sizeof(mesh2d::Segment),
                          cudaMemcpyDeviceToHost), "read filtered sizes");
    for (const auto& segment : sizes) require(segment.h0 > 0.1 && segment.h1 > 0.1, "local chord still limits field");

    mesh2d::SurfaceData corner({{{{0, 0}, {.001, 0}, {0, .001}}}});
    for (const auto& sample : mesh2d::computeMedialSamples(corner)) {
        require(sample.classification == medial::ContactClass::SharpFeature, "real sharp corner filtered");
    }
    mesh2d::SurfaceData shallow({{{{-1, 0}, {-.001, 0}, {0, 0}, {.001, .00004},
                                   {1, .04}, {1, 2}, {-1, 2}}}});
    bool uncertain = false;
    for (const auto& sample : mesh2d::computeMedialSamples(shallow)) {
        if (sample.contactAngleDegrees < 5 && sample.radius < 1) {
            require(sample.classification == medial::ContactClass::Uncertain, "isolated shallow crease discarded");
            uncertain = true;
        }
    }
    require(uncertain, "missing shallow crease contact");
    for (double scale : {0.01, 100.}) {
        auto transformed = geometry;
        auto& points = transformed.loops[0];
        std::reverse(points.begin(), points.end());
        for (auto& p : points) p = p * scale;
        mesh2d::SurfaceData reordered(transformed);
        unsigned filtered = 0;
        for (const auto& sample : mesh2d::computeMedialSamples(reordered)) {
            filtered += sample.classification == medial::ContactClass::SmoothLocal;
        }
        require(filtered == smooth, "smooth classification depends on units or winding");
    }
    mesh2d::SurfaceData gap({{{{-1, -1}, {-.01, -1}, {-.01, 1}, {-1, 1}},
                              {{.01, -1}, {1, -1}, {1, 1}, {.01, 1}}}});
    bool oppositeWalls = false;
    for (const auto& sample : mesh2d::computeMedialSamples(gap)) {
        if (std::abs(sample.radius - .01) < 1e-12) {
            require(sample.classification == medial::ContactClass::Gap, "disconnected narrow gap filtered");
            oppositeWalls = true;
        }
    }
    require(oppositeWalls, "missing opposite-wall gap sample");
    mesh2d::Geometry remote{{{{0, 0}, {.6, 0}, {1, 0}, {1, .05}, {.8, .05},
                              {.6, .05}, {.4, .05}, {.2, .05}, {0, .05}}}};
    mesh2d::SurfaceData remoteSurface(remote);
    bool remoteGap = false;
    for (const auto& sample : mesh2d::computeMedialSamples(remoteSurface)) {
        if (std::abs(sample.radius - .025) < 1e-12 && std::abs(sample.anchor.x - .3) < 1e-12) {
            require(sample.classification == medial::ContactClass::Gap, "topologically remote same-ring gap filtered");
            remoteGap = true;
        }
    }
    require(remoteGap, "missing remote same-ring sample");
}

void cutLevelLayers() {
    mesh2d::SurfaceData surface(square());
    quadtree::QuadTreeData tree({{0, 0}, {1, 1}}, {0.5, 0.5});
    tree.refineToSurface(surface, 5);
    tree.refineRegions(surface, {quadtree::RefineRegion::box({{0.2, 0.25}, {0.4, 0.45}}, 6)});
    tree.classifyZones({0.01, 0.01});
    tree.refineCutLayers(surface, 2);
    require(!tree.hasZones(), "CUT layer refinement retained stale zones");
    audit(tree, surface);
    const auto leaves = tree.download();
    const auto count = leaves.codes.size();
    std::vector<std::vector<std::size_t>> adjacency(count);
    for (std::size_t i = 0; i < count; ++i) for (std::size_t j = 0; j < i; ++j) {
        const auto a = quadtree::cellBox(tree.grid(), leaves.codes[i], leaves.levels[i]);
        const auto b = quadtree::cellBox(tree.grid(), leaves.codes[j], leaves.levels[j]);
        const bool face = ((a.hi.x == b.lo.x || b.hi.x == a.lo.x) && a.lo.y < b.hi.y && b.lo.y < a.hi.y) ||
                          ((a.hi.y == b.lo.y || b.hi.y == a.lo.y) && a.lo.x < b.hi.x && b.lo.x < a.hi.x);
        if (face) { adjacency[i].push_back(j); adjacency[j].push_back(i); }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!(leaves.flags[i] & quadtree::LeafSurface)) continue;
        for (auto j : adjacency[i]) {
            require(leaves.levels[j] >= leaves.levels[i], "CUT first layer too coarse");
            for (auto k : adjacency[j]) {
                require(leaves.levels[k] >= leaves.levels[i], "CUT second layer too coarse");
            }
        }
    }
    tree.classifyZones({0.01, 0.01});
    require(mesh2d::makeMesh(tree).quads.size() == count, "CUT layer refinement removed cells");
    tree.refineCutLayers(surface, 0);
    require(tree.leafCount() == count, "zero CUT layers changed tree");
}

__global__ void queryField(mesh2d::SizeFieldView field, const mesh2d::Vec2* points, unsigned count, double* values) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] = mesh2d::fieldAt(field, points[i]);
}

__global__ void verifyCellSizes(quadtree::DeviceView tree, mesh2d::SizeFieldView field, unsigned* failures) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto box = quadtree::cellBox(tree.grid, tree.codes[i], tree.levels[i]);
    double target = mesh2d::fieldAt(field, box.lo * 0.5 + box.hi * 0.5);
    if (tree.flags[i] & quadtree::LeafSurface) {
        target = mesh2d::fieldInBox(field, box);
        for (unsigned c = 0; c < 4; ++c) {
            target = fmin(target, mesh2d::fieldAt(field, {c & 1 ? box.hi.x : box.lo.x,
                                                        c & 2 ? box.hi.y : box.lo.y}));
        }
    }
    const double edge = ldexp(fmax(tree.grid.rootSize.x, tree.grid.rootSize.y), 1 - tree.levels[i]);
    if (edge > target * (1 + 1e-12)) atomicAdd(failures, 1u);
}

void fieldAndBvhOracle() {
    mesh2d::Geometry geometry;
    for (int object = 0; object < 2; ++object) {
        std::vector<mesh2d::Vec2> ring;
        for (int i = 0; i < 80; ++i) {
            const double angle = i * 2 * std::acos(-1.) / 80;
            ring.push_back({0.3 + 0.4 * object + 0.14 * std::cos(angle), 0.5 + 0.14 * std::sin(angle)});
        }
        geometry.loops.push_back(ring);
    }
    mesh2d::SurfaceData surface(geometry);
    std::vector<mesh2d::Vec2> points;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> random(0, 1);
    for (int i = 0; i < 500; ++i) points.push_back({random(rng), random(rng)});
    const auto values = surface.signedDistances(points);
    const auto samples = surface.queryGeometry(points);
    for (std::size_t i = 0; i < points.size(); ++i) {
        double best = 2;
        int parity = 0;
        for (auto s : surface.hostSegments()) {
            best = std::min(best, mesh2d::length(points[i] - mesh2d::closestPoint(s, points[i])));
            if ((s.a.y > points[i].y) != (s.b.y > points[i].y)) {
                const double x = s.a.x + (points[i].y - s.a.y) * (s.b.x - s.a.x) / (s.b.y - s.a.y);
                if (points[i].x < x) parity ^= 1;
            }
        }
        require(std::abs(values[i] - (parity ? -best : best)) < 1e-12, "BVH differs from exhaustive distance");
        const auto& q = samples[i];
        require(std::abs(q.distance-values[i])<1.e-12 &&
                std::abs(mesh2d::length(q.closest-points[i])-best)<1.e-12 &&
                std::abs(mesh2d::length(q.normal)-1)<1.e-12 &&
                std::abs(q.curvature-1./.14)<1.e-10 &&
                q.segment>=0 && q.segment<surface.view().count && std::isinf(q.cornerDistance),
                "circle geometry sample");
    }
    mesh2d::SizeFieldOptions options;
    options.gradation = 1.3;
    mesh2d::SizeField field(surface, 0.015625, 0.5, options);
    gpu::DeviceArray<mesh2d::Vec2> input;
    input.upload(points);
    gpu::DeviceArray<double> result(points.size());
    queryField<<<2, 256>>>(field.view(), input.data(), points.size(), result.data());
    const auto sizes = result.download();
    std::vector<mesh2d::Segment> segments(surface.view().count);
    gpu::check(cudaMemcpy(segments.data(), field.view().sizedSegments, segments.size() * sizeof(mesh2d::Segment),
                          cudaMemcpyDeviceToHost), "read 2D field");
    mesh2d::SurfaceData isolated({{geometry.loops.front()}});
    mesh2d::SizeField isolatedField(isolated, 0.015625, 0.5, options);
    std::vector<mesh2d::Segment> isolatedSegments(isolated.view().count);
    gpu::check(cudaMemcpy(isolatedSegments.data(), isolatedField.view().sizedSegments,
                          isolatedSegments.size() * sizeof(mesh2d::Segment), cudaMemcpyDeviceToHost),
               "read isolated circle sizes");
    for (auto s : isolatedSegments) {
        if (std::abs(s.h0 - 2 * std::acos(-1.) * 0.14 / 20) >= 1e-10) {
            throw std::runtime_error("circle curvature size: " + std::to_string(s.h0) +
                                     " at " + std::to_string(s.a.x) + ", " + std::to_string(s.a.y));
        }
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        double best = 0.5;
        for (auto s : segments) for (int j = 0; j <= 100; ++j) {
            const double t = j / 100.;
            best = std::min(best, s.h0 + t * (s.h1 - s.h0) + 0.3 * mesh2d::length(points[i] - (s.a + (s.b - s.a) * t)));
        }
        require(sizes[i] >= 0.015625 - 1e-12 && sizes[i] <= best + 1e-12 && best - sizes[i] < 0.0001,
                "2D field envelope");
        if (i) require(std::abs(sizes[i] - sizes[i - 1]) <= 0.3 * mesh2d::length(points[i] - points[i - 1]) + 1e-12,
                       "2D field gradient");
    }
    quadtree::QuadTreeData tree({{0, 0}, {1, 1}}, {0.5, 0.5});
    tree.refineToSizeField(surface, field, 6);
    audit(tree, surface);
    gpu::DeviceArray<unsigned> failures(1);
    failures.fillBytes(0);
    verifyCellSizes<<<(tree.leafCount() + 255) / 256, 256>>>(tree.deviceView(), field.view(), failures.data());
    require(failures.download()[0] == 0, "final cells violate size field");
    const auto leaves = tree.download();
    std::vector<mesh2d::Vec2> centers;
    for (std::size_t i = 0; i < leaves.codes.size(); ++i) {
        const auto box = quadtree::cellBox(tree.grid(), leaves.codes[i], leaves.levels[i]);
        centers.push_back(box.lo * 0.5 + box.hi * 0.5);
    }
    input.upload(centers); result.resizeDiscard(centers.size());
    queryField<<<(centers.size() + 255) / 256, 256>>>(field.view(), input.data(), centers.size(), result.data());
    const auto centerSizes = result.download();
    for (std::size_t i = 0; i < centers.size(); ++i) {
        if (!(leaves.flags[i] & quadtree::LeafSurface)) {
            require(std::ldexp(0.5, 1 - leaves.levels[i]) <= centerSizes[i] * (1 + 1e-12), "undersized non-CUT refinement");
        }
    }
}

}

int main() {
    try {
        cutContacts();
        holesAndValidation();
        geometryQueries();
        parallelGap();
        extremeScaleDistances();
        localMedialClassification();
        cutLevelLayers();
        fieldAndBvhOracle();
        for (std::uint32_t x : {0u, 1u, 1023u, 0x7fffffffu}) {
            const auto code = quadtree::encode(x, 0x12345678u);
            std::uint32_t a, b;
            quadtree::decode(code, a, b);
            require(a == x && b == 0x12345678u, "Morton roundtrip");
        }
        mesh2d::SurfaceData surface(square());
        quadtree::QuadTreeData tree({{0, 0}, {1, 1}}, {0.5, 0.5});
        tree.refineToSurface(surface, 4);
        tree.balance(surface);
        audit(tree, surface);
        auto stats = tree.classifyZones({0.05, 0.05});
        require(stats.fluidCount && stats.cutCount && stats.geomCount, "missing zone");
        auto mesh = mesh2d::makeMesh(tree);
        mesh2d::computeWallDistance(surface, mesh);
        require(mesh.pointDistance.size() == mesh.points.size(), "distance count");
        const auto distances = surface.signedDistances({{0, 0.5}, {0.5, 0.5}, {0.31, 0.5}});
        require(std::abs(distances[0] - 0.31) < 1e-12, "outside distance");
        require(std::abs(distances[1] + 0.18) < 1e-12, "inside distance");
        require(std::abs(distances[2]) < 1e-12, "wall distance");
        tree.refineRegions(surface, {quadtree::RefineRegion::circle({0.12, 0.12}, 0.09, 5)});
        require(!tree.hasZones(), "stale zones after refinement");
        audit(tree, surface);
        tree.classifyZones({0.01, 0.01});
        mesh2d::SizeFieldOptions options;
        options.gradation = 1.5;
        mesh2d::SizeField field(surface, 0.03125, 0.5, options);
        quadtree::QuadTreeData sized({{0, 0}, {1, 1}}, {0.5, 0.5});
        sized.refineToSizeField(surface, field, 5);
        audit(sized, surface);
        sized.classifyZones({0.01, 0.01});
        auto output = mesh2d::makeMesh(sized);
        output.writeVtu("quadtree_test.vtu");
        output.writeTecplot("quadtree_test.dat");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
