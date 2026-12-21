#include "Overset.hpp"
#ifdef ARBORMESH_FOUNDATION_EXPORT
#include "dmx_mesh_api.h"
#include "ExportDmh.hpp"
#include <memory>
#include <set>
#include <map>
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

mesh::MeshIR cube(double x, double r) {
    mesh::MeshIR result;
    for (int i = 0; i < 8; ++i) {
        result.geometry.positions.push_back({x + (i & 1 ? r : -r), i & 2 ? r : -r, i & 4 ? r : -r});
    }
    constexpr unsigned faces[][4] = {{0,2,3,1}, {4,5,7,6}, {0,1,5,4},
                                     {2,6,7,3}, {0,4,6,2}, {1,3,7,5}};
    for (const auto& face : faces) {
        result.geometry.triangles.push_back({face[0], face[1], face[2]});
        result.geometry.triangles.push_back({face[0], face[2], face[3]});
    }
    return result;
}

overset::Block shell(double x, double inner = 0.35, double outer = 0.85) {
    overset::Block block{cube(x, inner), {}, cube(x, outer)};
    auto& v = block.volume;
    const double t[] = {-outer, -inner, inner, outer};
    for (double c : t) for (double b : t) for (double a : t) v.points.push_back({x+a,b,c});
    for (unsigned k = 0; k < 3; ++k) for (unsigned j = 0; j < 3; ++j) {
        for (unsigned i = 0; i < 3; ++i) {
            if (i == 1 && j == 1 && k == 1) continue;
            for (unsigned d : {0,1,5,4,16,17,21,20}) v.connectivity.push_back(16*k+4*j+i+d);
            v.offsets.push_back(v.connectivity.size());
            v.types.push_back(12);
        }
    }
    return block;
}

void verify(const std::vector<overset::Block>& blocks) {
    octree::OcTreeData tree({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8},{2.8,1.8,1.8}}, {5});
    const auto data = tree.download();
    check(bg.mesh.cellCount() == bg.leaves.size(), "incorrect compacted count");
    check(bg.leaves.size()+bg.cut+bg.embedded+bg.solid == tree.leafCount(), "lost leaves");
    check(bg.embedded && bg.cut && bg.solid, "missing hole regions");
    check(std::is_sorted(bg.leaves.begin(), bg.leaves.end()), "lost Morton order");
    std::size_t active = 0;
    for (std::size_t i = 0; i < data.codes.size(); ++i) {
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        bool hole = false;
        unsigned top = 0;
        for (unsigned j = 0; j < blocks.size(); ++j) {
            const double x = blocks[j].wall.geometry.positions[0].x + 0.35;
            bool inside = true, outside = false;
            for (int a=0; a<3; ++a) {
                const double c = a == 0 ? x : 0;
                inside &= box.lo[a] > c-0.85 && box.hi[a] < c+0.85;
                outside |= box.hi[a] < c-0.85 || box.lo[a] > c+0.85;
            }
            hole |= inside;
            if (!inside && !outside && !top) top = j+1;
        }
        if (hole) continue;
        check(active < bg.leaves.size() && bg.leaves[active] == i, "incorrect hole");
        check(bg.topBlock[active] == top, "wrong top owner");
        if (top) check(data.levels[i] >= 3, "top under-refined");
        ++active;
    }
    check(active == bg.leaves.size(), "retained covered leaves");
}

#ifdef ARBORMESH_FOUNDATION_EXPORT
void verifyDmh() {
    octree::OcTreeData tree({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const std::vector<overset::Block> blocks{shell(0)};
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8}}, {5,0,0,4,true});
    char scratch[] = "/tmp/arbormesh-overset.XXXXXX";
    check(mkdtemp(scratch) != nullptr, "temporary directory");
    const auto file = std::filesystem::path(scratch) / "mesh.dmh";
    overset::writeDmh(file, tree, bg, blocks);
    std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        dmxReadMeshObjectFromFile(file.c_str()), dmxDestroyMeshObject);
    const auto mesh = object.get();
    check(mesh && dmxGetMeshObjHexK1Number(mesh) == 26, "missing near-wall cells");
    check(dmxGetMeshObjCuboidsNumber(mesh) == static_cast<long long>(bg.leaves.size()), "hole count");
    std::set<DmxObjId> background, near;
    for (long long i=0; i<dmxGetMeshObjCuboidsNumber(mesh); ++i) {
        background.insert(dmxGetCellId(dmxGetMeshObjCuboid(mesh, i)));
    }
    for (long long i=0; i<26; ++i) near.insert(dmxGetCellId(dmxGetMeshObjHexK1(mesh, i)));
    std::set<std::pair<DmxObjId,int>> inner, outer;
    for (long long i=0; i<dmxGetMeshObjOversetConnectivityNumber(mesh); ++i) {
        DmxObjId receiver, donor;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(mesh, i), &receiver, &side, &donor);
        check(side >= 0 && side < 6, "invalid receiver face");
        if (background.contains(receiver)) {
            check(near.contains(donor), "background must receive from near-wall");
            inner.emplace(receiver,side);
        } else {
            check(near.contains(receiver) && background.contains(donor), "missing background donor");
            outer.emplace(receiver,side);
        }
    }
    // Inner hole is six by six cells per face. A 3x3x3 shell has 54 Top faces.
    check(inner.size() == 216 && outer.size() == 54, "missing OverSet receiver");
    unsigned walls = 0;
    for (long long i=0; i<dmxGetMeshObjBoundaryConnectivityNumber(mesh); ++i) {
        DmxObjId id;
        int side, type, bc;
        dmxGetBoundaryConnectivityParam(dmxGetMeshObjBoundaryConnectivity(mesh, i), &id, &side, &type, &bc);
        if (near.contains(id)) {
            check(bc == 7 && !outer.contains({id,side}), "incorrect wall BC");
            ++walls;
        }
    }
    check(walls == 6, "wrong number of physical walls");
    const auto datPath = file.string() + ".dat";
    foundation::exportDat(file, datPath, surface::SurfaceData(blocks[0].wall), 1);
    std::unique_ptr<void, decltype(&dmhDestroyDat)> dat(dmhReadDatFromFile(datPath.c_str()), dmhDestroyDat);
    check(dat && dmhGetElemLocalNum(dat.get()) == dmxGetMeshObjTotalCellNumber(mesh), "DAT cell count");
    for (long long i = 0; i < dmhGetElemLocalNum(dat.get()); ++i) {
        const auto cell = dmxGetMeshObjCell(mesh, i);
        for (int j = 0; j < 8; ++j) {
            double x, y, z, h;
            dmhGetCellSolutionPointLocation(dat.get(), cell, j, &x, &y, &z);
            dmhGetCellSolutionPointEquationData(dat.get(), i, j, 0, &h);
            const auto d = [](double u) { return std::max(0.0, std::abs(u) - 0.35); };
            check(std::abs(h - std::hypot(d(x), d(y), d(z))) < 1e-6, "incorrect OverSet DAT wall distance");
        }
    }
}

void verifyRepair() {
    octree::OcTreeData tree;
    tree.buildOversetGrid({{-3,-2,-2},{3,2,2}}, {1,1,1});
    const std::vector<overset::Block> blocks{shell(0)};
    const auto region = refine::RefineRegion::box({{-1,-1,-1},{1,1,1}}, 5, refine::RefineMode::Surface);
    const auto bg = overset::generate(tree, blocks, {{-2.8,1.8,1.8}}, {5,0,0,4,true}, nullptr, {region});
    char scratch[] = "/tmp/arbormesh-repair.XXXXXX";
    check(mkdtemp(scratch) != nullptr, "temporary directory");
    const auto file = std::filesystem::path(scratch) / "mesh.dmh";
    bool rejected = false;
    try {
        overset::writeDmh(file, tree, bg, blocks);
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("--repair-overlap") != std::string::npos;
    }
    check(rejected && !std::filesystem::exists(file), "overloaded donor published");
    overset::exportFoundation(scratch, tree, bg, blocks, true, true);
    auto fluid = overset::readVolume(file.parent_path() / "FluidZone.vtu");
    check(blocks[0].volume.types.size() == 26 && fluid.types.size() == bg.leaves.size()+208,
          "repair must subdivide the output block only");
    std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> object(
        dmxReadMeshObjectFromFile(file.c_str()), dmxDestroyMeshObject);
    const auto mesh = object.get();
    check(mesh && dmxGetMeshObjHexK1Number(mesh) == 208, "missing repaired near-wall cells");
    std::map<DmxObjId, unsigned> fanIn;
    std::set<std::pair<DmxObjId,int>> receivers;
    for (long long i = 0; i < dmxGetMeshObjOversetConnectivityNumber(mesh); ++i) {
        DmxObjId receiver, donor;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(mesh, i), &receiver, &side, &donor);
        check(++fanIn[donor] <= 128, "donor still overloaded");
        receivers.emplace(receiver, side);
    }
    check(receivers.size() == 6*26*26 + 4*54, "lost receiver faces during repair");
}
#endif

void verifyNarrowOverlap() {
    // Put both Top surfaces in a single leaf across x=0. In the second
    // configuration the same leaf contains a real 0.01-wide fluid slit.
    for (double separation : {1.6, 1.71}) {
        octree::OcTreeData tree;
        tree.buildOversetGrid({{-3.125,-2,-2},{2.875,2,2}}, {1,1,1});
        const std::vector<overset::Block> blocks{shell(-separation/2), shell(separation/2)};
        overset::Timings times;
        const auto bg = overset::generate(tree, blocks, {{-2.8,1.5,1.5}}, {3}, nullptr, {}, &times);
        const auto center = tree.locateSeed({0,0.1,0.1});
        const bool active = std::binary_search(bg.leaves.begin(), bg.leaves.end(), center);
        check(active == (separation > 1.7), "wrong coverage at thin overlap or slit");
        check(times.covered == (active ? 0u : 36u), "unexpected union coverage count");
    }
}

void verifyPartialFaces() {
    // Unlike r=0.78 below, the first retained layer starts at 0.75 at L4
    // and 0.8125 at L5. A local split therefore exposes a mixed coarse face.
    octree::OcTreeData tree;
    tree.buildOversetGrid({{-2,-2,-2},{2,2,2}}, {1,1,1});
    const auto patch = refine::RefineRegion::box({{0.84,-0.1,-0.1},{0.86,0.1,0.1}}, 5,
                                                  refine::RefineMode::Surface);
    overset::Timings times;
    const auto bg = overset::generate(tree, {shell(0)}, {{1.8,1.8,1.8}}, {5}, nullptr, {patch}, &times);
    const auto data = tree.download();
    double volume = 0;
    unsigned top = 0;
    for (std::size_t k = 0; k < bg.leaves.size(); ++k) {
        const auto i = bg.leaves[k];
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        double cell = 1;
        bool outside = false, touches = true;
        for (int a = 0; a < 3; ++a) {
            cell *= box.hi[a]-box.lo[a];
            outside |= box.lo[a] >= 0.8125 || box.hi[a] <= -0.8125;
            touches &= box.lo[a] <= 0.85 && box.hi[a] >= -0.85;
        }
        check(outside && bg.topBlock[k] == unsigned(touches), "wrong shell boundary or Top owner");
        if (touches) check(data.levels[i] == 5, "mixed-face propagation stopped early");
        volume += cell;
        top += bg.topBlock[k] != 0;
    }
    check(times.partialSplits > 0, "expected mixed-face repair");
    // Splitting one ring at a time takes 26 complete partitions. Allow
    // several batches because balance exposes new levels around the corners.
    check(times.partitions <= 16, "mixed-face repair failed to batch neighboring splits");
    check(top == 28*28*28 - 26*26*26, "incorrect Top shell count");
    check(volume == 64 - 1.625*1.625*1.625, "wrong fluid volume after face repair");
    check(tree.leafCount() == 23136 && bg.leaves.size() == 18104, "unexpected shell refinement");
}

void verifyRegion() {
    octree::OcTreeData tree({{-2,-2,-2},{2,2,2}}, {1,1,1});
    // With r=0.78 the hole boundary is x=0.75 at both L4 and L5.
    // Otherwise repairing partially covered faces can propagate around a flat shell.
    const auto region = refine::RefineRegion::box({{0.76,-0.2,-0.2},{0.8,0.2,0.2}}, 5,
                                                   refine::RefineMode::Surface);
    const auto bg = overset::generate(tree, {shell(0,0.35,0.78)}, {{1.8,1.8,1.8}}, {5}, nullptr, {region});
    const auto data = tree.download();
    unsigned refined = 0, coarse = 0;
    for (std::size_t k = 0; k < bg.leaves.size(); ++k) {
        if (!bg.topBlock[k]) continue;
        const auto i = bg.leaves[k];
        const auto box = octree::cellBox(tree.grid(), data.codes[i], data.levels[i]);
        if (box.hi[0] >= 0.76 && box.lo[1] <= 0.2 && box.hi[1] >= -0.2 &&
            box.lo[2] <= 0.2 && box.hi[2] >= -0.2) {
            check(data.levels[i] == 5, "surface region missed a Top leaf");
            ++refined;
        }
        if (box.hi[0] < 0 && data.levels[i] < 5) ++coarse;
    }
    check(refined && coarse, "surface refinement must stay local");
}

template<class F>
void mustFail(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid OverSet input accepted");
}
}

int main() {
    try {
#ifdef ARBORMESH_FOUNDATION_EXPORT
        verifyDmh();
        verifyRepair();
#endif
        verify({shell(0)});
        verifyRegion();
        verifyPartialFaces();
        verifyNarrowOverlap();
        verify({shell(-1.25), shell(1.25)});
        // A single Top inside another shell is removed. Cells at the
        // intersection of two Top surfaces are retained exactly once.
        verify({shell(-0.72), shell(0.72)});
        auto run = [](const overset::Block& b, double seed, unsigned extra) {
            octree::OcTreeData tree({{-2,-2,-2},{2,2,2}}, {1,1,1});
            return overset::generate(tree, {b}, {{seed,0,0}}, {2,extra});
        };
        auto missing = shell(0);
        missing.top = {};
        mustFail([&] { run(missing, 1.75, 0); });
        mustFail([&] { run(shell(0), 0.8, 0); });
        mustFail([&] { run(shell(0,0.35,0.46), 1.75, 0); });
        check(run(shell(0,0.35,0.46), 1.75, 4).mesh.cellCount() > 0, "extra level failed");
        std::cout << "OverSet hole and ownership checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
