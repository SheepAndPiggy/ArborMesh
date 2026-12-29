#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "RefineRegion.hpp"
#include "RootSpacing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using octree::GridGeometry;
using octree::Level;
using octree::MortonCode;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Closed box surface made of 12 triangles.
mesh::Geometry boxSurface(const double lo[3], const double hi[3]) {
    mesh::Geometry g;
    for (int k = 0; k < 8; ++k) {
        g.positions.push_back({
            (k & 1) ? hi[0] : lo[0],
            (k & 2) ? hi[1] : lo[1],
            (k & 4) ? hi[2] : lo[2],
        });
    }
    const mesh::VertexID quads[6][4] = {
        {0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
        {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5},
    };
    for (const auto& q : quads) {
        g.triangles.push_back({q[0], q[1], q[2]});
        g.triangles.push_back({q[0], q[2], q[3]});
    }
    return g;
}

std::vector<surface::TriangleD> hostTriangles(const mesh::Geometry& g) {
    std::vector<surface::TriangleD> out;
    for (const mesh::Triangle& t : g.triangles) {
        surface::TriangleD tri;
        const mesh::VertexID ids[3] = {t.v0, t.v1, t.v2};
        for (int k = 0; k < 3; ++k) {
            tri.v[k][0] = g.positions[ids[k]].x;
            tri.v[k][1] = g.positions[ids[k]].y;
            tri.v[k][2] = g.positions[ids[k]].z;
        }
        out.push_back(tri);
    }
    return out;
}

// Leaves are aligned, strictly ordered, inside the domain, non-overlapping
// and their volumes add up to the domain: together a complete partition.
void checkPartition(const GridGeometry& grid, const octree::OcTreeHostData& h) {
    const std::size_t n = h.codes.size();
    check(n == h.levels.size() && n == h.flags.size(), "leaf arrays differ in size");
    long double volume = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        const Level level = h.levels[i];
        check(level <= grid.unitLevel, "leaf level exceeds unit level");
        const MortonCode last = octree::lastDescendant(grid, h.codes[i], level);
        check((h.codes[i] & (last - h.codes[i])) == 0, "leaf code is not aligned");
        if (i + 1 < n) {
            check(h.codes[i + 1] > last, "leaves overlap or are unsorted");
        }
        std::uint32_t u[3];
        morton::decode(h.codes[i], u[0], u[1], u[2]);
        const std::uint32_t size = octree::cellUnits(grid, level);
        for (int a = 0; a < 3; ++a) {
            check(u[a] + size <= grid.unitCount[a], "leaf lies outside the domain");
        }
        volume += static_cast<long double>(size) * size * size;
    }
    const long double expected = static_cast<long double>(grid.unitCount[0]) *
                                 grid.unitCount[1] * grid.unitCount[2];
    check(volume == expected, "leaves do not cover the domain");
}

std::size_t findLeaf(const std::vector<MortonCode>& codes, MortonCode p) {
    return static_cast<std::size_t>(
        std::upper_bound(codes.begin(), codes.end(), p) - codes.begin()
    ) - 1;
}

// Independent face 2:1 audit: probes the face centers instead of the min
// corner used by the GPU kernel.
std::size_t countBalanceViolations(const GridGeometry& grid, const octree::OcTreeHostData& h) {
    std::size_t violations = 0;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        std::uint32_t u[3];
        morton::decode(h.codes[i], u[0], u[1], u[2]);
        const std::uint32_t size = octree::cellUnits(grid, h.levels[i]);
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = 0; side < 2; ++side) {
                std::uint32_t p[3];
                for (int a = 0; a < 3; ++a) {
                    p[a] = u[a] + size / 2;
                }
                if (side == 0) {
                    if (u[axis] == 0) continue;
                    p[axis] = u[axis] - 1;
                } else {
                    if (u[axis] + size >= grid.unitCount[axis]) continue;
                    p[axis] = u[axis] + size;
                }
                const std::size_t j = findLeaf(h.codes, morton::encode(p[0], p[1], p[2]));
                const int diff = static_cast<int>(h.levels[i]) - static_cast<int>(h.levels[j]);
                if (diff > 1 || diff < -1) {
                    ++violations;
                }
            }
        }
    }
    return violations;
}

void testBaseGrid() {
    for (double extent:{1.,2.,3.141592653589793,1.e-35,1.e35}) {
        for (unsigned n=1;n<4096;++n) {
            const auto step=mesh::rootSpacing(extent,n);
            check(std::floor(extent/step)==n,"requested root count lost to rounding");
        }
    }
    // Anisotropic roots: 3 x 4 x 4 roots of size 1 x 0.5 x 0.25.
    const octree::Domain domain{{-1.0, 0.0, 2.0}, {2.0, 2.0, 3.0}};
    octree::OcTreeData tree(domain, {1.0, 0.5, 0.25});
    const GridGeometry& grid = tree.grid();
    check(grid.rootCount[0] == 3 && grid.rootCount[1] == 4 && grid.rootCount[2] == 4,
          "root counts are wrong");
    check(grid.unitLevel == octree::kBaseLevel + morton::kBitsPerAxis - 2, "unit level is wrong");
    check(tree.leafCount() == 48, "base grid leaf count is wrong");
    const octree::OcTreeHostData h = tree.download();
    checkPartition(grid, h);

    for (const octree::Level level : h.levels) {
        check(level == octree::kBaseLevel, "base grid cells must be level 1");
    }
    const surface::BoxD last = octree::cellBox(grid, h.codes.back(), octree::kBaseLevel);
    check(std::abs(last.hi[0] - 2.0) < 1e-12 && std::abs(last.hi[1] - 2.0) < 1e-12 &&
              std::abs(last.hi[2] - 3.0) < 1e-12,
          "base grid does not end on the domain max corner");
    const surface::BoxD first = octree::cellBox(grid, h.codes.front(), octree::kBaseLevel);
    check(std::abs((first.hi[0] - first.lo[0]) - 1.0) < 1e-12 &&
              std::abs((first.hi[1] - first.lo[1]) - 0.5) < 1e-12 &&
              std::abs((first.hi[2] - first.lo[2]) - 0.25) < 1e-12,
          "root cell size is wrong");

    // Foundation convertDx: count = floor(extent / d) >= 1, split evenly.
    // x: 3 / 0.7 -> 4 cells of 0.75; y: 2 / 0.6 -> 3 cells of 2/3;
    // z: 1 / 5 -> 1 cell of 1 (larger than the domain falls back to one cell).
    octree::OcTreeData uneven(domain, {0.7, 0.6, 5.0});
    const GridGeometry& g2 = uneven.grid();
    check(g2.rootCount[0] == 4 && g2.rootCount[1] == 3 && g2.rootCount[2] == 1,
          "floor-based base cell counts are wrong");
    check(std::abs(g2.rootSize[0] - 0.75) < 1e-15 && std::abs(g2.rootSize[1] - 2.0 / 3.0) < 1e-15 &&
              std::abs(g2.rootSize[2] - 1.0) < 1e-15,
          "even split of the extent is wrong");
    check(uneven.leafCount() == 12, "uneven base grid leaf count is wrong");
    const octree::OcTreeHostData h2 = uneven.download();
    checkPartition(g2, h2);
    const surface::BoxD end2 = octree::cellBox(g2, h2.codes.back(), octree::kBaseLevel);
    check(std::abs(end2.hi[0] - 2.0) < 1e-12 && std::abs(end2.hi[1] - 2.0) < 1e-12 &&
              std::abs(end2.hi[2] - 3.0) < 1e-12,
          "uneven base grid does not end on the domain max corner");

    bool threw = false;
    try {
        octree::OcTreeData bad(domain, {-1.0, 0.5, 0.25});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a non-positive base size must be rejected");
}

void testOversetGrid() {
    octree::OcTreeData tree;
    const octree::Domain domain{{-2.0, 0.0, 0.0}, {3.5, 5.4, 5.3}};
    tree.buildOversetGrid(domain, {1.0, 1.0, 1.0});
    const auto& grid = tree.grid();
    const auto units = octree::unitsPerRoot(grid);
    const auto h = tree.download();
    checkPartition(grid, h);
    check(grid.rootCount[0] == 6 && grid.rootCount[1] == 5 && grid.rootCount[2] == 5,
          "OverSet half-step root counts");
    check(std::abs(grid.maxRootSize() - 1.2) < 1e-14, "OverSet longest boundary root");
    check(std::abs(octree::longestEdge(grid, 0, 2) - 0.6) < 1e-14,
          "OverSet boundary child size");
    check(octree::longestEdge(grid, morton::encode(units, units, units), 2) == 0.5,
          "OverSet interior child used the largest boundary width");
    const double first[] = {0.5, 1.2, 1.15};
    const double last[] = {1.0, 1.2, 1.15};
    for (int a = 0; a < 3; ++a) {
        for (unsigned i = 0; i < grid.rootCount[a]; ++i) {
            const auto u = i * units;
            const double lo = octree::worldCoordinate(grid, a, u);
            const double hi = octree::worldCoordinate(grid, a, u + units);
            const double width = i == 0 ? first[a] : i + 1 == grid.rootCount[a] ? last[a] : 1.0;
            check(std::abs(hi - lo - width) < 1e-14, "OverSet incorrect boundary or interior width");
            for (unsigned p : {u, u + 1, u + units / 2, u + units - 1, u + units}) {
                const double x = octree::worldCoordinate(grid, a, p);
                check(octree::unitCoordinate(grid, a, x) == p, "OverSet lattice round trip");
            }
            const double x = lo + 0.25 * width / units;
            check(std::abs(octree::unitCoordinate(grid, a, x) - u - 0.25) < 1e-8,
                  "OverSet inverse lost fractional units");
        }
    }
    check(h.codes[tree.locateSeed({-1.5, 1.1, 1.1})] == morton::encode(units, 0, 0),
          "OverSet seed at low-end root boundary");
    const auto end = tree.locateSeed(domain.max);
    const auto box = octree::cellBox(grid, h.codes[end], h.levels[end]);
    check(box.hi[0] == 3.5 && box.hi[1] == 5.4 && box.hi[2] == 5.3, "OverSet domain max");
    tree.classifyZones(domain.min);
    const auto volume = octree::toVolumeMesh(tree);
    const auto& data = volume.data();
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const auto cell = octree::cellBox(grid, h.codes[i], h.levels[i]);
        for (int a = 0; a < 3; ++a) {
            check(std::abs(data.points[3 * data.connectivity[8 * i] + a] - cell.lo[a]) < 1e-14,
                  "OverSet exported corner disagrees with cell box");
        }
    }

    tree.buildOversetGrid({{0, 0, 0}, {0.3, 1.4, 0.2}}, {0.1, 1.0, 1.0});
    check(grid.rootCount[0] == 3 && grid.rootCount[1] == 1 && grid.rootCount[2] == 1,
          "OverSet decimal multiple or single-root count");
    check(grid.maxRootSize() == 1.4 && grid.rootSize[2] == 0.2, "OverSet single-root widths");
    tree.buildBaseGrid(domain, {1.0, 1.0, 1.0});
    check(grid.rootCount[0] == 5 && grid.maxRootSize() == 1.1,
          "IBM rebuild retained OverSet layout");
}

void testCutNeighborBalance() {
    const octree::Domain domain{{0.0, 0.0, 0.0}, {2.0, 2.0, 2.0}};
    const double lo[3] = {0.8, 0.8, 0.8};
    const double hi[3] = {0.9, 0.9, 0.9};
    const surface::SurfaceData surface(boxSurface(lo, hi));
    octree::OcTreeData tree(domain, {1.0, 1.0, 1.0});
    check(tree.refineToSurface(surface, 2).surfaceLeafCount == 1,
          "fixture must have one level-2 CUT leaf");
    const auto stats = tree.balance();
    const auto h = tree.download();
    const auto& grid = tree.grid();
    const auto unit = octree::unitsPerRoot(grid);
    const auto levelAtRoot = [&](unsigned x, unsigned y, unsigned z) {
        return h.levels[findLeaf(h.codes, morton::encode(x * unit, y * unit, z * unit))];
    };
    check(levelAtRoot(1, 0, 0) == 2, "coarser face neighbor of a CUT leaf was not split");
    check(levelAtRoot(1, 1, 0) == 2, "coarser edge-only neighbor of a CUT leaf was not split");
    check(levelAtRoot(1, 1, 1) == 1, "corner-only neighbor of a CUT leaf was split");
    check(stats.splitCount == 6 && h.codes.size() == 57, "unexpected level-2 CUT balance splits");
    checkPartition(grid, h);
    check(tree.balance().splitCount == 0, "CUT balance is not idempotent");

    tree.buildOversetGrid(domain, {1.0, 1.0, 1.0});
    tree.refineToSurface(surface, 2);
    check(tree.balance().splitCount == 3, "OverSet should only split the three face neighbors");
    const auto os = tree.download();
    check(os.levels[findLeaf(os.codes, morton::encode(unit, 0, 0))] == 2,
          "OverSet left a face neighbor too coarse");
    check(os.levels[findLeaf(os.codes, morton::encode(unit, unit, 0))] == 1,
          "OverSet split an edge-only neighbor");
    tree.refineToSurface(surface, 5);
    tree.balance();
    check(countBalanceViolations(grid, tree.download()) == 0, "OverSet face 2:1 balance");
    check(tree.balance().splitCount == 0, "OverSet balance is not idempotent");
}

void testSplitFamilies() {
    // Include a partial last block, an empty block, pairs across block
    // boundaries, arbitrary nonzero marks, and a dense second generation.
    octree::OcTreeData tree({{0,0,0},{513,1,1}},{1,1,1});
    std::vector<std::uint8_t> flags(tree.leafCount());
    for (unsigned i=0;i<flags.size();++i) flags[i]=i%2 ? octree::LeafSurface : octree::LeafNone;
    gpu::check(cudaMemcpy(tree.deviceFlags(),flags.data(),flags.size(),cudaMemcpyHostToDevice),
               "initialize parent flags");
    for (int round=0;round<4;++round) {
        const auto before=tree.download();
        std::vector<std::uint8_t> marks(before.codes.size());
        for (unsigned i=0;i<marks.size();++i) {
            if (round==0 && (i==256 || i==511 || i==512)) marks[i]=255;
            if (round==1 && (i%9==0 || i==255 || i==256)) marks[i]=2;
            if (round==2) marks[i]=1;
        }
        gpu::DeviceArray<std::uint8_t> device;
        device.upload(marks);
        const auto splits=tree.splitLeaves(device.data());
        const auto after=tree.download();
        checkPartition(tree.grid(),after);
        std::size_t out=0;
        for (unsigned i=0;i<marks.size();++i) {
            const auto code=before.codes[i];
            const auto k=before.levels[i];
            for (unsigned c=0;c<(marks[i] ? 8u : 1u);++c,++out) {
                const auto expected=marks[i] ? octree::childCode(tree.grid(),code,k,c) : code;
                const auto f=marks[i] ? octree::LeafFresh|octree::LeafPending|
                    (before.flags[i]&octree::LeafSurface) : before.flags[i];
                check(after.codes.at(out)==expected && after.levels[out]==k+(marks[i]!=0) &&
                      after.flags[out]==f,"wrong child ordering, depth, or inherited flags");
            }
        }
        check(out==after.codes.size() && out==marks.size()+7*splits,"wrong family count");
    }
}

void testDepthLimit() {
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{1,1,1});
    bool rejected=false;
    try {tree.splitLeaves(nullptr);} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && tree.leafCount()==1,"accepted a missing split mask");
    gpu::DeviceArray<std::uint8_t> device;
    for (unsigned k=1;k<tree.grid().unitLevel;++k) {
        std::vector<std::uint8_t> mask(tree.leafCount());
        mask.front()=255;
        device.upload(mask);
        check(tree.splitLeaves(device.data())==1,"valid split at depth limit");
    }
    const auto before=tree.download();
    check(before.levels.front()==tree.grid().unitLevel,"did not reach depth limit");
    std::vector<std::uint8_t> mask(tree.leafCount());
    mask.at(0)=mask.at(mask.size()-1)=1;
    device.upload(mask);
    rejected=false;
    try {tree.splitLeaves(device.data());} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"accepted a split beyond the Morton limit");
    const auto after=tree.download();
    check(before.codes==after.codes && before.levels==after.levels && before.flags==after.flags,
          "invalid split modified the tree");
    mask.front()=0;
    device.upload(mask);
    check(tree.splitLeaves(device.data())==1,"unmarked maximum-depth leaf prevented another split");
    checkPartition(tree.grid(),tree.download());
}

void testCutLayers(unsigned layers, bool overset=false) {
    const double lo[3] = {0.31, 0.32, 0.33};
    const double hi[3] = {0.69, 0.68, 0.67};
    const auto geometry = boxSurface(lo, hi);
    const surface::SurfaceData surface(geometry);
    octree::OcTreeData tree({{0, 0, 0}, {1, 1, 1}}, {0.5, 0.5, 0.5});
    if (overset) tree.buildOversetGrid({{0,0,0},{1.08,1.01,1.04}},{.5,.5,.5});
    tree.refineToSurface(surface, 3);
    tree.balance();
    refine::applyRefineRegions(tree, surface, {refine::RefineRegion::box(
        {{0.25, 0.25, 0.25}, {0.4, 0.45, 0.45}}, 4, refine::RefineMode::Volume)});
    tree.classifyZones({0.01, 0.01, 0.01});
    const auto before = tree.download();
    const auto stats = tree.refineCutLayers(surface, layers);
    const auto after = tree.download();
    checkPartition(tree.grid(), after);
    check(stats.leafCount == after.codes.size(), "CUT layer leaf count");
    check(after.codes.size() == before.codes.size() + 7 * stats.splitCount, "CUT layer split count");
    if (layers == 0) {
        check(before.codes == after.codes && before.levels == after.levels, "zero CUT layers modified tree");
        check(tree.hasZones(), "zero CUT layers invalidated zones");
        return;
    }
    check(!tree.hasZones(), "CUT layers retained stale zones");
    check(countBalanceViolations(tree.grid(), after) == 0, "CUT layers broke face balance");
    const auto triangles = hostTriangles(geometry);
    std::vector<surface::BoxD> boxes;
    for (std::size_t i = 0; i < after.codes.size(); ++i) {
        boxes.push_back(octree::cellBox(tree.grid(), after.codes[i], after.levels[i]));
        bool hit = false;
        for (const auto& tri : triangles) hit |= surface::triangleIntersectsBox(tri, boxes.back());
        check(hit == bool(after.flags[i] & octree::LeafSurface), "CUT layer surface flags");
    }
    std::vector<std::vector<std::size_t>> neighbors(boxes.size());
    for (std::size_t i = 0; i < boxes.size(); ++i) for (std::size_t j = 0; j < i; ++j) {
        int touching = 0, overlapping = 0;
        for (int a = 0; a < 3; ++a) {
            touching += boxes[i].lo[a] == boxes[j].hi[a] || boxes[j].lo[a] == boxes[i].hi[a];
            overlapping += boxes[i].lo[a] < boxes[j].hi[a] && boxes[j].lo[a] < boxes[i].hi[a];
        }
        if (touching == 1 && overlapping == 2) {
            neighbors[i].push_back(j); neighbors[j].push_back(i);
        }
        if (touching >= 1 && touching <= (overset ? 1 : 2) && touching + overlapping == 3) {
            if (after.flags[i] & octree::LeafSurface) check(after.levels[j] >= after.levels[i], "CUT neighbor too coarse");
            if (after.flags[j] & octree::LeafSurface) check(after.levels[i] >= after.levels[j], "CUT neighbor too coarse");
        }
    }
    std::vector<unsigned> required(after.codes.size(), 0);
    for (std::size_t i = 0; i < required.size(); ++i) {
        if (after.flags[i] & octree::LeafSurface) required[i] = after.levels[i];
    }
    for (unsigned step = 0; step < layers; ++step) {
        auto next = required;
        for (std::size_t i = 0; i < required.size(); ++i) {
            for (auto j : neighbors[i]) next[i] = std::max(next[i], required[j]);
        }
        required.swap(next);
    }
    for (std::size_t i = 0; i < required.size(); ++i) check(after.levels[i] >= required[i], "N-layer CUT constraint violated");
    for (std::size_t i = 0; i < before.codes.size(); ++i) {
        const auto j = findLeaf(after.codes, before.codes[i]);
        check(after.levels[j] >= before.levels[i], "CUT layers coarsened existing cells");
    }
    check(tree.refineCutLayers(surface, layers).splitCount == 0, "CUT layers not idempotent");
    const auto zones = tree.classifyZones({0.01, 0.01, 0.01});
    check(zones.fluidCount && zones.cutCount && zones.geomCount, "CUT layers lost a zone");
}

void testRefineAndBalance(Level target) {
    const octree::Domain domain{{0.0, 0.0, 0.0}, {4.0, 3.0, 2.0}};
    const mesh::Vec3d rootSize{2.0, 1.0, 0.5};  // 2 x 3 x 4 anisotropic roots
    const double lo[3] = {1.1371, 0.8123, 0.4317};
    const double hi[3] = {2.6519, 2.1377, 1.3911};
    const mesh::Geometry geometry = boxSurface(lo, hi);

    surface::SurfaceData surfaceData(geometry);
    octree::OcTreeData tree(domain, rootSize);
    const octree::RefineStats refine = tree.refineToSurface(surfaceData, target);
    const GridGeometry& grid = tree.grid();

    octree::OcTreeHostData h = tree.download();
    checkPartition(grid, h);
    check(refine.leafCount == h.codes.size(), "refine leaf count is wrong");

    const std::vector<surface::TriangleD> triangles = hostTriangles(geometry);
    std::size_t surfaceLeaves = 0;
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        const surface::BoxD box = octree::cellBox(grid, h.codes[i], h.levels[i]);
        bool hit = false;
        for (const surface::TriangleD& tri : triangles) {
            hit = hit || surface::triangleIntersectsBox(tri, box);
        }
        const bool flagged = (h.flags[i] & octree::LeafSurface) != 0;
        check(hit == flagged, "surface flag disagrees with brute force at leaf " + std::to_string(i));
        check(h.levels[i] <= target, "leaf refined beyond the target level");
        if (hit) {
            check(h.levels[i] == target, "surface leaf has not reached the target level");
            ++surfaceLeaves;
        }
    }
    check(surfaceLeaves == refine.surfaceLeafCount && surfaceLeaves > 0, "surface leaf count is wrong");
    const std::size_t before = countBalanceViolations(grid, h);

    const octree::BalanceStats balance = tree.balance();
    const octree::OcTreeHostData b = tree.download();
    checkPartition(grid, b);
    check(countBalanceViolations(grid, b) == 0, "tree is not face 2:1 balanced");
    check(balance.leafCount == b.codes.size(), "balance leaf count is wrong");
    check(b.codes.size() == h.codes.size() + 7 * balance.splitCount, "balance split count is wrong");

    // Balancing only splits: surface leaves and their flags are untouched.
    std::size_t kept = 0;
    for (std::size_t i = 0; i < b.codes.size(); ++i) {
        check(b.levels[i] <= target, "balance refined beyond the target level");
        if (b.flags[i] & octree::LeafSurface) {
            ++kept;
        }
    }
    check(kept == surfaceLeaves, "balance changed the surface leaves");
    // A second pass must be a no-op.
    check(tree.balance().splitCount == 0, "second balance pass split leaves");

    std::cout << "  level " << int(target) << ": refine " << refine.iterations
              << " iterations, " << h.codes.size() << " leaves (" << surfaceLeaves
              << " surface, " << before << " face violations); balance "
              << balance.rounds << " rounds, " << balance.splitCount << " splits, "
              << b.codes.size() << " leaves\n";
}

}  // namespace

int main() {
    try {
        testBaseGrid();
        testOversetGrid();
        testCutNeighborBalance();
        testSplitFamilies();
        testDepthLimit();
        for (unsigned layers : {0u, 1u, 2u, 3u, 5u}) {
            testCutLayers(layers);
            testCutLayers(layers,true);
        }
        for (const Level target : {Level{1}, Level{2}, Level{4}, Level{7}}) {
            testRefineAndBalance(target);
        }
    } catch (const std::exception& error) {
        std::cerr << "octree_data_test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "octree_data_test passed\n";
    return 0;
}
