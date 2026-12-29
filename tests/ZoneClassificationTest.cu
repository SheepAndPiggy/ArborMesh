#include "OcTreeData.hpp"
#include "OcTreeVtuWriter.hpp"
#include "VolumeMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using octree::GridGeometry;
using octree::MortonCode;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Appends a closed box surface (12 triangles) to g.
void addBox(mesh::Geometry& g, const double lo[3], const double hi[3]) {
    const auto base = static_cast<mesh::VertexID>(g.positions.size());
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
        g.triangles.push_back({base + q[0], base + q[1], base + q[2]});
        g.triangles.push_back({base + q[0], base + q[2], base + q[3]});
    }
}

std::size_t findLeaf(const std::vector<MortonCode>& codes, MortonCode p) {
    return static_cast<std::size_t>(
        std::upper_bound(codes.begin(), codes.end(), p) - codes.begin()
    ) - 1;
}

// CPU reference: flood from the seed leaf over face-adjacent non-cut leaves.
// Face contacts are found by sampling the +side face of every leaf on the
// grid of the finest leaf size, which hits every neighbor touching the face
// (independent of the single-probe GPU method).
std::vector<std::uint8_t> referenceZones(
    const GridGeometry& grid,
    const octree::OcTreeHostData& h,
    std::size_t seedLeaf
) {
    const std::size_t n = h.codes.size();
    octree::Level finest = 0;
    for (const octree::Level level : h.levels) {
        finest = std::max(finest, level);
    }
    const std::uint32_t step = octree::cellUnits(grid, finest);
    std::vector<std::vector<std::size_t>> adjacency(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t u[3];
        morton::decode(h.codes[i], u[0], u[1], u[2]);
        const std::uint32_t s = octree::cellUnits(grid, h.levels[i]);
        for (int axis = 0; axis < 3; ++axis) {
            if (u[axis] + s >= grid.unitCount[axis]) {
                continue;  // only the +side; adjacency is made symmetric below
            }
            const int a = (axis + 1) % 3;
            const int b = (axis + 2) % 3;
            std::size_t last = n;
            for (std::uint32_t da = 0; da < s; da += step) {
                for (std::uint32_t db = 0; db < s; db += step) {
                    std::uint32_t p[3];
                    p[axis] = u[axis] + s;
                    p[a] = u[a] + da;
                    p[b] = u[b] + db;
                    const std::size_t j = findLeaf(h.codes, morton::encode(p[0], p[1], p[2]));
                    if (j != last) {
                        adjacency[i].push_back(j);
                        adjacency[j].push_back(i);
                        last = j;
                    }
                }
            }
        }
    }
    std::vector<std::uint8_t> zone(n, mesh::GEOM_ZONE);
    for (std::size_t i = 0; i < n; ++i) {
        if (h.flags[i] & octree::LeafSurface) {
            zone[i] = mesh::CUT_ZONE;
        }
    }
    std::vector<std::size_t> queue{seedLeaf};
    zone[seedLeaf] = mesh::FLUID_ZONE;
    while (!queue.empty()) {
        const std::size_t i = queue.back();
        queue.pop_back();
        for (const std::size_t j : adjacency[i]) {
            if (zone[j] == mesh::GEOM_ZONE) {
                zone[j] = mesh::FLUID_ZONE;
                queue.push_back(j);
            }
        }
    }
    return zone;
}

struct Case {
    const char* name;
    std::vector<std::pair<std::array<double, 3>, std::array<double, 3>>> boxes;
    mesh::Vec3d seed;
    octree::Level target;
};

void runCase(const Case& c, const std::filesystem::path& outDir) {
    const octree::Domain domain{{0.0, 0.0, 0.0}, {4.0, 3.0, 2.0}};
    const mesh::Vec3d rootSize{2.0, 1.0, 0.5};
    mesh::Geometry geometry;
    for (const auto& box : c.boxes) {
        addBox(geometry, box.first.data(), box.second.data());
    }
    surface::SurfaceData surfaceData(geometry);
    octree::OcTreeData tree(domain, rootSize);
    tree.refineToSurface(surfaceData, c.target);
    tree.balance();
    const octree::ZoneStats stats = tree.classifyZones(c.seed);
    check(tree.hasZones(), "zones not marked valid");

    const octree::OcTreeHostData h = tree.download();
    const GridGeometry& grid = tree.grid();
    check(h.zones.size() == h.codes.size(), "zone array has the wrong size");

    // Seed leaf on the host.
    const double p[3] = {c.seed.x, c.seed.y, c.seed.z};
    std::uint32_t u[3];
    for (int a = 0; a < 3; ++a) {
        u[a] = static_cast<std::uint32_t>(
            (p[a] - grid.origin[a]) / (grid.rootSize[a] / double(octree::unitsPerRoot(grid)))
        );
    }
    const std::size_t seedLeaf = findLeaf(h.codes, morton::encode(u[0], u[1], u[2]));
    const std::vector<std::uint8_t> expected = referenceZones(grid, h, seedLeaf);

    std::size_t counts[3] = {0, 0, 0};
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        check(h.zones[i] == expected[i],
              std::string(c.name) + ": zone differs from the CPU flood at leaf " + std::to_string(i));
        ++counts[h.zones[i]];
    }
    check(counts[mesh::FLUID_ZONE] == stats.fluidCount &&
              counts[mesh::CUT_ZONE] == stats.cutCount &&
              counts[mesh::GEOM_ZONE] == stats.geomCount,
          std::string(c.name) + ": zone counts are wrong");
    check(stats.fluidCount > 0 && stats.cutCount > 0 && stats.geomCount > 0,
          std::string(c.name) + ": every zone must be present");

    // With the seed outside every box, a non-cut leaf is fluid exactly when
    // its center lies outside all boxes; anything enclosed by a shell (also
    // the cavity of a hollow box) is not reachable from the seed.
    for (std::size_t i = 0; i < h.codes.size(); ++i) {
        if (h.zones[i] == mesh::CUT_ZONE) {
            continue;
        }
        const surface::BoxD box = octree::cellBox(grid, h.codes[i], h.levels[i]);
        int inside = 0;
        for (const auto& b : c.boxes) {
            bool in = true;
            for (int a = 0; a < 3; ++a) {
                const double m = 0.5 * (box.lo[a] + box.hi[a]);
                in = in && m > b.first[a] && m < b.second[a];
            }
            inside += in ? 1 : 0;
        }
        const std::uint8_t geometric = inside > 0 ? mesh::GEOM_ZONE : mesh::FLUID_ZONE;
        check(h.zones[i] == geometric, std::string(c.name) + ": zone contradicts the geometry");
    }

    // Host volume mesh: zones, parts and the six domain boundaries.
    const mesh::VolumeMesh volume = octree::toVolumeMesh(tree);
    check(volume.cellCount() == h.codes.size(), "volume mesh cell count is wrong");
    std::size_t partCells = 0;
    for (int z = 0; z < mesh::kZoneCount; ++z) {
        const mesh::VolumeMesh part = volume.extractZone(static_cast<mesh::Zone>(z));
        check(part.cellCount() == counts[z], "extracted zone has the wrong cell count");
        partCells += part.cellCount();
    }
    check(partCells == volume.cellCount(), "zones do not partition the mesh");

    const double extent[3] = {4.0, 3.0, 2.0};
    for (int b = 0; b < mesh::kDomainBoundaryCount; ++b) {
        const auto boundary = static_cast<mesh::DomainBoundary>(b);
        const mesh::BoundaryPatch patch = volume.extractBoundary(boundary);
        const int axis = b / 2;
        const double plane = (b % 2 == 0) ? 0.0 : extent[axis];
        double area = 0.0;
        for (std::size_t f = 0; f < patch.faceCount(); ++f) {
            double lo[3] = {1e300, 1e300, 1e300};
            double hi[3] = {-1e300, -1e300, -1e300};
            for (int k = 0; k < 4; ++k) {
                const std::size_t id = static_cast<std::size_t>(patch.quads[4 * f + k]);
                for (int a = 0; a < 3; ++a) {
                    lo[a] = std::min(lo[a], patch.points[3 * id + a]);
                    hi[a] = std::max(hi[a], patch.points[3 * id + a]);
                }
            }
            check(std::abs(lo[axis] - plane) < 1e-12 && std::abs(hi[axis] - plane) < 1e-12,
                  "boundary face is not on its domain plane");
            area += (hi[(axis + 1) % 3] - lo[(axis + 1) % 3]) * (hi[(axis + 2) % 3] - lo[(axis + 2) % 3]);
            check(patch.zone[f] == mesh::FLUID_ZONE, "a boundary face should belong to the fluid");
        }
        const double expectedArea = extent[(axis + 1) % 3] * extent[(axis + 2) % 3];
        check(std::abs(area - expectedArea) < 1e-9,
              "domain boundary " + patch.name + " is not fully covered");
    }

    const std::vector<std::string> written = volume.writeParts((outDir / c.name).string());
    check(written.size() == 9, "writeParts should write 3 zones and 6 boundaries");
    for (const std::string& path : written) {
        check(std::filesystem::file_size(path) > 0, "empty part file " + path);
    }

    std::cout << "  " << c.name << ": " << h.codes.size() << " leaves, fluid "
              << stats.fluidCount << ", cut " << stats.cutCount << ", geom "
              << stats.geomCount << ", components " << stats.componentCount << "\n";
}

void testSeedErrors() {
    const octree::Domain domain{{0.0, 0.0, 0.0}, {4.0, 3.0, 2.0}};
    mesh::Geometry geometry;
    const double lo[3] = {1.1371, 0.8123, 0.4317};
    const double hi[3] = {2.6519, 2.1377, 1.3911};
    addBox(geometry, lo, hi);
    surface::SurfaceData surfaceData(geometry);
    octree::OcTreeData tree(domain, {2.0, 1.0, 0.5});
    tree.refineToSurface(surfaceData, 4);
    tree.balance();

    bool outside = false;
    try {
        tree.classifyZones({5.0, 0.1, 0.1});
    } catch (const std::invalid_argument&) {
        outside = true;
    }
    check(outside, "a seed outside the domain must be rejected");

    bool onSurface = false;
    try {
        tree.classifyZones({lo[0], 1.5, 1.0});
    } catch (const std::invalid_argument&) {
        onSurface = true;
    }
    check(onSurface, "a seed in a cut cell must be rejected");
    check(!tree.hasZones(), "failed classification must not mark zones valid");
    const mesh::Vec3d valid[]={{2.,1.5,1.},{.05,.05,.05},{2.,1.5,1.}};
    const auto stats=tree.classifyZonesFromSeeds(valid);
    check(stats.componentCount==2 && !stats.geomCount && stats.fluidCount &&
          stats.cutCount+stats.fluidCount==tree.leafCount(),"three seeds selecting two components");
    const auto prior=tree.download();
    const mesh::Vec3d invalid[]={{.05,.05,.05},{lo[0],1.5,1.}};
    for (auto seeds:{std::span<const mesh::Vec3d>{},std::span<const mesh::Vec3d>(invalid,2)}) {
        bool failed=false;
        try {tree.classifyZonesFromSeeds(seeds);}
        catch (const std::invalid_argument&) {failed=true;}
        check(failed && tree.download().zones==prior.zones,"failed selection damaged valid 3D zones");
    }
    check(tree.classifyZones(valid[1]).geomCount>0,"selection leaked into next call");
}

}  // namespace

int main() {
    try {
        const std::filesystem::path outDir =
            std::filesystem::temp_directory_path() / "arbormesh_zone_test";
        std::filesystem::create_directories(outDir);

        // Seed outside a solid box.
        runCase({"box_outside_seed", {{{1.1371, 0.8123, 0.4317}, {2.6519, 2.1377, 1.3911}}},
                 {0.05, 0.05, 0.05}, 6},
                outDir);
        // Hollow box (outer and inner shell): both the gap between the shells
        // and the inner cavity are cut off from the seed, so both are geometry.
        runCase({"hollow_box",
                 {{{0.6137, 0.4211, 0.3119}, {3.3913, 2.5791, 1.6873}},
                  {{1.2177, 0.9013, 0.6421}, {2.7719, 2.0977, 1.3613}}},
                 {0.05, 0.05, 0.05}, 6},
                outDir);
        testSeedErrors();
    } catch (const std::exception& error) {
        std::cerr << "zone_classification_test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "zone_classification_test passed\n";
    return 0;
}
