#pragma once

#include "Overset.hpp"
#include "WallDistance.hpp"

#include <numeric>
#include <map>
#include <tuple>

namespace overset {
namespace {

using foundation::Corners;
using foundation::requireHandle;

// Mesh_SP/MeshFileIO.h maps VTK point indices to Foundation LGL slots.
// Hex8, Tet4 and Tet10 already have the required order.
constexpr int kHex27Slot[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15,
    24, 22, 21, 23, 20, 25, 26,
};
constexpr int kTetCorners[4][3] = {
    {1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1},
};
// VTK midpoint of each oriented edge, then the quad center (if present).
constexpr int kHexExtra[6][5] = {
    {11, 10, 9, 8, 24}, {8, 17, 12, 16, 22}, {9, 18, 13, 17, 21},
    {10, 19, 14, 18, 23}, {11, 16, 15, 19, 20}, {12, 13, 14, 15, 25},
};
constexpr int kTetExtra[4][3] = {
    {5, 9, 8}, {7, 9, 6}, {4, 8, 7}, {6, 5, 4},
};

bool tetra(std::uint8_t type) {
    return type == 10 || type == 24;
}

// Adjacent VTU pieces may duplicate interface points. Identify coincident
// nodes exactly within this block, without welding across the OverSet gap.
std::vector<std::uint32_t> pointIds(const Volume& volume) {
    std::vector<std::uint32_t> order(volume.points.size()), ids(order.size());
    std::iota(order.begin(), order.end(), 0u);
    auto xyz = [&](std::uint32_t i) {
        const auto& p = volume.points[i];
        return std::tie(p.x, p.y, p.z);
    };
    std::sort(order.begin(), order.end(), [&](auto i, auto j) { return xyz(i) < xyz(j); });
    for (std::size_t i = 0; i < order.size(); ++i) {
        ids[order[i]] = i && xyz(order[i - 1]) == xyz(order[i]) ? ids[order[i - 1]] : order[i];
    }
    return ids;
}

Corners corners(const Volume& v, const std::vector<std::uint32_t>& ids, Face f) {
    const auto* nodes = v.connectivity.data() + v.offsets[f.cell];
    Corners result{};
    if (tetra(v.types[f.cell])) {
        for (int k = 0; k < 3; ++k) result[k] = ids[nodes[kTetCorners[f.side][k]]];
        result[3] = std::numeric_limits<std::uint32_t>::max();
    } else {
        for (int k = 0; k < 4; ++k) {
            result[k] = ids[nodes[foundation::kVtkCorner[foundation::kFaceCorners[f.side][k]]]];
        }
    }
    return result;
}

DmxObjHandle addCell(DmxObjHandle context, const Volume& v, std::size_t cell) {
    const auto type = v.types[cell];
    DmxObjHandle handle;
    int count;
    switch (type) {
    case 10: handle = dmxAddMeshContextTetraK1Cell(context); count = 4; break;
    case 12: handle = dmxAddMeshContextHexK1Cell(context); count = 8; break;
    case 24: handle = dmxAddMeshContextTetraK2Cell(context); count = 10; break;
    case 29: handle = dmxAddMeshContextHexK2Cell(context); count = 27; break;
    default: throw std::invalid_argument("unsupported OverSet VTK cell type");
    }
    requireHandle(handle, "add near-wall cell");
    dmxSetCellZoneId(handle, 1);
    const auto start = v.offsets[cell];
    if (std::size_t(start) + count != v.offsets[cell + 1] || v.offsets[cell + 1] > v.connectivity.size()) {
        throw std::invalid_argument("invalid OverSet cell offsets");
    }
    for (int j = 0; j < count; ++j) {
        const auto& p = v.points.at(v.connectivity[start + j]);
        if (tetra(type)) dmxSetTetraCellPoint(handle, j, p.x, p.y, p.z);
        else dmxSetHexCellPoint(handle, type == 29 ? kHex27Slot[j] : j, p.x, p.y, p.z);
    }
    return handle;
}

void joinFaces(DmxObjHandle context, const Volume& v, const std::vector<std::uint32_t>& ids,
               const DmxObjHandle* cells, Face a, Face b) {
    const auto left = corners(v, ids, a);
    const auto right = corners(v, ids, b);
    const int n = tetra(v.types[a.cell]) ? 3 : 4;
    const int start = std::find(right.begin(), right.end(), left[0]) - right.begin();
    int fixed = -1;
    auto extra = [&](Face f, int k) {
        const int slot = n == 3 ? kTetExtra[f.side][k] : kHexExtra[f.side][k];
        return ids[v.connectivity[v.offsets[f.cell] + slot]];
    };
    const bool leftQuadratic = v.types[a.cell] >= 24;
    const bool rightQuadratic = v.types[b.cell] >= 24;
    auto checkExtra = [&](int i, int j) {
        if (leftQuadratic && rightQuadratic) {
            if (extra(a, i) != extra(b, j)) {
                throw std::invalid_argument("inconsistent quadratic near-wall face nodes");
            }
        } else if (leftQuadratic || rightQuadratic) {
            // A linear neighbor fixes edge midpoints and the bilinear quad center.
            const auto& p = v.points[leftQuadratic ? extra(a, i) : extra(b, j)];
            const int count = i == 4 ? 4 : 2;
            mesh::Vec3d delta{};
            double scale = 0.0;
            for (int k = 0; k < count; ++k) {
                const auto& q = v.points[left[(i + k) % n]];
                delta.x += q.x - p.x;
                delta.y += q.y - p.y;
                delta.z += q.z - p.z;
                scale = std::max({scale, std::abs(q.x), std::abs(q.y), std::abs(q.z)});
            }
            if (std::max({std::abs(delta.x), std::abs(delta.y), std::abs(delta.z)}) >
                64 * std::numeric_limits<double>::epsilon() * scale) {
                throw std::invalid_argument("curved near-wall face does not match linear neighbor");
            }
        }
    };
    for (int k = 0; k < n; ++k) {
        const int other = (start + n - k) % n;
        if (left[k] != right[other]) throw std::invalid_argument("inconsistent near-wall face orientation");
        if (k == other) fixed = k;
        checkExtra(k, (other + n - 1) % n);
    }
    if (n == 4) checkExtra(4, 4);
    // Foundation uses the common fixed corner of the reflection on both tet sides.
    const auto connection = requireHandle(dmxAddMeshContextConformalConnectivity(context),
                                          "add near-wall conformal face");
    dmxSetConformalConnectivityParam(connection,
        cells[a.cell], a.side, n == 3 ? fixed : foundation::quadPermutation(left),
        cells[b.cell], b.side, n == 3 ? fixed : foundation::quadPermutation(right));
}

struct Side {
    Corners key;
    Face face;
};

// One conforming 2x2x2 subdivision of an overloaded HEX8 block. A
// tensor midpoint is the average of the corners of its parent subentity.
// Keying on sorted original IDs makes neighbors share the exact same point.
Volume refineBlock(const Volume& input) {
    if (input.types.size() > UINT32_MAX / 64) throw std::length_error("OverSet repair exceeds VTU capacity");
    Volume out;
    out.connectivity.reserve(input.types.size()*64);
    out.offsets.reserve(input.types.size()*8+1);
    out.types.reserve(input.types.size()*8);
    const auto ids = pointIds(input);
    std::map<std::array<unsigned, 8>, unsigned> vertices;
    for (std::size_t i = 0; i < input.types.size(); ++i) {
        const auto* nodes = input.connectivity.data() + input.offsets[i];
        unsigned lattice[27];
        for (int k = 0; k < 27; ++k) {
            const int x = k % 3, y = k / 3 % 3, z = k / 9;
            std::array<unsigned, 8> key;
            key.fill(UINT32_MAX);
            unsigned count = 0;
            for (int b = 0; b < 8; ++b) {
                if ((x != 1 && x != 2*(b&1)) || (y != 1 && y != (b&2)) ||
                    (z != 1 && z != (b&4)/2)) continue;
                key[count++] = ids[nodes[foundation::kVtkCorner[b]]];
            }
            std::sort(key.begin(), key.end());
            const auto [it, inserted] = vertices.emplace(key, out.points.size());
            if (inserted) {
                mesh::Vec3d p{};
                double distance = 0;
                for (unsigned a = 0; a < count; ++a) {
                    const auto& q = input.points[key[a]];
                    p.x += q.x / count;
                    p.y += q.y / count;
                    p.z += q.z / count;
                    if (!input.pointDistance.empty()) distance += input.pointDistance.at(key[a]) / count;
                }
                out.points.push_back(p);
                if (!input.pointDistance.empty()) out.pointDistance.push_back(distance);
            }
            lattice[k] = it->second;
        }
        for (int child = 0; child < 8; ++child) {
            const int start = (child & 1) + 3*((child >> 1)&1) + 9*(child >> 2);
            for (int d : {0,1,4,3,9,10,13,12}) out.connectivity.push_back(lattice[start+d]);
            out.offsets.push_back(out.connectivity.size());
            out.types.push_back(12);
        }
    }
    return out;
}

using TopMasks = std::vector<std::vector<std::uint8_t>>;

void addBlock(DmxObjHandle context, const Block& block, int bc, std::vector<DmxObjHandle>& cells,
              std::vector<Face>& receivers, const std::vector<std::uint8_t>& parentTop) {
    const auto& v = block.volume;
    const auto base = static_cast<std::uint32_t>(cells.size());
    if (block.top.geometry.triangles.empty() || block.wall.geometry.triangles.empty() ||
        v.types.empty() || v.offsets.size() != v.types.size() + 1) {
        throw std::invalid_argument("OverSet requires explicit wall, near-wall volume and Top for every block");
    }
    const auto ids = pointIds(v);
    std::vector<Side> sides;
    sides.reserve(6 * v.types.size());
    for (std::uint32_t i = 0; i < v.types.size(); ++i) {
        cells.push_back(addCell(context, v, i));
        const int count = tetra(v.types[i]) ? 4 : 6;
        for (int s = 0; s < count; ++s) {
            auto key = corners(v, ids, {i, s});
            std::sort(key.begin(), key.end());
            if (std::adjacent_find(key.begin(), key.end()) != key.end()) {
                throw std::invalid_argument("degenerate near-wall face");
            }
            sides.push_back({key, {i, s}});
        }
    }
    std::sort(sides.begin(), sides.end(), [](const Side& a, const Side& b) { return a.key < b.key; });
    std::size_t exposed = 0;
    for (std::size_t i = 0; i < sides.size();) {
        if (i + 1 == sides.size() || sides[i + 1].key != sides[i].key) {
            sides[exposed++] = sides[i++];
            continue;
        }
        if (i + 2 < sides.size() && sides[i + 2].key == sides[i].key) {
            throw std::invalid_argument("non-manifold near-wall face");
        }
        joinFaces(context, v, ids, cells.data() + base, sides[i].face, sides[i + 1].face);
        i += 2;
    }
    sides.resize(exposed);

    std::vector<double> topDistance, wallDistance;
    double tolerance = 0;
    std::vector<std::uint32_t> index;
    if (parentTop.empty()) {
        // Surface files can have independent triangulations and point numbering.
        // Only query distinct exposed corners against the two supplied surfaces.
        std::vector<double> points;
        index.assign(v.points.size(), UINT32_MAX);
        for (const auto& side : sides) {
            for (const auto id : side.key) {
                if (id == UINT32_MAX || index[id] != UINT32_MAX) continue;
                index[id] = points.size() / 3;
                const auto& p = v.points[id];
                points.insert(points.end(), {p.x, p.y, p.z});
            }
        }
        const surface::SurfaceData top(block.top);
        const auto& box = top.bounds();
        for (int a = 0; a < 3; ++a) {
            const double scale = std::max(std::abs(box.lo[a]), std::abs(box.hi[a]));
            tolerance = std::max(tolerance, 1.e-6 * (box.hi[a] - box.lo[a]) +
                                             32 * std::numeric_limits<double>::epsilon() * scale);
        }
        topDistance = walldist::computeSignedDistance(top, points);
        wallDistance = walldist::computeSignedDistance(surface::SurfaceData(block.wall), points);
    }
    std::size_t walls = 0;
    for (const auto& side : sides) {
        bool onWall = true, onTop = true;
        if (!parentTop.empty()) {
            // The parametric subface stays on its parent, even if its center
            // is off the planar triangulation of a warped quad.
            onTop = parentTop.at(side.face.cell / 8) & (1u << side.face.side);
            onWall = !onTop;
        } else {
            for (const auto id : side.key) {
                if (id == UINT32_MAX) continue;
                const auto dWall = std::abs(wallDistance[index[id]]);
                const auto dTop = std::abs(topDistance[index[id]]);
                onWall &= dWall <= tolerance && dWall < dTop;
                onTop &= dTop <= tolerance && dTop < dWall;
            }
        }
        const Face f{base + side.face.cell, side.face.side};
        if (onTop) {
            receivers.push_back(f);
        } else if (onWall) {
            const auto connection = requireHandle(dmxAddMeshContextBoundaryConnectivity(context),
                                                  "add near-wall physical boundary");
            dmxSetBoundaryConnectivityParam(connection, cells[f.cell], f.side, bc, bc);
            ++walls;
        } else {
            throw std::invalid_argument("near-wall face does not match wall or Top at cell " +
                                        std::to_string(f.cell) + " side " + std::to_string(f.side));
        }
    }
    if (walls == 0 || walls == exposed) {
        throw std::invalid_argument("OverSet block requires both physical wall and Top faces");
    }
    foundation::checkDmh("populate near-wall cells and faces");
}

// Foundation checks the reverse fan-in per outer cell, across all
// receiver faces. Never drop an individual interpolation link to fit.
constexpr unsigned kMaxReceivers = 128;

bool assemble(const std::filesystem::path& file, const octree::OcTreeData& tree,
              const Background& bg, const std::vector<Block>& blocks, Timings& times,
              const TopMasks& parentTop, TopMasks* nextTop) {
    StageClock clock;
    if (dmxGetAPIVersion() != 9356) throw std::runtime_error("DMH export requires dmxMeshAPI 9356");
    if (bg.leaves.empty() || bg.leaves.size() != bg.mesh.cellCount() || blocks.empty() ||
        (!bg.faceNeighbors.empty() && bg.faceNeighbors.size() != bg.leaves.size())) {
        throw std::invalid_argument("OverSet DMH requires active background and near-wall blocks");
    }
    std::size_t total = bg.leaves.size();
    for (const auto& block : blocks) total += block.volume.types.size();
    if (total > UINT32_MAX) throw std::length_error("too many OverSet cells");
    auto context = foundation::makeContext();
    std::vector<DmxObjHandle> cells;
    cells.reserve(total);
    std::vector<Face> receivers;
    times.mixedFaces = foundation::addBackground(context, tree, bg.mesh.data(), cells, &bg, receivers);
    if (receivers.empty()) throw std::invalid_argument("OverSet background has no hole faces");
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        addBlock(context.get(), blocks[b], 7 + b, cells, receivers, parentTop[b]);
    }
    // Search must complete for every receiver before serializing any links.
    times.nearCells = total - bg.leaves.size();
    clock.record(times.topology);
    const auto links = findDonors(tree, bg, blocks, receivers);
    std::vector<unsigned> counts(total);
    for (const auto& link : links) ++counts.at(link.donor);
    const auto previous = times.peakReceivers;
    times.peakReceivers = *std::max_element(counts.begin(), counts.end());
    times.links = links.size();
    clock.record(times.donors);
    if (times.peakReceivers > kMaxReceivers) {
        const auto excess = [](unsigned n) { return n > kMaxReceivers; };
        const auto count = std::count_if(counts.begin(), counts.end(), excess);
        const auto peak = std::max_element(counts.begin(), counts.end()) - counts.begin();
        const auto why = "OverSet: " + std::to_string(count) + " donors exceed the 128 receiver-face limit; cell " +
                         std::to_string(peak) + " has " + std::to_string(times.peakReceivers);
        std::size_t base = bg.leaves.size();
        if (std::any_of(counts.begin(), counts.begin()+base, excess)) {
            throw std::runtime_error(why + "; refine the background near Top");
        }
        if (previous && times.peakReceivers >= previous) {
            throw std::runtime_error(why + "; subdivision did not reduce the peak, check interface resolution");
        }
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            const auto& types = blocks[b].volume.types;
            const auto end = base + types.size();
            if (std::any_of(counts.begin()+base, counts.begin()+end, excess)) {
                if (!std::all_of(types.begin(), types.end(), [](auto t) { return t == 12; })) {
                    throw std::runtime_error(why + "; refine near-wall block " + std::to_string(b+1));
                }
                if (!nextTop) {
                    throw std::runtime_error(why + "; use --repair-overlap to subdivide overloaded HEX8 blocks");
                }
                auto& mask = nextTop->at(b);
                mask.assign(types.size(), 0);
                for (auto face : receivers) {
                    if (face.cell >= base && face.cell < end) {
                        mask[face.cell-base] |= 1u << face.side;
                    }
                }
            }
            base = end;
        }
        return false;
    }
    for (const auto& link : links) {
        const auto connection = requireHandle(dmxAddMeshContextOversetConnectivity(context.get()),
                                              "add OverSet connectivity");
        dmxSetOversetConnectivityParam(connection, cells.at(link.receiver.cell), link.receiver.side,
                                      cells.at(link.donor));
    }
    foundation::checkDmh("populate OverSet connections");
    foundation::writeContext(context, file);
    context.reset();
    clock.record(times.nativeWrite);
    return true;
}

} // namespace

void writeDmh(const std::filesystem::path& file, const octree::OcTreeData& tree,
              const Background& bg, const std::vector<Block>& blocks) {
    Timings times;
    TopMasks masks(blocks.size());
    assemble(file, tree, bg, blocks, times, masks, nullptr);
}

}  // namespace overset
