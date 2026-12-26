#pragma once

#include "Overset.hpp"
#include "../../3D/Overset/Interface.hpp"

#include <numeric>
#include <map>
#include <tuple>

namespace overset {
namespace {

using interface::corners;
using interface::pointIds;
using interface::tetra;
using foundation::requireHandle;

// Mesh_SP/MeshFileIO.h maps VTK point indices to Foundation LGL slots.
// Hex8, Tet4 and Tet10 already have the required order.
constexpr int kHex27Slot[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15,
    24, 22, 21, 23, 20, 25, 26,
};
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
    interface::visit(block, parentTop,
        [&](unsigned i) { cells.push_back(addCell(context, v, i)); },
        [&](const auto& ids, Face a, Face b, int fixed) {
            const auto left = corners(v,ids,a), right = corners(v,ids,b);
            const bool tet = tetra(v.types[a.cell]);
            const auto link = requireHandle(dmxAddMeshContextConformalConnectivity(context),
                                            "add near-wall conformal face");
            dmxSetConformalConnectivityParam(link,
                cells[base+a.cell], a.side, tet ? fixed : foundation::quadPermutation(left),
                cells[base+b.cell], b.side, tet ? fixed : foundation::quadPermutation(right));
        },
        [&](Face f, bool top) {
            f.cell += base;
            if (top) receivers.push_back(f);
            else {
                const auto link = requireHandle(dmxAddMeshContextBoundaryConnectivity(context),
                                                "add near-wall physical boundary");
                dmxSetBoundaryConnectivityParam(link, cells[f.cell], f.side, bc, bc);
            }
        });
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
