#pragma once

#include "Overset.hpp"
#include "../../3D/Overset/Interface.hpp"

#include <numeric>
#include <map>
#include <span>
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

// One 2x2x2 subdivision of an overloaded HEX8 block or selected parents. A
// tensor midpoint is the average of the corners of its parent subentity.
// Keying on sorted original IDs makes neighbors share the exact same point.
Volume refineBlock(const Volume& input,std::span<const std::uint8_t> marks,
                   std::vector<unsigned>& first) {
    const bool local=!marks.empty();
    if (local && marks.size()!=input.types.size()) throw std::logic_error("invalid local repair mask");
    const auto splits=local ? std::size_t(std::count(marks.begin(),marks.end(),1)) : input.types.size();
    const auto total=input.types.size()+7ull*splits;
    if (total>UINT32_MAX/8) throw std::length_error("OverSet repair exceeds VTU capacity");
    Volume out;
    out.connectivity.reserve(total*8);
    out.offsets.reserve(total+1);
    out.types.reserve(total);
    if (local) {
        first.resize(input.types.size()+1);
        out.points=input.points;
        out.pointDistance=input.pointDistance;
    }
    const auto ids = pointIds(input);
    std::map<std::array<unsigned, 8>, unsigned> vertices;
    for (std::size_t i = 0; i < input.types.size(); ++i) {
        const auto* nodes = input.connectivity.data() + input.offsets[i];
        if (local) {
            first[i]=out.types.size();
            if (!marks[i]) {
                out.connectivity.insert(out.connectivity.end(),nodes,nodes+8);
                out.offsets.push_back(out.connectivity.size());
                out.types.push_back(12);
                continue;
            }
        }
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
            if (local && count==1) {
                lattice[k]=key[0];
                continue;
            }
            std::sort(key.begin(), key.end());
            const auto [it, inserted] = vertices.emplace(key, out.points.size());
            if (inserted) {
                if (out.points.size()>=UINT32_MAX) throw std::length_error("too many repaired HEX8 points");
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
    if (local) first.back()=out.types.size();
    return out;
}

struct ParentLayout {
    std::vector<std::uint8_t> top; // whole-block subdivision
    const Block* original=nullptr; // local subdivision only
    std::vector<unsigned> first;

    bool split(Face f) const {return first[f.cell+1]-first[f.cell]==8;}
    Face child(Face f,unsigned slot) const {
        const auto offset=split(f) ? foundation::kFaceCorners[f.side][slot] : 0;
        return {first[f.cell]+offset,f.side};
    }
};
using Marks=std::vector<std::vector<std::uint8_t>>;

void addBlock(DmxObjHandle context, const Block& block, int bc, std::vector<DmxObjHandle>& cells,
              std::vector<Face>& receivers, const ParentLayout& parent) {
    const auto& v = block.volume;
    const auto base = static_cast<std::uint32_t>(cells.size());
    auto add=[&](unsigned i) { cells.push_back(addCell(context,v,i)); };
    auto join=[&](const auto& ids,Face a,Face b,int fixed) {
        const auto left=corners(v,ids,a),right=corners(v,ids,b);
        const bool tet=tetra(v.types[a.cell]);
        const auto link=requireHandle(dmxAddMeshContextConformalConnectivity(context),
                                      "add near-wall conformal face");
        dmxSetConformalConnectivityParam(link,
            cells[base+a.cell],a.side,tet ? fixed : foundation::quadPermutation(left),
            cells[base+b.cell],b.side,tet ? fixed : foundation::quadPermutation(right));
    };
    auto boundary=[&](Face f,bool top) {
        f.cell+=base;
        if (top) receivers.push_back(f);
        else {
            const auto link=requireHandle(dmxAddMeshContextBoundaryConnectivity(context),
                                          "add near-wall physical boundary");
            dmxSetBoundaryConnectivityParam(link,cells[f.cell],f.side,bc,bc);
        }
    };
    if (!parent.original) {
        interface::visit(block,parent.top,add,join,boundary);
    } else {
        // Resolve exterior identity and the corner permutation on the
        // untouched parent mesh. Hanging edges must not become Wall or Top.
        const auto ids=pointIds(v);
        const auto& original=parent.original->volume;
        auto conform=[&](Face a,Face b) {
            join(ids,a,b,interface::orientation(v,ids,a,b));
        };
        interface::visit(*parent.original,{},
            [&](unsigned i) {
                const auto start=parent.first[i],end=parent.first[i+1];
                for (unsigned j=start;j<end;++j) add(j);
                if (end==start+1) return;
                // Twelve faces inside the octet, in parent parametric axes.
                for (unsigned a=0;a<3;++a) for (unsigned j=0;j<8;++j) if (!(j&(1u<<a)))
                    conform({start+j,foundation::kSideByBoundary[2*a+1]},
                            {start+j+(1u<<a),foundation::kSideByBoundary[2*a]});
            },
            [&](const auto& old,Face a,Face b,int) {
                if (!parent.split(a) && !parent.split(b)) {
                    conform(parent.child(a,0),parent.child(b,0));
                    return;
                }
                if (!parent.split(b)) std::swap(a,b);
                const auto left=corners(original,old,a),right=corners(original,old,b);
                for (unsigned k=0;k<4;++k) {
                    const auto match=std::find(right.begin(),right.end(),left[k]);
                    if (match==right.end()) throw std::logic_error("missing near-wall parent corner");
                    const auto x=parent.child(a,k),y=parent.child(b,match-right.begin());
                    if (parent.split(a)) conform(x,y);
                    else {
                        const auto link=requireHandle(dmxAddMeshContextNonConformalConnectivity(context),
                                                      "add local HEX8 subface");
                        dmxSetNonConformalConnectivityParam(link,cells[base+x.cell],x.side,
                                                            cells[base+y.cell],y.side,k);
                    }
                }
            },
            [&](Face f,bool top) {
                for (unsigned k=0;k<(parent.split(f) ? 4u:1u);++k) boundary(parent.child(f,k),top);
            });
    }
    foundation::checkDmh("populate near-wall cells and faces");
}

// Foundation checks the reverse fan-in per outer cell, across all
// receiver faces. Never drop an individual interpolation link to fit.
constexpr unsigned kMaxReceivers = 128;

bool assemble(const std::filesystem::path& file, const octree::OcTreeData& tree,
              const Background& bg, const std::vector<Block>& blocks, Timings& times,
              const std::vector<ParentLayout>& parents,OverlapRepair repair,Marks& next) {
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
        addBlock(context.get(), blocks[b], 7 + b, cells, receivers, parents[b]);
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
        if (previous && repair==OverlapRepair::Local) {
            throw std::runtime_error(why+"; one local level was insufficient, use --repair-overlap");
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
                if (repair==OverlapRepair::None) {
                    throw std::runtime_error(why + "; use --repair-overlap to subdivide overloaded HEX8 blocks");
                }
                auto& mask = next.at(b);
                mask.assign(types.size(), 0);
                if (repair==OverlapRepair::Local) {
                    std::transform(counts.begin()+base,counts.begin()+end,mask.begin(),excess);
                } else for (auto face : receivers) {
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
    Marks marks;
    assemble(file,tree,bg,blocks,times,std::vector<ParentLayout>(blocks.size()),OverlapRepair::None,marks);
}

}  // namespace overset
