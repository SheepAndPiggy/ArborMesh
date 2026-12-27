#include "ArborMesh3D.hpp"
#include "LocalPartition.cuh"

namespace octree {
void indexFaces(OcTreeDeviceView tree, gpu::DeviceArray<unsigned>& neighbors) {
    if (!tree.count || !tree.codes || !tree.levels)
        throw std::invalid_argument("indexFaces requires a complete tree");
    LocalPartition::indexFaces(tree,neighbors);
}
} // namespace octree

namespace mesh3d {
namespace {
using octree::OcTreeDeviceView;
constexpr unsigned topology=1, labels=2;

void checkIbm(OcTreeDeviceView tree) {
    if (tree.grid.overset || !tree.count || !tree.codes || !tree.levels)
        throw std::invalid_argument("expected a complete IBM tree");
}

bool sameGrid(const octree::GridGeometry& a,const octree::GridGeometry& b) {
    if (a.unitLevel!=b.unitLevel) return false;
    for (int k=0;k<3;++k) {
        if (a.origin[k]!=b.origin[k] || a.rootSize[k]!=b.rootSize[k] ||
            a.unitCount[k]!=b.unitCount[k] || a.rootCount[k]!=b.rootCount[k]) return false;
    }
    return true;
}

// Compare and refresh together, reducing only two change bits per warp.
// Don't read fresh allocations or newly enabled optional arrays.
__global__ void captureLayout(OcTreeDeviceView tree, octree::MortonCode* codes,
                              octree::Level* levels, std::uint8_t* flags, std::uint8_t* zones,
                              unsigned skip, unsigned* changed) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned mask=__ballot_sync(0xffffffffu,i<tree.count);
    if (i>=tree.count) return;
    const bool layout=!(skip&topology) && (codes[i]!=tree.codes[i] || levels[i]!=tree.levels[i]);
    const bool data=!(skip&labels) && ((tree.flags && flags[i]!=tree.flags[i]) ||
                                       (tree.zones && zones[i]!=tree.zones[i]));
    codes[i]=tree.codes[i];
    levels[i]=tree.levels[i];
    if (tree.flags) flags[i]=tree.flags[i];
    if (tree.zones) zones[i]=tree.zones[i];
    const unsigned bits=(__any_sync(mask,layout) ? topology : 0) |
                        (__any_sync(mask,data) ? labels : 0);
    if (bits && !(threadIdx.x%32)) atomicOr(changed,bits);
}

DeviceMesh3D wrap(OcTreeDeviceView tree, const unsigned* neighbors) {
    DeviceMesh3D mesh;
    mesh.view.tree=tree;
    mesh.view.backgroundCount=tree.count;
    mesh.neighbors=neighbors;
    return mesh;
}
} // namespace

DeviceMesh3D ibmMesh(OcTreeDeviceView tree,gpu::DeviceArray<unsigned>& neighbors) {
    checkIbm(tree);
    octree::indexFaces(tree,neighbors);
    return wrap(tree,neighbors.data());
}

MeshRevision3D IbmSnapshot3D::capture(OcTreeDeviceView tree) {
    checkIbm(tree);
    const unsigned n=tree.count;
    const bool rebuild=n!=codes_.size() || !sameGrid(tree.grid,grid_);
    const bool newLabels=(tree.flags==nullptr)!=flags_.empty() || (tree.zones==nullptr)!=zones_.empty();
    unsigned bits=rebuild ? topology|labels : (newLabels ? labels : 0);
    codes_.resizeDiscard(n);
    levels_.resizeDiscard(n);
    flags_.resizeDiscard(tree.flags ? n : 0);
    zones_.resizeDiscard(tree.zones ? n : 0);
    changes_.resizeDiscard(1);
    if (!rebuild) changes_.fillBytes(0);
    captureLayout<<<(n-1)/256+1,256>>>(tree,codes_.data(),levels_.data(),flags_.data(),zones_.data(),
                                      bits,changes_.data());
    gpu::check(cudaGetLastError(),"capture IBM layout");
    if (!rebuild) bits|=changes_.download()[0];
    if (bits&topology) {
        ++revision_.topology;
        neighbors_.resizeDiscard(0);
    }
    if (bits) ++revision_.flags;
    ++revision_.frame;
    grid_=tree.grid;
    return revision_;
}

octree::OcTreeDeviceView IbmSnapshot3D::deviceView() const {
    if (codes_.empty()) throw std::logic_error("capture an IBM layout first");
    return {codes_.data(),levels_.data(),flags_.empty() ? nullptr : flags_.data(),
            zones_.empty() ? nullptr : zones_.data(),static_cast<unsigned>(codes_.size()),grid_};
}

DeviceMesh3D IbmSnapshot3D::deviceMesh() const {
    const auto tree=deviceView();
    if (neighbors_.empty()) octree::indexFaces(tree,neighbors_);
    return wrap(tree,neighbors_.data());
}
} // namespace mesh3d
