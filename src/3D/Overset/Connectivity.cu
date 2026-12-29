#include "Receivers.cuh"
#include <stdexcept>

namespace overset {
std::vector<Connection> connectivity(const octree::OcTreeData& tree, const Background& bg,
                                     const std::vector<Block>& blocks) {
    if (bg.leaves.size() != bg.mesh.cellCount() || bg.leaves.empty() ||
        bg.leaves.back() >= tree.leafCount() || !std::is_sorted(bg.leaves.begin(),bg.leaves.end()) ||
        std::adjacent_find(bg.leaves.begin(),bg.leaves.end()) != bg.leaves.end()) {
        throw std::invalid_argument("invalid active background index");
    }
    interface::Receivers receivers;
    receivers.top.upload(interface::topFaces(blocks));
    gpu::DeviceArray<unsigned> leaves, compact;
    leaves.upload(bg.leaves);
    receivers.build(tree.deviceView(),leaves.data(),leaves.size(),nullptr,compact);
    return findDonors(tree,bg,blocks,receivers.faces.download());
}

} // namespace overset
