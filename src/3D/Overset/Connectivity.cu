#include "Receivers.cuh"
#include <cstdio>
#include <memory>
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

void writeConnections(const std::filesystem::path& file, const std::vector<Connection>& links) {
    auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE,decltype(close)> out(std::fopen(file.c_str(),"wx"),close);
    if (!out) throw std::runtime_error("cannot create new donor CSV: "+file.string());
    std::fprintf(out.get(),"receiver,side,donor\n");
    for (const auto& link : links)
        std::fprintf(out.get(),"%u,%d,%u\n",link.receiver.cell,link.receiver.side,link.donor);
    const bool error = std::ferror(out.get());
    if (std::fclose(out.release()) || error) throw std::runtime_error("cannot write "+file.string());
}
} // namespace overset
