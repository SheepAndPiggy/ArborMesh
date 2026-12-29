#pragma once
#include "Partition3D.hpp"
#include <array>
#include <filesystem>
#include <memory>

namespace octree {

struct DualIbmStats {
    double roots=0,geometry=0,refine=0,balance=0,exchange=0,adjacency=0,classification=0,total=0;
    std::uint64_t waveBytes=0,hostInterfaceBytes=0;
    unsigned waves=0;
    bool peerCopy=false; // CUDA peer-copy API requested, not proof of physical route
};

// Static IBM on exactly two distinct CUDA devices. Each device owns
// contiguous complete root subtrees. All borrowed views expire at destruction.
class DualIbm3D {
public:
    DualIbm3D(std::array<int,2> devices,const Domain& domain,const mesh::Vec3d& spacing,
              const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
              PeriodicAxes axes=PeriodicAxes::None,bool forceStaging=false);
    ~DualIbm3D();
    DualIbm3D(const DualIbm3D&)=delete;
    DualIbm3D& operator=(const DualIbm3D&)=delete;
    int device(unsigned rank) const;
    PartitionView3D view(unsigned rank) const;
    const DualIbmStats& stats() const;
    OcTreeHostData download(unsigned rank) const;
    // Creates two VTUs and a PVTU descriptor in a new directory.
    void write(const std::filesystem::path& directory) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace octree
