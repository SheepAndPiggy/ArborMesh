#pragma once
#include "Partition3D.hpp"
#include "SizeField.hpp"
#include <optional>
#include <vector>
#include <filesystem>
#include <memory>

namespace octree {

struct MultiGpuIbmOptions {
    bool forceStaging=false, rebalance=false, predict=false;
    std::optional<feature::SizeFieldOptions> sizing{};
};

struct MultiGpuIbmStats {
    double roots=0,geometry=0,refine=0,balance=0,exchange=0,adjacency=0,classification=0,total=0;
    std::uint64_t waveBytes=0,hostInterfaceBytes=0;
    std::uint64_t peerBytes=0,stagedBytes=0;
    double repartition=0;
    double prediction=0;
    unsigned predictedBefore=0,predictedAfter=0;
    double merge=0; // host reconciliation, included in classification
    std::uint64_t migratedLeaves=0,migrationPeerBytes=0,migrationStagedBytes=0;
    unsigned maxBefore=0,maxAfter=0; // refined loads, before 2:1 closure
    unsigned waves=0;
    bool peerCopy=false; // CUDA peer-copy API requested, not proof of physical route
};

// Static IBM on two or more distinct CUDA devices. Each device owns
// contiguous complete root subtrees. All borrowed views expire at destruction.
class MultiGpuIbm3D {
public:
    MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
              const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
              PeriodicAxes axes=PeriodicAxes::None,bool forceStaging=false,bool rebalance=false);
    MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
              const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
              PeriodicAxes axes,const MultiGpuIbmOptions& options);
    ~MultiGpuIbm3D();
    MultiGpuIbm3D(const MultiGpuIbm3D&)=delete;
    MultiGpuIbm3D& operator=(const MultiGpuIbm3D&)=delete;
    unsigned rankCount() const;
    int device(unsigned rank) const;
    PartitionView3D view(unsigned rank) const;
    const MultiGpuIbmStats& stats() const;
    OcTreeHostData download(unsigned rank) const;
    // Creates one VTU per device and a PVTU descriptor in a new directory.
    void write(const std::filesystem::path& directory,bool inlineVtu=false) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace octree
