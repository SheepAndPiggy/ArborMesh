#pragma once
#include "Partition3D.hpp"
#include "SizeField.hpp"
#include <optional>
#include <vector>
#include <filesystem>
#include <memory>

namespace octree {

namespace partition {struct Subdomain;}
struct WindowChanges3D;

struct MultiGpuIbmOptions {
    bool forceStaging=false, rebalance=false, predict=false;
    std::optional<feature::SizeFieldOptions> sizing{};
    bool trackMotion=false; // retain the unbalanced primary subtrees on their owning devices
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
    bool peerCopy=false; // peer transport requested, not proof of physical route
    std::uint64_t frame=0,reusedLeaves=0,relocatedLeaves=0;
    unsigned changedRoots=0,rootCount=0;
    bool held=false;
    // The wall may move within its current CUT cells. Recompute any
    // surface geometry caches even when all mesh views are retained.
    bool layoutHeld=false;
    std::uint64_t geometryTriangles=0; // LBVH inputs per device across regions
    // Local leaves processed across all ranks. Repeated balance waves
    // count separately. Assembly counts the pre-balance old/new splice.
    std::uint64_t assembledLeaves=0,balanceVisits=0,classifiedLeaves=0,balanceWrites=0;
    bool directBalance=false;
    struct WorkspaceMemory {std::uint64_t reserved=0,peak=0,demand=0,mapped=0;};
    std::vector<WorkspaceMemory> workspace; // private pool and separately mapped bytes, rank order
    std::uint64_t restrictedContacts=0; // per device, rays reusing the stationary search
    std::uint64_t postedPeerBytes=0; // subset of peerBytes prepared on senders
    std::uint64_t mappedPeerBytes=0; // subset of postedPeerBytes using read-only peer mappings
    std::uint64_t mappedRangeBytes=0; // additional chunk traffic, including migration and comparison
    unsigned seamDeviceWaves=0,seamHostWaves=0; // including checks after one side converged
    std::uint64_t seamBytes=0; // frozen exterior wave records per active device
    unsigned rootTests=0; // exact root predicates after rejecting disjoint Morton intervals
};

// IBM on two or more distinct CUDA devices. Each device owns contiguous
// complete root subtrees. Finish using views before update or destruction.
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
    // Absolute coordinates, unchanged triangle order. Failed updates leave
    // the last successfully published layout available.
    void updateGeometry(const mesh::Geometry& surface);
    OcTreeHostData download(unsigned rank) const;
    // Creates one VTU per device and a PVTU descriptor in a new directory.
    void write(const std::filesystem::path& directory,bool inlineVtu=false) const;
private:
    friend class WindowIbm3D;
    void comparePrevious(const MultiGpuIbm3D& old,WindowChanges3D& changes);
    void updateExterior(MultiGpuIbm3D& exterior,std::span<const unsigned> open);
    void describeExterior(std::span<const unsigned> open,WindowChanges3D& changes);
    struct State;
    std::unique_ptr<State> state_;
    MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
        const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
        PeriodicAxes axes,const MultiGpuIbmOptions& options,const State* previous,
        partition::Subdomain* region=nullptr);
    static void writePieces(std::span<const MultiGpuIbm3D* const> pieces,
                            const std::filesystem::path& directory,bool inlineVtu);
};

} // namespace octree
