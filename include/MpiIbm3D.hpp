#pragma once
#include "Partition3D.hpp"
#include <mpi.h>
#include <filesystem>
#include <memory>

namespace octree {

// Only rank zero supplies the physical input. The communicator rank
// identifies a partition; the CUDA device ordinal is local to the process.
struct MpiIbmInput {
    Domain domain;
    mesh::Vec3d rootSize;
    Level level=kBaseLevel;
    PeriodicAxes periodic=PeriodicAxes::None;
    bool predict=false;
    mesh::Geometry wall;
    std::vector<mesh::Vec3d> seeds;
    bool trackMotion=false; // retain split requests and local connectivity
};

struct MpiIbmStats {
    unsigned roots=0,primary=0;
    std::uint64_t globalLeaves=0,sentKeys=0,receivedKeys=0,borderLeaves=0,interfaceBytes=0;
    double input=0,geometry=0,partition=0,refine=0,balance=0,exchange=0,classification=0,stitch=0,total=0;
    std::uint64_t frame=1,reusedLeaves=0,updatedVertices=0;
    unsigned changedRoots=0;
    bool held=false,remoteBalance=false,relabeled=false;
};

// Collective construction and output, one GPU per process on a homogeneous
// MPI communicator. The communicator is borrowed. Destruction is local.
class MpiIbm3D {
public:
    // Collective. Use the only visible device or the node-local rank.
    static int localDevice(MPI_Comm comm);
    MpiIbm3D(MPI_Comm comm,int device,const MpiIbmInput* root);
    ~MpiIbm3D();
    MpiIbm3D(const MpiIbm3D&)=delete;
    MpiIbm3D& operator=(const MpiIbm3D&)=delete;

    int device() const;
    PartitionView3D view() const;
    OcTreeHostData download() const;
    // Collective. Only rank zero supplies absolute vertex positions and
    // unchanged connectivity. A rejected frame leaves all old views valid.
    // After success reacquire each view, including on retained partitions.
    void updateGeometry(const mesh::Geometry* rootWall);
    const MpiIbmStats& stats() const;
    void write(const std::filesystem::path& sharedDirectory,bool inlineVtu=false) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace octree
