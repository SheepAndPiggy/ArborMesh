#include "MpiIbm3D.hpp"
#include "OctreeNeighbors.cuh"
#include "OcTreeVtuWriter.hpp"
#include "../3D/IbmRank.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <type_traits>

namespace octree {
namespace {
using namespace partition;
using gpu::check;

void mpi(int result) {
    if (result==MPI_SUCCESS) return;
    char message[MPI_MAX_ERROR_STRING];
    int size=0;
    MPI_Error_string(result,message,&size);
    throw std::runtime_error(std::string(message,size));
}

struct Group {
    MPI_Comm comm;
    int rank,size;

    explicit Group(MPI_Comm supplied) {
        int inter=0;
        mpi(MPI_Comm_test_inter(supplied,&inter));
        if (inter) throw std::invalid_argument("IBM generation needs an intracommunicator");
        mpi(MPI_Comm_dup(supplied,&comm));
        mpi(MPI_Comm_rank(comm,&rank));
        mpi(MPI_Comm_size(comm,&size));
    }
    ~Group() {MPI_Comm_free(&comm);}
    Group(const Group&)=delete;

    // No rank may enter the next transfer while another unwinds a local
    // device, allocation or input failure. Report the first failing rank.
    template<class F> void local(F fn) const {
        char message[512]{};
        int bad=size;
        try {fn();}
        catch (const std::exception& e) {
            bad=rank;
            std::snprintf(message,sizeof(message),"%s",e.what());
        } catch (...) {
            bad=rank;
            std::snprintf(message,sizeof(message),"unknown partition error");
        }
        int failed;
        mpi(MPI_Allreduce(&bad,&failed,1,MPI_INT,MPI_MIN,comm));
        if (failed<size) {
            mpi(MPI_Bcast(message,sizeof(message),MPI_CHAR,failed,comm));
            throw std::runtime_error("MPI rank "+std::to_string(failed)+": "+message);
        }
    }

    template<class T> void broadcast(std::vector<T>& data) const {
        static_assert(std::is_trivially_copyable_v<T>);
        std::uint64_t count=data.size();
        mpi(MPI_Bcast(&count,1,MPI_UINT64_T,0,comm));
        local([&] {if (rank) data.resize(count);});
        auto* bytes=reinterpret_cast<char*>(data.data());
        for (std::size_t pos=0;pos<count*sizeof(T);) {
            const auto n=std::min<std::size_t>(INT_MAX,count*sizeof(T)-pos);
            mpi(MPI_Bcast(bytes+pos,int(n),MPI_BYTE,0,comm));
            pos+=n;
        }
    }

    // Point-to-point records are ordered on this private communicator.
    // Chunk in bytes rather than assuming 64-bit MPI counts.
    template<class T> void transfer(std::vector<T>& data,int from,int to) const {
        static_assert(std::is_trivially_copyable_v<T>);
        auto* p=reinterpret_cast<char*>(data.data());
        const auto bytes=data.size()*sizeof(T);
        for (std::size_t pos=0;pos<bytes;) {
            const auto n=std::min<std::size_t>(INT_MAX,bytes-pos);
            if (rank==from) mpi(MPI_Send(p+pos,int(n),MPI_BYTE,to,0,comm));
            else mpi(MPI_Recv(p+pos,int(n),MPI_BYTE,from,0,comm,MPI_STATUS_IGNORE));
            pos+=n;
        }
    }
};

struct Restore {
    int previous=-1;
    void bind(int device) {
        check(cudaGetDevice(&previous),"read MPI current device");
        check(cudaSetDevice(device),"select MPI mesh device");
    }
    ~Restore() {if (previous>=0) cudaSetDevice(previous);}
};

void selectDevice(const Group& group,int device,Restore& restore) {
    cudaUUID_t uuid{};
    std::vector<cudaUUID_t> devices;
    group.local([&] {
        restore.bind(device);
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props,device),"read MPI device identity");
        uuid=props.uuid;
        devices.resize(group.size);
    });
    mpi(MPI_Allgather(&uuid,sizeof(uuid),MPI_BYTE,devices.data(),sizeof(uuid),MPI_BYTE,group.comm));
    group.local([&] {
        for (int i=0;i<group.rank;++i)
            if (!std::memcmp(&devices[i],&uuid,sizeof(uuid)))
                throw std::invalid_argument("MPI ranks must own distinct GPUs");
    });
}

// Exclude self traffic before staging. The sorted split keys for each
// owner are already contiguous on the source device.
std::vector<MortonCode> exchangeSplits(const Group& g,IbmRank& part,MpiIbmStats& stats) {
    const auto& req=part.requests;
    std::vector<int> send,recv,source,dest;
    std::vector<MortonCode> packed,received;
    g.local([&] {
        send.resize(g.size);
        recv.resize(g.size);
        source.resize(g.size);
        dest.resize(g.size);
        for (int r=0;r<g.size;++r) if (r!=g.rank) {
            const auto n=req.first[r+1]-req.first[r];
            if (stats.sentKeys+n>INT_MAX) throw std::length_error("MPI outbound split count exceeds INT_MAX");
            source[r]=int(stats.sentKeys);
            send[r]=int(n);
            stats.sentKeys+=n;
        }
        packed.resize(stats.sentKeys);
        for (int r=0;r<g.size;++r) if (send[r])
            check(cudaMemcpy(packed.data()+source[r],req.keys.data()+req.first[r],
                             send[r]*sizeof(MortonCode),cudaMemcpyDeviceToHost),"stage MPI split keys");
    });
    mpi(MPI_Alltoall(send.data(),1,MPI_INT,recv.data(),1,MPI_INT,g.comm));
    g.local([&] {
        for (int r=0;r<g.size;++r) {
            dest[r]=int(stats.receivedKeys);
            stats.receivedKeys+=recv[r];
            if (stats.receivedKeys>INT_MAX) throw std::length_error("MPI inbound split count exceeds INT_MAX");
        }
        received.resize(stats.receivedKeys);
    });
    mpi(MPI_Alltoallv(packed.data(),send.data(),source.data(),MPI_UINT64_T,received.data(),recv.data(),
                      dest.data(),MPI_UINT64_T,g.comm));
    return received;
}

using Counts=std::array<std::uint64_t,3>;

// Reconcile exterior components on the coordinator. Only interface rows
// and seed labels travel here; complete owned trees stay on their GPUs.
Stitch reconcile(const Group& g,const GridGeometry& grid,const Roots& plan,Border& mine,MpiIbmStats& stats) {
    std::vector<Border> boundary;
    std::vector<Counts> sizes;
    g.local([&] {
        if (!g.rank) {
            boundary.resize(g.size);
            sizes.resize(g.size);
        }
    });
    Counts counts{mine.leaves.size(),mine.labels.size(),mine.seeds.size()};
    mpi(MPI_Gather(counts.data(),3,MPI_UINT64_T,sizes.data(),3,MPI_UINT64_T,0,g.comm));
    g.local([&] {
        if (g.rank) return;
        boundary[0]=std::move(mine);
        for (int r=1;r<g.size;++r) {
            boundary[r].leaves.resize(sizes[r][0]);
            boundary[r].labels.resize(sizes[r][1]);
            boundary[r].seeds.resize(sizes[r][2]);
        }
    });
    for (int r=1;r<g.size;++r) if (!g.rank || r==g.rank) {
        auto& b=g.rank ? mine : boundary[r];
        g.transfer(b.leaves,r,0);
        g.transfer(b.labels,r,0);
        g.transfer(b.seeds,r,0);
    }
    if (g.rank) stats.interfaceBytes=counts[0]*sizeof(HaloLeaf3D)+(counts[1]+counts[2])*sizeof(unsigned);
    std::vector<Stitch> result;
    g.local([&] {
        if (g.rank) return;
        result=stitch(grid,plan.ranges,boundary);
        for (int r=0;r<g.size;++r)
            sizes[r]={result[r].faces.size(),result[r].ghosts.size(),result[r].fluidLabels.size()};
    });
    mpi(MPI_Scatter(sizes.data(),3,MPI_UINT64_T,counts.data(),3,MPI_UINT64_T,0,g.comm));
    Stitch own;
    g.local([&] {
        if (g.rank) {
            own.faces.resize(counts[0]);
            own.ghosts.resize(counts[1]);
            own.fluidLabels.resize(counts[2]);
            stats.interfaceBytes+=counts[0]*sizeof(InterfaceFace3D)+counts[1]*sizeof(HaloLeaf3D)+
                                  counts[2]*sizeof(unsigned);
        } else own=std::move(result[0]);
    });
    for (int r=1;r<g.size;++r) if (!g.rank || r==g.rank) {
        auto& s=g.rank ? own : result[r];
        g.transfer(s.faces,0,r);
        g.transfer(s.ghosts,0,r);
        g.transfer(s.fluidLabels,0,r);
    }
    return own;
}
} // namespace

struct MpiIbm3D::State {
    MPI_Comm comm;
    int rank,device;
    MpiIbmStats stats;
    std::vector<std::uint64_t> prefix;
    std::unique_ptr<IbmRank> part;

    ~State() {
        if (!part) return;
        int previous;
        const bool restore=cudaGetDevice(&previous)==cudaSuccess;
        cudaSetDevice(device);
        part.reset();
        if (restore) cudaSetDevice(previous);
    }
};

int MpiIbm3D::localDevice(MPI_Comm comm) {
    MPI_Comm node;
    mpi(MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&node));
    int rank,count;
    mpi(MPI_Comm_rank(node,&rank));
    mpi(MPI_Comm_free(&node));
    if (cudaGetDeviceCount(&count)!=cudaSuccess || !count) return -1;
    return count==1 ? 0 : rank;
}

MpiIbm3D::MpiIbm3D(MPI_Comm comm,int device,const MpiIbmInput* root) {
    const auto start=MPI_Wtime();
    Group g(comm);
    Restore restore;
    selectDevice(g,device,restore);
    MpiIbmInput in;
    g.local([&] {
        state_=std::make_unique<State>();
        state_->comm=comm;
        state_->rank=g.rank;
        state_->device=device;
        state_->part=std::make_unique<IbmRank>();
        if (!g.rank) {
            if (!root || root->wall.triangles.empty() || root->seeds.empty())
                throw std::invalid_argument("rank zero needs a nonempty surface and fluid seeds");
            in=*root;
        }
    });
    auto& s=*state_;
    auto& stats=s.stats;
    auto& part=*s.part;
    static_assert(std::is_trivially_copyable_v<Domain>);
    mpi(MPI_Bcast(&in.domain,sizeof(in.domain),MPI_BYTE,0,g.comm));
    mpi(MPI_Bcast(&in.rootSize,sizeof(in.rootSize),MPI_BYTE,0,g.comm));
    mpi(MPI_Bcast(&in.level,1,MPI_UINT8_T,0,g.comm));
    mpi(MPI_Bcast(&in.periodic,1,MPI_UINT8_T,0,g.comm));
    mpi(MPI_Bcast(&in.predict,1,MPI_C_BOOL,0,g.comm));
    g.broadcast(in.wall.positions);
    g.broadcast(in.wall.triangles);
    g.broadcast(in.seeds);
    GridGeometry grid;
    Roots plan;
    g.local([&] {
        grid=OcTreeData::describeGrid(in.domain,in.rootSize,false,in.periodic);
        if (!in.level || in.level>grid.unitLevel)
            throw std::invalid_argument("invalid MPI mesh level");
        if (in.level>kBaseLevel && !closure::supported(grid,in.level))
            throw std::invalid_argument("MPI split encoding requires a spare lattice level beyond level 8");
        plan=divide(grid,g.size);
        s.prefix.resize(g.size+1);
    });
    stats.input=MPI_Wtime()-start;
    auto begin=MPI_Wtime();
    g.local([&] {
        part.geometry.build(in.wall,{},false);
        in.wall={};
    });
    stats.geometry=MPI_Wtime()-begin;
    auto roots=[&] {
        return std::span<const MortonCode>(plan.codes).subspan(
            plan.first[g.rank],plan.first[g.rank+1]-plan.first[g.rank]);
    };
    begin=MPI_Wtime();
    if (in.predict && g.size>1 && in.level>1) {
        std::vector<unsigned> weights,local;
        std::vector<int> counts,offsets;
        g.local([&] {
            if (plan.codes.size()>INT_MAX) throw std::length_error("MPI pilot root count exceeds INT_MAX");
            local=part.forecast(grid,roots(),in.level);
            weights.resize(plan.codes.size());
            for (int r=0;r<g.size;++r) {
                counts.push_back(int(plan.first[r+1]-plan.first[r]));
                offsets.push_back(int(plan.first[r]));
            }
        });
        mpi(MPI_Allgatherv(local.data(),int(local.size()),MPI_UNSIGNED,weights.data(),counts.data(),
                           offsets.data(),MPI_UNSIGNED,g.comm));
        g.local([&] {rebalance(plan,grid,weights);});
    }
    const auto range=plan.ranges[g.rank];
    std::vector<mesh::Vec3d> seeds;
    g.local([&] {
        for (const auto p:in.seeds) {
            MortonCode key;
            if (!pointCode(grid,p,key)) throw std::invalid_argument("MPI seed outside domain");
            if (range.owns(key)) seeds.push_back(p);
        }
    });
    stats.roots=roots().size();
    stats.partition=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    g.local([&] {
        part.refine(grid,roots(),in.level);
        check(cudaStreamSynchronize(nullptr),"finish distributed primary tree");
    });
    stats.primary=part.tree.leafCount();
    stats.refine=MPI_Wtime()-begin;
    if (in.level>kBaseLevel) {
        begin=MPI_Wtime();
        g.local([&] {
            part.requests.build(part.tree.deviceView(),stats.roots,in.level,plan.ranges,plan.region);
            if (!part.requests.ready) throw std::length_error("MPI split workspace unavailable");
        });
        stats.balance=MPI_Wtime()-begin;
        begin=MPI_Wtime();
        const auto keys=exchangeSplits(g,part,stats);
        stats.exchange=MPI_Wtime()-begin;
        begin=MPI_Wtime();
        g.local([&] {
            part.complete(range,roots(),in.level,g.rank,keys);
            check(cudaStreamSynchronize(nullptr),"finish distributed balance");
        });
        stats.balance+=MPI_Wtime()-begin;
    }
    const std::uint64_t owned=part.tree.leafCount();
    mpi(MPI_Allgather(&owned,1,MPI_UINT64_T,s.prefix.data()+1,1,MPI_UINT64_T,g.comm));
    std::partial_sum(s.prefix.begin(),s.prefix.end(),s.prefix.begin());
    stats.globalLeaves=s.prefix.back();
    begin=MPI_Wtime();
    Border border;
    g.local([&] {border=part.classify(range,seeds,g.size>1);});
    stats.borderLeaves=border.leaves.size();
    stats.classification=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    const auto local=reconcile(g,grid,plan,border,stats);
    stats.stitch=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    g.local([&] {
        part.offsets.upload(s.prefix);
        part.publish(local);
        check(cudaStreamSynchronize(nullptr),"publish MPI mesh");
    });
    stats.classification+=MPI_Wtime()-begin;
    stats.total=MPI_Wtime()-start;
}

MpiIbm3D::~MpiIbm3D()=default;
int MpiIbm3D::device() const {return state_->device;}
const MpiIbmStats& MpiIbm3D::stats() const {return state_->stats;}

PartitionView3D MpiIbm3D::view() const {
    const auto& s=*state_;
    const auto& p=*s.part;
    const auto t=p.tree.deviceView();
    return {t.grid,t.codes,t.levels,t.flags,t.zones,p.ghosts.data(),p.faces.data(),t.count,
            unsigned(p.ghosts.size()),unsigned(p.faces.size()),unsigned(s.rank),s.prefix[s.rank],
            s.prefix.size()==3 ? s.prefix[1-s.rank] : UINT64_MAX,p.offsets.data(),unsigned(s.prefix.size()-1)};
}

OcTreeHostData MpiIbm3D::download() const {
    Restore restore;
    restore.bind(device());
    return state_->part->tree.download();
}

void MpiIbm3D::write(const std::filesystem::path& dir,bool inlineVtu) const {
    Group g(state_->comm);
    g.local([&] {
        if (!g.rank && !std::filesystem::create_directory(dir))
            throw std::invalid_argument("distributed output requires a new shared directory");
    });
    g.local([&] {
        Restore restore;
        restore.bind(device());
        const auto file=(dir/("part"+std::to_string(g.rank)+".vtu")).string();
        if (inlineVtu) writeVtuInline(file,state_->part->tree);
        else writeVtu(file,state_->part->tree);
    });
    g.local([&] {if (!g.rank) partition::writeIndex(dir,g.size);});
}
} // namespace octree
