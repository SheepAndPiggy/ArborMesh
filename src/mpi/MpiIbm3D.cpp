#include "MpiIbm3D.hpp"
#include "OctreeNeighbors.cuh"
#include "OcTreeVtuWriter.hpp"
#include "../3D/IbmRank.hpp"
#include "RankFaces.hpp"

#include <algorithm>
#include <optional>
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

struct Outgoing {
    std::vector<int> counts,offsets;
    std::vector<MortonCode> keys;
};

struct Motion {
    Level level;
    Roots local;
    std::vector<mesh::Vec3d> seeds;
    mesh::Geometry wall;
    Outgoing sent;
    std::vector<MortonCode> received;
    Border border;
    std::vector<unsigned> fluid;
};

// Exclude self traffic before staging. If the local primary tree did not
// change, its outgoing closure is unchanged, regardless of incoming keys.
std::vector<MortonCode> exchangeSplits(const Group& g,const IbmRank* part,Outgoing& packet,
                                        MpiIbmStats& stats) {
    auto& [send,source,packed]=packet;
    std::vector<int> recv,dest;
    std::vector<MortonCode> received;
    g.local([&] {
        recv.resize(g.size);
        dest.resize(g.size);
        if (!part) {
            stats.sentKeys=packed.size();
            return;
        }
        const auto& req=part->requests;
        send.resize(g.size);
        source.resize(g.size);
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

// Payloads go only to face neighbors. Resolve all local preparation errors
// before posting the first receive on the private communicator.
RankFaces::Packets exchangeFaces(const Group& g,const RankFaces::Packets& send,MpiIbmStats& stats) {
    RankFaces::Packets recv;
    std::vector<std::uint64_t> out,in;
    std::vector<MPI_Request> pending;
    g.local([&] {
        recv.resize(g.size);
        in.resize(g.size);
        out.resize(g.size);
        for (int r=0;r<g.size;++r) {
            out[r]=send[r].size();
            stats.interfaceBytes+=out[r];
        }
    });
    mpi(MPI_Alltoall(out.data(),1,MPI_UINT64_T,in.data(),1,MPI_UINT64_T,g.comm));
    g.local([&] {
        std::size_t count=0;
        auto chunks=[](std::uint64_t bytes) {return bytes/INT_MAX+(bytes%INT_MAX!=0);};
        for (int r=0;r<g.size;++r) {
            recv[r].resize(in[r]);
            count+=chunks(in[r])+chunks(out[r]);
        }
        if (count>INT_MAX) throw std::length_error("too many MPI face packets");
        pending.resize(count);
    });
    unsigned i=0;
    for (int r=0;r<g.size;++r) for (std::size_t pos=0;pos<in[r];pos+=INT_MAX) {
        const auto n=std::min<std::size_t>(INT_MAX,in[r]-pos);
        mpi(MPI_Irecv(recv[r].data()+pos,int(n),MPI_BYTE,r,0,g.comm,&pending[i++]));
    }
    for (int r=0;r<g.size;++r) for (std::size_t pos=0;pos<out[r];pos+=INT_MAX) {
        const auto n=std::min<std::size_t>(INT_MAX,out[r]-pos);
        mpi(MPI_Isend(send[r].data()+pos,int(n),MPI_BYTE,r,0,g.comm,&pending[i++]));
    }
    mpi(MPI_Waitall(int(i),pending.data(),MPI_STATUSES_IGNORE));
    return recv;
}

// A component shared through many patches contributes one link per
// distinct pair of local labels. Only this graph is shared globally.
Stitch reconcile(const Group& g,const GridGeometry& grid,std::span<const Range> ranges,const Border& mine,
                 MpiIbmStats& stats) {
    std::optional<RankFaces> faces;
    RankFaces::Packets send;
    g.local([&] {
        faces.emplace(grid,ranges,g.rank,mine);
        send=faces->describe();
    });
    {
        const auto received=exchangeFaces(g,send,stats);
        g.local([&] {send=faces->match(received);});
    }
    const auto starts=exchangeFaces(g,send,stats);
    const auto& links=faces->links();
    static_assert(sizeof(RankFaces::Link)==2*sizeof(std::uint64_t));
    std::vector<RankFaces::Link> graph;
    std::vector<int> counts,offsets;
    g.local([&] {
        if (links.size()>INT_MAX/2) throw std::length_error("too many MPI component pairs");
        counts.resize(g.size);
        offsets.resize(g.size);
    });
    const int n=int(2*links.size());
    mpi(MPI_Allgather(&n,1,MPI_INT,counts.data(),1,MPI_INT,g.comm));
    g.local([&] {
        int words=0;
        for (int r=0;r<g.size;++r) {
            if (counts[r]>INT_MAX-words) throw std::length_error("MPI component graph too large");
            offsets[r]=words;
            words+=counts[r];
        }
        graph.resize(words/2);
    });
    mpi(MPI_Allgatherv(links.data(),n,MPI_UINT64_T,graph.data(),counts.data(),offsets.data(),
                       MPI_UINT64_T,g.comm));
    stats.interfaceBytes+=links.size()*sizeof(RankFaces::Link)*(g.size-1);
    Stitch result;
    g.local([&] {result=faces->finish(starts,graph);});
    return result;
}
} // namespace

struct MpiIbm3D::State {
    MPI_Comm comm;
    int rank,device;
    MpiIbmStats stats;
    std::vector<std::uint64_t> prefix;
    std::unique_ptr<IbmRank> part;
    std::unique_ptr<Motion> motion;

    void generate(const Group& g,GridGeometry grid,Level level,const std::vector<MortonCode>& roots,
                  const std::vector<Range>& ranges,const std::vector<mesh::Vec3d>& seeds,
                  const mesh::Geometry* nextWall,MpiIbmStats& next);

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
    mpi(MPI_Bcast(&in.trackMotion,1,MPI_C_BOOL,0,g.comm));
    g.broadcast(in.wall.positions);
    g.broadcast(in.wall.triangles);
    g.broadcast(in.seeds);
    GridGeometry grid;
    std::vector<unsigned> cuts;
    std::vector<MortonCode> roots;
    std::vector<Range> ranges;
    std::vector<std::array<MortonCode,2>> endpoints;
    g.local([&] {
        grid=OcTreeData::describeGrid(in.domain,in.rootSize,false,in.periodic);
        if (!in.level || in.level>grid.unitLevel)
            throw std::invalid_argument("invalid MPI mesh level");
        if (in.level>kBaseLevel && !closure::supported(grid,in.level))
            throw std::invalid_argument("MPI split encoding requires a spare lattice level beyond level 8");
        const auto count=std::uint64_t(grid.rootCount[0])*grid.rootCount[1]*grid.rootCount[2];
        if (count<unsigned(g.size)) throw std::invalid_argument("MPI needs at least one root per rank");
        for (std::uint64_t r=0;r<=unsigned(g.size);++r) cuts.push_back(unsigned(count*r/g.size));
        roots=rootInterval(grid,cuts[g.rank],cuts[g.rank+1]);
        endpoints.resize(g.size);
        ranges.resize(g.size);
        s.prefix.resize(g.size+1);
    });
    stats.input=MPI_Wtime()-start;
    auto begin=MPI_Wtime();
    g.local([&] {
        part.geometry.build(in.wall,{},false);
        if (in.trackMotion) s.motion=std::make_unique<Motion>();
        else in.wall={};
    });
    stats.geometry=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    if (in.predict && g.size>1 && in.level>1) {
        const auto first=cuts[g.rank],last=cuts[g.rank+1];
        std::vector<unsigned> weights,local;
        std::vector<int> counts,offsets;
        g.local([&] {
            if (cuts.back()>INT_MAX) throw std::length_error("MPI pilot root count exceeds INT_MAX");
            local=part.forecast(grid,roots,in.level);
            if (g.rank) return;
            weights.resize(cuts.back());
            for (int r=0;r<g.size;++r) {
                counts.push_back(int(cuts[r+1]-cuts[r]));
                offsets.push_back(int(cuts[r]));
            }
        });
        mpi(MPI_Gatherv(local.data(),int(local.size()),MPI_UNSIGNED,weights.data(),counts.data(),
                        offsets.data(),MPI_UNSIGNED,0,g.comm));
        g.local([&] {if (!g.rank) balanceCuts(cuts,weights);});
        // The final cut is the common total and needs no broadcast.
        mpi(MPI_Bcast(cuts.data(),g.size,MPI_UNSIGNED,0,g.comm));
        g.local([&] {
            if (first!=cuts[g.rank] || last!=cuts[g.rank+1])
                roots=rootInterval(grid,cuts[g.rank],cuts[g.rank+1]);
        });
    }
    const MortonCode bounds[]={roots.front(),lastDescendant(grid,roots.back(),kBaseLevel)};
    mpi(MPI_Allgather(bounds,2,MPI_UINT64_T,endpoints.data(),2,MPI_UINT64_T,g.comm));
    for (int r=0;r<g.size;++r) ranges[r]={endpoints[r][0],endpoints[r][1]};
    const auto range=ranges[g.rank];
    std::vector<mesh::Vec3d> seeds;
    g.local([&] {
        for (const auto p:in.seeds) {
            MortonCode key;
            if (!pointCode(grid,p,key)) throw std::invalid_argument("MPI seed outside domain");
            if (range.owns(key)) seeds.push_back(p);
        }
    });
    stats.roots=roots.size();
    stats.partition=MPI_Wtime()-begin;
    stats.changedRoots=stats.roots;
    s.generate(g,grid,in.level,roots,ranges,seeds,nullptr,stats);
    if (s.motion) {
        auto& history=*s.motion;
        history.level=in.level;
        history.local.codes=std::move(roots);
        history.local.ranges=std::move(ranges);
        history.seeds=std::move(seeds);
        history.wall=std::move(in.wall);
    }
    stats.total=MPI_Wtime()-start;
}

void MpiIbm3D::State::generate(const Group& g,GridGeometry grid,Level level,
        const std::vector<MortonCode>& roots,const std::vector<Range>& ranges,
        const std::vector<mesh::Vec3d>& seeds,const mesh::Geometry* nextWall,MpiIbmStats& next) {
    const bool changed=!nextWall || next.changedRoots;
    const auto range=ranges[g.rank];
    std::unique_ptr<IbmRank> fresh;
    Outgoing outgoing;
    std::vector<MortonCode> incoming;
    auto primary=[&](IbmRank& p) {
        p.refine(grid,roots,level);
        check(cudaStreamSynchronize(nullptr),"finish distributed primary tree");
        next.primary=p.tree.leafCount();
    };
    auto request=[&](IbmRank& p) {
        p.requests.build(p.tree.deviceView(),next.roots,level,ranges,{});
        if (!p.requests.ready) throw std::length_error("MPI split workspace unavailable");
    };
    // No remote result is needed until the split counts. Keep the
    // collective error check at the transfer boundary, not between kernels.
    auto begin=MPI_Wtime();
    g.local([&] {
        if (!changed) return;
        if (nextWall) {
            fresh=std::make_unique<IbmRank>();
            fresh->geometry.build(*nextWall,{},false);
            next.geometry=MPI_Wtime()-begin;
            begin=MPI_Wtime();
        }
        auto& p=fresh ? *fresh:*part;
        primary(p);
        next.refine=MPI_Wtime()-begin;
        if (level>kBaseLevel) {
            begin=MPI_Wtime();
            request(p);
            next.balance=MPI_Wtime()-begin;
        }
    });
    if (level>kBaseLevel) {
        begin=MPI_Wtime();
        incoming=exchangeSplits(g,changed ? (fresh ? fresh.get():part.get()) : nullptr,
                                changed ? outgoing:motion->sent,next);
        next.exchange=MPI_Wtime()-begin;
        next.remoteBalance=!changed && incoming!=motion->received;
    }
    const bool reuse=!changed && !next.remoteBalance;
    std::vector<std::uint64_t> offsets;
    Border boundary;
    // Finish local components while a different rank may still need
    // to reconstruct a tree after a remote CUT approached or receded.
    g.local([&] {
        offsets.resize(g.size+1);
        if (reuse) return;
        begin=MPI_Wtime();
        if (next.remoteBalance) {
            fresh=std::make_unique<IbmRank>();
            fresh->geometry.build(*nextWall,{},false);
            primary(*fresh);
            request(*fresh);
        }
        auto& p=fresh ? *fresh:*part;
        if (level>kBaseLevel) {
            p.complete(range,roots,level,g.rank,incoming);
            check(cudaStreamSynchronize(nullptr),"finish distributed balance");
            next.balance+=MPI_Wtime()-begin;
        }
        begin=MPI_Wtime();
        boundary=p.classify(range,seeds,g.size>1);
        next.classification=MPI_Wtime()-begin;
    });
    auto& p=fresh ? *fresh:*part;
    const std::uint64_t owned=p.tree.leafCount();
    if (reuse) {
        next.reusedLeaves=owned;
        next.primary=stats.primary;
    }
    begin=MPI_Wtime();
    mpi(MPI_Allgather(&owned,1,MPI_UINT64_T,offsets.data()+1,1,MPI_UINT64_T,g.comm));
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    next.globalLeaves=offsets.back();
    const auto& border=reuse ? motion->border:boundary;
    next.borderLeaves=border.leaves.size();
    next.classification+=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    auto local=reconcile(g,grid,ranges,border,next);
    next.stitch=MPI_Wtime()-begin;
    begin=MPI_Wtime();
    // The local graph can be unchanged while a remote opening changes
    // its reachable labels. Stage all writes until every rank succeeds.
    next.relabeled=reuse && local.fluidLabels!=motion->fluid;
    IbmRank::Publication publication;
    g.local([&] {
        p.stage(publication,local,offsets,!reuse || next.relabeled);
        check(cudaStreamSynchronize(nullptr),"stage MPI mesh");
    });
    p.publish(publication,bool(motion));
    if (fresh) part.swap(fresh);
    prefix.swap(offsets);
    if (motion) {
        if (changed) motion->sent=std::move(outgoing);
        if (!reuse) {
            motion->received=std::move(incoming);
            motion->border=std::move(boundary);
        }
        motion->fluid=std::move(local.fluidLabels);
    }
    next.classification+=MPI_Wtime()-begin;
}

void MpiIbm3D::updateGeometry(const mesh::Geometry* rootWall) {
    auto& s=*state_;
    const auto start=MPI_Wtime();
    Group g(s.comm);
    Restore restore;
    struct Edit {std::uint64_t vertex;mesh::Vec3d point;};
    std::vector<Edit> edits;
    Changes bounds{};
    g.local([&] {
        if (!s.motion) throw std::logic_error("enable trackMotion before MPI updates");
        restore.bind(s.device);
        if (g.rank) return;
        if (!rootWall) throw std::invalid_argument("missing MPI motion frame");
        const auto& prior=s.motion->wall;
        bounds=changedBounds(prior,*rootWall,false);
        for (std::size_t i=0;i<prior.positions.size();++i) {
            const auto a=prior.positions[i],b=rootWall->positions[i];
            if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z))
                throw std::invalid_argument("invalid MPI vertex");
            if (a.x!=b.x || a.y!=b.y || a.z!=b.z) edits.push_back({i,b});
        }
    });
    g.broadcast(edits);
    auto& history=*s.motion;
    MpiIbmStats next;
    next.frame=s.stats.frame+1;
    next.roots=s.stats.roots;
    next.updatedVertices=edits.size();
    if (edits.empty()) {
        next.held=true;
        next.globalLeaves=s.stats.globalLeaves;
        next.primary=s.stats.primary;
        next.borderLeaves=s.stats.borderLeaves;
        next.reusedLeaves=s.part->tree.leafCount();
        next.input=MPI_Wtime()-start;
    } else {
        const auto grid=s.part->tree.grid();
        static_assert(std::is_trivially_copyable_v<Changes>);
        mpi(MPI_Bcast(&bounds,sizeof(bounds),MPI_BYTE,0,g.comm));
        next.changedRoots=countChangedRoots(history.local,grid,bounds);
        // Each changed vertex is sent once. The edit buffer doubles as
        // the rollback log until every rank accepts its new publication.
        auto apply=[&] {
            for (auto& e:edits) std::swap(history.wall.positions[e.vertex],e.point);
        };
        apply();
        next.input=MPI_Wtime()-start;
        try {
            s.generate(g,grid,history.level,history.local.codes,history.local.ranges,history.seeds,&history.wall,next);
        } catch (...) {
            apply();
            throw;
        }
    }
    next.total=MPI_Wtime()-start;
    s.stats=next;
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
