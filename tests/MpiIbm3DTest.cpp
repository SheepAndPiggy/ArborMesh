// Hardware acceptance only. Rank zero builds an independent full tree for
// comparison. Neither the MPI generator nor normal output gathers owned leaves.
#include "MpiIbm3D.hpp"
#include "FacePatches3D.hpp"
#include "BackgroundQuality.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <iostream>
#include <set>
#include <type_traits>

namespace {
using namespace octree;
void require(bool ok,const char* reason) {if (!ok) throw std::runtime_error(reason);}

template<class T>
std::vector<T> read(const T* src,unsigned n) {
    std::vector<T> rows(n);
    if (n) gpu::check(cudaMemcpy(rows.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost),"read MPI test rows");
    return rows;
}

std::vector<std::uint64_t> counts(MPI_Comm comm,unsigned n) {
    int size;
    MPI_Comm_size(comm,&size);
    std::vector<std::uint64_t> total(size+1);
    const std::uint64_t count=n;
    MPI_Allgather(&count,1,MPI_UINT64_T,total.data()+1,1,MPI_UINT64_T,comm);
    for (int r=0;r<size;++r) total[r+1]+=total[r];
    return total;
}

template<class T>
std::vector<T> gather(MPI_Comm comm,const std::vector<T>& rows,const std::vector<std::uint64_t>& start) {
    static_assert(std::is_trivially_copyable_v<T>);
    require(start.back()<=INT_MAX/sizeof(T),"use a smaller reference test");
    std::vector<int> bytes,offset;
    for (unsigned r=1;r<start.size();++r) {
        bytes.push_back((start[r]-start[r-1])*sizeof(T));
        offset.push_back(start[r-1]*sizeof(T));
    }
    int rank;
    MPI_Comm_rank(comm,&rank);
    std::vector<T> all(rank ? 0 : start.back());
    MPI_Gatherv(rows.data(),bytes[rank],MPI_BYTE,all.data(),bytes.data(),offset.data(),MPI_BYTE,0,comm);
    return all;
}

void compare(MPI_Comm comm,int device,const MpiIbmInput& input,const MpiIbm3D* currentFrame=nullptr) {
    int rank,size;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&size);
    std::unique_ptr<MpiIbm3D> reference;
    if (!currentFrame) reference=std::make_unique<MpiIbm3D>(comm,device,rank ? nullptr : &input);
    const auto& mesh=currentFrame ? *currentFrame:*reference;
    int current=-1;
    gpu::check(cudaGetDevice(&current),"read restored MPI device");
    const auto v=mesh.view();
    require(current==device && mesh.device()==device && v.rank==unsigned(rank) && v.rankCount==unsigned(size),
            "MPI device or rank");
    const auto offsets=counts(comm,v.count),face=counts(comm,v.faceCount),ghost=counts(comm,v.ghostCount);
    const auto& stats=mesh.stats();
    require(read(v.offsets,size+1)==offsets && stats.globalLeaves==offsets.back() && v.base==offsets[rank] &&
            v.grid==OcTreeData::describeGrid(input.domain,input.rootSize,false,input.periodic),"MPI layout");
    const auto h=mesh.download();
    const auto codes=gather(comm,h.codes,offsets);
    const auto levels=gather(comm,h.levels,offsets);
    const auto flags=gather(comm,h.flags,offsets);
    const auto zones=gather(comm,h.zones,offsets);
    const auto faces=gather(comm,read(v.faces,v.faceCount),face);
    const auto ghosts=gather(comm,read(v.ghosts,v.ghostCount),ghost);
    const std::uint64_t traffic[]={stats.sentKeys,stats.receivedKeys};
    std::uint64_t total[2]{};
    MPI_Reduce(traffic,total,2,MPI_UINT64_T,MPI_SUM,0,comm);
    if (rank) return;
    require(total[0]==total[1],"lost split requests");

    surface::SurfaceData wall(input.wall);
    OcTreeData tree(input.domain,input.rootSize,input.periodic);
    tree.refineToSurface(wall,input.level);
    tree.balance();
    tree.classifyZonesFromSeeds(input.seeds);
    mesh::checkBackground(tree.deviceView());
    const auto ref=tree.download();
    require(codes==ref.codes && levels==ref.levels,"MPI leaf keys");
    require(flags==ref.flags && zones==ref.zones,"MPI flags or zones");

    std::vector<PartitionView3D> views(size);
    for (unsigned r=0;r<views.size();++r) {
        auto& p=views[r];
        p.grid=v.grid;
        p.offsets=offsets.data();
        p.base=offsets[r];
        p.count=offsets[r+1]-p.base;
        p.codes=codes.data()+p.base;
        p.levels=levels.data()+p.base;
        p.faceCount=face[r+1]-face[r];
        p.ghostCount=ghost[r+1]-ghost[r];
        if (p.faceCount) p.faces=faces.data()+face[r];
        if (p.ghostCount) p.ghosts=ghosts.data()+ghost[r];
    }
    for (unsigned r=0;r<views.size();++r) {
        const auto& p=views[r];
        std::set<std::uint64_t> used;
        for (unsigned i=0;i<p.faceCount;++i) {
            const auto f=p.faces[i];
            const auto& peer=views.at(f.peer);
            require(f.peer!=r && f.local<p.count && f.ghost<p.ghostCount && f.reverse<peer.faceCount &&
                    f.direction<6,"invalid directed face");
            const auto g=p.ghosts[f.ghost];
            const auto gid=p.remoteId(f);
            require(g.local<peer.count && g.code==codes[gid] && g.level==levels[gid] &&
                    g.flags==flags[gid] && g.zone==zones[gid],"stale ghost");
            used.insert(gid);
            const auto opp=peer.faces[f.reverse];
            require(opp.peer==r && opp.local==g.local && opp.ghost<peer.ghostCount && opp.reverse==i &&
                    opp.owner!=f.owner && opp.periodic==f.periodic && (opp.direction^1)==f.direction &&
                    peer.key(opp)==p.key(f),"invalid reverse row");
            const auto a=p.rectangle(f),b=peer.rectangle(opp);
            for (int d=0;d<3;++d) {
                const auto shift=d==f.direction/2 ? f.shift(v.grid) : 0.;
                require(a.lo[d]==b.lo[d]+shift && a.hi[d]==b.hi[d]+shift,"mismatched face geometry");
            }
        }
        require(used.size()==p.ghostCount,"unused or repeated ghosts");
    }
    mesh3d::FacePatches3D table;
    const auto all=table.build(tree.deviceView());
    const auto owner=[&](unsigned i) {return std::upper_bound(offsets.begin(),offsets.end(),i)-offsets.begin()-1;};
    unsigned pairs=0,fine=0,wrap=0;
    for (unsigned pos=0;pos<all.count;) {
        const auto n=std::min(65536u,all.count-pos);
        for (auto f:read(all.patches+pos,n)) {
            if (f.neighbor==mesh3d::missing || owner(f.owner)==owner(f.neighbor)) continue;
            const auto& p=views[owner(f.owner)];
            const auto row=p.interface(f.owner-p.base,f.direction);
            const bool fan=f.ownerPart!=mesh3d::FacePatch3D::whole;
            require(row.count==(fan ? 4u : 1u),"missing MPI face");
            const auto& a=p.faces[row.first+(fan ? f.ownerPart : 0u)];
            require(a.owner && p.remoteId(a)==f.neighbor && a.quadrant==f.ownerPart &&
                    a.periodic==(f.boundary==mesh3d::Boundary::Periodic),"wrong MPI subface");
            ++pairs;
            fine+=fan;
            wrap+=a.periodic;
        }
        pos+=n;
    }
    require(2ull*pairs==faces.size(),"extra MPI faces");
    std::cout<<"ranks="<<size<<" level="<<unsigned(input.level)<<" seeds="<<input.seeds.size()
             <<" predict="<<input.predict<<" leaves="<<codes.size()<<" patches="<<pairs
             <<" hanging="<<fine<<" periodic="<<wrap<<" keys="<<total[0]<<std::endl;
}

// A zero-thickness sheet closes a periodic duct. Shortening its upper
// edge opens the entire far end even on ranks with no local refinement.
void motion(MPI_Comm comm) {
    int rank,size;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&size);
    const int device=MpiIbm3D::localDevice(comm);
    gpu::check(cudaSetDevice(device),"MPI moving reference");
    MpiIbmInput q;
    q.domain={{-2,-2,-8},{2,2,8}};
    q.rootSize={1,1,1};
    q.level=5;
    q.seeds={{-1.75,-1.75,-7.65}};
    q.periodic=PeriodicAxes::X|PeriodicAxes::Y;
    q.trackMotion=true;
    auto plate=[](double z,double edge,double bend) {
        return mesh::Geometry{{{-2,-2,z},{edge,-2,z},{edge,2,z+bend},{-2,2,z}},{{0,1,2},{2,3,0}}};
    };
    q.wall=plate(-5.44,2.,0.);
    MpiIbm3D mesh(comm,device,rank ? nullptr : &q);
    compare(comm,device,q,&mesh);
    unsigned retained=0,relabeled=0,balance=0;
    for (auto [z,edge,bend]:std::initializer_list<std::array<double,3>>{
             {-5.44,1.35,.1},{-5.44,2.,0.},{-5.44,2.,0.},{-4.04,2.,0.},
             {-3.96,2.,0.},{-.04,1.6,-.08},{.04,1.6,.15},{4.02,2.,0.},{-5.44,2.,0.}}) {
        const auto before=mesh.view();
        const auto frame=mesh.stats().frame;
        q.wall=plate(z,edge,bend);
        mesh.updateGeometry(rank ? nullptr : &q.wall);
        const auto& s=mesh.stats();
        const auto now=mesh.view();
        require(s.frame==frame+1 && s.held==(frame==3),"wrong frame or hold");
        if (s.reusedLeaves) {
            require(s.reusedLeaves==now.count && before.codes==now.codes && before.flags==now.flags &&
                    before.levels==now.levels,"changed retained partition");
            require(s.relabeled==(before.zones!=now.zones),"wrong retained zone publication");
            retained+=!s.held;
        }
        if (s.held) require(now.faces==before.faces && now.offsets==before.offsets &&
                             !s.sentKeys && !s.interfaceBytes,"held frame communicated topology");
        relabeled+=s.relabeled;
        balance+=s.remoteBalance;
        compare(comm,device,q,&mesh);
        if (frame==2) {
            for (bool cut:{false,true}) {
                auto bad=plate(-7.65,2.,0.);
                if (!cut) std::swap(bad.triangles[1].v0,bad.triangles[1].v1);
                bool rejected=false;
                try {mesh.updateGeometry(rank ? nullptr : &bad);}
                catch (const std::exception& e) {
                    rejected=std::string_view(e.what()).find(cut ? "seed intersects":"triangle indices")!=
                        std::string_view::npos;
                }
                require(rejected && mesh.stats().frame==frame+1 && mesh.view().codes==now.codes &&
                        mesh.view().zones==now.zones && mesh.view().faces==now.faces,
                        "failed MPI move changed the published mesh");
                compare(comm,device,q,&mesh);
            }
        }
    }
    const unsigned metrics[]={retained,relabeled,balance};
    unsigned totals[3]{};
    MPI_Allreduce(metrics,totals,3,MPI_UNSIGNED,MPI_SUM,comm);
    if (!rank) std::cout<<"retained_ranks="<<totals[0]<<" remote_labels="<<totals[1]
                       <<" remote_balance="<<totals[2]<<std::endl;
    if (size==2 || size==4)
        require(totals[0] && totals[1] && totals[2],"missing distributed motion coverage");
}

void check(MPI_Comm comm,unsigned level,double half,bool sweep) {
    int rank;
    MPI_Comm_rank(comm,&rank);
    const int device=MpiIbm3D::localDevice(comm);
    gpu::check(cudaSetDevice(device),"set reference device");
    MpiIbmInput q;
    q.domain={{-2,-1.5,-1},{2,1.5,1}};
    q.rootSize={1.,.75,.5};
    q.periodic=PeriodicAxes::X|PeriodicAxes::Z;
    q.seeds={{-1.9,-1.4,-.97}};
    for (int i=0;i<8;++i)
        q.wall.positions.push_back({i&1 ? .69 : -.55, i&2 ? .45 : -.61, i&4 ? .43 : -.35});
    for (auto f:std::initializer_list<std::array<unsigned,4>>{
             {0,2,6,4},{1,5,7,3},{0,4,5,1},{2,3,7,6},{0,1,3,2},{4,6,7,5}}) {
        q.wall.triangles.push_back({f[0],f[1],f[2]});
        q.wall.triangles.push_back({f[0],f[2],f[3]});
    }
    if (half || sweep) {
        q.level=level;
        q.seeds={{-1.4,-1.4,-.9}};
        for (auto& p:q.wall.positions)
            p={std::copysign(.35,p.x),std::copysign(.35,p.y),std::copysign(.35,p.z)};
        if (sweep) {
            q.rootSize={.75,.75,.75};
            for (auto [x,y,z]:std::initializer_list<std::array<int,3>>{
                     {16,16,16},{64,64,64},{128,128,128},{192,128,80},
                     {256,256,256},{372,372,372},{468,468,468}}) {
                q.domain={{-.375*x,-.375*y,-.375*z},{.375*x,.375*y,.375*z}};
                q.predict=false;
                compare(comm,device,q);
                if (x==192) {
                    q.predict=true;
                    compare(comm,device,q);
                }
            }
            return;
        }
        q.domain={{-half,-half,-half},{half,half,half}};
        q.rootSize={half/2,half/2,half/2};
        compare(comm,device,q);
        return;
    }
    compare(comm,device,q);
    q.level=level;
    compare(comm,device,q);
    q.predict=true;
    q.seeds.push_back({0.,0.,0.});
    q.periodic=PeriodicAxes::All;
    compare(comm,device,q);
    q.seeds[1]=q.wall.positions.back();
    bool rejected=false;
    try {MpiIbm3D bad(comm,device,rank ? nullptr : &q);}
    catch (const std::exception& e) {
        rejected=std::string_view(e.what()).find("seed intersects surface")!=std::string_view::npos;
    }
    require(rejected,"collective rejection of a CUT seed");
}
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        const bool scale=argc==4 && std::string_view(argv[1])=="--scale";
        const bool sweep=argc==2 && std::string_view(argv[1])=="--root-sweep";
        const bool moving=argc==2 && std::string_view(argv[1])=="--motion";
        require(argc<=2 || scale,"usage: mpi_ibm_test [level | --scale level half-extent | --root-sweep | --motion]");
        const auto level=argc>1 && !sweep && !moving ? std::stoul(argv[scale ? 2 : 1]) : 6;
        const auto half=scale ? std::stod(argv[3]) : 0.;
        require(level>=4 && level<=(scale ? 12u : 9u) && (!scale || half==1.5 || half==2.),
                "use level 4..9, or --scale 4..12 with half-extent 1.5 or 2");
        MPI_Comm reversed;
        MPI_Comm_split(MPI_COMM_WORLD,0,size-1-rank,&reversed);
        if (moving) motion(reversed);
        else check(reversed,level,half,sweep);
        MPI_Comm_free(&reversed);
        if (!rank) std::cout<<"MPI IBM checks passed"<<std::endl;
    } catch (const std::exception& e) {
        std::cerr<<"world rank "<<rank<<": "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
