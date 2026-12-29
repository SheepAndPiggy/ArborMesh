// Explicit hardware acceptance. Never run as part of an ordinary CTest suite.
#include "MultiGpuIbm3D.hpp"
#include "FacePatches3D.hpp"
#include "BackgroundQuality.hpp"
#include "RootSpacing.hpp"
#include <cmath>
#include <iostream>
#include <set>
#include <numeric>
#include <algorithm>
#include <tuple>

namespace {
using namespace octree;
void require(bool ok,const char* reason) {if (!ok) throw std::runtime_error(reason);}

mesh::Geometry box(double dz) {
    mesh::Geometry g;
    for (int i=0;i<8;++i)
        g.positions.push_back({i&1 ? .69 : -.55, i&2 ? .45 : -.61, dz+(i&4 ? .39 : -.39)});
    for (auto q:std::initializer_list<std::array<unsigned,4>>{
             {0,2,6,4},{1,5,7,3},{0,4,5,1},{2,3,7,6},{0,1,3,2},{4,6,7,5}}) {
        g.triangles.push_back({q[0],q[1],q[2]});
        g.triangles.push_back({q[0],q[2],q[3]});
    }
    return g;
}
template<class T>
std::vector<T> read(const T* ptr,unsigned n) {
    std::vector<T> result(n);
    if (n) gpu::check(cudaMemcpy(result.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost),"read test data");
    return result;
}

__global__ void consume(PartitionView3D v,unsigned* errors) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=v.faceCount) return;
    const auto f=v.faces[i];
    if (f.local>=v.count || f.ghost>=v.ghostCount || f.direction>=6 || f.peer>=v.rankCount || f.peer==v.rank) {
        atomicAdd(errors,1u);
        return;
    }
    const auto row=v.interface(f.local,f.direction);
    const auto rect=v.rectangle(f);
    bool valid=i>=row.first && i-row.first<row.count;
    valid &= v.remoteId(f)>=v.offsets[f.peer] && v.remoteId(f)<v.offsets[f.peer+1];
    valid &= row.count==(f.owner && f.quadrant!=4 ? 4 : 1);
    for (int a=0;a<3;++a)
        valid &= a==f.direction/2 ? rect.hi[a]==rect.lo[a] : rect.hi[a]>rect.lo[a];
    if (!valid) atomicAdd(errors,1u);
}

void verify(const std::vector<int>& devices,PeriodicAxes axes,bool staged,double dz,bool inner,bool weighted=false,
            unsigned level=5,double half=0,bool predict=false,bool sized=false) {
    Domain domain{{-2,-1.5,-1},{2,1.5,1}};
    const unsigned ranks=devices.size();
    mesh::Vec3d spacing{1.,1.5,mesh::rootSpacing(2.,std::max(2u,(ranks+7)/8))};
    auto geom=box(dz);
    if (weighted) for (auto& p:geom.positions) p.x-=1.;
    std::vector<mesh::Vec3d> seeds{{-1.9,-1.4,-.97}};
    if (inner) seeds.push_back({0,0,dz});
    if (half) {
        domain={{-half,-half,-half},{half,half,half}};
        spacing={half/2,half/2,half/2};
        for (auto& p:geom.positions)
            p={std::copysign(.35,p.x),std::copysign(.35,p.y),std::copysign(.35,p.z)};
        seeds[0]={-1.4,-1.4,-.9};
    }
    GridGeometry grid;
    MultiGpuIbmOptions policy{staged,weighted,predict};
    if (sized) {
        policy.sizing.emplace();
        policy.sizing->gradation=1.4;
        policy.sizing->stableContacts=true;
    }
    OcTreeHostData reference;
    std::vector<mesh3d::FacePatch3D> patches;
    gpu::check(cudaSetDevice(0),"select reference device");
    {
        surface::SurfaceData wall(geom);
        OcTreeData t(domain,spacing,axes);
        if (sized) {
            const double bulk=t.grid().maxRootSize();
            feature::SizeField field(wall,std::ldexp(bulk,1-int(level)),bulk,*policy.sizing);
            t.refineToSizeField(wall,field,level);
        } else {
            t.refineToSurface(wall,level);
            t.balance();
        }
        t.classifyZonesFromSeeds(seeds);
        mesh::checkBackground(t.deviceView());
        grid=t.grid();
        reference=t.download();
        mesh3d::FacePatches3D table;
        const auto v=table.build(t.deviceView());
        patches=read(v.patches,v.count);
    }
    MultiGpuIbm3D result(devices,domain,spacing,geom,level,seeds,axes,policy);
    int active=-1;
    gpu::check(cudaGetDevice(&active),"check restored CUDA device");
    require(active==0 && result.rankCount()==ranks,"device mismatch");
    const auto& stats=result.stats();
    require(stats.waveBytes && stats.hostInterfaceBytes && (!staged || !stats.peerCopy),"no exchange");
    require(stats.waveBytes==stats.peerBytes+stats.stagedBytes,"missing communication counts");
    require(stats.maxAfter<=stats.maxBefore && stats.migrationPeerBytes+stats.migrationStagedBytes==
            stats.migratedLeaves*10 && (!staged || !stats.migrationPeerBytes),"invalid migration totals");
    if (weighted && ranks==2 && !predict) require(stats.migratedLeaves>0,"unexercised migration");
    if (predict) require(stats.predictedBefore && stats.predictedAfter<=stats.predictedBefore,"pilot");
    std::vector<PartitionView3D> views(ranks);
    std::vector<std::vector<InterfaceFace3D>> faces(ranks);
    std::vector<std::vector<HaloLeaf3D>> ghosts(ranks);
    std::vector<std::uint64_t> offsets{0};
    for (unsigned r=0;r<ranks;++r) offsets.push_back(offsets.back()+result.view(r).count);
    require(offsets.back()==reference.codes.size(),"total leaves");
    for (unsigned r=0;r<ranks;++r) {
        const auto owned=result.download(r);
        gpu::check(cudaSetDevice(result.device(r)),"select test device");
        auto v=result.view(r);
        require(v.grid==grid && v.base==offsets[r] && v.faceCount && v.rankCount==ranks &&
                devices[r]==result.device(r) && read(v.offsets,ranks+1)==offsets,"global numbering");
        gpu::DeviceArray<unsigned> errors(1);
        errors.fillBytes(0);
        consume<<<(v.faceCount+127)/128,128>>>(v,errors.data());
        gpu::check(cudaGetLastError(),"consume partition");
        require(!errors.download()[0],"device interface lookup");
        for (unsigned i=0;i<v.count;++i) {
            const auto j=v.base+i;
            require(owned.codes[i]==reference.codes[j] && owned.levels[i]==reference.levels[j] &&
                    owned.flags[i]==reference.flags[j] && owned.zones[i]==reference.zones[j],
                    "single-device leaf, flag or zone mismatch");
        }
        ghosts[r]=read(v.ghosts,v.ghostCount);
        faces[r]=read(v.faces,v.faceCount);
        v.offsets=offsets.data();
        v.codes=reference.codes.data()+v.base;
        v.levels=reference.levels.data()+v.base;
        v.ghosts=ghosts[r].data();
        v.faces=faces[r].data();
        views[r]=v;
    }
    using Key=std::tuple<unsigned,unsigned,unsigned,unsigned,bool>;
    std::set<Key> expected;
    auto rank=[&](unsigned i) {return std::upper_bound(offsets.begin(),offsets.end(),i)-offsets.begin()-1;};
    for (auto p:patches) {
        if (p.neighbor==mesh3d::missing || rank(p.owner)==rank(p.neighbor)) continue;
        expected.emplace(p.owner,p.neighbor,p.direction,p.ownerPart,p.boundary==mesh3d::Boundary::Periodic);
    }
    const auto pairCount=expected.size();
    for (unsigned r=0;r<ranks;++r) {
        const auto& v=views[r];
        std::set<std::uint64_t> ghostIds;
        for (unsigned i=0;i<v.faceCount;++i) {
            auto f=v.faces[i];
            const auto& peer=views.at(f.peer);
            const auto other=faces[f.peer].at(f.reverse);
            const auto leaf=ghosts[r].at(f.ghost);
            const auto gid=v.remoteId(f);
            ghostIds.insert(gid);
            require(leaf.local<peer.count && leaf.code==reference.codes.at(gid) &&
                    leaf.level==reference.levels[gid] && leaf.flags==reference.flags[gid] &&
                    leaf.zone==reference.zones[gid],"stale or misrouted ghost");
            require(other.peer==r && other.reverse==i && f.owner!=other.owner && other.local==leaf.local &&
                    (other.direction^1)==f.direction && v.key(f)==peer.key(other),"bad reverse index");
            const auto a=v.rectangle(f),b=peer.rectangle(other);
            for (int d=0;d<3;++d) {
                const double shift=d==f.direction/2 ? f.shift(grid) : 0;
                require(a.lo[d]==b.lo[d]+shift && a.hi[d]==b.hi[d]+shift,"subface coordinates");
            }
            if (f.owner) require(expected.erase({v.base+f.local,gid,f.direction,
                                                 f.quadrant,f.periodic})==1,"unexpected partition face");
        }
        require(ghostIds.size()==v.ghostCount,"duplicate ghosts");
    }
    require(expected.empty(),"missing partition face");
    std::cout<<"axes="<<unsigned(axes)<<" host="<<staged<<" dz="<<dz<<" inner="<<inner
             <<" leaves="<<reference.codes.size()<<" ranks="<<ranks<<" patches="<<pairCount
             <<" waves="<<stats.waves<<" halo_bytes="<<stats.waveBytes
             <<" migrated="<<stats.migratedLeaves<<" predict="<<predict<<" sized="<<sized<<'\n';
}
}

int main(int argc,char** argv) {
    try {
        int n=0;
        gpu::check(cudaGetDeviceCount(&n),"enumerate CUDA devices");
        require(n>=2,"set CUDA_VISIBLE_DEVICES to at least two free GPUs");
        std::vector<int> devices(n);
        std::iota(devices.begin(),devices.end(),0);
        if (argc!=1) {
            require(argc==4 && std::string_view(argv[1])=="--scale","usage: --scale level half-extent");
            const auto level=std::stoi(argv[2]);
            const auto half=std::stod(argv[3]);
            require(level>=5 && level<=12 && (half==1.5 || half==2.),"invalid scale case");
            verify(devices,PeriodicAxes::X|PeriodicAxes::Z,false,0.,false,false,level,half);
            std::cout<<"scale comparison passed\n";
            return 0;
        }
        for (unsigned axes=0;axes<8;++axes) {
            verify(devices,PeriodicAxes(axes),false,0.,false);
            verify(devices,PeriodicAxes(axes),true,-.41,false);
        }
        std::reverse(devices.begin(),devices.end());
        verify(devices,PeriodicAxes::All,true,0.,true);
        verify(devices,PeriodicAxes::None,false,0.,false,true);
        verify(devices,PeriodicAxes::All,true,-.41,false,true);
        verify(devices,PeriodicAxes::X|PeriodicAxes::Z,false,-.41,false,true,5,0,true,false);
        verify(devices,PeriodicAxes::None,true,0.,false,false,5,0,true,true);
        verify(devices,PeriodicAxes::All,false,-.41,false,true,5,0,true,true);
        std::cout<<"22 same-mesh comparisons passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
