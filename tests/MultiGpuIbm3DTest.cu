// Explicit hardware acceptance. Never run as part of an ordinary CTest suite.
#include "MultiGpuIbm3D.hpp"
#include "FacePatches3D.hpp"
#include "BackgroundQuality.hpp"
#include "RootSpacing.hpp"
#include "../src/3D/PartitionTransfer.hpp"
#include "../src/3D/WindowZones.cuh"
#include "../src/3D/WindowSeam.hpp"
#include "../src/3D/WorkerScratch.cuh"
#include <cmath>
#include <iostream>
#include <set>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <memory>
#include <tuple>

namespace {
using namespace octree;
void require(bool ok,const char* reason) {if (!ok) throw std::runtime_error(reason);}

// The same leaf keys can tile one refined root or more roots than the
// compact report table can hold. Morton zero must work on both paths.
void exteriorReport(bool refined) {
    constexpr unsigned edge=64,n=edge*edge*edge;
    PartitionView3D v;
    v.grid.unitLevel=refined ? 7 : 1;
    for (int d=0;d<3;++d) {
        v.grid.unitCount[d]=edge;
        v.grid.rootCount[d]=refined ? 1 : edge;
    }
    v.count=n;
    std::vector<MortonCode> input(n);
    std::iota(input.begin(),input.end(),MortonCode{0});
    gpu::DeviceArray<MortonCode> codes;
    codes.upload(input);
    gpu::DeviceArray<Level> levels(n);
    levels.fillBytes(v.grid.unitLevel);
    gpu::DeviceArray<unsigned> labels(n);
    labels.fillBytes(0);
    v.codes=codes.data();
    v.levels=levels.data();
    partition::Stitch links;
    links.groups.push_back({0,7});
    partition::ExteriorZones index;
    index.build(labels.data(),n,links);
    std::map<MortonCode,RootChange3D> rows;
    const unsigned open[]={7};
    index.describe(v,open,rows);
    require(rows.size()==(refined ? 1u : n),"exterior report lost a root");
    unsigned i=0;
    for (const auto& [code,row]:rows)
        require(code==i++ && row.code==code && row.relabeled==(refined ? n : 1u) && row.labelFaces==63,
                "invalid exterior report on a wide component");
}

__global__ void waveCounterexamples(unsigned* errors) {
    GridGeometry grid;
    grid.unitLevel=4;
    grid.rootCount[0]=2;
    grid.unitCount[0]=16;
    grid.unitCount[1]=grid.unitCount[2]=8;
    const auto start=morton::encode(8,0,0),end=lastDescendant(grid,start,kBaseLevel);
    const partition::Range local{start,end,{start,end,false}};
    const Level coarse=1;
    std::uint8_t flags=0,split=0;
    const OcTreeDeviceView tree{&start,&coarse,&flags,nullptr,1,grid};
    HaloLeaf3D other{0,0,1,0,0};
    const partition::WaveGuard guard{&other,1};
    // The +X and -X probes of these two children address opposite
    // sides of the same boundary. CUT needs the neighbor to split.
    const auto outside=morton::encode(4,0,0);
    unsigned bad=guard.check(tree,local,&split,outside,2,true,false);
    bad+=guard.check(tree,local,&split,start,2,true,true);
    bad+=guard.check(tree,local,&split,start,3,false,true);
    bad+=!guard.check(tree,local,&split,start,2,false,true);
    split=1;
    other.flags=partition::WindowSeam::splitting;
    bad+=!guard.check(tree,local,&split,outside,2,true,false);
    bad+=!guard.check(tree,local,&split,start,2,true,true);
    bad+=!guard.check(tree,local,&split,start,3,false,true);
    *errors=bad;
}

void temporaryStorage() {
    gpu::check(cudaSetDevice(0),"select temporary storage device");
    int supported=0;
    gpu::check(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,0),"query stream pools");
    if (!supported) return;
    cudaMemPool_t pool;
    gpu::check(cudaDeviceGetDefaultMemPool(&pool,0),"read default test pool");
    gpu::detail::ScratchBuffer buffer;
    gpu::detail::WorkerScratch alloc{pool,&buffer};
    auto* first=alloc.allocate(1279);
    auto* nested=alloc.allocate(767);
    require(first!=nested && buffer.busy,"overlapping temporary storage");
    gpu::check(cudaMemsetAsync(first,7,1279),"write retained temporary storage");
    gpu::check(cudaMemsetAsync(nested,1,767),"write nested temporary storage");
    alloc.deallocate(nested,767);
    const auto outer=buffer.bytes.download();
    require(buffer.busy && outer.size()==1279 && std::all_of(outer.begin(),outer.end(),[](char b){return b==7;}),
            "inner request damaged outer storage");
    alloc.deallocate(first,1279);
    auto* large=alloc.allocate(256*1024+1);
    require(!buffer.busy && large!=first,"large scratch pinned in cache");
    alloc.deallocate(large,256*1024+1);
    auto* next=alloc.allocate(767);
    require(next==first && buffer.busy,"temporary storage was not reused");
    gpu::check(cudaMemsetAsync(next,2,767),"overwrite reused temporary storage");
    alloc.deallocate(next,767);
    const auto bytes=buffer.bytes.download();
    require(!buffer.busy && bytes.size()==767 && std::all_of(bytes.begin(),bytes.end(),[](char b){return b==2;}),
            "wrong data after stream reuse");
}

void peerPackets(int from) {
    if (!partition::peerCapable(0,from,false)) return;
    std::vector<unsigned char> bytes((2u<<20)+19);
    for (unsigned i=0;i<bytes.size();++i) bytes[i]=static_cast<unsigned char>(i*37+(i>>20));
    gpu::check(cudaSetDevice(from),"bind sender");
    gpu::DeviceArray<unsigned char> source;
    source.upload(bytes);
    partition::PeerBuffers sender;
    constexpr unsigned limit=1u<<20;
    std::size_t used=0;
    const int devices[]={from,0};
    sender.configure(from,devices);
    const auto a=sender.post(from,source.data(),3,used);
    const auto skipped=sender.post(from,source.data()+3,limit-2,used);
    const auto b=sender.post(from,source.data()+3,limit-3,used);
    require(a && b && !skipped && used==limit && !sender.post(from,source.data(),1,used),
            "invalid peer packet capacity accounting");
    gpu::check(cudaStreamSynchronize(nullptr),"finish packet input");
    gpu::check(cudaSetDevice(0),"bind receiver");
    {
        partition::PeerBuffers scratch;
        gpu::DeviceArray<unsigned char> target(bytes.size());
        // Reverse the two segments and interleave a multi-chunk transfer.
        scratch.copy(target.data()+3,0,source.data()+3,from,limit-3,b);
        scratch.copy(target.data()+limit,0,source.data()+limit,from,bytes.size()-limit,{},sender.slice(1));
        scratch.copy(target.data(),0,source.data(),from,3,a);
        require(target.download()==bytes,"corrupt prepared peer packets");
        require(scratch.takeRangeBytes()==(a.mapped ? bytes.size()-limit : 0),"incorrect mapped range count");
        target.fillBytes(0);
        // Odd alignment, two full packets plus a tail, then immediate reuse.
        scratch.copy(target.data()+1,0,source.data()+1,from,bytes.size()-1);
        scratch.copy(target.data(),0,source.data(),from,1);
        require(target.download()==bytes,"corrupt chunked peer copy");
    }
    gpu::check(cudaSetDevice(from),"release packet input");
    source.reset();
    gpu::check(cudaSetDevice(0),"restore test device");
    std::cout<<"chunked peer transfer passed, mapped bytes="<<sender.mappedBytes()<<'\n';
}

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

std::size_t compare(const MultiGpuIbm3D& result,const OcTreeHostData& reference,
                    const std::vector<mesh3d::FacePatch3D>& patches,const GridGeometry& grid,
                    const std::vector<int>& devices) {
    const auto ranks=result.rankCount();
    std::vector<PartitionView3D> views(ranks);
    std::vector<std::vector<InterfaceFace3D>> faces(ranks);
    std::vector<std::vector<HaloLeaf3D>> ghosts(ranks);
    std::vector<std::uint64_t> offsets{0};
    for (unsigned r=0;r<ranks;++r) offsets.push_back(offsets.back()+result.view(r).count);
    if (offsets.back()!=reference.codes.size()) {
        std::cerr<<"distributed="<<offsets.back()<<" ref="<<reference.codes.size()<<'\n';
        unsigned reported=0;
        for (unsigned rank=0;rank<ranks && reported<8;++rank) {
            const auto data=result.download(rank);
            for (unsigned k=0;k<data.codes.size() && reported<8;++k) {
                const auto pos=std::lower_bound(reference.codes.begin(),reference.codes.end(),data.codes[k]);
                if (pos==reference.codes.end() || *pos!=data.codes[k]) continue;
                const auto j=pos-reference.codes.begin();
                if (data.levels[k]==reference.levels[j]) continue;
                const auto box=cellBox(grid,data.codes[k],data.levels[k]);
                std::cerr<<"rank "<<rank<<" xyz "<<box.lo[0]<<' '<<box.lo[1]<<' '<<box.lo[2]
                         <<" levels "<<unsigned(data.levels[k])<<' '<<unsigned(reference.levels[j])
                         <<" flags "<<unsigned(data.flags[k])<<' '<<unsigned(reference.flags[j])<<'\n';
                ++reported;
            }
        }
        throw std::runtime_error("total leaves");
    }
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
    return pairCount;
}

void profile(const std::vector<int>& devices,unsigned level) {
    const Domain domain{{-4,-2,-2},{4,2,2}};
    const mesh::Vec3d spacing{1,1,1};
    const std::vector<mesh::Vec3d> seeds{{-3.9,-1.8,-1.9}};
    using Clock=std::chrono::steady_clock;
    std::vector<std::uint64_t> reference(16);
    for (bool track:{false,true}) {
        MultiGpuIbmOptions options;
        options.predict=options.rebalance=true;
        options.trackMotion=track;
        std::unique_ptr<MultiGpuIbm3D> current;
        for (int cycle=-1;cycle<3;++cycle) for (unsigned step=0;step<16;++step) {
            mesh::Geometry scene;
            for (unsigned k=0;k<4;++k) {
                auto shape=box(0);
                for (auto p:shape.positions) {
                    p.x+=-3.+2*k;
                    if (k==3) p.z+=.5*std::sin(step*.39269908169872415)+p.y*(step%5)*.04;
                    scene.positions.push_back(p);
                }
                for (auto f:shape.triangles)
                    scene.triangles.push_back({8*k+f.v0,8*k+f.v1,8*k+f.v2});
            }
            const auto start=Clock::now();
            if (current && track) current->updateGeometry(scene);
            else {
                current.reset();
                current=std::make_unique<MultiGpuIbm3D>(devices,domain,spacing,scene,level,seeds,
                                                        PeriodicAxes::X|PeriodicAxes::Z,options);
            }
            const auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            const auto& s=current->stats();
            std::uint64_t total=0;
            for (unsigned r=0;r<devices.size();++r) total+=current->view(r).count;
            if (!track) reference[step]=total;
            else require(total==reference[step],"motion benchmark leaf count mismatch");
            if (cycle>=0) std::cout<<"track="<<track<<" cycle="<<cycle<<" frame="<<step<<" ms="<<elapsed
                <<" leaves="<<total<<" reused="<<s.reusedLeaves<<" relocated="<<s.relocatedLeaves
                <<" migrated="<<s.migratedLeaves<<" refine_ms="<<1000*s.refine
                <<" balance_ms="<<1000*s.balance<<" classify_ms="<<1000*s.classification<<'\n';
        }
    }
}

void wideHalo(const std::vector<int>& devices) {
    const Domain box{{-1,-1,-1},{1,1,1}};
    const mesh::Vec3d spacing{1,1,1};
    const std::vector<mesh::Vec3d> seeds{{-.97,-.97,-.75}};
    const auto axes=PeriodicAxes::X|PeriodicAxes::Y;
    MultiGpuIbmOptions policy;
    policy.trackMotion=true;
    policy.sizing.emplace();
    policy.sizing->stableContacts=true;
    policy.sizing->gradation=2.5;
    mesh::Geometry plate;
    for (double z:{-.001,.001}) {
        const auto k=unsigned(plate.positions.size());
        plate.positions.insert(plate.positions.end(),{{-.9,-.9,z},{.9,-.9,z},{.9,.9,z},{-.9,.9,z}});
        plate.triangles.push_back({k,k+1,k+2});
        plate.triangles.push_back({k,k+2,k+3});
    }
    std::unique_ptr<MultiGpuIbm3D> mesh;
    for (int frame=0;frame<2;++frame) {
        gpu::check(cudaSetDevice(0),"select plate reference device");
        if (frame) {
            for (auto& p:plate.positions) p.x+=.015625;
            mesh->updateGeometry(plate);
        } else mesh=std::make_unique<MultiGpuIbm3D>(devices,box,spacing,plate,9,seeds,axes,policy);
        surface::SurfaceData geometry(plate);
        feature::SizeField field(geometry,1./256,1.,*policy.sizing);
        OcTreeData tree(box,spacing,axes);
        tree.refineToSizeField(geometry,field,9);
        tree.classifyZonesFromSeeds(seeds);
        mesh3d::FacePatches3D table;
        const auto v=table.build(tree.deviceView());
        const auto pairs=compare(*mesh,tree.download(),read(v.patches,v.count),tree.grid(),devices);
        gpu::check(cudaSetDevice(0),"restore plate reference device");
        const auto& stats=mesh->stats();
        require(stats.waveBytes==stats.peerBytes+stats.stagedBytes && stats.postedPeerBytes<=stats.peerBytes &&
                stats.mappedPeerBytes<=stats.postedPeerBytes,
                "incorrect plate byte totals");
        if (!stats.stagedBytes && (devices.size()==2 || devices.size()==4))
            require(stats.postedPeerBytes && stats.postedPeerBytes<stats.peerBytes,"no mixed peer traffic");
        std::cout<<"plate frame="<<frame<<" leaves="<<tree.leafCount()<<" pairs="<<pairs
                 <<" prepared="<<stats.postedPeerBytes<<" chunked="<<stats.peerBytes-stats.postedPeerBytes
                 <<" staged="<<stats.stagedBytes<<" mapped="<<stats.mappedPeerBytes
                 <<" mapped_chunks="<<stats.mappedRangeBytes<<std::endl;
    }
}

void moving(const std::vector<int>& devices,bool sized) {
    const Domain domain{{-4,-2,-2},{4,2,2}};
    const mesh::Vec3d spacing{1,1,1};
    const auto axes=PeriodicAxes::X|PeriodicAxes::Z;
    std::vector<mesh::Vec3d> seeds{{-3.9,-1.8,-1.9}};
    auto wall=box(0.);
    for (auto& p:wall.positions) p.x-=2.5;
    const auto other=box(.1);
    for (auto p:other.positions) {p.x+=1.8;wall.positions.push_back(p);}
    for (auto t:other.triangles) wall.triangles.push_back({t.v0+8,t.v1+8,t.v2+8});
    MultiGpuIbmOptions policy;
    policy.trackMotion=policy.predict=policy.rebalance=true;
    policy.forceStaging=!sized;
    if (sized) {
        policy.sizing.emplace();
        policy.sizing->gradation=2.5;
        policy.sizing->stableContacts=true;
    }
    constexpr unsigned level=5;
    MultiGpuIbm3D mesh(devices,domain,spacing,wall,level,seeds,axes,policy);
    std::uint64_t relocated=0;
    for (unsigned step=0;step<6;++step) {
        auto current=wall;
        for (unsigned i=8;i<16;++i) {
            auto& p=current.positions[i];
            if (step==1 || step==2) p.x-=1.9;
            if (step==3) p.x+=.18*p.y;
            if (step==4) {p.y-=.6; p.z+=.25*p.x; p.x+=.8;}
        }
        if (step) mesh.updateGeometry(current);
        const auto& stats=mesh.stats();
        require(stats.frame==step+1 && stats.held==(step==2),"frame sequence");
        require(stats.waveBytes==stats.peerBytes+stats.stagedBytes &&
                stats.postedPeerBytes==stats.peerBytes && (!policy.forceStaging || !stats.peerBytes),
                "incorrect small packet accounting");
        if (step) {
            require(stats.changedRoots<stats.rootCount && stats.reusedLeaves,"no root reuse");
            if (!sized) require(stats.reusedLeaves>stats.rootCount,"stationary object rebuilt");
        }
        relocated+=stats.relocatedLeaves;
        gpu::check(cudaSetDevice(0),"reference device");
        surface::SurfaceData surface(current);
        OcTreeData t(domain,spacing,axes);
        if (sized) {
            feature::SizeField field(surface,.0625,1.,*policy.sizing);
            t.refineToSizeField(surface,field,level);
        } else {
            t.refineToSurface(surface,level);
            t.balance();
        }
        t.classifyZonesFromSeeds(seeds);
        mesh3d::FacePatches3D table;
        const auto v=table.build(t.deviceView());
        compare(mesh,t.download(),read(v.patches,v.count),t.grid(),devices);
        std::cout<<"moving="<<step<<" sized="<<sized<<" total="<<t.leafCount()
                 <<" dirty="<<stats.changedRoots<<" reused="<<stats.reusedLeaves
                 <<" relocated="<<stats.relocatedLeaves<<" migrated="<<stats.migratedLeaves<<'\n';
        if (step==3) {
            auto invalid=current;
            invalid.positions[0]=seeds.front();
            const auto* prior=mesh.view(0).codes;
            bool rejected=false;
            try {mesh.updateGeometry(invalid);}
            catch (const std::invalid_argument&) {rejected=true;}
            require(rejected && mesh.stats().frame==4 && mesh.view(0).codes==prior,
                    "invalid update damaged prior layout");
        }
    }
    std::cout<<"relocated leaves "<<relocated<<'\n';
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
    require(stats.directBalance==(!sized && level>kBaseLevel) && (sized || stats.balanceWrites<=reference.codes.size()),
            "unexpected balance path or multiple layout writes");
    const auto empty=std::none_of(reference.flags.begin(),reference.flags.end(),[](auto f){return f&LeafSurface;});
    require((empty ? !stats.waveBytes : bool(stats.waveBytes)) && stats.hostInterfaceBytes &&
            (!staged || !stats.peerCopy),"unexpected interface traffic");
    require(stats.waveBytes==stats.peerBytes+stats.stagedBytes,"missing communication counts");
    require(stats.maxAfter<=stats.maxBefore && stats.migrationPeerBytes+stats.migrationStagedBytes==
            stats.migratedLeaves*10 && (!staged || !stats.migrationPeerBytes),"invalid migration totals");
    if (weighted && ranks==2 && !predict) require(stats.migratedLeaves>0,"unexercised migration");
    if (predict) require(stats.predictedBefore && stats.predictedAfter<=stats.predictedBefore,"pilot");
    const auto pairCount=compare(result,reference,patches,grid,devices);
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
        if (argc==2 && std::string_view(argv[1])=="--wide-halo") {
            wideHalo(devices);
            return 0;
        }
        if (argc==3 && std::string_view(argv[1])=="--motion-benchmark") {
            const auto level=std::stoi(argv[2]);
            require(level>=5 && level<=10,"expected level from 5 to 10");
            profile(devices,level);
            return 0;
        }
        if (argc!=1) {
            require(argc==4 && std::string_view(argv[1])=="--scale","usage: --scale level half-extent | --wide-halo");
            const auto level=std::stoi(argv[2]);
            const auto half=std::stod(argv[3]);
            require(level>=5 && level<=12 && (half==1.5 || half==2.),"invalid scale case");
            verify(devices,PeriodicAxes::X|PeriodicAxes::Z,false,0.,false,false,level,half);
            std::cout<<"scale comparison passed\n";
            return 0;
        }
        exteriorReport(true);
        exteriorReport(false);
        temporaryStorage();
        {
            gpu::DeviceArray<unsigned> failures(1);
            waveCounterexamples<<<1,1>>>(failures.data());
            gpu::check(cudaGetLastError(),"run seam counterexamples");
            require(!failures.download()[0],"incorrect device-side seam rejection");
        }
        peerPackets(devices.back());
        // A face on z=0 touches both closed half-spaces. Exercise the
        // root-only case, actual children and an entirely clear lattice.
        verify(devices,PeriodicAxes::Y,false,-.39,false,false,1);
        verify(devices,PeriodicAxes::Y,true,-.39,false,false,4);
        verify(devices,PeriodicAxes::All,false,3.,false);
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
        moving(devices,false);
        moving(devices,true);
        std::cout<<"37 same-mesh comparisons passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
