// Explicit hardware acceptance. Never run as part of an ordinary CTest suite.
#include "DualIbm3D.hpp"
#include "FacePatches3D.hpp"
#include "BackgroundQuality.hpp"
#include <cmath>
#include <iostream>
#include <set>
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
    if (f.local>=v.count || f.ghost>=v.ghostCount || f.direction>=6) {
        atomicAdd(errors,1u);
        return;
    }
    const auto row=v.interface(f.local,f.direction);
    const auto rect=v.rectangle(f);
    bool valid=i>=row.first && i-row.first<row.count;
    valid &= row.count==(f.owner && f.quadrant!=4 ? 4 : 1);
    for (int a=0;a<3;++a)
        valid &= a==f.direction/2 ? rect.hi[a]==rect.lo[a] : rect.hi[a]>rect.lo[a];
    if (!valid) atomicAdd(errors,1u);
}

void verify(PeriodicAxes axes,bool staged,double dz,bool inner) {
    const Domain domain{{-2,-1.5,-1},{2,1.5,1}};
    const mesh::Vec3d spacing{1.,1.5,1.};
    auto geom=box(dz);
    std::vector<mesh::Vec3d> seeds{{-1.9,-1.4,-.97}};
    if (inner) seeds.push_back({0,0,dz});
    constexpr unsigned level=5;
    GridGeometry grid;
    OcTreeHostData reference;
    std::vector<mesh3d::FacePatch3D> patches;
    gpu::check(cudaSetDevice(0),"select reference device");
    {
        surface::SurfaceData wall(geom);
        OcTreeData t(domain,spacing,axes);
        t.refineToSurface(wall,level);
        t.balance();
        t.classifyZonesFromSeeds(seeds);
        mesh::checkBackground(t.deviceView());
        grid=t.grid();
        reference=t.download();
        mesh3d::FacePatches3D table;
        const auto v=table.build(t.deviceView());
        patches=read(v.patches,v.count);
    }
    DualIbm3D result({0,1},domain,spacing,geom,level,seeds,axes,staged);
    int active=-1;
    gpu::check(cudaGetDevice(&active),"check restored CUDA device");
    require(active==0 && result.device(0)!=result.device(1),"device mismatch");
    const auto& stats=result.stats();
    require(stats.waveBytes && stats.hostInterfaceBytes && (!staged || !stats.peerCopy),"no exchange");
    std::array<PartitionView3D,2> views;
    std::array<std::vector<InterfaceFace3D>,2> faces;
    std::array<std::vector<HaloLeaf3D>,2> ghosts;
    const unsigned cut=result.view(0).count;
    require(cut && cut+result.view(1).count==reference.codes.size(),"total leaves");
    for (unsigned r=0;r<2;++r) {
        const auto owned=result.download(r);
        gpu::check(cudaSetDevice(result.device(r)),"select test device");
        auto v=result.view(r);
        require(v.grid==grid && v.base==r*cut && v.peerBase==(1-r)*cut && v.faceCount,"global numbering");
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
        for (auto leaf:ghosts[r]) {
            const auto i=v.peerBase+leaf.local;
            require(leaf.local<result.view(1-r).count && leaf.code==reference.codes.at(i) &&
                    leaf.level==reference.levels[i] && leaf.flags==reference.flags[i] &&
                    leaf.zone==reference.zones[i],"stale or misrouted ghost");
        }
        v.codes=reference.codes.data()+v.base;
        v.levels=reference.levels.data()+v.base;
        v.ghosts=ghosts[r].data();
        v.faces=faces[r].data();
        views[r]=v;
    }
    using Key=std::tuple<unsigned,unsigned,unsigned,unsigned,bool>;
    std::set<Key> expected;
    for (auto p:patches) {
        if (p.neighbor==mesh3d::missing || (p.owner<cut)==(p.neighbor<cut)) continue;
        expected.emplace(p.owner,p.neighbor,p.direction,p.ownerPart,p.boundary==mesh3d::Boundary::Periodic);
    }
    for (unsigned r=0;r<2;++r) {
        const auto& v=views[r];
        const auto& peer=views[1-r];
        for (unsigned i=0;i<v.faceCount;++i) {
            auto f=v.faces[i];
            const auto other=faces[1-r].at(f.reverse);
            const auto leaf=ghosts[r].at(f.ghost);
            require(other.reverse==i && f.owner!=other.owner && other.local==leaf.local &&
                    (other.direction^1)==f.direction && v.key(f)==peer.key(other),"bad reverse index");
            const auto a=v.rectangle(f),b=peer.rectangle(other);
            for (int d=0;d<3;++d) {
                const double shift=d==f.direction/2 ? f.shift(grid) : 0;
                require(a.lo[d]==b.lo[d]+shift && a.hi[d]==b.hi[d]+shift,"subface coordinates");
            }
            if (f.owner) require(expected.erase({v.base+f.local,v.peerBase+leaf.local,f.direction,
                                                 f.quadrant,f.periodic})==1,"unexpected partition face");
        }
    }
    require(expected.empty(),"missing partition face");
    std::cout<<"axes="<<unsigned(axes)<<" host="<<staged<<" dz="<<dz<<" inner="<<inner
             <<" leaves="<<reference.codes.size()<<" patches="<<views[0].faceCount
             <<" waves="<<stats.waves<<" halo_bytes="<<stats.waveBytes<<'\n';
}
}

int main() {
    try {
        int n=0;
        gpu::check(cudaGetDeviceCount(&n),"enumerate CUDA devices");
        require(n==2,"set CUDA_VISIBLE_DEVICES to exactly two free GPUs");
        for (unsigned axes=0;axes<8;++axes) {
            verify(PeriodicAxes(axes),false,0.,false);
            verify(PeriodicAxes(axes),true,-.41,false);
        }
        verify(PeriodicAxes::All,true,0.,true);
        std::cout<<"17 same-mesh comparisons passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
