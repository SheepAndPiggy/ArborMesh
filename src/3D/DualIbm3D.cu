#include "DualIbm3D.hpp"
#include "LocalPartition.cuh"
#include "OctreeNeighbors.cuh"
#include "OcTreeVtuWriter.hpp"
#include "PartitionOps.hpp"
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <chrono>
#include <fstream>
#include <future>

namespace octree {
namespace {
using namespace partition;
using gpu::check;
using Clock=std::chrono::steady_clock;
constexpr unsigned threads=256;
unsigned blocks(unsigned n) {return (n-1)/threads+1;}

struct RestoreDevice {
    int previous;
    RestoreDevice() {check(cudaGetDevice(&previous),"current CUDA device");}
    ~RestoreDevice() {cudaSetDevice(previous);}
};
struct Export {
    OcTreeDeviceView tree;
    Range peer;
    __device__ bool operator()(unsigned i) const {return exportLeaf(tree,peer,i);}
};

__global__ void pack(OcTreeDeviceView t,const unsigned* ids,unsigned n,HaloLeaf3D* out) {
    const auto k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    const auto i=ids[k];
    out[k]={t.codes[i],i,t.levels[i],std::uint8_t(t.flags[i]&LeafSurface),0};
}

__global__ void markSplits(OcTreeDeviceView t,Range range,const HaloLeaf3D* remote,
                           unsigned n,unsigned* bits) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<t.count) mark(t,range,t.codes[i],t.levels[i],t.flags[i],bits);
    if (i<n) mark(t,range,remote[i].code,remote[i].level,remote[i].flags,bits);
}

__global__ void unpack(unsigned n,const unsigned* bits,std::uint8_t* split) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) split[i]=(bits[i/32]>>(i%32))&1;
}

__global__ void indexLocal(OcTreeDeviceView t,Range range,unsigned* cache) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    unsigned u[3];
    morton::decode(t.codes[i],u[0],u[1],u[2]);
    const auto h=cellUnits(t.grid,t.levels[i]);
    for (int d=0;d<6;++d) {
        const auto j=locate(t,range,probe(t.grid,u,h,d));
        // External components are reconciled after both local label passes.
        cache[std::size_t(d)*t.count+i]=j==UINT32_MAX ? i : j;
    }
}

__global__ void gatherLabels(const unsigned* labels,const HaloLeaf3D* border,unsigned n,unsigned* out) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k<n) out[k]=labels[border[k].local];
}

__global__ void assignZones(OcTreeDeviceView t,const unsigned* labels,const unsigned* fluid,
                            unsigned n,std::uint8_t* zones) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    const auto label=labels[i];
    unsigned lo=0,hi=n;
    while (lo<hi) {
        const auto mid=lo+(hi-lo)/2;
        if (fluid[mid]<label) lo=mid+1;
        else hi=mid;
    }
    zones[i]=t.flags[i]&LeafSurface ? mesh::CUT_ZONE :
             lo<n && fluid[lo]==label ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
}

struct Part {
    OcTreeData tree;
    surface::SurfaceData geometry;
    gpu::DeviceArray<HaloLeaf3D> send,ghosts;
    gpu::DeviceArray<unsigned> bits;
    gpu::DeviceArray<InterfaceFace3D> faces;
    std::vector<HaloLeaf3D> staging;
    std::size_t splits=0;
};
} // namespace

struct DualIbm3D::State {
    std::array<int,2> devices;
    std::array<std::unique_ptr<Part>,2> parts;
    DualIbmStats stats;

    explicit State(std::array<int,2> ids):devices(ids) {}
    ~State() {
        int previous;
        const bool restore=cudaGetDevice(&previous)==cudaSuccess;
        for (unsigned r=0;r<2;++r) if (parts[r]) {
            cudaSetDevice(devices[r]);
            parts[r].reset();
        }
        if (restore) cudaSetDevice(previous);
    }

    // Each phase joins both workers before an input buffer is recycled.
    template<class F>
    void run(double& seconds,F fn) {
        const auto start=Clock::now();
        auto worker=[&](unsigned r) {
            check(cudaSetDevice(devices[r]),"bind IBM partition");
            fn(r,*parts[r]);
            check(cudaStreamSynchronize(nullptr),"complete IBM phase");
        };
        auto other=std::async(std::launch::async,worker,1);
        worker(0);
        other.get();
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
};

DualIbm3D::~DualIbm3D()=default;

DualIbm3D::DualIbm3D(std::array<int,2> devices,const Domain& domain,const mesh::Vec3d& spacing,
                     const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
                     PeriodicAxes axes,bool forceStaging) {
    if (devices[0]<0 || devices[1]<0 || devices[0]==devices[1])
        throw std::invalid_argument("two distinct device ordinals required");
    const auto start=Clock::now();
    const auto g=OcTreeData::describeGrid(domain,spacing,false,axes);
    if (surface.triangles.empty()) throw std::invalid_argument("static IBM needs a surface");
    if (level<kBaseLevel || level>g.unitLevel || seeds.empty() || seeds.size()>UINT32_MAX)
        throw std::invalid_argument("invalid static IBM depth or seeds");
    const auto plan=partition::divide(g);
    std::array<std::vector<mesh::Vec3d>,2> points;
    for (auto p:seeds) {
        MortonCode key;
        if (!pointCode(g,p,key)) throw std::invalid_argument("IBM seed outside domain");
        points[plan.ranges[1].owns(key)].push_back(p);
    }
    int count;
    check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
    if (std::max(devices[0],devices[1])>=count)
        throw std::invalid_argument("two visible CUDA devices required");
    RestoreDevice restore;
    state_=std::make_unique<State>(devices);
    auto& s=*state_;
    auto& stats=s.stats;
    stats.peerCopy=!forceStaging;
    for (int r=0;r<2;++r) {
        int capable=0;
        check(cudaDeviceCanAccessPeer(&capable,devices[r],devices[1-r]),"query CUDA peer access");
        stats.peerCopy&=capable!=0;
        s.parts[r]=std::make_unique<Part>();
    }
    stats.roots=std::chrono::duration<double>(Clock::now()-start).count();
    s.run(stats.roots,[&](unsigned r,Part& p) {
        auto& t=p.tree;
        t.grid_=g;
        const unsigned first=r ? plan.cut : 0;
        const unsigned n=(r ? unsigned(plan.codes.size()) : plan.cut)-first;
        t.codes_.upload(plan.codes.data()+first,n);
        t.levels_.resizeDiscard(n);
        t.levels_.fillBytes(kBaseLevel);
        t.flags_.resizeDiscard(n);
        t.flags_.fillBytes(0);
        t.state_.resizeDiscard(n);
    });
    s.run(stats.geometry,[&](unsigned,Part& p) {p.geometry.build(surface,{},false);});
    s.run(stats.refine,[&](unsigned,Part& p) {
        p.tree.refineToSurface(p.geometry,level);
        p.geometry={};
    });

    for (;;) {
        // Only indices are compacted. No host copy of either leaf array.
        s.run(stats.balance,[&](unsigned r,Part& p) {
            const auto t=p.tree.deviceView();
            auto& ids=p.tree.front_;
            ids.resizeDiscard(t.count);
            auto first=thrust::make_counting_iterator(0u);
            auto end=thrust::copy_if(thrust::device,first,first+t.count,ids.data(),
                                     Export{t,plan.ranges[1-r]});
            p.send.resizeDiscard(end-ids.data());
            if (p.send.empty()) throw std::logic_error("empty partition interface");
            pack<<<blocks(p.send.size()),threads>>>(t,ids.data(),p.send.size(),p.send.data());
            check(cudaGetLastError(),"pack partition interface");
        });
        ++stats.waves;
        for (auto& p:s.parts) stats.waveBytes+=p->send.size()*sizeof(HaloLeaf3D);
        if (!stats.peerCopy) s.run(stats.exchange,[](unsigned,Part& p) {
            p.staging.resize(p.send.size());
            check(cudaMemcpy(p.staging.data(),p.send.data(),p.send.size()*sizeof(HaloLeaf3D),
                             cudaMemcpyDeviceToHost),"stage boundary leaves");
        });
        s.run(stats.exchange,[&](unsigned r,Part& p) {
            const auto& peer=*s.parts[1-r];
            if (!stats.peerCopy) p.ghosts.upload(peer.staging);
            else {
                p.ghosts.resizeDiscard(peer.send.size());
                check(cudaMemcpyPeerAsync(p.ghosts.data(),devices[r],peer.send.data(),devices[1-r],
                                          peer.send.size()*sizeof(HaloLeaf3D),nullptr),"copy partition halo");
            }
        });
        s.run(stats.balance,[&](unsigned r,Part& p) {
            const auto t=p.tree.deviceView();
            p.bits.resizeDiscard((t.count-1)/32+1);
            p.bits.fillBytes(0);
            const unsigned n=p.ghosts.size();
            markSplits<<<blocks(std::max(t.count,n)),threads>>>(t,plan.ranges[r],p.ghosts.data(),n,p.bits.data());
            check(cudaGetLastError(),"mark local and cross-partition splits");
            auto& split=p.tree.split_;
            split.resizeDiscard(t.count);
            unpack<<<blocks(t.count),threads>>>(t.count,p.bits.data(),split.data());
            check(cudaGetLastError(),"expand partition split mask");
            p.splits=p.tree.splitLeaves(split.data());
        });
        if (!s.parts[0]->splits && !s.parts[1]->splits) break;
    }

    std::array<partition::Border,2> borders;
    s.run(stats.adjacency,[&](unsigned r,Part& p) {
        p.tree.clearFlags(LeafFresh|LeafPending);
        LocalPartition::finishSetup(p.tree);
        const auto t=p.tree.deviceView();
        p.bits.resizeDiscard(6ull*t.count);
        indexLocal<<<blocks(t.count),threads>>>(t,plan.ranges[r],p.bits.data());
        check(cudaGetLastError(),"index partition faces");
    });
    s.run(stats.classification,[&](unsigned r,Part& p) {
        auto& b=borders[r];
        const auto t=p.tree.deviceView();
        const auto* labels=p.tree.labelComponents(t.flags,p.bits.data());
        p.bits.reset();
        gpu::DeviceArray<unsigned> gathered(p.send.size());
        gatherLabels<<<blocks(p.send.size()),threads>>>(labels,p.send.data(),p.send.size(),gathered.data());
        check(cudaGetLastError(),"gather interface labels");
        b.labels=gathered.download();
        b.leaves=p.send.download();
        p.send.reset();
        for (auto seed:points[r]) {
            const auto i=p.tree.locateSeed(seed);
            std::uint8_t flags;
            check(cudaMemcpy(&flags,t.flags+i,sizeof(flags),cudaMemcpyDeviceToHost),"read seed flag");
            if (flags&LeafSurface) throw std::invalid_argument("IBM seed intersects surface");
            unsigned label;
            check(cudaMemcpy(&label,labels+i,sizeof(label),cudaMemcpyDeviceToHost),"read seed label");
            b.seeds.push_back(label);
        }
    });
    const auto reconcile=Clock::now();
    const auto result=partition::stitch(g,plan.ranges,borders);
    for (unsigned r=0;r<2;++r) {
        stats.hostInterfaceBytes+=borders[r].leaves.size()*(2*sizeof(HaloLeaf3D)+sizeof(unsigned))+
            result[r].faces.size()*sizeof(InterfaceFace3D)+result[r].fluidLabels.size()*sizeof(unsigned);
    }
    stats.classification+=std::chrono::duration<double>(Clock::now()-reconcile).count();
    s.run(stats.classification,[&](unsigned r,Part& p) {
        p.ghosts.upload(borders[1-r].leaves);
        p.faces.upload(result[r].faces);
        std::vector<HaloLeaf3D>().swap(p.staging);
        gpu::DeviceArray<unsigned> selected;
        selected.upload(result[r].fluidLabels);
        auto& t=p.tree;
        t.zones_.resizeDiscard(t.leafCount());
        assignZones<<<blocks(t.leafCount()),threads>>>(t.deviceView(),t.labels_.data(),selected.data(),
                                                     selected.size(),t.zones_.data());
        check(cudaGetLastError(),"classify partition");
        t.zonesValid_=true;
        t.labels_.reset();
    });
    stats.total=std::chrono::duration<double>(Clock::now()-start).count();
}

int DualIbm3D::device(unsigned rank) const {return state_->devices.at(rank);}
const DualIbmStats& DualIbm3D::stats() const {return state_->stats;}
PartitionView3D DualIbm3D::view(unsigned rank) const {
    const auto& p=*state_->parts.at(rank);
    const auto t=p.tree.deviceView();
    const std::uint64_t cut=state_->parts[0]->tree.leafCount();
    return {t.grid,t.codes,t.levels,t.flags,t.zones,p.ghosts.data(),p.faces.data(),
            t.count,unsigned(p.ghosts.size()),unsigned(p.faces.size()),rank,rank ? cut : 0,rank ? 0 : cut};
}

OcTreeHostData DualIbm3D::download(unsigned rank) const {
    RestoreDevice restore;
    check(cudaSetDevice(device(rank)),"download IBM partition");
    return state_->parts[rank]->tree.download();
}

void DualIbm3D::write(const std::filesystem::path& dir) const {
    if (!std::filesystem::create_directory(dir))
        throw std::invalid_argument("partition output requires a new directory");
    RestoreDevice restore;
    for (int r=0;r<2;++r) {
        check(cudaSetDevice(device(r)),"write IBM partition");
        writeVtu((dir/("part"+std::to_string(r)+".vtu")).string(),state_->parts[r]->tree);
    }
    std::ofstream out(dir/"mesh.pvtu");
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<R"(<VTKFile type="PUnstructuredGrid" version="1.0" byte_order="LittleEndian">
<PUnstructuredGrid GhostLevel="0">
<PCellData>
<PDataArray type="UInt8" Name="level"/>
<PDataArray type="UInt8" Name="surface"/>
<PDataArray type="UInt8" Name="zone"/>
</PCellData>
<PPoints><PDataArray type="Float64" Name="Points" NumberOfComponents="3"/></PPoints>
<Piece Source="part0.vtu"/>
<Piece Source="part1.vtu"/>
</PUnstructuredGrid>
</VTKFile>
)";
    out.close();
}
} // namespace octree
