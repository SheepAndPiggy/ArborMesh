#include "MultiGpuIbm3D.hpp"
#include "LocalPartition.cuh"
#include "OctreeNeighbors.cuh"
#include "OcTreeVtuWriter.hpp"
#include "PartitionOps.hpp"
#include "PartitionTransfer.hpp"
#include "WindowChanges3D.cuh"
#include "WindowSeam.hpp"
#include "WindowZones.cuh"
#include "SplitClosure.hpp"
#include "FieldRefinement.cuh"
#include "MovingContacts.cuh"
#include "WorkerScratch.cuh"
#include "FamilyLinks.hpp"
#include "IbmRank.hpp"
#include <thrust/scan.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <algorithm>
#include <barrier>
#include <chrono>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <numeric>
#include <thread>

namespace octree {
namespace {
using namespace partition;
using gpu::check;
using Clock=std::chrono::steady_clock;
constexpr unsigned threads=256;
unsigned blocks(unsigned n) {return (n-1)/threads+1;}

// One block per root. A bounded pilot samples at most 4x4x4 boxes.
// Probe costs influence ownership only, never the split or CUT decisions.
__global__ void predictWork(GridGeometry grid,const MortonCode* roots,unsigned n,
                            surface::LbvhView wall,feature::SizeFieldView field,
                            unsigned level,unsigned* weights) {
    const unsigned pilot=min(3u,level);
    const auto samples=1u<<(3*(pilot-1));
    const unsigned i=threadIdx.x;
    for (unsigned r=blockIdx.x;r<n;r+=gridDim.x) {
        unsigned cost=0;
        if (i<samples) {
            const auto code=roots[r]|(MortonCode(i)<<(3*(grid.unitLevel-pilot)));
            const auto box=cellBox(grid,code,pilot);
            bool cut=false;
            double length=longestEdge(grid,code,pilot);
            double target=0;
            if (field.nodeMin) {
                const double center[]={(box.lo[0]+box.hi[0])*.5,(box.lo[1]+box.hi[1])*.5,
                                       (box.lo[2]+box.hi[2])*.5};
                target=fmin(field.onSurfaceInBox(box,cut),field.at(center));
            } else cut=surface::boxIntersectsSurface(wall,box);
            cost=cut;
            if (cut || field.nodeMin) {
                unsigned descendants=1;
                for (unsigned k=pilot;k<min(pilot+3,level) && length>target;++k) {
                    cost+=descendants;
                    descendants*=cut ? 4 : 8;
                    length*=.5;
                }
            }
        }
        __shared__ unsigned sums[64];
        sums[i]=cost;
        __syncthreads();
        for (int stride=32;stride;stride/=2) {
            if (i<unsigned(stride)) sums[i]+=sums[i+stride];
            __syncthreads();
        }
        if (!i) weights[r]=1+sums[0];
        __syncthreads();
    }
}

struct RestoreDevice {
    int previous;
    RestoreDevice() {check(cudaGetDevice(&previous),"current CUDA device");}
    ~RestoreDevice() {cudaSetDevice(previous);}
};

// A displaced triangle can alter contact constraints on a stationary
// triangle. Check all four raw size values in original face order before
// reusing any exterior subtree, even when the moving bounds are small.
__global__ void fieldLimits(feature::SizeFieldView field,const unsigned* input,
                            double4* save,const double4* reference,surface::BoxD interior,Region region,unsigned* invalid) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=unsigned(field.bvh.triangleCount)) return;
    const auto* h=field.curvatureH+3ull*i;
    const auto now=make_double4(h[0],h[1],h[2],field.gapH[i]);
    const auto j=input[i];
    if (save) {
        save[j]=now;
        return;
    }
    const auto old=reference[j];
    if (old.x==now.x && old.y==now.y && old.z==now.z && old.w==now.w) return;
    const auto& triangle=field.bvh.triangles[i];
    // All three corners of a changed constraint must fit the same box.
    for (unsigned k=0;;++k) {
        bool inside=true;
        for (int v=0;v<3;++v) for (int a=0;a<3;++a)
            inside &= triangle.v[v][a]>interior.lo[a] && triangle.v[v][a]<interior.hi[a];
        if (inside) return;
        if (k==region.count) break;
        interior=region.extra[k].interior;
    }
    atomicExch(invalid,1u);
}
// Keep the geometric predicate in its own kernel. Only word counts go
// through a scan. Each warp writes one mask even in the final partial word.
__device__ bool touchesBlock(const unsigned u[3],unsigned h,MortonCode first,MortonCode last,bool exterior) {
    unsigned lo[3],hi[3];
    morton::decode(first,lo[0],lo[1],lo[2]);
    morton::decode(last,hi[0],hi[1],hi[2]);
    bool touches=false;
    for (int a=0;a<3;++a) {
        if (u[a]>hi[a]+1 || u[a]+h<lo[a]) return false;
        touches|=exterior ? u[a]+h==lo[a] || u[a]==hi[a]+1 : u[a]==lo[a] || u[a]+h==hi[a]+1;
    }
    return touches;
}

__device__ bool touchesWindow(OcTreeDeviceView t,Region region,unsigned i) {
    unsigned u[3];
    morton::decode(t.codes[i],u[0],u[1],u[2]);
    const auto h=cellUnits(t.grid,t.levels[i]);
    if (touchesBlock(u,h,region.lo,region.hi,region.exterior)) return true;
    for (unsigned j=0;j<region.count;++j)
        if (touchesBlock(u,h,region.extra[j].lo,region.extra[j].hi,region.exterior)) return true;
    return false;
}

template<bool window>
__global__ void selectBoundary(OcTreeDeviceView t,Range range,const HaloLeaf3D* input,
                               unsigned n,unsigned* masks,unsigned* counts) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    const bool selected=k<n && (window ? touchesWindow(t,range.region,k) :
        exportLeaf(t,range,input ? input[k].local : k,!input));
    const auto mask=__ballot_sync(0xffffffffu,selected);
    if (!(k&31) && k<n) {
        masks[k/32]=mask;
        counts[k/32]=__popc(mask);
    }
}

__global__ void scatterBoundary(OcTreeDeviceView t,const HaloLeaf3D* input,unsigned n,
                                const unsigned* masks,const unsigned* prefix,HaloLeaf3D* out,
                                const std::uint8_t* split) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    const auto word=k/32,bit=1u<<(k&31);
    const auto mask=masks[word];
    if (!(mask&bit)) return;
    const auto i=(word ? prefix[word-1] : 0)+__popc(mask&(bit-1));
    if (input) out[i]=input[k];
    else {
        auto flags=std::uint8_t(t.flags[k]&LeafSurface);
        if (split && split[k]) flags|=WindowSeam::splitting;
        out[i]={t.codes[k],k,t.levels[k],flags,std::uint8_t(t.zones ? t.zones[k] : 0)};
    }
}

template<bool window=false>
void compactBoundary(OcTreeDeviceView t,Range range,const HaloLeaf3D* input,unsigned n,
                     gpu::DeviceArray<unsigned>& scratch,gpu::DeviceArray<HaloLeaf3D>& out,
                     const std::uint8_t* split=nullptr) {
    const auto words=(n-1)/32+1;
    scratch.resizeDiscard(2ull*words);
    auto* masks=scratch.data();
    auto* prefix=masks+words;
    selectBoundary<window><<<blocks(n),threads>>>(t,range,input,n,masks,prefix);
    check(cudaGetLastError(),"select partition boundary");
    gpu::detail::withScratch([&](auto exec) {thrust::inclusive_scan(exec,prefix,prefix+words,prefix);});
    unsigned count;
    check(cudaMemcpy(&count,prefix+words-1,sizeof(count),cudaMemcpyDeviceToHost),"read boundary count");
    out.resizeDiscard(count);
    if (count) {
        // Transfers include the alignment byte after zone in HaloLeaf3D.
        // Initialize it on the first pass. Peer filters copy packed records.
        if (!input) out.fillBytes(0);
        scatterBoundary<<<blocks(n),threads>>>(t,input,n,masks,prefix,out.data(),split);
        check(cudaGetLastError(),"pack partition boundary");
    }
}

__global__ void comparePrimary(OcTreeDeviceView fresh,unsigned first,unsigned count,
                               const MortonCode* codes,const Level* levels,const std::uint8_t* flags,
                               unsigned* different) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && (fresh.codes[first+i]!=codes[i] || fresh.levels[first+i]!=levels[i] ||
                    fresh.flags[first+i]!=flags[i])) atomicExch(different,1u);
}

__global__ void markSplits(OcTreeDeviceView t,Range range,const HaloLeaf3D* remote,
                           unsigned n,unsigned* bits) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<t.count) mark(t,range,t.codes[i],t.levels[i],t.flags[i],bits);
    if (i<n) mark(t,range,remote[i].code,remote[i].level,remote[i].flags,bits);
}

__global__ void unpack(unsigned n,const unsigned* bits,std::uint8_t* split,bool merge) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) split[i]=(merge && split[i]) || ((bits[i/32]>>(i%32))&1);
}

// Use the first row of contact storage until the sibling masks have
// been consumed. All children of one split root stay on the same rank.
__global__ void markSiblings(OcTreeDeviceView t,unsigned* masks,unsigned* labels) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    labels[i]=i;
    const auto level=t.levels[i];
    if (level==kBaseLevel || (t.flags[i]&LeafSurface)) return;
    const family::Child child(t.codes[i],3*(t.grid.unitLevel-level));
    const auto slot=child.first(t,i,1);
    labels[i]=slot;
    atomicOr(masks+slot,1u<<child.octant);
}

__global__ void contractSiblings(OcTreeDeviceView t,const unsigned* masks,unsigned* labels) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count || t.levels[i]==kBaseLevel || (t.flags[i]&LeafSurface)) return;
    const family::Child child(t.codes[i],3*(t.grid.unitLevel-t.levels[i]));
    const auto q=family::leader(masks[labels[i]],child.octant);
    labels[i]=child.first(t,i,q);
}

__global__ void indexLocal(OcTreeDeviceView t,Range range,unsigned* cache,unsigned* labels) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count || (t.flags[i]&LeafSurface)) return;
    unsigned u[3];
    morton::decode(t.codes[i],u[0],u[1],u[2]);
    const auto level=t.levels[i];
    const auto h=cellUnits(t.grid,level);
    unsigned lower=i;
    #pragma unroll
    for (unsigned axis=0;axis<3;++axis) {
        const auto j=family::contact(t,range,i,u,h,level,axis);
        cache[std::size_t(axis)*t.count+i]=j;
        lower=min(lower,j);
    }
    // Only the representative may acquire another parent. Reassigning
    // any other sibling could break an already contracted connection.
    if (labels[i]==i) labels[i]=lower;
}

__global__ void gatherLabels(const unsigned* labels,const HaloLeaf3D* border,unsigned n,unsigned* out) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k<n) out[k]=labels[border[k].local];
}

__global__ void validateWave(OcTreeDeviceView t,Range rank,const std::uint8_t* split,
                             WaveGuard guard,unsigned* invalid) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<t.count && !guard.check(t,rank,split,t.codes[i],t.levels[i],t.flags[i]&LeafSurface,true))
        atomicExch(invalid,1u);
    if (i<guard.count) {
        const auto x=guard.frozen[i];
        if (!guard.check(t,rank,split,x.code,x.level,x.flags&LeafSurface,false)) atomicExch(invalid,1u);
    }
}

__global__ void gatherShell(OcTreeDeviceView t,Range rank,HaloLeaf3D* shell,unsigned n,unsigned* counts) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    const auto i=locate(t,rank,shell[k].code);
    if (i>=t.count || t.codes[i]!=shell[k].code) return;
    if (counts) {
        shell[k].local=i;
        counts[k]=locate(t,rank,lastDescendant(t.grid,t.codes[i],kBaseLevel))-i+1;
        return;
    }
    const auto level=t.levels[i];
    // One L1 leaf or exactly eight L2 siblings. An invalid row stays
    // at level zero so the caller cannot reuse an unverified boundary.
    if (level>kBaseLevel+1) return;
    const auto count=level==kBaseLevel ? 1u : 8u;
    if (count>t.count-i) return;
    for (unsigned j=i;j<i+count;++j)
        if (t.levels[j]!=level || (t.flags[j]&LeafSurface) || t.zones[j]!=t.zones[i]) return;
    shell[k]={t.codes[i],i,level,0,t.zones[i]};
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

struct Channel {
    bool peerCopy=false;
    PostedPacket posted;
    gpu::DeviceArray<HaloLeaf3D> send;
    std::vector<HaloLeaf3D> staging;
};

void indexPartition(OcTreeDeviceView t,Range rank,gpu::DeviceArray<unsigned>& bits,
                    gpu::DeviceArray<unsigned>& labels) {
    bits.resizeDiscard(3ull*t.count);
    labels.resizeDiscard(std::size_t(t.count)+1);
    check(cudaMemsetAsync(bits.data(),0,t.count*sizeof(unsigned)),"reset sibling masks");
    markSiblings<<<blocks(t.count),threads>>>(t,bits.data(),labels.data());
    check(cudaGetLastError(),"mark open siblings");
    contractSiblings<<<blocks(t.count),threads>>>(t,bits.data(),labels.data());
    check(cudaGetLastError(),"contract open siblings");
    indexLocal<<<blocks(t.count),threads>>>(t,rank,bits.data(),labels.data());
    check(cudaGetLastError(),"index partition faces");
}

void collectLabels(gpu::DeviceArray<HaloLeaf3D>& border,const unsigned* labels,Border& b) {
    if (border.empty()) return;
    gpu::DeviceArray<unsigned> gathered(border.size());
    gatherLabels<<<blocks(border.size()),threads>>>(labels,border.data(),border.size(),gathered.data());
    check(cudaGetLastError(),"gather interface labels");
    b.labels=gathered.download();
    b.leaves=border.download();
    border.reset();
}

struct FrameHistory {
    MultiGpuIbmOptions options;
    Domain domain;
    mesh::Vec3d spacing;
    mesh::Geometry wall;
    Level level;
    std::vector<mesh::Vec3d> seeds;
    Roots plan;
    std::vector<unsigned> forecast;
    std::vector<unsigned> movingFaces;
    std::vector<std::uint64_t> prefix;
    RootIndex published;
};

struct Primary {
    gpu::DeviceArray<MortonCode> codes;
    gpu::DeviceArray<Level> levels;
    gpu::DeviceArray<std::uint8_t> flags;
};

struct Workspace {
    cudaMemPool_t pool=nullptr;
    std::uint64_t high=0;
    gpu::detail::ScratchBuffer scratch;
    ~Workspace() {
        scratch.bytes.reset();
        if (pool) cudaMemPoolDestroy(pool);
    }

    void create(int device) {
        int supported=0;
        check(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,device),
              "query memory pool support");
        if (!supported) return;
        cudaMemPoolProps props{};
        props.allocType=cudaMemAllocationTypePinned;
        props.location={cudaMemLocationTypeDevice,device};
        check(cudaMemPoolCreate(&pool,&props),"create motion workspace");
        std::uint64_t threshold=UINT64_MAX;
        check(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&threshold),
              "retain motion workspace across phases");
    }

    MultiGpuIbmStats::WorkspaceMemory finish(const PeerBuffers& exchange) {
        MultiGpuIbmStats::WorkspaceMemory info;
        info.mapped=exchange.mappedBytes();
        if (!pool) return info;
        auto& used=info.demand;
        std::uint64_t zero=0;
        check(cudaMemPoolGetAttribute(pool,cudaMemPoolAttrUsedMemHigh,&used),"read motion workspace demand");
        check(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrUsedMemHigh,&zero),"reset motion demand counter");
        // Avoid trimming on small oscillations. Large contractions should
        // not pin an earlier high-resolution frame for the whole sequence.
        if (used<high/2) {
            check(cudaStreamSynchronize(nullptr),"finish contracted mesh");
            check(cudaMemPoolTrimTo(pool,0),"release excess motion workspace");
            high=used;
        } else high=std::max(high,used);
        check(cudaMemPoolGetAttribute(pool,cudaMemPoolAttrReservedMemCurrent,&info.reserved),"read retained bytes");
        check(cudaMemPoolGetAttribute(pool,cudaMemPoolAttrReservedMemHigh,&info.peak),"read peak reserved bytes");
        return info;
    }
};

struct UseWorkspace {
    cudaMemPool_t previous;
    gpu::detail::ScratchBuffer* scratch;
    explicit UseWorkspace(Workspace* w)
        :previous(std::exchange(gpu::detail::workerPool,w ? w->pool : nullptr)),
         scratch(std::exchange(gpu::detail::workerScratch,w ? &w->scratch : nullptr)) {}
    ~UseWorkspace() {
        gpu::detail::workerPool=previous;
        gpu::detail::workerScratch=scratch;
    }
};

struct Part {
    std::shared_ptr<Workspace> workspace;
    std::shared_ptr<PeerBuffers> transport;
    std::shared_ptr<gpu::DeviceArray<WindowBlock>> windows;
    std::shared_ptr<gpu::DeviceArray<HaloLeaf3D>> frozenWaves;
    gpu::DeviceArray<unsigned> invalidWave;
    std::unique_ptr<ExteriorZones> exterior;
    OcTreeData tree;
    surface::SurfaceData geometry;
    std::optional<feature::SizeField> sizing;
    gpu::DeviceArray<double4> fieldReference;
    gpu::DeviceArray<unsigned> contactFaces;
    std::map<unsigned,Channel> to;
    gpu::DeviceArray<HaloLeaf3D> border,ghosts;
    std::span<const HaloLeaf3D> incoming;
    gpu::DeviceArray<unsigned> bits;
    gpu::DeviceArray<InterfaceFace3D> faces;
    gpu::DeviceArray<std::uint64_t> offsets;
    std::size_t splits=0;
    std::uint64_t peerMoved=0,reused=0,relocated=0,assembled=0;
    std::uint64_t postedBytes=0;
    std::shared_ptr<Primary> primary;
    closure::Requests requests;

    PeerBuffers* exchange() const {return transport.get();}
    Range onDevice(Range range) const {
        if (range.region.count) range.region.extra=windows->data();
        return range;
    }
    PeerSlice slot(unsigned rank) const {return transport ? transport->slice(rank) : PeerSlice{};}

    const gpu::DeviceArray<HaloLeaf3D>& outgoing(unsigned peer) const {
        return to.size()==1 ? border : to.at(peer).send;
    }
};

// Keep the same host worker and CUDA context for a rank across waves.
// A failed rank must still reach the end barrier before its error is raised.
class Workers {
    std::barrier<> gate_;
    std::vector<std::thread> threads_;
    std::vector<std::exception_ptr> errors_;
    std::function<void(unsigned)> task_;

    void invoke(unsigned r) noexcept {
        errors_[r]=nullptr;
        try {task_(r);}
        catch (...) {errors_[r]=std::current_exception();}
    }
    void stop() {
        task_={};
        gate_.arrive_and_wait();
        for (auto& thread:threads_) thread.join();
    }
public:
    explicit Workers(unsigned ranks):gate_(ranks),errors_(ranks) {
        threads_.reserve(ranks-1);
        try {
            for (unsigned r=1;r<ranks;++r) threads_.emplace_back([this,r] {
                for (;;) {
                    gate_.arrive_and_wait();
                    if (!task_) return;
                    invoke(r);
                    gate_.arrive_and_wait();
                }
            });
        } catch (...) {
            for (auto r=threads_.size()+1;r<ranks;++r) gate_.arrive_and_drop();
            stop();
            throw;
        }
    }
    ~Workers() {stop();}
    void run(std::function<void(unsigned)> task) {
        task_=std::move(task);
        gate_.arrive_and_wait();
        invoke(0);
        gate_.arrive_and_wait();
        task_={};
        for (const auto& error:errors_) if (error) std::rethrow_exception(error);
    }
};
} // namespace

std::vector<unsigned> partition::IbmRank::forecast(GridGeometry grid,std::span<const MortonCode> roots,
                                                    Level level) {
    const unsigned n=roots.size();
    tree.codes_.upload(roots.data(),n);
    gpu::DeviceArray<unsigned> weights(n);
    predictWork<<<std::min(n,65535u),64>>>(grid,tree.codes_.data(),n,geometry.view(),{},level,weights.data());
    check(cudaGetLastError(),"predict distributed root workload");
    return weights.download();
}

void partition::IbmRank::refine(GridGeometry grid,std::span<const MortonCode> roots,Level level) {
    tree.grid_=grid;
    tree.codes_.upload(roots.data(),roots.size());
    tree.levels_.resizeDiscard(roots.size());
    tree.levels_.fillBytes(kBaseLevel);
    tree.flags_.resizeDiscard(roots.size());
    tree.refinePrimary(geometry,level);
    geometry={};
}

void partition::IbmRank::complete(Range range,std::span<const MortonCode> roots,Level level,
                                   unsigned rank,std::span<const MortonCode> incoming) {
    gpu::DeviceArray<MortonCode> received;
    received.upload(incoming.data(),incoming.size());
    const auto split=requests.merge(rank,{received.data(),received.size()});
    const auto total=roots.size()+7ull*split.size();
    if (total<tree.leafCount() || total>UINT32_MAX)
        throw std::length_error("invalid distributed balance size");
    if (total>tree.leafCount()) {
        gpu::DeviceArray<MortonCode> local;
        local.upload(roots.data(),roots.size());
        tree.nextCodes_.resizeDiscard(total);
        tree.nextLevels_.resizeDiscard(total);
        tree.nextFlags_.resizeDiscard(total);
        closure::emit({tree.deviceView(),range,level,local.data(),unsigned(roots.size()),
                       split.data(),unsigned(split.size())},
                      {tree.nextCodes_.data(),tree.nextLevels_.data(),tree.nextFlags_.data()});
        tree.codes_.swap(tree.nextCodes_);
        tree.levels_.swap(tree.nextLevels_);
        tree.flags_.swap(tree.nextFlags_);
    }
    requests={};
}

partition::Border partition::IbmRank::classify(Range range,std::span<const mesh::Vec3d> seeds,bool multiple) {
    LocalPartition::finishSetup(tree);
    const auto t=tree.deviceView();
    gpu::DeviceArray<unsigned> bits;
    gpu::DeviceArray<HaloLeaf3D> border;
    if (multiple) compactBoundary(t,range,nullptr,t.count,bits,border);
    indexPartition(t,range,bits,tree.labels_);
    family::connect(t,bits.data(),tree.labels_.data());
    Border result;
    collectLabels(border,tree.labels_.data(),result);
    for (auto seed:seeds) {
        const auto i=tree.locateSeed(seed);
        std::uint8_t flag;
        check(cudaMemcpy(&flag,t.flags+i,sizeof(flag),cudaMemcpyDeviceToHost),"read distributed seed flag");
        if (flag&LeafSurface) throw std::invalid_argument("IBM seed intersects surface");
        unsigned label;
        check(cudaMemcpy(&label,tree.labels_.data()+i,sizeof(label),cudaMemcpyDeviceToHost),"read distributed seed label");
        result.seeds.push_back(label);
    }
    return result;
}

void partition::IbmRank::stage(Publication& next,const Stitch& result,
        const std::vector<std::uint64_t>& prefix,bool classify) {
    next.ghosts.upload(result.ghosts);
    next.faces.upload(result.faces);
    next.offsets.upload(prefix);
    if (!classify) return;
    gpu::DeviceArray<unsigned> chosen;
    chosen.upload(result.fluidLabels);
    next.zones.resizeDiscard(tree.leafCount());
    assignZones<<<blocks(tree.leafCount()),threads>>>(tree.deviceView(),tree.labels_.data(),chosen.data(),
                                                     chosen.size(),next.zones.data());
    check(cudaGetLastError(),"classify distributed partition");
}

void partition::IbmRank::publish(Publication& next,bool keepLabels) noexcept {
    ghosts.swap(next.ghosts);
    faces.swap(next.faces);
    offsets.swap(next.offsets);
    if (!next.zones.empty()) tree.zones_.swap(next.zones);
    if (!keepLabels) tree.labels_.reset();
    tree.zonesValid_=true;
}

struct MultiGpuIbm3D::State {
    std::vector<int> devices;
    std::vector<std::shared_ptr<Part>> parts;
    std::vector<std::uint64_t> offsets;
    MultiGpuIbmStats stats;
    std::unique_ptr<FrameHistory> history;
    std::shared_ptr<Workers> workers;

    explicit State(const std::vector<int>& ids):devices(ids),parts(ids.size()),offsets(ids.size()+1) {}
    ~State() {release();}
    void release() noexcept {
        workers.reset();
        int previous;
        const bool restore=cudaGetDevice(&previous)==cudaSuccess;
        for (unsigned r=0;r<parts.size();++r) if (parts[r]) {
            cudaSetDevice(devices[r]);
            const auto owner=parts[r]->workspace;
            UseWorkspace scope(owner.get());
            parts[r].reset();
            if (owner && owner->pool) cudaStreamSynchronize(nullptr);
        }
        if (restore) cudaSetDevice(previous);
    }

    // Each phase joins all workers before an input buffer is recycled.
    template<class F>
    void run(F fn) {
        auto worker=[&](unsigned r) {
            check(cudaSetDevice(devices[r]),"bind IBM partition");
            auto& p=*parts[r];
            if (history && !p.workspace) {
                p.workspace=std::make_shared<Workspace>();
                p.workspace->create(devices[r]);
            }
            UseWorkspace scope(p.workspace.get());
            try {
                fn(r,p);
            } catch (...) {
                cudaSetDevice(devices[r]);
                cudaStreamSynchronize(nullptr);
                throw;
            }
            check(cudaStreamSynchronize(nullptr),"complete IBM phase");
        };
        workers->run(worker);
    }

    template<class F>
    void run(double& seconds,F fn) {
        const auto start=Clock::now();
        run(fn);
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
};

MultiGpuIbm3D::~MultiGpuIbm3D()=default;

MultiGpuIbm3D::MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                     const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
                     PeriodicAxes axes,bool forceStaging,bool redistribute)
    :MultiGpuIbm3D(devices,domain,spacing,surface,level,seeds,axes,
                   MultiGpuIbmOptions{forceStaging,redistribute}) {}

MultiGpuIbm3D::MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                     const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
                     PeriodicAxes axes,const MultiGpuIbmOptions& options)
    :MultiGpuIbm3D(devices,domain,spacing,surface,level,seeds,axes,options,nullptr) {}

MultiGpuIbm3D::MultiGpuIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                     const mesh::Geometry& surface,Level level,std::span<const mesh::Vec3d> seeds,
                     PeriodicAxes axes,const MultiGpuIbmOptions& options,const State* previous,
                     partition::Subdomain* region) {
    const bool forceStaging=options.forceStaging;
    const std::set<int> unique(devices.begin(),devices.end());
    if (devices.size()<(region ? 1u : 2u) || devices.size()>UINT32_MAX ||
        unique.size()!=devices.size() || *unique.begin()<0)
        throw std::invalid_argument("at least two distinct device ordinals required");
    const unsigned ranks=devices.size();
    const auto start=Clock::now();
    const auto g=OcTreeData::describeGrid(domain,spacing,false,axes);
    if (surface.triangles.empty()) throw std::invalid_argument("static IBM needs a surface");
    if (level<kBaseLevel || level>g.unitLevel || (seeds.empty() && !region) || seeds.size()>UINT32_MAX)
        throw std::invalid_argument("invalid static IBM depth or seeds");
    const auto* prior=previous ? previous->history.get() : nullptr;
    const auto windows=region ? region->windows : std::span<const WindowBlock>{};
    auto plan=prior ? prior->plan : partition::divide(g,ranks,windows,region && region->exterior,
                                                      region ? region->hole : nullptr);
    const auto radius=options.sizing ? (g.maxRootSize()-std::ldexp(g.maxRootSize(),1-int(level)))/
                                      (options.sizing->gradation-1) : 0.;
    const bool trackContacts=options.trackMotion && options.sizing && options.sizing->stableContacts;
    std::vector<unsigned> moved;
    unsigned tested=0;
    const auto dirty=prior ? partition::changedRoots(plan,g,prior->wall,surface,radius,
                                                     trackContacts ? &moved : nullptr,&tested) :
                             std::vector<std::uint8_t>(plan.codes.size(),1);

    std::vector<MortonCode> seedKeys;
    for (auto p:seeds) {
        MortonCode key;
        if (!pointCode(g,p,key)) throw std::invalid_argument("IBM seed outside domain");
        seedKeys.push_back(key);
    }
    int count;
    check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
    if (*unique.rbegin()>=count)
        throw std::invalid_argument("requested CUDA device is not visible");
    RestoreDevice restore;
    state_=std::make_unique<State>(devices);
    auto& s=*state_;
    auto& stats=s.stats;
    stats.frame=previous ? previous->stats.frame+1 : 1;
    stats.rootCount=plan.codes.size();
    stats.rootTests=tested;
    stats.geometryTriangles=surface.triangles.size();
    stats.changedRoots=std::count(dirty.begin(),dirty.end(),1);
    std::vector<unsigned> stopped;
    if (trackContacts && prior) {
        // changedBounds emits a sorted, unique list of input face IDs.
        const auto& old=prior->movingFaces;
        std::set_difference(old.begin(),old.end(),moved.begin(),moved.end(),std::back_inserter(stopped));
    }
    const bool sameMovingSet=trackContacts && prior && stopped.empty() &&
                             prior->movingFaces.size()==moved.size();
    if (options.trackMotion) {
        stats.workspace.resize(ranks);
        s.history=std::make_unique<FrameHistory>();
        auto& h=*s.history;
        h.domain=domain;
        h.spacing=spacing;
        h.level=level;
        h.seeds.assign(seeds.begin(),seeds.end());
        h.wall=surface;
        h.options=options;
        h.movingFaces=std::move(moved);
    }
    s.workers=prior ? previous->workers : std::make_shared<Workers>(ranks);
    for (unsigned r=0;r<ranks;++r) {
        s.parts[r]=std::make_shared<Part>();
        if (prior) {
            s.parts[r]->workspace=previous->parts[r]->workspace;
            s.parts[r]->transport=previous->parts[r]->transport;
        } else if (region && region->initial) {
            s.parts[r]->transport=std::move(region->initial->state_->parts[r]->transport);
        }
    }
    stats.roots=std::chrono::duration<double>(Clock::now()-start).count();
    const bool localField=!windows.empty() && options.sizing;
    if (localField && region->exterior) region->limits.resize(ranks);
    s.run(stats.geometry,[&](unsigned r,Part& p) {
        if (plan.region.count) {
            if (prior) p.windows=previous->parts[r]->windows;
            else {
                p.windows=std::make_shared<gpu::DeviceArray<WindowBlock>>();
                p.windows->upload(plan.region.extra,plan.region.count);
            }
        }
        // A window transfers these buffers from its first exterior to
        // the moving region. Avoid mapping/unmapping for a one-off tree.
        if (!p.transport && (s.history || (region && region->exterior))) {
            p.transport=std::make_shared<PeerBuffers>();
            if (!forceStaging) p.transport->configure(devices[r],devices);
        }
        if (p.transport) p.exchange()->takeRangeBytes(); // discard any rejected frame
        // IBM needs intersections and unsigned size constraints. Curvature
        // and medial samples build their frames from the triangles directly.
        p.geometry.build(surface,{},false);
        if (options.sizing) {
            const double h=g.maxRootSize();
            const auto minimum=std::ldexp(h,1-int(level));
            if (trackContacts) {
                feature::motion::ContactUpdate update{prior ? &previous->parts[r]->contactFaces : nullptr,
                                                      s.history->movingFaces,p.contactFaces,stopped,sameMovingSet};
                p.sizing.emplace(update.build(p.geometry,minimum,h,*options.sizing));
                if (!r) stats.restrictedContacts=update.restricted;
            } else p.sizing.emplace(p.geometry,minimum,h,*options.sizing);
            if (localField) {
                const unsigned n=p.geometry.triangleCount();
                if (region->exterior) {
                    p.fieldReference.resizeDiscard(n);
                    region->limits[r]=p.fieldReference.data();
                } else {
                    p.bits.resizeDiscard(1);
                    p.bits.fillBytes(0);
                }
                fieldLimits<<<blocks(n),threads>>>(p.sizing->view(),p.geometry.sortedTriangleIds().data(),
                    p.fieldReference.data(),region->limits.at(r),windows.front().interior,
                    p.onDevice(plan.ranges[r]).region,p.bits.data());
                check(cudaGetLastError(),"validate exterior size support");
                if (!region->exterior && p.bits.download()[0]) throw partition::WindowInvalidated{};
            }
        }
    });
    if (options.predict && ranks>1 && level>1) {
        const auto begin=Clock::now();
        auto weights=prior ? prior->forecast : std::vector<unsigned>(plan.codes.size());
        s.run(stats.prediction,[&](unsigned r,Part& p) {
            const auto first=plan.first[r],end=plan.first[r+1];
            std::vector<MortonCode> candidates;
            for (auto i=first;i<end;++i) if (dirty[i]) candidates.push_back(plan.codes[i]);
            if (candidates.empty()) return;
            const unsigned n=candidates.size();
            p.tree.codes_.upload(candidates);
            p.bits.resizeDiscard(n);
            predictWork<<<std::min(n,65535u),64>>>(g,p.tree.codes_.data(),n,p.geometry.view(),
                p.sizing ? p.sizing->view() : feature::SizeFieldView{},level,p.bits.data());
            check(cudaGetLastError(),"predict root workload");
            const auto costs=p.bits.download();
            unsigned j=0;
            for (auto i=first;i<end;++i) if (dirty[i]) weights[i]=costs[j++];
        });
        if (s.history) s.history->forecast=weights;
        const auto forecast=partition::rebalance(plan,g,weights);
        stats.predictedBefore=forecast.before;
        stats.predictedAfter=forecast.after;
        stats.prediction=std::chrono::duration<double>(Clock::now()-begin).count();
    }
    std::vector<unsigned> weights;
    if (s.history || options.rebalance) weights.resize(plan.codes.size());
    s.run(stats.roots,[&](unsigned r,Part& p) {
        auto& t=p.tree;
        t.grid_=g;
        const auto first=plan.first[r],end=plan.first[r+1];
        if (prior && !options.sizing) {
            // Keep the unchanged leaves out of every refinement scan.
            // A forest of just the changed roots needs no adjacency here.
            std::vector<MortonCode> active;
            for (auto i=first;i<end;++i) if (dirty[i]) active.push_back(plan.codes[i]);
            t.codes_.upload(active);
        } else {
            t.codes_.upload(plan.codes.data()+first,end-first);
            // Outside the full size-field support an unchanged root
            // cannot require geometry refinement. Balance may still split it.
            if (options.sizing) t.state_.upload(dirty.data()+first,end-first);
            if (prior) p.reused=std::count(dirty.begin()+first,dirty.begin()+end,0);
        }
        t.levels_.resizeDiscard(t.leafCount());
        t.levels_.fillBytes(kBaseLevel);
        t.flags_.resizeDiscard(t.leafCount());
        if (options.sizing) t.flags_.fillBytes(0);
    });
    struct Refit {
        std::vector<unsigned> offsets;
        std::size_t total=0;
        bool same=false;
    };
    std::vector<Refit> refits(prior && !options.sizing ? ranks : 0);
    if (!options.sizing) s.run(stats.refine,[&](unsigned r,Part& p) {
        auto& t=p.tree;
        if (t.leafCount()) t.refinePrimary(p.geometry,level);
        p.geometry={};
        if (!prior) return;
        const auto first=plan.first[r],end=plan.first[r+1];
        auto& refit=refits[r];
        auto& offsets=refit.offsets;
        offsets.resize(end-first+1);
        if (t.leafCount()) {
            t.nextCodes_.upload(plan.codes.data()+first,end-first);
            t.front_.resizeDiscard(end-first);
            thrust::lower_bound(thrust::device,t.codes_.data(),t.codes_.data()+t.leafCount(),
                                t.nextCodes_.data(),t.nextCodes_.data()+(end-first),t.front_.data());
            check(cudaMemcpy(offsets.data(),t.front_.data(),(end-first)*sizeof(unsigned),
                             cudaMemcpyDeviceToHost),"read compact root offsets");
            offsets.back()=unsigned(t.leafCount());
        }
        bool match=first==prior->plan.first[r] && end==prior->plan.first[r+1];
        for (auto i=first;i<end;++i) {
            weights[i]=dirty[i] ? offsets[i-first+1]-offsets[i-first] : prior->prefix[i+1]-prior->prefix[i];
            match &= weights[i]==prior->prefix[i+1]-prior->prefix[i];
            refit.total+=weights[i];
        }
        if (!match) return;
        refit.same=true;
        if (!t.leafCount()) return;
        p.bits.resizeDiscard(1);
        p.bits.fillBytes(0);
        const auto& old=*previous->parts[r]->primary;
        for (auto i=first;i<end;) {
            if (!dirty[i]) {++i;continue;}
            auto j=i+1;
            while (j<end && dirty[j]) ++j;
            const auto from=prior->prefix[i]-prior->prefix[first];
            const auto n=offsets[j-first]-offsets[i-first];
            comparePrimary<<<blocks(n),threads>>>(t.deviceView(),offsets[i-first],n,old.codes.data()+from,
                old.levels.data()+from,old.flags.data()+from,p.bits.data());
            check(cudaGetLastError(),"compare moving root subtrees");
            i=j;
        }
        refit.same=!p.bits.download()[0];
    });
    // The balanced tree, labels and rank interfaces are deterministic
    // functions of the primary trees, ownership and fixed seeds. Compare
    // actual keys and flags before any splice, not just per-root counts.
    if (!refits.empty() && std::all_of(refits.begin(),refits.end(),[](const Refit& x){return x.same;})) {
        s.history->plan=std::move(plan);
        s.history->prefix=prior->prefix;
        s.history->published.cuts=prior->published.cuts;
        s.offsets=previous->offsets;
        s.run(stats.refine,[&](unsigned r,Part& p){stats.workspace[r]=p.workspace->finish(*p.transport);});
        s.release();
        s.workers=previous->workers;
        s.parts=previous->parts;
        stats.layoutHeld=true;
        stats.reusedLeaves=s.offsets.back();
        stats.total=std::chrono::duration<double>(Clock::now()-start).count();
        return;
    }
    if (!refits.empty()) s.run(stats.refine,[&](unsigned r,Part& p) {
        const auto first=plan.first[r],end=plan.first[r+1];
        auto& t=p.tree;
        const auto& offsets=refits[r].offsets;
        const auto total=refits[r].total;
        if (total==t.leafCount()) return;
        if (total>UINT32_MAX) throw std::length_error("incremental root layout too large");
        if (!t.leafCount() && first==prior->plan.first[r] && end==prior->plan.first[r+1])
            p.primary=previous->parts[r]->primary;
        // Stitch contiguous old and new ranges once, just before balance.
        p.assembled=total;
        t.nextCodes_.resizeDiscard(total);
        t.nextLevels_.resizeDiscard(total);
        t.nextFlags_.resizeDiscard(total);
        std::vector<unsigned char> staging;
        std::size_t pos=0;
        for (auto i=first;i<end;) {
            const auto src=dirty[i] ? r : partition::owner(prior->plan.ranges,plan.codes[i]);
            auto j=i+1;
            while (j<end && dirty[j]==dirty[i] && (dirty[i] || j<prior->plan.first[src+1])) ++j;
            const auto n=dirty[i] ? offsets[j-first]-offsets[i-first] : prior->prefix[j]-prior->prefix[i];
            const auto offset=dirty[i] ? offsets[i-first] :
                prior->prefix[i]-prior->prefix[prior->plan.first[src]];
            const bool peer=r!=src && peerCapable(devices[r],devices[src],forceStaging);
            auto copy=[&](auto* out,const auto* in) {
                transfer(out+pos,devices[r],in+offset,devices[src],n*sizeof(*out),peer,staging,
                         p.exchange(),s.parts[src]->slot(r));
            };
            if (dirty[i]) {
                copy(t.nextCodes_.data(),t.codes_.data());
                copy(t.nextLevels_.data(),t.levels_.data());
                copy(t.nextFlags_.data(),t.flags_.data());
            } else {
                const auto& old=*previous->parts[src]->primary;
                copy(t.nextCodes_.data(),old.codes.data());
                copy(t.nextLevels_.data(),old.levels.data());
                copy(t.nextFlags_.data(),old.flags.data());
                p.reused+=n;
                if (r!=src) p.relocated+=n;
            }
            pos+=n;
            i=j;
        }
        t.codes_.swap(t.nextCodes_);
        t.levels_.swap(t.nextLevels_);
        t.flags_.swap(t.nextFlags_);
    });
    for (const auto& p:s.parts) {
        stats.reusedLeaves+=p->reused;
        stats.relocatedLeaves+=p->relocated;
        stats.assembledLeaves+=p->assembled;
    }

    // Only indices are compacted. No host copy of either leaf array.
    auto exportBoundary=[&](unsigned r,Part& p) {
        if (ranks==1) return;
        if (plan.peers[r].empty() && plan.region.count) {
            p.border.reset();
            return;
        }
        const auto t=p.tree.deviceView();
        compactBoundary(t,p.onDevice(plan.ranges[r]),nullptr,t.count,p.bits,p.border);
        if (p.border.empty()) throw std::logic_error("empty partition interface");
        // A peer touching only an edge can have an empty send list.
        if (p.to.size()>1) for (auto& [peer,channel]:p.to)
            compactBoundary(t,p.onDevice(plan.ranges[peer]),p.border.data(),p.border.size(),p.bits,channel.send);
    };

    auto direct=[&] {
        if (!closure::supported(g,level)) return false;
        struct Packet {
            unsigned from,to,first,count;
            std::vector<MortonCode> stage;
            PostedPacket posted{};
        };
        // A split request can turn a corner and reach a non-neighbor.
        // Prepare outgoing packets in the producer's existing phase.
        std::vector<std::vector<Packet>> packets(ranks);
        s.run(stats.balance,[&](unsigned src,Part& p) {
            auto& req=p.requests;
            req.build(p.tree.deviceView(),plan.first[src+1]-plan.first[src],level,plan.ranges,
                      p.onDevice(plan.ranges[src]).region);
            if (!req.ready) return;
            std::size_t used=0;
            for (unsigned dst=0;dst<ranks;++dst) {
                const auto n=req.first[dst+1]-req.first[dst];
                if (src==dst || !n) continue;
                auto& packet=packets[src].emplace_back(Packet{src,dst,req.first[dst],n,{}});
                if (!peerCapable(devices[dst],devices[src],forceStaging)) packet.stage.resize(n);
                else if (p.transport) {
                    packet.posted=p.exchange()->post(devices[src],req.keys.data()+packet.first,
                                                     sizeof(MortonCode)*n,used);
                }
            }
        });
        for (const auto& p:s.parts) {
            stats.balanceVisits+=p->requests.visits;
            if (!p->requests.ready) {
                s.run(stats.balance,[](unsigned,Part& a){a.requests={};});
                return false;
            }
            stats.waves=std::max(stats.waves,p->requests.rounds);
        }
        std::vector<std::size_t> counts(ranks);
        std::vector<std::uint8_t> prepared(ranks,1);
        std::vector<std::span<MortonCode>> received(ranks);
        for (const auto& list:packets) for (const auto& packet:list) {
            const auto bytes=sizeof(MortonCode)*packet.count;
            counts[packet.to]+=packet.count;
            stats.waveBytes+=bytes;
            if (packet.posted) stats.postedPeerBytes+=bytes;
            else prepared[packet.to]=0;
            if (packet.posted.mapped) stats.mappedPeerBytes+=bytes;
            if (packet.stage.empty()) stats.peerBytes+=bytes;
            else stats.stagedBytes+=bytes;
        }
        stats.peerCopy=stats.peerBytes!=0;
        if (stats.stagedBytes) s.run(stats.exchange,[&](unsigned r,Part& p) {
            for (auto& packet:packets[r]) if (!packet.stage.empty()) {
                check(cudaMemcpy(packet.stage.data(),p.requests.keys.data()+packet.first,
                                 packet.count*sizeof(MortonCode),cudaMemcpyDeviceToHost),"stage split requests");
            }
        });
        if (stats.waveBytes) s.run(stats.exchange,[&](unsigned r,Part& p) {
            if (!counts[r]) return;
            auto* inbox=prepared[r] ? static_cast<MortonCode*>(
                p.exchange()->receiveBuffer(devices[r],counts[r]*sizeof(MortonCode))) : nullptr;
            if (!inbox) p.requests.imports.resizeDiscard(counts[r]);
            auto* dst=inbox ? inbox : p.requests.imports.data();
            received[r]={dst,counts[r]};
            for (const auto& list:packets) for (const auto& packet:list) if (packet.to==r) {
                const auto bytes=packet.count*sizeof(MortonCode);
                if (inbox) {
                    packet.posted.receive(dst,devices[r],devices[packet.from],bytes);
                } else if (packet.stage.empty()) {
                    const auto* src=s.parts[packet.from]->requests.keys.data()+packet.first;
                    peerTransfer(dst,devices[r],src,devices[packet.from],bytes,p.exchange(),packet.posted,
                                 s.parts[packet.from]->slot(r));
                } else check(cudaMemcpy(dst,packet.stage.data(),bytes,cudaMemcpyHostToDevice),
                             "load split requests");
                dst+=packet.count;
            }
        });
        s.run(stats.balance,[&](unsigned r,Part& p) {
            auto& t=p.tree;
            const auto split=p.requests.merge(r,received[r]);
            const unsigned begin=plan.first[r],n=plan.first[r+1]-begin;
            const auto count=n+7ull*split.size();
            if (count<t.leafCount()) throw std::logic_error("primary split node missing");
            if (count>UINT32_MAX) throw std::length_error("balanced partition exceeds local index range");
            p.splits=(count-t.leafCount())/7;
            if (p.splits) {
                gpu::DeviceArray<MortonCode> roots;
                roots.upload(plan.codes.data()+begin,n);
                t.nextCodes_.resizeDiscard(count);
                t.nextLevels_.resizeDiscard(count);
                t.nextFlags_.resizeDiscard(count);
                closure::emit({t.deviceView(),p.onDevice(plan.ranges[r]),level,roots.data(),n,split.data(),unsigned(split.size())},
                              {t.nextCodes_.data(),t.nextLevels_.data(),t.nextFlags_.data()});
                t.codes_.swap(t.nextCodes_);
                t.levels_.swap(t.nextLevels_);
                t.flags_.swap(t.nextFlags_);
            }
            p.requests={};
            exportBoundary(r,p);
        });
        for (const auto& p:s.parts) if (p->splits) stats.balanceWrites+=p->tree.leafCount();
        stats.directBalance=true;
        return true;
    };

    auto* seam=region ? region->seam : nullptr;
    auto close=[&](bool useField) {
        const bool inspect=useField && seam;
        const bool deviceCheck=inspect && !region->exterior && !seam->waveEnds.empty();
        if (inspect && region->exterior) seam->waveRanges=plan.ranges;
        if (deviceCheck) {
            std::vector<HaloLeaf3D> records;
            if (!prior) {
                records.reserve(seam->waveEnds.back());
                for (const auto& wave:seam->waves) for (const auto& b:wave)
                    records.insert(records.end(),b.leaves.begin(),b.leaves.end());
            }
            stats.seamBytes=seam->waveEnds.back()*sizeof(HaloLeaf3D);
            stats.hostInterfaceBytes+=records.size()*sizeof(HaloLeaf3D)*ranks;
            s.run(stats.balance,[&](unsigned r,Part& p) {
                if (prior) p.frozenWaves=previous->parts[r]->frozenWaves;
                else {
                    p.frozenWaves=std::make_shared<gpu::DeviceArray<HaloLeaf3D>>();
                    p.frozenWaves->upload(records);
                }
                p.invalidWave.resizeDiscard(1);
                p.invalidWave.fillBytes(0);
            });
            if (!prior) {
                // All future frames share these immutable device records.
                // Keep the final exterior topology, not its host wave copies.
                seam->waves.clear();
                seam->waveRanges.clear();
            }
        }
        auto validate=[&](unsigned r,Part& p,unsigned wave) {
            const auto& ends=seam->waveEnds;
            const auto w=std::min(wave,unsigned(ends.size()-1));
            const unsigned first=w ? ends[w-1] : 0;
            const WaveGuard guard{p.frozenWaves->data()+first,ends[w]-first};
            const auto t=p.tree.deviceView();
            validateWave<<<blocks(std::max(t.count,guard.count)),threads>>>(
                t,p.onDevice(plan.ranges[r]),p.tree.split_.data(),guard,p.invalidWave.data());
            check(cudaGetLastError(),"check size field across region boundary");
        };
        bool stageAny=false;
        for (unsigned r=0;r<ranks;++r) for (auto peer:plan.peers[r]) {
            const bool capable=peerCapable(devices[peer],devices[r],forceStaging);
            s.parts[r]->to[peer].peerCopy=capable;
            stageAny|=!capable;
        }

        for (;;) {
            std::vector<Border> trace(inspect && !deviceCheck ? ranks : 0);
            // In the single-device field algorithm a CUT parent constrains
            // nearby edges in the same round that splits it. Delaying balance
            // until after the field converges loses that transient constraint.
            if (useField) s.run(stats.refine,[&](unsigned,Part& p) {
                auto& t=p.tree;
                const unsigned n=t.collectFront();
                t.split_.resizeDiscard(t.leafCount());
                t.split_.fillBytes(0);
                if (n) {
                    applySizeFieldFront<<<blocks(n),threads>>>(p.sizing->view(),t.deviceView(),
                        t.front_.data(),n,level,stats.waves==0,t.flags_.data(),t.split_.data());
                    check(cudaGetLastError(),"classify partition size front");
                }
            });
            s.run(stats.balance,[&](unsigned r,Part& p) {
                exportBoundary(r,p);
                if (!p.transport) return;
                std::size_t used=0;
                for (auto& [peer,channel]:p.to) if (channel.peerCopy) {
                    const auto& send=p.outgoing(peer);
                    channel.posted=p.exchange()->post(devices[r],send.data(),send.size()*sizeof(HaloLeaf3D),
                                                      used);
                }
                p.postedBytes+=used;
            });
            ++stats.waves;
            for (const auto& p:s.parts) stats.balanceVisits+=p->tree.leafCount();
            for (auto& p:s.parts) for (const auto& [peer,channel]:p->to) {
                const auto bytes=p->outgoing(peer).size()*sizeof(HaloLeaf3D);
                stats.waveBytes+=bytes;
                if (channel.peerCopy) stats.peerBytes+=bytes;
                else stats.stagedBytes+=bytes;
                if (channel.posted.mapped) stats.mappedPeerBytes+=bytes;
            }
            stats.peerCopy=stats.peerBytes!=0;
            if (stageAny) s.run(stats.exchange,[](unsigned,Part& p) {
                for (auto& [peer,channel]:p.to) {
                    if (channel.peerCopy) continue;
                    const auto& send=p.outgoing(peer);
                    channel.staging.resize(send.size());
                    if (!send.empty())
                        check(cudaMemcpy(channel.staging.data(),send.data(),send.size()*sizeof(HaloLeaf3D),
                                         cudaMemcpyDeviceToHost),"stage boundary leaves");
                }
            });
            s.run(stats.exchange,[&](unsigned r,Part& p) {
                std::size_t total=0;
                bool prepared=bool(p.transport);
                for (auto peer:plan.peers[r]) {
                    const auto& src=*s.parts[peer];
                    const auto count=src.outgoing(r).size();
                    total+=count;
                    if (count && !src.to.at(r).posted) prepared=false;
                }
                if (total>UINT32_MAX) throw std::length_error("too many received boundary leaves");
                // An overflow transfer borrows the same receive buffer.
                // Use it in place only for a complete, prepared wave.
                auto* inbox=prepared ? static_cast<HaloLeaf3D*>(
                    p.exchange()->receiveBuffer(devices[r],total*sizeof(HaloLeaf3D))) : nullptr;
                if (!inbox) p.ghosts.resizeDiscard(total);
                auto* base=inbox ? inbox : p.ghosts.data();
                p.incoming={base,total};
                unsigned first=0;
                for (auto peer:plan.peers[r]) {
                    const auto& src=*s.parts[peer];
                    const auto& send=src.outgoing(r);
                    if (send.empty()) continue;
                    const auto& channel=src.to.at(r);
                    auto* dest=base+first;
                    const auto bytes=send.size()*sizeof(HaloLeaf3D);
                    if (inbox) {
                        channel.posted.receive(dest,devices[r],devices[peer],bytes);
                    } else if (channel.peerCopy) {
                        peerTransfer(dest,devices[r],send.data(),devices[peer],bytes,p.exchange(),channel.posted,
                                     src.slot(r));
                    } else {
                        check(cudaMemcpy(dest,channel.staging.data(),bytes,cudaMemcpyHostToDevice),
                              "load staged boundary leaves");
                    }
                    first+=send.size();
                }
            });
            s.run(stats.balance,[&](unsigned r,Part& p) {
                const auto t=p.tree.deviceView();
                p.bits.resizeDiscard((t.count-1)/32+1);
                p.bits.fillBytes(0);
                const unsigned n=p.incoming.size();
                markSplits<<<blocks(std::max(t.count,n)),threads>>>(t,p.onDevice(plan.ranges[r]),p.incoming.data(),n,p.bits.data());
                check(cudaGetLastError(),"mark local and cross-partition splits");
                p.incoming={};
                auto& split=p.tree.split_;
                split.resizeDiscard(t.count);
                unpack<<<blocks(t.count),threads>>>(t.count,p.bits.data(),split.data(),useField);
                check(cudaGetLastError(),"expand partition split mask");
                if (deviceCheck) validate(r,p,stats.waves-1);
                else if (inspect) {
                    compactBoundary<true>(t,p.onDevice(plan.ranges[r]),nullptr,t.count,p.bits,p.ghosts,split.data());
                    trace[r].leaves=p.ghosts.download();
                }
                p.splits=p.tree.splitMarked(split.data(),nullptr);
                if (!p.splits) p.tree.state_.fillBytes(0);
            });
            for (const auto& p:s.parts) if (p->splits) stats.balanceWrites+=p->tree.leafCount();
            const bool done=std::none_of(s.parts.begin(),s.parts.end(),[](const auto& p){return p->splits!=0;});
            if (deviceCheck && done) {
                // A single status word accumulates all failed directions
                // and rounds. Do not publish until all ranks agree.
                s.run(stats.balance,[&](unsigned r,Part& p) {
                    for (unsigned w=stats.waves;w<seam->waveEnds.size();++w) validate(r,p,w);
                    if (p.invalidWave.download()[0]) throw partition::WindowInvalidated{};
                    p.invalidWave.reset();
                });
                stats.hostInterfaceBytes+=ranks*sizeof(unsigned);
                stats.seamDeviceWaves=std::max(stats.waves,unsigned(seam->waveEnds.size()));
            } else if (inspect && !deviceCheck) {
                const auto start=Clock::now();
                for (const auto& b:trace) stats.hostInterfaceBytes+=b.leaves.size()*sizeof(HaloLeaf3D);
                if (region->exterior) {
                    seam->waves.push_back(std::move(trace));
                    if (done) seam->indexWaves(8u<<20);
                } else {
                    seam->verifyWave(g,plan.ranges,trace,stats.waves-1,done);
                    if (done) stats.seamHostWaves=std::max(stats.waves,unsigned(seam->waves.size()));
                }
                stats.balance+=std::chrono::duration<double>(Clock::now()-start).count();
            }
            if (done) break;
        }

    };
    if (options.sizing) close(true);

    for (const auto& p:s.parts) stats.maxBefore=std::max(stats.maxBefore,unsigned(p->tree.leafCount()));
    stats.maxAfter=stats.maxBefore;
    if ((options.rebalance && ranks>1) || s.history) {
        const auto before=Clock::now();
        s.run(stats.repartition,[&](unsigned r,Part& p) {
            auto& t=p.tree;
            if (!prior || options.sizing) {
                const unsigned begin=plan.first[r],n=plan.first[r+1]-begin;
                t.nextCodes_.upload(plan.codes.data()+begin,n);
                t.front_.resizeDiscard(n);
                thrust::lower_bound(thrust::device,t.codes_.data(),t.codes_.data()+t.leafCount(),
                                    t.nextCodes_.data(),t.nextCodes_.data()+n,t.front_.data());
                const auto index=t.front_.download();
                for (unsigned i=0;i<n;++i)
                    weights[begin+i]=(i+1<n ? index[i+1] : unsigned(t.leafCount()))-index[i];
            }
            if (s.history && !options.sizing && !p.primary) {
                // Never cache balance-only cells: their support may disappear
                // when an adjacent root coarsens on the next frame.
                auto save=[&](auto& to,const auto& from) {
                    to.resizeDiscard(from.size());
                    check(cudaMemcpyAsync(to.data(),from.data(),from.size()*sizeof(*from.data()),
                                          cudaMemcpyDeviceToDevice),"retain primary subtree");
                };
                p.primary=std::make_shared<Primary>();
                save(p.primary->codes,t.codes_);
                save(p.primary->levels,t.levels_);
                save(p.primary->flags,t.flags_);
            }
        });
        if (s.history) {
            s.history->plan=plan;
            auto& prefix=s.history->prefix;
            prefix.resize(weights.size()+1);
            std::inclusive_scan(weights.begin(),weights.end(),prefix.begin()+1,
                                std::plus<std::uint64_t>{},std::uint64_t{0});
        }
        const auto move=options.rebalance && ranks>1 ? partition::rebalance(plan,g,weights) : Migration{};
        if (options.rebalance && ranks>1) stats.maxAfter=move.after;
        stats.migratedLeaves=move.moved;
        if (move.moved) {
            if (options.sizing) s.run(stats.repartition,[](unsigned,Part& p) {p.to.clear();});
            // All source views remain live until every destination has
            // finished. Only changed intervals allocate replacement storage.
            s.run(stats.repartition,[&](unsigned r,Part& p) {
                const auto& imports=move.incoming[r];
                if (imports.empty()) return;
                auto& t=p.tree;
                std::size_t count=0;
                for (const auto& slice:imports) count+=slice.count;
                t.nextCodes_.resizeDiscard(count);
                t.nextLevels_.resizeDiscard(count);
                t.nextFlags_.resizeDiscard(count);
                std::vector<unsigned char> staging;
                std::size_t pos=0;
                for (const auto& slice:imports) {
                    const unsigned src=slice.source;
                    const auto in=s.parts[src]->tree.deviceView();
                    const bool peer=src!=r && peerCapable(devices[r],devices[src],forceStaging);
                    if (peer) p.peerMoved+=slice.count;
                    auto copy=[&](auto* out,const auto* data) {
                        transfer(out+pos,devices[r],data+slice.first,devices[src],
                                 slice.count*sizeof(*out),peer,staging,p.exchange(),s.parts[src]->slot(r));
                    };
                    copy(t.nextCodes_.data(),in.codes);
                    copy(t.nextLevels_.data(),in.levels);
                    copy(t.nextFlags_.data(),in.flags);
                    pos+=slice.count;
                }
            });
            s.run(stats.repartition,[&](unsigned r,Part& p) {
                if (move.incoming[r].empty()) return;
                auto& t=p.tree;
                t.codes_.swap(t.nextCodes_);
                t.levels_.swap(t.nextLevels_);
                t.flags_.swap(t.nextFlags_);
                if (options.sizing) {
                    t.state_.resizeDiscard(t.leafCount());
                    t.state_.fillBytes(0);
                }
            });
            constexpr auto bytes=sizeof(MortonCode)+sizeof(Level)+sizeof(std::uint8_t);
            for (const auto& p:s.parts) stats.migrationPeerBytes+=p->peerMoved*bytes;
            stats.migrationStagedBytes=move.moved*bytes-stats.migrationPeerBytes;
        }
        stats.repartition=std::chrono::duration<double>(Clock::now()-before).count();
    }
    std::vector<std::vector<mesh::Vec3d>> points(ranks);
    for (std::size_t i=0;i<seeds.size();++i)
        points[partition::owner(plan.ranges,seedKeys[i])].push_back(seeds[i]);
    if (options.sizing ? stats.migratedLeaves!=0 : !direct()) close(false);
    for (const auto& p:s.parts) {
        stats.postedPeerBytes+=p->postedBytes;
        if (p->transport) stats.mappedRangeBytes+=p->exchange()->takeRangeBytes();
    }

    for (unsigned r=0;r<ranks;++r) s.offsets[r+1]=s.offsets[r]+s.parts[r]->tree.leafCount();
    stats.classifiedLeaves=s.offsets.back();
    std::vector<partition::Border> borders(ranks);
    std::vector<partition::Border> edge;
    if (seam) {
        if (region->exterior) {
            seam->outside=plan.ranges;
            seam->frozen.resize(ranks);
            region->rootCounts.resize(ranks);
        } else edge.resize(ranks);
    }
    auto capture=[&](unsigned r,Part& p,partition::Border& b,const unsigned* labels) {
        const auto t=p.tree.deviceView();
        compactBoundary<true>(t,p.onDevice(plan.ranges[r]),nullptr,t.count,p.bits,p.border);
        if (labels && !p.border.empty()) {
            gpu::DeviceArray<unsigned> gathered(p.border.size());
            gatherLabels<<<blocks(p.border.size()),threads>>>(labels,p.border.data(),p.border.size(),gathered.data());
            check(cudaGetLastError(),"gather window labels");
            b.labels=gathered.download();
        }
        b.leaves=p.border.download();
        p.border.reset();
        p.bits.reset();
    };
    s.run(stats.adjacency,[&](unsigned r,Part& p) {
        p.to.clear();
        p.sizing.reset();
        p.geometry={};
        p.ghosts.reset();
        p.tree.clearFlags(LeafFresh|LeafPending);
        LocalPartition::finishSetup(p.tree);
        indexPartition(p.tree.deviceView(),p.onDevice(plan.ranges[r]),p.bits,p.tree.labels_);
    });
    s.run(stats.classification,[&](unsigned r,Part& p) {
        auto& b=borders[r];
        b.isolated=plan.peers[r].empty();
        const auto t=p.tree.deviceView();
        auto* labels=p.tree.labels_.data();
        partition::family::connect(t,p.bits.data(),labels);
        p.bits.reset();
        collectLabels(p.border,labels,b);
        if (!edge.empty()) capture(r,p,edge[r],labels);
        if (seam && region->exterior) capture(r,p,seam->frozen[r],labels);
        for (auto seed:points[r]) {
            const auto i=p.tree.locateSeed(seed);
            std::uint8_t flags;
            check(cudaMemcpy(&flags,t.flags+i,sizeof(flags),cudaMemcpyDeviceToHost),"read seed flag");
            if (flags&LeafSurface) {
                // The only seed inside a clipped window is a proxy for
                // the exterior. Retry with the caller's actual seeds.
                if (!windows.empty() && !region->exterior) throw partition::WindowInvalidated{};
                throw std::invalid_argument("IBM seed intersects surface");
            }
            unsigned label;
            check(cudaMemcpy(&label,labels+i,sizeof(label),cudaMemcpyDeviceToHost),"read seed label");
            b.seeds.push_back(label);
        }
    });
    const auto reconcile=Clock::now();
    if (!edge.empty()) seam->connect(g,plan.ranges,edge,borders);
    const auto frozen=seam && region->exterior ? std::span<Border>(seam->frozen) : std::span<Border>{};
    const auto result=partition::stitch(g,plan.ranges,borders,
                                        [&](auto task){s.workers->run(std::move(task));},frozen);
    if (!edge.empty()) seam->resolve(borders,result);
    for (unsigned r=0;r<ranks;++r) {
        stats.hostInterfaceBytes+=borders[r].leaves.size()*(sizeof(HaloLeaf3D)+sizeof(unsigned))+
            result[r].ghosts.size()*sizeof(HaloLeaf3D)+s.offsets.size()*sizeof(std::uint64_t)+
            result[r].faces.size()*sizeof(InterfaceFace3D)+result[r].fluidLabels.size()*sizeof(unsigned)+
            result[r].groups.size()*(sizeof(GroupMember)+2*sizeof(unsigned))+
            result[r].ghostGroups.size()*sizeof(unsigned);
    }
    stats.merge=std::chrono::duration<double>(Clock::now()-reconcile).count();
    stats.classification+=stats.merge;
    if (!windows.empty() && (!seam || region->exterior)) partition::selectShell(g,plan,*region);
    s.run(stats.classification,[&](unsigned r,Part& p) {
        p.ghosts.upload(result[r].ghosts);
        p.offsets.upload(s.offsets);
        p.faces.upload(result[r].faces);
        gpu::DeviceArray<unsigned> selected;
        selected.upload(result[r].fluidLabels);
        auto& t=p.tree;
        t.zones_.resizeDiscard(t.leafCount());
        assignZones<<<blocks(t.leafCount()),threads>>>(t.deviceView(),t.labels_.data(),selected.data(),
                                                     selected.size(),t.zones_.data());
        check(cudaGetLastError(),"classify partition");
        t.zonesValid_=true;
        if (!result[r].groups.empty() || !result[r].ghostGroups.empty()) {
            p.exterior=std::make_unique<ExteriorZones>();
            p.exterior->build(t.labels_.data(),t.leafCount(),result[r]);
        }
        t.labels_.reset();
        if (region && !region->shell.empty() && !region->shell[r].empty()) {
            auto& rows=region->shell[r];
            p.border.upload(rows);
            if (seam) {
                p.bits.resizeDiscard(rows.size());
                p.bits.fillBytes(0);
            }
            gatherShell<<<blocks(rows.size()),threads>>>(t.deviceView(),p.onDevice(plan.ranges[r]),p.border.data(),rows.size(),
                                                         seam ? p.bits.data() : nullptr);
            check(cudaGetLastError(),"inspect window guard layer");
            rows=p.border.download();
            if (seam) {
                region->rootCounts[r]=p.bits.download();
                p.bits.reset();
            }
            p.border.reset();
        }
        if (p.workspace) stats.workspace[r]=p.workspace->finish(*p.transport);
    });
    if (region) for (const auto& rows:region->shell)
        stats.hostInterfaceBytes+=2*rows.size()*sizeof(HaloLeaf3D);
    if (seam) for (unsigned r=0;r<ranks;++r) {
        const auto& b=region->exterior ? seam->frozen[r] : edge[r];
        stats.hostInterfaceBytes+=b.leaves.size()*sizeof(HaloLeaf3D)+b.labels.size()*sizeof(unsigned);
        if (region->exterior) stats.hostInterfaceBytes+=region->rootCounts[r].size()*sizeof(unsigned);
    }
    if (!s.history) s.workers.reset();
    else if (!windows.empty()) s.history->published.cuts=std::move(plan.first);
    stats.total=std::chrono::duration<double>(Clock::now()-start).count();
}

void MultiGpuIbm3D::comparePrevious(const MultiGpuIbm3D& old,WindowChanges3D& changes) {
    auto& h=*state_->history;
    // A receiver can still be reading the old rank's pool. Join its
    // device stream (also on failure) before either layout is released.
    const auto run=[&](auto task) {state_->run([&](unsigned r,Part&) {task(r);});};
    std::vector<partition::PeerBuffers*> buffers;
    for (auto& p:state_->parts) buffers.push_back(p->exchange());
    partition::compareWindow(old,*this,h.plan.codes,old.state_->history->published,h.published,
                             h.options.forceStaging,buffers,run,changes);
    for (auto* buffer:buffers) state_->stats.mappedRangeBytes+=buffer->takeRangeBytes();
}

void MultiGpuIbm3D::describeExterior(std::span<const unsigned> open,WindowChanges3D& changes) {
    std::map<MortonCode,RootChange3D> rows;
    for (unsigned r=0;r<rankCount();++r) {
        auto& p=*state_->parts[r];
        if (!p.exterior) continue;
        check(cudaSetDevice(device(r)),"inspect exterior device");
        p.exterior->describe(view(r),open,rows);
    }
    for (const auto& [key,row]:rows) changes.roots.push_back(row);
    std::sort(changes.roots.begin(),changes.roots.end(),[](const auto& a,const auto& b){return a.code<b.code;});
}

void MultiGpuIbm3D::updateExterior(MultiGpuIbm3D& exterior,std::span<const unsigned> open) {
    // Reuse the active workers, but keep the background buffers outside
    // their temporary pools. All ranks finish before any view is changed.
    auto& parts=exterior.state_->parts;
    state_->workers->run([&](unsigned r) {
        auto& p=*parts[r];
        if (!p.exterior) return;
        check(cudaSetDevice(exterior.device(r)),"bind exterior device");
        try {
            p.exterior->prepare(exterior.view(r),open);
        } catch (...) {
            cudaStreamSynchronize(nullptr);
            throw;
        }
        check(cudaStreamSynchronize(nullptr),"complete exterior update");
    });
    for (auto& p:parts) if (p->exterior) p->exterior->publish(p->tree.zones_,p->ghosts,open);
}

void MultiGpuIbm3D::updateGeometry(const mesh::Geometry& wall) {
    if (!state_->history) throw std::logic_error("enable trackMotion before updating a multi-GPU mesh");
    const auto& h=*state_->history;
    const auto begin=Clock::now();
    const bool same=h.wall.positions.size()==wall.positions.size() &&
        h.wall.triangles.size()==wall.triangles.size() &&
        std::equal(wall.positions.begin(),wall.positions.end(),h.wall.positions.begin(),
            [](auto a,auto b){return a.x==b.x && a.y==b.y && a.z==b.z;}) &&
        std::equal(wall.triangles.begin(),wall.triangles.end(),h.wall.triangles.begin(),
            [](auto a,auto b){return a.v0==b.v0 && a.v1==b.v1 && a.v2==b.v2;});
    if (same) {
        const auto frame=state_->stats.frame;
        auto memory=std::move(state_->stats.workspace);
        state_->stats={};
        auto& stats=state_->stats;
        stats.workspace=std::move(memory);
        stats.held=true;
        stats.layoutHeld=true;
        stats.frame=frame+1;
        stats.rootCount=h.plan.codes.size();
        stats.reusedLeaves=state_->offsets.back();
        stats.total=std::chrono::duration<double>(Clock::now()-begin).count();
        return;
    }
    // Commit only after all devices have classified the new geometry.
    {
        MultiGpuIbm3D next(state_->devices,h.domain,h.spacing,wall,h.level,h.seeds,
                           view(0).grid.periodic,h.options,state_.get());
        state_.swap(next.state_);
    }
    state_->stats.total=std::chrono::duration<double>(Clock::now()-begin).count();
}

unsigned MultiGpuIbm3D::rankCount() const {return state_->devices.size();}
int MultiGpuIbm3D::device(unsigned rank) const {return state_->devices.at(rank);}
const MultiGpuIbmStats& MultiGpuIbm3D::stats() const {return state_->stats;}
PartitionView3D MultiGpuIbm3D::view(unsigned rank) const {
    const auto& p=*state_->parts.at(rank);
    const auto t=p.tree.deviceView();
    const auto& offsets=state_->offsets;
    return {t.grid,t.codes,t.levels,t.flags,t.zones,p.ghosts.data(),p.faces.data(),
            t.count,unsigned(p.ghosts.size()),unsigned(p.faces.size()),rank,offsets[rank],
            rankCount()==2 ? offsets[1-rank] : UINT64_MAX,p.offsets.data(),rankCount()};
}

OcTreeHostData MultiGpuIbm3D::download(unsigned rank) const {
    RestoreDevice restore;
    check(cudaSetDevice(device(rank)),"download IBM partition");
    return state_->parts[rank]->tree.download();
}

void MultiGpuIbm3D::write(const std::filesystem::path& dir,bool inlineVtu) const {
    const MultiGpuIbm3D* pieces[]={this};
    writePieces(pieces,dir,inlineVtu);
}

void MultiGpuIbm3D::writePieces(std::span<const MultiGpuIbm3D* const> pieces,
                               const std::filesystem::path& dir,bool inlineVtu) {
    if (!std::filesystem::create_directory(dir))
        throw std::invalid_argument("partition output requires a new directory");
    RestoreDevice restore;
    unsigned count=0;
    for (auto* part:pieces) for (unsigned r=0;r<part->rankCount();++r) {
        check(cudaSetDevice(part->device(r)),"write IBM partition");
        const auto file=(dir/("part"+std::to_string(count++)+".vtu")).string();
        if (inlineVtu) writeVtuInline(file,part->state_->parts[r]->tree);
        else writeVtu(file,part->state_->parts[r]->tree);
    }
    partition::writeIndex(dir,count);
}

void partition::writeIndex(const std::filesystem::path& dir,unsigned count) {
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
)";
    for (unsigned r=0;r<count;++r)
        out<<"<Piece Source=\"part"<<r<<".vtu\"/>\n";
    out<<R"(</PUnstructuredGrid>
</VTKFile>
)";
    out.close();
}
} // namespace octree
