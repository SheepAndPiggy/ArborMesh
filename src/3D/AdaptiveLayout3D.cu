#include "AdaptiveLayout3D.hpp"
#include "InterfaceCells.cuh"
#include "RefinementDevice.cuh"
#include "OctreeNeighbors.cuh"

#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace octree {
namespace {
constexpr unsigned threads = 128, overflow = 23, pending = 24;
unsigned blocks(std::size_t n) { return (n+threads-1)/threads; }

// Split nodes and finest CUT leaves share a table. The leading bit marks
// depth, including bit 63 for a full-depth Morton key.
struct Table {
    GridGeometry grid;
    unsigned capacity, level, queueSize;
    unsigned long long* keys;
    unsigned *below, *slots, *counts;
    MortonCode* queue;
    Level* depths;

    __device__ MortonCode marker(unsigned k) const {
        return 1ull << (3*(morton::kBitsPerAxis+k-grid.unitLevel));
    }
    __device__ unsigned hash(MortonCode key) const {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ull;
        key ^= key >> 27;
        return unsigned(key) & (capacity-1);
    }
    __device__ unsigned find(MortonCode code, unsigned k) const {
        const auto key = marker(k) | (code >> (3*(grid.unitLevel-k)));
        unsigned s = hash(key);
        for (unsigned j = 0; j < 128; ++j) {
            if (keys[s] == key) return s;
            if (!keys[s]) break;
            s = (s+1) & (capacity-1);
        }
        return capacity;
    }
    __device__ void add(unsigned k, unsigned x, unsigned y, unsigned z, unsigned sub = 0) const {
        const auto h = cellUnits(grid,k);
        if (!grid.wrapIndex(x,grid.unitCount[0]/h,0) ||
            !grid.wrapIndex(y,grid.unitCount[1]/h,1) ||
            !grid.wrapIndex(z,grid.unitCount[2]/h,2)) return;
        const auto key = marker(k) | morton::encode(x,y,z);
        unsigned s = hash(key);
        for (unsigned j = 0; j < 128; ++j) {
            const auto old = atomicCAS(keys+s,0ull,key);
            if (old == 0 || old == key) {
                if (!old) {
                    // Adjacent levels occupy opposite ends of one array.
                    // Together they cannot exceed the occupied hash slots.
                    const unsigned pos=atomicAdd(counts+k,1u);
                    slots[(k&1) ? capacity-1-pos : pos]=s;
                }
                if (sub) atomicAdd(below+s, sub);
                return;
            }
            s = (s+1) & (capacity-1);
        }
        atomicExch(counts+overflow,1u);
    }
    __device__ void test(surface::LbvhView bvh, MortonCode code, Level k, unsigned out) const {
        if (!surface::boxIntersectsSurface(bvh,cellBox(grid,code,k))) return;
        if (k == level) {
            unsigned x,y,z;
            morton::decode(code >> (3*(grid.unitLevel-k)),x,y,z);
            add(k,x,y,z);
        } else {
            const unsigned i = atomicAdd(counts+pending,1u);
            if (i < queueSize) {
                queue[out+i] = code;
                depths[out+i] = k;
            }
        }
    }
    __device__ unsigned splits(MortonCode code, unsigned k) const {
        if (k >= level) return 0;
        const auto s = find(code,k);
        return s == capacity ? 0 : 1+below[s];
    }
    __device__ unsigned survivor(MortonCode code, unsigned k) const {
        while (k > 1 && !splits(code,k-1)) {
            if (code & (7ull << (3*(grid.unitLevel-k)))) return 0;
            --k;
        }
        return k;
    }
};

__global__ void discover(Table t, surface::LbvhView bvh, OcTreeDeviceView old) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < old.count) t.test(bvh,old.codes[i],old.levels[i],0);
}

__global__ void markInterfaceCells(Table t, surface::LbvhView bvh, unsigned limit) {
    const unsigned f=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (f>=unsigned(bvh.triangleCount)) return;
    const bool ok=interfaces::visitCells(t.grid,t.level,bvh,f,limit,
        [&](MortonCode,unsigned x,unsigned y,unsigned z){ t.add(t.level,x,y,z); });
    if (!ok && !(threadIdx.x&31)) atomicExch(t.counts,1u);
}

__global__ void descend(Table t, surface::LbvhView bvh, unsigned start, unsigned count) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i/8 >= count) return;
    const auto k = t.depths[start+i/8];
    const auto code = childCode(t.grid,t.queue[start+i/8],k,i%8);
    t.test(bvh,code,k+1,t.queueSize-start);
}

// A split needs its parent and the parents across its three exterior
// faces. Only its own parent inherits the subtree size. At CUT depth
// request the IBM edge neighbors and the second layer when configured.
__global__ void propagate(Table t, unsigned k, unsigned layers) {
    for (unsigned i = blockIdx.x*blockDim.x+threadIdx.x; i < t.counts[k]; i += blockDim.x*gridDim.x) {
        const unsigned s = t.slots[(k&1) ? t.capacity-1-i : i];
        unsigned x,y,z;
        morton::decode(t.keys[s]^t.marker(k),x,y,z);
        const int a = x%2 ? 1 : -1, b = y%2 ? 1 : -1, c = z%2 ? 1 : -1;
        x /= 2; y /= 2; z /= 2;
        t.add(k-1,x,y,z,k == t.level ? 0 : 1+t.below[s]);
        t.add(k-1,x+a,y,z);
        t.add(k-1,x,y+b,z);
        t.add(k-1,x,y,z+c);
        if (k != t.level) continue;
        if (!t.grid.overset || layers >= 2) {
            t.add(k-1,x+a,y+b,z);
            t.add(k-1,x+a,y,z+c);
            t.add(k-1,x,y+b,z+c);
        }
        if (layers >= 2) {
            t.add(k-1,x-a,y,z);
            t.add(k-1,x,y-b,z);
            t.add(k-1,x,y,z-c);
        }
    }
}

// At depth k add only the parents which must split. The ordinary upward
// propagation now merges geometric, application and balance requirements
// before emitting any leaves. No additional node is marked as CUT.
__global__ void requestSplits(Table t,unsigned k,const PointTarget3D* points,unsigned np,
                              const LeafTarget3D* regions,unsigned nr) {
    const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    MortonCode key;
    if (i<np) {
        const auto p=points[i];
        if (!targets::valid(p) || min(t.level,targets::required(t.grid,p.level,p.maxEdge))!=k+1 ||
            !pointCode(t.grid,p.point,key)) return;
    } else {
        if (i-np>=nr) return;
        const auto r=regions[i-np];
        if (min(t.level,unsigned(r.requested))!=k+1) return;
        key=r.code;
    }
    unsigned x,y,z;
    morton::decode(key>>(3*(t.grid.unitLevel-k)),x,y,z);
    t.add(k,x,y,z);
}

__global__ void sizes(Table t, OcTreeDeviceView old, std::uint64_t* offsets) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= old.count) return;
    const auto code = old.codes[i];
    const auto k = old.levels[i];
    // The first leaf of a collapsing subtree emits the common ancestor.
    offsets[i] = t.survivor(code,k) ? 1+7ull*t.splits(code,k) : 0;
    if (!i) offsets[old.count] = 0;
}

__global__ void emit(Table t, OcTreeDeviceView old, const std::uint64_t* offsets,
                     unsigned n, MortonCode* codes, Level* levels, std::uint8_t* flags) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    unsigned lo = 0, hi = old.count;
    while (lo < hi) {
        const unsigned mid = lo+(hi-lo)/2;
        if (offsets[mid] <= i) lo = mid+1;
        else hi = mid;
    }
    const auto j = lo-1;
    auto code = old.codes[j];
    unsigned k = old.levels[j], rank = i-offsets[j];
    if (offsets[j+1]-offsets[j] == 1) k = t.survivor(code,k);
    else while (t.splits(code,k)) {
        for (unsigned c = 0; c < 8; ++c) {
            const auto child = childCode(t.grid,code,k,c);
            const auto size = 1+7*t.splits(child,k+1);
            if (rank < size) { code = child; break; }
            rank -= size;
        }
        ++k;
    }
    codes[i] = code;
    levels[i] = k;
    flags[i] = k == t.level && t.find(code,k) != t.capacity ? LeafSurface : LeafNone;
}
} // namespace

void AdaptiveLayout3D::update(OcTreeData& tree, surface::LbvhView bvh, Level level, unsigned layers) {
    updateImpl(tree,bvh,level,layers,nullptr);
}

void AdaptiveLayout3D::update(OcTreeData& tree,surface::LbvhView bvh,Level level,unsigned layers,
                              Refinement3D& requests) {
    update(tree,surface::TriangleView3D{bvh},level,layers,requests);
}

void AdaptiveLayout3D::update(OcTreeData& tree,surface::TriangleView3D wall,Level level,unsigned layers,
                              Refinement3D& requests) {
    requests.check(tree.deviceView(),level,wall);
    // A single key covers a whole old interval only up through its
    // first split. Larger jumps, wide CUT bands and hard leaf limits
    // use the transactional post-layout path.
    if (requests.needsSecondPass(layers)) {
        updateImpl(tree,wall.bvh,level,layers,nullptr);
        previous_=nullptr;
        requests.refine(tree,level,wall,layers,nullptr,true);
    } else {
        updateImpl(tree,wall.bvh,level,layers,&requests);
        requests.evaluate(tree.deviceView(),level,wall);
    }
}

void AdaptiveLayout3D::updateImpl(OcTreeData& tree,surface::LbvhView bvh,Level level,unsigned layers,
                                 Refinement3D* requests) {
    const auto old = tree.deviceView();
    previous_ = nullptr;
    if (!old.count || !level || level > old.grid.unitLevel || !bvh.triangleCount)
        throw std::invalid_argument("invalid moving interface or depth");
    unsigned cap = std::max<std::size_t>(keys_.size(),4096);
    unsigned pendingCapacity = std::max<std::size_t>(queue_.size()/2,1024);
    unsigned limit=old.grid.overset ? interfaces::workLimit(old.count,bvh.triangleCount) : 0;
    for (;;) {
        if (cap > (1u<<28)) throw std::length_error("adaptive interface exceeds sparse table capacity");
        keys_.resizeDiscard(cap);
        below_.resizeDiscard(cap);
        slots_.resizeDiscard(cap);
        queue_.resizeDiscard(2*pendingCapacity);
        depths_.resizeDiscard(2*pendingCapacity);
        counters_.resizeDiscard(pending+1);
        keys_.fillBytes(0);
        below_.fillBytes(0);
        counters_.fillBytes(0);
        const Table t{old.grid,cap,level,pendingCapacity,keys_.data(),below_.data(),slots_.data(),counters_.data(),
                      queue_.data(),depths_.data()};
        if (limit) {
            markInterfaceCells<<<blocks(32ull*bvh.triangleCount),threads>>>(t,bvh,limit);
            gpu::check(cudaGetLastError(),"mark moving interface cells");
            unsigned fallback;
            gpu::check(cudaMemcpy(&fallback,t.counts,sizeof(unsigned),cudaMemcpyDeviceToHost),
                       "check interface traversal budget");
            if (fallback) { limit=0; continue; }
        } else {
            discover<<<blocks(old.count),threads>>>(t,bvh,old);
            gpu::check(cudaGetLastError(),"discover moving CUT cells");
        }
        for (unsigned start=0; !limit; start=pendingCapacity-start) {
            unsigned n;
            gpu::check(cudaMemcpy(&n,t.counts+pending,sizeof(n),cudaMemcpyDeviceToHost),"read moving front");
            if (!n) break;
            if (n > pendingCapacity) {
                if (n > (1u<<28)) throw std::length_error("adaptive front too large");
                while (n > pendingCapacity) pendingCapacity *= 2;
                break;
            }
            gpu::check(cudaMemset(t.counts+pending,0,sizeof(n)),"reset moving front");
            descend<<<blocks(8ull*n),threads>>>(t,bvh,start,n);
            gpu::check(cudaGetLastError(),"descend newly intersected subtrees");
        }
        if (pendingCapacity != t.queueSize) continue;
        for (unsigned k = level; k > 1; --k) {
            // For wider bands use the static layer pass from the same
            // balanced starting layout. Layer propagation depends on it.
            propagate<<<std::min(1024u,blocks(cap)),threads>>>(t,k,layers > 2 ? 0 : layers);
            gpu::check(cudaGetLastError(),"propagate moving split requirements");
            if (requests) {
                const auto np=requests->points_.size(), nr=requests->regions_.size();
                if (np+nr) {
                    requestSplits<<<blocks(np+nr),threads>>>(t,k-1,requests->points_.data(),np,
                                                           requests->regions_.data(),nr);
                    gpu::check(cudaGetLastError(),"merge external split requests");
                }
            }
        }
        if (counters_.download()[overflow]) { cap *= 2; continue; }
        tree.offsets_.resizeDiscard(std::size_t(old.count)+1);
        auto* offsets = tree.offsets_.data();
        sizes<<<blocks(old.count),threads>>>(t,old,offsets);
        gpu::check(cudaGetLastError(),"count local octree changes");
        thrust::exclusive_scan(thrust::device,offsets,offsets+old.count+1,offsets);
        std::uint64_t total;
        gpu::check(cudaMemcpy(&total,offsets+old.count,sizeof(total),cudaMemcpyDeviceToHost),"adaptive leaf count");
        if (!total || total > UINT32_MAX) throw std::length_error("invalid adaptive leaf count");
        tree.nextCodes_.resizeDiscard(total);
        tree.nextLevels_.resizeDiscard(total);
        tree.nextFlags_.resizeDiscard(total);
        tree.state_.resizeDiscard(total);
        emit<<<blocks(total),threads>>>(t,old,offsets,total,tree.nextCodes_.data(),tree.nextLevels_.data(),
                                       tree.nextFlags_.data());
        gpu::check(cudaGetLastError(),"apply octree splits and merges");
        tree.codes_.swap(tree.nextCodes_);
        tree.levels_.swap(tree.nextLevels_);
        tree.flags_.swap(tree.nextFlags_);
        tree.zonesValid_ = false;
        tree.state_.fillBytes(0);
        const bool retained=preserveInput(tree);
        if (layers > 2) tree.refineLayerView(bvh,layers);
        else if (!retained) previous_ = offsets;
        return;
    }
}

} // namespace octree
