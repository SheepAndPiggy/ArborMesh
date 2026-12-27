#include "LocalPartition.cuh"
#include "OctreeNeighbors.cuh"
#include "Rigid.cuh"
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <cmath>

namespace octree {
namespace {
using surface::BoxD;
constexpr unsigned maxBricks = 16;
struct Brick {
    unsigned lo[3],hi[3]; // half-open in lattice units
};
struct Windows {
    Brick data[maxBricks];
    unsigned count = 0;
};

bool touch(const Brick& a, const Brick& b) {
    for (int k=0; k<3; ++k)
        if (a.hi[k]<b.lo[k] || b.hi[k]<a.lo[k]) return false;
    return true;
}

bool windows(std::span<const BoxD> bounds, const MotionGrid3D& cfg, const GridGeometry& grid,
             std::span<const Pose3D> poses, Windows& boxes) {
    if (bounds.size()>maxBricks) return false;
    const auto step = cellUnits(grid,cfg.level);
    const double seed[3] = {cfg.seed.x,cfg.seed.y,cfg.seed.z};
    const double low[3] = {cfg.envelope.min.x,cfg.envelope.min.y,cfg.envelope.min.z};
    const double high[3] = {cfg.envelope.max.x,cfg.envelope.max.y,cfg.envelope.max.z};
    unsigned touchedLow=0,touchedHigh=0;
    for (unsigned b=0;b<bounds.size();++b) {
        const auto transform = rigid::rotation(poses[poses.size()==1 ? 0 : b]);
        const auto& r=bounds[b];
        BoxD box;
        for (unsigned c=0;c<8;++c) {
            const auto p=transform({c&1?r.hi[0]:r.lo[0], c&2?r.hi[1]:r.lo[1], c&4?r.hi[2]:r.lo[2]});
            const double xyz[3]={p.x,p.y,p.z};
            for (int k=0;k<3;++k) {
                box.lo[k]=c ? std::min(box.lo[k],xyz[k]) : xyz[k];
                box.hi[k]=c ? std::max(box.hi[k],xyz[k]) : xyz[k];
            }
        }
        Brick w;
        for (int k=0;k<3;++k) {
            // Include both sides of a closed surface on a grid plane.
            double start = std::floor(unitCoordinate(grid,k,std::max(low[k],box.lo[k]))/step)-1;
            double end = std::floor(unitCoordinate(grid,k,std::min(high[k],box.hi[k]))/step)+2;
            if (grid.isPeriodic(k)) {
                // The cut plane on a periodic axis can be placed in the
                // uncovered strip at its opposite end. All wrapped edges
                // then lead to the single exterior node, including in a
                // dense patch. If both ends are occupied this proof fails.
                const double size=grid.unitCount[k]/step;
                if (start<=0) {touchedLow|=1u<<k; start=0.;}
                if (end>=size) {touchedHigh|=1u<<k; end=size;}
                if ((touchedLow&touchedHigh) || !(end>start)) return false;
            } else if (!(start>0 && end>start && end*step<grid.unitCount[k])) return false;
            w.lo[k]=unsigned(start)*step;
            w.hi[k]=unsigned(end)*step;
        }
        // The complement of disjoint, strictly interior boxes in a 3D
        // domain is face-connected. Merge even edge and corner touches.
        for (unsigned j=0;j<boxes.count;) {
            if (!touch(w,boxes.data[j])) { ++j; continue; }
            for (int k=0;k<3;++k) {
                w.lo[k]=std::min(w.lo[k],boxes.data[j].lo[k]);
                w.hi[k]=std::max(w.hi[k],boxes.data[j].hi[k]);
            }
            boxes.data[j]=boxes.data[--boxes.count];
            j=0;
        }
        boxes.data[boxes.count++]=w;
    }
    for (unsigned j=0;j<boxes.count;++j) {
        bool inside=true;
        for (int k=0;k<3;++k) {
            const double u=unitCoordinate(grid,k,wrapCoordinate(grid,k,seed[k]));
            inside &= u>=boxes.data[j].lo[k] && u<=boxes.data[j].hi[k];
        }
        if (inside) return false;
    }
    return true;
}

constexpr unsigned threads=256;
unsigned groups(std::size_t n) { return (n+threads-1)/threads; }

__global__ void fullFaces(OcTreeDeviceView tree, unsigned* cache) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    unsigned u[3];
    morton::decode(tree.codes[i], u[0], u[1], u[2]);
    const auto h = cellUnits(tree.grid, tree.levels[i]);
    for (int f = 0; f < 6; ++f) {
        unsigned j = i;
        faceNeighbor(tree.grid, tree.codes, tree.count, u, h, f/2, f%2, j);
        cache[std::size_t(f)*tree.count+i] = j;
    }
}

__global__ void densePatch(OcTreeDeviceView tree, Brick box, unsigned step, unsigned brick,
                           unsigned first, unsigned count, unsigned* leaves, unsigned* edges,
                           unsigned* strides, unsigned* invalid) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    unsigned u[3], rank=i, mask=brick<<6, stride=1;
    for (int a=0;a<3;++a) {
        const unsigned width=(box.hi[a]-box.lo[a])/step;
        if (!i) strides[3*brick+a]=stride;
        stride*=width;
        const auto pos=rank%width;
        rank/=width;
        if (!pos) mask|=1u<<(2*a);
        if (pos+1==width) mask|=2u<<(2*a);
        u[a]=box.lo[a]+pos*step;
    }
    const auto code=morton::encode(u[0],u[1],u[2]);
    const unsigned j=findLeaf(tree.codes,tree.count,code);
    if (tree.codes[j]!=code || cellUnits(tree.grid,tree.levels[j])!=step) atomicExch(invalid,1u);
    leaves[first+i]=j;
    edges[first+i]=mask;
}

struct Inside {
    OcTreeDeviceView tree;
    Windows boxes;
    unsigned* invalid;
    __device__ bool operator()(unsigned i) const {
        unsigned u[3];
        morton::decode(tree.codes[i],u[0],u[1],u[2]);
        const auto h=cellUnits(tree.grid,tree.levels[i]);
        for (unsigned b=0;b<boxes.count;++b) {
            const auto& w=boxes.data[b];
            if (u[0]>=w.lo[0] && u[1]>=w.lo[1] && u[2]>=w.lo[2] &&
                u[0]+h<=w.hi[0] && u[1]+h<=w.hi[1] && u[2]+h<=w.hi[2]) return true;
        }
        if (tree.flags[i]&LeafSurface) atomicExch(invalid,1u);
        return false;
    }
};

__global__ void invert(unsigned count, const unsigned* leaves, unsigned* reverse) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i && i<count) reverse[leaves[i]]=i;
}

__global__ void sparseEdges(OcTreeDeviceView tree, unsigned count, const unsigned* leaves,
                            const unsigned* reverse, unsigned* edges) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!i || i>=count) return;
    const unsigned leaf=leaves[i];
    unsigned u[3];
    morton::decode(tree.codes[leaf],u[0],u[1],u[2]);
    const auto h=cellUnits(tree.grid,tree.levels[leaf]);
    for (unsigned f=0;f<6;++f) {
        unsigned j;
        // The finer side visits all coarse/fine adjacencies. If an
        // interior coarse leaf borders four finer leaves, containment
        // in its rectangular window is identical for all four.
        edges[std::size_t(f)*count+i]=faceNeighbor(tree.grid,tree.codes,tree.count,u,h,f/2,f%2,j)
            ? reverse[j] : 0;
    }
}
} // namespace

void LocalPartition::addBody(const mesh::Geometry& geometry, const mesh::Geometry* top) {
    BoxD box;
    bool first=true;
    for (auto* g : {&geometry,top}) if (g) for (auto p:g->positions) {
        double v[]={p.x,p.y,p.z};
        for (int a=0;a<3;++a) {
            box.lo[a]=first?v[a]:std::min(box.lo[a],v[a]);
            box.hi[a]=first?v[a]:std::max(box.hi[a],v[a]);
        }
        first=false;
    }
    if (first) throw std::invalid_argument("missing moving geometry");
    bounds_.push_back(box);
}

LocalGraph LocalPartition::build(OcTreeData& tree, const MotionGrid3D& cfg,
                                 std::span<const Pose3D> poses, bool fixed,
                                 std::span<const surface::BoxD> current) {
    graph={};
    const auto t=tree.deviceView();
    Windows boxes{};
    if (current.empty()) current=bounds_;
    if (current.size()!=bounds_.size()) throw std::invalid_argument("motion bounds count mismatch");
    if (!windows(current,cfg,t.grid,poses,boxes)) return graph;
    invalid_.resizeDiscard(1);
    invalid_.fillBytes(0);
    unsigned n=1;
    if (fixed) {
        const unsigned h=cellUnits(t.grid,cfg.level);
        unsigned sizes[maxBricks];
        for (unsigned j=0;j<boxes.count;++j) {
            const auto& b=boxes.data[j];
            std::size_t cells=1;
            for (int a=0;a<3;++a) {
                const auto width=(b.hi[a]-b.lo[a])/h;
                if (cells>(t.count-n)/width) return graph;
                cells*=width;
            }
            sizes[j]=cells;
            n+=cells;
        }
        leaves_.resizeDiscard(n);
        edges_.resizeDiscard(n);
        strides_.resizeDiscard(3*boxes.count);
        unsigned first=1;
        for (unsigned j=0;j<boxes.count;++j) {
            densePatch<<<groups(sizes[j]),threads>>>(t,boxes.data[j],h,j,first,sizes[j],leaves_.data(),
                                                     edges_.data(),strides_.data(),invalid_.data());
            gpu::check(cudaGetLastError(),"index uniform motion patch");
            first+=sizes[j];
        }
    } else {
        // The refinement front and component labels are idle between
        // adaptation and partitioning. Reuse them for the two index maps.
        tree.front_.resizeDiscard(std::size_t(t.count)+1);
        const auto first=thrust::counting_iterator<unsigned>(0);
        auto* out=tree.front_.data()+1;
        const auto end=thrust::copy_if(thrust::device,first,first+t.count,out,Inside{t,boxes,invalid_.data()});
        n+=end-out;
        if (n<=1 || n>=t.count) return graph;
        edges_.resizeDiscard(6ull*n);
        tree.labels_.resizeDiscard(t.count);
        tree.labels_.fillBytes(0);
        invert<<<groups(n),threads>>>(n,tree.front_.data(),tree.labels_.data());
        sparseEdges<<<groups(n),threads>>>(t,n,tree.front_.data(),tree.labels_.data(),edges_.data());
        gpu::check(cudaGetLastError(),"index adaptive motion patch");
    }
    if (!invalid_.download()[0])
        graph={n,fixed ? leaves_.data() : tree.front_.data(),edges_.data(),fixed?strides_.data():nullptr,
               boxes.count==bounds_.size()};
    return graph;
}

const unsigned* LocalPartition::label(OcTreeData& tree, const std::uint8_t* barriers) const {
    return tree.labelGraph(barriers,nullptr,&graph);
}

void LocalPartition::indexFaces(OcTreeDeviceView tree, gpu::DeviceArray<unsigned>& neighbors) {
    neighbors.resizeDiscard(6ull*tree.count);
    fullFaces<<<groups(tree.count),threads>>>(tree,neighbors.data());
    gpu::check(cudaGetLastError(),"index requested motion faces");
}

void LocalPartition::finishSetup(OcTreeData& tree) {
    // The fixed topology never splits again.
    tree.nextCodes_.reset();
    tree.nextLevels_.reset();
    tree.nextFlags_.reset();
    tree.nextState_.reset();
    tree.offsets_.reset();
    tree.front_.reset();
    tree.split_.reset();
    tree.keep_.reset();
    tree.state_.reset();
}
} // namespace octree
