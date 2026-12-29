#include "FlowField2D.hpp"
#include <cmath>
#include <stdexcept>

namespace mesh2d {
namespace {
using namespace quadtree;
constexpr unsigned none=UINT32_MAX;
constexpr unsigned threads=128;
unsigned groups(std::size_t n) { return (n+threads-1)/threads; }

template<class T>
void reserve(gpu::DeviceArray<T>& buffer,std::size_t n) {
    if (n>buffer.size()) buffer.resizeDiscard(n+n/4);
}

struct Old {
    GridGeometry grid;
    const MortonCode* codes;
    const Level* levels;
    const unsigned *neighbors, *active, *count;
    const flow_detail::BoundaryCell* strip;
    const Box* bounds;
    const DeviceNear2D* near;
    const double* values;
    unsigned n, bg, nw;

    __device__ unsigned locate(MortonCode key) const {
        unsigned lo=0,hi=n;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            if (codes[mid]<=key) lo=mid+1;
            else hi=mid;
        }
        return lo-1;
    }
    __device__ unsigned neighbor(unsigned i,unsigned d) const {
        return neighbors[std::size_t(d)*n+i];
    }
    __device__ double get(unsigned k,unsigned cell) const {
        return values[std::size_t(k)*(bg+nw)+cell];
    }
    __device__ Vec2 center(unsigned i) const {
        const auto b=cellBox(grid,codes[i],levels[i]);
        return (b.lo+b.hi)*.5;
    }
};

// Centroid of a convex quadrilateral (its four-corner mean is generally
// not the centroid). Use the two signed triangle areas as weights.
__device__ Vec2 centroid(DeviceQuad2D q) {
    const auto b=q[1]-q[0], c=q[2]-q[0], d=q[3]-q[0];
    const auto a1=cross(b,c), a2=cross(c,d);
    return q[0]+((b+c)*a1+(c+d)*a2)*(1./(3*(a1+a2)));
}

__global__ void initializeValues(DeviceMesh2D mesh,DeviceFlow2D flow,const double* ambient) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=flow.cells) return;
    const bool active=flowActive(mesh,i);
    for (unsigned k=0;k<flow.components;++k) flow(k,i)=active ? ambient[k] : 0.;
}

// Preserve only what the next remap needs; never retain a borrowed frame.
__global__ void snapshot(DeviceMesh2D mesh,unsigned* active,flow_detail::BoundaryCell* strip,unsigned* count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=mesh.leaves.count) return;
    active[i]=mesh.zones[i]==mesh::GEOM_ZONE ? none : mesh.cellId(i);
    if (mesh.zones[i]==mesh::CUT_ZONE) {
        const auto tree=mesh.leaves;
        const Box b=cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        const auto size=b.hi-b.lo;
        strip[atomicAdd(count,1u)]={(b.lo+b.hi)*.5,64*dot(size,size),i};
    }
}

// Consecutive O-grid cells follow a ring. Bound groups of 32 to reject
// distant pieces of the old layer before loading their quad coordinates.
__global__ void boundLayer(DeviceMesh2D mesh,Box* bounds) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    double x0=INFINITY,y0=INFINITY,x1=-INFINITY,y1=-INFINITY;
    if (i<mesh.nearCount) {
        const auto& q=mesh.nearCells[i].quad;
        for (unsigned c=0;c<4;++c) {
            x0=fmin(x0,q[c].x); y0=fmin(y0,q[c].y);
            x1=fmax(x1,q[c].x); y1=fmax(y1,q[c].y);
        }
    }
    for (int d=16;d;d/=2) {
        x0=fmin(x0,__shfl_down_sync(0xffffffffu,x0,d));
        y0=fmin(y0,__shfl_down_sync(0xffffffffu,y0,d));
        x1=fmax(x1,__shfl_down_sync(0xffffffffu,x1,d));
        y1=fmax(y1,__shfl_down_sync(0xffffffffu,y1,d));
    }
    if (i<mesh.nearCount && i%32==0) bounds[i/32]={{x0,y0},{x1,y1}};
}

struct Donor {
    unsigned index;  // full leaf or near-wall ordinal
    unsigned source;
};

// A newly uncovered area belonged to a hole in the preceding frame.
// Query that frame's near-wall cells first, never the new, uninitialized field.
__device__ Donor exposed(const Old& old,Vec2 p) {
    const unsigned lane=threadIdx.x%32;
    constexpr unsigned full=0xffffffffu;
    for (unsigned group=0;group<(old.nw+31)/32;++group) {
        if (!contains(old.bounds[group],p)) continue;
        const unsigned j=group*32+lane;
        bool hit=j<old.nw;
        if (hit) {
            const auto& q=old.near[j].quad;
            for (int e=0;e<4;++e)
                hit &= cross(q[e+1]-q[e],p-q[e])>=0;
        }
        const unsigned mask=__ballot_sync(full,hit);
        if (mask) return {group*32+__ffs(mask)-1,ExposedFromNear};
    }
    // Local extrapolation from the nearest previous CUT/Top. For large
    // jumps do not extrapolate across the entire body.
    double best=INFINITY;
    unsigned chosen=none;
    for (unsigned t=lane;t<*old.count;t+=32) {
        const auto& source=old.strip[t];
        const auto j=source.leaf;
        const auto d=p-source.center;
        const double r=dot(d,d);
        if (r<=source.radius2 && (r<best || (r==best && j<chosen))) {
            best=r;
            chosen=j;
        }
    }
    for (int step=16;step;step/=2) {
        const auto other=__shfl_down_sync(full,best,step);
        const auto id=__shfl_down_sync(full,chosen,step);
        if (other<best || (other==best && id<chosen)) { best=other; chosen=id; }
    }
    chosen=__shfl_sync(full,chosen,0);
    return {chosen,chosen==none ? ExposedFromAmbient : ExposedFromBackground};
}

struct Slope {
    double xx=0,xy=0,yy=0,bx=0,by=0;
    double mean,low,high;
    __device__ explicit Slope(double value) : mean(value),low(value),high(value) {}
    __device__ void add(Vec2 d,double value) {
        const double norm=dot(d,d);
        if (!(norm>0)) return;
        const double w=1./norm;
        xx+=d.x*d.x*w;
        xy+=d.x*d.y*w;
        yy+=d.y*d.y*w;
        bx+=d.x*(value-mean)*w;
        by+=d.y*(value-mean)*w;
        low=fmin(low,value);
        high=fmax(high,value);
    }
    __device__ Vec2 gradient() const {
        const double det=xx*yy-xy*xy;
        if (!(det>1e-12*(xx+yy)*(xx+yy))) return {};
        return {(yy*bx-xy*by)/det,(xx*by-xy*bx)/det};
    }
};

__device__ double reconstruct(const Old& old,Donor donor,Vec2 p,unsigned k,
                              Reconstruction mode,const double* ambient) {
    if (donor.index==none) return ambient[k];
    const bool near=donor.source==ExposedFromNear;
    const auto i=donor.index;
    const double mean=old.get(k,near ? old.bg+i : old.active[i]);
    if (mode==Reconstruction::Constant) return mean;
    Slope slope(mean);
    Vec2 center;
    if (near) {
        center=centroid(old.near[i].quad);
        for (int e=0;e<4;++e) {
            const unsigned j=old.near[i].adjacent[e];
            if (j!=none) slope.add(centroid(old.near[j].quad)-center,old.get(k,old.bg+j));
        }
    } else {
        center=old.center(i);
        for (unsigned d=0;d<4;++d) {
            unsigned j=old.neighbor(i,d);
            const double shift=edgeShift(old.grid,old.codes[i],old.levels[i],d);
            const int parts=old.levels[j]>old.levels[i] ? 2 : 1;
            for (int part=0;part<parts;++part) {
                if (part) j=old.neighbor(j,d<2 ? 3 : 1);
                if ((j!=i || shift!=0) && old.active[j]!=none) {
                    auto delta=old.center(j)-center;
                    (d<2 ? delta.x : delta.y)+=shift;
                    slope.add(delta,old.get(k,old.active[j]));
                }
            }
        }
    }
    auto grad=slope.gradient();
    if (mode==Reconstruction::LimitedLinear && donor.source==Prolonged) {
        // One common slope factor for the whole parent. Clamping each
        // child independently would change the parent's integral.
        const auto box=cellBox(old.grid,old.codes[i],old.levels[i]);
        const auto h=box.hi-box.lo;
        const double amplitude=.5*(fabs(grad.x)*h.x+fabs(grad.y)*h.y);
        if (amplitude>0)
            grad=grad*fmin(1.,fmin(mean-slope.low,slope.high-mean)/amplitude);
    }
    const double value=mean+dot(grad,p-center);
    if (mode==Reconstruction::LimitedLinear && donor.source!=Prolonged)
        return fmin(slope.high,fmax(slope.low,value));
    return value;
}

// In a fixed root lattice two intersecting leaves are nested. The finer
// leaf is the exact integration region, including multi-level jumps.
__global__ void remap(Old old,DeviceMesh2D mesh,DeviceFlow2D dst,const double* ambient,
                      Reconstruction mode,RemapLeaf* changes,double* exchange,
                      unsigned* fresh,unsigned* count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<old.nw) {
        // Rigid near-wall cells follow their material ordinal, even when
        // background compaction changes their output offset.
        for (unsigned k=0;k<dst.components;++k)
            dst(k,mesh.backgroundCount+i)=old.get(k,old.bg+i);
    }
    if (i>=dst.leaves) return;
    const auto tree=mesh.leaves;
    const auto code=tree.codes[i];
    const auto level=tree.levels[i];
    const unsigned cell=mesh.cellId(i);
    const bool live=mesh.zones[i]!=mesh::GEOM_ZONE;
    unsigned j=mesh.previous ? mesh.previous[i] : none;
    if (j>=old.n || old.codes[j]!=code || old.levels[j]!=level) j=old.locate(code);
    if (old.levels[j]==level && live==(old.active[j]!=none)) {
        if (cell!=none) for (unsigned k=0;k<dst.components;++k)
            dst(k,cell)=live ? old.get(k,old.active[j]) : 0.;
        changes[i]={0.,0.,live ? Kept : 0u};
        return;
    }
    const auto end=lastDescendant(tree.grid,code,level);
    const auto box=cellBox(tree.grid,code,level);
    const auto center=(box.lo+box.hi)*.5;
    const double area=ldexp(tree.grid.rootSize.x*tree.grid.rootSize.y,2-2*int(level));
    RemapLeaf change{};
    if (cell!=none) for (unsigned k=0;k<dst.components;++k) dst(k,cell)=0;
    for (;j<old.n && old.codes[j]<=end;++j) {
        const int diff=int(old.levels[j])-int(level);
        const double fraction=diff>0 ? ldexp(1.,-2*diff) : 1.;
        const bool was=old.active[j]!=none;
        if (!was) {
            if (live) change.exposedFraction+=fraction;
            continue;
        }
        const Donor donor{j,diff<0 ? Prolonged : Restricted};
        if (!live) change.coveredFraction+=fraction;
        if (live) change.sources|=donor.source;
        for (unsigned k=0;k<dst.components;++k) {
            const double q=diff>=0 ? old.get(k,old.active[j])
                : reconstruct(old,donor,center,k,mode,ambient);
            if (live) dst(k,cell)+=fraction*q;
            else exchange[std::size_t(k)*dst.leaves+i]-=area*fraction*q;
        }
    }
    if (change.exposedFraction>0) fresh[atomicAdd(count,1u)]=i;
    changes[i]=change;
}

// One warp per receiver. Only lane zero writes its partial integral and
// ledger. The queue length stays on the device even for a stationary frame.
__global__ void initializeFresh(Old old,DeviceMesh2D mesh,DeviceFlow2D dst,const double* ambient,
                                Reconstruction mode,RemapLeaf* changes,double* exchange,
                                const unsigned* fresh,const unsigned* count) {
    const auto tree=mesh.leaves;
    for (unsigned t=(blockIdx.x*blockDim.x+threadIdx.x)/32;t<*count;t+=gridDim.x*blockDim.x/32) {
        const auto i=fresh[t];
        const auto cell=mesh.cellId(i);
        const auto code=tree.codes[i];
        const auto level=tree.levels[i];
        const auto end=lastDescendant(tree.grid,code,level);
        const auto box=cellBox(tree.grid,code,level);
        const double area=ldexp(tree.grid.rootSize.x*tree.grid.rootSize.y,2-2*int(level));
        for (unsigned j=old.locate(code);j<old.n && old.codes[j]<=end;++j) {
            if (old.active[j]!=none) continue;
            const int diff=int(old.levels[j])-int(level);
            const double fraction=diff>0 ? ldexp(1.,-2*diff) : 1.;
            const Vec2 p=diff>0 ? old.center(j) : (box.lo+box.hi)*.5;
            const Donor donor=exposed(old,p);
            if (threadIdx.x%32) continue;
            changes[i].sources|=donor.source;
            for (unsigned k=0;k<dst.components;++k) {
                const double q=reconstruct(old,donor,p,k,mode,ambient);
                dst(k,cell)+=fraction*q;
                exchange[std::size_t(k)*dst.leaves+i]+=area*fraction*q;
            }
        }
    }
}

template<class T>
void preserve(gpu::DeviceArray<T>& buf,const T* src,std::size_t n) {
    if (!n) return;
    reserve(buf,n);
    gpu::check(cudaMemcpyAsync(buf.data(),src,n*sizeof(T),cudaMemcpyDeviceToDevice),"snapshot motion mesh");
}

bool sameGrid(GridGeometry a,GridGeometry b) {
    return a.periodic==b.periodic && a.period(0)==b.period(0) && a.period(1)==b.period(1) &&
           a.origin.x==b.origin.x && a.origin.y==b.origin.y &&
           a.rootSize.x==b.rootSize.x && a.rootSize.y==b.rootSize.y &&
           a.unitLevel==b.unitLevel && a.unitCount[0]==b.unitCount[0] && a.unitCount[1]==b.unitCount[1];
}

void validate(DeviceMesh2D mesh) {
    if (!mesh.leaves.count || !mesh.leaves.codes || !mesh.leaves.levels || !mesh.zones ||
        !mesh.neighbors || !mesh.backgroundCount || (mesh.nearCount && !mesh.nearCells))
        throw std::invalid_argument("FlowField2D requires a valid device frame");
}
}

FlowField2D::FlowField2D(const std::vector<double>& ambient,Reconstruction mode) : mode_(mode) {
    if (ambient.empty() || ambient.size()>UINT32_MAX)
        throw std::invalid_argument("Expected at least one conserved component");
    for (double q:ambient) if (!std::isfinite(q)) throw std::invalid_argument("Nonfinite ambient state");
    ambient_.upload(ambient);
}

void FlowField2D::remember(DeviceMesh2D frame) {
    const auto n=frame.leaves.count;
    preserve(codes_,frame.leaves.codes,n);
    preserve(levels_,frame.leaves.levels,n);
    preserve(neighbors_,frame.neighbors,4ull*n);
    preserve(near_,frame.nearCells,frame.nearCount);
    if (frame.nearCount) {
        reserve(nearBounds_,(frame.nearCount+31)/32);
        boundLayer<<<groups(frame.nearCount),threads>>>(frame,nearBounds_.data());
        gpu::check(cudaGetLastError(),"index previous near-wall layer");
    }
    reserve(active_,n);
    reserve(interface_,n);
    count_.resizeDiscard(2);
    count_.fillBytes(0);
    snapshot<<<groups(n),threads>>>(frame,active_.data(),interface_.data(),count_.data());
    gpu::check(cudaGetLastError(),"cache previous active cells");
    leaves_=n;
    background_=frame.backgroundCount;
    nearCount_=frame.nearCount;
    grid_=frame.leaves.grid;
    compact_=frame.offsets!=nullptr;
}

DeviceFlow2D FlowField2D::initialize(DeviceMesh2D frame) {
    validate(frame);
    reserve(current_,ambient_.size()*frame.cellCount());
    reserve(changes_,frame.leaves.count);
    reserve(exchange_,ambient_.size()*frame.leaves.count);
    changes_.fillBytes(0);
    exchange_.fillBytes(0);
    remember(frame);
    initializeValues<<<groups(frame.cellCount()),threads>>>(frame,view(),ambient_.data());
    gpu::check(cudaGetLastError(),"initialize flow averages");
    return view();
}

DeviceFlow2D FlowField2D::view() {
    if (!leaves_) throw std::logic_error("Initialize flow before reading it");
    return {current_.data(),changes_.data(),exchange_.data(),static_cast<unsigned>(ambient_.size()),
            background_+nearCount_,leaves_};
}

DeviceFlow2D FlowField2D::transfer(DeviceMesh2D mesh) {
    validate(mesh);
    if (!leaves_) throw std::logic_error("Initialize flow before transferring it");
    if (!sameGrid(grid_,mesh.leaves.grid) || mesh.nearCount!=nearCount_ || compact_!=(mesh.offsets!=nullptr))
        throw std::invalid_argument("Incompatible flow topology; reinitialize the field");
    reserve(next_,ambient_.size()*mesh.cellCount());
    reserve(changes_,mesh.leaves.count);
    reserve(exchange_,ambient_.size()*mesh.leaves.count);
    exchange_.fillBytes(0);
    const Old old{grid_,codes_.data(),levels_.data(),neighbors_.data(),active_.data(),
                  count_.data(),interface_.data(),nearBounds_.data(),near_.data(),current_.data(),
                  leaves_,background_,nearCount_};
    const DeviceFlow2D dst{next_.data(),changes_.data(),exchange_.data(),static_cast<unsigned>(ambient_.size()),
                           mesh.cellCount(),mesh.leaves.count};
    reserve(fresh_,mesh.leaves.count);
    remap<<<groups(std::max(mesh.leaves.count,mesh.nearCount)),threads>>>(
        old,mesh,dst,ambient_.data(),mode_,changes_.data(),exchange_.data(),fresh_.data(),count_.data()+1);
    gpu::check(cudaGetLastError(),"remap shared area");
    initializeFresh<<<std::min(512u,groups(mesh.leaves.count)*4),threads>>>(
        old,mesh,dst,ambient_.data(),mode_,changes_.data(),exchange_.data(),fresh_.data(),count_.data()+1);
    gpu::check(cudaGetLastError(),"transfer flow averages");
    remember(mesh);
    current_.swap(next_);
    return view();
}

std::vector<double> FlowField2D::download() {
    const auto v=view();
    std::vector<double> result(std::size_t(v.components)*v.cells);
    gpu::check(cudaMemcpy(result.data(),v.values,result.size()*sizeof(double),cudaMemcpyDeviceToHost),
               "download flow averages");
    return result;
}
} // namespace mesh2d
