#include "AdaptiveMotion2D.hpp"
#include "MotionPose.cuh"
#include "VolumeMesh.hpp"
#include <cub/device/device_scan.cuh>
#include <numeric>
#include <cstring>

namespace mesh2d::motion {
namespace {
using quadtree::MortonCode;
using quadtree::DeviceView;
using gpu::DeviceArray;
constexpr unsigned none = UINT32_MAX;
constexpr unsigned threads = 128;
using Prefix = unsigned long long;
unsigned groups(std::size_t n) { return (n+threads-1)/threads; }

using Quad = DeviceQuad2D;
using Near = DeviceNear2D;
struct Node {
    Box bounds;
    unsigned end, index;
};
Box boundsOf(const Quad& q) {
    Box b{q.p[0],q.p[0]};
    for (auto p : q.p) {
        b.lo={std::min(b.lo.x,p.x),std::min(b.lo.y,p.y)};
        b.hi={std::max(b.hi.x,p.x),std::max(b.hi.y,p.y)};
    }
    return b;
}

// Preorder with escape indices. Only geometry in body coordinates is indexed.
void build(std::vector<Node>& nodes, const std::vector<Box>& boxes, unsigned* first, unsigned* last) {
    const unsigned index=nodes.size();
    auto b=boxes[*first];
    for (auto it=first+1;it!=last;++it) {
        auto s=boxes[*it];
        b.lo={std::min(s.lo.x,b.lo.x),std::min(s.lo.y,b.lo.y)};
        b.hi={std::max(s.hi.x,b.hi.x),std::max(s.hi.y,b.hi.y)};
    }
    nodes.push_back({b,0,last-first==1 ? *first : none});
    if (last-first>1) {
        auto mid=first+(last-first)/2;
        std::nth_element(first,mid,last,[&](unsigned i,unsigned j){
            return b.hi.x-b.lo.x>b.hi.y-b.lo.y ? boxes[i].lo.x<boxes[j].lo.x : boxes[i].lo.y<boxes[j].lo.y;
        });
        build(nodes,boxes,first,mid);
        build(nodes,boxes,mid,last);
    }
    nodes[index].end=nodes.size();
}

struct Span {
    double lo, hi;
    MortonCode key; // Morton anchor for Top receivers, local near-wall ordinal otherwise
    unsigned donor, next;
    bool reused;
};
struct Edge {
    MortonCode code;
    unsigned cell, side, head, cached;
    bool complete;
    Vec2 a,b;
};
struct History {
    Edge* edges;
    Span* spans;
    unsigned bgEdges;
};
struct Totals {
    unsigned used, cached, reused, errors;
    Prefix words;
};
enum Error : unsigned { InvalidQuad=1, Wall=2, Multiple=4, NoOwner=8, Gap=16, Inverse=32, Boundary=64, MissingHole=128 };

struct Work {
    DeviceView tree;
    const unsigned* neighbors;
    const std::uint8_t* zones;
    const Prefix* offsets;
    const Near* near;
    History current;
    unsigned background, capacity;
    Totals* totals;
    unsigned* hole;
    bool fixed;

    __device__ unsigned adjacent(unsigned i,unsigned side) const {
        constexpr unsigned direction[]={2,1,3,0};
        return neighbors[std::size_t(direction[side])*tree.count+i];
    }
    __device__ unsigned find(MortonCode key) const {
        unsigned lo=0,hi=tree.count;
        while (lo<hi) {
            unsigned mid=lo+(hi-lo)/2;
            if (tree.codes[mid]<key) lo=mid+1;
            else hi=mid;
        }
        return lo<tree.count && tree.codes[lo]==key && zones[lo]==mesh::CUT_ZONE ? lo : none;
    }
    __device__ Quad box(unsigned i) const {
        const auto b=quadtree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        return {{b.lo,{b.hi.x,b.lo.y},b.hi,{b.lo.x,b.hi.y}}};
    }

    // Linked storage allows a long receiver to span arbitrarily many donors.
    // Cached spans form an immutable tail during concurrent discovery.
    __device__ void append(Edge& edge, const Quad& q, unsigned donor, MortonCode key, bool reuse) const {
        if (edge.complete) return;
        if (!reuse) for (auto j=edge.cached;j!=none;j=current.spans[j].next)
            if (current.spans[j].donor==donor) return;
        double lo=0,hi=1;
        for (int k=0;k<4;++k) {
            const auto d=q[k+1]-q[k];
            const double x=cross(d,edge.a-q[k]), y=cross(d,edge.b-q[k]);
            if ((x<0 && y<0) || (reuse && x==0 && y==0)) return;
            if (x<0) lo=fmax(lo,x/(x-y));
            if (y<0) hi=fmin(hi,x/(x-y));
        }
        if (hi<=lo) return;
        const unsigned pos=atomicAdd(&totals->used,1u);
        if (pos<capacity) {
            const unsigned prev=reuse ? edge.head : atomicExch(&edge.head,pos);
            if (reuse) edge.head=pos;
            current.spans[pos]={lo,hi,key,donor,prev,reuse};
        }
    }
};

__global__ void poseCells(const Near* local, Near* world, unsigned n, DevicePose pose, Totals* totals) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Near item=local[i];
    auto& q=item.quad;
    for (int k=0;k<4;++k) q.p[k]=pose(q[k]);
    for (int k=0;k<4;++k)
        if (!(cross(q[k+1]-q[k],q[k+2]-q[k])>0)) atomicOr(&totals->errors,InvalidQuad);
    world[i]=item;
}

__global__ void countCells(Work w,Prefix* offsets) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w.tree.count) return;
    unsigned edges=0;
    if (w.zones[i]==mesh::CUT_ZONE) {
        // Periodic adjacency can conceal contact with the geometric domain end.
        if (quadtree::boundaryMask(w.tree.grid,w.tree.codes[i],w.tree.levels[i]))
            atomicOr(&w.totals->errors,Boundary);
        for (int side=0;side<4;++side) edges+=w.zones[w.adjacent(i,side)]==mesh::GEOM_ZONE;
    }
    offsets[i]=(Prefix(edges)<<32)|(w.fixed || w.zones[i]!=mesh::GEOM_ZONE);
}

__device__ bool lessSpan(const Span& a,const Span& b) {
    if (a.lo!=b.lo) return a.lo<b.lo;
    if (a.hi!=b.hi) return a.hi<b.hi;
    return a.donor<b.donor;
}

// Keep identical tie breaking and gap tolerances to the static CPU writer.
__device__ void order(Span* list, unsigned& head, double& end) {
    unsigned sorted=none;
    while (head!=none) {
        unsigned i=head;
        head=list[i].next;
        unsigned* dest=&sorted;
        while (*dest!=none && lessSpan(list[*dest],list[i])) dest=&list[*dest].next;
        list[i].next=*dest;
        *dest=i;
    }
    head=sorted;
    end=0;
    for (unsigned j=head;j!=none;j=list[j].next) {
        if (list[j].lo>end) break;
        end=fmax(end,list[j].hi);
    }
}

__device__ void seedEdge(Work w,History old,unsigned index,Edge edge) {
    const bool bg=index<w.current.bgEdges;
    if (old.edges) {
        unsigned match=old.bgEdges+index-w.current.bgEdges;
        if (bg) {
            unsigned lo=0,hi=old.bgEdges;
            while (lo<hi) {
                unsigned mid=lo+(hi-lo)/2;
                const auto& e=old.edges[mid];
                if (e.code<edge.code || (e.code==edge.code && e.side<edge.side)) lo=mid+1;
                else hi=mid;
            }
            match=lo;
            if (match==old.bgEdges || old.edges[match].code!=edge.code || old.edges[match].side!=edge.side)
                match=none;
        }
        if (match!=none) {
            for (auto j=old.edges[match].head;j!=none;j=old.spans[j].next) {
                const auto key=old.spans[j].key;
                if (bg) w.append(edge,w.near[key].quad,w.background+key,key,true);
                else {
                    unsigned leaf=w.find(key);
                    if (leaf!=none) w.append(edge,w.box(leaf),static_cast<unsigned>(w.offsets[leaf]),key,true);
                }
            }
            double end;
            order(w.current.spans,edge.head,end);
            edge.cached=edge.head;
            edge.complete=end==1;
            if (edge.complete) atomicAdd(&w.totals->cached,1u);
        }
    }
    w.current.edges[index]=edge;
}

__global__ void seed(Work w,History old,const unsigned* outer,unsigned topCount,unsigned* active) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<w.tree.count && w.zones[i]!=mesh::GEOM_ZONE) active[static_cast<unsigned>(w.offsets[i])]=i;
    if (i<topCount) {
        const auto cell=outer[i];
        const auto& q=w.near[cell].quad;
        seedEdge(w,old,w.current.bgEdges+i,{0,w.background+cell,1,none,none,false,q[1],q[2]});
    }
    if (i>=w.tree.count || w.zones[i]!=mesh::CUT_ZONE) return;
    unsigned index=w.offsets[i]>>32;
    const Quad q=w.box(i);
    for (unsigned e=0;e<4;++e) if (w.zones[w.adjacent(i,e)]==mesh::GEOM_ZONE)
        seedEdge(w,old,index++,{w.tree.codes[i],static_cast<unsigned>(w.offsets[i]),e,none,none,false,q[e],q[e+1]});
}

__global__ void discover(Work w,const Node* nodes,DevicePose pose,double tolerance,std::uint8_t* owners) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w.tree.count || w.zones[i]!=mesh::CUT_ZONE) return;

    const Quad bg=w.box(i);
    const Box bounds{bg[0],bg[2]};
    Box query{{INFINITY,INFINITY},{-INFINITY,-INFINITY}};
    for (int j=0;j<4;++j) {
        const auto d=bg[j]-pose.shift-pose.pivot;
        const auto p=pose.pivot+Vec2{pose.cosine*d.x+pose.sine*d.y,pose.cosine*d.y-pose.sine*d.x};
        query.lo={fmin(query.lo.x,p.x-tolerance),fmin(query.lo.y,p.y-tolerance)};
        query.hi={fmax(query.hi.x,p.x+tolerance),fmax(query.hi.y,p.y+tolerance)};
    }
    unsigned owner=0;
    for (unsigned j=0;j<nodes[0].end;) {
        const auto node=nodes[j];
        if (!overlaps(node.bounds,query)) { j=node.end; continue; }
        ++j;
        if (node.index==none) continue;
        const auto item=w.near[node.index];
        const Quad& q=item.quad;
        if (item.wall && segmentIntersectsBox({q[3],q[0]},bounds)) atomicOr(&w.totals->errors,Wall);
        if (item.outer!=none && segmentIntersectsBox({q[1],q[2]},bounds)) {
            if (owner && owner!=item.block) atomicOr(&w.totals->errors,Multiple);
            owner=item.block;
            auto& e=w.current.edges[w.current.bgEdges+item.outer];
            w.append(e,bg,static_cast<unsigned>(w.offsets[i]),w.tree.codes[i],false);
        }
        for (unsigned k=w.offsets[i]>>32;k<(w.offsets[i+1]>>32);++k)
            w.append(w.current.edges[k],q,w.background+node.index,node.index,false);
    }
    if (!owner) atomicOr(&w.totals->errors,NoOwner);
    owners[i]=owner;
}

__global__ void finalize(Work w, unsigned n, Prefix* counts) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto& e=w.current.edges[i];
    auto* list=w.current.spans;
    double end;
    if (!e.complete) order(list,e.head,end);
    unsigned* link=&e.head;
    unsigned size=0;
    double start=0;
    while (*link!=none) {
        auto& s=list[*link];
        if (s.hi<=start) { *link=s.next; continue; }
        if (s.lo>start+1e-10) break;
        s.lo=start;
        start=s.hi;
        if (i<w.current.bgEdges) atomicExch(w.hole+w.near[s.key].block-1,1u);
        if (s.reused) atomicAdd(&w.totals->reused,1u);
        ++size;
        link=&s.next;
    }
    *link=none;
    if (start<1-1e-10) atomicOr(&w.totals->errors,Gap);
    // Two header words, then donor ID and three doubles per segment.
    // An exact terminal 1.0 is implicit; retain all other endpoint bits.
    // High word indexes device links. Low word indexes optional export.
    counts[i]=(Prefix(size)<<32)|(2+7ull*size-(start==1 ? 2 : 0));
}


__device__ Vec2 inverse(const Quad& q,Vec2 target,Totals* totals) {
    const auto a=q[1]-q[0], b=q[3]-q[0], c=(q[2]-q[3])-a;
    double u=.5,v=.5;
    for (int step=0;step<24;++step) {
        const auto r=a*u+b*v+c*(u*v)-(target-q[0]);
        if (length(r)<=1e-12*fmax(length(a),length(b))) {
            if (!(u>=-1e-9 && u<=1+1e-9 && v>=-1e-9 && v<=1+1e-9)) break;
            return {fmin(1.,fmax(0.,u)),fmin(1.,fmax(0.,v))};
        }
        const auto du=a+c*v,dv=b+c*u;
        const double det=cross(du,dv);
        if (!(det>0)) break;
        u-=cross(r,dv)/det;
        v-=cross(du,r)/det;
    }
    atomicOr(&totals->errors,Inverse);
    return {};
}

__device__ void putDouble(unsigned* data,Prefix& out,double x) {
    data[out++]=__double2loint(x);
    data[out++]=__double2hiint(x);
}

__global__ void makeLinks(Work w,unsigned n,const Prefix* offsets,DeviceTransfer2D* links,unsigned blocks) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<blocks && !w.hole[i]) atomicOr(&w.totals->errors,MissingHole);
    if (i>=n) return;
    if (i==0) w.totals->words=offsets[n];
    const auto& e=w.current.edges[i];
    unsigned out=offsets[i]>>32;
    for (unsigned j=e.head;j!=none;j=w.current.spans[j].next) {
        const auto& span=w.current.spans[j];
        const auto q=i<w.current.bgEdges ? w.near[span.key].quad : w.box(w.find(span.key));
        const auto target=e.a+(e.b-e.a)*(.5*(span.lo+span.hi));
        const auto uv=inverse(q,target,w.totals);
        const auto block=w.near[i<w.current.bgEdges ? span.key : e.cell-w.background].block;
        links[out++]={e.cell,e.side,span.donor,block,span.lo,span.hi,uv.x,uv.y};
    }
}

// Pack the tight host wire format only on explicit download.
__global__ void pack(unsigned n,const Prefix* offsets,const DeviceTransfer2D* links,unsigned* data) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Prefix out=static_cast<unsigned>(offsets[i]);
    const auto words=static_cast<unsigned>(offsets[i+1]-offsets[i]);
    const unsigned first=offsets[i]>>32, last=offsets[i+1]>>32;
    data[out++]=links[first].receiver;
    data[out++]=(words<<2)|links[first].edge;
    for (unsigned j=first;j<last;++j) {
        const auto& l=links[j];
        data[out++]=l.donor;
        putDouble(data,out,l.u);
        putDouble(data,out,l.v);
        if (j+1!=last || l.end!=1) putDouble(data,out,l.end);
    }
}

template<class T> void ensure(DeviceArray<T>& buffer,std::size_t n) {
    if (buffer.size()<n) buffer.resizeDiscard(n+n/4);
}
template<class T> void scan(DeviceArray<std::uint8_t>& scratch,T* data,unsigned n) {
    gpu::check(cudaMemset(data+n,0,sizeof(T)),"clear prefix tail");
    std::size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,data,data,n+1ull),"query prefix storage");
    ensure(scratch,bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch.data(),bytes,data,data,n+1ull),"scan receiver indices");
}
template<class T> T read(const T* src) {
    T value;
    gpu::check(cudaMemcpy(&value,src,sizeof(T),cudaMemcpyDeviceToHost),"read OverSet totals");
    return value;
}
template<class T> void download(std::vector<T>& out,const T* src,unsigned n) {
    out.resize(n);
    gpu::check(cudaMemcpy(out.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost),"download OverSet results");
}
void checkErrors(unsigned error) {
    if (error&InvalidQuad) throw std::invalid_argument("Inverted or nonconvex near-wall quad; check ring correspondence");
    if (error&Boundary) throw std::invalid_argument("Top needs clearance from domain boundary");
    if (error&Wall) throw std::invalid_argument("Wall and Top share a leaf; increase --level");
    if (error&Multiple) throw std::invalid_argument("Top blocks share a leaf; increase --level");
    if (error&NoOwner) throw std::runtime_error("Top cell has no block owner");
    if (error&MissingHole) throw std::invalid_argument("Unresolved OverSet block; increase --level");
    if (error&Gap) throw std::runtime_error("Uncovered 2D receiver edge; check Top clearance and level");
    if (error&Inverse) throw std::runtime_error("Failed 2D donor inverse mapping");
}
}

struct Donors {
    DeviceArray<Near> local, world;
    DeviceArray<Node> nodes;
    DeviceArray<Prefix> offsets;
    DeviceArray<unsigned> outer, payload, active, hole;
    DeviceArray<DeviceTransfer2D> links;
    unsigned words=0;
    DeviceArray<Prefix> counts;
    DeviceArray<Edge> edges, previousEdges;
    DeviceArray<Span> spans, previousSpans;
    DeviceArray<Totals> totals{1};
    DeviceArray<std::uint8_t> scratch, owners;
    std::vector<unsigned> hostPayload;
    std::vector<std::uint8_t> hostOwners;
    unsigned previousCount=0;
    double scale=1;

    explicit Donors(const OversetInput& input) : hole(input.blocks.size()) {
        std::vector<Near> quads;
        std::vector<unsigned> top;
        std::vector<Box> boxes;
        unsigned block=0, base=0;
        for (const auto& b : input.blocks) {
            ++block;
            const auto& rings=b.loops;
            const auto n=rings.front().size();
            if (quads.size()+rings.size()*n>=UINT32_MAX/2) throw std::length_error("Too many near-wall cells");
            for (unsigned j=1;j<rings.size();++j) for (unsigned k=0;k<n;++k) {
                const auto next=(k+1)%n;
                Quad q{{rings[j-1][k],rings[j][k],rings[j][next],rings[j-1][next]}};
                const bool last=j+1==rings.size();
                const unsigned count=n, cell=quads.size();
                const unsigned a=base+(j-1)*n+k, bnext=base+(j-1)*n+next;
                quads.push_back({q,block,last ? static_cast<unsigned>(top.size()) : none,j==1,j,
                                 {a,a+count,bnext+count,bnext},
                                 {k ? cell-1 : cell+count-1,last ? none : cell+count,
                                  next ? cell+1 : cell+1-count,j==1 ? none : cell-count}});
                if (last) top.push_back(quads.size()-1);
                boxes.push_back(boundsOf(q));
                for (auto p:q.p) scale=std::max({scale,std::abs(p.x),std::abs(p.y)});
            }
            base+=rings.size()*n;
        }
        std::vector<unsigned> order(quads.size());
        std::iota(order.begin(),order.end(),0u);
        std::vector<Node> host;
        build(host,boxes,order.data(),order.data()+order.size());
        nodes.upload(host);
        local.upload(quads);
        world.resizeDiscard(quads.size());
        outer.upload(top);
    }

    void update(DeviceMesh2D& frame,const Pose2D& pose,bool fixed=false);
    void exportLinks(OversetMesh& result,unsigned n,bool multi);
};

void Donors::update(DeviceMesh2D& frame,const Pose2D& pose,bool fixed) {
    const auto view=frame.leaves;
    const auto neighbors=frame.neighbors;
    const auto zones=frame.zones;
    const auto n=view.count;
    ensure(offsets,n+1ull);
    ensure(owners,n);
    owners.fillBytes(0);
    hole.fillBytes(0);
    ensure(active,n);
    totals.fillBytes(0);
    Work w{view,neighbors,zones,offsets.data(),world.data(),{},0,0,totals.data(),hole.data(),fixed};
    DevicePose rotation(pose);
    poseCells<<<groups(local.size()),threads>>>(local.data(),world.data(),local.size(),rotation,totals.data());
    countCells<<<groups(n),threads>>>(w,offsets.data());
    scan(scratch,offsets.data(),n);
    const auto sum=read(offsets.data()+n);
    w.background=static_cast<unsigned>(sum);
    const auto holes=sum>>32;
    if (!holes) throw std::invalid_argument("No resolved Top hole; increase --level");
    if (holes+outer.size()>=UINT32_MAX || w.background+local.size()>=UINT32_MAX)
        throw std::length_error("Too many 2D receiver indices");
    const unsigned num=holes+outer.size();
    ensure(edges,num);
    ensure(counts,num+1ull);
    ensure(spans,4ull*num);
    const History old{previousEdges.data(),previousSpans.data(),previousCount};
    const double tolerance=64*std::numeric_limits<double>::epsilon()*
        (scale+length(pose.pivot)+length(pose.translation));
    for (;;) {
        if (spans.size()>=UINT32_MAX) throw std::length_error("Too many 2D donor spans");
        w.current={edges.data(),spans.data(),static_cast<unsigned>(holes)};
        w.capacity=spans.size();
        seed<<<groups(std::max<std::size_t>(n,outer.size())),threads>>>(w,old,outer.data(),outer.size(),active.data());
        discover<<<groups(n),threads>>>(w,nodes.data(),rotation,tolerance,owners.data());
        gpu::check(cudaGetLastError(),"search moving donors");
        const auto status=read(totals.data());
        checkErrors(status.errors);
        if (status.used>=(1u<<30)/7-1) throw std::length_error("Too many packed 2D donor spans");
        if (status.used<=w.capacity) break;
        // Retry without touching the previous valid cache.
        ensure(spans,status.used);
        totals.fillBytes(0);
    }
    finalize<<<groups(num),threads>>>(w,num,counts.data());
    scan(scratch,counts.data(),num);
    ensure(links,w.capacity);
    makeLinks<<<groups(num),threads>>>(w,num,counts.data(),links.data(),hole.size());
    gpu::check(cudaGetLastError(),"build device donor links");
    const auto status=read(totals.data());
    checkErrors(status.errors);
    frame.reusedLinks=status.reused;
    frame.cachedEdges=status.cached;
    frame.searchedEdges=num-status.cached;
    previousCount=holes;
    previousEdges.swap(edges);
    previousSpans.swap(spans);
    words=static_cast<unsigned>(status.words);
    frame.backgroundCount=w.background;
    frame.nearCount=world.size();
    frame.linkCount=status.words>>32;
    frame.links=links.data();
    frame.nearCells=world.data();
    frame.activeLeaves=fixed ? nullptr : active.data();
    frame.offsets=fixed ? nullptr : offsets.data();
    frame.owners=owners.data();
}

void Donors::exportLinks(OversetMesh& result,unsigned n,bool multi) {
    const unsigned num=previousCount+outer.size();
    ensure(payload,words);
    pack<<<groups(num),threads>>>(num,counts.data(),links.data(),payload.data());
    gpu::check(cudaGetLastError(),"pack moving donors");
    if (multi) download(hostOwners,owners.data(),n);
    download(hostPayload,payload.data(),words);
    result.links.reserve(words/7);
    std::size_t pos=0;
    auto getDouble=[&] {
        const std::uint64_t bits=hostPayload[pos] | (std::uint64_t(hostPayload[pos+1])<<32);
        double value;
        std::memcpy(&value,&bits,sizeof(value));
        pos+=2;
        return value;
    };
    for (unsigned i=0;i<num;++i) {
        const auto receiver=hostPayload[pos++];
        const auto header=hostPayload[pos++];
        const auto words=header>>2;
        const auto size=words/7;
        double start=0;
        for (unsigned k=0;k<size;++k) {
            const auto donor=hostPayload[pos++];
            const double u=getDouble(), v=getDouble();
            const double end=k+1==size && words%7==0 ? 1. : getDouble();
            result.links.push_back({receiver,header&3,donor,start,end,
                                    {(1-u)*(1-v),u*(1-v),u*v,(1-u)*v}});
            start=end;
        }
    }
}
} // namespace mesh2d::motion

namespace mesh2d {
static void appendNear(Mesh& m,const std::vector<Geometry>& posed) {
    unsigned block=0;
    for (const auto& b:posed) {
        ++block;
        const unsigned n=b.loops.front().size();
        if (m.points.size()+n*b.loops.size()>=UINT32_MAX) throw std::length_error("Too many 2D points");
        const unsigned base=m.points.size();
        for (const auto& ring:b.loops) m.points.insert(m.points.end(),ring.begin(),ring.end());
        for (unsigned j=1;j<b.loops.size();++j) for (unsigned i=0;i<n;++i) {
            const unsigned a=base+(j-1)*n+i, next=base+(j-1)*n+(i+1)%n;
            m.quads.push_back({a,a+n,next+n,next});
            m.blockId.push_back(block);
        }
    }
    m.oversetState.resize(m.quads.size(),3);
    m.zones.resize(m.quads.size(),mesh::FLUID_ZONE);
    m.levels.resize(m.quads.size(),0);
    m.boundaryMask.resize(m.quads.size(),0);
}

void FixedMotion2D::connectDevice(const Pose2D& pose, DeviceMesh2D& view) {
    if (!donors_) donors_=std::make_shared<motion::Donors>(*blocks_);
    donors_->update(view,pose,true);
}

void FixedMotion2D::downloadOverset() {
    const unsigned n=layout_.codes.size();
    const bool multi=blocks_->blocks.size()>1;
    frame_.links.clear();
    donors_->exportLinks(frame_,n,multi);
    auto& m=frame_.mesh;
    m.points.resize(fixedPoints_);
    m.quads.resize(n);
    m.blockId.resize(n);
    m.oversetState.resize(n);
    for (unsigned i=0;i<n;++i) {
        const auto zone=layout_.zones[i];
        m.oversetState[i]=zone==mesh::GEOM_ZONE ? 0 : zone==mesh::CUT_ZONE ? 2 : 1;
        m.blockId[i]=zone==mesh::CUT_ZONE ? (multi ? donors_->hostOwners[i] : 1) : 0;
    }
    appendNear(m,posed_->blocks);
}

void AdaptiveMotion2D::reconnect(const Pose2D& pose, DeviceMesh2D& view) {
    if (!donors_) donors_=std::make_shared<motion::Donors>(*blocks_);
    donors_->update(view,pose);
}

OversetMesh AdaptiveMotion2D::downloadOverset() {
    auto& cache=*donors_;
    OversetMesh result;
    const bool multi=blocks_->blocks.size()>1;
    cache.exportLinks(result,layout_.codes.size(),multi);
    // Materialize the existing compact host API only after GPU validation.
    quadtree::HostData active;
    std::vector<std::uint8_t> owners,states;
    for (unsigned i=0;i<layout_.codes.size();++i) {
        if (layout_.zones[i]==mesh::GEOM_ZONE) continue;
        active.codes.push_back(layout_.codes[i]);
        active.levels.push_back(layout_.levels[i]);
        active.zones.push_back(mesh::FLUID_ZONE);
        const bool top=layout_.flags[i];
        states.push_back(top ? 2 : 1);
        owners.push_back(top ? (multi ? cache.hostOwners[i] : 1) : 0);
    }
    auto& m=result.mesh;
    m=materialize(active);
    m.oversetState=std::move(states);
    m.blockId=std::move(owners);
    auto posed=blocks_->blocks;
    for (auto& b:posed) transform(b,pose_);
    appendNear(m,posed);
    return result;
}
}
