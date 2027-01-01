#pragma once
#include "Partition3D.hpp"
#include <array>
#include <functional>

namespace octree {class MultiGpuIbm3D;}
namespace octree::partition {

struct WindowBlock {
    RootWindow3D roots;
    MortonCode lo,hi;
    surface::BoxD interior{}; // strict physical bounds after the sizing margin
    WindowBlock(const GridGeometry& grid,RootWindow3D box);
};
inline bool separated(const RootWindow3D& a,const RootWindow3D& b) {
    for (int d=0;d<3;++d)
        if (a.end[d]<b.begin[d] || b.end[d]<a.begin[d]) return true;
    return false;
}

// Morton order interleaves the window and its complement. Test each
// coordinate without decoding or moving the origin of the lattice. The
// first box stays inline. Additional boxes belong to the fixed window set.
struct Region {
    MortonCode lo=0,hi=UINT64_MAX;
    bool exterior=false;
    unsigned count=0;
    const WindowBlock* extra=nullptr;
    MortonCode holeLo=0,holeHi=UINT64_MAX;
    OCTREE_HD static bool covers(MortonCode key,MortonCode lo,MortonCode hi) {
        bool inside=true;
        for (int d=0;d<3;++d) {
            const auto mask=0x1249249249249249ull<<d;
            inside &= (lo&mask)<=(key&mask) && (key&mask)<=(hi&mask);
        }
        return inside;
    }
    OCTREE_HD bool contains(MortonCode key) const {
        if (hi==UINT64_MAX) return true;
        if (holeHi!=UINT64_MAX && covers(key,holeLo,holeHi)) return false;
        bool inside=covers(key,lo,hi);
        for (unsigned i=0;!inside && i<count;++i) inside=covers(key,extra[i].lo,extra[i].hi);
        return inside!=exterior;
    }
};

struct Range {
    MortonCode first,last;
    Region region{};
    OCTREE_HD bool owns(MortonCode key) const {
        return first<=key && key<=last && region.contains(key);
    }
};

struct Roots {
    std::vector<MortonCode> codes;
    std::vector<unsigned> first;
    std::vector<Range> ranges;
    std::vector<std::vector<unsigned>> peers;
    Region region{};
};
Roots divide(const GridGeometry& grid,unsigned ranks,const RootWindow3D* window=nullptr,bool exterior=false);
// Blocks must outlive the resulting ranges and their copies.
Roots divide(const GridGeometry& grid,unsigned ranks,std::span<const WindowBlock> blocks,bool exterior,
             const WindowBlock* hole=nullptr);
unsigned owner(std::span<const Range> ranges,MortonCode key);
// Half-open ranks within the sorted full-domain root sequence.
std::vector<MortonCode> rootInterval(const GridGeometry& grid,unsigned begin,unsigned end);

struct WindowInvalidated {};
struct WindowSeam;
struct Subdomain {
    std::span<const WindowBlock> windows{};
    bool exterior=false;
    // Innermost or outermost one-root shell, including edges and corners.
    std::vector<std::vector<HaloLeaf3D>> shell;
    // Device pointers into the retained exterior, one per physical rank.
    std::vector<const double4*> limits{};
    WindowSeam* seam=nullptr;
    std::vector<std::vector<unsigned>> rootCounts{};
    MultiGpuIbm3D* initial=nullptr; // transfers the exterior communication buffers on first publication
    const WindowBlock* hole=nullptr; // inner cutout of a retained window
};
void selectShell(const GridGeometry& grid,const Roots& plan,Subdomain& part);

struct Changes {
    surface::BoxD before,after;
};
Changes changedBounds(const mesh::Geometry& old,const mesh::Geometry& next,bool all,
                      std::vector<unsigned>* moved=nullptr);
// Count only on MPI ranks. No dense mask is needed to retain a complete rank.
unsigned countChangedRoots(const Roots& plan,const GridGeometry& grid,Changes bounds);
// Closed old/new bounds of changed triangles. For nonlocal sizing, pass
// the field's full support radius to expand both complete surface bounds.
std::vector<std::uint8_t> changedRoots(const Roots& plan,const GridGeometry& grid,
    const mesh::Geometry& old,const mesh::Geometry& next,double support,
    std::vector<unsigned>* moved=nullptr,unsigned* tested=nullptr);

struct Slice {unsigned source,first,count;};
struct Migration {
    unsigned before=0,after=0;
    std::uint64_t moved=0;
    std::vector<std::vector<Slice>> incoming;
};
Migration rebalance(Roots& plan,const GridGeometry& grid,std::span<const unsigned> rootLeaves);
Migration balanceCuts(std::vector<unsigned>& cuts,std::span<const unsigned> weights);

// Probe a point on the other side of a face. A whole root belongs to one
// rank, so all quadrants across a face have the same destination.
OCTREE_HD MortonCode probe(const GridGeometry& grid,const unsigned u[3],unsigned h,
                          unsigned dir,unsigned q=0) {
    const int a=dir/2;
    unsigned p[]={u[0],u[1],u[2]};
    p[a]=dir&1 ? p[a]+h : p[a]-1;
    if (!grid.wrapIndex(p[a],grid.unitCount[a],a)) return UINT64_MAX;
    if (q&1) p[a==0 ? 1:0]+=h/2;
    if (q&2) p[a==2 ? 1:2]+=h/2;
    return morton::encode(p[0],p[1],p[2]);
}

// Only probes outside the dyadic parent can force a coarser leaf to split.
// CUTs also constrain the three corresponding edges, including wrapped edges.
OCTREE_HD MortonCode edgeProbe(const GridGeometry& g,const unsigned u[3],unsigned h,int a) {
    const int b=(a+1)%3;
    unsigned p[]={u[0],u[1],u[2]};
    p[a]=u[a]&h ? u[a]+h : u[a]-1;
    p[b]=u[b]&h ? u[b]+h : u[b]-1;
    if (!g.wrapIndex(p[a],g.unitCount[a],a) || !g.wrapIndex(p[b],g.unitCount[b],b)) return UINT64_MAX;
    return morton::encode(p[0],p[1],p[2]);
}

OCTREE_HD bool matches(Range range,MortonCode p,bool outside) {
    return p!=UINT64_MAX && ((range.first<=p && p<=range.last)!=outside) && range.region.contains(p);
}
OCTREE_HD bool exportLeaf(OcTreeDeviceView t,Range range,unsigned i,bool outside=false) {
    unsigned u[3];
    morton::decode(t.codes[i],u[0],u[1],u[2]);
    const auto h=cellUnits(t.grid,t.levels[i]), mask=unitsPerRoot(t.grid)-1;
    for (int a=0;a<3;++a) {
        if (!(u[a]&mask) && matches(range,probe(t.grid,u,h,2*a),outside)) return true;
        if (!((u[a]+h)&mask) && matches(range,probe(t.grid,u,h,2*a+1),outside)) return true;
    }
    if (t.flags[i]&LeafSurface)
        for (int a=0;a<3;++a) if (matches(range,edgeProbe(t.grid,u,h,a),outside)) return true;
    return false;
}

OCTREE_HD unsigned locate(OcTreeDeviceView t,Range local,MortonCode p) {
    if (!local.owns(p)) return UINT32_MAX;
    unsigned lo=0,hi=t.count;
    while (lo<hi) {
        unsigned mid=lo+(hi-lo)/2;
        if (t.codes[mid]<=p) lo=mid+1;
        else hi=mid;
    }
    return lo-1;
}

OCTREE_HD void request(OcTreeDeviceView t,Range local,MortonCode p,Level level,
                       bool cut,bool edge,unsigned* bits) {
    const auto j=locate(t,local,p);
    if (j==UINT32_MAX || t.levels[j]>=level) return;
    if ((!edge && t.levels[j]+1<level) || (cut && !(t.flags[j]&LeafSurface))) {
#ifdef __CUDA_ARCH__
        atomicOr(&bits[j/32],1u<<(j%32));
#else
        bits[j/32] |= 1u<<(j%32);
#endif
    }
}

OCTREE_HD void mark(OcTreeDeviceView t,Range local,MortonCode code,Level level,
                    std::uint8_t flags,unsigned* bits) {
    if (level==kBaseLevel) return;
    unsigned u[3];
    morton::decode(code,u[0],u[1],u[2]);
    const auto h=cellUnits(t.grid,level);
    const bool cut=flags&LeafSurface;
    for (int a=0;a<3;++a) {
        auto key=probe(t.grid,u,h,2*a+unsigned((u[a]&h)!=0));
        request(t,local,key,level,cut,false,bits);
        if (cut) request(t,local,edgeProbe(t.grid,u,h,a),level,true,true,bits);
    }
}

// Host reconciliation stores only interface leaves, local component IDs on
// that interface, and seed labels. Interior leaves stay on their devices.
struct GroupMember {unsigned local,group;};
struct Border {
    std::vector<HaloLeaf3D> leaves;
    std::vector<unsigned> labels,seeds;
    std::vector<GroupMember> through; // local labels joined through a frozen exterior component
    bool isolated=false; // no neighboring rank in this region, established from whole roots
};
struct Stitch {
    std::vector<InterfaceFace3D> faces;
    std::vector<HaloLeaf3D> ghosts;
    std::vector<unsigned> fluidLabels;
    std::vector<GroupMember> groups,ghostGroups; // exterior labels and ghost slots by component
};
using ForRanks=std::function<void(std::function<void(unsigned)>)>;
std::vector<Stitch> stitch(const GridGeometry& grid,std::span<const Range> ranges,
                           std::span<Border> border,const ForRanks& run={},
                           std::span<Border> exterior={});

} // namespace octree::partition
