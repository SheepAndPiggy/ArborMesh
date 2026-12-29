#include "BackgroundQuality.hpp"
#include "OctreeNeighbors.cuh"
#include "QuadTreeData.hpp"

#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/execution_policy.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace mesh {
namespace {
using U64=std::uint64_t;
template<class View> constexpr int dimensions=std::is_same_v<View,quadtree::DeviceView> ? 2 : 3;

enum Error : unsigned { Level, Morton, Alignment, Outside, Overlap, Edge };
struct Geometry {
    U64 volume=0,error=UINT64_MAX;
    double shortest=INFINITY,longest=0,aspect=0;
    unsigned worst=UINT32_MAX;
    std::uint16_t coarse=UINT16_MAX,fine=0;
};
static_assert(sizeof(Geometry)==48); // reduction results cross the device/host boundary

struct Combine {
    __host__ __device__ Geometry operator()(Geometry a,Geometry b) const {
        a.volume+=b.volume;
        if (b.error<a.error) a.error=b.error;
        if (b.shortest<a.shortest) a.shortest=b.shortest;
        if (b.longest>a.longest) a.longest=b.longest;
        if (b.aspect>a.aspect || (b.aspect==a.aspect && b.worst<a.worst)) {
            a.aspect=b.aspect;
            a.worst=b.worst;
        }
        if (b.coarse<a.coarse) a.coarse=b.coarse;
        if (b.fine>a.fine) a.fine=b.fine;
        return a;
    }
};

template<class View> struct Inspect {
    View t;
    __device__ Geometry operator()(unsigned i) const {
        constexpr auto dim=dimensions<View>;
        const auto code=t.codes[i];
        const unsigned k=t.levels[i];
        const U64 tag=U64(i)<<8;
        if (!k || k>t.grid.unitLevel) return {0,tag|Level};
        if (code>>(dim==2 ? 62 : 63)) return {0,tag|Morton};
        const unsigned h=cellUnits(t.grid,k);
        const U64 volume=U64(1)<<(dim*(t.grid.unitLevel-k));
        if (code&(volume-1)) return {0,tag|Alignment};
        if (i+1<t.count && t.codes[i+1]<=code+(volume-1)) return {0,tag|Overlap};
        unsigned u[dim];
        if constexpr (dim==2) quadtree::decode(code,u[0],u[1]);
        else morton::decode(code,u[0],u[1],u[2]);
        Geometry g;
        for (int d=0;d<dim;++d) {
            if (u[d]+h>t.grid.unitCount[d]) return {0,tag|Outside};
            double w;
            if constexpr (dim==2) w=t.grid.coordinate(d,u[d]+h)-t.grid.coordinate(d,u[d]);
            else w=octree::worldCoordinate(t.grid,d,u[d]+h)-octree::worldCoordinate(t.grid,d,u[d]);
            if (!(w>0 && isfinite(w))) return {0,tag|Edge};
            g.shortest=fmin(g.shortest,w);
            g.longest=fmax(g.longest,w);
        }
        g.aspect=g.longest/g.shortest;
        if (!isfinite(g.aspect)) return {0,tag|Edge};
        g.worst=i;
        g.coarse=g.fine=k;
        g.volume=volume;
        return g;
    }
};

struct Balance {
    U64 subfaces=0;
    U64 bad=UINT64_MAX;
};
struct Merge {
    __host__ __device__ Balance operator()(Balance a,Balance b) const {
        return {a.subfaces+b.subfaces,a.bad<b.bad ? a.bad : b.bad};
    }
};

template<class View> struct Compare {
    View t;
    __device__ Balance operator()(unsigned i) const {
        constexpr auto dim=dimensions<View>;
        const unsigned k=t.levels[i];
        if (k==1) return {};
        unsigned u[dim];
        if constexpr (dim==2) quadtree::decode(t.codes[i],u[0],u[1]);
        else morton::decode(t.codes[i],u[0],u[1],u[2]);
        const auto h=cellUnits(t.grid,k);
        Balance r;
        // Only the outward face of each sibling pair can meet a coarser
        // leaf. Each fine subface therefore contributes exactly once.
        for (int d=0;d<dim;++d) {
            const bool high=(u[d]&h)!=0;
            unsigned j;
            bool found;
            if constexpr (dim==2) {
                const int side=high ? 1 : -1;
                found=quadtree::neighbor(t,u[0],u[1],h,d ? 0:side,d ? side:0,j);
            } else found=octree::faceNeighbor(t.grid,t.codes,t.count,u,h,d,high,j);
            if (found && t.levels[j]<k) {
                ++r.subfaces;
                if (t.levels[j]+1u<k) r.bad=i;
            }
        }
        return r;
    }
};

template<class View>
BackgroundQuality audit(View t,cudaStream_t stream) {
    constexpr auto dim=dimensions<View>;
    constexpr unsigned bits=dim==2 ? 31 : morton::kBitsPerAxis;
    if (!t.count || !t.codes || !t.levels) throw std::invalid_argument("missing background leaves");
    const auto& g=t.grid;
    if (!g.unitLevel || g.unitLevel>bits+1 || unsigned(g.periodic)>=(1u<<dim))
        throw std::invalid_argument("invalid background lattice depth or periodic axes");
    U64 total=1;
    for (int d=0;d<dim;++d) {
        const auto width=U64(g.rootCount[d])<<(g.unitLevel-1);
        if (!width || width>(1ull<<bits) || width!=g.unitCount[d])
            throw std::invalid_argument("invalid background lattice extent");
        total*=width;
    }
    const auto first=thrust::counting_iterator<unsigned>(0);
    const auto policy=thrust::cuda::par.on(stream);
    const auto geom=thrust::transform_reduce(policy,first,first+t.count,Inspect<View>{t},Geometry{},Combine{});
    if (geom.error!=UINT64_MAX) {
        constexpr const char* why[]={"level","Morton key","alignment","extent","overlap or order","edge length or aspect"};
        throw std::invalid_argument("invalid background "+std::string(why[geom.error&255])+
                                    " at leaf "+std::to_string(geom.error>>8));
    }
    // Aligned, disjoint Morton ranges inside the domain now cover exactly
    // the domain iff their integer volumes sum to the lattice volume.
    if (geom.volume!=total) throw std::invalid_argument("incomplete background coverage");
    const auto balance=thrust::transform_reduce(policy,first,first+t.count,Compare<View>{t},Balance{},Merge{});
    if (balance.bad!=UINT64_MAX)
        throw std::invalid_argument("background 2:1 violation at leaf "+std::to_string(balance.bad));
    return {t.count,geom.coarse,geom.fine,geom.shortest,geom.longest,geom.aspect,geom.worst,balance.subfaces};
}
} // namespace

BackgroundQuality checkBackground(quadtree::DeviceView t,cudaStream_t stream) {return audit(t,stream);}
BackgroundQuality checkBackground(octree::OcTreeDeviceView t,cudaStream_t stream) {return audit(t,stream);}
} // namespace mesh
