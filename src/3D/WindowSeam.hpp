#pragma once
#include "PartitionOps.hpp"
#include "WindowIbm3D.hpp"

namespace octree::partition {

using WindowRows=std::vector<std::array<std::vector<WindowFace3D>,2>>;

// A fixed exterior is labeled from its real seeds, with the window
// removed. Reopen only the paths certified by its actual uncut faces.
struct WindowSeam {
    std::vector<Range> outside;
    std::vector<Border> frozen;
    WindowRows rows;
    std::vector<unsigned> current,pending; // open, initially unseeded exterior components
    // Only in temporary refinement snapshots. This flag never enters
    // the published tree, interface or ghost arrays.
    static constexpr std::uint8_t splitting=1u<<7;
    std::vector<Range> waveRanges; // before any post-refinement migration
    std::vector<std::vector<Border>> waves;
    std::vector<unsigned> waveEnds; // cumulative sizes for bounded device checks
    void indexWaves(std::size_t bytes);
    void verifyWave(const GridGeometry& grid,std::span<const Range> inside,
                    std::span<const Border> active,unsigned wave,bool final) const;
    void connect(const GridGeometry& grid,std::span<const Range> inside,
                 std::span<const Border> edge,std::span<Border> ranks);
    void resolve(std::span<const Border> ranks,std::span<const Stitch> result);
};

// One frozen exterior boundary in Morton order. The active forest can
// be repartitioned between frames. Only the current owner checks a probe.
struct WaveGuard {
    const HaloLeaf3D* frozen;
    unsigned count;

    OCTREE_HD bool permits(OcTreeDeviceView t,Range rank,const std::uint8_t* split,
                           MortonCode key,Level depth,bool cut,bool edge,bool inner) const {
        if (key==UINT64_MAX) return true;
        Level other;
        bool marked,barrier;
        if (inner) {
            if (rank.region.contains(key)) return true;
            unsigned lo=0,hi=count;
            while (lo<hi) {
                const auto mid=lo+(hi-lo)/2;
                if (frozen[mid].code<=key) lo=mid+1;
                else hi=mid;
            }
            if (!lo) return false;
            const auto y=frozen[lo-1];
            if (key>lastDescendant(t.grid,y.code,y.level)) return false;
            other=y.level;
            marked=y.flags&WindowSeam::splitting;
            barrier=y.flags&LeafSurface;
        } else {
            if (!rank.owns(key)) return true;
            const auto j=locate(t,rank,key);
            if (j>=t.count || key>lastDescendant(t.grid,t.codes[j],t.levels[j])) return false;
            other=t.levels[j];
            marked=split[j];
            barrier=t.flags[j]&LeafSurface;
        }
        return other>=depth || marked || ((edge || other+1>=depth) && (!cut || barrier));
    }

    OCTREE_HD bool check(OcTreeDeviceView t,Range rank,const std::uint8_t* split,
                         MortonCode code,Level level,bool cut,bool inner) const {
        if (level==kBaseLevel) return true;
        unsigned u[3];
        morton::decode(code,u[0],u[1],u[2]);
        const auto h=cellUnits(t.grid,level),mask=unitsPerRoot(t.grid)-1;
        bool crosses[3];
        for (unsigned a=0;a<3;++a) crosses[a]=!((u[a]+(u[a]&h))&mask);
        for (unsigned a=0;a<3;++a) {
            if (crosses[a] && !permits(t,rank,split,probe(t.grid,u,h,2*a+unsigned((u[a]&h)!=0)),
                                      level,cut,false,inner)) return false;
            if (cut && (crosses[a] || crosses[(a+1)%3]) &&
                !permits(t,rank,split,edgeProbe(t.grid,u,h,a),level,true,true,inner)) return false;
        }
        return true;
    }
};

} // namespace octree::partition
