#pragma once
#include "../3D/PartitionOps.hpp"

namespace octree::partition {

// Each pair of neighboring roots has a common ordering on the shared
// plane. The local rows of the published table still use (leaf,direction).
class RankFaces {
public:
    using Packets=std::vector<std::vector<std::uint8_t>>;
    using Link=std::array<std::uint64_t,2>;

    RankFaces(const GridGeometry& grid,std::span<const Range> ranges,unsigned rank,const Border& input);
    Packets describe() const;
    // Match the other side's sequence, then send the starts of our own
    // rows. Links contain unique component pairs and seeds (self-links).
    Packets match(const Packets& descriptions);
    const std::vector<Link>& links() const {return links_;}
    Stitch finish(const Packets& starts,std::span<const Link> graph);

private:
    struct Strip {
        MortonCode positive; // root presenting the positive normal
        unsigned peer,direction;
        std::vector<unsigned> visits;
        unsigned incoming=0;
    };
    struct Visit {unsigned leaf,first=0,count=0;};
    GridGeometry grid_;
    unsigned rank_,ranks_;
    const Border& local_;
    std::vector<Strip> strips_;
    std::vector<Visit> visits_;
    std::vector<Link> links_;
    std::vector<std::uint64_t> labels_;
    Stitch result_;
};

} // namespace octree::partition
