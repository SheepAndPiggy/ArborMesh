#include "../src/3D/PartitionOps.hpp"
#include <algorithm>
#include <bit>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace octree;
using namespace octree::partition;
void check(bool good,const char* why) {if (!good) throw std::runtime_error(why);}

std::uint64_t exhaustive(std::span<const unsigned> w,unsigned ranks) {
    if (ranks==1) return std::accumulate(w.begin(),w.end(),std::uint64_t{0});
    std::uint64_t best=UINT64_MAX,first=0;
    for (unsigned i=0;i<=w.size()-ranks;++i) {
        first+=w[i];
        best=std::min(best,std::max(first,exhaustive(w.subspan(i+1),ranks-1)));
    }
    return best;
}

GridGeometry lattice(unsigned roots) {
    GridGeometry g;
    g.periodic=PeriodicAxes::X;
    g.unitLevel=9;
    g.rootCount[0]=roots;
    for (unsigned i=0;i<3;++i) g.unitCount[i]=unitsPerRoot(g)*g.rootCount[i];
    return g;
}

void checkIntervals() {
    // Independent enumerate-and-sort reference, including skinny lattices,
    // partial octants, cuts through complete octants and high Morton bits.
    for (unsigned x=1;x<=11;++x) for (unsigned y=1;y<=8;++y) for (unsigned z=1;z<=6;++z) {
        GridGeometry g;
        g.rootCount[0]=x; g.rootCount[1]=y; g.rootCount[2]=z;
        for (unsigned level:{1u,8u,22u-std::bit_width(std::max({x,y,z})-1)}) {
            g.unitLevel=level;
            const auto h=unitsPerRoot(g);
            std::vector<MortonCode> expected;
            for (unsigned k=0;k<z;++k) for (unsigned j=0;j<y;++j) for (unsigned i=0;i<x;++i)
                expected.push_back(morton::encode(i*h,j*h,k*h));
            std::sort(expected.begin(),expected.end());
            check(rootInterval(g,0,x*y*z)==expected,"full Morton interval");
            for (unsigned first=0;first<expected.size();) {
                const auto last=std::min(x*y*z,first+1+(first*13+x*y)%29);
                const auto local=rootInterval(g,first,last);
                check(local.size()==last-first && std::equal(local.begin(),local.end(),expected.begin()+first),
                      "clipped Morton interval");
                first=last;
            }
        }
    }
    GridGeometry big;
    big.rootCount[0]=65535;
    big.rootCount[1]=65537;
    big.unitLevel=5;
    const auto tail=rootInterval(big,UINT32_MAX-3,UINT32_MAX);
    const auto h=unitsPerRoot(big);
    for (unsigned i=0;i<3;++i)
        check(tail.at(i)==morton::encode((65532+i)*h,65536*h,0),"last 32-bit root interval");
    bool rejected=false;
    try {rootInterval(big,9,9);}
    catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"empty rank accepted");
}

Migration test(std::span<const unsigned> w,unsigned ranks) {
    const auto g=lattice(w.size());
    auto plan=divide(g,ranks);
    const auto old=plan.first;
    const auto result=rebalance(plan,g,w);
    check(result.after==exhaustive(w,ranks) && result.after<=result.before,"non-optimal peak load");
    if (result.after==result.before)
        check(result.moved==0 && old==plan.first,"unnecessary movement");
    std::vector<std::uint64_t> prefix{0};
    for (auto n:w) prefix.push_back(prefix.back()+n);
    std::uint64_t moved=0;
    for (unsigned r=0;r<ranks;++r) {
        check(plan.first[r]<plan.first[r+1],"empty destination");
        for (unsigned i=plan.first[r];i<plan.first[r+1];++i)
            check(owner(plan.ranges,plan.codes[i])==r,"stale region owner");
        const auto& peers=plan.peers[r];
        for (auto neighbor:{(r+ranks-1)%ranks,(r+1)%ranks})
            check(std::binary_search(peers.begin(),peers.end(),neighbor),"missing periodic peer");
        if (plan.first[r]==old[r] && plan.first[r+1]==old[r+1]) {
            check(result.incoming[r].empty(),"unchanged range requested a copy");
            continue;
        }
        auto next=prefix[plan.first[r]];
        for (auto slice:result.incoming[r]) {
            check(slice.count && slice.source<ranks && prefix[old[slice.source]]+slice.first==next,
                  "noncontiguous transfer");
            check(next+slice.count<=prefix[old[slice.source+1]],"read beyond rank");
            next+=slice.count;
            if (slice.source!=r) moved+=slice.count;
        }
        check(next==prefix[plan.first[r+1]],"incomplete transfer");
    }
    check(moved==result.moved,"wrong migration accounting");
    return result;
}
}

int main() {
    try {
        checkIntervals();
        auto grid=lattice(8);
        grid.upper[0]=8; grid.upper[1]=grid.upper[2]=1;
        const auto plan=divide(grid,4);
        for (const auto window:{RootWindow3D{{0,0,0},{9,1,1}},RootWindow3D{{1,0,0},{1,1,1}},
                               RootWindow3D{{5,0,0},{4,1,1}}}) {
            bool invalid=false;
            try {divide(grid,2,&window);}
            catch (const std::invalid_argument&) {invalid=true;}
            check(invalid,"invalid root window accepted");
        }
        const RootWindow3D band{{2,0,0},{5,1,1}};
        const auto clipped=divide(grid,1,&band);
        check(clipped.codes.size()==3 && clipped.peers[0].empty(),"local window ownership");
        const auto outer=divide(grid,2,&band,true);
        check(outer.codes.size()==5 && !outer.ranges[1].owns(plan.codes[4]),"window gap is owned");
        bool gap=false;
        try {owner(outer.ranges,plan.codes[3]);}
        catch (const std::out_of_range&) {gap=true;}
        check(gap,"found a peer in the other region");
        mesh::Geometry wall;
        wall.positions={{1,.1,.1},{1,.7,.1},{1,.3,.9},{4,.1,.1},{4,.7,.1},{4,.3,.9}};
        wall.triangles={{0,1,2},{3,4,5}};
        auto moved=wall;
        for (unsigned i=0;i<3;++i) moved.positions[i].x+=6;
        check(changedRoots(plan,grid,wall,moved,0)==
              std::vector<std::uint8_t>({1,1,0,0,0,0,1,1}),"old or new closed boundary");
        std::vector<unsigned> faces;
        check(changedRoots(plan,grid,wall,moved,.5,&faces)==std::vector<std::uint8_t>(8,1),
              "nonlocal field invalidation");
        check(faces==std::vector<unsigned>{0},"field support confused with moving triangles");
        moved.triangles[0].v1=2;
        bool rejected=false;
        try {changedRoots(plan,grid,wall,moved,0);}
        catch (const std::invalid_argument&) {rejected=true;}
        check(rejected,"connectivity change accepted");
        unsigned cases=0,changed=0;
        for (unsigned roots=2;roots<=12;++roots) {
            std::vector<unsigned> weights(roots);
            for (unsigned r=2;r<=roots;++r) for (unsigned j=0;j<6;++j) {
                for (unsigned i=0;i<roots;++i)
                    weights[i]=j==0 ? 1 : 1+7*((i*i+3*i*j+j)%23);
                auto migration=test(weights,r);
                ++cases;
                changed+=migration.moved>0;
            }
        }
        const unsigned hot[]={512,512,512,512,1,1,1,1,1,1,1,1};
        const auto m=test(hot,4);
        check(m.after<m.before,"hot roots were not redistributed");
        const unsigned large[]={1500000000u,1500000000u,1500000000u,1u,1u,1u};
        test(large,3);
        std::cout<<cases+2<<" exhaustive comparisons, "<<changed<<" improved in sweep; hot roots "
                 <<m.before<<" -> "<<m.after<<", moved "<<m.moved<<'\n';
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
