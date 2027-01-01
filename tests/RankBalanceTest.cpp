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

// Reference enumerates every root and all 18 face/edge directions.
void checkPeers() {
    unsigned cases=0;
    for (auto [nx,ny,nz]:std::initializer_list<std::array<unsigned,3>>{
        {1,1,23},{5,9,3},{11,3,7},{32,16,8},{31,27,11},{8,8,8}}) {
        GridGeometry g;
        g.rootCount[0]=nx; g.rootCount[1]=ny; g.rootCount[2]=nz;
        g.unitLevel=22-std::bit_width(std::max({nx,ny,nz})-1);
        const auto h=unitsPerRoot(g);
        for (int d=0;d<3;++d) g.unitCount[d]=g.rootCount[d]*h;
        for (unsigned axes=0;axes<8;++axes) for (unsigned ranks:{1,2,3,5,8,17}) {
            g.periodic=PeriodicAxes(axes);
            auto plan=divide(g,ranks);
            auto verify=[&] {
                std::vector<std::vector<bool>> expected(ranks,std::vector<bool>(ranks));
                for (unsigned i=0;i<plan.codes.size();++i) {
                    const auto p=plan.codes[i];
                    const auto r=owner(plan.ranges,p);
                    unsigned u[3];
                    morton::decode(p,u[0],u[1],u[2]);
                    for (int dx=-1;dx<=1;++dx) for (int dy=-1;dy<=1;++dy)
                        for (int dz=-1;dz<=1;++dz) {
                            if (dx && dy && dz) continue;
                            const int step[]={dx,dy,dz};
                            unsigned q[3];
                            bool valid=true;
                            for (int a=0;a<3;++a) {
                                int k=int(u[a]/h)+step[a];
                                const int n=int(g.rootCount[a]);
                                if (!g.isPeriodic(a) && (k<0 || k>=n)) valid=false;
                                q[a]=unsigned((k+n)%n)*h;
                            }
                            if (!valid) continue;
                            const auto key=morton::encode(q[0],q[1],q[2]);
                            if (plan.region.hi!=UINT64_MAX &&
                                !std::binary_search(plan.codes.begin(),plan.codes.end(),key)) continue;
                            const auto s=owner(plan.ranges,key);
                            if (r!=s) expected[r][s]=true;
                        }
                }
                for (unsigned r=0;r<ranks;++r) {
                    std::vector<unsigned> row;
                    for (unsigned s=0;s<ranks;++s) if (expected[r][s]) row.push_back(s);
                    check(row==plan.peers[r],"clipped Morton peer set differs from full stencil");
                }
                ++cases;
            };
            verify();
            if (ranks>1) {
                std::vector<unsigned> weights(plan.codes.size());
                for (unsigned i=0;i<weights.size();++i) weights[i]=i<weights.size()/3 ? 37 : 1;
                rebalance(plan,g,weights);
                verify();
            }
            if (nx>=8 && ny>=8 && nz>=8) {
                const WindowBlock holes[]={
                    WindowBlock(g,{{0,1,1},{3,ny-1,nz-1}}),
                    WindowBlock(g,{{nx-4,3,0},{nx,ny,nz-2}})};
                for (bool exterior:{false,true}) {
                    plan=divide(g,ranks,holes,exterior);
                    std::vector<MortonCode> expected;
                    for (unsigned z=0;z<nz;++z) for (unsigned y=0;y<ny;++y) for (unsigned x=0;x<nx;++x) {
                        const bool inside=(x<3 && y>=1 && y<ny-1 && z>=1 && z<nz-1) ||
                                          (x>=nx-4 && y>=3 && z<nz-2);
                        if (inside!=exterior) expected.push_back(morton::encode(x*h,y*h,z*h));
                    }
                    std::sort(expected.begin(),expected.end());
                    check(expected==plan.codes,"clipped root set with multiple windows");
                    verify();
                }
            }
        }
    }
    std::cout<<cases<<" root peer comparisons passed\n";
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

// Independent full scan with the original closed-box predicate. Include
// one-ulp contacts, a jump with a gap, and an unchanged remote triangle.
void checkMotionSearch() {
    unsigned cases=0;
    for (unsigned depth:{1u,7u,17u}) {
        GridGeometry g;
        g.unitLevel=depth;
        g.periodic=PeriodicAxes::X|PeriodicAxes::Z;
        const unsigned shape[]={29,19,23};
        for (int a=0;a<3;++a) {
            g.rootCount[a]=shape[a];
            g.unitCount[a]=shape[a]*unitsPerRoot(g);
            g.origin[a]=-3.2+a;
            g.rootSize[a]=.17+.04*a;
            g.upper[a]=g.origin[a]+shape[a]*g.rootSize[a];
        }
        const RootWindow3D window{{2,2,3},{22,16,20}};
        for (const auto& plan:{divide(g,3),divide(g,3,&window),divide(g,3,&window,true)}) {
            for (unsigned k:{0u,1u,3u,15u,21u,25u,29u}) {
                const auto x=worldCoordinate(g,0,k*unitsPerRoot(g));
                mesh::Geometry wall;
                wall.positions={{x,-.3,.1},{x,.4,.2},{x,.2,.7},
                                {.5,-1.,1.},{.5,-1.,1.3},{.9,-1.,1.}};
                wall.triangles={{0,1,2},{3,4,5}};
                for (double end:{x,std::nextafter(x,4.),x-1.52}) {
                    auto moved=wall;
                    for (unsigned j=0;j<3;++j) moved.positions[j].x=end;
                    for (double support:{0.,.17,.73,8.}) {
                        const auto boxes=changedBounds(wall,moved,support!=0);
                        unsigned tested=0;
                        const auto marked=changedRoots(plan,g,wall,moved,support,nullptr,&tested);
                        if (!support) check(countChangedRoots(plan,g,boxes)==
                            std::count(marked.begin(),marked.end(),1),"MPI root count differs from dense mask");
                        check(tested<=marked.size() && (support!=0 || tested<marked.size()),
                              "missed sparse root rejection");
                        for (unsigned i=0;i<plan.codes.size();++i) {
                            const auto root=cellBox(g,plan.codes[i],kBaseLevel);
                            auto hit=[&](const surface::BoxD& b) {
                                const auto inf=std::numeric_limits<double>::infinity();
                                double gap[3];
                                for (int a=0;a<3;++a) {
                                    gap[a]=std::max({0.,root.lo[a]-std::nextafter(b.hi[a],inf),
                                                     std::nextafter(b.lo[a],-inf)-root.hi[a]});
                                    if (gap[a]>support*(1+1.e-12)) return false;
                                }
                                return std::hypot(gap[0],gap[1],gap[2])<=support*(1+1.e-12);
                            };
                            check(marked[i]==(hit(boxes.before) || hit(boxes.after)),
                                  "root search differs from exhaustive scan");
                        }
                        ++cases;
                    }
                }
            }
        }
    }
    std::cout<<cases<<" moving root searches passed\n";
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
        checkPeers();
        checkMotionSearch();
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
