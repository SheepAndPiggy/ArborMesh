#include "FacePatches3D.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace mesh3d;
using namespace octree;
using A=PeriodicAxes;
void check(bool ok,const char* why) {if (!ok) throw std::runtime_error(why);}

__global__ void markLayers(OcTreeDeviceView t,std::uint8_t* flags) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    unsigned x,y,z;
    morton::decode(t.codes[i],x,y,z);
    const auto h=unitsPerRoot(t.grid);
    flags[i]=y<h || y>=t.grid.unitCount[1]-h;
}

// Exercise reverse indexing and geometry directly from a client kernel.
__global__ void inspect(OcTreeDeviceView t,FacePatchView3D table,double* totals) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    for (unsigned d=0;d<6;++d) {
        auto range=table.face(i,d);
        double area=0;
        for (unsigned q=0;q<range.count;++q) area+=table.patches[range.first+q].area(t);
        totals[6*i+d]=area;
    }
}

template<class T>
std::vector<T> copy(const T* data,std::size_t size) {
    std::vector<T> host(size);
    gpu::check(cudaMemcpy(host.data(),data,size*sizeof(T),cudaMemcpyDeviceToHost),"read face test");
    return host;
}

void close(double actual,double expected) {
    check(std::abs(actual-expected)<=2e-13*std::max(1.,std::abs(expected)),"area or volume mismatch");
}

struct Counts {unsigned domain=0,periodic=0,hanging=0,self=0;};

Counts verify(const OcTreeData& tree,FacePatches3D& table,cudaStream_t stream) {
    const auto d=tree.download();
    const auto g=tree.grid();
    const auto n=unsigned(d.codes.size());
    OcTreeDeviceView host{d.codes.data(),d.levels.data(),nullptr,nullptr,n,g};
    gpu::DeviceArray<double> areas(6*n);
    const auto view=table.build(tree.deviceView(),stream);
    inspect<<<(n+127)/128,128,0,stream>>>(tree.deviceView(),view,areas.data());
    gpu::check(cudaStreamSynchronize(stream),"inspect face patches");
    const auto gpuAreas=areas.download();
    const auto rows=copy(view.patches,view.count);
    const auto indices=copy(view.first,6*n);
    const FacePatchView3D v{rows.data(),indices.data(),view.count,n};
    check(!v.face(n,0).count && !v.face(0,6).count,"out of range reverse lookup");
    std::vector<unsigned> references(rows.size());
    std::vector<surface::BoxD> boxes;
    for (unsigned i=0;i<n;++i) boxes.push_back(cellBox(g,d.codes[i],d.levels[i]));
    constexpr int sides[]={4,2,1,3,0,5};
    Counts counts;
    double exterior[6]{},seams[3]{};
    for (unsigned i=0;i<n;++i) {
        const auto a=boxes[i];
        double volume=0;
        for (unsigned dir=0;dir<6;++dir) {
            const unsigned axis=dir/2,b=axis==0 ? 1 : 0,c=axis==2 ? 1 : 2;
            const bool high=dir%2;
            const double plane=high ? a.hi[axis] : a.lo[axis];
            const bool edge=plane==(high ? g.upper[axis] : g.origin[axis]);
            const bool wrap=edge && g.isPeriodic(axis);
            const bool physical=edge && !wrap;
            const auto expected=physical ? Boundary::Domain : wrap ? Boundary::Periodic : Boundary::Interior;
            const double shift=wrap ? (high ? 1 : -1)*(g.upper[axis]-g.origin[axis]) : 0;
            const auto range=v.face(i,dir);
            check(range.count==1 || range.count==4,"invalid face multiplicity");
            double area=0;
            // Independent all-pairs intersection in physical space. No tree traversal.
            unsigned matches=0;
            for (unsigned j=0;j<(physical ? 1u : n);++j) {
                const auto other=physical ? a : boxes[j];
                const double opposite=high ? other.lo[axis] : other.hi[axis];
                if (!physical && (wrap ? (high ? g.origin[axis] : g.upper[axis]) : plane)!=opposite) continue;
                auto rect=a;
                rect.lo[axis]=rect.hi[axis]=plane;
                for (auto k:{b,c}) {
                    rect.lo[k]=std::max(a.lo[k],other.lo[k]);
                    rect.hi[k]=std::min(a.hi[k],other.hi[k]);
                }
                if (rect.hi[b]<=rect.lo[b] || rect.hi[c]<=rect.lo[c]) continue;
                ++matches;
                const unsigned q=(rect.lo[b]>a.lo[b])+2*(rect.lo[c]>a.lo[c]);
                check(q<range.count,"wrong reverse quadrant");
                const auto id=range.first+q;
                const auto r=rows.at(id);
                ++references[id];
                const bool own=r.owner==i && r.direction==dir;
                check(own || (r.neighbor==i && (r.direction^1u)==dir),"missing reverse side");
                check((own ? r.neighbor : r.owner)==(physical ? missing : j),"wrong opposite leaf");
                check(r.boundary==expected && r.axis()==axis,"wrong boundary or axis");
                check(r.ownerSide()==sides[r.direction] &&
                      r.neighborSide()==(physical ? -1 : sides[r.direction^1]),"local hex side");
                check((own ? 1 : -1)*r.normalSign()==(high ? 1 : -1),"normal orientation");
                check((own ? r.ownerPart : r.neighborPart)==
                      (d.levels[i]<d.levels[j] && !physical ? q : FacePatch3D::whole),"subface identity");
                check((own ? r.shift(g) : -r.shift(g))==shift,"periodic translation");
                const auto patch=r.box(host);
                for (auto k:{b,c}) check(patch.lo[k]==rect.lo[k] && patch.hi[k]==rect.hi[k],"intersection");
                check(patch.lo[axis]==patch.hi[axis],"nonplanar face");
                close(patch.lo[axis]+(own ? 0 : shift),plane);
                const double size=(rect.hi[b]-rect.lo[b])*(rect.hi[c]-rect.lo[c]);
                close(r.area(host),size);
                area+=size;
                if (physical) exterior[dir]+=size;
                if (wrap && !high) seams[axis]+=size;
                if (own) {
                    counts.domain+=physical;
                    counts.periodic+=wrap;
                    counts.hanging+=range.count==4;
                    counts.self+=wrap && i==j;
                }
            }
            check(matches==range.count,"missing or duplicate patches");
            close(area,(a.hi[b]-a.lo[b])*(a.hi[c]-a.lo[c]));
            close(gpuAreas[6*i+dir],area);
            volume+=(high ? 1 : -1)*area*(plane-a.lo[axis])/3;
        }
        close(volume,(a.hi[0]-a.lo[0])*(a.hi[1]-a.lo[1])*(a.hi[2]-a.lo[2]));
    }
    for (unsigned k=0;k<rows.size();++k)
        check(references[k]==(rows[k].boundary==Boundary::Domain ? 1u : 2u),"non-unique patch");
    for (unsigned a=0;a<3;++a) {
        const auto b=(a+1)%3,c=(a+2)%3;
        const double area=(g.upper[b]-g.origin[b])*(g.upper[c]-g.origin[c]);
        close(exterior[2*a],g.isPeriodic(a) ? 0. : area);
        close(exterior[2*a+1],exterior[2*a]);
        close(seams[a],g.isPeriodic(a) ? area : 0.);
    }
    return counts;
}

void split(OcTreeData& t,unsigned leaf) {
    gpu::DeviceArray<std::uint8_t> device;
    std::vector<std::uint8_t> flags(t.leafCount());
    flags.at(leaf)=1;
    device.upload(flags);
    t.splitLeaves(device.data());
}

void benchmark() {
    for (unsigned n:{16u,48u,96u}) {
        OcTreeData t({{0,0,0},{2.*n,double(n),.5*n}},{2,1,.5},A::X|A::Z);
        gpu::DeviceArray<std::uint8_t> flags(t.leafCount());
        markLayers<<<(t.leafCount()+255)/256,256>>>(t.deviceView(),flags.data());
        check(t.splitLeaves(flags.data())==2*n*n,"benchmark split");
        t.balance();
        FacePatches3D table;
        std::vector<double> ms;
        for (int rep=-4;rep<21;++rep) {
            const auto start=std::chrono::steady_clock::now();
            const auto v=table.build(t.deviceView());
            gpu::check(cudaDeviceSynchronize(),"benchmark face patches");
            const auto stop=std::chrono::steady_clock::now();
            // 2*n^2 hanging fans add three incidences each. The two walls
            // have 8*n^2 unpaired incidences. All others are shared by two leaves.
            check(v.count==3*v.leaves+7*n*n,"benchmark patch total");
            if (rep>=0) ms.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
        }
        const auto v=table.view();
        std::cout<<v.leaves<<" leaves "<<v.count<<" patches "
                 <<(v.count*sizeof(FacePatch3D)+6ull*v.leaves*sizeof(unsigned))<<" output bytes; ms";
        for (auto x:ms) std::cout<<" "<<x;
        std::sort(ms.begin(),ms.end());
        std::cout<<" median "<<ms[ms.size()/2]<<"\n";
    }
}
}
int main(int argc,char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--bench") {benchmark(); return 0;}
    FacePatches3D table;
    cudaStream_t stream;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"test stream");
    OcTreeData channel({{-2,-1,0},{3,1,1.5}},{1,.25,.5},A::X|A::Z);
    gpu::DeviceArray<std::uint8_t> flags(channel.leafCount());
    markLayers<<<1,128>>>(channel.deviceView(),flags.data());
    check(channel.splitLeaves(flags.data())==30,"selected channel layers");
    channel.balance();
    auto counts=verify(channel,table,stream);
    check(counts.domain==120 && counts.hanging==120 && counts.periodic,"channel faces");
    for (unsigned mask=0;mask<8;++mask) for (bool over:{false,true}) {
        OcTreeData t;
        const Domain domain{{-1,-2,.125},{2.5,1.25,1.125}};
        if (over) t.buildOversetGrid(domain,{1,1,1},A(mask));
        else t.buildBaseGrid(domain,{1,1,1},A(mask));
        const auto base=verify(t,table,stream);
        check(bool(base.self)==bool(mask&4),"one root self-periodicity");
        for (unsigned j=0;j<3;++j) split(t,j%2 ? 0 : t.leafCount()-1);
        t.balance();
        check(verify(t,table,stream).hanging>0,"no fine faces");
    }
    OcTreeData unbalanced({{0,0,0},{2,1,1}},{1,1,1});
    split(unbalanced,0);
    split(unbalanced,7); // not the low-corner neighbor of the coarse face
    for (auto t:{unbalanced.deviceView(),OcTreeDeviceView{}}) {
        bool rejected=false;
        try {table.build(t,stream);} catch (const std::invalid_argument&) {rejected=true;}
        check(rejected && !table.view().count,"failed build exposed stale or partial rows");
    }
    unbalanced.balance();
    verify(unbalanced,table,stream);
    gpu::check(cudaStreamDestroy(stream),"destroy test stream");
    std::cout<<"unique 3D patches and reverse incidence verified\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
