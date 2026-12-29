#include "FlowField2D.hpp"
#include <iostream>
#include <numeric>

namespace {
using namespace mesh2d;
using namespace quadtree;
void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Uniform dyadic partitions of [0,1]^2. Cell 0 may instead be a hole.
struct Fixture {
    gpu::DeviceArray<MortonCode> codes;
    gpu::DeviceArray<Level> levels;
    gpu::DeviceArray<unsigned> neighbors;
    gpu::DeviceArray<std::uint8_t> zones;
    DeviceMesh2D v;
    explicit Fixture(unsigned depth,bool mask=false,PeriodicAxes axes=PeriodicAxes::None) {
        const unsigned n=1u<<depth, total=n*n;
        const unsigned step=256/n;
        GridGeometry g{{0,0},{1,1},{1,1},{256,256},9};
        g.periodic=axes;
        std::vector<MortonCode> c(total);
        std::vector<unsigned> nb(4*total);
        std::vector<std::uint8_t> z(total,mesh::FLUID_ZONE);
        for (unsigned i=0;i<total;++i) {
            unsigned x,y;
            decode(i,x,y);
            c[i]=encode(x*step,y*step);
            nb[i]=x ? encode(x-1,y) : i;
            nb[total+i]=x+1<n ? encode(x+1,y) : i;
            nb[2*total+i]=y ? encode(x,y-1) : i;
            nb[3*total+i]=y+1<n ? encode(x,y+1) : i;
            if (g.isPeriodic(0)) {
                nb[i]=encode((x+n-1)%n,y);
                nb[total+i]=encode((x+1)%n,y);
            }
            if (g.isPeriodic(1)) {
                nb[2*total+i]=encode(x,(y+n-1)%n);
                nb[3*total+i]=encode(x,(y+1)%n);
            }
        }
        if (mask) z.front()=mesh::GEOM_ZONE;
        codes.upload(c);
        levels.upload(std::vector<Level>(total,depth+1));
        zones.upload(z);
        neighbors.upload(nb);
        v.leaves={codes.data(),levels.data(),nullptr,total,g};
        v.backgroundCount=total;
        v.zones=zones.data();
        v.neighbors=neighbors.data();
    }
};

void upload(DeviceFlow2D f,const std::vector<double>& q) {
    gpu::check(cudaMemcpy(f.values,q.data(),q.size()*sizeof(double),cudaMemcpyHostToDevice),"seed fixture");
}

void periodicTransfer() {
    Fixture old(2,false,PeriodicAxes::All), fine(3,false,PeriodicAxes::All);
    FlowField2D flow({0},Reconstruction::Linear);
    std::vector<double> q(16);
    for (unsigned j=0;j<4;++j) for (unsigned i=0;i<4;++i)
        q[encode(i,j)]=(i+1)%4+3*((j+1)%4);
    upload(flow.initialize(old.v),q);
    flow.transfer(fine.v);
    auto values=flow.download();
    for (unsigned j=0;j<8;++j) for (unsigned i=0;i<8;++i) {
        const auto x=i/2,y=j/2;
        const double dx=q[encode((x+1)%4,y)]-q[encode((x+3)%4,y)];
        const double dy=q[encode(x,(y+1)%4)]-q[encode(x,(y+3)%4)];
        const double expected=q[encode(x,y)]+(i%2 ? .125:-.125)*dx+(j%2 ? .125:-.125)*dy;
        check(std::abs(values[encode(i,j)]-expected)<1.e-13,"periodic reconstruction distance");
    }
    flow.transfer(old.v);
    check(flow.download()==q,"periodic integral round trip");
    auto wrong=old.v;
    wrong.leaves.grid.periodic=PeriodicAxes::X;
    try {flow.transfer(wrong);} catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("transfer accepted changed periodic axes");
}

void run() {
    periodicTransfer();
    Fixture coarse(2), fine(5), one(0), hole(1,true);
    for (auto mode : {Reconstruction::Constant,Reconstruction::Linear,Reconstruction::LimitedLinear}) {
        FlowField2D flow({7,2},mode);
        auto f=flow.initialize(coarse.v);
        std::vector<double> q(32);
        for (unsigned i=0;i<16;++i) {
            unsigned x,y;
            decode(i,x,y);
            q[i]=x<2 ? 1 : 7;
            q[16+i]=2+.25*(x+.5)+.5*(y+.5);
        }
        upload(f,q);
        flow.transfer(fine.v);
        const auto child=flow.download();
        for (unsigned i=0;i<1024;++i) {
            unsigned x,y;
            decode(i,x,y);
            if (mode==Reconstruction::Linear)
                check(std::abs(child[1024+i]-(2+(x+.5)/32+2*(y+.5)/32))<1e-12,"affine reconstruction");
            else check(child[i]>=1 && child[i]<=7,"overshoot on jump");
        }
        for (unsigned p=0;p<32;++p) {
            const auto first=child.begin()+64*p;
            const double sum=std::accumulate(first,first+64,0.);
            check(std::abs(sum/64-q[p])<1e-13,"local integral mismatch");
        }
        flow.transfer(coarse.v);
        const auto back=flow.download();
        for (unsigned i=0;i<32;++i)
            check(std::abs(back[i]-q[i])<1e-13,"round trip");
    }
    FlowField2D flow({10});
    auto f=flow.initialize(hole.v);
    upload(f,{NAN,2,4,6});
    f=flow.transfer(one.v);
    RemapLeaf change;
    gpu::check(cudaMemcpy(&change,f.changes,sizeof(change),cudaMemcpyDeviceToHost),"check fraction");
    check(change.exposedFraction==.25 && (change.sources&ExposedFromAmbient) &&
          (change.sources&Restricted),"partial exposure");
    check(flow.download()[0]==5.5,"inactive data leaked");
    double gain;
    gpu::check(cudaMemcpy(&gain,f.exchange,sizeof(gain),cudaMemcpyDeviceToHost),"check gain");
    check(gain==2.5,"wrong gained integral");
    f=flow.transfer(hole.v);
    gpu::check(cudaMemcpy(&gain,f.exchange,sizeof(gain),cudaMemcpyDeviceToHost),"check loss");
    check(gain==-5.5/4 && flow.download()[0]==0,"wrong covered integral");
    auto bad=coarse.v;
    bad.leaves.grid.rootSize.x=3;
    try { flow.transfer(bad); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("incompatible roots accepted");
}
}
int main() {
    try { run(); std::cout<<"Conservative flow transfer passed\n"; }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
