#include "ArborMesh3D.hpp"
#include "VtuReader.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
constexpr int threads=128;
unsigned blocks(std::size_t n) { return (n+threads-1)/threads; }
using namespace surface;
using P=mesh::Vec3d;

__global__ void cloud(octree::OcTreeDeviceView tree,P* points) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i/8>=tree.count) return;
    auto b=octree::cellBox(tree.grid,tree.codes[i/8],tree.levels[i/8]);
    double x[3];
    for (int k=0;k<3;++k) x[k]=b.lo[k]+(i&(1u<<k) ? .75 : .25)*(b.hi[k]-b.lo[k]);
    points[i]={x[0],x[1],x[2]};
}

__global__ void bend(const P* x,P* y,unsigned n,double a) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto p=x[i];
    p.y+=a*(p.z-.5)*(p.z-.5)*(1.+p.x);
    y[i]=p;
}

__global__ void reference(LbvhView bvh,const P* points,unsigned n,NearestResult* out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const double p[]={points[i].x,points[i].y,points[i].z};
    out[i]=nearestSurfacePoint(bvh,p);
}

__global__ void compare(unsigned n,const NearestResult* legacy,const SurfaceSample3D* cold,
                        const SurfaceSample3D* warm,unsigned* errors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto& a=cold[i]; const auto& b=warm[i];
    if (a.inputId!=b.inputId || a.distance!=b.distance || a.alternative!=b.alternative ||
        a.sign!=b.sign || a.feature!=b.feature || a.triangle<0 ||
        !(fabs(legacy[i].distance-b.distance)<1.e-11)) atomicAdd(errors,1u);
}
}

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("proximity_bench wing.vtu LEVEL STEPS");
    const int level=std::stoi(argv[2]),steps=std::stoi(argv[3]);
    if (level<3 || level>6 || steps<1) throw std::invalid_argument("invalid proximity benchmark");
    auto g=mesh::readVtu(argv[1]).geometry;
    for (auto& p:g.positions) p={.35+.4*p.x,.5+.4*p.y,.5+.4*p.z};
    octree::MotionGrid3D cfg{{{0,0,0},{1,1,1}},{.125,.125,.125},{},octree::Level(level),
                             {{.01,.01,.01},{.99,.99,.99}},2};
    cfg.classifyZones=false;
    octree::AdaptiveMotion3D motion(cfg,g);
    const auto tree=motion.updateDevice({});
    const auto n=tree.count*8;
    gpu::DeviceArray<P> points(n),x,y(g.positions.size());
    x.upload(g.positions);
    cloud<<<blocks(n),threads>>>(tree,points.data());
    gpu::check(cudaGetLastError(),"build sample cloud");
    gpu::DeviceArray<SurfaceSample3D> warm(n),cold(n);
    gpu::DeviceArray<NearestResult> old(n);
    gpu::DeviceArray<int> hints(n);
    gpu::DeviceArray<unsigned> errors(1);
    hints.fillBytes(0xff);
    cudaEvent_t begin,end;
    gpu::check(cudaEventCreate(&begin),"create begin");
    gpu::check(cudaEventCreate(&end),"create end");
    std::cout<<"step,queries,old_ms,full_ms,hint_ms,errors,record_bytes\n";
    for (int i=0;i<=steps;++i) {
        const double t=i*.0004;
        bend<<<blocks(y.size()),threads>>>(x.data(),y.data(),y.size(),.3*sin(6.283185307179586*t));
        const octree::Pose3D p{{.45,.5,.5},{0,0,1},.8*t,{0,.005*sin(6.283185307179586*t),0}};
        const octree::VertexFrame3D f{{y.data(),y.size()},p,octree::VertexMemory::Device};
        auto wall=motion.poseVertices({&f,1});
        float time[3];
        for (int j=0;j<3;++j) {
            const int k=(i+j)%3;
            gpu::check(cudaEventRecord(begin),"record begin");
            if (k==0) reference<<<blocks(n),threads>>>(wall.bvh,points.data(),n,old.data());
            if (k==1) querySurface(wall,{points.data(),n},{cold.data(),n});
            if (k==2) querySurface(wall,{points.data(),n},{warm.data(),n},{},{hints.data(),n});
            gpu::check(cudaGetLastError(),"launch proximity query");
            gpu::check(cudaEventRecord(end),"record end");
            gpu::check(cudaEventSynchronize(end),"measure proximity query");
            gpu::check(cudaEventElapsedTime(&time[k],begin,end),"query timer");
        }
        errors.fillBytes(0);
        compare<<<blocks(n),threads>>>(n,old.data(),cold.data(),warm.data(),errors.data());
        gpu::check(cudaGetLastError(),"check sample batch");
        const unsigned diff=errors.download()[0];
        if (i) std::cout<<i<<','<<n<<','<<time[0]<<','<<time[1]<<','<<time[2]<<','<<diff<<','
                        <<sizeof(SurfaceSample3D)<<std::endl;
        if (diff) throw std::runtime_error("cached, full or legacy nearest mismatch");
    }
    cudaEventDestroy(end);
    cudaEventDestroy(begin);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
