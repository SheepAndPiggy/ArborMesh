#include "ArborMesh3D.hpp"
#include "VtuReader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
struct Ray { double a[3],b[3],lower; };

__global__ void generate(surface::TriangleView3D v,Ray* out,unsigned n,int scenario) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    // A deterministic quadrature cloud in sorted triangle order. The
    // origin is on a posed triangle, or offset in world coordinates.
    const unsigned j=std::uint64_t(i)*v.bvh.triangleCount/n;
    const auto& tri=v.bvh.triangles[j];
    const double s=(i*37%101+.5)/101., t=(1.-s)*(i*7%67+.5)/67.;
    const double distance=scenario==2 ? 6.366/128. : 4./128.;
    const double offset=scenario==1 || scenario==2 ? 64.*DBL_EPSILON : 0.;
    Ray ray;
    ray.lower=offset>0 ? 0. : 64.*DBL_EPSILON/distance;
    for (int k=0;k<3;++k) {
        const double p=tri.v[0][k]+s*(tri.v[1][k]-tri.v[0][k])+t*(tri.v[2][k]-tri.v[0][k]);
        const double d=(scenario==3 ? -1. : 1.)*v.bvh.normals[j].v[k];
        ray.a[k]=p+offset*d;
        ray.b[k]=p+distance*d;
    }
    out[i]=ray;
}

template<int method>
__global__ void cast(surface::TriangleView3D v,const Ray* rays,unsigned n,unsigned char* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto r=rays[i];
    if constexpr(method==0) out[i]=surface::firstSegmentHit(v,r.a,r.b,r.lower).triangle>=0;
    if constexpr(method==1) out[i]=surface::anySegmentHit(v.bvh,r.a,r.b,r.lower);
    if constexpr(method==2) out[i]=surface::anySegmentHit(v,r.a,r.b,r.lower);
}
}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("visibility_bench wing.vtu");
    auto wall=mesh::readVtu(argv[1]).geometry;
    for (auto& p:wall.positions) p={.35+.4*p.x,.5+.4*p.y,.5+.4*p.z};
    octree::MotionGrid3D cfg{{{0,0,0},{1,1,1}},{.125,.125,.125},{},5,
                             {{.01,.01,.01},{.99,.99,.99}},2};
    cfg.classifyZones=false;
    octree::AdaptiveMotion3D motion(cfg,wall);
    const octree::Pose3D pose{{.45,.5,.5},{0,0,1},.8*.0016,{0,.005*std::sin(6.283185307179586*.0016),0}};
    const auto v=motion.poseBodies({&pose,1});
    constexpr unsigned n=141161,blocks=(n+127)/128;
    gpu::DeviceArray<Ray> rays(n);
    gpu::DeviceArray<unsigned char> answers(n);
    cudaEvent_t begin,end;
    gpu::check(cudaEventCreate(&begin),"create event");
    gpu::check(cudaEventCreate(&end),"create event");
    std::cout<<"scenario,segments,hits,first_ms,stack_ms,parents_ms\n";
    for (int scenario=0;scenario<4;++scenario) {
        generate<<<blocks,128>>>(v,rays.data(),n,scenario);
        gpu::check(cudaGetLastError(),"generate segments");
        std::array<std::array<float,9>,3> times{};
        const auto run=[&](int method) {
            if (method==0) cast<0><<<blocks,128>>>(v,rays.data(),n,answers.data());
            if (method==1) cast<1><<<blocks,128>>>(v,rays.data(),n,answers.data());
            if (method==2) cast<2><<<blocks,128>>>(v,rays.data(),n,answers.data());
            gpu::check(cudaGetLastError(),"segment batch");
        };
        run(0);
        const auto reference=answers.download();
        for (int m:{1,2}) {
            run(m);
            if (answers.download()!=reference) throw std::runtime_error("visibility disagreement");
        }
        for (int r=0;r<9;++r) for (int j=0;j<3;++j) {
            const auto m=(r+j)%3;
            gpu::check(cudaEventRecord(begin),"record start");
            run(m);
            gpu::check(cudaEventRecord(end),"record stop");
            gpu::check(cudaEventSynchronize(end),"time visibility");
            gpu::check(cudaEventElapsedTime(&times[m][r],begin,end),"read visibility time");
        }
        std::cout<<scenario<<','<<n<<','<<std::count(reference.begin(),reference.end(),1);
        for (auto& t:times) {
            std::sort(t.begin(),t.end());
            std::cout<<','<<t[4];
        }
        std::cout<<std::endl;
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
