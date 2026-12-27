// Fixed material sites on the indexed NACA wing. Separate binding from
// repeated GPU applications. No queries, mesh updates or I/O inside apply.
#include "ArborMesh3D.hpp"
#include "VtuReader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using mesh::Vec3d;
template<class T> std::span<T> view(gpu::DeviceArray<T>& a) {return {a.data(),a.size()};}

template<class F> double medianUs(F run,int repeats) {
    cudaEvent_t start,stop;
    gpu::check(cudaEventCreate(&start),"start");
    gpu::check(cudaEventCreate(&stop),"stop");
    for (int i=0;i<5;++i) run();
    std::array<double,9> times;
    for (double& time:times) {
        gpu::check(cudaEventRecord(start),"begin timing");
        for (int i=0;i<repeats;++i) run();
        gpu::check(cudaEventRecord(stop),"end timing");
        gpu::check(cudaEventSynchronize(stop),"finish timing");
        float ms;
        gpu::check(cudaEventElapsedTime(&ms,start,stop),"read events");
        time=ms*1000./repeats;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(times.begin(),times.end());
    return times[times.size()/2];
}

long double dot(Vec3d a,Vec3d b) {
    return (long double)a.x*b.x+(long double)a.y*b.y+(long double)a.z*b.z;
}
double error(Vec3d a,Vec3d b) {
    return std::max({std::abs(a.x-b.x),std::abs(a.y-b.y),std::abs(a.z-b.z)});
}
}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("surface_map_bench wing.vtu");
    auto g=mesh::readVtu(argv[1]).geometry;
    octree::MotionGrid3D cfg{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{},6,{{-.7,-.7,-.7},{1.5,.7,.7}},2};
    cfg.classifyZones=false;
    octree::IbmMotion3D motion(cfg,g,true);
    const octree::Pose3D pose{{.25,0,0},{0,0,1},.07,{}};
    const auto frame=motion.poseBodies({&pose,1},false);
    std::vector<unsigned> inverse(g.triangles.size()),ids(inverse);
    gpu::check(cudaMemcpy(ids.data(),frame.inputIds,ids.size()*sizeof(unsigned),
                          cudaMemcpyDeviceToHost),"read input IDs");
    for (unsigned i=0;i<ids.size();++i) inverse[ids[i]]=i;
    octree::transform(g,pose);
    gpu::DeviceArray<Vec3d> xyz;
    xyz.upload(g.positions);
    std::cout<<"sites,per_face,bind_us,positions_us,gather_us,transpose_us,max_row,max_delta,work_error\n";
    // A negative count puts every point on the first triangle.
    for (int count:{1,4,32,240,-16384}) {
        const auto n=count<0 ? std::size_t(-count) : g.triangles.size()*count;
        if (n>UINT32_MAX/3) throw std::length_error("too many attachment sites");
        const int repeats=count<0 ? 4 : count>32 ? 5 : 32;
        std::vector<surface::SurfaceSample3D> hits(n);
        std::vector<Vec3d> force(n),reference(g.positions.size());
        std::vector<unsigned> fan(reference.size());
        std::mt19937 rng(143839);
        std::uniform_real_distribution<double> rnd(0.,1.);
        for (unsigned i=0;i<n;++i) {
            auto& h=hits[i];
            h.inputId=count<0 ? 0 : i/count;
            h.triangle=inverse[h.inputId];
            h.bodyId=0;
            h.weights[0]=rnd(rng);
            h.weights[1]=(1-h.weights[0])*rnd(rng);
            h.weights[2]=1-h.weights[0]-h.weights[1];
            force[i]={(rnd(rng)-.25)/n,(rnd(rng)-.25)/n,(rnd(rng)-.25)/n};
            const auto [a,b,c]=g.triangles[h.inputId];
            int j=0;
            for (auto v:{a,b,c}) {
                const double w=h.weights[j++];
                ++fan[v];
                auto& r=reference[v];
                r.x=std::fma(force[i].x,w,r.x);
                r.y=std::fma(force[i].y,w,r.y);
                r.z=std::fma(force[i].z,w,r.z);
            }
        }
        gpu::DeviceArray<surface::SurfaceSample3D> data;
        gpu::DeviceArray<Vec3d> loads,sites(n),field(n),out(xyz.size());
        data.upload(hits);
        loads.upload(force);
        surface::SurfaceMap3D map;
        const auto bind=medianUs([&]{map.bind(frame,view(data));},1);
        const auto pos=medianUs([&]{map.positions(frame,view(sites));},repeats);
        const auto gather=medianUs([&]{map.gather(view(xyz),view(field));},repeats);
        const auto transpose=medianUs([&]{map.transpose(view(loads),view(out));},repeats);
        const auto nodal=out.download(),location=sites.download(),velocity=field.download();
        map.transpose(view(loads),view(out));
        const auto again=out.download();
        double worst=0.;
        long double work=0;
        for (unsigned i=0;i<n;++i) {
            if (!(error(location[i],velocity[i])<1.e-13)) throw std::runtime_error("position error");
            work+=dot(force[i],velocity[i]);
        }
        for (unsigned i=0;i<nodal.size();++i) {
            if (error(nodal[i],again[i])!=0) throw std::runtime_error("nonrepeatable mapping");
            worst=std::max(worst,error(nodal[i],reference[i]));
            work-=dot(nodal[i],g.positions[i]);
        }
        if (!(worst<1.e-11 && std::abs(work)<1.e-11)) throw std::runtime_error("mapping residual");
        std::cout<<n<<','<<count<<','<<bind<<','<<pos<<','<<gather<<','<<transpose<<','
                 <<*std::max_element(fan.begin(),fan.end())<<','<<worst<<','<<std::abs(work)<<'\n';
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
