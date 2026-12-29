// Compare each anchor with six scalar predecessor queries, then time warm GPU work.
#include "ArborMesh3D.hpp"
#include "VtuReader.hpp"

#include <algorithm>
#include <iostream>
#include <vector>

namespace {
using namespace octree;
__global__ void scalar(OcTreeDeviceView tree,unsigned* ids) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=tree.count) return;
    unsigned u[3];
    morton::decode(tree.codes[i],u[0],u[1],u[2]);
    const auto h=cellUnits(tree.grid,tree.levels[i]);
    for (int d=0;d<6;++d) {
        unsigned j=i;
        faceNeighbor(tree.grid,tree.codes,tree.count,u,h,d/2,d%2,j);
        ids[std::size_t(d)*tree.count+i]=j;
    }
}

void compare(const char* name,OcTreeDeviceView tree) {
    gpu::DeviceArray<unsigned> baseline(6ull*tree.count),candidate;
    auto run=[&](bool old) {
        if (old) scalar<<<(tree.count-1)/256+1,256>>>(tree,baseline.data());
        else indexFaces(tree,candidate);
    };
    run(true);
    run(false);
    if (baseline.download()!=candidate.download()) throw std::runtime_error("face anchor mismatch");
    cudaEvent_t a,b;
    gpu::check(cudaEventCreate(&a),"start event");
    gpu::check(cudaEventCreate(&b),"stop event");
    const int loops=tree.count<100000 ? 32 : 8;
    for (int r=-4;r<21;++r) {
        float ms[2];
        for (int k=0;k<2;++k) {
            const int method=(k+r+4)%2;
            gpu::check(cudaEventRecord(a),"begin timing");
            for (int i=0;i<loops;++i) run(method==0);
            gpu::check(cudaEventRecord(b),"end timing");
            gpu::check(cudaEventSynchronize(b),"finish timing");
            gpu::check(cudaEventElapsedTime(ms+method,a,b),"read timing");
        }
        if (r>=0) std::cout<<name<<','<<tree.count<<','<<r<<','<<ms[0]/loops<<','<<ms[1]/loops<<'\n';
    }
    gpu::check(cudaEventDestroy(a),"destroy event");
    gpu::check(cudaEventDestroy(b),"destroy event");
}
}

int main(int argc,char** argv) try {
    std::cout<<"case,leaves,repeat,scalar_ms,index_ms\n";
    for (unsigned n:{20u,64u,96u}) {
        const double width=n;
        OcTreeData t({{0,0,0},{width,width,width}},{1,1,1},PeriodicAxes::X|PeriodicAxes::Z);
        compare("roots",t.deviceView());
        const auto d=t.download();
        std::vector<std::uint8_t> marks(d.codes.size());
        for (unsigned i=0;i<marks.size();++i) {
            const auto y=morton::compactBits(d.codes[i]>>1)/unitsPerRoot(t.grid());
            marks[i]=y<2 || y+2>=n;
        }
        gpu::DeviceArray<std::uint8_t> split;
        split.upload(marks);
        t.splitLeaves(split.data());
        t.balance();
        compare("layers",t.deviceView());
    }
    for (int arg=1;arg<argc;++arg) {
        surface::SurfaceData wall(mesh::readVtu(argv[arg]));
        for (auto depth:{6,8}) {
            OcTreeData tree({{-3.6,-2.4,-1.8},{3.6,2.4,1.8}},{.6,.6,.6});
            tree.refineToSurface(wall,depth);
            tree.balance();
            tree.refineCutLayers(wall,1);
            compare(argv[arg],tree.deviceView());
        }
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
