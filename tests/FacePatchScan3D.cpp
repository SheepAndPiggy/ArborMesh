// A one-root-wide strip has n-1 interior faces and 4n+2 domain faces.
// Keep this test linkable with FacePatches3D.cu alone for toolchain checks.
#include "FacePatches3D.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace octree;
using namespace mesh3d;

void verify(FacePatches3D& faces,cudaStream_t stream,unsigned n) {
    GridGeometry grid;
    grid.rootCount[0]=grid.unitCount[0]=n;
    grid.upper[0]=n;
    grid.upper[1]=grid.upper[2]=1.;
    std::vector<MortonCode> keys(n);
    for (unsigned x=0;x<n;++x) keys[x]=morton::encode(x,0,0);
    gpu::DeviceArray<MortonCode> codes;
    codes.upload(keys);
    gpu::DeviceArray<Level> levels(n);
    levels.fillBytes(kBaseLevel);
    gpu::check(cudaStreamSynchronize(nullptr),"prepare strip");
    const auto view=faces.build({codes.data(),levels.data(),nullptr,nullptr,n,grid},stream);
    gpu::check(cudaStreamSynchronize(stream),"finish strip patches");
    if (view.count!=5*n+1) throw std::runtime_error("incorrect strip face count");
    std::vector<FacePatch3D> rows(view.count);
    std::vector<unsigned> first(6ull*n);
    gpu::check(cudaMemcpy(rows.data(),view.patches,rows.size()*sizeof(FacePatch3D),cudaMemcpyDeviceToHost),
               "read strip patches");
    gpu::check(cudaMemcpy(first.data(),view.first,first.size()*sizeof(unsigned),cudaMemcpyDeviceToHost),
               "read strip reverse index");
    for (unsigned i=0;i<n;++i) for (unsigned d=0;d<6;++d) {
        const auto j=first[d*n+i];
        const auto& row=rows.at(j);
        const bool domain=d>=2 || (!d && !i) || (d==1 && i+1==n);
        if (domain) {
            if (row.boundary!=Boundary::Domain || row.neighbor!=missing || row.owner!=i || row.direction!=d)
                throw std::runtime_error("incorrect strip domain face");
        } else {
            const auto k=d ? i : i-1;
            if (row.boundary!=Boundary::Interior || row.owner!=k || row.neighbor!=k+1 ||
                row.direction!=1 || first[n+k]!=j || first[k+1]!=j)
                throw std::runtime_error("incorrect strip interior pair");
        }
    }
    std::cout<<n<<" leaves, "<<view.count<<" faces verified"<<std::endl;
}
} // namespace

int main() try {
    mesh3d::FacePatches3D faces;
    cudaStream_t stream;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create scan test stream");
    // Start at three scan elements. Shrink and grow across tile boundaries.
    for (unsigned n:{500u,1u,255u,256u,257u,511u,512u,513u,8192u,33920u,65536u,262145u})
        verify(faces,stream,n);
    gpu::check(cudaStreamDestroy(stream),"destroy scan test stream");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
