#include "SurfaceProximity3D.cuh"
#include <cmath>
#include <stdexcept>

namespace surface {
namespace {
template<bool refineEdges>
__global__ void sample(TriangleView3D surface,const mesh::Vec3d* points,unsigned n,
                       SurfaceSample3D* out,QueryOptions3D options,int* hints) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    options.refineSharedEdges=refineEdges;
    const double p[]={points[i].x,points[i].y,points[i].z};
    const auto result=closestSurface(surface,p,options,hints ? hints[i] : -1);
    out[i]=result;
    if (hints) hints[i]=result.triangle;
}
}

void querySurface(TriangleView3D surface,std::span<const mesh::Vec3d> points,
                  std::span<SurfaceSample3D> samples,QueryOptions3D options,
                  std::span<int> hints,cudaStream_t stream) {
    if (points.size()!=samples.size() || points.size()>UINT32_MAX ||
        (!points.empty() && (!points.data() || !samples.data())) ||
        (!hints.empty() && (hints.size()!=points.size() || !hints.data())))
        throw std::invalid_argument("invalid surface query device spans");
    if (!(options.maxDistance>=0. && options.tieDistance>=0. && std::isfinite(options.tieDistance)) ||
        (options.body!=UINT32_MAX && options.body>=surface.bodyCount))
        throw std::invalid_argument("invalid body index, query radius or tie tolerance");
    const auto bvh=surface.bvh;
    if (bvh.triangleCount<0 || (bvh.triangleCount && (!bvh.triangles || !bvh.boxes)) ||
        (bvh.triangleCount>1 && (!bvh.left || !bvh.right)))
        throw std::invalid_argument("incomplete query hierarchy");
    if (points.empty()) return;
    const auto blocks=(points.size()+127)/128;
    auto* hint=hints.empty() ? nullptr : hints.data();
    if (options.refineSharedEdges)
        sample<true><<<blocks,128,0,stream>>>(surface,points.data(),points.size(),samples.data(),options,hint);
    else
        sample<false><<<blocks,128,0,stream>>>(surface,points.data(),points.size(),samples.data(),options,hint);
    gpu::check(cudaGetLastError(),"sample posed surface");
}
} // namespace surface
