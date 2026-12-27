#include "SurfaceMap3D.hpp"

#include <cub/block/block_reduce.cuh>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace surface {
namespace {
using mesh::Vec3d;
constexpr unsigned threads=128;
unsigned blocks(std::size_t n) { return (n+threads-1)/threads; }

__global__ void bindRows(TriangleView3D v,const SurfaceSample3D* samples,unsigned n,
                         VertexStencil3D* rows,unsigned* keys,unsigned* corners,unsigned* invalid) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto& s=samples[i];
    if (unsigned(s.triangle)>=unsigned(v.bvh.triangleCount) || s.inputId>=unsigned(v.bvh.triangleCount) ||
        s.inputId!=proximity_detail::input(v,s.triangle) || s.bodyId!=proximity_detail::owner(v,s.inputId)) {
        atomicMin(invalid,i);
        return;
    }
    const auto f=v.faces[s.inputId];
    VertexStencil3D row{{f.v0,f.v1,f.v2},s.triangle,{}};
    double sum=0;
    for (int j=0;j<3;++j) {
        const double w=s.weights[j];
        if (row.vertex[j]>=v.vertexCount || !(w>=0 && w<=1)) {
            atomicMin(invalid,i);
            return;
        }
        row.weight[j]=w;
        sum+=w;
        keys[3*i+j]=row.vertex[j];
        corners[3*i+j]=3*i+j;
    }
    if (fabs(sum-1.)>32*DBL_EPSILON) atomicMin(invalid,i);
    rows[i]=row;
}

__device__ void add(double& out,double weight,double value) { out+=weight*value; }
__device__ void add(Vec3d& out,double weight,Vec3d value) {
    out.x+=weight*value.x;
    out.y+=weight*value.y;
    out.z+=weight*value.z;
}

__global__ void attachedSites(const TriangleD* surface,const VertexStencil3D* rows,unsigned n,Vec3d* out) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto row=rows[i];
    const auto& tri=surface[row.triangle];
    Vec3d result{};
    for (int k=0;k<3;++k) add(result,row.weight[k],{tri.v[k][0],tri.v[k][1],tri.v[k][2]});
    out[i]=result;
}

template<class T>
__global__ void toSites(const VertexStencil3D* rows,unsigned count,const T* input,T* out) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto row=rows[i];
    T result{};
    for (int k=0;k<3;++k) add(result,row.weight[k],input[row.vertex[k]]);
    out[i]=result;
}

// A cap vertex may receive thousands of sites while most vertices only
// receive a handful. Partition the fixed transpose once, during binding.
constexpr unsigned longRow=64;
struct LongRow {
    const unsigned* offsets;
    __device__ bool operator()(unsigned i) const {return offsets[i+1]-offsets[i]>=longRow;}
};

struct Combine {
    __device__ double operator()(double a,double b) const {return a+b;}
    __device__ Vec3d operator()(Vec3d a,Vec3d b) const {return {a.x+b.x,a.y+b.y,a.z+b.z};}
};

template<class T>
__global__ void reduceRows(const VertexStencil3D* rows,const unsigned* offsets,const unsigned* corners,
                           const unsigned* vertices,const T* input,T* out) {
    using Reduction=cub::BlockReduce<T,threads>;
    __shared__ typename Reduction::TempStorage scratch;
    const auto i=vertices[blockIdx.x];
    T result{};
    for (std::size_t j=std::size_t(offsets[i])+threadIdx.x;j<offsets[i+1];j+=threads) {
        const auto c=corners[j];
        add(result,rows[c/3].weight[c%3],input[c/3]);
    }
    const auto sum=Reduction(scratch).Reduce(result,Combine{});
    if (!threadIdx.x) out[i]=sum;
}

template<class T>
__global__ void toVertices(const VertexStencil3D* rows,const unsigned* offsets,const unsigned* corners,
                           unsigned count,const T* input,T* out) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count || LongRow{offsets}(i)) return;
    T result{};
    for (auto j=offsets[i];j<offsets[i+1];++j) {
        const auto c=corners[j];
        add(result,rows[c/3].weight[c%3],input[c/3]);
    }
    out[i]=result;
}
} // namespace

void SurfaceMap3D::bind(TriangleView3D frame,std::span<const SurfaceSample3D> samples) {
    ready_=false;
    if (samples.empty() || !samples.data() || samples.size()>UINT32_MAX/3 ||
        frame.bvh.triangleCount<=0 || !frame.faces || !frame.vertexCount || frame.vertexCount==UINT32_MAX)
        throw std::invalid_argument("invalid surface topology or attachment list");
    const auto n=samples.size();
    rows_.resizeDiscard(n);
    // Store the long-row indices after the three corner references per
    // site. The bound follows from disjoint rows of at least longRow items.
    corners_.resizeDiscard(3*n+std::min<std::size_t>(frame.vertexCount,3*n/longRow));
    offsets_.resizeDiscard(std::size_t(frame.vertexCount)+1);
    gpu::DeviceArray<unsigned> keys(3*n),invalid(1);
    invalid.fillBytes(0xff);
    bindRows<<<blocks(n),threads>>>(frame,samples.data(),n,rows_.data(),keys.data(),corners_.data(),invalid.data());
    gpu::check(cudaGetLastError(),"bind material sites");
    const auto failure=invalid.download()[0];
    if (failure!=UINT32_MAX)
        throw std::invalid_argument("missing or invalid surface attachment at site "+std::to_string(failure));
    thrust::stable_sort_by_key(thrust::device,keys.data(),keys.data()+3*n,corners_.data());
    const auto index=thrust::counting_iterator<unsigned>(0);
    thrust::lower_bound(thrust::device,keys.data(),keys.data()+3*n,index,index+offsets_.size(),offsets_.data());
    if (corners_.size()>3*n) {
        auto* end=thrust::copy_if(thrust::device,index,index+frame.vertexCount,
                                  corners_.data()+3*n,LongRow{offsets_.data()});
        corners_.resizeDiscard(end-corners_.data());
    }
    vertices_=frame.vertexCount;
    triangles_=frame.bvh.triangleCount;
    ids_=frame.inputIds;
    faces_=frame.faces;
    ready_=true;
}

void SurfaceMap3D::positions(TriangleView3D frame,std::span<Vec3d> sites,cudaStream_t stream) const {
    if (!ready_ || frame.faces!=faces_ || frame.inputIds!=ids_ || frame.vertexCount!=vertices_ ||
        frame.bvh.triangleCount!=triangles_ || !frame.bvh.triangles || sites.size()!=rows_.size() || !sites.data())
        throw std::invalid_argument("wrong topology or position output for surface map");
    attachedSites<<<blocks(sites.size()),threads,0,stream>>>(frame.bvh.triangles,rows_.data(),
                                                          sites.size(),sites.data());
    gpu::check(cudaGetLastError(),"update material sites");
}

template<class T>
void SurfaceMap3D::apply(std::span<const T> input,std::span<T> output,bool reverse,cudaStream_t stream) const {
    if (!ready_ || input.size()!=(reverse ? rows_.size() : vertices_) ||
        output.size()!=(reverse ? vertices_ : rows_.size()) || !input.data() || !output.data())
        throw std::invalid_argument("invalid surface transfer arrays");
    const auto a=reinterpret_cast<std::uintptr_t>(input.data());
    const auto b=reinterpret_cast<std::uintptr_t>(output.data());
    if (a<b ? b-a<input.size_bytes() : a-b<output.size_bytes())
        throw std::invalid_argument("surface transfer arrays overlap");
    if (reverse) {
        const auto entries=3*rows_.size();
        const auto count=corners_.size()-entries;
        if (count<vertices_) {
            toVertices<<<blocks(vertices_),threads,0,stream>>>(rows_.data(),offsets_.data(),corners_.data(),
                                                             vertices_,input.data(),output.data());
            gpu::check(cudaGetLastError(),"sum short surface rows");
        }
        if (!count) return;
        reduceRows<<<count,threads,0,stream>>>(rows_.data(),offsets_.data(),corners_.data(),
                                               corners_.data()+entries,input.data(),output.data());
    } else
        toSites<<<blocks(rows_.size()),threads,0,stream>>>(rows_.data(),rows_.size(),input.data(),output.data());
    gpu::check(cudaGetLastError(),"transfer indexed surface values");
}

void SurfaceMap3D::gather(std::span<const double> x,std::span<double> y,cudaStream_t stream) const {
    apply(x,y,false,stream);
}
void SurfaceMap3D::gather(std::span<const Vec3d> x,std::span<Vec3d> y,cudaStream_t stream) const {
    apply(x,y,false,stream);
}
void SurfaceMap3D::transpose(std::span<const double> x,std::span<double> y,cudaStream_t stream) const {
    apply(x,y,true,stream);
}
void SurfaceMap3D::transpose(std::span<const Vec3d> x,std::span<Vec3d> y,cudaStream_t stream) const {
    apply(x,y,true,stream);
}
} // namespace surface
