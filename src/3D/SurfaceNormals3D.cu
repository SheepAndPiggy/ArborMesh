#include "SurfaceNormals3D.hpp"

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <stdexcept>

namespace surface {
namespace {
constexpr unsigned threads=128;
unsigned groups(std::size_t n) { return unsigned((n+threads-1)/threads); }

__device__ unsigned vertex(mesh::Triangle t,unsigned c) {
    return c==0 ? t.v0 : c==1 ? t.v1 : t.v2;
}

__global__ void indexEdges(const mesh::Triangle* faces,unsigned n,unsigned vertices,
                           const unsigned* ids,unsigned* inverse,
                           std::uint64_t* keys,unsigned* entries,unsigned* status) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (i<n/3) {
        const unsigned input=ids ? ids[i] : i;
        if (input>=n/3 || atomicExch(inverse+input,i)!=UINT32_MAX) atomicOr(status,4u);
    }
    const auto tri=faces[i/3];
    const auto a=vertex(tri,i%3),b=vertex(tri,(i+1)%3);
    if (a>=vertices || a==b) atomicOr(status,4u);
    keys[i]=(std::uint64_t(min(a,b))<<32)|max(a,b);
    entries[i]=i;
}

__global__ void pairEdges(const mesh::Triangle* faces,unsigned n,const std::uint64_t* keys,
                          const unsigned* entries,int* neighbor,unsigned* status) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto k=keys[i];
    const auto j=entries[i];
    const bool prev=i && keys[i-1]==k, next=i+1<n && keys[i+1]==k;
    if (!prev && !next) {
        neighbor[j]=-1;
        atomicOr(status,1u);
        return;
    }
    const auto other=entries[prev ? i-1 : i+1];
    if ((prev && next) || (i>=2 && keys[i-2]==k) || (i+2<n && keys[i+2]==k) ||
        vertex(faces[j/3],j%3)==vertex(faces[other/3],other%3)) {
        neighbor[j]=-2;
        atomicOr(status,2u);
    } else neighbor[j]=int(other/3);
}

__global__ void indexCorners(const mesh::Triangle* faces,unsigned n,unsigned* keys,unsigned* fan) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        keys[i]=vertex(faces[i/3],i%3);
        fan[i]=i;
    }
}

__device__ double difference(double a,double b,double c,double d) {
    const double rounded=__dmul_rn(c,d);
    return fma(a,b,-rounded)+fma(-c,d,rounded);
}

__global__ void faceNormals(TriangleView3D view,NormalD* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=unsigned(view.bvh.triangleCount)) return;
    const auto& t=view.bvh.triangles[i];
    double u[3],v[3];
    for (int k=0;k<3;++k) {
        u[k]=t.v[1][k]-t.v[0][k];
        v[k]=t.v[2][k]-t.v[0][k];
    }
    NormalD normal{};
    double d=0;
    for (int k=0;k<3;++k) {
        int a=(k+1)%3,b=(k+2)%3;
        normal.v[k]=difference(u[a],v[b],u[b],v[a]);
        d+=normal.v[k]*normal.v[k];
    }
    const double r=d>0 ? 1./sqrt(d) : 0.;
    for (auto& x:normal.v) x*=r;
    out[i]=normal;
}

// Evaluate each corner once, in parallel even at high-valence vertices.
// Until gatherPseudo runs, the pseudo-normal output is scratch. Each
// triangle has six triples, enough for three (normal, angle) records
// packed in fan order. No extra allocation or floating atomics.
__global__ void prepareFans(unsigned n,const unsigned* fans,const unsigned* inverse,
                            const TriangleD* t,const NormalD* normals,PseudoNormalsD* work) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    const unsigned f=inverse[fans[j]/3], a=fans[j]%3;
    double u[3],v[3],dot=0,area=0;
    for (int k=0;k<3;++k) {
        u[k]=t[f].v[(a+1)%3][k]-t[f].v[a][k];
        v[k]=t[f].v[(a+2)%3][k]-t[f].v[a][k];
        dot+=u[k]*v[k];
    }
    for (int k=0;k<3;++k) {
        const double c=u[k]*v[(k+1)%3]-u[(k+1)%3]*v[k];
        area+=c*c;
    }
    const double angle=atan2(sqrt(area),dot);
    double* slot=work[j/3].n[2*(j%3)];
    for (int k=0;k<3;++k) slot[k]=normals[f].v[k];
    work[j/3].n[2*(j%3)+1][0]=angle;
}

// Repeat the exact input-order accumulation after parallel angle evaluation.
__global__ void vertexNormals(unsigned n,const unsigned* offsets,const PseudoNormalsD* work,
                              NormalD* result) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    NormalD x{};
    for (unsigned j=offsets[i];j<offsets[i+1];++j) {
        const auto* normal=work[j/3].n[2*(j%3)];
        const double angle=work[j/3].n[2*(j%3)+1][0];
        for (int k=0;k<3;++k) x.v[k]+=angle*normal[k];
    }
    result[i]=x;
}

__global__ void gatherPseudo(TriangleView3D view,const int* neighbor,const unsigned* inverse,
                             const NormalD* faces,const NormalD* vertices,PseudoNormalsD* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=unsigned(view.bvh.triangleCount)) return;
    const unsigned input=view.inputIds ? view.inputIds[i] : i;
    const auto t=view.faces[input];
    constexpr int edges[]={FeatureEdgeAB,FeatureEdgeBC,FeatureEdgeAC};
    for (int j=0;j<3;++j) {
        const int other=neighbor[3*input+j];
        const auto v=vertices[vertex(t,j)];
        for (int k=0;k<3;++k) {
            out[i].n[j][k]=v.v[k];
            out[i].n[edges[j]][k]=faces[i].v[k]+(other<0 ? 0. : faces[inverse[other]].v[k]);
        }
    }
}
} // namespace

void NormalCache3D::build(TriangleView3D frame) {
    const auto n=unsigned(frame.bvh.triangleCount);
    if (n>UINT32_MAX/3 || frame.vertexCount==UINT32_MAX)
        throw std::length_error("surface connectivity exceeds 32 bit indexing");
    const auto m=3*n;
    adjacent_.resizeDiscard(m);
    inverse_.resizeDiscard(n);
    inverse_.fillBytes(0xff);
    fans_.resizeDiscard(m);
    gpu::DeviceArray<unsigned> status(1);
    status.fillBytes(0);
    {
        gpu::DeviceArray<std::uint64_t> keys(m);
        indexEdges<<<groups(m),threads>>>(frame.faces,m,frame.vertexCount,frame.inputIds,inverse_.data(),
                                          keys.data(),fans_.data(),status.data());
        gpu::check(cudaGetLastError(),"index surface sides");
        thrust::sort_by_key(thrust::device,keys.data(),keys.data()+m,fans_.data());
        pairEdges<<<groups(m),threads>>>(frame.faces,m,keys.data(),fans_.data(),adjacent_.data(),status.data());
        gpu::check(cudaGetLastError(),"pair indexed surface edges");
    }
    const auto bits=status.download()[0];
    if (bits&4) throw std::invalid_argument("invalid face permutation, corner or vertex index");
    orientation_=(bits&2) ? Orientation3D::Inconsistent :
                 (bits&1) ? Orientation3D::Open : Orientation3D::Closed;
    gpu::DeviceArray<unsigned> keys(m);
    indexCorners<<<groups(m),threads>>>(frame.faces,m,keys.data(),fans_.data());
    gpu::check(cudaGetLastError(),"index surface corners");
    thrust::stable_sort_by_key(thrust::device,keys.data(),keys.data()+m,fans_.data());
    offsets_.resizeDiscard(frame.vertexCount+1);
    const auto ids=thrust::counting_iterator<unsigned>(0);
    thrust::lower_bound(thrust::device,keys.data(),keys.data()+m,ids,ids+offsets_.size(),offsets_.data());
    normals_.resizeDiscard(n);
    vertex_.resizeDiscard(frame.vertexCount);
    pseudo_.resizeDiscard(n);
    faces_=frame.faces;
    ids_=frame.inputIds;
}

TriangleView3D NormalCache3D::orient(TriangleView3D frame) {
    const auto n=frame.bvh.triangleCount;
    if (n<=0 || !frame.bvh.triangles || !frame.faces || !frame.vertexCount)
        throw std::invalid_argument("missing indexed surface");
    if (!faces_) build(frame);
    if (faces_!=frame.faces || ids_!=frame.inputIds ||
        inverse_.size()!=std::size_t(n) || vertex_.size()!=frame.vertexCount)
        throw std::invalid_argument("normal cache belongs to another topology");
    if (!revision_ || revision_!=frame.revision || pose_!=frame.bvh.triangles) {
        faceNormals<<<groups(n),threads>>>(frame,normals_.data());
        gpu::check(cudaGetLastError(),"update triangle normals");
        prepareFans<<<groups(3ull*n),threads>>>(3u*n,fans_.data(),inverse_.data(),frame.bvh.triangles,
                                                normals_.data(),pseudo_.data());
        gpu::check(cudaGetLastError(),"compute corner angles");
        vertexNormals<<<groups(frame.vertexCount),threads>>>(frame.vertexCount,offsets_.data(),
                                                             pseudo_.data(),vertex_.data());
        gpu::check(cudaGetLastError(),"update angle-weighted vertex normals");
        gatherPseudo<<<groups(n),threads>>>(frame,adjacent_.data(),inverse_.data(),normals_.data(),
                                             vertex_.data(),pseudo_.data());
        gpu::check(cudaGetLastError(),"update feature normals");
        revision_=frame.revision;
        pose_=frame.bvh.triangles;
    }
    frame.bvh.normals=normals_.data();
    frame.bvh.pseudoNormals=pseudo_.data();
    frame.adjacent=adjacent_.data();
    frame.orientation=orientation_;
    return frame;
}
} // namespace surface
