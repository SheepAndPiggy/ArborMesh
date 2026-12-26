#include "WallExtension.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace overset::extension {
namespace {
using Vec = mesh::Vec3d;
constexpr unsigned threads=128;
unsigned groups(std::size_t n) { return (n+threads-1)/threads; }
enum : unsigned { Running, Done, Failed };

__device__ inline Vec plus(Vec x, double a, Vec y) {
    return {fma(a,y.x,x.x),fma(a,y.y,x.y),fma(a,y.z,x.z)};
}
__device__ inline double dot(Vec x, Vec y) { return x.x*y.x+x.y*y.y+x.z*y.z; }

// Deterministic order for every solve, including a return to an earlier pose.
__device__ double sum(double value) {
    __shared__ double tmp[threads/32];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for (int s=16;s>0;s/=2) value+=__shfl_down_sync(0xffffffff,value,s);
    if (!lane) tmp[warp]=value;
    __syncthreads();
    if (!warp) {
        value=lane<threads/32 ? tmp[lane] : 0;
        for (int s=16;s>0;s/=2) value+=__shfl_down_sync(0xffffffff,value,s);
    }
    return value;
}

__global__ void setBoundary(const Pin* pins, unsigned count, const Vec* reference, const Vec* wall,
                            Vec* displacement, const Pin* aliases, unsigned aliasesCount,
                            unsigned* invalid) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<aliasesCount) {
        const auto p=wall[aliases[i].master],q=wall[aliases[i].wall];
        if (p.x!=q.x || p.y!=q.y || p.z!=q.z) atomicExch(invalid,1u);
    }
    if (i>=count) return;
    const auto index=pins[i].wall;
    displacement[i]=index==UINT32_MAX ? Vec{} : plus(wall[index],-1.,reference[i]);
}

struct System {
    const Row* rows;
    const unsigned* column;
    const double* weights;
    unsigned count;
    Vec *x,*p,*r,*ap;
    double* partial;
    Solve* status;

    __device__ Vec apply(Row row, const Vec* v) const {
        Vec y=plus({},row.diagonal,v[row.point]);
        for (unsigned j=row.begin;j<row.end;++j) y=plus(y,-weights[j],v[column[j]]);
        return y;
    }
};

__global__ void residual(System s, bool initialize) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if (i<s.count) {
        const Row row=s.rows[i];
        const auto v=plus({},-1.,s.apply(row,s.x));
        const auto z=plus({},1./row.diagonal,v);
        if (initialize) {
            s.r[i]=v;
            s.p[row.point]=z;
        }
        rho=dot(v,z);
    }
    rho=sum(rho);
    if (!threadIdx.x) s.partial[blockIdx.x]=rho;
}

__global__ void multiply(System s) {
    if (s.status->state!=Running) return;
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    double product=0;
    if (i<s.count) {
        const Row row=s.rows[i];
        const Vec v=s.apply(row,s.p);
        s.ap[i]=v;
        product=dot(s.p[row.point],v);
    }
    product=sum(product);
    if (!threadIdx.x) s.partial[blockIdx.x]=product;
}

__global__ void advance(System s) {
    if (s.status->state!=Running) return;
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if (i<s.count) {
        const Row row=s.rows[i];
        const double alpha=s.status->alpha;
        s.x[row.point]=plus(s.x[row.point],alpha,s.p[row.point]);
        const auto r=plus(s.r[i],-alpha,s.ap[i]);
        s.r[i]=r;
        rho=dot(r,r)/row.diagonal;
    }
    rho=sum(rho);
    if (!threadIdx.x) s.partial[blockIdx.x]=rho;
}

__global__ void direction(System s) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=s.count || s.status->state!=Running) return;
    const Row row=s.rows[i];
    s.p[row.point]=plus(plus({},1./row.diagonal,s.r[i]),s.status->beta,s.p[row.point]);
}

enum Reduction { Init, Curvature, Step, Check };
__global__ void reduce(System s, unsigned n, Reduction op) {
    auto& a=*s.status;
    if (op!=Check && a.state!=Running) return;
    double value=0;
    for (unsigned i=threadIdx.x;i<n;i+=blockDim.x) value+=s.partial[i];
    value=sum(value);
    if (threadIdx.x) return;
    if (!isfinite(value) || value<0) { a.state=Failed; return; }
    if (op==Init) {
        a.initial=a.rho=value;
        if (value==0) a.state=Done;
    } else if (op==Curvature) {
        if (value==0) a.state=Failed;
        else a.alpha=a.rho/value;
    } else if (op==Step) {
        ++a.iterations;
        a.beta=value/a.rho;
        a.rho=value;
        if (value<=a.initial*1.e-22) a.state=Done;
    } else {
        a.rho=value;
        a.state=value<=a.initial*1.e-18 ? Done : Failed;
    }
}
} // namespace

Solve Extension::solve(const mesh::Vec3d* reference, const mesh::Vec3d* wall) {
    invalid_.fillBytes(0);
    setBoundary<<<groups(std::max(pins_.size(),aliases_.size())),threads>>>(pins_.data(),pins_.size(),
        reference,wall,displacement_.data(),aliases_.data(),aliases_.size(),invalid_.data());
    gpu::check(cudaGetLastError(),"set moving wall boundary");
    if (!aliases_.empty() && invalid_.download().front())
        throw std::invalid_argument("coincident wall vertices have inconsistent displacements");
    if (rows_.empty()) return {};

    const auto blocks=groups(rows_.size());
    partial_.resizeDiscard(blocks);
    solve_.fillBytes(0);
    const System s{rows_.data(),column_.data(),weights_.data(),unsigned(rows_.size()),
                   displacement_.data(),direction_.data(),residual_.data(),product_.data(),
                   partial_.data(),solve_.data()};
    residual<<<blocks,threads>>>(s,true);
    reduce<<<1,threads>>>(s,blocks,Init);
    gpu::check(cudaGetLastError(),"initialize volume displacement solve");
    // Host reads one status every batch, with no vector downloads.
    for (unsigned batch=0;batch<512;++batch) {
        for (unsigned j=0;j<16;++j) {
            multiply<<<blocks,threads>>>(s);
            reduce<<<1,threads>>>(s,blocks,Curvature);
            advance<<<blocks,threads>>>(s);
            reduce<<<1,threads>>>(s,blocks,Step);
            direction<<<blocks,threads>>>(s);
        }
        gpu::check(cudaGetLastError(),"propagate wall displacement");
        const auto status=solve_.download().front();
        if (status.state==Failed) throw std::runtime_error("invalid displacement system or numeric breakdown");
        if (status.state==Done) {
            residual<<<blocks,threads>>>(s,false);
            reduce<<<1,threads>>>(s,blocks,Check);
            gpu::check(cudaGetLastError(),"verify displacement residual");
            const auto result=solve_.download().front();
            if (result.state!=Done) throw std::runtime_error("large true residual in displacement solve");
            return result;
        }
    }
    throw std::runtime_error("volume displacement did not converge in 8192 iterations");
}
} // namespace overset::extension
