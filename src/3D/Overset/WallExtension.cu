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

__global__ void residual(System s, bool initialize, Mode* candidate) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if (i<s.count) {
        const Row row=s.rows[i];
        const auto v=plus({},-1.,s.apply(row,s.x));
        const auto z=plus({},1./row.diagonal,v);
        if (initialize) {
            s.r[i]=v;
            s.p[row.point]=z;
            if (candidate) candidate[i]={v,s.x[row.point]};
        }
        rho=dot(v,z);
    }
    rho=sum(rho);
    if (!threadIdx.x) s.partial[blockIdx.x]=rho;
}

// D^{-1}-orthogonal projection of the new RHS onto previous independent
// residuals. Initializing s.p with D^{-1}b avoids a second division here.
__global__ void projection(System s, const Mode* basis) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x, k=blockIdx.y;
    double value=0;
    if (i<s.count) value=dot(basis[std::size_t(k)*s.count+i].rhs,s.p[s.rows[i].point]);
    value=sum(value);
    if (!threadIdx.x) s.partial[k*gridDim.x+blockIdx.x]=value;
}

__global__ void coefficients(System s, unsigned blocks) {
    double value=0;
    for (unsigned j=threadIdx.x;j<blocks;j+=threads) value+=s.partial[blockIdx.x*blocks+j];
    value=sum(value);
    if (!threadIdx.x) s.status->coefficient[blockIdx.x]=value;
}

__global__ void predict(System s, const Mode* basis, unsigned rank, Mode* candidate) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if (i<s.count) {
        const auto row=s.rows[i];
        Vec value=s.x[row.point], r=s.r[i];
        for (unsigned k=0;k<rank;++k) {
            const auto mode=basis[std::size_t(k)*s.count+i];
            const double c=s.status->coefficient[k];
            value=plus(value,c,mode.solution);
            r=plus(r,-c,mode.rhs);
        }
        const auto z=plus({},1./row.diagonal,r);
        s.x[row.point]=value;
        s.r[i]=r;
        s.p[row.point]=z;
        rho=dot(r,z);
        if (candidate) candidate[i]={r,value};
    }
    rho=sum(rho);
    if (!threadIdx.x) s.partial[blockIdx.x]=rho;
}

__global__ void storeCorrection(System s, Mode* candidate, double scale) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=s.count) return;
    auto& mode=candidate[i];
    mode.solution=plus({},scale,plus(s.x[s.rows[i].point],-1.,mode.solution));
    mode.rhs=plus({},scale,mode.rhs);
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

enum Reduction { Init, Projected, Curvature, Step, Check };
__global__ void reduce(System s, unsigned n, Reduction op) {
    auto& a=*s.status;
    if (op!=Check && a.state!=Running) return;
    double value=0;
    for (unsigned i=threadIdx.x;i<n;i+=blockDim.x) value+=s.partial[i];
    value=sum(value);
    if (threadIdx.x) return;
    if (!isfinite(value) || value<0) { a.state=Failed; return; }
    if (op==Init) {
        a.initial=a.start=a.rho=value;
        if (value==0) a.state=Done;
    } else if (op==Projected) {
        a.start=a.rho=value;
        if (value<=a.initial*1.e-20) a.state=Done;
        else if (value>a.initial*1.01) a.state=Failed;
    } else if (op==Curvature) {
        if (value==0) a.state=Failed;
        else a.alpha=a.rho/value;
    } else if (op==Step) {
        ++a.iterations;
        a.beta=value/a.rho;
        a.rho=value;
        // Normalize each learned residual before keeping it. Solving to
        // the *original* RHS tolerance would amplify its error on storage.
        if (value<=a.start*1.e-22) a.state=Done;
    } else {
        a.rho=value;
        a.state=value<=a.initial*1.e-18 ? Done : Failed;
    }
}
} // namespace

Solve Extension::solve(const mesh::Vec3d* reference, const mesh::Vec3d* wall) {
    auto status=run(reference,wall);
    if (status.state==Failed && rank_) {
        // A bad projection must never compromise the cold solver.
        rank_=0;
        status=run(reference,wall);
    }
    if (status.state==Failed)
        throw std::runtime_error("volume displacement breakdown or excessive true residual");
    return status;
}

Solve Extension::run(const mesh::Vec3d* reference, const mesh::Vec3d* wall) {
    invalid_.fillBytes(0);
    setBoundary<<<groups(std::max(pins_.size(),aliases_.size())),threads>>>(pins_.data(),pins_.size(),
        reference,wall,displacement_.data(),aliases_.data(),aliases_.size(),invalid_.data());
    gpu::check(cudaGetLastError(),"set moving wall boundary");
    if (!aliases_.empty() && invalid_.download().front())
        throw std::invalid_argument("coincident wall vertices have inconsistent displacements");
    if (rows_.empty()) return {};

    const auto blocks=groups(rows_.size());
    partial_.resizeDiscard(blocks*std::max(1u,rank_));
    solve_.fillBytes(0);
    const System s{rows_.data(),column_.data(),weights_.data(),unsigned(rows_.size()),
                   displacement_.data(),direction_.data(),residual_.data(),product_.data(),
                   partial_.data(),solve_.data()};
    auto* candidate=rank_<capacity_ ? history_.data()+rank_*rows_.size() : nullptr;
    residual<<<blocks,threads>>>(s,true,rank_ ? nullptr : candidate);
    reduce<<<1,threads>>>(s,blocks,Init);
    gpu::check(cudaGetLastError(),"initialize volume displacement solve");
    if (rank_) {
        // Orthogonalize the RHS itself twice. Using b-A*x here would carry
        // previous solve errors into nearly dependent new basis vectors.
        // A fresh b-A*x check is mandatory before accepting any result.
        for (int pass=0;pass<2;++pass) {
            projection<<<dim3(blocks,rank_),threads>>>(s,history_.data());
            coefficients<<<rank_,threads>>>(s,blocks);
            predict<<<blocks,threads>>>(s,history_.data(),rank_,candidate);
        }
        reduce<<<1,threads>>>(s,blocks,Projected);
        gpu::check(cudaGetLastError(),"project volume displacement");
        const auto start=solve_.download().front();
        if (start.state==Failed) return start;
        if (start.state==Done) {
            residual<<<blocks,threads>>>(s,false,nullptr);
            reduce<<<1,threads>>>(s,blocks,Check);
            gpu::check(cudaGetLastError(),"verify projected displacement");
            return solve_.download().front();
        }
    }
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
        if (status.state==Failed) return status;
        if (status.state==Done) {
            residual<<<blocks,threads>>>(s,false,nullptr);
            reduce<<<1,threads>>>(s,blocks,Check);
            gpu::check(cudaGetLastError(),"verify displacement residual");
            const auto result=solve_.download().front();
            // Do not amplify cancellation in nearly dependent directions.
            if (candidate && result.state==Done && result.start>result.initial*1.e-6) {
                storeCorrection<<<blocks,threads>>>(s,candidate,1./std::sqrt(result.start));
                gpu::check(cudaGetLastError(),"cache independent volume displacement");
                ++rank_;
            }
            return result;
        }
    }
    if (!rank_) throw std::runtime_error("volume displacement did not converge in 8192 iterations");
    Solve failed{};
    failed.state=Failed;
    return failed;
}
} // namespace overset::extension
