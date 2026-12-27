#include "VertexMotion.cuh"
#include <algorithm>
#include <math_constants.h>
#include <stdexcept>

namespace octree {
namespace {
constexpr unsigned threads = 256;

template<class Summary>
__global__ void measure(const mesh::Vec3d* points, const mesh::Vec3d* last,
                        const unsigned* offsets, Summary* output) {
    const unsigned t=threadIdx.x, b=blockIdx.x;
    __shared__ Summary scratch[threads];
    Summary value{};
    for (int a=0;a<3;++a) {
        value.box.lo[a]=CUDART_INF;
        value.box.hi[a]=-CUDART_INF;
    }
    value.changed=!last;
    for (std::size_t i=std::size_t(offsets[b])+t;i<offsets[b+1];i+=threads) {
        const auto p=points[i];
        const double v[]={p.x,p.y,p.z};
        for (int a=0;a<3;++a) {
            if (!isfinite(v[a])) value.invalid=1;
            value.box.lo[a]=fmin(value.box.lo[a],v[a]);
            value.box.hi[a]=fmax(value.box.hi[a],v[a]);
        }
        if (last && (p.x!=last[i].x || p.y!=last[i].y || p.z!=last[i].z)) value.changed=1;
    }
    scratch[t]=value;
    for (unsigned step=threads/2;step;step/=2) {
        __syncthreads();
        if (t<step) {
            auto& a=scratch[t];
            const auto& r=scratch[t+step];
            for (int k=0;k<3;++k) {
                a.box.lo[k]=fmin(a.box.lo[k],r.box.lo[k]);
                a.box.hi[k]=fmax(a.box.hi[k],r.box.hi[k]);
            }
            a.invalid |= r.invalid;
            a.changed |= r.changed;
        }
    }
    if (!t) output[b]=scratch[0];
}
} // namespace

void VertexMotion::addBody(const mesh::Geometry& wall, const mesh::Geometry* top) {
    const unsigned start=offsets_.back();
    if (wall.positions.empty() || wall.positions.size()>UINT32_MAX-start)
        throw std::invalid_argument("invalid number of moving wall points");
    offsets_.push_back(start+wall.positions.size());
    for (auto [a,b,c]:wall.triangles) {
        if (std::max({a,b,c})>=wall.positions.size()) throw std::invalid_argument("invalid wall connectivity");
        topology_.push_back({start+a,start+b,start+c});
    }
    if (top) {
        surface::BoxD box{};
        bool first=true;
        for (auto p:top->positions) {
            const double v[]={p.x,p.y,p.z};
            for (int k=0;k<3;++k) {
                box.lo[k]=first ? v[k] : std::min(box.lo[k],v[k]);
                box.hi[k]=first ? v[k] : std::max(box.hi[k],v[k]);
            }
            first=false;
        }
        if (first) throw std::invalid_argument("empty Top");
        topBounds_.push_back(box);
    }
}

const mesh::Vec3d* VertexMotion::load(std::span<const VertexFrame3D> frames,bool compare,bool allowDirect) {
    if (frames.size()+1!=offsets_.size()) throw std::invalid_argument("one vertex array required per body");
    for (std::size_t i=0;i<frames.size();++i) {
        if (!frames[i].points.data() || frames[i].points.size()!=offsets_[i+1]-offsets_[i])
            throw std::invalid_argument("wrong wall vertex count on body "+std::to_string(i+1));
    }
    if (allowDirect && !compare && frames.size()==1 && frames.front().memory==VertexMemory::Device) {
        connectivity();
        poses.assign(1,frames.front().pose);
        previousValid_=false;
        return frames.front().points.data();
    }
    if (starts_.empty()) {
        connectivity();
        starts_.upload(offsets_);
        summary_.resizeDiscard(frames.size());
        poses.resize(frames.size());
        bounds.resize(frames.size());
        changed.resize(frames.size());
    }
    const bool diff=compare && previousValid_;
    previousValid_=false;
    if (diff) points_.swap(last_);
    points_.resizeDiscard(offsets_.back());
    for (std::size_t i=0;i<frames.size();++i) {
        const auto& f=frames[i];
        poses[i]=f.pose;
        gpu::check(cudaMemcpy(points_.data()+offsets_[i],f.points.data(),f.points.size_bytes(),
            f.memory==VertexMemory::Device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice),
            "stage moving wall points");
    }
    measure<<<frames.size(),threads>>>(points_.data(),diff ? last_.data() : nullptr,starts_.data(),summary_.data());
    gpu::check(cudaGetLastError(),"check vertex motion and bounds");
    const auto summary=summary_.download();
    for (std::size_t i=0;i<frames.size();++i) {
        if (summary[i].invalid)
            throw std::invalid_argument("non-finite moving vertex on body "+std::to_string(i+1));
        bounds[i]=summary[i].box;
        changed[i]=summary[i].changed;
        if (!topBounds_.empty()) {
            for (int a=0;a<3;++a) {
                bounds[i].lo[a]=std::min(bounds[i].lo[a],topBounds_[i].lo[a]);
                bounds[i].hi[a]=std::max(bounds[i].hi[a],topBounds_[i].hi[a]);
            }
        }
    }
    return nullptr;
}
} // namespace octree
