#pragma once
#include "CutFaces3D.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>

namespace motion_io {
struct CutRecord {
    mesh3d::CutFace3D face;
    mesh3d::FaceMeasure3D fragment;
};

static __global__ void measureCuts(octree::OcTreeDeviceView tree,surface::TriangleView3D wall,
                                   const mesh3d::CutFace3D* faces,unsigned n,CutRecord* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]={faces[i],faces[i].measure(tree,wall)};
}

class CutOutput3D {
    mesh3d::CutFaces3D table_;
    gpu::DeviceArray<CutRecord> buffer_;
    std::vector<CutRecord> host_;
public:
    void save(const std::filesystem::path& path,octree::OcTreeDeviceView tree,
              surface::TriangleView3D wall,const mesh::Attributes& tags) {
        const std::size_t n=wall.bvh.triangleCount;
        if (tags.region_ids.size()!=n || tags.source_face_ids.size()!=n)
            throw std::invalid_argument("missing input labels for CUT triangles");
        const auto view=table_.build(tree,wall);
        const auto batch=std::min<std::size_t>(65536,view.count);
        buffer_.resizeDiscard(batch);
        host_.resize(batch);
        std::ofstream file(path);
        if (!file) throw std::runtime_error("cannot create CUT table "+path.string());
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.imbue(std::locale::classic());
        file<<std::setprecision(17)
            <<"cell,input_face_id,body_id,region_ids,source_face_ids,area,cx,cy,cz\n";
        for (std::size_t start=0;start<view.count;start+=batch) {
            const auto count=std::min<std::size_t>(batch,view.count-start);
            measureCuts<<<(count+127)/128,128>>>(tree,wall,view.faces+start,count,buffer_.data());
            gpu::check(cudaGetLastError(),"measure CUT fragments");
            gpu::check(cudaMemcpy(host_.data(),buffer_.data(),count*sizeof(CutRecord),cudaMemcpyDeviceToHost),
                       "read CUT fragments");
            for (std::size_t i=0;i<count;++i) {
                const auto& [f,p]=host_[i];
                const auto c=p.centroid;
                if (!std::isfinite(p.area) || !std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z))
                    throw std::runtime_error("invalid CUT fragment at leaf "+std::to_string(f.leaf));
                file<<f.leaf<<','<<f.inputId<<','<<f.bodyId<<','<<tags.region_ids[f.inputId]<<','
                    <<tags.source_face_ids[f.inputId]<<','<<p.area;
                if (p.area>0) file<<','<<c.x<<','<<c.y<<','<<c.z;
                else file<<",,,";
                file<<'\n';
            }
        }
        file.close();
    }
};
} // namespace motion_io
