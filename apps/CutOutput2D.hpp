#pragma once
#include "CutFaces2D.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mesh_io {

class CutOutput2D {
    mesh2d::CutFaces2D table_;
    std::vector<unsigned> regions_;
    std::vector<mesh2d::CutFace2D> rows_;
public:
    void readRegions(const std::string& path,std::size_t segments) {
        if (path.empty()) return;
        std::ifstream file(path);
        if (!file) throw std::invalid_argument("cannot read --edge-regions "+path);
        unsigned lineNumber=0;
        for (std::string line;std::getline(file,line);) {
            ++lineNumber;
            std::istringstream row(line.substr(0,line.find('#')));
            std::string token,extra;
            if (!(row>>token)) continue;
            unsigned id;
            const auto end=token.data()+token.size();
            const auto parsed=std::from_chars(token.data(),end,id);
            if (parsed.ec!=std::errc{} || parsed.ptr!=end || (row>>extra))
                throw std::invalid_argument("invalid edge region at line "+std::to_string(lineNumber));
            regions_.push_back(id);
        }
        if (file.bad() || regions_.size()!=segments)
            throw std::invalid_argument("--edge-regions needs one unsigned ID per input segment");
    }

    void save(const std::string& prefix,quadtree::DeviceView tree,mesh2d::SurfaceView ref,
              mesh2d::Pose2D pose={}) {
        const auto v=table_.build(tree,ref,pose);
        rows_.resize(std::min<std::size_t>(v.count,65536));
        std::ofstream out(prefix+"_cut_faces.csv");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.imbue(std::locale::classic());
        out<<std::setprecision(17)<<"cell,input_edge_id,ring_id,region_ids,t0,t1,length,cx,cy\n";
        for (std::size_t start=0;start<v.count;start+=rows_.size()) {
            const auto n=std::min<std::size_t>(v.count-start,rows_.size());
            gpu::check(cudaMemcpy(rows_.data(),v.faces+start,n*sizeof(mesh2d::CutFace2D),
                                  cudaMemcpyDeviceToHost),"read CUT edge fragments");
            for (std::size_t j=0;j<n;++j) {
                const auto& r=rows_[j];
                out<<r.leaf<<','<<r.inputId<<','<<r.ring<<','<<(regions_.empty()?0:regions_.at(r.inputId))
                   <<','<<r.begin<<','<<r.end<<','<<r.length;
                if (r.length>0) out<<','<<r.centroid.x<<','<<r.centroid.y;
                else out<<",,";
                out<<'\n';
            }
        }
        out.close();
    }
};
} // namespace mesh_io
