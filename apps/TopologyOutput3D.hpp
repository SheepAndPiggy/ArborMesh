#pragma once
#include "LeafMap3D.hpp"
#include "PeriodicPairs3D.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <span>
#include <vector>

namespace motion_io {

// Sidecars are built only at export points. The persistent CUDA interface
// uses complete background leaf IDs, while OverSet VTU omits holes.
class TopologyOutput3D {
    using Active=std::span<const unsigned>;
    using Cell=std::int64_t;
    using Tree=octree::OcTreeDeviceView;
    mesh3d::PeriodicPairs3D table_;
    mesh3d::LeafMap3D map_;
    std::vector<mesh3d::PeriodicPair3D> pairs_;
    std::vector<unsigned> previous_;
    std::size_t previousFrame_=0;
    bool ready_=false;

    static std::ofstream output(const std::filesystem::path& path) {
        std::ofstream file(path);
        if (!file) throw std::runtime_error("cannot open topology table "+path.string());
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.imbue(std::locale::classic());
        file<<std::setprecision(17);
        return file;
    }

    static std::vector<unsigned> read(const unsigned* p,unsigned n) {
        std::vector<unsigned> data;
        if (p) {
            data.resize(std::size_t(n)+1);
            gpu::check(cudaMemcpy(data.data(),p,data.size()*sizeof(unsigned),cudaMemcpyDeviceToHost),
                       "download leaf mapping");
        }
        return data;
    }

public:
    std::size_t periodic(const std::filesystem::path& path,Tree tree,Active active={},bool fixed=false) {
        if (!fixed || pairs_.empty()) {
            const auto device=table_.build(tree);
            pairs_.resize(device.size());
            if (!pairs_.empty())
                gpu::check(cudaMemcpy(pairs_.data(),device.data(),device.size_bytes(),cudaMemcpyDeviceToHost),
                           "download periodic pairs");
        }
        auto file=output(path);
        const auto cell=[&](unsigned leaf)->Cell {
            if (!tree.grid.overset) return leaf;
            const auto it=std::lower_bound(active.begin(),active.end(),leaf);
            return it!=active.end() && *it==leaf ? it-active.begin() : -1;
        };
        file<<"axis,low_leaf,high_leaf,low_cell,high_cell,low_side,high_side,low_part,high_part,period\n";
        for (const auto& p:pairs_)
            file<<"xyz"[p.axis]<<','<<p.low<<','<<p.high<<','<<cell(p.low)<<','<<cell(p.high)
                <<','<<p.lowSide()<<','<<p.highSide()<<','<<unsigned(p.lowPart)<<','<<unsigned(p.highPart)
                <<','<<p.period(tree.grid)<<'\n';
        file.close();
        return pairs_.size();
    }

    // Each record is one run of consecutive intersections. For refinement
    // the old index stays fixed, for coarsening the new one stays fixed.
    void transition(const std::filesystem::path& path,std::size_t frame,Tree tree,Active active,bool fixed,
                    const mesh3d::LeafMapView3D* tracked=nullptr) {
        using namespace mesh3d;
        if (!ready_) {
            if (!fixed && !tracked) map_.capture(tree);
            ready_=true;
        } else {
            auto view=tracked ? *tracked : fixed ? LeafMapView3D::identity(tree.count) : map_.advance(tree);
            if (!view.oldCount || view.newCount!=tree.count)
                throw std::logic_error("missing transition between exported frames");
            auto f=read(view.oldToNew,view.oldCount),r=read(view.newToOld,view.newCount);
            view.oldToNew=f.empty() ? nullptr : f.data();
            view.newToOld=r.empty() ? nullptr : r.data();
            auto file=output(path);
            file<<"old_frame,new_frame,old_leaf,new_leaf,old_cell,new_cell,count,change\n";
            struct Run {
                unsigned from=0,to=0;
                Cell oldCell=-1,newCell=-1;
                unsigned count=0;
                LeafChange change=LeafChange::Invalid;
            } run;
            const auto flush=[&] {
                if (!run.count) return;
                const auto name=run.change==LeafChange::Unchanged ? "unchanged" :
                                run.change==LeafChange::Refined ? "refined" : "coarsened";
                file<<previousFrame_<<','<<frame<<','<<run.from<<','<<run.to<<','<<run.oldCell<<','
                    <<run.newCell<<','<<run.count<<','<<name<<'\n';
            };
            const auto cell=[&](unsigned leaf,Active ids,std::size_t& pos)->Cell {
                if (!tree.grid.overset) return leaf;
                while (pos<ids.size() && ids[pos]<leaf) ++pos;
                return pos<ids.size() && ids[pos]==leaf ? Cell(pos) : -1;
            };
            std::size_t oldPos=0,newPos=0;
            if (fixed && !tree.grid.overset) run={0,0,0,0,tree.count,LeafChange::Unchanged};
            else for (unsigned i=0;i<view.oldCount;++i) {
                const auto row=view.newForOld(i);
                const auto oldCell=cell(i,previous_,oldPos);
                for (unsigned j=row.begin;j<row.end;++j) {
                    const auto newCell=cell(j,active,newPos);
                    const auto di=row.change==LeafChange::Refined ? 0u : run.count;
                    const auto dj=row.change==LeafChange::Coarsened ? 0u : run.count;
                    if (row.change==run.change && run.from+di==i && run.to+dj==j &&
                        (run.oldCell<0 ? -1 : run.oldCell+di)==oldCell &&
                        (run.newCell<0 ? -1 : run.newCell+dj)==newCell) ++run.count;
                    else {
                        flush();
                        run={i,j,oldCell,newCell,1,row.change};
                    }
                }
            }
            flush();
            file.close();
        }
        if (tree.grid.overset) previous_.assign(active.begin(),active.end());
        previousFrame_=frame;
    }
};
} // namespace motion_io
