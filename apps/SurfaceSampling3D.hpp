#pragma once
#include "SurfaceOutput3D.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace motion_io {

// Keep every published prefix readable if a later frame fails.
class Collection {
    std::ofstream out_;
    void publish() {
        const auto next=out_.tellp();
        out_ << "</Collection>\n</VTKFile>\n";
        out_.flush();
        out_.seekp(next);
    }
public:
    explicit Collection(const std::filesystem::path& path) : out_(path) {
        out_.exceptions(std::ios::badbit | std::ios::failbit);
        out_ << std::setprecision(17) << "<VTKFile type=\"Collection\" version=\"0.1\" "
                "byte_order=\"LittleEndian\">\n<Collection>\n";
        publish();
    }
    void add(double time,const std::string& filename) {
        out_ << "<DataSet timestep=\"" << time << "\" part=\"0\" file=\"" << filename << "\"/>\n";
        publish();
    }
    void close() {out_.close();}
};

class Sampling3D {
    gpu::DeviceArray<octree::PointTarget3D> targets_;
    gpu::DeviceArray<mesh::Vec3d> points_;
    gpu::DeviceArray<surface::SurfaceSample3D> hits_;
    gpu::DeviceArray<int> hints_;
public:
    octree::Refinement3D requests;
    bool refine=false;

    void setup(const std::string& path,std::span<const octree::DistanceBand3D> bands,unsigned budget) {
        requests.setBands(bands);
        requests.setLeafBudget(budget);
        refine=!bands.empty();
        if (path.empty()) return;
        std::ifstream in(path);
        if (!in) throw std::invalid_argument("cannot read --sample-points "+path);
        std::vector<octree::PointTarget3D> targets;
        std::vector<mesh::Vec3d> points;
        std::string line;
        unsigned lineNo=0;
        while (std::getline(in,line)) {
            ++lineNo;
            std::istringstream row(line.substr(0,line.find('#')));
            std::array<double,5> v{};
            unsigned n=0;
            const auto invalid=[&] {
                return std::invalid_argument("invalid --sample-points line "+std::to_string(lineNo)+
                                             ", expected x y z [level [maxEdge]]");
            };
            for (std::string token;row>>token;) {
                if (n==v.size()) throw invalid();
                std::istringstream value(token);
                if (!(value>>v[n]) || !value.eof() || !std::isfinite(v[n])) throw invalid();
                ++n;
            }
            if (!n) continue;
            if (n<3 || v[3]<0 || v[3]>255 || v[3]!=std::floor(v[3]) || v[4]<0)
                throw invalid();
            points.push_back({v[0],v[1],v[2]});
            targets.push_back({points.back(),unsigned(v[3]),v[4]});
            refine|=v[3]>0 || v[4]>0;
        }
        if (in.bad()) throw std::runtime_error("error reading "+path);
        if (points.empty()) throw std::invalid_argument("empty --sample-points");
        if (points.size()>UINT32_MAX) throw std::length_error("too many --sample-points");
        targets_.upload(targets);
        points_.upload(points);
        requests.setPoints({targets_.data(),targets_.size()});
        hints_.resizeDiscard(points.size());
        hints_.fillBytes(0xff);
        hits_.resizeDiscard(points.size());
    }

    void report(const std::string& frame) const {
        const auto counts=requests.stats();
        std::cout<<"  "<<frame<<" refinement: "<<counts.initialLeaves<<" -> "<<counts.finalLeaves
                 <<" leaves, unmet points "<<counts.unmetPoints
                 <<", unmet band leaves "<<counts.unmetBandLeaves
                 <<", budget exceeded "<<(counts.budgetExceeded ? "yes" : "no")<<'\n';
    }

    void save(const std::filesystem::path& path,surface::TriangleView3D frame,const mesh::Attributes& tags) {
        const std::span<const mesh::Vec3d> sites(points_.data(),points_.size());
        const std::span<surface::SurfaceSample3D> results(hits_.data(),hits_.size());
        surface::querySurface(frame,sites,results,{}, {hints_.data(),hints_.size()});
        surface::writeSamplesVtp(path,sites,results,requests.pointResults(),tags);
    }
};
} // namespace motion_io
