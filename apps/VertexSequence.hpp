#pragma once

#include "VtuReader.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace motion_io {

// Only filenames and times are kept across steps. Coordinates are streamed
// in the body's original point order, so all topology remains reusable.
class VertexSequence {
public:
    explicit VertexSequence(const std::filesystem::path& file, std::size_t bodies) {
        std::ifstream input(file);
        if (!input) throw std::invalid_argument("cannot open deformation manifest "+file.string());
        std::string line;
        unsigned lineNo=0;
        while (std::getline(input,line)) {
            ++lineNo;
            std::istringstream fields(line);
            if (done(fields)) continue;
            const auto where=file.string()+":"+std::to_string(lineNo);
            double time;
            if (!(fields>>time) || !std::isfinite(time) || (!times_.empty() && time<=times_.back()))
                throw std::invalid_argument(where+" requires a strictly increasing finite time");
            times_.push_back(time);
            auto& paths=rows_.emplace_back();
            for (std::size_t i=0; i<bodies; ++i) {
                std::string name;
                if (done(fields) || !(fields>>std::quoted(name)) || name.empty())
                    throw std::invalid_argument(where+" requires a path for every body");
                paths.push_back(name=="-" ? std::filesystem::path{} : file.parent_path()/name);
            }
            if (!done(fields)) throw std::invalid_argument(where+" unexpected extra path");
        }
        if (input.bad() || times_.empty()) throw std::invalid_argument("invalid or empty deformation manifest");
    }

    const std::vector<double>& times() const { return times_; }

    std::vector<mesh::Vec3d> read(std::size_t frame, std::size_t body, const mesh::Geometry& ref) const {
        const auto& path=rows_.at(frame).at(body);
        if (path.empty()) return ref.positions;
        const auto where="deformation frame "+std::to_string(frame)+", body "+std::to_string(body+1)+
                         " ("+path.string()+")";
        const auto n=ref.positions.size();
        std::vector<mesh::Vec3d> points;
        if (path.extension()==".vtu") {
            auto inputMesh=mesh::readVtu(path.string());
            const auto& faces=inputMesh.geometry.triangles;
            if (faces.size()!=ref.triangles.size() ||
                !std::equal(faces.begin(),faces.end(),ref.triangles.begin(),[](auto a,auto b) {
                    return a.v0==b.v0 && a.v1==b.v1 && a.v2==b.v2;
                })) throw std::invalid_argument(where+" changed wall connectivity");
            points=std::move(inputMesh.geometry.positions);
        } else {
            const bool displacement=path.extension()==".disp";
            if (!displacement && path.extension()!=".xyz")
                throw std::invalid_argument(where+" expected .xyz, .disp or .vtu");
            std::ifstream input(path);
            if (!input) throw std::invalid_argument("cannot open "+where);
            std::string line;
            unsigned lineNo=0;
            points.reserve(n);
            while (std::getline(input,line)) {
                ++lineNo;
                const char* cursor=line.data();
                const char* end=cursor+line.size();
                skip(cursor,end);
                if (cursor==end || *cursor=='#') continue;
                mesh::Vec3d p;
                if (points.size()>=n || !coordinate(cursor,end,p.x) || !coordinate(cursor,end,p.y) ||
                    !coordinate(cursor,end,p.z) || (cursor!=end && *cursor!='#'))
                    throw std::invalid_argument(where+" invalid coordinate row "+std::to_string(lineNo));
                if (displacement) {
                    const auto& v=ref.positions[points.size()];
                    p.x+=v.x; p.y+=v.y; p.z+=v.z;
                }
                points.push_back(p);
            }
            if (input.bad()) throw std::runtime_error("failed to read "+where);
        }
        if (points.size()!=n) throw std::invalid_argument(where+" changed the number of wall points");
        for (const auto& p : points)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::invalid_argument(where+" non-finite point");
        return points;
    }

private:
    static void skip(const char*& p, const char* end) {
        while (p!=end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    }
    static bool coordinate(const char*& p, const char* end, double& value) {
        // from_chars is locale independent and needs no stream per vertex.
        if (p!=end && *p=='+') {
            ++p;
            if (p==end || *p=='-') return false;
        }
        const auto result=std::from_chars(p,end,value,std::chars_format::general);
        if (result.ec!=std::errc{}) return false;
        p=result.ptr;
        if (p!=end && *p!='#' && !std::isspace(static_cast<unsigned char>(*p))) return false;
        skip(p,end);
        return true;
    }

    static bool done(std::istream& in) {
        in>>std::ws;
        return in.eof() || in.peek()=='#';
    }
    std::vector<double> times_;
    std::vector<std::vector<std::filesystem::path>> rows_;
};

} // namespace motion_io
