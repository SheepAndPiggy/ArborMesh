#pragma once

#include "VtuReader.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace motion_io {

// Each active column is one displacement field in original vertex order.
// The same arithmetic is used for the host envelope and the CUDA frame.
struct BasisView {
    const mesh::Vec3d* values;
    const unsigned* columns;
    std::size_t points, modes;
#ifdef __CUDACC__
    __host__ __device__
#endif
    mesh::Vec3d at(std::size_t i, const double* weights) const {
        mesh::Vec3d u{};
        for (std::size_t j=0;j<modes;++j) {
            const auto v=values[(j+1)*points+i];
            const auto c=weights[columns[j]];
            u.x=::fma(c,v.x,u.x);
            u.y=::fma(c,v.y,u.y);
            u.z=::fma(c,v.z,u.z);
        }
        const auto& p=values[i];
        return {p.x+u.x,p.y+u.y,p.z+u.z};
    }
};

struct Basis {
    std::vector<mesh::Vec3d> values; // reference first
    std::vector<unsigned> columns;
};

// Stream individual shapes, or retain fixed modes and a table of weights.
class VertexSequence {
public:
    VertexSequence(const std::filesystem::path& file, std::span<const mesh::Geometry* const> walls,
                   mesh::QuadSplit split=mesh::QuadSplit::First) : split_(split) {
        std::ifstream input(file);
        if (!input) throw std::invalid_argument("cannot open deformation manifest "+file.string());
        std::string line;
        unsigned lineNo=0;
        while (std::getline(input,line)) {
            ++lineNo;
            std::istringstream fields(line);
            if (done(fields)) continue;
            const auto where=file.string()+":"+std::to_string(lineNo);
            if (fields.peek()=='@') {
                std::string tag;
                fields>>tag;
                if (tag!="@mode" || !times_.empty() || width_==UINT32_MAX)
                    throw std::invalid_argument(where+" expected @mode before all time rows");
                if (basis_.empty()) {
                    basis_.resize(walls.size());
                    for (std::size_t i=0;i<walls.size();++i) basis_[i].values=walls[i]->positions;
                }
                bool any=false;
                const auto paths=files(fields,walls.size(),file,where);
                for (std::size_t i=0;i<walls.size();++i) {
                    if (paths[i].empty()) continue;
                    if (paths[i].extension()!=".disp")
                        throw std::invalid_argument(where+" @mode requires .disp or -");
                    const auto mode=coordinates(paths[i],*walls[i],where+" "+paths[i].string(),true);
                    auto& b=basis_[i];
                    b.columns.push_back(width_);
                    b.values.insert(b.values.end(),mode.begin(),mode.end());
                    any=true;
                }
                if (!any) throw std::invalid_argument(where+" no active displacement field");
                ++width_;
                continue;
            }
            double time;
            if (!(fields>>time) || !std::isfinite(time) || (!times_.empty() && time<=times_.back()))
                throw std::invalid_argument(where+" requires a strictly increasing finite time");
            times_.push_back(time);
            if (!width_) {
                rows_.push_back(files(fields,walls.size(),file,where));
            } else {
                for (unsigned i=0;i<width_;++i) {
                    double c;
                    if (!(fields>>c) || !std::isfinite(c))
                        throw std::invalid_argument(where+" requires one finite weight per @mode");
                    weights_.push_back(c);
                }
                if (!done(fields)) throw std::invalid_argument(where+" extra modal weight");
            }
        }
        if (input.bad() || times_.empty()) throw std::invalid_argument("invalid or empty deformation manifest");
    }

    const std::vector<double>& times() const { return times_; }
    bool usesReferenceOnly(std::size_t body) const {
        if (width_) return basis_.at(body).columns.empty();
        return std::all_of(rows_.begin(),rows_.end(),[&](const auto& r){return r.at(body).empty();});
    }
    // Transfer the fields after the envelope pass. Only weights remain
    // on the host during a modal run.
    std::vector<Basis> takeBasis() { return std::move(basis_); }
    std::span<const double> weights(std::size_t frame) const {
        return std::span(weights_).subspan(frame*width_,width_);
    }

    // With a fixed rigid pose only nonzero entries of time-varying
    // columns can move. Keep all columns when evaluating these points.
    std::vector<unsigned> modalSupport(std::size_t body) const {
        const auto& b=basis_.at(body);
        const auto n=b.values.size()/(b.columns.size()+1);
        if (n>UINT32_MAX) throw std::length_error("too many modal vertices");
        std::vector<unsigned> columns;
        for (unsigned j=0;j<b.columns.size();++j) {
            const auto col=b.columns[j];
            for (std::size_t i=1;i<times_.size();++i) if (weights(i)[col]!=weights(0)[col]) {
                columns.push_back(j);
                break;
            }
        }
        std::vector<unsigned> ids;
        for (unsigned i=0;i<n;++i) for (auto j:columns) {
            const auto& v=b.values[(j+1)*n+i];
            if (v.x!=0. || v.y!=0. || v.z!=0.) {ids.push_back(i);break;}
        }
        return ids;
    }

    std::vector<mesh::Vec3d> read(std::size_t frame, std::size_t body, const mesh::Geometry& ref,
                                 std::span<const unsigned> selection={}) const {
        if (width_) {
            const auto& b=basis_.at(body);
            const BasisView mode{b.values.data(),b.columns.data(),ref.positions.size(),b.columns.size()};
            std::vector<mesh::Vec3d> points(selection.empty() ? mode.points : selection.size());
            const auto c=weights(frame);
            for (std::size_t i=0;i<points.size();++i) {
                const auto id=selection.empty() ? i : selection[i];
                if (id>=mode.points) throw std::out_of_range("invalid modal vertex");
                const auto p=mode.at(id,c.data());
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                    throw std::invalid_argument("non-finite modal position at frame "+std::to_string(frame));
                points[i]=p;
            }
            return points;
        }
        if (!selection.empty()) throw std::invalid_argument("vertex selection requires modal input");
        const auto& path=rows_.at(frame).at(body);
        if (path.empty()) return ref.positions;
        const auto where="deformation frame "+std::to_string(frame)+", body "+std::to_string(body+1)+
                         " ("+path.string()+")";
        return coordinates(path,ref,where,false);
    }

private:
    mesh::QuadSplit split_;
    static std::vector<std::filesystem::path> files(std::istream& fields,std::size_t bodies,
            const std::filesystem::path& file,const std::string& where) {
        std::vector<std::filesystem::path> paths;
        for (std::size_t i=0;i<bodies;++i) {
            std::string name;
            if (done(fields) || !(fields>>std::quoted(name)) || name.empty())
                throw std::invalid_argument(where+" requires a path for every body");
            paths.push_back(name=="-" ? std::filesystem::path{} : file.parent_path()/name);
        }
        if (!done(fields)) throw std::invalid_argument(where+" unexpected extra path");
        return paths;
    }

    std::vector<mesh::Vec3d> coordinates(const std::filesystem::path& path,
            const mesh::Geometry& ref, const std::string& where, bool mode) const {
        const auto n=ref.positions.size();
        std::vector<mesh::Vec3d> points;
        if (path.extension()==".vtu") {
            auto inputMesh=mesh::readVtu(path.string());
            auto& faces=inputMesh.geometry.triangles;
            // Keep the reference split even if deformation changes which
            // quad is flatter. The ordered triangles are still checked below.
            if (split_==mesh::QuadSplit::ResolveConflicts && faces.size()==ref.triangles.size()) {
                for (const auto i:inputMesh.metadata.quad_starts) {
                    const auto [a,b,c]=faces[i];
                    if (ref.triangles[i].v0!=b) continue;
                    const auto d=faces[i+1].v2;
                    faces[i]={b,c,d};
                    faces[i+1]={b,d,a};
                }
            }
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
                if (displacement && !mode) {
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
    std::vector<Basis> basis_;
    std::vector<double> weights_;
    unsigned width_=0;
};

} // namespace motion_io
