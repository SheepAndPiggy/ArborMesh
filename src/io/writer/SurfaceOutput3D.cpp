#include "SurfaceOutput3D.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <functional>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace surface {
namespace {
using mesh::Vec3d;

template<class T>
std::vector<T> download(const T* data,std::size_t n) {
    std::vector<T> host(n);
    if (n) gpu::check(cudaMemcpy(host.data(),data,n*sizeof(T),cudaMemcpyDeviceToHost),
                      "download VTP data");
    return host;
}

bool finite(Vec3d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

Vec3d difference(Vec3d p,Vec3d q) { return {p.x-q.x,p.y-q.y,p.z-q.z}; }

// Write one attribute in bounded chunks. A large query set does not need
// a second copy of every projected component to build the XML offsets.
class PolyData {
    static_assert(sizeof(Vec3d)==3*sizeof(double));
    std::uint64_t offset_=0;
    std::vector<std::function<void(std::ostream&)>> payloads_;
public:
    std::ostringstream xml;

    PolyData(std::size_t points,std::size_t triangles) {
        xml.imbue(std::locale::classic());
        xml << "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\""
            << (std::endian::native==std::endian::little ? "LittleEndian" : "BigEndian")
            << "\" header_type=\"UInt64\">\n<PolyData>\n<Piece NumberOfPoints=\"" << points
            << "\" NumberOfVerts=\"" << (triangles ? 0 : points) << "\" NumberOfLines=\"0\""
            << " NumberOfStrips=\"0\" NumberOfPolys=\"" << triangles << "\">\n";
    }

    template<class Get>
    void array(const char* name,std::size_t n,Get get) {
        using T=std::decay_t<decltype(get(std::size_t{}))>;
        const char* type;
        if constexpr (std::is_same_v<T,Vec3d> || std::is_same_v<T,double>) type="Float64";
        else if constexpr (std::is_same_v<T,std::int64_t>) type="Int64";
        else if constexpr (std::is_same_v<T,std::uint64_t>) type="UInt64";
        else if constexpr (std::is_same_v<T,std::uint32_t>) type="UInt32";
        else if constexpr (std::is_same_v<T,std::int32_t>) type="Int32";
        else {
            static_assert(std::is_same_v<T,std::uint8_t>);
            type="UInt8";
        }
        const std::uint64_t bytes=n*sizeof(T);
        xml << "<DataArray type=\"" << type << "\" Name=\"" << name << "\" NumberOfComponents=\""
            << (std::is_same_v<T,Vec3d> ? 3 : 1) << "\" format=\"appended\" offset=\"" << offset_ << "\"/>\n";
        offset_+=sizeof(bytes)+bytes;
        payloads_.emplace_back([n,bytes,get](std::ostream& out) {
            out.write(reinterpret_cast<const char*>(&bytes),sizeof(bytes));
            std::array<T,2048> chunk;
            for (std::size_t i=0;i<n;i+=chunk.size()) {
                const auto count=std::min(n-i,chunk.size());
                for (std::size_t j=0;j<count;++j) chunk[j]=get(i+j);
                out.write(reinterpret_cast<const char*>(chunk.data()),count*sizeof(T));
            }
        });
    }

    void save(const std::filesystem::path& path) const {
        std::ofstream out(path,std::ios::binary);
        if (!out) throw std::runtime_error("cannot open VTP output "+path.string());
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out << xml.str() << "</Piece>\n</PolyData>\n<AppendedData encoding=\"raw\">\n_";
        for (const auto& write:payloads_) write(out);
        out << "\n</AppendedData>\n</VTKFile>\n";
        out.close();
    }
};
} // namespace

void writeSurfaceVtp(const std::filesystem::path& path,TriangleView3D frame,
                     std::span<const Vec3d> reference,std::span<const Vec3d> nodalVectors) {
    writeSurfaceVtp(path,frame,reference,nodalVectors,{});
}

void writeSamplesVtp(const std::filesystem::path& path,std::span<const Vec3d> points,
                     std::span<const SurfaceSample3D> samples,
                     std::span<const octree::PointResult3D> feedback) {
    writeSamplesVtp(path,points,samples,feedback,{});
}

void writeSurfaceVtp(const std::filesystem::path& path,TriangleView3D frame,
                     std::span<const Vec3d> reference,std::span<const Vec3d> nodalVectors,
                     const mesh::Attributes& tags) {
    if (frame.bvh.triangleCount<=0 || !frame.bvh.triangles || !frame.faces || !frame.vertexCount ||
        (frame.bodyCount>1 && !frame.bodyIds) ||
        (!reference.empty() && (reference.size()!=frame.vertexCount || !reference.data())) ||
        (!nodalVectors.empty() && (nodalVectors.size()!=frame.vertexCount || !nodalVectors.data())))
        throw std::invalid_argument("invalid indexed surface or nodal data for VTP output");
    const std::size_t n=frame.bvh.triangleCount;
    if ((!tags.region_ids.empty() && tags.region_ids.size()!=n) ||
        (!tags.source_face_ids.empty() && tags.source_face_ids.size()!=n))
        throw std::invalid_argument("surface tags must match the input triangles");
    const auto ids=download(frame.inputIds,frame.inputIds ? n : 0);
    const auto bodies=download(frame.bodyIds,frame.bodyIds ? n : 0);
    const auto faces=download(frame.faces,n);
    const auto vectors=download(nodalVectors.data(),nodalVectors.size());
    std::vector<Vec3d> xyz(frame.vertexCount),normals(n);
    std::vector<double> areas(n);
    std::vector<unsigned> index(frame.vertexCount,UINT32_MAX),vertices;
    {
        const auto tris=download(frame.bvh.triangles,n);
        for (unsigned i=0;i<n;++i) {
            const unsigned id=ids.empty() ? i : ids[i];
            if (id>=n || areas[id]!=0 || (!bodies.empty() && bodies[id]>=frame.bodyCount))
                throw std::invalid_argument("invalid face permutation or body in VTP surface");
            const auto [a,b,c]=faces[id];
            unsigned j=0;
            for (auto v:{a,b,c}) {
                const auto* p=tris[i].v[j++];
                const Vec3d point{p[0],p[1],p[2]};
                if (v>=frame.vertexCount || !finite(point) ||
                    (index[v]!=UINT32_MAX && (xyz[v].x!=p[0] || xyz[v].y!=p[1] || xyz[v].z!=p[2])))
                    throw std::invalid_argument("inconsistent indexed VTP surface vertex");
                xyz[v]=point;
                index[v]=0;
            }
            const auto u=difference(xyz[b],xyz[a]),v=difference(xyz[c],xyz[a]);
            const Vec3d normal{u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
            const auto length=std::hypot(normal.x,normal.y,normal.z);
            areas[id]=0.5*length;
            if (!(areas[id]>0) || !std::isfinite(length))
                throw std::invalid_argument("degenerate VTP surface triangle");
            normals[id]={normal.x/length,normal.y/length,normal.z/length};
        }
    }
    for (std::size_t i=0;i<xyz.size();++i) if (index[i]!=UINT32_MAX) {
        if ((!reference.empty() && !finite(difference(xyz[i],reference[i]))) ||
            (!vectors.empty() && !finite(vectors[i])))
            throw std::invalid_argument("nonfinite VTP surface vertex data");
        index[i]=vertices.size();
        vertices.push_back(i);
    }
    const auto m=vertices.size();
    PolyData file(m,n);
    file.xml << "<PointData>\n";
    file.array("input_vertex_id",m,[&](auto i){return vertices[i];});
    if (!reference.empty())
        file.array("displacement",m,[&](auto i){return difference(xyz[vertices[i]],reference[vertices[i]]);});
    if (!vectors.empty())
        file.array("nodal_vector",m,[&](auto i){return vectors[vertices[i]];});
    file.xml << "</PointData>\n<CellData>\n";
    file.array("input_face_id",n,[](auto i){return unsigned(i);});
    file.array("body_id",n,[&](auto i){return bodies.empty() ? 0u : bodies[i];});
    if (!tags.region_ids.empty())
        file.array("region_ids",n,[&](auto i){return tags.region_ids[i];});
    if (!tags.source_face_ids.empty())
        file.array("source_face_ids",n,[&](auto i){return tags.source_face_ids[i];});
    file.array("face_normal",n,[&](auto i){return normals[i];});
    file.array("area",n,[&](auto i){return areas[i];});
    file.xml << "</CellData>\n<Points>\n";
    file.array("Points",m,[&](auto i){return xyz[vertices[i]];});
    file.xml << "</Points>\n<Polys>\n";
    file.array("connectivity",3*n,[&](auto i){
        const auto [a,b,c]=faces[i/3];
        return std::int64_t(index[i%3==0 ? a : i%3==1 ? b : c]);
    });
    file.array("offsets",n,[](auto i){return std::int64_t(3*(i+1));});
    file.xml << "</Polys>\n";
    file.save(path);
}

void writeSamplesVtp(const std::filesystem::path& path,std::span<const Vec3d> points,
                     std::span<const SurfaceSample3D> samples,
                     std::span<const octree::PointResult3D> feedback,const mesh::Attributes& tags) {
    const auto n=points.size();
    if (n>UINT32_MAX || samples.size()!=n || (n && (!points.data() || !samples.data())) ||
        (!feedback.empty() && (feedback.size()!=n || !feedback.data())))
        throw std::invalid_argument("mismatched VTP sample arrays");
    const auto p=download(points.data(),n);
    const auto hits=download(samples.data(),n);
    const auto r=download(feedback.data(),feedback.size());
    for (auto q:p) if (!finite(q)) throw std::invalid_argument("nonfinite VTP query position");
    for (const auto& hit:hits) if (hit.triangle>=0 &&
        ((!tags.region_ids.empty() && hit.inputId>=tags.region_ids.size()) ||
         (!tags.source_face_ids.empty() && hit.inputId>=tags.source_face_ids.size())))
        throw std::invalid_argument("sample input face outside surface tags");
    PolyData file(n,0);
    file.xml << "<PointData>\n";
    file.array("sample_id",n,[](auto i){return unsigned(i);});
    file.array("valid",n,[&](auto i){return std::uint8_t(hits[i].triangle>=0);});
    file.array("input_face_id",n,[&](auto i){return hits[i].inputId;});
    file.array("body_id",n,[&](auto i){return hits[i].bodyId;});
    if (!tags.region_ids.empty())
        file.array("region_ids",n,[&](auto i){
            return hits[i].triangle<0 ? 0u : tags.region_ids[hits[i].inputId];
        });
    if (!tags.source_face_ids.empty())
        file.array("source_face_ids",n,[&](auto i){
            return hits[i].triangle<0 ? std::uint64_t{} : tags.source_face_ids[hits[i].inputId];
        });
    file.array("feature",n,[&](auto i){return hits[i].feature;});
    file.array("ambiguous",n,[&](auto i){return std::uint8_t(hits[i].alternative>=0);});
    file.array("distance",n,[&](auto i){return hits[i].distance;});
    file.array("side",n,[&](auto i){return hits[i].sign;});
    file.array("closest_point",n,[&](auto i){return hits[i].point;});
    file.array("normal",n,[&](auto i){return hits[i].normal;});
    file.array("face_normal",n,[&](auto i){return hits[i].faceNormal;});
    file.array("weights",n,[&](auto i){
        const auto* w=hits[i].weights;
        return Vec3d{w[0],w[1],w[2]};
    });
    if (!r.empty()) {
        file.array("leaf",n,[&](auto i){return r[i].leaf;});
        file.array("level",n,[&](auto i){return r[i].actual;});
        file.array("max_edge",n,[&](auto i){return r[i].edge;});
        file.array("requested_level",n,[&](auto i){return r[i].requested;});
        file.array("target_status",n,[&](auto i){return std::uint8_t(r[i].status);});
    }
    file.xml << "</PointData>\n<Points>\n";
    file.array("Points",n,[&](auto i){return p[i];});
    file.xml << "</Points>\n<Verts>\n";
    file.array("connectivity",n,[](auto i){return std::int64_t(i);});
    file.array("offsets",n,[](auto i){return std::int64_t(i+1);});
    file.xml << "</Verts>\n";
    file.save(path);
}
} // namespace surface
