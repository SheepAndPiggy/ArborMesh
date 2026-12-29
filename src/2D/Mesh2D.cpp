#include "AdaptiveMotion2D.hpp"
#include <bit>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_map>

namespace mesh2d {
namespace {
void validate(const Mesh& mesh) {
    const auto n = mesh.quads.size();
    if (mesh.oversetState.size() != mesh.blockId.size() ||
        (!mesh.oversetState.empty() && mesh.oversetState.size() != n) ||
        mesh.levels.size() != n || mesh.zones.size() != n || mesh.boundaryMask.size() != n ||
        (!mesh.targetSize.empty() && mesh.targetSize.size()!=n) ||
        (!mesh.pointDistance.empty() && mesh.pointDistance.size() != mesh.points.size())) {
        throw std::invalid_argument("Inconsistent 2D mesh arrays");
    }
    for (auto p : mesh.points) if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        throw std::invalid_argument("Nonfinite 2D mesh point");
    }
    for (const auto& q : mesh.quads) for (auto id : q) {
        if (id >= mesh.points.size()) throw std::invalid_argument("2D point index out of range");
    }
}
std::ofstream openOutput(const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open 2D mesh output: " + path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    return out;
}
void finish(std::ofstream& out, const std::string& path) {
    out.close();
    if (!out) throw std::runtime_error("Failed writing 2D mesh: " + path);
}
}
Mesh makeMesh(const quadtree::QuadTreeData& tree) {
    if (!tree.hasZones()) throw std::invalid_argument("Classify 2D zones before export");
    return makeMesh(tree.grid(), tree.download());
}
template<class Lookup>
static Mesh buildMesh(const quadtree::GridGeometry& grid, const quadtree::HostData& leaves, Lookup lookup) {
    if (leaves.codes.size() != leaves.levels.size() || leaves.codes.size() != leaves.zones.size())
        throw std::invalid_argument("Inconsistent classified leaves");
    Mesh mesh;
    mesh.levels = leaves.levels; mesh.zones = leaves.zones;
    mesh.quads.reserve(leaves.codes.size());
    mesh.boundaryMask.reserve(leaves.codes.size());
    mesh.points.reserve(leaves.codes.size());
    for (std::size_t i = 0; i < leaves.codes.size(); ++i) {
        unsigned x, y;
        quadtree::decode(leaves.codes[i], x, y);
        const unsigned size = quadtree::cellUnits(grid, leaves.levels[i]);
        const unsigned xs[4] = {x, x + size, x + size, x};
        const unsigned ys[4] = {y, y, y + size, y + size};
        std::array<std::uint32_t, 4> quad;
        for (int c = 0; c < 4; ++c) {
            // Vertex coordinates include the upper domain edge at 2^31.
            const auto key = (std::uint64_t{xs[c]} << 32) | ys[c];
            if (mesh.points.size() >= std::numeric_limits<std::uint32_t>::max()) throw std::length_error("Too many 2D vertices");
            auto [id, inserted] = lookup(key, static_cast<std::uint32_t>(mesh.points.size()));
            if (inserted) mesh.points.push_back({grid.coordinate(0,xs[c]),grid.coordinate(1,ys[c])});
            quad[c] = id;
        }
        mesh.quads.push_back(quad);
        mesh.boundaryMask.push_back(quadtree::boundaryMask(grid,leaves.codes[i],leaves.levels[i]));
    }
    validate(mesh);
    return mesh;
}
Mesh makeMesh(const quadtree::GridGeometry& grid, const quadtree::HostData& leaves) {
    std::unordered_map<std::uint64_t, std::uint32_t> ids;
    return buildMesh(grid,leaves,[&](std::uint64_t key, unsigned id) {
        const auto [it,inserted] = ids.emplace(key,id);
        return std::pair{it->second,inserted};
    });
}

// Expand the compact device result without downloading a four-index array
// for each cell. Preserve the first-visit numbering of the static writer.
Mesh AdaptiveMotion2D::materialize(const quadtree::HostData& leaves) {
    const auto count = std::bit_ceil(4*leaves.codes.size()+1);
    pointSlots_.assign(count,UINT32_MAX);
    pointKeys_.clear();
    return buildMesh(tree_.grid(),leaves,[&](Code key,unsigned id) {
        const auto hash = (key^(key>>29))*0x9e3779b97f4a7c15ull;
        auto slot = (hash^(hash>>32)) & (count-1);
        while (pointSlots_[slot]!=UINT32_MAX) {
            const auto found = pointSlots_[slot];
            if (pointKeys_[found]==key) return std::pair{found,false};
            slot = (slot+1)&(count-1);
        }
        pointSlots_[slot]=id;
        pointKeys_.push_back(key);
        return std::pair{id,true};
    });
}
void computeWallDistance(const SurfaceData& surface, Mesh& mesh) {
    mesh.pointDistance = surface.signedDistances(mesh.points);
}
void Mesh::writeVtu(const std::string& path) const {
    validate(*this);
    auto out = openOutput(path);
    out << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
        << "<UnstructuredGrid><Piece NumberOfPoints=\"" << points.size() << "\" NumberOfCells=\"" << quads.size() << "\">\n"
        << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (auto p : points) out << p.x << ' ' << p.y << " 0\n";
    out << "</DataArray></Points>\n<Cells><DataArray type=\"UInt32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (auto q : quads) out << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3] << '\n';
    out << "</DataArray><DataArray type=\"UInt64\" Name=\"offsets\" format=\"ascii\">\n";
    for (std::size_t i = 1; i <= quads.size(); ++i) out << 4ull * i << ' ';
    out << "</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
    for (std::size_t i = 0; i < quads.size(); ++i) out << "9 ";
    out << "</DataArray></Cells>\n<CellData>\n";
    auto field = [&](const char* name, const std::vector<std::uint8_t>& values) {
        out << "<DataArray type=\"UInt8\" Name=\"" << name << "\" format=\"ascii\">\n";
        for (auto value : values) out << unsigned(value) << ' ';
        out << "</DataArray>\n";
    };
    field("level", levels); field("zone", zones); field("boundary_mask", boundaryMask);
    if (!targetSize.empty()) {
        out << "<DataArray type=\"Float64\" Name=\"target_size\" format=\"ascii\">\n";
        for (auto h:targetSize) out << h << ' ';
        out << "</DataArray>\n";
    }
    if (!oversetState.empty()) {
        field("overset_state", oversetState);
        field("block_id", blockId);
        if (std::find(oversetState.begin(),oversetState.end(),0) != oversetState.end()) {
            std::vector<std::uint8_t> ghost;
            ghost.reserve(oversetState.size());
            for (auto state : oversetState) ghost.push_back(state ? 0 : 32); // VTK HIDDENCELL
            field("vtkGhostType", ghost);
        }
    }
    out << "</CellData>\n<PointData>\n";
    if (!pointDistance.empty()) {
        out << "<DataArray type=\"Float64\" Name=\"wall_distance\" format=\"ascii\">\n";
        for (auto value : pointDistance) out << value << ' ';
        out << "</DataArray>\n";
    }
    out << "</PointData></Piece></UnstructuredGrid></VTKFile>\n";
    finish(out, path);
}
void Mesh::writePeriodic(const std::string& path,quadtree::PeriodicAxes axes) const {
    if (!unsigned(axes) || unsigned(axes)>3) throw std::invalid_argument("Invalid 2D periodic axes");
    validate(*this);
    std::ostringstream rows;
    rows.imbue(std::locale::classic());
    rows<<std::setprecision(17);
    for (unsigned a=0;a<2;++a) if (unsigned(axes)&(1u<<a)) {
        // On a fixed domain edge Morton order is increasing tangent order.
        // Work in exported IDs, including compact OverSet numbering.
        std::vector<std::size_t> low,high;
        for (std::size_t i=0;i<quads.size();++i) {
            if (boundaryMask[i]&(1u<<(2*a))) low.push_back(i);
            if (boundaryMask[i]&(2u<<(2*a))) high.push_back(i);
        }
        if (low.empty() || high.empty()) throw std::invalid_argument("Missing periodic edge");
        const auto tangent=[&](std::size_t i,int corner) {
            auto p=points[quads[i][corner]];
            return a ? p.x : p.y;
        };
        const auto delta=points[quads[high.front()][2]]-points[quads[low.front()][0]];
        const double period=a ? delta.y : delta.x;
        double cursor=tangent(low.front(),0);
        std::size_t l=0,h=0;
        while (l<low.size() && h<high.size()) {
            const auto i=low[l],j=high[h];
            const double x=tangent(i,0),y=tangent(i,2),u=tangent(j,0),v=tangent(j,2);
            const double begin=std::max(x,u),end=std::min(y,v);
            if (begin!=cursor || !(begin<end) || std::abs(int(levels[i])-levels[j])>1)
                throw std::invalid_argument("Discontinuous or unbalanced periodic edge");
            const unsigned left=levels[i]<levels[j] ? unsigned(begin>x) : 2;
            const unsigned right=levels[j]<levels[i] ? unsigned(begin>u) : 2;
            rows<<(a ? 'y':'x')<<','<<i<<','<<j<<','<<(a ? 0:3)<<','<<(a ? 2:1)
                <<','<<left<<','<<right<<','<<begin<<','<<end<<','<<period<<'\n';
            cursor=end;
            l+=y==end;
            h+=v==end;
        }
        if (l!=low.size() || h!=high.size()) throw std::invalid_argument("Incomplete periodic edge");
    }
    auto out=openOutput(path);
    out<<"axis,low_cell,high_cell,low_edge,high_edge,low_part,high_part,begin,end,period\n"<<rows.view();
    finish(out,path);
}

void Mesh::writeTecplot(const std::string& path) const {
    validate(*this);
    auto out = openOutput(path);
    out << "TITLE=\"2D " << (oversetState.empty() ? "IBM quadtree" : "OverSet") << "\"\nVARIABLES=\"X\",\"Y\",\"level\",\"zone\",\"boundary_mask\"";
    if (!oversetState.empty()) out << ",\"overset_state\",\"block_id\"";
    if (!pointDistance.empty()) out << ",\"wall_distance\"";
    out << "\nZONE T=\"mesh\", N=" << points.size() << ", E=" << quads.size()
        << ", DATAPACKING=BLOCK, ZONETYPE=FEQUADRILATERAL, VARLOCATION=([3-" << (oversetState.empty() ? 5 : 7) << "]=CELLCENTERED)\n";
    for (auto p : points) out << p.x << '\n';
    for (auto p : points) out << p.y << '\n';
    for (const auto* values : {&levels, &zones, &boundaryMask, &oversetState, &blockId}) for (auto v : *values) out << unsigned(v) << '\n';
    for (auto value : pointDistance) out << value << '\n';
    for (auto q : quads) out << q[0] + 1 << ' ' << q[1] + 1 << ' ' << q[2] + 1 << ' ' << q[3] + 1 << '\n';
    finish(out, path);
}
} // namespace mesh2d
