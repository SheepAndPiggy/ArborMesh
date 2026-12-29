#include "VolumeQuality.hpp"
#include "../3D/Overset/Interface.hpp"

namespace overset {
namespace {
using namespace interface;

bool midpoint(mesh::Vec3d p,mesh::Vec3d a,mesh::Vec3d b) {
    const auto close=[](double x,double u,double v) {
        const long double target=(static_cast<long double>(u)+v)*.5L;
        return std::abs(x-target)<=8*std::numeric_limits<double>::epsilon()*
               std::max(std::abs(u),std::abs(v));
    };
    return close(p.x,a.x,b.x) && close(p.y,a.y,b.y) && close(p.z,a.z,b.z);
}

enum class Match {None,Reversed,Invalid};

// Start at the common corner, then visit the two edge midpoints and the
// bilinear center. The small face must run opposite to the coarse face.
Match match(const Volume& mesh,const Corners& big,int k,const Corners& small,int j) {
    const auto& p=mesh.points;
    const auto a=p[big[k]],b=p[big[(k+1)%4]],d=p[big[(k+3)%4]];
    const auto left=p[small[(j+1)%4]],right=p[small[(j+3)%4]];
    if (!midpoint(left,a,d) || !midpoint(right,a,b)) {
        return midpoint(left,a,b) && midpoint(right,a,d) ? Match::Invalid : Match::None;
    }
    // Test the center after finding the two edge midpoints. A shifted
    // common center invalidates the entire fan, even if all four moved.
    const auto x=p[small[(j+2)%4]];
    auto center=[&](auto coord) {
        long double average=0,scale=0;
        for (auto id:big) {
            const long double v=p[id].*coord;
            average+=v*.25L;
            scale=std::max(scale,std::abs(v));
        }
        return std::abs((x.*coord)-average)<=8*std::numeric_limits<double>::epsilon()*scale;
    };
    return center(&mesh::Vec3d::x) && center(&mesh::Vec3d::y) && center(&mesh::Vec3d::z) ?
           Match::Reversed : Match::Invalid;
}

struct CornerUse {
    unsigned vertex,side;
    int corner;
};

} // namespace

VolumeFaceQuality inspectVolumeFaces(const Volume& mesh) {
    if (mesh.types.empty() || mesh.types.size()>UINT32_MAX/6 || mesh.points.size()>UINT32_MAX ||
        mesh.offsets.size()!=mesh.types.size()+1 || mesh.offsets.front()!=0 ||
        mesh.offsets.back()!=mesh.connectivity.size())
        throw std::invalid_argument("invalid or oversized volume for face inspection");
    for (const auto& p:mesh.points)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("non-finite near-wall point");
    const auto ids=interface::pointIds(mesh);
    VolumeFaceQuality q;
    auto error=[&](Face face) {
        ++q.invalid;
        if (face.cell<q.firstCell || (face.cell==q.firstCell && face.side<q.firstSide)) {
            q.firstCell=face.cell;
            q.firstSide=face.side;
        }
    };
    std::vector<interface::Side> sides;
    sides.reserve(6*mesh.types.size());
    for (unsigned i=0;i<mesh.types.size();++i) {
        const auto type=mesh.types[i];
        const unsigned count=type==10 ? 4 : type==12 ? 8 : type==24 ? 10 : type==29 ? 27 : 0;
        if (!count || std::size_t(mesh.offsets[i])+count!=mesh.offsets[i+1] ||
            mesh.offsets[i+1]>mesh.connectivity.size()) throw std::invalid_argument("invalid cell offsets");
        for (auto j=mesh.offsets[i];j<mesh.offsets[i+1];++j)
            if (mesh.connectivity[j]>=ids.size()) throw std::invalid_argument("invalid volume point");
        for (int f=0;f<(interface::tetra(type) ? 4 : 6);++f) {
            auto key=interface::corners(mesh,ids,{i,f});
            std::sort(key.begin(),key.end());
            if (std::adjacent_find(key.begin(),key.end())!=key.end()) error({i,f});
            else sides.push_back({key,{i,f}});
        }
    }
    std::sort(sides.begin(),sides.end(),[](const auto& a,const auto& b) {
        return std::tie(a.key,a.face.cell,a.face.side)<std::tie(b.key,b.face.cell,b.face.side);
    });
    unsigned single=0;
    for (std::size_t i=0;i<sides.size();) {
        auto end=i+1;
        while (end<sides.size() && sides[end].key==sides[i].key) ++end;
        const auto a=sides[i].face;
        if (end==i+1) {
            if (mesh.types[a.cell]==12) sides[single++]={interface::corners(mesh,ids,a),a};
            else ++q.unpaired;
        } else if (end!=i+2 || a.cell==sides[i+1].face.cell) error(a);
        else {
            try {
                interface::orientation(mesh,ids,a,sides[i+1].face);
                ++q.conformal;
            } catch (const std::invalid_argument&) {error(a);}
        }
        i=end;
    }
    sides.resize(single);

    // Only candidate HEX8 exterior faces enter the vertex index.
    std::vector<CornerUse> index;
    index.reserve(4ull*single);
    for (unsigned i=0;i<single;++i)
        for (int k=0;k<4;++k) index.push_back({sides[i].key[k],i,k});
    std::sort(index.begin(),index.end(),[](auto a,auto b){return a.vertex<b.vertex;});
    std::vector<bool> used(single);
    for (unsigned i=0;i<single;++i) {
        const auto& big=sides[i];
        std::array<unsigned,4> small{},left{},right{};
        unsigned mask=0,center=UINT32_MAX;
        bool wrong=false;
        for (int k=0;k<4;++k) {
            const auto v=big.key[k];
            auto it=std::lower_bound(index.begin(),index.end(),v,[](auto u,unsigned key){return u.vertex<key;});
            for (;it!=index.end() && it->vertex==v;++it) {
                const auto& other=sides[it->side];
                if (big.face.cell==other.face.cell) continue;
                const auto which=match(mesh,big.key,k,other.key,it->corner);
                if (which==Match::None) continue;
                wrong |= which==Match::Invalid || (mask&(1u<<k)) || used[it->side];
                mask|=1u<<k;
                small[k]=it->side;
                left[k]=other.key[(it->corner+1)%4];
                right[k]=other.key[(it->corner+3)%4];
                const auto mid=other.key[(it->corner+2)%4];
                wrong |= center!=UINT32_MAX && mid!=center;
                center=mid;
            }
        }
        if (!mask) continue;
        for (int k=0;k<4;++k) wrong |= right[k]!=left[(k+1)%4];
        std::sort(small.begin(),small.end());
        if (wrong || mask!=15 || used[i] || std::adjacent_find(small.begin(),small.end())!=small.end()) {
            error(big.face);
            continue;
        }
        ++q.fans;
        used[i]=true;
        for (auto id:small) used[id]=true;
    }
    q.unpaired+=std::count(used.begin(),used.end(),false);
    return q;
}
} // namespace overset
