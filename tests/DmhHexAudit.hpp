#pragma once
#include "dmx_mesh_api.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// Independent SDK readback for Cartesian + HEX8 cases, including rotated
// local vertex numbering. Does not use generator side or permutation tables.
namespace dmh_audit {

inline void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Point=std::array<double,3>;
using Quad=std::array<Point,4>;
inline Quad corners(DmxObjHandle cell,int side,int perm=0) {
    constexpr int vertex[][4]={{0,3,2,1},{0,1,5,4},{1,2,6,5},{2,3,7,6},{3,0,4,7},{4,5,6,7}};
    require(perm>=0 && perm<8 && side>=0 && side<6,"bad DMH side or permutation");
    Quad p;
    for (int i=0;i<4;++i) {
        const int k=(perm/2+(perm%2 ? 4-i : i))%4;
        dmxGetHexCellPoint(cell,vertex[side][k],&p[i][0],&p[i][1],&p[i][2]);
    }
    return p;
}

inline void subface(const Quad& big,const Quad& small,int pos) {
    Quad expected{};
    for (int a=0;a<3;++a) {
        expected[0][a]=big[pos][a];
        expected[1][a]=(big[pos][a]+big[(pos+1)%4][a])*.5;
        expected[2][a]=(big[0][a]+big[1][a]+big[2][a]+big[3][a])*.25;
        expected[3][a]=(big[pos][a]+big[(pos+3)%4][a])*.5;
    }
    unsigned seen=0;
    for (auto p:small) {
        unsigned match=0;
        for (int j=0;j<4;++j) {
            bool same=true;
            for (int a=0;a<3;++a)
                same&=std::abs(p[a]-expected[j][a])<=1.e-12*std::max(1.,std::abs(p[a]));
            if (same) match|=1u<<j;
        }
        require(match && !(match&(match-1)) && !(seen&match),"invalid near-wall subface position");
        seen|=match;
    }
    require(seen==15,"incomplete geometric subface");
}

struct Stats {
    std::size_t near=0,wall=0,top=0,fans=0,receivers=0,links=0;
    unsigned peak=0;
};
inline Stats verify(const std::filesystem::path& path) {
    std::unique_ptr<void,decltype(&dmxDestroyMeshObject)> mesh(dmxReadMeshObjectFromFile(path.c_str()),dmxDestroyMeshObject);
    auto obj=mesh.get();
    require(obj && dmxPeekAtLastError()==0,"failed to read DMH");
    const auto n=dmxGetMeshObjTotalCellNumber(obj),bg=dmxGetMeshObjCuboidsNumber(obj);
    require(n>0 && bg>0 && n==bg+dmxGetMeshObjHexK1Number(obj),"expected cuboids and HEX8");
    Stats stats;
    stats.near=n-bg;
    // SDK object IDs need not coincide with array indices.
    std::unordered_map<DmxObjId,unsigned> index;
    index.reserve(n);
    for (long long i=0;i<n;++i) {
        auto cell=i<bg ? dmxGetMeshObjCuboid(obj,i) : dmxGetMeshObjHexK1(obj,i-bg);
        require(index.emplace(dmxGetCellId(cell),unsigned(i)).second,"duplicate DMH ID");
    }
    std::vector<unsigned char> masks(n),receivers(n);
    std::vector<unsigned> load(n);
    auto use=[&](unsigned i,int s) {
        require(s>=0 && s<6 && !(masks[i]&(1u<<s)),"duplicate or invalid face registration");
        masks[i]|=1u<<s;
    };
    auto hex=[&](unsigned i) {return dmxGetMeshObjHexK1(obj,i-bg);};
    for (long long k=0;k<dmxGetMeshObjBoundaryConnectivityNumber(obj);++k) {
        DmxObjId id;
        int side,kind,tag;
        dmxGetBoundaryConnectivityParam(dmxGetMeshObjBoundaryConnectivity(obj,k),&id,&side,&kind,&tag);
        const auto i=index.at(id);
        use(i,side);
        if (i>=bg) {require(tag>=7 && tag==kind,"lost wall tag"); ++stats.wall;}
    }
    for (long long k=0;k<dmxGetMeshObjConformalConnectivityNumber(obj);++k) {
        DmxObjId a,b;
        int sa,sb,pa,pb;
        dmxGetConformalConnectivityParam(dmxGetMeshObjConformalConnectivity(obj,k),&a,&sa,&pa,&b,&sb,&pb);
        const auto i=index.at(a),j=index.at(b);
        use(i,sa); use(j,sb);
        require((i<bg)==(j<bg) && i!=j,"invalid conformal pair");
        if (i>=bg) require(corners(hex(i),sa,pa)==corners(hex(j),sb,pb),"mismatched HEX8 corners");
    }
    const auto count=dmxGetMeshObjNonConformalConnectivityNumber(obj);
    require(count%4==0,"incomplete fan");
    for (long long k=0;k<count;k+=4) {
        unsigned owner=0;
        int side=-1;
        for (int q=0;q<4;++q) {
            DmxObjId a,b;
            int sa,sb,pos;
            dmxGetNonConformalConnectivityParam(dmxGetMeshObjNonConformalConnectivity(obj,k+q),&a,&sa,&b,&sb,&pos);
            const auto i=index.at(a),j=index.at(b);
            if (!q) {
                owner=i; side=sa; use(i,sa);
                stats.fans+=i>=bg;
            }
            require(i==owner && side==sa && pos==q && i!=j && (i<bg)==(j<bg),"out of order fan");
            use(j,sb);
            if (i>=bg) subface(corners(hex(i),sa),corners(hex(j),sb),pos);
        }
    }
    for (long long k=0;k<dmxGetMeshObjOversetConnectivityNumber(obj);++k) {
        DmxObjId a,b;
        int side;
        dmxGetOversetConnectivityParam(dmxGetMeshObjOversetConnectivity(obj,k),&a,&side,&b);
        const auto i=index.at(a),j=index.at(b);
        require(side>=0 && side<6 && i!=j,"invalid receiver");
        if (!(receivers[i]&(1u<<side))) {
            use(i,side);
            receivers[i]|=1u<<side;
            ++stats.receivers;
            stats.top+=i>=bg;
        }
        ++stats.links;
        stats.peak=std::max(stats.peak,++load[j]);
    }
    require(dmxPeekAtLastError()==0 && stats.peak<=128,"invalid SDK access or overloaded donor");
    for (auto mask:masks) require(mask==63,"unregistered face");
    std::cout<<"DMH cells "<<n<<" near "<<stats.near<<" walls "<<stats.wall<<" Top "<<stats.top
             <<" near fans "<<stats.fans<<" receivers "<<stats.receivers<<" links "<<stats.links
             <<" peak "<<stats.peak<<'\n';
    return stats;
}
} // namespace dmh_audit
