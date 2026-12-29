#include "SurfaceQuality.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace mesh;
void check(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}

Geometry tetra(double offset=0.) {
    const double o=offset;
    return {{{o,o,o},{o+1,o,o},{o,o+1,o},{o,o,o+1}},
            {{0,2,1},{0,1,3},{1,2,3},{2,0,3}}};
}

void append(Geometry& g,const Geometry& other) {
    const auto n=unsigned(g.positions.size());
    g.positions.insert(g.positions.end(),other.positions.begin(),other.positions.end());
    for (auto t:other.triangles) g.triangles.push_back({n+t.v0,n+t.v1,n+t.v2});
}

void valid() {
    auto g=tetra(1.e12);
    const auto one=inspectSurface(g);
    check(one.valid() && one.closed() && one.components==1 && one.edges==6,"translated tetrahedron");
    check(std::abs(one.area-(3+std::sqrt(3.))*.5)<1e-14,"area");
    check(std::abs(one.signedVolume-1./6)<1e-15 && one.negativeShells==0,"shifted volume");
    auto backward=tetra(-1.e12);
    for (auto& t:backward.triangles) std::swap(t.v0,t.v1);
    append(g,backward);
    g.positions.push_back({3,4,5});
    const auto pair=inspectSurface(g);
    check(pair.valid() && pair.components==2 && pair.unusedVertices==1,"disconnected shells");
    check(pair.negativeShells==1 && pair.positiveShells==1 && pair.signedVolume==0.,"shell orientations");
    auto sheet=tetra();
    sheet.triangles.pop_back();
    const auto open=inspectSurface(sheet);
    check(open.valid() && !open.closed() && open.boundaryEdges==3,"open sheet");
    Geometry separate;
    append(separate,tetra());
    append(separate,tetra());
    check(inspectSurface(separate).components==2,"welded different vertex IDs");
}

void defects() {
    auto g=tetra();
    std::swap(g.triangles[0].v1,g.triangles[0].v2);
    auto r=inspectSurface(g);
    check(!r.valid() && r.windingConflicts==3 && !r.nonManifoldEdges,"flipped face");
    g=tetra();
    g.triangles.push_back({2,0,1});
    r=inspectSurface(g);
    check(!r.valid() && r.duplicateFaces==1 && r.nonManifoldEdges==3 && r.nonManifoldVertices==3,
          "same triangle with reversed order");
    g=tetra();
    g.positions.push_back({.5,0,0});
    g.triangles.push_back({0,4,1});
    g.triangles.push_back({0,0,1});
    r=inspectSurface(g);
    check(!r.valid() && r.degenerateFaces==2,"collinear and repeated corners");
    g=tetra();
    append(g,tetra());
    for (unsigned i=4;i<8;++i) {
        auto& t=g.triangles[i];
        for (auto* id:{&t.v0,&t.v1,&t.v2}) if (*id==4) *id=0;
    }
    for (unsigned i=5;i<8;++i) {
        auto& p=g.positions[i];
        p={-p.x,-p.y,-p.z};
    }
    r=inspectSurface(g);
    check(!r.valid() && r.components==2 && !r.boundaryEdges && !r.nonManifoldEdges &&
          r.nonManifoldVertices==1,"undetected split vertex fan");
    g=tetra();
    g.triangles[0].v1=12;
    bool rejected=false;
    try {inspectSurface(g);} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"invalid connectivity");
}
}
int main() try {
    valid();
    defects();
    std::cout<<"surface edge incidence, vertex fans, components and moments verified\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
