#include "CutFaces3D.hpp"
#include "FixedMotion3D.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace mesh3d;
using namespace octree;
void check(bool ok,const char* why) {if (!ok) throw std::runtime_error(why);}

template<class T>
std::vector<T> copy(const T* d,std::size_t n) {
    std::vector<T> result(n);
    if (n) gpu::check(cudaMemcpy(result.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost),"read test array");
    return result;
}

__global__ void measure(CutFaceView3D v,OcTreeDeviceView tree,surface::TriangleView3D wall,
                        FaceMeasure3D* fragments,CutPolygon3D* polys) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<v.count) {
        fragments[i]=v.faces[i].measure(tree,wall);
        v.faces[i].polygon(tree,wall,polys[i]);
    }
}

void checkPolygon(const CutPolygon3D& poly,const surface::TriangleD& tri,
                  const surface::BoxD& box,const FaceMeasure3D& part) {
    check(poly.count>=0 && poly.count<=9,"clip size");
    double area=0;
    auto normal=[](const double* p,const double* a,const double* b) {
        std::array<double,3> n;
        for (int j=0;j<3;++j) {
            const int u=(j+1)%3,v=(j+2)%3;
            n[j]=(a[u]-p[u])*(b[v]-p[v])-(a[v]-p[v])*(b[u]-p[u]);
        }
        return n;
    };
    const auto n=normal(tri.v[0],tri.v[1],tri.v[2]);
    for (int k=0;k<poly.count;++k) {
        const auto& p=poly.vertices[k];
        const auto w=p.barycentric;
        check(std::abs(w[0]+w[1]+w[2]-1)<2e-14,"barycentric sum");
        unsigned mask=0;
        for (int a=0;a<3;++a) {
            check(w[a]>=-1e-14 && w[a]<=1+1e-14,"negative barycentric weight");
            const double x=w[0]*tri.v[0][a]+w[1]*tri.v[1][a]+w[2]*tri.v[2][a];
            check(std::abs(x-p.xyz[a])<1e-13 && x>=box.lo[a]-1e-13 && x<=box.hi[a]+1e-13,
                  "clipped point reconstruction");
            if (p.xyz[a]==box.lo[a]) mask|=1u<<(2*a);
            if (p.xyz[a]==box.hi[a]) mask|=1u<<(2*a+1);
        }
        check(poly.planeMask[k]==mask,"clip plane bits");
        if (k>=2) {
            const auto m=normal(poly.vertices[0].xyz,poly.vertices[k-1].xyz,p.xyz);
            check(n[0]*m[0]+n[1]*m[1]+n[2]*m[2]>=-1e-15,"reversed winding");
            area+=.5*std::hypot(m[0],m[1],m[2]);
        }
    }
    check(std::abs((poly.ownsArea ? area : 0.)-part.area)<1e-13,"polygon area ownership");
}

void verify(CutFaces3D& table,OcTreeDeviceView tree,surface::TriangleView3D wall,cudaStream_t stream) {
    const auto v=table.build(tree,wall,stream);
    gpu::DeviceArray<FaceMeasure3D> fragments(v.count);
    gpu::DeviceArray<CutPolygon3D> polys(v.count);
    if (v.count) {
        gpu::check(cudaMemsetAsync(polys.data(),0,v.count*sizeof(CutPolygon3D),stream),"clear polygon test");
        measure<<<(v.count+127)/128,128,0,stream>>>(v,tree,wall,fragments.data(),polys.data());
    }
    gpu::check(cudaStreamSynchronize(stream),"finish CUT associations");
    const auto offsets=copy(v.offsets,v.leaves+1);
    const auto rows=copy(v.faces,v.count);
    const auto codes=copy(tree.codes,tree.count);
    const auto levels=copy(tree.levels,tree.count);
    const auto flags=copy(tree.flags,tree.count);
    const auto triangles=copy(wall.bvh.triangles,wall.bvh.triangleCount);
    const auto ids=copy(wall.inputIds,wall.inputIds ? triangles.size() : 0);
    const auto bodies=copy(wall.bodyIds,wall.bodyIds ? triangles.size() : 0);
    const auto pieces=fragments.download();
    const auto polygons=polys.download();
    std::vector<std::array<double,4>> sum(triangles.size());
    check(v.leaves==tree.count && offsets.front()==0 && offsets.back()==v.count,"bad CUT table bounds");
    for (unsigned i=0;i<tree.count;++i) {
        std::vector<unsigned> actual,expected;
        const auto box=cellBox(tree.grid,codes[i],levels[i]);
        for (unsigned j=0;j<triangles.size();++j)
            if (surface::triangleIntersectsBox(triangles[j],box)) expected.push_back(j);
        check(!expected.empty()==bool(flags[i]&LeafSurface),"CUT flag disagrees with direct search");
        for (auto k=offsets[i];k<offsets[i+1];++k) {
            const auto r=rows.at(k);
            const auto id=ids.empty() ? r.triangle : ids.at(r.triangle);
            check(r.leaf==i && r.inputId==id && r.bodyId==(bodies.empty()?0:bodies.at(id)),"identity lost");
            const auto part=pieces[k];
            check(polygons[k].inputId==r.inputId && polygons[k].bodyId==r.bodyId,"polygon provenance");
            checkPolygon(polygons[k],triangles[r.triangle],box,part);
            check(std::isfinite(part.area) && part.area>=0,"invalid fragment");
            if (part.area>0) {
                auto& total=sum[r.triangle];
                total[0]+=part.area;
                double p[]={part.centroid.x,part.centroid.y,part.centroid.z};
                for (int a=0;a<3;++a) {
                    check(p[a]>=box.lo[a]-1e-14 && p[a]<=box.hi[a]+1e-14,"centroid outside leaf");
                    total[a+1]+=part.area*p[a];
                }
            }
            actual.push_back(r.triangle);
        }
        std::sort(actual.begin(),actual.end());
        check(actual==expected,"missed or duplicate triangle");
    }
    if (!v.count) return;
    // The test surfaces lie entirely in the domain. Each original
    // triangle must be integrated once, even on an interior lattice plane.
    for (unsigned j=0;j<triangles.size();++j) {
        const auto& p=triangles[j].v;
        double a[3],b[3];
        for (int k=0;k<3;++k) {a[k]=p[1][k]-p[0][k]; b[k]=p[2][k]-p[0][k];}
        const double area=.5*std::hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);
        check(std::abs(sum[j][0]-area)<1e-13,"duplicate or lost triangle area");
        for (int k=0;k<3;++k)
            check(std::abs(sum[j][k+1]-area*(p[0][k]+p[1][k]+p[2][k])/3)<1e-13,"first moment");
    }
}

void analyticPolygon() {
    GridGeometry g;
    g.rootCount[2]=g.unitCount[2]=2;
    g.upper[0]=g.upper[1]=1.;
    g.upper[2]=2.;
    MortonCode codes[]={0,morton::encode(0,0,1)};
    Level levels[]={1,1};
    OcTreeDeviceView tree{codes,levels,nullptr,nullptr,2,g};
    surface::TriangleD tri{{{-.5,.25,1},{.5,.25,1},{.5,.75,1}}};
    surface::TriangleView3D wall{};
    wall.bvh.triangles=&tri;
    for (unsigned i=0;i<2;++i) {
        const CutFace3D f{i,0,77,3};
        CutPolygon3D poly{};
        f.polygon(tree,wall,poly);
        check(poly.inputId==77 && poly.bodyId==3 && poly.count==4,"analytic clipped trapezoid");
        check(poly.ownsArea==bool(i),"coplanar side");
        unsigned intersections=0;
        for (unsigned j=0;j<4;++j) {
            const auto mask=poly.edgePlanes(j);
            check(mask&(1u<<(5-i)),"missing coplanar edge");
            if (mask&1u) ++intersections;
        }
        check(intersections==1 && !poly.edgePlanes(4),"box plane segment");
        checkPolygon(poly,tri,cellBox(g,codes[i],levels[i]),f.measure(tree,wall));
        check(std::abs(f.measure(tree,wall).area-(i ? .1875 : 0.))<1.e-15,"analytic area");
    }
}

void deep(CutFaces3D& table,cudaStream_t stream) {
    // Deliberately exceed LBVH stack capacity.
    constexpr int n=151;
    std::vector<int> left(n-1),right(n-1);
    for (int i=0;i<n-1;++i) {
        left[i]=i==n-2 ? 2*n-2 : i+1;
        right[i]=n-1+i;
    }
    gpu::DeviceArray<int> l,r;
    gpu::DeviceArray<surface::TriangleD> tris;
    gpu::DeviceArray<surface::BoxF> boxes;
    l.upload(left);
    r.upload(right);
    tris.upload(std::vector<surface::TriangleD>(n,{{{.2,.2,.2},{.4,.2,.2},{.2,.4,.2}}}));
    boxes.upload(std::vector<surface::BoxF>(2*n-1,{{0,0,0},{1,1,1}}));
    surface::TriangleView3D wall{{boxes.data(),l.data(),r.data(),tris.data(),nullptr,nullptr,n}};
    OcTreeData t({{0,0,0},{1,1,1}},{1,1,1});
    t.setFlags(LeafSurface);
    gpu::check(cudaDeviceSynchronize(),"ready deep tree");
    verify(table,t.deviceView(),wall,stream);
    check(table.view().count==n,"large contact count truncated");
}

void cases(CutFaces3D& table,cudaStream_t stream) {
    const mesh::Geometry sheet{{{.5,.125,.125},{.5,.875,.125},{.5,.875,.875},{.5,.125,.875}},
                               {{0,1,2},{0,2,3}}};
    surface::SurfaceData geo(sheet);
    surface::TriangleView3D wall{geo.view(),geo.sortedTriangleIds().data()};
    OcTreeData tree({{0,0,0},{1,1,1}},{.5,.5,.5});
    tree.refineToSurface(geo,3);
    tree.balance();
    verify(table,tree.deviceView(),wall,stream);
    auto invalid=wall;
    gpu::DeviceArray<unsigned> broken;
    broken.upload({0,2});
    invalid.inputIds=broken.data();
    gpu::check(cudaDeviceSynchronize(),"ready invalid mapping");
    bool bad=false;
    try {table.build(tree.deviceView(),invalid,stream);} catch (const std::invalid_argument&) {bad=true;}
    check(bad && !table.view().leaves,"bad triangle permutation accepted");
    const std::array surfaces{sheet,sheet};
    MotionGrid3D cfg{{{-1,-1,-1},{2,2,2}},{1,1,1},{-0.8,-0.8,-0.8},4,
                     {{-.4,0,0},{1.4,1,1}},1};
    cfg.classifyZones=false;
    for (bool adaptive:{false,true}) {
        IbmMotion3D motion(cfg,surfaces,adaptive);
        std::array<Pose3D,2> poses{};
        for (double d:{.2,.03,-.31}) {
            poses[0].translation.x=d;
            poses[1].translation.x=-d;
            poses[0].pivot=poses[1].pivot={.5,.5,.5};
            poses[0].axis={1,2,3};
            poses[0].radians=d;
            const auto t=motion.updateBodies(poses);
            gpu::check(cudaDeviceSynchronize(),"ready motion tree");
            verify(table,t,motion.surfaceView(),stream);
        }
    }
    OcTreeData limit({{0,0,0},{.5,1,1}},{.5,1,1});
    limit.refineToSurface(geo,4);
    limit.balance();
    verify(table,limit.deviceView(),wall,stream);
    OcTreeData outside({{-2,-2,-2},{-1,-1,-1}},{1,1,1});
    verify(table,outside.deviceView(),wall,stream);
    check(table.view().count==0,"spurious CUT rows");
    outside.setFlags(LeafSurface);
    gpu::check(cudaDeviceSynchronize(),"ready mismatched flags");
    bool rejected=false;
    try {table.build(outside.deviceView(),wall,stream);} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected && !table.view().leaves,"mismatched CUT flags accepted");
}
}
int main() try {
    analyticPolygon();
    cudaStream_t stream;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    CutFaces3D table;
    cases(table,stream);
    deep(table,stream);
    gpu::check(cudaStreamDestroy(stream),"finish stream");
    std::cout<<"CUT triangle membership, identities and deep traversal verified\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
