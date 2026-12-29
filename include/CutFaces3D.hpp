#pragma once
#include "OcTreeData.hpp"
#include "TriangleClip3D.cuh"

namespace mesh3d {

struct FaceMeasure3D {
    double area=0;
    mesh::Vec3d centroid{}; // defined only for positive area
};

// Optional geometric detail for one closed contact. Only vertices [0,count)
// are defined. A point or line touch is not a positive-area surface patch.
struct CutPolygon3D {
    surface::TrianglePoint3D vertices[10];
    unsigned inputId,bodyId;
    int count; // negative if the bounded clip buffer overflowed
    bool ownsArea;
    std::uint8_t planeMask[10]; // bits -x,+x,-y,+y,-z,+z

    // Edge i goes from i to (i+1)%count. A two-point line has one edge.
    OCTREE_HD unsigned edgePlanes(unsigned i) const {
        if (count<2 || i>=unsigned(count==2 ? 1 : count)) return 0;
        return planeMask[i]&planeMask[i+1==unsigned(count) ? 0 : i+1];
    }
};

// One closed triangle/leaf contact. The two indices differ under BVH sorting.
struct CutFace3D {
    unsigned leaf,triangle; // complete background, current BVH
    unsigned inputId,bodyId; // concatenated input triangle and zero-based body

    OCTREE_HD static bool owns(const octree::GridGeometry& g,const surface::BoxD& box,
                               const surface::TriangleD& tri) {
        for (int d=0;d<3;++d)
            if (box.hi[d]!=g.upper[d] && box.hi[d]==tri.v[0][d] &&
                box.hi[d]==tri.v[1][d] && box.hi[d]==tri.v[2][d]) return false;
        return true;
    }

    // Vertices retain triangle winding. Barycentric coordinates are clipped
    // with the points, avoiding an inverse solve on thin triangles.
    OCTREE_HD void polygon(octree::OcTreeDeviceView t,surface::TriangleView3D wall,
                           CutPolygon3D& out) const {
        const auto box=octree::cellBox(t.grid,t.codes[leaf],t.levels[leaf]);
        const auto& tri=wall.bvh.triangles[triangle];
        surface::TrianglePoint3D scratch[10];
        out.inputId=inputId;
        out.bodyId=bodyId;
        out.count=surface::clip_detail::clip(tri,box,out.vertices,scratch);
        out.ownsArea=owns(t.grid,box,tri);
        for (int i=0;i<out.count;++i) {
            unsigned mask=0;
            for (int d=0;d<3;++d) {
                mask|=unsigned(out.vertices[i].xyz[d]==box.lo[d])<<(2*d);
                mask|=unsigned(out.vertices[i].xyz[d]==box.hi[d])<<(2*d+1);
            }
            out.planeMask[i]=std::uint8_t(mask);
        }
    }

    // A coplanar fragment belongs to the leaf with the matching lower
    // face. The upper domain plane is included as well. Never discard a
    // contact from the table just because its area contribution is zero.
    OCTREE_HD FaceMeasure3D measure(octree::OcTreeDeviceView t,surface::TriangleView3D wall) const {
        const auto box=octree::cellBox(t.grid,t.codes[leaf],t.levels[leaf]);
        const auto& tri=wall.bvh.triangles[triangle];
        if (!owns(t.grid,box,tri)) return {};
        surface::clip_detail::Vertex poly[2][10];
        const int count=surface::clip_detail::polygon(tri,box,poly);
        if (count<0) return {NAN,{}};
        if (count<3) return {};
        const auto* origin=poly[0][0].xyz;
        double area=0,center[3]{};
        for (int i=2;i<count;++i) {
            double a[3],b[3],cross[3];
            for (int k=0;k<3;++k) {
                a[k]=poly[0][i-1].xyz[k]-origin[k];
                b[k]=poly[0][i].xyz[k]-origin[k];
            }
            for (int k=0;k<3;++k) {
                const int u=(k+1)%3,v=(k+2)%3;
                const double q=a[v]*b[u];
                cross[k]=fma(a[u],b[v],-q)-fma(a[v],b[u],-q);
            }
            const double part=.5*hypot(cross[0],hypot(cross[1],cross[2]));
            if (part==0) continue;
            area+=part;
            for (int k=0;k<3;++k) center[k]+=(part/area)*((a[k]+b[k])/3-center[k]);
        }
        if (area==0) return {};
        return {area,{origin[0]+center[0],origin[1]+center[1],origin[2]+center[2]}};
    }
};

struct CutFaceView3D {
    // Entries for leaf i are faces[offsets[i]..offsets[i+1]).
    const std::uint64_t* offsets=nullptr;
    const CutFace3D* faces=nullptr;
    std::uint64_t count=0;
    unsigned leaves=0;
};

// Optional device table. Pass exact IBM LeafSurface flags and the matching
// posed wall. Includes edge and vertex contacts, without area ownership.
// Rebuild after either geometry or topology changes. Finish consumers before
// the next build attempt or destruction. The fill is ordered on stream.
class CutFaces3D {
public:
    CutFaceView3D build(octree::OcTreeDeviceView tree,surface::TriangleView3D wall,
                        cudaStream_t stream=nullptr);
    CutFaceView3D view() const {
        if (!leaves_ || offsets_.empty()) return {};
        return {offsets_.data(),faces_.data(),faces_.size(),leaves_};
    }
private:
    unsigned leaves_=0;
    gpu::DeviceArray<std::uint64_t> offsets_;
    gpu::DeviceArray<CutFace3D> faces_;
    gpu::DeviceArray<std::byte> scratch_;
};
} // namespace mesh3d
