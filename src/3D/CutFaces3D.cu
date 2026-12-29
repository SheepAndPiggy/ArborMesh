#include "CutFaces3D.hpp"
#include "../tools/CutRows.cuh"

namespace mesh3d {
namespace {
using namespace surface;
struct Triangles {
    TriangleView3D wall;
    template<bool emit>
    __device__ unsigned contacts(const BoxD& box,unsigned leaf,CutFace3D* out,
                                 unsigned long long* status) const {
        const auto& bvh=wall.bvh;
        const auto query=toBoxF(box);
        return cut_rows::traverse<kLbvhStackSize>(bvh.triangleCount,bvh.left,bvh.right,
            [&](int node) {return overlaps(bvh.boxes[node],query);},
            [&](unsigned t,unsigned count) {
                if (!overlap_detail::leafHit(bvh.triangles[t],box)) return false;
                const unsigned id=wall.inputIds ? wall.inputIds[t] : t;
                if constexpr (emit) {
                    out[count]={leaf,t,id,wall.bodyIds ? wall.bodyIds[id] : 0};
                } else if (id>=unsigned(bvh.triangleCount) ||
                           (wall.bodyIds && wall.bodyIds[id]>=wall.bodyCount)) {
                    atomicOr(status,2ull);
                }
                return true;
            });
    }
};
} // namespace

CutFaceView3D CutFaces3D::build(octree::OcTreeDeviceView t,surface::TriangleView3D wall,
                                cudaStream_t stream) {
    leaves_=0;
    const auto& b=wall.bvh;
    if (t.grid.overset || !t.count || !t.codes || !t.levels || !t.flags ||
        b.triangleCount<1 || !b.boxes || !b.triangles || (b.triangleCount>1 && (!b.left || !b.right)) ||
        !wall.bodyCount || (wall.bodyCount>1 && !wall.bodyIds))
        throw std::invalid_argument("CUT faces require a complete IBM background and matching surface");
    cut_rows::build(t,Triangles{wall},offsets_,faces_,scratch_,stream);
    leaves_=t.count;
    return view();
}
} // namespace mesh3d
