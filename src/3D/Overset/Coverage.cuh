#pragma once

#include "Overset.hpp"

#include <cfloat>

namespace overset::coverage {

using mesh::Vec3d;
using surface::BoxD;

enum Kind : unsigned char { Skip, Cuboid, Hex, Tet };

struct Cell {
    unsigned index[8]; // tensor order for Hex8
    Kind kind;
};

struct View {
    const Cell* cells;
    const Vec3d* points;
};

__device__ inline Vec3d diff(Vec3d a, Vec3d b) {
    return {a.x-b.x, a.y-b.y, a.z-b.z};
}

__device__ inline Vec3d cross(Vec3d a, Vec3d b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

__device__ inline double normMax(Vec3d a) {
    return fmax(fabs(a.x), fmax(fabs(a.y), fabs(a.z)));
}

__device__ inline bool positive(Vec3d x, Vec3d y, Vec3d z) {
    const auto n = cross(x,y);
    const double det = n.x*z.x + n.y*z.y + n.z*z.z;
    // Allow for rounding in the differences and all six triple products.
    const double area = normMax(x)*normMax(y);
    const double scale = area*normMax(z);
    return area > DBL_MIN && scale > DBL_MIN && isfinite(scale) && isfinite(det) &&
           det > 64*DBL_EPSILON*scale;
}

__global__ static void validate(Cell* cells, const Vec3d* points, unsigned count) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count || cells[i].kind == Skip) return;
    auto& cell = cells[i];
    Vec3d p[8];
    const bool tet = cell.kind == Tet;
    for (int k=0; k<(tet ? 4 : 8); ++k) p[k] = points[cell.index[k]];
    if (tet) {
        if (!positive(diff(p[1],p[0]), diff(p[2],p[0]), diff(p[3],p[0]))) cell.kind = Skip;
        return;
    }
    bool aligned = p[0].x < p[7].x && p[0].y < p[7].y && p[0].z < p[7].z;
    for (int k=0; k<8; ++k) {
        aligned &= p[k].x == (k&1 ? p[7].x : p[0].x) &&
                   p[k].y == (k&2 ? p[7].y : p[0].y) &&
                   p[k].z == (k&4 ? p[7].z : p[0].z);
    }
    if (aligned) {
        cell.kind = Cuboid;
        return;
    }
    // Each Jacobian column is a convex combination of four directed edges.
    // Multilinearity therefore bounds the determinant *throughout* Hex8.
    for (int x=0; x<8; x+=2) for (int j=0; j<4; ++j) for (int z=0; z<4; ++z) {
        const int y = (j&1) + 2*(j&2);
        if (!positive(diff(p[x+1],p[x]),diff(p[y+2],p[y]),diff(p[z+4],p[z]))) {
            cell.kind = Skip;
            return;
        }
    }
}

// appendVolume has already validated the connectivity and corner coordinates.
// Preserve the volume BVH's original cell IDs even for unsupported orders.
struct Data {
    gpu::DeviceArray<Cell> cells;
    gpu::DeviceArray<Vec3d> points;

    explicit Data(const std::vector<Block>& blocks) {
        std::size_t count = 0, vertices = 0;
        for (const auto& b : blocks) {
            count += b.volume.types.size();
            vertices += b.volume.points.size();
        }
        if (vertices > UINT32_MAX) throw std::length_error("too many near-wall vertices");
        points.resizeDiscard(vertices);
        std::vector<Cell> host(count);
        unsigned offset = 0, id = 0;
        for (const auto& b : blocks) {
            const auto& v = b.volume;
            gpu::check(cudaMemcpy(points.data()+offset, v.points.data(), v.points.size()*sizeof(Vec3d),
                                  cudaMemcpyHostToDevice), "upload coverage points");
            for (unsigned i=0; i<v.types.size(); ++i) {
                auto& cell = host[id++];
                cell.kind = v.types[i] == 12 ? Hex : v.types[i] == 10 ? Tet : Skip;
                if (cell.kind == Skip) continue;
                constexpr int vtk[] = {0,1,3,2,4,5,7,6};
                for (int j=0; j<(cell.kind == Tet ? 4 : 8); ++j) {
                    const int k = cell.kind == Tet ? j : vtk[j];
                    cell.index[j] = offset + v.connectivity[v.offsets[i]+k];
                }
            }
            offset += v.points.size();
        }
        cells.upload(host);
        if (count) {
            validate<<<(count+127)/128,128>>>(cells.data(),points.data(),count);
            gpu::check(cudaGetLastError(), "validate coverage cells");
        }
    }

    View view() const { return {cells.data(),points.data()}; }
};

// Lower bound on n dot (p-q), even when the two points are nearly coincident.
// Reversing n gives a lower bound on the negative projection.
__device__ inline double project(Vec3d n, Vec3d p, Vec3d q) {
    const double x = n.x >= 0 ? __dsub_rd(p.x,q.x) : __dsub_ru(p.x,q.x);
    const double y = n.y >= 0 ? __dsub_rd(p.y,q.y) : __dsub_ru(p.y,q.y);
    const double z = n.z >= 0 ? __dsub_rd(p.z,q.z) : __dsub_ru(p.z,q.z);
    return __fma_rd(n.x,x,__fma_rd(n.y,y,__dmul_rd(n.z,z)));
}

// For moving grids with many small background cells per volume element,
// reuse six outward supporting planes. Directed rounding makes this a
// rejection test only. Surviving boxes still require the full proof.
struct Plane { double x,y,z,w; };
struct Planes { Plane face[6]; };

__global__ static void preparePlanes(View view, unsigned count, Planes* planes) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count || view.cells[i].kind!=Hex) return;
    constexpr int quad[][4] = {{0,4,6,2},{1,3,7,5},{0,1,5,4},
                                {2,6,7,3},{0,2,3,1},{4,5,7,6}};
    Vec3d p[8];
    for (int k=0;k<8;++k) p[k]=view.points[view.cells[i].index[k]];
    for (int f=0;f<6;++f) {
        const auto* q=quad[f];
        const auto n=cross(diff(p[q[2]],p[q[0]]),diff(p[q[3]],p[q[1]]));
        double bound=-DBL_MAX;
        for (const auto& v:p) {
            bound=fmax(bound,__fma_ru(n.x,v.x,__fma_ru(n.y,v.y,__dmul_ru(n.z,v.z))));
        }
        planes[i].face[f]={n.x,n.y,n.z,bound};
    }
}

__device__ inline bool possible(View view, surface::LbvhView tree, const unsigned* ids,
                                const BoxD* bounds, const BoxD& box, const Planes* planes) {
    const auto query=surface::toBoxF(box);
    const int base=tree.triangleCount-1;
    int stack[surface::kLbvhStackSize], size=0;
    stack[size++]=0;
    unsigned missing=255;
    while (size) {
        const int node=stack[--size];
        if (!surface::overlaps(tree.boxes[node],query)) continue;
        if (node<base) {
            stack[size++]=tree.left[node];
            stack[size++]=tree.right[node];
            continue;
        }
        const unsigned id=ids[node-base];
        const auto kind=view.cells[id].kind;
        if (kind==Skip) continue;
        unsigned test=missing;
        const auto& b=bounds[id];
        for (int a=0;a<3;++a) {
            constexpr unsigned high[]={0xaa,0xcc,0xf0};
            if (b.lo[a]>box.lo[a]) test &= high[a];
            if (b.hi[a]<box.hi[a]) test &= ~high[a];
            if (b.lo[a]>box.hi[a] || b.hi[a]<box.lo[a]) test=0;
        }
        if (test && kind==Hex) {
            for (int f=0;f<6 && test;++f) {
                const auto n=planes[id].face[f];
                const double z0=__dmul_rd(n.z,box.lo[2]), z1=__dmul_rd(n.z,box.hi[2]);
                #pragma unroll
                for (int k=0;k<8;++k) {
                    const auto x=k&1 ? box.hi[0] : box.lo[0];
                    const auto y=k&2 ? box.hi[1] : box.lo[1];
                    if (__fma_rd(n.x,x,__fma_rd(n.y,y,k&4?z1:z0))>n.w) test &= ~(1u<<k);
                }
            }
        }
        missing &= ~test;
        if (!missing) return true;
    }
    return false;
}

// A positive Jacobian makes the mapped center interior. Any segment from
// there leaving the image must cross a mapped face. Separate the box AND
// center from each face's convex hull (also encloses a bilinear patch).
template<bool Tetrahedron>
__device__ inline bool contains(View view, const Cell& cell, const BoxD& box) {
    constexpr int count = Tetrahedron ? 4 : 8;
    constexpr int tri[][3] = {{1,2,3},{0,3,2},{0,1,3},{0,2,1}};
    constexpr int quad[][4] = {{0,4,6,2},{1,3,7,5},{0,1,5,4},
                                {2,6,7,3},{0,2,3,1},{4,5,7,6}};
    Vec3d p[count];
    for (int k=0; k<count; ++k) p[k] = view.points[cell.index[k]];
    for (int f=0; f<(Tetrahedron ? 4 : 6); ++f) {
        const int* face = Tetrahedron ? tri[f] : quad[f];
        const auto a = p[face[0]], b = p[face[1]], c = p[face[2]];
        const auto n = Tetrahedron ? cross(diff(b,a),diff(c,a))
                                   : cross(diff(c,a),diff(p[face[3]],b));
        const Vec3d q{n.x >= 0 ? box.hi[0] : box.lo[0], n.y >= 0 ? box.hi[1] : box.lo[1],
                      n.z >= 0 ? box.hi[2] : box.lo[2]};
        double gap = DBL_MAX;
        for (int k=0; k<(Tetrahedron ? 3 : 4); ++k) {
            const double d = project(n,p[face[k]],q);
            if (!(d >= 0)) return false;
            gap = fmin(gap,d);
        }
        double center = 0;
        for (int k=0; k<count; ++k) {
            center = __dadd_rd(center,project({-n.x,-n.y,-n.z},p[k],q));
        }
        if (!(__fma_rd(double(count),gap,center) > 0)) return false;
    }
    return true;
}

__device__ inline bool covered(View view, surface::LbvhView tree, const unsigned* ids,
                               const BoxD* bounds, const BoxD& box) {
    if (!tree.triangleCount) return false;
    const int base = tree.triangleCount-1;
    int stack[surface::kLbvhStackSize];
    BoxD pending[12], part = box;
    int depth = 0;
    // A finite budget only limits successful proofs. Any unresolved part
    // keeps the background leaf, including slits between covered corners.
    for (int work=0; work<127; ++work) {
        const auto query = surface::toBoxF(part);
        int size = 0, axis = -1, candidates = 0;
        unsigned corners = 0;
        double split = 0, score = 0;
        bool inside = false;
        stack[size++] = 0;
        while (size) {
            const int node = stack[--size];
            if (!surface::overlaps(tree.boxes[node],query)) continue;
            if (node < base) {
                stack[size++] = tree.left[node];
                stack[size++] = tree.right[node];
                continue;
            }
            const unsigned id = ids[node-base];
            const auto& cell = view.cells[id];
            if (cell.kind == Skip) continue;
            const auto& b = bounds[id];
            unsigned mask = 255;
            bool overlap = true;
            for (int a=0; a<3; ++a) {
                constexpr unsigned high[] = {0xaa,0xcc,0xf0};
                if (b.lo[a] >= part.hi[a] || b.hi[a] <= part.lo[a]) {
                    overlap = false;
                    break;
                }
                if (b.lo[a] > part.lo[a]) mask &= high[a];
                if (b.hi[a] < part.hi[a]) mask &= ~high[a];
            }
            if (!overlap) continue;
            ++candidates;
            if (mask == 255 && (cell.kind == Cuboid ||
                (cell.kind == Tet ? contains<true>(view,cell,part) : contains<false>(view,cell,part)))) {
                inside = true;
                break;
            }
            // Before entering the subdivision loop, reject ordinary Top
            // crossings. A tilted cell's AABB can contain all eight corners
            // even when its actual volume covers only one.
            if (work == 0 && cell.kind != Cuboid) {
                unsigned pendingCorners = mask & ~corners;
                while (pendingCorners) {
                    const int k = __ffs(pendingCorners) - 1;
                    pendingCorners &= pendingCorners - 1;
                    BoxD corner;
                    for (int a = 0; a < 3; ++a) {
                        corner.lo[a] = corner.hi[a] = (k & (1 << a)) ? part.hi[a] : part.lo[a];
                    }
                    if (cell.kind == Tet ? contains<true>(view, cell, corner)
                                         : contains<false>(view, cell, corner)) corners |= 1u << k;
                }
            } else {
                corners |= mask;
            }
            // Include interior layers in the split search even if their
            // bounds contain none of this part's corners.
            for (int a=0; a<3; ++a) {
                const double s = b.lo[a] > part.lo[a] ? b.lo[a] : b.hi[a];
                const double balance = fmin(s-part.lo[a],part.hi[a]-s);
                if (balance > score) {
                    score = balance;
                    axis = a;
                    split = s;
                }
            }
        }
        if (inside) {
            if (!depth) return true;
            part = pending[--depth];
            continue;
        }
        if (corners != 255 || candidates < 2 || depth == 12) return false;
        if (axis < 0) {
            axis = 0;
            for (int a=1; a<3; ++a) {
                if (part.hi[a]-part.lo[a] > part.hi[axis]-part.lo[axis]) axis = a;
            }
            split = (part.lo[axis]+part.hi[axis])*0.5;
            if (!(split > part.lo[axis] && split < part.hi[axis])) return false;
        }
        pending[depth] = part;
        pending[depth++].lo[axis] = split;
        part.hi[axis] = split;
    }
    return false;
}

} // namespace overset::coverage
