#pragma once
#include "Coverage.cuh"

// Secondary test for deformed HEX8s that fail the inexpensive all-edge
// sufficient condition. The determinant is triquadratic on [0,1]^3.
// Bound it in the tensor Bernstein basis, subdividing uncertain boxes.
namespace overset::extension {
using coverage::diff;
using coverage::normMax;
using mesh::Vec3d;

__device__ inline Vec3d mix(Vec3d a,Vec3d b,double t) {
    return {(1-t)*a.x+t*b.x,(1-t)*a.y+t*b.y,(1-t)*a.z+t*b.z};
}

__device__ inline Vec3d derivative(const Vec3d* p, int axis, double u, double v, double scale) {
    const int a=1<<axis, b=1<<((axis+1)%3), c=1<<((axis+2)%3);
    const auto lo=mix(diff(p[a],p[0]),diff(p[b+a],p[b]),u);
    const auto hi=mix(diff(p[c+a],p[c]),diff(p[c+b+a],p[c+b]),u);
    const auto d=mix(lo,hi,v);
    return {d.x/scale,d.y/scale,d.z/scale};
}

__device__ inline bool positiveHex(const DeviceNearCell& cell) {
    Vec3d p[8];
    for (int i=0;i<8;++i) p[i]=cell[i];
    double scale[3]={};
    for (int a=0;a<3;++a) {
        const int bit=1<<a;
        for (int i=0;i<8;++i) if (!(i&bit))
            scale[a]=fmax(scale[a],normMax(diff(p[i+bit],p[i])));
        if (!(scale[a]>DBL_MIN && isfinite(scale[a]))) return false;
    }
    // Scale each column by its largest edge component. Leave headroom
    // for summation and three changes of basis. Reject uncertain signs.
    constexpr double tolerance=8192*DBL_EPSILON;
    unsigned depth=0, code=0;
    for (;;) {
        double origin[3]{};
        double h=1;
        for (unsigned k=depth;k>0;--k) {
            const unsigned octant=(code>>(3*(k-1)))&7;
            h*=.5;
            for (int d=0;d<3;++d) if (octant&(1u<<d)) origin[d]+=h;
        }
        double values[27];
        for (int i=0;i<27;++i) {
            const double x=origin[0]+.5*h*(i%3);
            const double y=origin[1]+.5*h*(i/3%3);
            const double z=origin[2]+.5*h*(i/9);
            const auto a=derivative(p,0,y,z,scale[0]);
            const auto b=derivative(p,1,z,x,scale[1]);
            const auto c=derivative(p,2,x,y,scale[2]);
            const auto n=coverage::cross(a,b);
            values[i]=n.x*c.x+n.y*c.y+n.z*c.z;
            if (!(values[i]>tolerance)) return false;
        }
        for (int stride=1;stride<=9;stride*=3)
            for (int i=0;i<27;++i) if ((i/stride)%3==1)
                values[i]=2*values[i]-.5*(values[i-stride]+values[i+stride]);
        bool positive=true;
        for (const auto v:values) positive &= v>tolerance;
        if (!positive) {
            if (depth==3) return false;
            code<<=3;
            ++depth;
            continue;
        }
        while (depth && (code&7)==7) { code>>=3; --depth; }
        if (!depth) return true;
        ++code;
    }
}

__global__ static void checkCells(const DeviceNearCell* near, coverage::Cell* cells,
                                  unsigned n, unsigned* bad) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || cells[i].kind!=coverage::Skip) return;
    if (!near[i].tet() && positiveHex(near[i])) cells[i].kind=coverage::Hex;
    else atomicMin(bad,i);
}
} // namespace overset::extension
