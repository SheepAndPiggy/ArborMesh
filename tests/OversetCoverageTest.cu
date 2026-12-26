#include "../src/3D/Overset/Coverage.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using overset::Block;
using surface::BoxD;

__global__ void test(overset::coverage::View view, surface::LbvhView tree, const unsigned* ids,
                     const BoxD* bounds, BoxD box, const overset::coverage::Planes* planes, unsigned* result) {
    *result = overset::coverage::covered(view,tree,ids,bounds,box);
    if (*result && !overset::coverage::possible(view,tree,ids,bounds,box,planes)) *result=2;
}

void check(const std::vector<Block>& blocks, BoxD box, bool expected, const char* message) {
    std::vector<BoxD> boxes;
    for (const auto& b : blocks) {
        const auto& v = b.volume;
        for (unsigned i=0; i<v.types.size(); ++i) {
            BoxD bounds{};
            for (unsigned j=v.offsets[i]; j<v.offsets[i+1]; ++j) {
                const auto p = v.points[v.connectivity[j]];
                const double x[] = {p.x,p.y,p.z};
                for (int a=0; a<3; ++a) {
                    bounds.lo[a] = j == v.offsets[i] ? x[a] : std::min(bounds.lo[a],x[a]);
                    bounds.hi[a] = j == v.offsets[i] ? x[a] : std::max(bounds.hi[a],x[a]);
                }
            }
            boxes.push_back(bounds);
        }
    }
    surface::BoxTree tree(boxes);
    gpu::DeviceArray<BoxD> bounds;
    bounds.upload(boxes);
    overset::coverage::Data data(blocks);
    gpu::DeviceArray<unsigned> result(1);
    gpu::DeviceArray<overset::coverage::Planes> planes(boxes.size());
    overset::coverage::preparePlanes<<<(boxes.size()+127)/128,128>>>(data.view(),boxes.size(),planes.data());
    test<<<1,1>>>(data.view(),tree.view(),tree.sortedIds(),bounds.data(),box,planes.data(),result.data());
    gpu::check(cudaGetLastError(), "test volume coverage");
    if (result.download()[0] != expected) throw std::runtime_error(message);
}

void addHex(Block& block, double lo, double hi, double shear = 0) {
    auto& v = block.volume;
    for (int i : {0,1,3,2,4,5,7,6}) {
        const double y = i&2 ? 1 : 0;
        v.connectivity.push_back(v.points.size());
        v.points.push_back({(i&1 ? hi : lo) + y*shear, y, i&4 ? 1.0 : 0.0});
    }
    v.types.push_back(12);
    v.offsets.push_back(v.connectivity.size());
}

void run() {
    const BoxD unit{{0,0,0},{1,1,1}};
    Block left, right;
    addHex(left,0,.37);
    addHex(right,.37,1);
    check({right,left},unit,true,"shared boundary between blocks");
    Block slit = left;
    addHex(slit,std::nextafter(.37,1.),1);
    check({slit},unit,false,"one-ULP slit between covered corners");
    addHex(left,.36,1);
    check({left},unit,true,"same-block overlap");
    Block layers;
    for (int i=0; i<24; ++i) addHex(layers,i/24.,(i+1)/24.);
    check({layers},unit,true,"multiple thin layers");
    Block skew;
    addHex(skew,0,1,.5);
    check({skew},{{.5,0,0},{1,1,1}},true,"skewed Hex8 interior");
    check({skew},{{.2,.8,.1},{.3,.9,.2}},false,"skewed Hex8 bounding box");
    Block skewPair;
    addHex(skewPair,-.5,.6,.25);
    addHex(skewPair,.25,1,.25);
    check({skewPair},unit,true,"skewed Hex8 union");
    Block skewSlit;
    addHex(skewSlit,-.5,.25,.25);
    addHex(skewSlit,.251,1,.25);
    check({skewSlit},unit,false,"oblique slit between covered corners");
    Block warped;
    addHex(warped,0,1);
    warped.volume.points[6].z = .8;
    check({warped},{{.1,.1,.1},{.4,.4,.4}},true,"warped Hex8 interior");
    check({warped},{{.8,.8,.9},{.9,.9,1}},false,"warped face cut");
    warped.volume.points[6].z = -.1;
    check({warped},{{.1,.1,.1},{.2,.2,.2}},false,"folded Hex8");
    Block tet;
    tet.volume.points = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    tet.volume.types = {10};
    tet.volume.connectivity = {0,1,2,3};
    tet.volume.offsets = {0,4};
    check({tet},{{0,0,0},{.25,.25,.25}},true,"Tet4 interior");
    check({tet},{{.25,.25,.25},{.5,.5,.5}},false,"Tet4 sloping face cut");
    std::swap(tet.volume.points[0],tet.volume.points[1]);
    check({tet},{{0,0,0},{.25,.25,.25}},false,"inverted Tet4");
}
}

int main() {
    try {
        run();
        std::cout << "OverSet volume coverage checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
