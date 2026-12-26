// Linux benchmark only. Link with --wrap=cudaMalloc,--wrap=cudaFree.
// Run one case per process so the allocation high-water mark is unambiguous.
#include "OversetMotion3D.hpp"
#include "VtuReader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numbers>
#include <unordered_map>

namespace {
std::unordered_map<void*,std::size_t> allocations;
std::size_t live = 0, peak = 0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    const auto status = __real_cudaMalloc(p,n);
    if (status == cudaSuccess && n) {
        allocations.emplace(*p,n);
        live += n;
        peak = std::max(peak,live);
    }
    return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    const auto status = __real_cudaFree(p);
    if (status==cudaSuccess && p) {
        auto it=allocations.find(p);
        if (it!=allocations.end()) { live-=it->second; allocations.erase(it); }
    }
    return status;
}

namespace {
using Pose = octree::Pose3D;
using Frame = std::array<Pose,2>;

template<class T>
void dump(const T* p, std::size_t count) {
    if (!p || !count) return;
    std::vector<T> host(count);
    gpu::check(cudaMemcpy(host.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost),"verify frame");
    if (std::fwrite(host.data(),sizeof(T),count,stdout)!=count) throw std::runtime_error("frame output");
}

void run(const std::filesystem::path& dir, bool ibm, bool adaptive, int level, bool sized, int repeats) {
    std::ifstream input(dir/"poses.txt");
    double time;
    std::vector<Frame> poses;
    while (input>>time) {
        Frame frame;
        for (auto& p:frame) {
            auto& a=p.axis; auto& b=p.pivot; auto& t=p.translation;
            if (!(input>>b.x>>b.y>>b.z>>a.x>>a.y>>a.z>>p.radians>>t.x>>t.y>>t.z))
                throw std::runtime_error("bad twin poses");
            p.radians*=std::numbers::pi/180;
        }
        poses.push_back(frame);
    }
    if (poses.size()!=65 || !input.eof()) throw std::runtime_error("expected 65 twin frames");
    mesh::Geometry wall;
    overset::Block block;
    if (ibm) wall=mesh::readVtu((dir/"ibm/wing.vtu").string()).geometry;
    else {
        block.wall=mesh::readVtu((dir/"overset/wall.vtu").string());
        block.volume=overset::readVolume(dir/"overset/volume.vtu");
        block.top=mesh::readVtu((dir/"overset/top.vtu").string());
    }
    octree::Domain envelope{{2,1,1},{-1,-1,-1}};
    for (int j=0;j<2;++j) {
        std::vector<Pose> track;
        for (auto& f:poses) track.push_back(f[j]);
        const auto [a,b]=octree::motionEnvelope(ibm?wall:block.top.geometry,track);
        auto& l=envelope.min; auto& h=envelope.max;
        l={std::min(l.x,a.x),std::min(l.y,a.y),std::min(l.z,a.z)};
        h={std::max(h.x,b.x),std::max(h.y,b.y),std::max(h.z,b.z)};
    }
    octree::MotionGrid3D grid{{{-1,-1,-1},{2,1,1}},{.5,.5,.5},{-.9,-.9,-.9},
                              octree::Level(level),envelope,2};
    if (sized) grid.sizing=feature::SizeFieldOptions{20,4,1.5,45};
    std::unique_ptr<octree::IbmMotion3D> im;
    std::unique_ptr<overset::Motion3D> ov;
    if (ibm) im=std::make_unique<octree::IbmMotion3D>(grid,std::array{wall,wall},adaptive);
    else ov=std::make_unique<overset::Motion3D>(grid,std::vector{block,block},adaptive);
    if (repeats) std::cout<<"repeat,frame,ms,leaves,active,links,live_bytes,peak_bytes,partition_leaves\n";
    for (int r=0; r<=repeats; ++r) {
        for (unsigned i=0;i<poses.size();++i) {
            const auto start=std::chrono::steady_clock::now();
            overset::MotionView v{};
            if (ibm) v.tree=im->updateBodies(poses[i]);
            else v=ov->updateBodies(poses[i]);
            gpu::check(cudaDeviceSynchronize(),"synchronize twin frame");
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            const auto& t=v.tree;
            if (!repeats) {
                std::uint64_t info[]={t.count,v.backgroundCount,v.linkCount};
                std::fwrite(info,sizeof(info),1,stdout);
                dump(t.codes,t.count);
                dump(t.levels,t.count);
                dump(t.flags,t.count);
                dump(t.zones,t.count);
                dump(v.active,v.backgroundCount);
                dump(v.topBlock,v.backgroundCount);
                dump(v.links,v.linkCount);
            } else if (r) {
                std::size_t partition=t.count;
#ifndef TWIN_BASELINE
                partition=ibm ? im->partitionLeafCount() : v.partitionLeaves;
#endif
                std::cout<<r<<','<<i<<','<<ms<<','<<t.count<<','<<(ibm?t.count:v.backgroundCount+v.nearCount)
                         <<','<<v.linkCount<<','<<live<<','<<peak<<','<<partition<<'\n';
            }
        }
    }
}
}
int main(int argc,char** argv) {
    try {
        if (argc!=7) throw std::invalid_argument("twin DIR ibm|overset fixed|adaptive LEVEL SIZED REPEATS");
        const auto level=std::stoi(argv[4]), repeats=std::stoi(argv[6]);
        const std::string kind=argv[2], mode=argv[3];
        if ((kind!="ibm" && kind!="overset") || (mode!="fixed" && mode!="adaptive") ||
            level<1 || level>22 || repeats<0) throw std::invalid_argument("invalid benchmark parameters");
        run(argv[1],kind=="ibm",mode=="adaptive",level,std::stoi(argv[5])!=0,repeats);
        if (!allocations.empty() || !peak) throw std::runtime_error("unexpected device allocation accounting");
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
