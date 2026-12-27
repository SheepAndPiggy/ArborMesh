#include "ArborMesh3D.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace mesh3d;
using namespace octree;

void require(bool valid,const char* what) {if (!valid) throw std::runtime_error(what);}
template<class E,class F> void reject(F f) {
    try {f();} catch (const E&) {return;}
    throw std::runtime_error("invalid leaf mapping accepted");
}

__global__ void inspect(LeafMapView3D v,uint3* a,uint3* b) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<=v.oldCount) {
        const auto row=v.newForOld(i);
        a[i]={row.begin,row.end,unsigned(row.change)};
    }
    if (i<=v.newCount) {
        const auto row=v.oldForNew(i);
        b[i]={row.begin,row.end,unsigned(row.change)};
    }
}

using Boxes=std::vector<surface::BoxD>;
Boxes bounds(const OcTreeData& t) {
    const auto d=t.download();
    Boxes result;
    for (unsigned i=0;i<d.codes.size();++i)
        result.push_back(cellBox(t.grid(),d.codes[i],d.levels[i]));
    return result;
}

long double intersection(const surface::BoxD& a,const surface::BoxD& b) {
    long double volume=1;
    for (int k=0;k<3;++k) {
        const long double lo=std::max(a.lo[k],b.lo[k]),hi=std::min(a.hi[k],b.hi[k]);
        if (hi<=lo) return 0;
        volume*=hi-lo;
    }
    return volume;
}

// Independent all-pairs geometric oracle. In particular, a Morton gap
// between roots has zero volume and touching cells must not be mapped.
void verify(LeafMapView3D v,const Boxes& before,const Boxes& after,cudaStream_t stream=nullptr) {
    require(before.size()==v.oldCount && after.size()==v.newCount,"wrong map dimensions");
    gpu::DeviceArray<uint3> left(v.oldCount+1),right(v.newCount+1);
    inspect<<<(std::max(v.oldCount,v.newCount)+128)/128,128,0,stream>>>(v,left.data(),right.data());
    gpu::check(cudaStreamSynchronize(stream),"read both mapping directions");
    const auto f=left.download(),b=right.download();
    require(f.back().z==unsigned(LeafChange::Invalid) && b.back().z==unsigned(LeafChange::Invalid),
            "out of bounds map row");
    std::vector<long double> total(after.size());
    std::vector<unsigned> next(after.size());
    for (unsigned j=0;j<after.size();++j) {
        require(b[j].x<b[j].y && b[j].y<=before.size(),"invalid old range");
        next[j]=b[j].x;
    }
    for (unsigned i=0;i<before.size();++i) {
        const auto vol=intersection(before[i],before[i]);
        long double sum=0;
        unsigned first=f[i].x;
        require(first<f[i].y && f[i].y<=after.size(),"invalid new range");
        for (unsigned j=0;j<after.size();++j) {
            const auto area=intersection(before[i],after[j]);
            if (!area) continue;
            const auto other=intersection(after[j],after[j]);
            const auto change=vol==other ? LeafChange::Unchanged :
                              vol>other ? LeafChange::Refined : LeafChange::Coarsened;
            require(first++==j && next[j]++==i && unsigned(change)==f[i].z && b[j].z==f[i].z,
                    "wrong cell or asymmetric transition");
            sum+=area;
            total[j]+=area;
        }
        require(first==f[i].y && std::abs(sum-vol)<=1.e-13L*vol,"missing old volume");
    }
    for (unsigned j=0;j<after.size();++j) {
        const auto vol=intersection(after[j],after[j]);
        require(next[j]==b[j].y && std::abs(total[j]-vol)<=1.e-13L*vol,"missing new volume");
    }
}

void split(OcTreeData& tree,unsigned index) {
    std::vector<std::uint8_t> mask(tree.leafCount(),0);
    mask[index]=1;
    gpu::DeviceArray<std::uint8_t> flags;
    flags.upload(mask);
    tree.splitLeaves(flags.data());
}

void chains() {
    const Domain domain{{-2,-1,.5},{1.125,.75,1.625}};
    for (bool over:{false,true}) {
        auto create=[&] {
            OcTreeData tree;
            if (over) tree.buildOversetGrid(domain,{1,.9,1},PeriodicAxes::X|PeriodicAxes::Z);
            else tree.buildBaseGrid(domain,{1,.8,1},PeriodicAxes::X|PeriodicAxes::Z);
            return tree;
        };
        LeafMap3D map;
        auto a=create(),b=create();
        for (int i=0;i<7;++i) {
            split(a,0);
            split(b,b.leafCount()-1);
        }
        const auto x=bounds(a),y=bounds(b);
        require(x.size()==y.size(),"same-size test setup");
        verify(map.build(a.deviceView(),b.deviceView()),x,y);
        verify(map.build(b.deviceView(),a.deviceView()),y,x);
        verify(map.build(b.deviceView(),b.deviceView()),y,y);
        verify(LeafMapView3D::identity(x.size()),x,x);
        auto wrong=b.deviceView();
        wrong.grid.upper[0]=std::nextafter(wrong.grid.upper[0],INFINITY);
        reject<std::invalid_argument>([&]{map.build(a.deviceView(),wrong);});
        reject<std::invalid_argument>([&]{map.capture({});});
        reject<std::logic_error>([&]{map.advance(a.deviceView());});
        cudaStream_t stream;
        gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create map stream");
        map.capture(a.deviceView(),stream);
        gpu::check(cudaStreamSynchronize(stream),"finish snapshot");
        a=create();
        reject<std::invalid_argument>([&]{map.advance(wrong,stream);});
        verify(map.advance(b.deviceView(),stream),x,y,stream);
        verify(map.advance(a.deviceView(),stream),y,bounds(a),stream);
        verify(map.advance(b.deviceView(),stream),bounds(a),y,stream);
        gpu::check(cudaStreamDestroy(stream),"destroy map stream");
    }
}

void randomLayouts() {
    std::mt19937 rng(291);
    LeafMap3D map;
    const Domain domain{{0,0,0},{3,1,2}};
    OcTreeData tree(domain,{1,1,1});
    auto old=bounds(tree);
    map.capture(tree.deviceView());
    for (int k=0;k<9;++k) {
        tree.buildBaseGrid(domain,{1,1,1});
        for (int step=0;step<(k%4==3 ? 0 : 5);++step) {
            std::vector<std::uint8_t> mark(tree.leafCount());
            if (mark.empty()) throw std::runtime_error("empty random tree");
            for (auto& x:mark) x=(rng()%5==0);
            mark.back()=1;
            gpu::DeviceArray<std::uint8_t> d;
            d.upload(mark);
            tree.splitLeaves(d.data());
        }
        tree.balance();
        auto next=bounds(tree);
        verify(map.advance(tree.deviceView()),old,next);
        old=std::move(next);
    }
}

void large() {
    const Domain domain{{0,0,0},{1,1,1}};
    OcTreeData root(domain,{1,1,1}),a(domain,{1,1,1});
    gpu::DeviceArray<std::uint8_t> mask;
    for (int i=0;i<6;++i) {
        mask.resizeDiscard(a.leafCount());
        mask.fillBytes(1);
        a.splitLeaves(mask.data());
    }
    LeafMap3D index;
    const auto n=a.leafCount();
    auto v=index.build(root.deviceView(),a.deviceView());
    gpu::DeviceArray<uint3> left(2),right(n+1);
    inspect<<<(n+128)/128,128>>>(v,left.data(),right.data());
    const auto row=left.download()[0];
    require(row.x==0 && row.y==n && row.z==unsigned(LeafChange::Refined),"one-to-all map");
    auto rev=right.download();
    for (unsigned i=0;i<n;++i)
        require(!rev[i].x && rev[i].y==1 && rev[i].z==unsigned(LeafChange::Refined),"many-to-one reverse");
    IbmSnapshot3D prior;
    prior.capture(a.deviceView());
    const auto old=a.download();
    std::vector<std::uint8_t> patch(n);
    for (unsigned i=0;i<n;++i) patch[i]=(i%47==0 || (i>=1023 && i<8193));
    mask.upload(patch);
    a.splitLeaves(mask.data());
    const auto now=a.download();
    v=index.build(a.deviceView(),prior.deviceView());
    const auto checkRanks=[](const auto& src,const auto& target,const unsigned* device) {
        std::vector<unsigned> result(src.size()+1);
        gpu::check(cudaMemcpy(result.data(),device,result.size()*sizeof(unsigned),cudaMemcpyDeviceToHost),
                   "read Morton anchors");
        unsigned j=0;
        for (unsigned i=0;i<src.size();++i) {
            while (j+1<target.size() && target[j+1]<=src[i]) ++j;
            require(result[i]==j,"incorrect tiled rank");
        }
        require(result.back()==target.size(),"wrong terminal rank");
    };
    checkRanks(now.codes,old.codes,v.oldToNew);
    checkRanks(old.codes,now.codes,v.newToOld);
}

void tracked() {
    using A=PeriodicAxes;
    const mesh::Geometry g{{{.02,.02,.04},{.28,.02,.04},{.02,.28,.04},{.02,.02,.28}},
                           {{0,2,1},{0,1,3},{1,2,3},{2,0,3}}};
    MotionGrid3D cfg{{{0,0,0},{2,2,2}},{1,1,1},{1.8,1.8,1.8},4,{{.01,.01,.01},{1.4,1.4,1.4}},2};
    cfg.periodic=A::X|A::Z;
    AdaptiveMotion3D disabled(cfg,g);
    disabled.updateDevice({});
    reject<std::logic_error>([&]{ disabled.leafMap(); });
    cfg.trackLeafMap=true;
    const Pose3D moved{{},{0,0,1},0.,{.8,.8,.8}};
    for (int path=0;path<4;++path) {
        cfg.classifyZones=path!=1;
        cfg.layers=path==2 ? 3 : 2;
        if (path==3) cfg.sizing=feature::SizeFieldOptions{20,4,1.6,45};
        IbmMotion3D motion(cfg,g,path!=0);
        reject<std::logic_error>([&]{motion.leafMap();});
        motion.updateDevice({});
        require(!motion.leafMap().oldCount,"first frame has a predecessor");
        auto last=bounds(motion.tree());
        Refinement3D requests;
        gpu::DeviceArray<PointTarget3D> points;
        points.upload({{{-.03,.45,.5},4}});
        requests.setPoints({points.data(),1});
        for (unsigned k=0;k<5;++k) {
            if (k==1) requests.setLeafBudget(1);
            if (k==2) {
                requests.setLeafBudget(0);
                const std::array shells{DistanceBand3D{.12,.12,4}};
                requests.setBands(shells);
            }
            if (k==3) motion.poseBodies({&moved,1});
            if (k<3) motion.updateDevice(k==1 ? Pose3D{} : moved,requests);
            else motion.updateDevice(k==4 ? moved : Pose3D{});
            auto next=bounds(motion.tree());
            const auto map=motion.leafMap();
            // Populating lazily cached views must not consume map storage.
            motion.surfaceView(true);
            require(motion.deviceMesh().hasAdjacency(),"missing neighbors");
            require((map.oldToNew==nullptr)==(path==0),"fixed background should not allocate index arrays");
            verify(map,last,next);
            last=std::move(next);
        }
    }

    // A failed classification after a topology update cannot leave a
    // predecessor whose backing storage has already been overwritten.
    cfg.sizing.reset();
    cfg.seed={.81,.82,.84};
    AdaptiveMotion3D motion(cfg,g);
    motion.updateDevice({});
    reject<std::invalid_argument>([&]{motion.updateDevice(moved);});
    reject<std::logic_error>([&]{motion.leafMap();});
    motion.updateDevice({});
    require(motion.leafMap().oldCount==0,"stale transition after rejected layout");
    const auto before=bounds(motion.tree());
    motion.updateDevice({});
    verify(motion.leafMap(),before,bounds(motion.tree()));
}
} // namespace
int main() try {
    chains();
    randomLayouts();
    large();
    tracked();
    std::cout<<"bidirectional Morton maps and positive volume coverage passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
