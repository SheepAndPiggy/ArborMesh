#include "../src/2D/LayerFront.cuh"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace quadtree;
struct Leaf {MortonCode code; Level depth; bool fresh;};
unsigned rounds=0,sparse=0,receiving=0,sending=0;

void verify(unsigned seed,unsigned axes,unsigned layers,bool partial) {
    GridGeometry g;
    g.unitLevel=4;
    g.periodic=PeriodicAxes(axes);
    const int w=40,h=32;
    g.rootCount[0]=5; g.rootCount[1]=4;
    g.unitCount[0]=w; g.unitCount[1]=h;
    std::mt19937 random(seed);
    std::vector<Leaf> leaves;
    auto split=[&](auto&& self,MortonCode code,Level l)->void {
        if (l==4 || random()%5<2) leaves.push_back({code,l,true});
        else for (unsigned k=0;k<4;++k)
            self(self,code|(MortonCode(k)<<(2*(g.unitLevel-l-1))),l+1);
    };
    const int pad=partial ? 8 : 0;
    for (int y=pad;y<h-pad;y+=8) for (int x=pad;x<w-pad;x+=8)
        split(split,encode(x,y),1);
    std::sort(leaves.begin(),leaves.end(),[](auto a,auto b){return a.code<b.code;});
    std::vector<bool> wall(w*h);
    for (int i=0;i<w*h;++i) wall[i]=random()%19==0;
    for (unsigned pass=0;pass<64;++pass) {
        ++rounds;
        const unsigned n=leaves.size();
        HostData data;
        data.flags.resize(n);
        std::vector<unsigned> raster(w*h,UINT32_MAX);
        for (unsigned i=0;i<n;++i) {
            auto [code,l,isNew]=leaves[i];
            data.codes.push_back(code);
            data.levels.push_back(l);
            unsigned x,y;
            decode(code,x,y);
            const auto size=cellUnits(g,l);
            for (unsigned b=y;b<y+size;++b) for (unsigned a=x;a<x+size;++a) {
                raster[b*w+a]=i;
                data.flags[i]|=wall[b*w+a];
            }
        }
        // Unit pixels independently discover all contacts. Repeat the
        // full face propagation even when only a single family changed.
        std::vector<unsigned> targets(n),expect(n),actual(n);
        std::vector<std::pair<unsigned,unsigned>> faces;
        for (unsigned i=0;i<n;++i) if (data.flags[i]) targets[i]=data.levels[i];
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const auto i=raster[y*w+x];
            if (i==UINT32_MAX) continue;
            for (int b=-1;b<=1;++b) for (int a=-1;a<=1;++a) {
                if ((x+a<0 || x+a>=w) && !(axes&1)) continue;
                if ((y+b<0 || y+b>=h) && !(axes&2)) continue;
                const auto j=raster[((y+b+h)%h)*w+(x+a+w)%w];
                if (i==j || j==UINT32_MAX) continue;
                if (!a || !b) {
                    faces.emplace_back(i,j);
                    if (data.levels[i]>data.levels[j]+1) expect[j]=1;
                }
                if (data.flags[i] && !data.flags[j] && data.levels[i]>data.levels[j]) expect[j]=1;
            }
        }
        for (unsigned r=0;r<layers;++r) {
            auto next=targets;
            for (auto [i,j]:faces) next[j]=std::max(next[j],targets[i]);
            targets.swap(next);
        }
        const DeviceView t{data.codes.data(),data.levels.data(),data.flags.data(),n,g};
        unsigned active=0;
        for (unsigned i=0;i<n;++i) {
            expect[i]|=targets[i]>data.levels[i];
            if (leaves[i].fresh) {
                ++active;
                for (unsigned lane=0;lane<(layers==2 ? 16u : 4u);++lane)
                    quadtree::layers::inspect(t,i,partial,layers==2,lane,[&](unsigned j){actual.at(j)=1;});
            }
        }
        sparse+=active*4<n;
        if (actual!=expect) throw std::runtime_error("split mask differs from full unit raster");
        std::vector<Leaf> next;
        for (unsigned i=0;i<n;++i) {
            const auto p=leaves[i];
            if (!expect[i]) next.push_back({p.code,p.depth,false});
            else {
                if (pass) (p.fresh ? receiving : sending)++;
                if (p.depth>=g.unitLevel) throw std::runtime_error("refinement exceeds lattice");
                for (unsigned k=0;k<4;++k)
                    next.push_back({p.code|(MortonCode(k)<<(2*(g.unitLevel-p.depth-1))),Level(p.depth+1),true});
            }
        }
        if (next.size()==n) return;
        leaves.swap(next);
    }
    throw std::runtime_error("propagation did not terminate");
}
}

int main() {
    try {
        for (unsigned seed=1;seed<=16;++seed) for (unsigned axes=0;axes<4;++axes)
            for (unsigned k:{1u,2u}) for (bool partial:{false,true}) verify(seed,axes,k,partial);
        if (!sparse || !receiving || !sending) throw std::runtime_error("missing frontier cases");
        std::cout<<"layer checks: "<<rounds<<" rounds, "<<sparse<<" sparse, "
                 <<receiving<<" splits of new and "<<sending<<" splits of retained leaves\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
