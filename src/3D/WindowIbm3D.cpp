#include "WindowIbm3D.hpp"
#include "OctreeNeighbors.cuh"
#include "PartitionOps.hpp"
#include <algorithm>
#include <chrono>
#include <map>

namespace octree {
namespace {
using Clock=std::chrono::steady_clock;
using gpu::check;
using partition::Subdomain;
using Mesh=std::unique_ptr<MultiGpuIbm3D>;

struct DeviceGuard {
    int id;
    DeviceGuard() {check(cudaGetDevice(&id),"read current device for window");}
    ~DeviceGuard() {cudaSetDevice(id);}
};

struct Links {
    std::vector<int> devices;
    std::vector<std::array<gpu::DeviceArray<WindowFace3D>,2>> ranks;

    explicit Links(const std::vector<int>& ids):devices(ids),ranks(ids.size()) {}
    ~Links() {
        int previous;
        const auto restore=cudaGetDevice(&previous)==cudaSuccess;
        for (unsigned r=0;r<ranks.size();++r) {
            cudaSetDevice(devices[r]);
            for (auto& rows:ranks[r]) rows.reset();
        }
        if (restore) cudaSetDevice(previous);
    }
};

struct Address {unsigned rank,local; Level level;};
using Shell=std::map<MortonCode,Address>;

// Both one-root shells are face connected. Uncut L1 and L2 roots
// cannot force a split on the other side. Any path
// through the window connecting exterior leaves can go around it.
bool certify(const Subdomain& part,int& zone,Shell* save=nullptr) {
    for (unsigned r=0;r<part.shell.size();++r) for (const auto& leaf:part.shell[r]) {
        if (!leaf.level || leaf.level>kBaseLevel+1 || leaf.flags&LeafSurface) return false;
        if (zone<0) zone=leaf.zone;
        if (zone!=leaf.zone) return false;
        if (save) save->emplace(leaf.code,Address{r,leaf.local,leaf.level});
    }
    return zone>=0;
}

unsigned incidentChild(Level level,unsigned direction,unsigned q) {
    if (level==kBaseLevel) return 0;
    const unsigned axis=direction/2;
    return ((direction&1)<<axis) | ((q&1)<<(axis==0 ? 1:0)) | ((q>>1)<<(axis==2 ? 1:2));
}

std::uint64_t link(const GridGeometry& g,const Shell& outer,const Subdomain& inner,Links& links) {
    const auto h=unitsPerRoot(g);
    const auto& box=*inner.window;
    std::vector<std::array<std::vector<WindowFace3D>,2>> rows(links.ranks.size());
    for (unsigned r=0;r<inner.shell.size();++r) for (const auto& leaf:inner.shell[r]) {
        unsigned u[3];
        morton::decode(leaf.code,u[0],u[1],u[2]);
        for (unsigned d=0;d<6;++d) {
            const auto axis=d/2;
            const auto edge=d&1 ? box.end[axis]-1 : box.begin[axis];
            if (u[axis]!=edge*h) continue;
            const auto [peer,remote,level]=outer.at(partition::probe(g,u,h,d)&~lastDescendant(g,0,kBaseLevel));
            auto& a=rows[r][1];
            auto& b=rows[peer][0];
            const unsigned count=std::max(level,leaf.level)==kBaseLevel ? 1 : 4;
            if (a.size()>UINT32_MAX-count || b.size()>UINT32_MAX-count)
                throw std::length_error("too many window faces");
            const bool owner=leaf.level<level || (leaf.level==level && (d&1));
            for (unsigned q=0;q<count;++q) {
                const auto x=leaf.local+incidentChild(leaf.level,d,q);
                const auto y=remote+incidentChild(level,d^1,q);
                const auto part=std::uint8_t(level==leaf.level ? 4 : q);
                const auto reverse=unsigned(a.size());
                a.push_back({x,peer,y,unsigned(b.size()),std::uint8_t(d),part,owner});
                b.push_back({y,r,x,reverse,std::uint8_t(d^1),part,!owner});
            }
        }
    }
    DeviceGuard restore;
    std::uint64_t bytes=0;
    for (unsigned r=0;r<rows.size();++r) {
        check(cudaSetDevice(links.devices[r]),"upload window faces");
        for (unsigned i=0;i<2;++i) {
            links.ranks[r][i].upload(rows[r][i]);
            bytes+=rows[r][i].size()*sizeof(WindowFace3D);
        }
    }
    return bytes;
}

void addSetup(MultiGpuIbmStats& s,const MultiGpuIbmStats& b) {
    s.roots+=b.roots;
    s.geometry+=b.geometry;
    s.refine+=b.refine;
    s.balance+=b.balance;
    s.exchange+=b.exchange;
    s.adjacency+=b.adjacency;
    s.classification+=b.classification;
    s.repartition+=b.repartition;
    s.prediction+=b.prediction;
    s.merge+=b.merge;
    s.waveBytes+=b.waveBytes;
    s.peerBytes+=b.peerBytes;
    s.stagedBytes+=b.stagedBytes;
    s.peerCopy|=b.peerCopy;
    s.hostInterfaceBytes+=b.hostInterfaceBytes;
    s.migrationPeerBytes+=b.migrationPeerBytes;
    s.migrationStagedBytes+=b.migrationStagedBytes;
    s.migratedLeaves+=b.migratedLeaves;
    s.waves+=b.waves;
    s.changedRoots+=b.changedRoots;
    s.balanceVisits+=b.balanceVisits;
    s.balanceWrites+=b.balanceWrites;
    s.directBalance&=b.directBalance;
    s.classifiedLeaves+=b.classifiedLeaves;
}
} // namespace

struct WindowIbm3D::State {
    std::vector<int> devices;
    Domain domain;
    mesh::Vec3d spacing;
    Level level;
    std::vector<mesh::Vec3d> seeds,localSeeds;
    RootWindow3D window;
    GridGeometry grid;
    MultiGpuIbmOptions options;
    mesh::Geometry previous;
    Mesh background,active;
    Shell shell;
    int zone=-1;
    std::vector<const double4*> fieldLimits;
    surface::BoxD interior{};
    std::unique_ptr<Links> links;
    MultiGpuIbmStats stats;

    State(const std::vector<int>& ids,const Domain& box,const mesh::Vec3d& size,Level depth,
          std::span<const mesh::Vec3d> points,RootWindow3D bounds,PeriodicAxes axes,
          const MultiGpuIbmOptions& policy)
        :devices(ids),domain(box),spacing(size),level(depth),seeds(points.begin(),points.end()),
         window(bounds),grid(OcTreeData::describeGrid(box,size,false,axes)),options(policy) {
        if (seeds.empty()) throw std::invalid_argument("a window mesh needs a fluid seed");
        for (int a=0;a<3;++a)
            if (window.begin[a]>=window.end[a] || window.end[a]>grid.rootCount[a])
                throw std::invalid_argument("invalid root window");
    }

    Mesh build(const mesh::Geometry& wall,Subdomain& part,const MultiGpuIbm3D* old=nullptr) const {
        auto policy=options;
        policy.trackMotion=!part.exterior;
        const auto& points=part.window && !part.exterior ? localSeeds : seeds;
        return Mesh(new MultiGpuIbm3D(devices,domain,spacing,wall,level,points,grid.periodic,policy,
                                       old ? old->state_.get() : nullptr,&part));
    }

    bool prepare(const mesh::Geometry& wall) {
        const auto h=unitsPerRoot(grid);
        const auto bulk=grid.maxRootSize();
        const double radius=options.sizing ?
            (bulk-std::ldexp(bulk,1-int(level)))/(options.sizing->gradation-1) : 0.;
        if (!(radius>=0 && std::isfinite(radius))) return false;
        std::uint64_t inside=1,outside=1;
        for (int a=0;a<3;++a) {
            if (!window.begin[a] || window.end[a]==grid.rootCount[a] || window.end[a]-window.begin[a]<3)
                return false;
            inside*=window.end[a]-window.begin[a];
            outside*=grid.rootCount[a];
            // Strict separation by the largest possible influence radius.
            const auto scale=std::abs(grid.origin[a])+std::abs(grid.upper[a])+bulk+radius;
            const auto margin=radius ? radius+1.e-12*scale : 0.;
            interior.lo[a]=worldCoordinate(grid,a,window.begin[a]*h)+margin;
            interior.hi[a]=worldCoordinate(grid,a,window.end[a]*h)-margin;
            if (!(interior.lo[a]<interior.hi[a])) return false;
        }
        if (inside<devices.size() || outside-inside<devices.size() || outside>UINT32_MAX) return false;
        for (const auto seed:seeds) {
            MortonCode code;
            if (!pointCode(grid,seed,code)) throw std::invalid_argument("IBM seed outside domain");
            unsigned u[3];
            morton::decode(code,u[0],u[1],u[2]);
            bool contained=true;
            for (int a=0;a<3;++a)
                contained &= u[a]>=window.begin[a]*h && u[a]<window.end[a]*h;
            if (contained) return false;
        }
        Subdomain outer{&window,true,{}};
        auto frozen=build(wall,outer);
        if (!certify(outer,zone,&shell)) return false;
        fieldLimits=std::move(outer.limits);
        if (zone==mesh::FLUID_ZONE) {
            const auto center=[&](int a) {return worldCoordinate(grid,a,window.begin[a]*h+h/2);};
            localSeeds.push_back({center(0),center(1),center(2)});
        }
        background=std::move(frozen);
        return true;
    }

    bool contained(const surface::BoxD& box) const {
        for (int a=0;a<3;++a) {
            if (box.lo[a]<=interior.lo[a] || box.hi[a]>=interior.hi[a]) return false;
        }
        return true;
    }

    bool advance(const mesh::Geometry& wall,bool first) {
        Subdomain inner{&window,false,{},fieldLimits,interior};
        Mesh next;
        try {next=build(wall,inner,active.get());}
        catch (const partition::ExteriorFieldChanged&) {return false;}
        if (next->stats().layoutHeld) {
            stats=next->stats();
            stats.rootCount+=background->stats().rootCount;
            stats.reusedLeaves+=background->stats().classifiedLeaves;
            active=std::move(next);
            return true;
        }
        if (!certify(inner,zone)) return false;
        auto pairs=std::make_unique<Links>(devices);
        const auto start=Clock::now();
        const auto bytes=link(grid,shell,inner,*pairs);
        stats=next->stats();
        stats.adjacency+=std::chrono::duration<double>(Clock::now()-start).count();
        stats.hostInterfaceBytes+=bytes;
        stats.rootCount+=background->stats().rootCount;
        if (first) addSetup(stats,background->stats());
        else stats.reusedLeaves+=background->stats().classifiedLeaves;
        active=std::move(next);
        links=std::move(pairs);
        return true;
    }

    void update(const mesh::Geometry& wall) {
        const auto start=Clock::now();
        const auto frame=stats.frame+1;
        bool held=false;
        bool local=frame==1 ? prepare(wall) : bool(active);
        if (frame!=1) {
            const auto changes=partition::changedBounds(previous,wall,false);
            if (changes.before.lo[0]>changes.before.hi[0]) {
                const auto roots=stats.rootCount;
                std::uint64_t retained=0;
                for (auto* part:{background.get(),active.get()}) if (part)
                    for (unsigned r=0;r<part->rankCount();++r) retained+=part->view(r).count;
                auto memory=std::move(stats.workspace);
                stats={};
                stats.workspace=std::move(memory);
                stats.held=true;
                stats.layoutHeld=true;
                held=true;
                stats.rootCount=roots;
                stats.reusedLeaves=retained;
            } else local &= contained(changes.before) && contained(changes.after);
        }
        if (!held) {
            mesh::Geometry saved=wall;
            if (!local || !advance(wall,frame==1)) {
                if (frame==1) background.reset();
                Subdomain full;
                auto next=build(wall,full,active || frame==1 ? nullptr : background.get());
                stats=next->stats();
                background=std::move(next);
                active.reset();
                links.reset();
                shell.clear();
                fieldLimits.clear();
            }
            previous=std::move(saved);
        }
        stats.frame=frame;
        stats.total=std::chrono::duration<double>(Clock::now()-start).count();
    }
};

WindowIbm3D::WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                         const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                         RootWindow3D window,PeriodicAxes axes,const MultiGpuIbmOptions& options)
    :state_(std::make_unique<State>(devices,domain,spacing,level,seeds,window,axes,options)) {
    state_->update(wall);
}

WindowIbm3D::~WindowIbm3D()=default;
void WindowIbm3D::updateGeometry(const mesh::Geometry& wall) {state_->update(wall);}
unsigned WindowIbm3D::regionCount() const {return state_->active ? 2 : 1;}
const MultiGpuIbm3D& WindowIbm3D::region(unsigned i) const {
    if (i>=regionCount()) throw std::out_of_range("invalid mesh region");
    return i ? *state_->active : *state_->background;
}
WindowFaces3D WindowIbm3D::boundary(unsigned i,unsigned rank) const {
    if (i>=regionCount() || rank>=region(i).rankCount()) throw std::out_of_range("invalid window boundary");
    if (!state_->links) return {};
    const auto& rows=state_->links->ranks[rank][i];
    return {rows.data(),unsigned(rows.size())};
}
const MultiGpuIbmStats& WindowIbm3D::stats() const {return state_->stats;}
void WindowIbm3D::write(const std::filesystem::path& dir,bool inlineVtu) const {
    const MultiGpuIbm3D* pieces[]={state_->background.get(),state_->active.get()};
    MultiGpuIbm3D::writePieces({pieces,regionCount()},dir,inlineVtu);
}
} // namespace octree
