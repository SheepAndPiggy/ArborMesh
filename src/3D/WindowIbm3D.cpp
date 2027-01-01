#include "WindowIbm3D.hpp"
#include "OctreeNeighbors.cuh"
#include "PartitionOps.hpp"
#include "WindowChanges3D.cuh"
#include "WindowSeam.hpp"
#include <algorithm>
#include <chrono>
#include <map>

namespace octree {
namespace {
using Clock=std::chrono::steady_clock;
using gpu::check;
using partition::Subdomain;
using Mesh=std::unique_ptr<MultiGpuIbm3D>;

// Standard IBM asks only for closed triangle/box intersections. Keep
// triangles whose bounds can reach the window, in original input order.
struct LocalSurface {
    std::vector<unsigned> vertices;
    std::vector<unsigned> inputFaces;
    std::vector<mesh::Triangle> triangles;

    bool select(const mesh::Geometry& wall,std::span<const surface::BoxD> boxes,bool detectOnly) {
        bool crossing=false;
        std::vector<unsigned> remap(detectOnly ? 0 : wall.positions.size(),UINT32_MAX);
        std::vector<unsigned> kept;
        for (std::size_t i=0;i<wall.triangles.size();++i) {
            const auto t=wall.triangles[i];
            const auto a=wall.positions.at(t.v0),b=wall.positions.at(t.v1),c=wall.positions.at(t.v2);
            bool hit=false;
            for (const auto& box:boxes) {
                auto outside=[&](double x,double y,double z,int d) {
                    return std::max({x,y,z})<box.lo[d] || std::min({x,y,z})>box.hi[d];
                };
                if (outside(a.x,b.x,c.x,0) || outside(a.y,b.y,c.y,1) || outside(a.z,b.z,c.z,2)) continue;
                for (auto p:{a,b,c}) crossing|=p.x<=box.lo[0] || p.x>=box.hi[0] ||
                    p.y<=box.lo[1] || p.y>=box.hi[1] || p.z<=box.lo[2] || p.z>=box.hi[2];
                hit=true;
                break;
            }
            if (!hit) continue;
            if (detectOnly) {
                if (crossing) return true;
                continue;
            }
            kept.push_back(unsigned(i));
            remap[t.v0]=remap[t.v1]=remap[t.v2]=0;
        }
        if (kept.empty() || kept.size()==wall.triangles.size()) return crossing;
        inputFaces=std::move(kept);
        for (std::size_t i=0;i<remap.size();++i) if (!remap[i]) {
            remap[i]=unsigned(vertices.size());
            vertices.push_back(unsigned(i));
        }
        triangles.reserve(inputFaces.size());
        for (const auto i:inputFaces) {
            const auto t=wall.triangles[i];
            triangles.push_back({remap[t.v0],remap[t.v1],remap[t.v2]});
        }
        return crossing;
    }

    mesh::Geometry extract(const mesh::Geometry& wall) const {
        mesh::Geometry result;
        result.triangles=triangles;
        result.positions.reserve(vertices.size());
        for (auto i:vertices) result.positions.push_back(wall.positions[i]);
        return result;
    }
};

double influence(const GridGeometry& grid,Level level,const MultiGpuIbmOptions& options,unsigned axis) {
    if (!options.sizing) return 0.;
    const auto bulk=grid.maxRootSize();
    const auto radius=(bulk-std::ldexp(bulk,1-int(level)))/(options.sizing->gradation-1);
    const auto scale=std::abs(grid.origin[axis])+std::abs(grid.upper[axis])+bulk+radius;
    return radius ? radius+1.e-12*scale : 0.;
}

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

struct Address {unsigned rank,local,count;};
using Shell=std::map<MortonCode,Address>;

// Cover both closed positions of each changed triangle. Separate boxes
// avoid invalidating all roots between independently moving objects.
void markGeometry(const GridGeometry& g,const mesh::Geometry& wall,WindowChanges3D& changes) {
    const auto h=unitsPerRoot(g);
    for (const auto face:changes.movedTriangles) {
        const auto t=wall.triangles[face];
        unsigned lo[]={UINT32_MAX,UINT32_MAX,UINT32_MAX},hi[]={0,0,0};
        for (auto i:{t.v0,t.v1,t.v2}) {
            const auto p=wall.positions[i];
            const double x[]={p.x,p.y,p.z};
            MortonCode key;
            if (!pointCode(g,p,key)) throw std::logic_error("changed vertex outside window");
            unsigned u[3];
            morton::decode(key,u[0],u[1],u[2]);
            for (int a=0;a<3;++a) {
                const auto root=u[a]/h;
                const bool shared=root && x[a]==worldCoordinate(g,a,root*h);
                lo[a]=std::min(lo[a],root-unsigned(shared));
                hi[a]=std::max(hi[a],root);
            }
        }
        for (unsigned z=lo[2];z<=hi[2];++z)
            for (unsigned y=lo[1];y<=hi[1];++y)
                for (unsigned x=lo[0];x<=hi[0];++x) {
                    const auto code=morton::encode(x*h,y*h,z*h);
                    auto& rows=changes.roots;
                    auto it=std::lower_bound(rows.begin(),rows.end(),code,
                        [](const auto& row,MortonCode key){return row.code<key;});
                    if (it==rows.end() || it->code!=code) throw std::logic_error("uncovered moving root");
                    it->geometry=true;
                }
    }
}

void adjacentRoots(const GridGeometry& g,const Shell& shell,std::vector<RootChange3D>& rows) {
    std::map<MortonCode,RootChange3D> outer;
    const auto h=unitsPerRoot(g);
    auto less=[](const auto& row,MortonCode code){return row.code<code;};
    for (const auto& row:rows) {
        const auto faces=row.topologyFaces|row.labelFaces|row.ownershipFaces;
        if (!faces) continue;
        unsigned u[3];
        morton::decode(row.code,u[0],u[1],u[2]);
        for (unsigned d=0;d<6;++d) if (faces&(1u<<d)) {
            const auto probe=partition::probe(g,u,h,d);
            if (probe==UINT64_MAX) continue;
            const auto key=probe&~lastDescendant(g,0,kBaseLevel);
            auto it=std::lower_bound(rows.begin(),rows.end(),key,less);
            RootChange3D* neighbor;
            if (it!=rows.end() && it->code==key) neighbor=&*it;
            else {
                RootRange3D span{};
                if (const auto at=shell.find(key);at!=shell.end()) {
                    const auto& a=at->second;
                    span={a.rank,a.local,a.count};
                } else if (row.region) throw std::logic_error("missing exterior shell root");
                neighbor=&outer.try_emplace(key,RootChange3D{key,0,span,span}).first->second;
            }
            const auto reverse=1u<<(d^1);
            if (row.topologyFaces&(1u<<d)) neighbor->topologyFaces|=reverse;
            if (row.labelFaces&(1u<<d)) neighbor->labelFaces|=reverse;
            if (row.ownershipFaces&(1u<<d)) neighbor->ownershipFaces|=reverse;
        }
    }
    std::erase_if(rows,[](const auto& r) {
        return r.before==r.after && !r.geometry && !r.added && !r.removed && !r.relabeled &&
               !r.topologyFaces && !r.labelFaces && !r.ownershipFaces;
    });
    for (const auto& [code,row]:outer) rows.push_back(row);
    if (!outer.empty()) std::sort(rows.begin(),rows.end(),[](const auto& a,const auto& b){return a.code<b.code;});
}

// The exterior is immutable in Morton order. Resolve only new report
// entries (including the opposite side of a changed face), once per key.
void resolveExterior(const MultiGpuIbm3D& background,const partition::WindowSeam& seam,
                     Shell& shell,std::vector<RootChange3D>& rows) {
    std::vector<std::vector<MortonCode>> missing(background.rankCount());
    for (const auto& row:rows) if (!row.region && !row.before.count && !shell.contains(row.code))
        missing[partition::owner(seam.outside,row.code)].push_back(row.code);
    for (unsigned r=0;r<missing.size();++r) if (!missing[r].empty()) {
        check(cudaSetDevice(background.device(r)),"bind exterior root lookup");
        const auto spans=partition::frozenRanges(background.view(r),missing[r]);
        for (unsigned i=0;i<spans.size();++i)
            shell.emplace(missing[r][i],Address{r,spans[i].first,spans[i].count});
    }
    for (auto& row:rows) if (!row.region && !row.before.count) {
        const auto& a=shell.at(row.code);
        row.before=row.after=RootRange3D{a.rank,a.local,a.count};
    }
}

// Both one-root shells are face connected. Uncut L1 and L2 roots
// cannot force a split on the other side. Any path
// through the window connecting exterior leaves can go around it.
bool certify(const Subdomain& part,int& zone,Shell* save=nullptr) {
    for (unsigned r=0;r<part.shell.size();++r) for (const auto& leaf:part.shell[r]) {
        if (!leaf.level || leaf.level>kBaseLevel+1 || leaf.flags&LeafSurface) return false;
        if (zone<0) zone=leaf.zone;
        if (zone!=leaf.zone) return false;
        if (save) save->emplace(leaf.code,Address{r,leaf.local,leaf.level==kBaseLevel ? 1u : 8u});
    }
    return zone>=0;
}

unsigned incidentChild(Level level,unsigned direction,unsigned q) {
    if (level==kBaseLevel) return 0;
    const unsigned axis=direction/2;
    return ((direction&1)<<axis) | ((q&1)<<(axis==0 ? 1:0)) | ((q>>1)<<(axis==2 ? 1:2));
}

partition::WindowRows simpleFaces(const GridGeometry& g,const Shell& outer,const Subdomain& inner) {
    const auto h=unitsPerRoot(g);
    const auto& box=inner.windows.front().roots;
    partition::WindowRows rows(inner.shell.size());
    for (unsigned r=0;r<inner.shell.size();++r) for (const auto& leaf:inner.shell[r]) {
        unsigned u[3];
        morton::decode(leaf.code,u[0],u[1],u[2]);
        for (unsigned d=0;d<6;++d) {
            const auto axis=d/2;
            const auto edge=d&1 ? box.end[axis]-1 : box.begin[axis];
            if (u[axis]!=edge*h) continue;
            const auto [peer,remote,size]=outer.at(partition::probe(g,u,h,d)&~lastDescendant(g,0,kBaseLevel));
            const Level level=size==1 ? kBaseLevel : kBaseLevel+1;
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
    return rows;
}

std::uint64_t uploadLinks(const partition::WindowRows& rows,Links& links) {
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
    s.geometryTriangles+=b.geometryTriangles;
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
    s.postedPeerBytes+=b.postedPeerBytes;
    s.mappedPeerBytes+=b.mappedPeerBytes;
    s.mappedRangeBytes+=b.mappedRangeBytes;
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

void MotionBounds3D::include(const mesh::Geometry& before,const mesh::Geometry& after) {
    const auto bounds=partition::changedBounds(before,after,false);
    if (bounds.before.lo[0]>bounds.before.hi[0]) return;
    if (!sweep_) sweep_=bounds.before;
    for (unsigned a=0;a<3;++a) {
        sweep_->lo[a]=std::min({sweep_->lo[a],bounds.before.lo[a],bounds.after.lo[a]});
        sweep_->hi[a]=std::max({sweep_->hi[a],bounds.before.hi[a],bounds.after.hi[a]});
    }
}

RootWindow3D MotionBounds3D::select(const GridGeometry& grid,Level level,
                                    const MultiGpuIbmOptions& options) const {
    if (grid.overset || !level || level>grid.unitLevel)
        throw std::invalid_argument("motion bounds require an IBM lattice and valid level");
    RootWindow3D box{},full{{0,0,0},{grid.rootCount[0],grid.rootCount[1],grid.rootCount[2]}};
    if (!sweep_) return full;
    for (unsigned a=0;a<3;++a) {
        // Allow a whole root for the seam and half a root for the
        // transition to L2. A broader size field needs more space.
        const double distance=std::max(1.5*grid.rootSize[a],influence(grid,level,options,a));
        auto firstPlane=[&](double x,bool strict) {
            unsigned lo=0,hi=grid.rootCount[a];
            while (lo<hi) {
                const auto mid=lo+(hi-lo)/2;
                const auto p=worldCoordinate(grid,a,mid*unitsPerRoot(grid));
                if (p<x || (strict && p==x)) lo=mid+1;
                else hi=mid;
            }
            return lo;
        };
        const auto lower=firstPlane(sweep_->lo[a]-distance,false);
        box.end[a]=firstPlane(sweep_->hi[a]+distance,true);
        if (lower<=1 || box.end[a]>=grid.rootCount[a]) return full;
        box.begin[a]=lower-1;
    }
    return box;
}

std::vector<MotionBounds3D> MotionBounds3D::components(std::span<const mesh::Triangle> triangles,
    std::span<const mesh::Vec3d> lower,std::span<const mesh::Vec3d> upper) {
    if (lower.size()!=upper.size() || lower.size()>UINT32_MAX)
        throw std::invalid_argument("inconsistent vertex sweep count");
    std::vector<unsigned> parent(lower.size(),UINT32_MAX);
    auto root=[&](unsigned i) {
        if (parent[i]==UINT32_MAX) parent[i]=i;
        while (i!=parent[i]) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    };
    auto moving=[&](unsigned i) {
        if (i>=lower.size()) throw std::invalid_argument("invalid vertex in motion sweep");
        const auto a=lower[i],b=upper[i];
        return a.x!=b.x || a.y!=b.y || a.z!=b.z;
    };
    for (auto t:triangles) {
        const bool a=moving(t.v0),b=moving(t.v1),c=moving(t.v2);
        if (!(a || b || c)) continue;
        const auto i=root(t.v0),j=root(t.v1),k=root(t.v2);
        parent[i]=parent[j]=parent[k]=std::min({i,j,k});
    }

    std::vector<MotionBounds3D> groups;
    std::map<unsigned,std::size_t> index;
    for (unsigned i=0;i<lower.size();++i) {
        const double a[]={lower[i].x,lower[i].y,lower[i].z},b[]={upper[i].x,upper[i].y,upper[i].z};
        for (int d=0;d<3;++d)
            if (!(std::isfinite(a[d]) && std::isfinite(b[d]) && a[d]<=b[d]))
                throw std::invalid_argument("invalid vertex sweep bounds");
        if (parent[i]==UINT32_MAX) continue;
        const auto [it,first]=index.try_emplace(root(i),groups.size());
        if (first) groups.emplace_back().sweep_.emplace();
        auto& box=*groups[it->second].sweep_;
        for (int d=0;d<3;++d) {
            box.lo[d]=first ? a[d] : std::min(box.lo[d],a[d]);
            box.hi[d]=first ? b[d] : std::max(box.hi[d],b[d]);
        }
    }
    return groups;
}

std::vector<RootWindow3D> MotionBounds3D::selectWindows(std::span<const MotionBounds3D> sweeps,
    const GridGeometry& grid,Level level,const MultiGpuIbmOptions& options) {
    std::vector<RootWindow3D> boxes;
    for (const auto& sweep:sweeps) if (sweep.sweep_) {
        auto box=sweep.select(grid,level,options);
        for (auto it=boxes.begin();it!=boxes.end();) {
            if (partition::separated(box,*it)) {++it;continue;}
            for (int a=0;a<3;++a) {
                box.begin[a]=std::min(box.begin[a],it->begin[a]);
                box.end[a]=std::max(box.end[a],it->end[a]);
            }
            // Filling the bounding rectangle may bridge an earlier gap.
            boxes.erase(it);
            it=boxes.begin();
        }
        boxes.push_back(box);
    }
    if (boxes.empty()) boxes.push_back(MotionBounds3D{}.select(grid,level,options));
    return boxes;
}

struct WindowIbm3D::State {
    std::vector<int> devices;
    Domain domain;
    mesh::Vec3d spacing;
    Level level;
    std::vector<mesh::Vec3d> seeds,localSeeds;
    GridGeometry grid;
    MultiGpuIbmOptions options;
    std::vector<partition::WindowBlock> windows;
    mesh::Geometry previous;
    LocalSurface subset;
    Mesh background,retained,active;
    std::optional<partition::WindowBlock> enclosing;
    std::unique_ptr<Links> outerLinks;
    std::uint64_t outerBytes=0;
    Shell shell;
    std::optional<partition::WindowSeam> seam;
    int zone=-1;
    std::vector<const double4*> fieldLimits;
    std::unique_ptr<Links> links;
    MultiGpuIbmStats stats;

    State(const std::vector<int>& ids,const Domain& box,const mesh::Vec3d& size,Level depth,
          std::span<const mesh::Vec3d> points,std::span<const RootWindow3D> bounds,PeriodicAxes axes,
          const MultiGpuIbmOptions& policy)
        :devices(ids),domain(box),spacing(size),level(depth),seeds(points.begin(),points.end()),
         grid(OcTreeData::describeGrid(box,size,false,axes)),options(policy) {
        if (seeds.empty()) throw std::invalid_argument("a window mesh needs a fluid seed");
        if (bounds.empty()) throw std::invalid_argument("at least one root window required");
        for (const auto& w:bounds) {
            for (const auto& prior:windows)
                if (!partition::separated(w,prior.roots)) throw std::invalid_argument("root windows touch or overlap");
            windows.emplace_back(grid,w);
        }
    }

    Mesh build(const mesh::Geometry& wall,Subdomain& part,const MultiGpuIbm3D* old=nullptr) const {
        auto policy=options;
        policy.trackMotion=!part.exterior && !part.hole;
        const auto& points=!part.windows.empty() && !part.exterior ? localSeeds : seeds;
        return Mesh(new MultiGpuIbm3D(devices,domain,spacing,wall,level,points,grid.periodic,policy,
                                       old ? old->state_.get() : nullptr,&part));
    }

    bool prepare(const mesh::Geometry& wall) {
        const auto h=unitsPerRoot(grid);
        std::vector<surface::BoxD> boundaries;
        std::uint64_t inside=0,outside=1;
        for (int a=0;a<3;++a) outside*=grid.rootCount[a];
        for (auto& [window,lo,hi,interior]:windows) {
            auto& boundary=boundaries.emplace_back();
            std::uint64_t volume=1;
            for (int a=0;a<3;++a) {
                if (!window.begin[a] || window.end[a]==grid.rootCount[a] || window.end[a]-window.begin[a]<3)
                    return false;
                volume*=window.end[a]-window.begin[a];
                // Strict separation by the largest possible influence radius.
                const auto margin=influence(grid,level,options,a);
                if (!(margin>=0 && std::isfinite(margin))) return false;
                boundary.lo[a]=worldCoordinate(grid,a,window.begin[a]*h);
                boundary.hi[a]=worldCoordinate(grid,a,window.end[a]*h);
                interior.lo[a]=boundary.lo[a]+margin;
                interior.hi[a]=boundary.hi[a]-margin;
                if (!(interior.lo[a]<interior.hi[a])) return false;
            }
            inside+=volume;
        }
        if (inside<devices.size() || outside-inside<devices.size() || outside>UINT32_MAX) return false;
        if (enclosing) {
            const auto& big=enclosing->roots;
            const auto& small=windows.front().roots;
            std::uint64_t volume=1;
            for (int a=0;a<3;++a) {
                if (!big.begin[a] || big.end[a]>=grid.rootCount[a] ||
                    small.begin[a]<big.begin[a]+2 || small.end[a]+2>big.end[a]) return false;
                volume*=big.end[a]-big.begin[a];
            }
            if (volume-inside<devices.size() || outside-volume<devices.size()) return false;
        }
        for (const auto seed:seeds) {
            MortonCode code;
            if (!pointCode(grid,seed,code)) throw std::invalid_argument("IBM seed outside domain");
            if (enclosing && partition::Region::covers(code,enclosing->lo,enclosing->hi)) return false;
            for (const auto& w:windows) if (partition::Region::covers(code,w.lo,w.hi)) return false;
        }
        Subdomain outer{windows,true,{}};
        if (enclosing) outer.windows={&*enclosing,1};
        // A size constraint can originate outside the spatial window.
        // Keep its complete input, including remote medial contacts.
        // Disconnected shells can belong to different components, even
        // when no triangle crosses them. Resolve each through real faces.
        if (subset.select(wall,boundaries,options.sizing.has_value()) || windows.size()>1)
            outer.seam=&seam.emplace();
        if (enclosing && seam) return false;
        auto frozen=build(wall,outer);
        if (seam) {
            for (unsigned r=0;r<outer.shell.size();++r) for (unsigned i=0;i<outer.shell[r].size();++i) {
                const auto& cell=outer.shell[r][i];
                const auto count=outer.rootCounts[r][i];
                if (!count) return false;
                shell.emplace(cell.code,Address{r,cell.local,count});
            }
        } else if (!certify(outer,zone,&shell)) return false;
        fieldLimits=std::move(outer.limits);
        auto seedShell=[&](const RootWindow3D& window) {
            localSeeds.clear();
            if (zone!=mesh::FLUID_ZONE) return;
            const auto center=[&](int a) {return worldCoordinate(grid,a,window.begin[a]*h+h/2);};
            localSeeds.push_back({center(0),center(1),center(2)});
        };
        if (enclosing) {
            // Both sides of the retained annulus must have complete,
            // uncut, uniformly classified L1/L2 guard layers.
            seedShell(enclosing->roots);
            Subdomain band{outer.windows,false,{},fieldLimits};
            band.hole=&windows.front();
            Mesh middle;
            try {middle=build(wall,band);}
            catch (const partition::WindowInvalidated&) {return false;}
            Shell insideShell;
            if (!certify(band,zone,&insideShell)) return false;
            outerLinks=std::make_unique<Links>(devices);
            outerBytes=uploadLinks(simpleFaces(grid,shell,band),*outerLinks);
            shell=std::move(insideShell);
            retained=std::move(middle);
        }
        seedShell(windows.front().roots);
        background=std::move(frozen);
        return true;
    }

    bool contained(const partition::Changes& bounds,const mesh::Geometry& old,const mesh::Geometry& wall,
                   std::span<const unsigned> moved) const {
        if (windows.size()==1) {
            const auto& interior=windows.front().interior;
            for (const auto* box:{&bounds.before,&bounds.after}) for (int a=0;a<3;++a)
                if (box->lo[a]<=interior.lo[a] || box->hi[a]>=interior.hi[a]) return false;
            return true;
        }
        // Endpoints in different windows do not certify the triangle or
        // its sweep. Check all six corners against one protected box.
        for (auto i:moved) {
            const auto t=wall.triangles[i];
            const auto fits=[&](const auto& w) {
                const auto& box=w.interior;
                for (auto j:{t.v0,t.v1,t.v2}) for (auto p:{old.positions[j],wall.positions[j]})
                    if (p.x<=box.lo[0] || p.x>=box.hi[0] || p.y<=box.lo[1] || p.y>=box.hi[1] ||
                        p.z<=box.lo[2] || p.z>=box.hi[2]) return false;
                return true;
            };
            if (std::none_of(windows.begin(),windows.end(),fits)) return false;
        }
        return true;
    }

    bool advance(const mesh::Geometry& wall,bool first,WindowChanges3D* changes,
                 const mesh::Geometry* localPrevious=nullptr) {
        Subdomain inner{windows,false,{},fieldLimits};
        if (first) inner.initial=background.get();
        if (seam) inner.seam=&*seam;
        Mesh next;
        try {
            if (localPrevious || subset.triangles.empty()) next=build(wall,inner,active.get());
            else next=build(subset.extract(wall),inner,active.get());
        }
        catch (const partition::WindowInvalidated&) {return false;}
        if (!seam && !next->stats().layoutHeld && !certify(inner,zone)) return false;
        const bool relabel=seam && !next->stats().layoutHeld && seam->pending!=seam->current;
        if (changes) {
            const auto begin=Clock::now();
            DeviceGuard restore;
            next->comparePrevious(*active,*changes);
            markGeometry(grid,localPrevious ? *localPrevious : previous,*changes);
            markGeometry(grid,wall,*changes);
            if (relabel) background->describeExterior(seam->pending,*changes);
            adjacentRoots(grid,shell,changes->roots);
            if (retained) for (auto& row:changes->roots) ++row.region;
            if (relabel) resolveExterior(*background,*seam,shell,changes->roots);
            if (localPrevious)
                for (auto& id:changes->movedTriangles) id=subset.inputFaces.at(id);
            changes->seconds=std::chrono::duration<double>(Clock::now()-begin).count();
        }
        if (next->stats().layoutHeld) {
            stats=next->stats();
            for (auto* part:{background.get(),retained.get()}) if (part) {
                stats.rootCount+=part->stats().rootCount;
                stats.reusedLeaves+=part->stats().classifiedLeaves;
            }
            active=std::move(next);
            return true;
        }
        auto pairs=std::make_unique<Links>(devices);
        const auto start=Clock::now();
        const auto bytes=seam ? uploadLinks(seam->rows,*pairs) : uploadLinks(simpleFaces(grid,shell,inner),*pairs);
        auto result=next->stats();
        result.adjacency+=std::chrono::duration<double>(Clock::now()-start).count();
        result.hostInterfaceBytes+=bytes+(first ? outerBytes:0);
        for (auto* part:{background.get(),retained.get()}) if (part) {
            result.rootCount+=part->stats().rootCount;
            if (first) addSetup(result,part->stats());
            else result.reusedLeaves+=part->stats().classifiedLeaves;
        }
        if (relabel) {
            DeviceGuard restore;
            const auto begin=Clock::now();
            next->updateExterior(*background,seam->pending);
            seam->current.swap(seam->pending);
            result.classification+=std::chrono::duration<double>(Clock::now()-begin).count();
        }
        stats=std::move(result);
        active=std::move(next);
        links=std::move(pairs);
        return true;
    }

    void hold() {
        const auto roots=stats.rootCount;
        std::uint64_t kept=0;
        for (auto* part:{background.get(),retained.get(),active.get()}) if (part)
            for (unsigned r=0;r<part->rankCount();++r) kept+=part->view(r).count;
        auto memory=std::move(stats.workspace);
        stats={};
        stats.workspace=std::move(memory);
        stats.held=stats.layoutHeld=true;
        stats.rootCount=roots;
        stats.reusedLeaves=kept;
    }

    void update(const mesh::Geometry& wall,WindowChanges3D* report=nullptr,bool requireFull=false) {
        const auto start=Clock::now();
        const auto frame=stats.frame+1;
        WindowChanges3D pending;
        pending.from=stats.frame;
        pending.to=frame;
        bool held=false;
        bool local=frame==1 ? prepare(wall) : active && !requireFull;
        if (frame!=1) {
            const auto changes=partition::changedBounds(previous,wall,false,
                report || (local && windows.size()>1) ? &pending.movedTriangles : nullptr);
            if (changes.before.lo[0]>changes.before.hi[0]) {
                hold();
                held=true;
            } else if (local) local=contained(changes,previous,wall,pending.movedTriangles);
        }
        if (!held) {
            mesh::Geometry saved=wall;
            if (!local || !advance(wall,frame==1,report ? &pending : nullptr)) {
                pending.full=true;
                if (enclosing) {
                    const auto original=enclosing->roots;
                    State retry(devices,domain,spacing,level,seeds,{&original,1},grid.periodic,options);
                    retry.update(wall);
                    *this=std::move(retry);
                    stats.frame=frame;
                    if (report) *report=std::move(pending);
                    stats.total=std::chrono::duration<double>(Clock::now()-start).count();
                    return;
                }
                if (frame==1) background.reset();
                Subdomain full;
                auto next=build(wall,full,active || frame==1 ? nullptr : background.get());
                stats=next->stats();
                background=std::move(next);
                active.reset();
                links.reset();
                shell.clear();
                seam.reset();
                fieldLimits.clear();
                subset={};
            }
            previous=std::move(saved);
        }
        stats.frame=frame;
        if (report) *report=std::move(pending);
        stats.total=std::chrono::duration<double>(Clock::now()-start).count();
    }

    void edit(std::span<const VertexUpdate3D> updates,WindowChanges3D* report) {
        const auto start=Clock::now();
        bool sorted=true,changed=false;
        for (std::size_t i=0;i<updates.size();++i) {
            const auto& [id,p]=updates[i];
            if (id>=previous.positions.size() || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::invalid_argument("invalid window vertex update");
            if (i && updates[i-1].vertex>=id) sorted=false;
            const auto old=previous.positions[id];
            changed|=old.x!=p.x || old.y!=p.y || old.z!=p.z;
        }
        if (!sorted) {
            std::vector<unsigned> ids;
            ids.reserve(updates.size());
            for (const auto& u:updates) ids.push_back(u.vertex);
            std::sort(ids.begin(),ids.end());
            if (std::adjacent_find(ids.begin(),ids.end())!=ids.end())
                throw std::invalid_argument("repeated window vertex ID");
        }
        WindowChanges3D pending;
        pending.from=stats.frame;
        pending.to=stats.frame+1;
        if (!changed) hold();
        else {
            bool published=false;
            const bool compact=active && !subset.triangles.empty();
            if (compact) {
                auto old=subset.extract(previous);
                auto candidate=old;
                bool inside=true;
                const auto& ids=subset.vertices;
                auto it=ids.begin();
                for (const auto& [id,p]:updates) {
                    const auto q=previous.positions[id];
                    if (p.x==q.x && p.y==q.y && p.z==q.z) continue;
                    if (sorted) {
                        while (it!=ids.end() && *it<id) ++it;
                    } else it=std::lower_bound(ids.begin(),ids.end(),id);
                    if (it==ids.end() || *it!=id) {inside=false;break;}
                    candidate.positions[it-ids.begin()]=p;
                }
                if (inside) {
                    const auto bounds=partition::changedBounds(old,candidate,false,
                        report || windows.size()>1 ? &pending.movedTriangles : nullptr);
                    // A vertex shared with an excluded face is necessarily
                    // outside the window, so its old bounds fail this test.
                    if (contained(bounds,old,candidate,pending.movedTriangles))
                        published=advance(candidate,false,report ? &pending : nullptr,&old);
                }
            }
            if (!published) {
                auto full=previous;
                for (const auto& u:updates) full.positions[u.vertex]=u.position;
                update(full,report,compact);
                stats.total=std::chrono::duration<double>(Clock::now()-start).count();
                return;
            }
            for (const auto& u:updates) previous.positions[u.vertex]=u.position;
        }
        stats.frame=pending.to;
        if (report) *report=std::move(pending);
        stats.total=std::chrono::duration<double>(Clock::now()-start).count();
    }
};

WindowIbm3D::WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                         const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                         RootWindow3D window,PeriodicAxes axes,const MultiGpuIbmOptions& options)
    :WindowIbm3D(devices,domain,spacing,wall,level,seeds,std::span(&window,1),axes,options) {}

WindowIbm3D::WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                         const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                         std::span<const RootWindow3D> windows,PeriodicAxes axes,const MultiGpuIbmOptions& options)
    :state_(std::make_unique<State>(devices,domain,spacing,level,seeds,windows,axes,options)) {
    state_->update(wall);
}

WindowIbm3D::~WindowIbm3D()=default;
WindowIbm3D::WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
        const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,RootWindow3D window,
        RootWindow3D patch,PeriodicAxes axes,const MultiGpuIbmOptions& options)
    :state_(std::make_unique<State>(devices,domain,spacing,level,seeds,
                                     std::span<const RootWindow3D>(&patch,1),axes,options)) {
    state_->enclosing.emplace(state_->grid,window);
    state_->update(wall);
}
void WindowIbm3D::updateGeometry(const mesh::Geometry& wall) {state_->update(wall);}
void WindowIbm3D::updateGeometry(const mesh::Geometry& wall,WindowChanges3D& changes) {
    state_->update(wall,&changes);
}
void WindowIbm3D::updateVertices(std::span<const VertexUpdate3D> updates) {state_->edit(updates,nullptr);}
void WindowIbm3D::updateVertices(std::span<const VertexUpdate3D> updates,WindowChanges3D& changes) {
    state_->edit(updates,&changes);
}
unsigned WindowIbm3D::regionCount() const {return state_->retained ? 3 : state_->active ? 2 : 1;}
const MultiGpuIbm3D& WindowIbm3D::region(unsigned i) const {
    if (i>=regionCount()) throw std::out_of_range("invalid mesh region");
    if (i==1 && state_->retained) return *state_->retained;
    return i ? *state_->active : *state_->background;
}
WindowFaces3D WindowIbm3D::boundary(unsigned i,unsigned rank) const {
    if (i>=regionCount() || rank>=region(i).rankCount()) throw std::out_of_range("invalid window boundary");
    if (regionCount()==1) return {};
    return boundary(i,rank,i ? i-1:1);
}
WindowFaces3D WindowIbm3D::boundary(unsigned i,unsigned rank,unsigned other) const {
    if (i>=regionCount() || other>=regionCount() || rank>=region(i).rankCount())
        throw std::out_of_range("invalid window boundary");
    if (i+1!=other && other+1!=i) return {};
    const auto& links=state_->retained && i+other==1 ? state_->outerLinks:state_->links;
    const auto& rows=links->ranks[rank][i>other];
    return {rows.data(),unsigned(rows.size())};
}
const MultiGpuIbmStats& WindowIbm3D::stats() const {return state_->stats;}
void WindowIbm3D::write(const std::filesystem::path& dir,bool inlineVtu) const {
    const MultiGpuIbm3D* pieces[]={state_->background.get(),state_->retained ? state_->retained.get() :
        state_->active.get(),state_->active.get()};
    MultiGpuIbm3D::writePieces({pieces,regionCount()},dir,inlineVtu);
}
} // namespace octree
