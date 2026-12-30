// Opt-in static IBM generator and matched one-device timing baseline.
#include "MultiGpuIbm3D.hpp"
#include "WindowIbm3D.hpp"
#include "OcTreeVtuWriter.hpp"
#include "RootSpacing.hpp"
#include "SurfaceMesh.hpp"
#include "MotionCollection.hpp"
#include "PoseSequence3D.hpp"
#include "VertexSequence.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <optional>
#include <string_view>
#include <sys/resource.h>

#ifdef ARBORMESH_TRACE_ALLOCATIONS
#include <mutex>
#include <unordered_map>
namespace {
struct Memory {std::size_t live=0,peak=0,calls=0,poolCalls=0;};
std::mutex lock;
std::unordered_map<int,Memory> usage;
std::unordered_map<void*,std::pair<int,std::size_t>> allocations;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaMallocFromPoolAsync(void**,std::size_t,cudaMemPool_t,cudaStream_t);
extern "C" cudaError_t __real_cudaFreeAsync(void*,cudaStream_t);
static cudaError_t recordAllocation(cudaError_t result,void** p,std::size_t bytes,cudaMemPool_t pool) {
    if (result==cudaSuccess && bytes) {
        int device;
        if (cudaGetDevice(&device)!=cudaSuccess) return result;
        std::lock_guard guard(lock);
        allocations[*p]={device,bytes};
        auto& info=usage[device];
        ++info.calls;
        info.poolCalls+=pool!=nullptr;
        info.live+=bytes;
        info.peak=std::max(info.live,info.peak);
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t bytes) {
    return recordAllocation(__real_cudaMalloc(p,bytes),p,bytes,nullptr);
}
extern "C" cudaError_t __wrap_cudaMallocFromPoolAsync(void** p,std::size_t bytes,cudaMemPool_t pool,cudaStream_t stream) {
    return recordAllocation(__real_cudaMallocFromPoolAsync(p,bytes,pool,stream),p,bytes,pool);
}
static cudaError_t recordFree(void* p,cudaStream_t stream,bool async) {
    // cudaFree can wait for pending work. Do not block allocations on
    // another GPU while this device is synchronizing.
    decltype(allocations)::node_type allocation;
    if (p) {
        std::lock_guard guard(lock);
        allocation=allocations.extract(p);
    }
    const auto result=async ? __real_cudaFreeAsync(p,stream) : __real_cudaFree(p);
    if (allocation) {
        std::lock_guard guard(lock);
        const auto [device,bytes]=allocation.mapped();
        if (result==cudaSuccess) usage[device].live-=bytes;
        else allocations.insert(std::move(allocation));
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {return recordFree(p,nullptr,false);}
extern "C" cudaError_t __wrap_cudaFreeAsync(void* p,cudaStream_t stream) {return recordFree(p,stream,true);}
#endif

namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
struct Options {
    std::vector<int> devices;
    std::string surface,out,motion,deform;
    std::vector<std::string> others;
    bool independent=false,changes=false,automaticWindow=false;
    mesh::Vec3d pivot{},axis{0,0,1};
    unsigned every=1;
    octree::Domain domain{};
    unsigned roots[3]{};
    std::optional<octree::RootWindow3D> window;
    unsigned level=0;
    unsigned repeat=0;
    std::vector<mesh::Vec3d> seeds;
    unsigned axes=0;
    bool inlineVtu=false;
    octree::MultiGpuIbmOptions policy;
};

Options parse(int argc,char** argv) {
    Options o;
    bool fieldParameter=false,featureSize=false;
    bool hasAxes=false,hasStride=false;
    bool hasLevel=false;
    std::optional<double> finest;
    feature::SizeFieldOptions field;
    int i=0;
    auto next=[&]() -> std::string_view {
        if (++i==argc) throw std::invalid_argument("missing option value");
        return argv[i];
    };
    auto number=[&](auto& value) {
        const auto s=next();
        const auto end=s.data()+s.size();
        const auto result=std::from_chars(s.data(),end,value);
        if (result.ec!=std::errc() || result.ptr!=end || !std::isfinite(value))
            throw std::invalid_argument("invalid value "+std::string(s));
    };
    auto point=[&](mesh::Vec3d& p) {number(p.x);number(p.y);number(p.z);};
    while (++i<argc) {
        const std::string_view key=argv[i];
        if (key=="--devices" || key=="--device") {
            if (!o.devices.empty()) throw std::invalid_argument("select devices only once");
            do {
                int id;
                number(id);
                if (id<0 || std::find(o.devices.begin(),o.devices.end(),id)!=o.devices.end())
                    throw std::invalid_argument("device ordinals must be nonnegative and unique");
                o.devices.push_back(id);
            } while (key=="--devices" && i+1<argc && !std::string_view(argv[i+1]).starts_with("--"));
            if (key=="--devices" && o.devices.size()<2)
                throw std::invalid_argument("specify two or more devices");
        } else if (key=="--surface") {
            if (o.surface.empty()) o.surface=next();
            else o.others.emplace_back(next());
        } else if (key=="--changes") o.changes=true;
        else if (key=="--motion" || key=="--body-motion") {
            if (!o.motion.empty()) throw std::invalid_argument("select one motion table");
            o.motion=next();
            o.independent=key=="--body-motion";
        }
        else if (key=="--deform") o.deform=next();
        else if (key=="--pivot") {point(o.pivot);hasAxes=true;}
        else if (key=="--axis") {point(o.axis);hasAxes=true;}
        else if (key=="--export-every") {number(o.every);hasStride=true;}
        else if (key=="--domain") {point(o.domain.min);point(o.domain.max);}
        else if (key=="--root-count") {for (auto& count:o.roots) number(count);}
        else if (key=="--window-roots") {
            if (o.window) throw std::invalid_argument("select one root window");
            auto& box=o.window.emplace();
            if (i+1<argc && std::string_view(argv[i+1])=="auto") {
                ++i;
                o.automaticWindow=true;
                continue;
            }
            for (auto& begin:box.begin) number(begin);
            for (auto& end:box.end) number(end);
        }
        else if (key=="--level") {number(o.level);hasLevel=true;}
        else if (key=="--finest-edge") number(finest.emplace());
        else if (key=="--repeat") {
            number(o.repeat);
            if (!o.repeat) throw std::invalid_argument("repeat count must be positive");
        }
        else if (key=="--seed") point(o.seeds.emplace_back());
        else if (key=="--out") o.out=next();
        else if (key=="--host-staging") o.policy.forceStaging=true;
        else if (key=="--rebalance") o.policy.rebalance=true;
        else if (key=="--predict-load") o.policy.predict=true;
        else if (key=="--feature-size") featureSize=true;
        else if (key=="--gradation") {fieldParameter=true; number(field.gradation);}
        else if (key=="--sharp-angle") {fieldParameter=true; number(field.sharpAngleDegrees);}
        else if (key=="--circle-points") {fieldParameter=true; number(field.pointsPerCircle);}
        else if (key=="--gap-layers") {fieldParameter=true; number(field.layersPerGap);}
        else if (key=="--stable-contacts") {fieldParameter=true;field.stableContacts=true;}
        else if (key=="--inline-vtu") o.inlineVtu=true;
        else if (key=="--periodic") {
            for (auto c:next()) {
                if (c<'x' || c>'z' || (o.axes&(1u<<(c-'x')))) throw std::invalid_argument("invalid periodic axes");
                o.axes|=1u<<(c-'x');
            }
        } else throw std::invalid_argument("unknown option "+std::string(key));
    }
    if (finest) {
        if (hasLevel) throw std::invalid_argument("select --level or --finest-edge");
        const auto a=o.domain.min,b=o.domain.max;
        const auto g=octree::OcTreeData::describeGrid(o.domain,
            {mesh::rootSpacing(b.x-a.x,o.roots[0]),mesh::rootSpacing(b.y-a.y,o.roots[1]),
             mesh::rootSpacing(b.z-a.z,o.roots[2])},false,octree::PeriodicAxes(o.axes));
        o.level=mesh::levelForEdge(g.maxRootSize(),*finest,g.unitLevel);
        std::cout<<"selected_level="<<o.level<<'\n';
    }
    if (o.devices.empty() || o.surface.empty() || !o.level || o.level>22 || o.seeds.empty() ||
        ((o.policy.forceStaging || o.policy.rebalance || o.policy.predict) && o.devices.size()==1))
        throw std::invalid_argument("invalid static IBM options, see --help");
    if (fieldParameter && !featureSize) throw std::invalid_argument("size parameters require --feature-size");
    if (featureSize) o.policy.sizing=field;
    o.policy.trackMotion=!o.motion.empty() || !o.deform.empty();
    if (hasAxes && (o.motion.empty() || o.independent))
        throw std::invalid_argument("axis and pivot require --motion");
    if (!o.others.empty() && !o.policy.trackMotion)
        throw std::invalid_argument("multiple surfaces require a trajectory");
    if (o.window && !o.policy.trackMotion) throw std::invalid_argument("--window-roots needs a trajectory");
    if (o.changes && !o.window) throw std::invalid_argument("--changes needs --window-roots");
    if (o.policy.trackMotion && ((!o.window && o.devices.size()<2) || o.repeat))
        throw std::invalid_argument("moving IBM needs --devices without --repeat");
    if (hasStride && (!o.every || !o.policy.trackMotion || o.out.empty()))
        throw std::invalid_argument("--export-every requires motion, output, and a positive stride");
    if (!o.out.empty() && std::filesystem::exists(o.out))
        throw std::invalid_argument("use a new output directory");
    if (o.repeat && !o.out.empty()) throw std::invalid_argument("--repeat is for timing without file output");
    if (o.inlineVtu && o.out.empty()) throw std::invalid_argument("--inline-vtu requires --out");
    return o;
}

void moving(const Options& o,const mesh::Geometry& reference,mesh::Vec3d size,octree::PeriodicAxes axes) {
    std::vector<mesh::SurfaceMesh> extra;
    for (const auto& name:o.others) extra.emplace_back(name);
    std::vector<const mesh::Geometry*> bodies{&reference};
    for (const auto& body:extra) bodies.push_back(&body.geometry());
    motion_io::PoseSequence3D poses(o.motion,o.independent,bodies.size(),o.pivot,o.axis);
    std::optional<motion_io::VertexSequence> shapes;
    if (!o.deform.empty()) {
        shapes.emplace(o.deform,bodies);
        if (o.motion.empty()) poses.times=shapes->times();
        else if (poses.times!=shapes->times())
            throw std::invalid_argument("deformation and rigid times must match");
    }
    if (poses.times.empty()) throw std::invalid_argument("empty multi-GPU trajectory");
    std::optional<motion_io::Collection> series;
    const std::filesystem::path dir(o.out);
    std::unique_ptr<octree::MultiGpuIbm3D> mesh;
    std::unique_ptr<octree::WindowIbm3D> window;
    octree::WindowChanges3D changes;
    mesh::Geometry wall;
    for (auto body:bodies) {
        if (body->positions.size()>UINT32_MAX-wall.positions.size())
            throw std::length_error("too many moving vertices");
        const auto base=unsigned(wall.positions.size());
        for (auto t:body->triangles)
            wall.triangles.push_back({base+t.v0,base+t.v1,base+t.v2});
        wall.positions.resize(wall.positions.size()+body->positions.size());
    }
    auto coordinates=[&](std::size_t i,std::size_t b,std::span<const unsigned> ids={}) {
        mesh::Geometry posed;
        posed.positions=shapes ? shapes->read(i,b,*bodies[b],ids) : bodies[b]->positions;
        if (!o.motion.empty()) octree::transform(posed,poses.poses[o.independent ? i*bodies.size()+b : i]);
        for (auto p:posed.positions)
            if (!(p.x>o.domain.min.x && p.x<o.domain.max.x && p.y>o.domain.min.y &&
                  p.y<o.domain.max.y && p.z>o.domain.min.z && p.z<o.domain.max.z))
                throw std::invalid_argument("moving wall outside domain at frame "+std::to_string(i));
        return std::move(posed.positions);
    };
    const auto scanStart=Clock::now();
    std::vector<bool> fixed(bodies.size());
    std::vector<std::vector<unsigned>> support(bodies.size());
    const bool local=o.window && !o.policy.sizing;
    bool sparse=false;
    for (std::size_t b=0;b<bodies.size();++b) {
        const auto& track=poses.tracks[o.independent ? b : 0];
        const bool stationary=std::all_of(track.begin(),track.end(),[&](const auto& p) {
            auto same=[](auto a,auto b){return a.x==b.x && a.y==b.y && a.z==b.z;};
            const auto& f=track.front();
            return same(f.pivot,p.pivot) && same(f.axis,p.axis) &&
                   same(f.translation,p.translation) && f.radians==p.radians;
        });
        fixed[b]=stationary && (!shapes || shapes->usesReferenceOnly(b));
        if (local && stationary && shapes && !fixed[b] && !shapes->weights(0).empty()) {
            auto ids=shapes->modalSupport(b);
            if (ids.empty()) fixed[b]=true;
            else if (ids.size()<bodies[b]->positions.size()) support[b]=std::move(ids);
        }
        sparse|=local && (fixed[b] || !support[b].empty());
    }
    std::vector<octree::VertexUpdate3D> edits;
    std::vector<octree::RootWindow3D> selected;
    if (o.automaticWindow) {
        std::vector<octree::MotionBounds3D> bounds(bodies.size());
        for (std::size_t b=0;b<bodies.size();++b) if (!fixed[b]) {
            const auto& ids=support[b];
            mesh::Geometry first;
            first.positions=coordinates(0,b);
            if (ids.empty()) first.triangles=bodies[b]->triangles;
            else {
                // Keep the stationary corners of every incident triangle
                // in the envelope. A vertex-only bound can be too small.
                std::vector<std::uint8_t> live(first.positions.size());
                for (auto id:ids) live[id]=1;
                for (auto t:bodies[b]->triangles)
                    if (live.at(t.v0) || live.at(t.v1) || live.at(t.v2)) first.triangles.push_back(t);
            }
            auto current=first;
            for (std::size_t i=1;i<poses.times.size();++i) {
                if (ids.empty()) current.positions=coordinates(i,b);
                else {
                    const auto points=coordinates(i,b,ids);
                    for (unsigned j=0;j<ids.size();++j) current.positions[ids[j]]=points[j];
                }
                bounds[b].include(first,current);
            }
        }
        const auto grid=octree::OcTreeData::describeGrid(o.domain,size,false,axes);
        selected=octree::MotionBounds3D::selectWindows(bounds,grid,o.level,o.policy);
        std::cout<<"window_roots=";
        for (const auto& box:selected) {
            if (&box!=&selected.front()) std::cout<<'|';
            std::cout<<box.begin[0]<<','<<box.begin[1]<<','<<box.begin[2]
                     <<','<<box.end[0]<<','<<box.end[1]<<','<<box.end[2];
        }
        std::cout<<" window_scan_s="<<elapsed(scanStart)<<" window_count="<<selected.size()<<'\n';
    } else if (o.window) selected.push_back(*o.window);
    if (!dir.empty()) {
        if (!std::filesystem::create_directory(dir)) throw std::invalid_argument("use a new motion directory");
        series.emplace(dir/"motion.pvd");
    }
    for (std::size_t i=0;i<poses.times.size();++i) {
        const auto begin=Clock::now();
        const bool edit=sparse && window && window->regionCount()==2;
        edits.clear();
        unsigned base=0;
        for (std::size_t b=0;b<bodies.size();++b) {
            if (!i || !fixed[b]) {
                const auto ids=i ? std::span<const unsigned>(support[b]) : std::span<const unsigned>{};
                const auto points=coordinates(i,b,ids);
                if (!edit && ids.empty()) std::copy(points.begin(),points.end(),wall.positions.begin()+base);
                else for (unsigned j=0;j<points.size();++j) {
                    const auto k=base+(ids.empty() ? j : ids[j]);
                    const auto p=points[j],q=wall.positions[k];
                    if (edit && (p.x!=q.x || p.y!=q.y || p.z!=q.z)) edits.push_back({k,p});
                    wall.positions[k]=p;
                }
            }
            base+=unsigned(bodies[b]->positions.size());
        }
        if (!selected.empty()) {
            if (!window) window=std::make_unique<octree::WindowIbm3D>(
                o.devices,o.domain,size,wall,o.level,o.seeds,selected,axes,o.policy);
            else if (edit && o.changes) window->updateVertices(edits,changes);
            else if (edit) window->updateVertices(edits);
            else if (o.changes) window->updateGeometry(wall,changes);
            else window->updateGeometry(wall);
        } else if (!mesh) mesh=std::make_unique<octree::MultiGpuIbm3D>(
            o.devices,o.domain,size,wall,o.level,o.seeds,axes,o.policy);
        else mesh->updateGeometry(wall);
        const double update=elapsed(begin);
        std::uint64_t total=0;
        const auto regions=window ? window->regionCount() : 1u;
        std::uint64_t peak=0,links=0;
        for (unsigned r=0;r<o.devices.size();++r) {
            std::uint64_t n=0;
            for (unsigned j=0;j<regions;++j) {
                n+=(window ? window->region(j) : *mesh).view(r).count;
                if (window) links+=window->boundary(j,r).count;
            }
            total+=n;
            peak=std::max(peak,n);
        }
        double write=0;
        if (series && (i%o.every==0 || i+1==poses.times.size())) {
            const auto start=Clock::now();
            const auto name="frame_"+std::to_string(i);
            if (window) window->write(dir/name,o.inlineVtu);
            else mesh->write(dir/name,o.inlineVtu);
            series->add(poses.times[i],name+"/mesh.pvtu");
            write=elapsed(start);
        }
        const auto& s=window ? window->stats() : mesh->stats();
        rusage rss{};
        getrusage(RUSAGE_SELF,&rss);
        std::cout<<"frame="<<i<<" time="<<poses.times[i]<<" held="<<s.held
                 <<" layout_held="<<s.layoutHeld<<" regions="<<regions<<" window_pairs="<<links/2
                 <<" leaves="<<total<<" peak_owned="<<peak<<" changed_roots="<<s.changedRoots
                 <<" roots="<<s.rootCount<<" reused_leaves="<<s.reusedLeaves
                 <<" relocated="<<s.relocatedLeaves<<" migrated="<<s.migratedLeaves
                 <<" assembled="<<s.assembledLeaves<<" balance_visits="<<s.balanceVisits
                 <<" balance_writes="<<s.balanceWrites<<" direct="<<s.directBalance
                 <<" classified="<<s.classifiedLeaves<<" waves="<<s.waves
                 <<" lbvh_triangles="<<s.geometryTriangles
                 <<" input_vertices="<<(edit ? edits.size() : wall.positions.size())
                 <<" roots_s="<<s.roots<<" lbvh_s="<<s.geometry<<" adjacency_s="<<s.adjacency
                 <<" host_merge_s="<<s.merge<<" halo_bytes="<<s.waveBytes
                 <<" interface_host_bytes="<<s.hostInterfaceBytes<<" rss_kib="<<rss.ru_maxrss
                 <<" predict_s="<<s.prediction<<" refine_s="<<s.refine
                 <<" balance_s="<<s.balance<<" exchange_s="<<s.exchange
                 <<" migration_s="<<s.repartition<<" classify_s="<<s.classification
                 <<" update_s="<<update<<" write_s="<<write
                 <<" restricted_contacts="<<s.restrictedContacts
                 <<" balance_peer_bytes="<<s.peerBytes<<" balance_host_bytes="<<s.stagedBytes
                 <<" posted_peer_bytes="<<s.postedPeerBytes
                 <<" mapped_peer_bytes="<<s.mappedPeerBytes
                 <<" mapped_range_bytes="<<s.mappedRangeBytes
                 <<" migration_peer_bytes="<<s.migrationPeerBytes
                 <<" migration_staged_bytes="<<s.migrationStagedBytes;
        if (o.changes) {
            std::uint64_t added=0,removed=0,relabeled=0,outside=0,moved=0;
            for (const auto& row:changes.roots) {
                added+=row.added;
                removed+=row.removed;
                relabeled+=row.relabeled;
                if (!row.region) outside+=row.relabeled;
                moved+=row.before.rank!=row.after.rank;
            }
            std::cout<<" full_change="<<(!i || changes.full)<<" moved_triangles="<<changes.movedTriangles.size()
                     <<" reported_roots="<<changes.roots.size()<<" moved_roots="<<moved
                     <<" added="<<added<<" removed="<<removed<<" relabeled="<<relabeled
                     <<" compared_leaves="<<changes.comparedLeaves<<" comparison_bytes="<<changes.comparisonBytes
                     <<" changes_s="<<changes.seconds<<" outside_relabeled="<<outside;
        }
        std::cout<<'\n';
#ifdef ARBORMESH_TRACE_ALLOCATIONS
        for (unsigned r=0;r<o.devices.size();++r) {
            const auto device=o.devices[r];
            const auto& info=usage.at(device);
            const auto memory=s.workspace.at(r);
            std::cout<<"device="<<device<<" explicit_peak_bytes="<<info.peak
                     <<" pool_peak_bytes="<<memory.peak<<" pool_reserved_bytes="<<memory.reserved
                     <<" pool_demand_bytes="<<memory.demand
                     <<" mapped_reserved_bytes="<<memory.mapped
                     <<" pool_calls="<<info.poolCalls
                     <<" live_bytes="<<info.live<<" allocation_calls="<<info.calls<<'\n';
        }
#endif
    }
    if (series) series->close();
}

void run(const Options& o) {
    const auto a=o.domain.min,b=o.domain.max;
    const mesh::Vec3d size{mesh::rootSpacing(b.x-a.x,o.roots[0]),mesh::rootSpacing(b.y-a.y,o.roots[1]),
                          mesh::rootSpacing(b.z-a.z,o.roots[2])};
    const auto axes=octree::PeriodicAxes(o.axes);
    const auto start=Clock::now();
    const mesh::SurfaceMesh surface(o.surface);
    if (o.policy.trackMotion) {
        moving(o,surface.geometry(),size,axes);
        return;
    }
    const auto read=elapsed(start);
    const auto build=Clock::now();
    octree::MultiGpuIbmStats s;
    double write=0;
    std::uint64_t count=0;
    if (o.devices.size()>1) {
        octree::MultiGpuIbm3D result(o.devices,o.domain,size,surface.geometry(),o.level,o.seeds,axes,o.policy);
        s=result.stats();
        for (unsigned r=0;r<result.rankCount();++r) {
            auto v=result.view(r);
            count+=v.count;
            std::cout<<"rank="<<r<<" device="<<result.device(r)<<" base="<<v.base<<" owned="<<v.count
                     <<" ghosts="<<v.ghostCount<<" interface_patches="<<v.faceCount<<'\n';
        }
        if (!o.out.empty()) {
            auto before=Clock::now();
            result.write(o.out,o.inlineVtu);
            write=elapsed(before);
        }
    } else {
        gpu::check(cudaSetDevice(o.devices[0]),"select reference device");
        octree::OcTreeData tree(o.domain,size,axes);
        s.roots=elapsed(build);
        auto before=Clock::now();
        {
            surface::SurfaceData geometry;
            geometry.build(surface.geometry(),{},bool(o.policy.sizing));
            std::optional<feature::SizeField> field;
            if (o.policy.sizing) {
                const double h=tree.grid().maxRootSize();
                field.emplace(geometry,std::ldexp(h,1-int(o.level)),h,*o.policy.sizing);
            }
            gpu::check(cudaDeviceSynchronize(),"finish reference LBVH");
            s.geometry=elapsed(before);
            before=Clock::now();
            if (field) tree.refineToSizeField(geometry,*field,o.level);
            else tree.refineToSurface(geometry,o.level);
        }
        s.refine=elapsed(before);
        before=Clock::now();
        if (!o.policy.sizing) tree.balance();
        s.balance=elapsed(before);
        before=Clock::now();
        tree.classifyZonesFromSeeds(o.seeds);
        s.classification=elapsed(before);
        s.total=elapsed(build);
        count=tree.leafCount();
        if (!o.out.empty()) {
            before=Clock::now();
            if (!std::filesystem::create_directory(o.out)) throw std::runtime_error("output directory exists");
            if (o.inlineVtu) octree::writeVtuInline(o.out+"/mesh.vtu",tree);
            else octree::writeVtu(o.out+"/mesh.vtu",tree);
            write=elapsed(before);
        }
    }
    const auto total=elapsed(start);
    rusage rss{};
    getrusage(RUSAGE_SELF,&rss);
    std::cout<<"leaves="<<count<<" read_s="<<read<<" roots_s="<<s.roots<<" lbvh_s="<<s.geometry
             <<" refine_s="<<s.refine<<" balance_s="<<s.balance<<" adjacency_s="<<s.adjacency
             <<" classification_s="<<s.classification<<" exchange_s="<<s.exchange
             <<" host_merge_s="<<s.merge
             <<" balance_visits="<<s.balanceVisits<<" balance_writes="<<s.balanceWrites
             <<" direct="<<s.directBalance
             <<" prediction_s="<<s.prediction<<" predicted_before="<<s.predictedBefore
             <<" predicted_after="<<s.predictedAfter
             <<" waves="<<s.waves<<" halo_bytes="<<s.waveBytes<<" interface_host_bytes="<<s.hostInterfaceBytes
             <<" repartition_s="<<s.repartition<<" max_refined_before="<<s.maxBefore
             <<" max_refined_after="<<s.maxAfter<<" migrated_leaves="<<s.migratedLeaves
             <<" migration_peer_bytes="<<s.migrationPeerBytes<<" migration_staged_bytes="<<s.migrationStagedBytes
             <<" peer_bytes="<<s.peerBytes<<" staged_bytes="<<s.stagedBytes
             <<" transport="<<(o.devices.size()==1 ? "none" : !s.peerBytes ? "host" : s.stagedBytes ? "mixed" : "peer-api")
             <<" build_s="<<s.total<<" write_s="<<write<<" total_s="<<total<<" rss_kib="<<rss.ru_maxrss<<'\n';
#ifdef ARBORMESH_TRACE_ALLOCATIONS
    for (auto [device,info]:usage)
        std::cout<<"device="<<device<<" explicit_peak_bytes="<<info.peak<<" allocation_calls="<<info.calls<<'\n';
#endif
}
}

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--help") {
            std::cout<<"arbormesh_multi3d (--devices i j [k ...] [--host-staging] [--predict-load] [--rebalance] | --device i) --surface file\n"
                       "  [--feature-size [--gradation g] [--circle-points n] [--gap-layers n] [--sharp-angle d] [--stable-contacts]]\n"
                       "  --domain xmin ymin zmin xmax ymax zmax --root-count nx ny nz (--level L | --finest-edge h)\n"
                       "  --seed x y z [--seed ...] [--periodic xyz] [--out new-directory [--inline-vtu] | --repeat N]\n"
                       "  [--motion poses.txt [--pivot x y z] [--axis x y z] | --body-motion poses.txt]\n"
                       "  [--surface another.vtu ...] [--deform frames.txt] [--export-every N]\n"
                       "  [--window-roots auto | --window-roots i0 j0 k0 i1 j1 k1] [--changes]\n"
                       "  Window indices are zero-based with the upper end excluded. Auto reads the trajectory twice.\n"
                       "  --repeat runs one warm-up followed by N fresh builds in the same process.\n"
                       "  Without --out report timings only. Multi-GPU mode needs at least one root per device.\n";
            return 0;
        }
        const auto options=parse(argc,argv);
        if (options.repeat) std::cout<<"warmup=1\n";
        run(options);
        for (unsigned i=0;i<options.repeat;++i) {
#ifdef ARBORMESH_TRACE_ALLOCATIONS
            if (!allocations.empty()) throw std::runtime_error("live mesh allocations after destruction");
            usage.clear();
#endif
            std::cout<<"sample="<<i+1<<'\n';
            run(options);
        }
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
