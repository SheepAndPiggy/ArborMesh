#include "MpiIbm3D.hpp"
#include "RootSpacing.hpp"
#include "SurfaceMesh.hpp"
#include "MotionCollection.hpp"
#include "PoseSequence3D.hpp"
#include "VertexSequence.hpp"
#include <optional>
#include <charconv>
#include <iostream>
#include <sstream>
#include <sys/resource.h>
#ifdef ARBORMESH_TRACE_ALLOCATIONS
#include "AllocationTrace.hpp"
#endif

namespace {
struct Options {
    octree::MpiIbmInput mesh;
    std::string surface,out,motion,deform;
    mesh::Vec3d pivot{},axis{0,0,1};
    bool rebuild=false;
    bool inlineVtu=false;
    unsigned repeat=0;
};

Options parse(int argc,char** argv) {
    Options o;
    auto& q=o.mesh;
    int i=0;
    auto next=[&]() -> std::string_view {
        if (++i==argc) throw std::invalid_argument("missing option value");
        return argv[i];
    };
    auto number=[&](auto& value) {
        const auto s=next();
        const auto result=std::from_chars(s.begin(),s.end(),value);
        if (result.ec!=std::errc() || result.ptr!=s.end() || !std::isfinite(value))
            throw std::invalid_argument("invalid number "+std::string(s));
    };
    auto point=[&](auto& p) {number(p.x);number(p.y);number(p.z);};
    unsigned roots[3]{},level=0;
    bool rotation=false;
    while (++i<argc) {
        const std::string_view key=argv[i];
        if (key=="--surface" && o.surface.empty()) o.surface=next();
        else if (key=="--domain") {point(q.domain.min);point(q.domain.max);}
        else if (key=="--root-count") {for (auto& n:roots) number(n);}
        else if (key=="--level") number(level);
        else if (key=="--seed") point(q.seeds.emplace_back());
        else if (key=="--motion" && o.motion.empty()) o.motion=next();
        else if (key=="--deform" && o.deform.empty()) o.deform=next();
        else if (key=="--pivot") {point(o.pivot);rotation=true;}
        else if (key=="--axis") {point(o.axis);rotation=true;}
        else if (key=="--rebuild") o.rebuild=true;
        else if (key=="--predict-load") q.predict=true;
        else if (key=="--repeat") {
            number(o.repeat);
            if (!o.repeat) throw std::invalid_argument("repeat count must be positive");
        }
        else if (key=="--out") o.out=next();
        else if (key=="--inline-vtu") o.inlineVtu=true;
        else if (key=="--periodic") {
            const auto axes=next();
            if (axes.empty()) throw std::invalid_argument("missing periodic axes");
            for (auto a:axes) {
                using P=octree::PeriodicAxes;
                if (a!='x' && a!='y' && a!='z') throw std::invalid_argument("invalid periodic axis");
                q.periodic=q.periodic|(a=='x' ? P::X : a=='y' ? P::Y : P::Z);
            }
        } else throw std::invalid_argument("unknown or repeated MPI option "+std::string(key));
    }
    if (o.surface.empty() || !level || level>22 || q.seeds.empty() || (o.inlineVtu && o.out.empty()))
        throw std::invalid_argument("invalid MPI mesh options, see --help");
    if (o.repeat && !o.out.empty()) throw std::invalid_argument("--repeat is for timing without output");
    if (rotation && o.motion.empty()) throw std::invalid_argument("axis and pivot require --motion");
    if (o.rebuild && o.motion.empty() && o.deform.empty())
        throw std::invalid_argument("--rebuild requires a trajectory");
    q.trackMotion=(!o.motion.empty() || !o.deform.empty()) && !o.rebuild;
    q.level=octree::Level(level);
    const auto a=q.domain.min,b=q.domain.max;
    q.rootSize={mesh::rootSpacing(b.x-a.x,roots[0]),mesh::rootSpacing(b.y-a.y,roots[1]),
                mesh::rootSpacing(b.z-a.z,roots[2])};
    return o;
}

template<class F>
void onRoot(int rank,F fn) {
    int failed=0;
    if (!rank) try {fn();}
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';failed=1;}
    MPI_Bcast(&failed,1,MPI_INT,0,MPI_COMM_WORLD);
    if (failed) throw std::runtime_error("rank zero could not process the mesh or trajectory");
}

void report(const Options& o,int rank,int count,unsigned sample,const octree::MpiIbm3D& grid,
            double start,double read,std::uint64_t step,double time,motion_io::Collection* series) {
    const bool moving=!o.motion.empty() || !o.deform.empty();
    const auto v=grid.view();
    const auto& s=grid.stats();
    const auto writeStart=MPI_Wtime();
    if (!o.out.empty()) {
        const auto name="frame_"+std::to_string(step);
        grid.write(moving ? std::filesystem::path(o.out)/name:std::filesystem::path(o.out),o.inlineVtu);
        if (moving) onRoot(rank,[&] {series->add(time,name+"/mesh.pvtu");});
    }
    const double write=o.out.empty() ? 0. : MPI_Wtime()-writeStart;
    const double times[]={read,s.input,s.geometry,s.partition,s.refine,s.balance,s.exchange,
                          s.classification,s.stitch,s.total,write,MPI_Wtime()-start};
    double peak[std::size(times)]{};
    MPI_Reduce(times,peak,std::size(times),MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    const std::uint64_t volumes[]={s.sentKeys,s.receivedKeys,s.interfaceBytes,v.faceCount,v.ghostCount,
                                   s.reusedLeaves,s.changedRoots,s.remoteBalance,s.relabeled};
    std::uint64_t sum[std::size(volumes)]{};
    MPI_Reduce(volumes,sum,std::size(volumes),MPI_UINT64_T,MPI_SUM,0,MPI_COMM_WORLD);
    rusage rss{};
    getrusage(RUSAGE_SELF,&rss);
    std::ostringstream row;
    row<<"rank="<<rank<<" device="<<grid.device()<<" roots="<<s.roots<<" base="<<v.base
       <<" primary="<<s.primary<<" owned="<<v.count<<" ghosts="<<v.ghostCount
       <<" faces="<<v.faceCount<<" border="<<s.borderLeaves<<" sent="<<s.sentKeys
       <<" received="<<s.receivedKeys<<" rss_kib="<<rss.ru_maxrss;
#ifdef ARBORMESH_TRACE_ALLOCATIONS
    const auto& info=usage.at(grid.device());
    row<<" explicit_peak_bytes="<<info.peak<<" allocation_calls="<<info.calls;
#endif
    if (o.repeat) row<<" sample="<<sample;
    if (moving) row<<" step="<<step<<" reused_leaves="<<s.reusedLeaves<<" changed_roots="<<s.changedRoots
                   <<" remote_balance="<<s.remoteBalance<<" relabeled="<<s.relabeled;
    std::cout<<row.str()<<std::endl;
    if (!rank) {
        std::cout<<"ranks="<<count<<" leaves="<<s.globalLeaves<<" patches="<<sum[3]/2
                 <<" ghosts="<<sum[4]<<" split_keys="<<sum[0]<<" received_keys="<<sum[1]
                 <<" split_bytes="<<8*sum[0]<<" interface_bytes="<<sum[2]<<" transport=host";
        const char* labels[]={"read","input","lbvh","partition","refine","balance","exchange",
                              "classification","stitch","build","write","total"};
        for (std::size_t i=0;i<std::size(times);++i) std::cout<<' '<<labels[i]<<"_s="<<peak[i];
        if (moving) std::cout<<" step="<<step<<" time="<<time<<" held="<<s.held<<" rebuild="<<o.rebuild
                            <<" updated_vertices="<<s.updatedVertices<<" reused_leaves="<<sum[5]
                            <<" changed_roots="<<sum[6]<<" remote_balance="<<sum[7]<<" relabeled="<<sum[8];
        if (o.repeat) std::cout<<" sample="<<sample;
        std::cout<<std::endl;
    }
}

void generate(const Options& o,int rank,int count,unsigned sample) {
    MPI_Barrier(MPI_COMM_WORLD);
    auto start=MPI_Wtime();
    const bool moving=!o.motion.empty() || !o.deform.empty();
    octree::MpiIbmInput input;
    mesh::Geometry reference;
    std::optional<motion_io::Collection> series;
    std::optional<motion_io::PoseSequence3D> poses;
    std::optional<motion_io::VertexSequence> shapes;
    std::uint64_t frames=1;
    onRoot(rank,[&] {
        input=o.mesh;
        input.wall=mesh::SurfaceMesh(o.surface).geometry();
        if (!moving) return;
        reference=input.wall;
        poses.emplace(o.motion,false,1,o.pivot,o.axis);
        if (!o.deform.empty()) {
            const mesh::Geometry* walls[]={&reference};
            shapes.emplace(o.deform,walls);
            if (o.motion.empty()) poses->times=shapes->times();
            else if (poses->times!=shapes->times()) throw std::invalid_argument("motion times differ");
        }
        frames=poses->times.size();
        if (!frames) throw std::invalid_argument("empty MPI trajectory");
        if (!o.out.empty()) {
            if (!std::filesystem::create_directory(o.out)) throw std::invalid_argument("output directory exists");
            series.emplace(std::filesystem::path(o.out)/"motion.pvd");
        }
    });
    if (moving) MPI_Bcast(&frames,1,MPI_UINT64_T,0,MPI_COMM_WORLD);
    const int device=octree::MpiIbm3D::localDevice(MPI_COMM_WORLD);
    std::unique_ptr<octree::MpiIbm3D> grid;
    for (std::uint64_t step=0;step<frames;++step) {
        if (step) {MPI_Barrier(MPI_COMM_WORLD);start=MPI_Wtime();}
        double time=0;
        if (moving) onRoot(rank,[&] {
            time=poses->times[step];
            input.wall.positions=shapes ? shapes->read(step,0,reference) : reference.positions;
            if (!o.motion.empty()) octree::transform(input.wall,poses->poses[step]);
        });
        const auto read=MPI_Wtime()-start;
        if (!grid || o.rebuild) {
            grid.reset();
            grid=std::make_unique<octree::MpiIbm3D>(MPI_COMM_WORLD,device,rank ? nullptr : &input);
        } else grid->updateGeometry(rank ? nullptr : &input.wall);
        report(o,rank,count,sample,*grid,start,read,step,time,series ? &*series:nullptr);
    }
    if (moving && !o.out.empty()) onRoot(rank,[&] {series->close();});
}
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,count;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&count);
    int status=0;
    try {
        if (argc==2 && std::string_view(argv[1])=="--help") {
            if (!rank) std::cout<<"arbormesh_mpi3d --surface FILE --domain x0 y0 z0 x1 y1 z1 "
                "--root-count nx ny nz --level L --seed x y z [--seed ...] [--periodic xyz] "
                "[--predict-load] [--motion FILE [--pivot x y z] [--axis x y z]] [--deform FILE] [--rebuild] "
                "[--out NEW_SHARED_DIRECTORY [--inline-vtu] | --repeat N]\n"
                "  --repeat reports one warm-up (sample=0) and N fresh builds.\n";
        } else {
            const auto o=parse(argc,argv);
            for (unsigned i=0;;++i) {
                generate(o,rank,count,i);
                if (i==o.repeat) break;
#ifdef ARBORMESH_TRACE_ALLOCATIONS
                const int live=!allocations.empty();
                int any;
                MPI_Allreduce(&live,&any,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
                if (any) throw std::runtime_error("live MPI mesh allocations after destruction");
                usage.clear();
#endif
            }
        }
    } catch (const std::exception& e) {
        if (!rank) std::cerr<<e.what()<<'\n';
        status=1;
    }
    MPI_Finalize();
    return status;
}
