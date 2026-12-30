#include "MpiIbm3D.hpp"
#include "RootSpacing.hpp"
#include "SurfaceMesh.hpp"
#include <charconv>
#include <iostream>
#include <sys/resource.h>

namespace {
struct Options {
    octree::MpiIbmInput mesh;
    std::string surface,out;
    bool inlineVtu=false;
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
    while (++i<argc) {
        const std::string_view key=argv[i];
        if (key=="--surface" && o.surface.empty()) o.surface=next();
        else if (key=="--domain") {point(q.domain.min);point(q.domain.max);}
        else if (key=="--root-count") {for (auto& n:roots) number(n);}
        else if (key=="--level") number(level);
        else if (key=="--seed") point(q.seeds.emplace_back());
        else if (key=="--predict-load") q.predict=true;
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
    q.level=octree::Level(level);
    const auto a=q.domain.min,b=q.domain.max;
    q.rootSize={mesh::rootSpacing(b.x-a.x,roots[0]),mesh::rootSpacing(b.y-a.y,roots[1]),
                mesh::rootSpacing(b.z-a.z,roots[2])};
    return o;
}

void generate(int argc,char** argv,int rank,int count) {
    const auto start=MPI_Wtime();
    auto o=parse(argc,argv);
    int failed=0;
    if (!rank) try {
        o.mesh.wall=mesh::SurfaceMesh(o.surface).geometry();
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        failed=1;
    }
    MPI_Bcast(&failed,1,MPI_INT,0,MPI_COMM_WORLD);
    if (failed) throw std::runtime_error("rank zero could not load the wall");
    const double read=MPI_Wtime()-start;
    const int device=octree::MpiIbm3D::localDevice(MPI_COMM_WORLD);
    octree::MpiIbm3D grid(MPI_COMM_WORLD,device,rank ? nullptr : &o.mesh);
    const auto v=grid.view();
    const auto& s=grid.stats();
    const auto writeStart=MPI_Wtime();
    if (!o.out.empty()) grid.write(o.out,o.inlineVtu);
    const double write=o.out.empty() ? 0. : MPI_Wtime()-writeStart;
    const double times[]={read,s.input,s.geometry,s.partition,s.refine,s.balance,s.exchange,
                          s.classification,s.stitch,s.total,write,MPI_Wtime()-start};
    double peak[std::size(times)]{};
    MPI_Reduce(times,peak,std::size(times),MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    const std::uint64_t volumes[]={s.sentKeys,s.receivedKeys,s.interfaceBytes,v.faceCount,v.ghostCount};
    std::uint64_t sum[std::size(volumes)]{};
    MPI_Reduce(volumes,sum,std::size(volumes),MPI_UINT64_T,MPI_SUM,0,MPI_COMM_WORLD);
    rusage rss{};
    getrusage(RUSAGE_SELF,&rss);
    std::cout<<"rank="<<rank<<" device="<<device<<" roots="<<s.roots<<" base="<<v.base
             <<" primary="<<s.primary<<" owned="<<v.count<<" ghosts="<<v.ghostCount
             <<" faces="<<v.faceCount<<" border="<<s.borderLeaves<<" sent="<<s.sentKeys
             <<" received="<<s.receivedKeys<<" rss_kib="<<rss.ru_maxrss<<std::endl;
    if (!rank) {
        std::cout<<"ranks="<<count<<" leaves="<<s.globalLeaves<<" patches="<<sum[3]/2
                 <<" ghosts="<<sum[4]<<" split_keys="<<sum[0]<<" received_keys="<<sum[1]
                 <<" split_bytes="<<8*sum[0]<<" interface_bytes="<<sum[2]<<" transport=host";
        const char* labels[]={"read","input","lbvh","partition","refine","balance","exchange",
                              "classification","stitch","build","write","total"};
        for (std::size_t i=0;i<std::size(times);++i) std::cout<<' '<<labels[i]<<"_s="<<peak[i];
        std::cout<<std::endl;
    }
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
                "[--predict-load] [--out NEW_SHARED_DIRECTORY [--inline-vtu]]\n";
        } else generate(argc,argv,rank,count);
    } catch (const std::exception& e) {
        if (!rank) std::cerr<<e.what()<<'\n';
        status=1;
    }
    MPI_Finalize();
    return status;
}
