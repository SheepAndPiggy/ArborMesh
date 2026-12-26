#include "AdaptiveMotion2D.hpp"
#include "FlowField2D.hpp"
#include <cuda_profiler_api.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>

namespace {
using namespace mesh2d;
using State=std::array<long double,4>;
using Clock=std::chrono::steady_clock;
const std::vector<double> farField{1,.3,.7,3};
void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Two triangles and a degree-two midpoint rule, including skewed near-wall cells.
__global__ void prescribe(DeviceMesh2D mesh,DeviceFlow2D flow) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=flow.cells) return;
    if (!flowActive(mesh,i)) {
        for (int k=0;k<4;++k) flow(k,i)=NAN;
        return;
    }
    const auto q=mesh.quad(i);
    double area=0, mx=0, my=0, energy=0;
    for (int j=1;j<=2;++j) {
        const auto a=q[0], b=q[j], c=q[j+1];
        const double w=cross(b-a,c-a);
        area+=w;
        for (auto p:{(a+b)*.5,(b+c)*.5,(c+a)*.5}) {
            mx+=w*p.x;
            my+=w*p.y;
            energy+=w*(.15*dot(p,p)+.025*p.x*p.y);
        }
    }
    mx/=3*area;
    my/=3*area;
    flow(0,i)=1;
    flow(1,i)=.3+.1*mx-.12*my;
    flow(2,i)=.7-.15*mx+.05*my;
    flow(3,i)=3+energy/(3*area);
}
void seed(DeviceMesh2D mesh,DeviceFlow2D flow) {
    prescribe<<<(flow.cells+127)/128,128>>>(mesh,flow);
    gpu::check(cudaGetLastError(),"manufactured averages");
}

template<class T> std::vector<T> copy(const T* p,std::size_t n) {
    std::vector<T> dst(n);
    gpu::check(cudaMemcpy(dst.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"verify transfer");
    return dst;
}

struct Error {
    long double area=0,sum=0,maximum=0;
    void add(long double a,long double diff) {
        area+=a;
        sum+=a*std::abs(diff);
        maximum=std::max(maximum,std::abs(diff));
    }
    long double mean() const { return area ? sum/area : 0; }
};
struct Totals {
    State integral{}, absolute{};
    long double active=0;
};
struct Result {
    Error constant,linear,smooth,exposed,split,merge;
    long double balance=0,geometry=0,local=0,rawMass=0,rawEnergy=0;
    unsigned background=0,near=0,ambient=0;
};

struct Verification {
    Totals old{};
    struct Cell { quadtree::MortonCode end; long double area; State integral; };
    std::vector<Cell> previous;
    std::vector<double> near;
    bool initialized=false;
    // CPU reference uses box moments, independent of the device quadrature.
    Result verify(DeviceMesh2D v,const quadtree::HostData& layout,const Mesh& m,
                  FlowField2D& field,bool chained,bool initial) {
        const auto f=field.view();
        const auto values=field.download();
        const auto ledger=copy(f.exchange,4ull*f.leaves);
        const auto delta=copy(f.changes,f.leaves);
        std::vector<Cell> current(f.leaves);
        Totals now;
        State exchange{};
        Result result;
        long double areaChange=0;
        unsigned cell=0;
        for (unsigned i=0;i<f.leaves;++i) {
            const auto b=quadtree::cellBox(v.leaves.grid,layout.codes[i],layout.levels[i]);
            const auto d=b.hi-b.lo,p=(b.hi+b.lo)*.5;
            const long double a=d.x*d.y;
            current[i].end=quadtree::lastDescendant(v.leaves.grid,layout.codes[i],layout.levels[i]);
            const auto change=delta[i];
            areaChange+=a*(change.exposedFraction-change.coveredFraction);
            for (unsigned k=0;k<4;++k) exchange[k]+=ledger[k*std::size_t(f.leaves)+i];
            if (layout.zones[i]==mesh::GEOM_ZONE) {
                if (!v.offsets) ++cell;
                continue;
            }
            check(cell<v.backgroundCount,"invalid compact cell");
            const State exact{1,.3L+.1L*p.x-.12L*p.y,.7L-.15L*p.x+.05L*p.y,
                3+.15L*(dot(p,p)+dot(d,d)/12)+.025L*p.x*p.y};
            current[i].area=a;
            now.active+=a;
            for (unsigned k=0;k<4;++k) {
                const double value=values[k*std::size_t(f.cells)+cell];
                check(std::isfinite(value),"nonfinite active value");
                now.integral[k]+=a*value;
                now.absolute[k]+=a*std::abs(value);
                current[i].integral[k]=a*value;
                const auto diff=value-exact[k];
                if (k==0) result.constant.add(a,diff);
                else if (k<3) result.linear.add(a,diff);
                else {
                    result.smooth.add(a,diff);
                    if (change.exposedFraction>0) result.exposed.add(a*change.exposedFraction,diff);
                    else if (change.sources&Prolonged) result.split.add(a,diff);
                    else if (change.sources&Restricted) result.merge.add(a,diff);
                }
            }
            result.background+=bool(change.sources&ExposedFromBackground);
            result.near+=bool(change.sources&ExposedFromNear);
            result.ambient+=bool(change.sources&ExposedFromAmbient);
            ++cell;
        }
        check(cell==v.backgroundCount,"lost background cell");
        std::vector<double> currentNear;
        for (unsigned j=0;j<v.nearCount;++j) {
            const auto i=cell+j;
            const auto q=m.quads[i];
            const double a=.5*cross(m.points[q[2]]-m.points[q[0]],m.points[q[3]]-m.points[q[1]]);
            check(a>0,"inverted near cell");
            for (unsigned k=0;k<4;++k) {
                const double value=values[k*std::size_t(f.cells)+i];
                check(std::isfinite(value),"invalid near value");
                currentNear.push_back(value);
                now.integral[k]+=a*value;
                now.absolute[k]+=a*std::abs(value);
            }
        }
        if (initialized && !initial) {
            check(currentNear==near,"rigid near field changed");
            result.rawMass=now.integral[0]-old.integral[0];
            result.rawEnergy=now.integral[3]-old.integral[3];
            result.geometry=std::abs(now.active-old.active-areaChange);
            // Independently merge-walk the two ordered partitions. Check
            // every common parent so local errors cannot cancel globally.
            std::size_t i=0,j=0;
            while (i<previous.size() && j<current.size()) {
                const auto end=std::max(previous[i].end,current[j].end);
                long double before=0,after=0,gain=0;
                State diff{};
                while (i<previous.size() && previous[i].end<=end) {
                    before+=previous[i].area;
                    for (unsigned k=0;k<4;++k) diff[k]-=previous[i].integral[k];
                    ++i;
                }
                while (j<current.size() && current[j].end<=end) {
                    after+=current[j].area;
                    const auto db=quadtree::cellBox(v.leaves.grid,layout.codes[j],layout.levels[j]);
                    gain+=(db.hi.x-db.lo.x)*(db.hi.y-db.lo.y)*
                           (delta[j].exposedFraction-delta[j].coveredFraction);
                    for (unsigned k=0;k<4;++k) {
                        const auto change=ledger[std::size_t(k)*f.leaves+j];
                        if (delta[j].exposedFraction==0 && delta[j].coveredFraction==0)
                            check(change==0,"unexpected source in shared region");
                        diff[k]+=current[j].integral[k]-change;
                    }
                    ++j;
                }
                check(std::abs(after-before-gain)<1e-13,"local area mismatch");
                const auto area=std::max(before,after);
                if (area>0) for (auto value:diff)
                    result.local=std::max(result.local,std::abs(value)/area);
            }
            check(i==previous.size() && j==current.size() && result.local<1e-11,"local budget failed");
            for (int k=0;k<4;++k)
                result.balance=std::max(result.balance,
                    std::abs(now.integral[k]-old.integral[k]-exchange[k])/old.absolute[k]);
            check(result.constant.maximum<1e-12,"constant field changed");
            check(result.geometry<1e-11 && result.balance<1e-11,"conservation budget failed");
        }
        if (initial || chained) {
            previous=std::move(current);
            near=std::move(currentNear);
            old=now;
            initialized=true;
        }
        return result;
    }
};

struct Case {
    Geometry wall;
    OversetInput body;
    MotionGrid cfg;
    std::vector<Pose2D> poses;
    Case(std::filesystem::path dir,int level) : wall(readGeometry((dir/"wall.xy").string())),
        body({(dir/"layers.xy").string()}),cfg{{{-1.5,-1.5},{2.5,1.5}},{.25,.25},{-1,1},
            static_cast<quadtree::Level>(level),{{-.15,-.34},{1.15,.34}},2} {
        std::ifstream in(dir/"poses.txt");
        double t,angle,x,y;
        while (in>>t>>angle>>x>>y) poses.push_back({{.25,0},angle*(std::numbers::pi/180),{x,y}});
        check(in.eof() && poses.size()>4,"invalid poses");
    }
};

// Export only selected verification frames. No I/O in the timing loop.
void snapshot(const std::filesystem::path& dir,const std::string& tag,DeviceMesh2D mesh,
              const Mesh& host,FlowField2D& field) {
    host.writeVtu((dir/(tag+".vtu")).string());
    std::ofstream file(dir/(tag+".csv"));
    file.exceptions(std::ios::failbit | std::ios::badbit);
    const auto v=field.view();
    const auto values=field.download();
    const auto delta=copy(v.changes,v.leaves);
    const auto active=mesh.activeLeaves ? copy(mesh.activeLeaves,mesh.backgroundCount) : std::vector<unsigned>{};
    file<<std::setprecision(17)<<"rho,rho_u,rho_v,rho_E,fresh,source_mask,error_valid,energy_error\n";
    for (unsigned i=0;i<v.cells;++i) {
        const bool bg=i<mesh.backgroundCount;
        const auto leaf=bg && mesh.activeLeaves ? active[i] : i;
        const auto info=bg ? delta[leaf] : RemapLeaf{};
        const auto q=host.quads[i];
        const auto p=(host.points[q[0]]+host.points[q[2]])*.5;
        const auto d=host.points[q[2]]-host.points[q[0]];
        const auto exact=3+.15*(dot(p,p)+dot(d,d)/12)+.025*p.x*p.y;
        for (unsigned k=0;k<v.components;++k) file<<values[std::size_t(k)*v.cells+i]<<',';
        file<<info.exposedFraction<<','<<info.sources<<',';
        const bool valid=bg && host.zones[i]!=mesh::GEOM_ZONE;
        file<<valid<<','<<(valid ? values[3ull*v.cells+i]-exact : 0.);
        file<<'\n';
    }
}

template<class Grid>
void accuracy(const Case& input,bool overset,std::ostream& out,const std::filesystem::path& samples) {
    auto grid=overset ? Grid(input.cfg,input.body) : Grid(input.cfg,input.wall);
    FlowField2D constant(farField,Reconstruction::Constant), linear(farField,Reconstruction::Linear);
    FlowField2D limited(farField), chain(farField);
    FlowField2D* fields[]={&constant,&linear,&limited,&chain};
    const char* names[]={"constant","linear","limited","chain"};
    Verification verification[4];
    unsigned exposed=0;
    for (unsigned i=0;i<input.poses.size();++i) {
        const auto v=grid.updateDevice(input.poses[i]);
        const auto& mesh=grid.download().mesh;
        for (int k=0;k<4;++k) {
            auto& f=*fields[k];
            const bool chained=k==3;
            if (i) {
                f.transfer(v);
                const auto r=verification[k].verify(v,grid.layout(),mesh,f,chained,false);
                out<<(overset ? "overset" : "ibm")<<','<<names[k]<<','<<i<<','
                   <<r.constant.maximum<<','<<r.linear.maximum<<','<<r.smooth.mean()<<','
                   <<r.smooth.maximum<<','<<r.exposed.mean()<<','<<r.exposed.maximum<<','
                   <<r.split.mean()<<','<<r.merge.maximum<<','<<r.balance<<','<<r.geometry<<','
                   <<r.background<<','<<r.near<<','<<r.ambient<<','<<r.exposed.area<<','
                   <<r.local<<','<<r.rawMass<<','<<r.rawEnergy<<'\n';
                if (chained && !samples.empty() && (i==1 || i+1==input.poses.size() || 4*i==input.poses.size()-1))
                    snapshot(samples,(overset?"ov_":"ibm_")+std::to_string(i),v,mesh,f);
                if (k==1) {
                    check(r.linear.maximum<1e-10,"affine reproduction failed; inspect ambient fallback");
                    check(r.merge.maximum<1e-11,"quadratic restriction failed");
                    exposed+=r.near+r.background+r.ambient;
                }
            }
            if (!i || !chained) {
                seed(v,i ? f.view() : f.initialize(v));
                verification[k].verify(v,grid.layout(),mesh,f,chained,true);
            }
        }
    }
    check(exposed>0,"no fresh cell tested");
}

template<class Grid>
void benchmark(const Case& input,bool overset,int repeats,std::ostream& out,bool trace) {
    using Clock=std::chrono::steady_clock;
    for (int r=-1;r<repeats;++r) {
        auto grid=overset ? Grid(input.cfg,input.body) : Grid(input.cfg,input.wall);
        FlowField2D field(farField);
        for (unsigned i=0;i<input.poses.size();++i) {
            if (trace && !r && i==1) gpu::check(cudaProfilerStart(),"start capture");
            auto t=Clock::now();
            auto view=grid.updateDevice(input.poses[i]);
            const auto ready=Clock::now();
            if (i) field.transfer(view);
            else seed(view,field.initialize(view));
            gpu::check(cudaStreamSynchronize(nullptr),"finish flow transfer");
            const auto end=Clock::now();
            if (r>=0 && i) {
                auto ms=[](auto dt){ return std::chrono::duration<double,std::milli>(dt).count(); };
                out<<(overset?"overset":"ibm")<<','<<r<<','<<i<<','<<view.cellCount()<<','
                   <<ms(ready-t)<<','<<ms(end-ready)<<','<<ms(end-t)<<'\n';
            }
        }
        if (trace && !r) gpu::check(cudaProfilerStop(),"stop capture");
    }
}
}

int main(int argc,char** argv) {
    try {
        if (argc<4 || argc>5) throw std::invalid_argument("pitch_flow2d case-dir level repeats [fixed|samples|trace-ibm|trace-ov]");
        const int level=std::stoi(argv[2]), repeats=std::stoi(argv[3]);
        check(level>0 && level<=32 && repeats>0,"invalid parameters");
        const std::filesystem::path dir=argv[1];
        const Case input(dir,level);
        const std::string mode=argc==5 ? argv[4] : "";
        const bool fixed=mode=="fixed", trace=mode=="trace-ibm" || mode=="trace-ov";
        check(mode.empty() || fixed || trace || mode=="samples","invalid flow benchmark mode");
        std::ofstream timing(dir/(trace ? mode+".csv" : fixed ? "fixed_times.csv" : "flow_times.csv"));
        timing.exceptions(std::ios::failbit | std::ios::badbit);
        timing<<"mode,repeat,frame,cells,grid_ms,flow_ms,total_ms\n";
        for (bool ov:{false,true}) {
            if (trace && std::string(argv[4])!=(ov?"trace-ov":"trace-ibm")) continue;
            if (fixed) benchmark<FixedMotion2D>(input,ov,repeats,timing,false);
            else benchmark<AdaptiveMotion2D>(input,ov,repeats,timing,trace);
        }
        if (!trace) {
            std::ofstream errors(dir/(fixed ? "fixed_errors.csv" : "flow_errors.csv"));
            errors.exceptions(std::ios::failbit | std::ios::badbit);
            errors<<std::setprecision(15)
                  <<"mode,method,frame,constant_max,linear_max,smooth_l1,smooth_max,fresh_l1,fresh_max,"
                    "refined_l1,merged_max,balance,area_residual,background,near,ambient,exposed_area,local_budget,raw_mass_change,raw_energy_change\n";
            const auto samples=mode=="samples" ? dir/"samples" : std::filesystem::path{};
            if (!samples.empty()) std::filesystem::create_directories(samples);
            for (bool ov:{false,true}) {
                if (fixed) accuracy<FixedMotion2D>(input,ov,errors,samples);
                else accuracy<AdaptiveMotion2D>(input,ov,errors,samples);
            }
        }
        std::cout<<"Pitching flow transfer passed\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
