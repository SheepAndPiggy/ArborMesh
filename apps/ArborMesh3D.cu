// STL -> GPU LBVH -> base grid -> surface refinement -> 2:1 balance
// -> refinement regions -> zone classification -> VTU export, with a
// wall-clock time per stage.
//
// Usage:
//   arbormesh3d --stl <surface.stl> --level <L>
//                 --domain <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>
//                 --root <dx> <dy> <dz> --out <prefix>
//
// Levels follow Foundation: the domain is level 0, the base grid level 1.
// --root is the requested base cell size; per axis the count is
// floor(extent / d) (at least 1) and the extent is split evenly, so the
// actual base cells may be slightly larger (Foundation convertDx).
//                 [--seed <x> <y> <z>]      classify FLUID/CUT/GEOM zones
//                 [--parts]                 write <prefix>_{fluid,cut,geom,xmin..zmax}.vtu
//                 [--no-full]               skip <prefix>.vtu (whole mesh)
//                 [--slice <axis> <value>]  write <prefix>_slice.vtu
//                 [--box <xmin> <ymin> <zmin> <xmax> <ymax> <zmax> <level> <surface|volume>]
//                 [--sphere <cx> <cy> <cz> <r> <level> <surface|volume>]
//                 [--cylinder <x0> <y0> <z0> <x1> <y1> <z1> <r> <level> <surface|volume>]
//                 [--region-mesh <file.stl|file.vtu> <level> <surface|volume>]
//                 refinement regions (repeatable), applied after the 2:1 balance
//                 [--wall-distance]         signed wall distance at every corner (needs --seed)
//                 [--dat]                   write <prefix>.dat (Tecplot ASCII FEBRICK)
//                 [--iso <value>]           also extract that iso-surface to <prefix>_iso.stl
//                                           (off by default; needs --wall-distance)

#if defined(ARBORMESH_FOUNDATION_EXPORT)
#include "FoundationAddon.hpp"
#include <dlfcn.h>
#endif

#include "OcTreeData.hpp"
#include "Overset.hpp"
#include "SurfaceMesh.hpp"
#include "OcTreeVtuWriter.hpp"
#include "RefineRegion.hpp"
#include "StlReader.hpp"
#include "VtuReader.hpp"
#include "SurfaceData.hpp"
#include "SizeField.hpp"
#include "VolumeMesh.hpp"
#include "IsoSurface.hpp"
#include "StlWriter.hpp"
#include "TecplotDat.hpp"
#include "WallDistance.hpp"
#include "MedialPointsWriter.hpp"
#include "FixedMotion3D.hpp"
#include "OversetMotion3D.hpp"
#include "VertexSequence.hpp"
#include "SurfaceNormals3D.hpp"
#include "SurfaceSampling3D.hpp"
#include "MotionCollection.hpp"
#include "TopologyOutput3D.hpp"
#include "OutputPaths.hpp"
#include "RootSpacing.hpp"
#include "CheckBackground.hpp"
#include "CheckSurface.hpp"
#include "VolumeQuality.hpp"
#include "CutOutput3D.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <sstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

#ifdef ARBORMESH_FOUNDATION_EXPORT
template<class Writer>
Writer loadWriter(const char* symbol) {
    // Keep loaded for the process lifetime, including CUDA shutdown.
    const auto path = std::filesystem::read_symlink("/proc/self/exe").parent_path() /
                      "libarbormesh_foundation.so";
    auto* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(std::string("cannot load optional Foundation exporter: ") + dlerror());
    auto factory = reinterpret_cast<Writer(*)()>(dlsym(handle, symbol));
    if (!factory) throw std::runtime_error("incompatible Foundation exporter, install the matching build");
    return factory();
}

auto ibmWriter() {
    static const auto writer = loadWriter<foundation::IbmWriter>("arborIbmWriterV1");
    return writer;
}
auto oversetWriter() {
    static const auto writer = loadWriter<foundation::OversetWriterV2>("arborOversetWriterV2");
    return writer;
}
#endif

__global__ void sampleMedialSizes(feature::SizeFieldView field, const double* centers,
                                  std::size_t count, double* sizes) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sizes[i] = field.at(centers + 3 * i);
}

void exportMedialPoints(const std::string& path, const feature::SizeField& field, double layers) {
    const auto view = field.view();
    std::vector<medial::Point> points;
    std::vector<double> centers;
    for (const auto& ball : field.medialBalls().download()) {
        if (ball.contact < 0 || ball.classification == medial::ContactClass::SmoothLocal) continue;
        const double size = std::clamp(ball.contactDistance / layers, view.hMin, view.hMax);
        points.push_back({{ball.center[0], ball.center[1], ball.center[2]}, ball.radius, ball.contactDistance,
                          size, 0, ball.contactAngleDegrees, ball.classification});
        centers.insert(centers.end(), {ball.center[0], ball.center[1], ball.center[2]});
    }
    if (!points.empty()) {
        gpu::DeviceArray<double> deviceCenters;
        deviceCenters.upload(centers);
        gpu::DeviceArray<double> sizes(points.size());
        sampleMedialSizes<<<(points.size() + 255) / 256, 256>>>(view, deviceCenters.data(), points.size(), sizes.data());
        gpu::check(cudaGetLastError(), "sample 3D medial point sizes");
        const auto values = sizes.download();
        for (std::size_t i = 0; i < points.size(); ++i) points[i].targetSize = values[i];
    }
    medial::writePointsVtp(path, points);
}

// Synchronizes the device so a stage's time includes all of its GPU work.
double lap(Clock::time_point& mark) {
    gpu::check(cudaDeviceSynchronize(), "stage sync");
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - mark).count();
    mark = now;
    return seconds;
}

void row(const char* name, double seconds, const std::string& detail = "") {
    std::printf("  %-30s %10.4f s  %s\n", name, seconds, detail.c_str());
}

struct Options {
    std::string motion;
    std::string deform;
    bool moving() const { return !motion.empty() || !deform.empty(); }
    bool independent = false, globalAxis = false;
    std::vector<std::pair<std::string,bool>> extraWalls;
    bool adaptive = false;
    octree::PeriodicAxes periodic=octree::PeriodicAxes::None;
    bool leafMap=false;
    mesh::Vec3d pivot, axis{0,0,1};
    unsigned exportEvery = 1;
    std::string surfacePath;
    bool surfaceVtu = false;
    mesh::QuadSplit quadSplit=mesh::QuadSplit::First;
    std::vector<overset::BlockFiles> blocks;
    std::vector<mesh::Vec3d> seeds;
    unsigned extra = 0;
    unsigned seamExtra = 4;
    bool foundationVtu = false;
    overset::OverlapRepair repairOverlap=overset::OverlapRepair::None;
    bool donors = false;
    bool inlineVtu = false;
    int level = -1;
    bool featureSizing = false;
    feature::SizeFieldOptions sizing;
    unsigned cutLayers = 0;
    double domain[6] = {};
    double root[3] = {};
    std::string out;
    std::string medialPoints;
    std::string samplePoints;
    bool surfaceFrames = false;
    bool cutFaces = false;
    bool checkBackground = false;
    unsigned leafBudget = 0;
    std::vector<octree::DistanceBand3D> bands;
    bool feedback() const { return !samplePoints.empty() || !bands.empty(); }
    bool needNormals() const {
        return !samplePoints.empty() ||
               std::any_of(bands.begin(),bands.end(),[](const auto& b){return b.inside!=b.outside;});
    }
    std::optional<mesh::Vec3d> seed;
    bool parts = false;
    bool full = true;
    std::optional<std::pair<int, double>> slice;
    std::vector<refine::RefineRegion> regions;
    bool wallDistance = false;
    bool dat = false;
    bool dmh = false;
    std::string dmhOut;
    std::optional<double> iso;

    std::filesystem::path pairPath() const {
        if (dmh || foundationVtu) return std::filesystem::path(out)/"periodic.csv";
        return out+"_periodic.csv";
    }
};

[[noreturn]] void usage(const char* program, int status = 2) {
    std::fprintf(
        status == 0 ? stdout : stderr,
        "usage: %s --check-surface file.stl|file.vtu [--require-closed] [--resolve-quad-diagonals]\n"
        "   or: %s --check-volume volume.vtu [--min-scaled-jacobian value] [--check-interfaces]\n"
        "   or: %s ( --stl <surface.stl> | --surface <surface.vtu> ) --level <L>\n"
        "          [--near-wall volume.vtu --near-wall-top top.vtu] (Full OverSet only)\n"
        "          or replace surface inputs with repeated --overset-block wall volume top\n"
        "          or --overset-config blocks.json; --seed is mandatory for OverSet\n"
        "          [--co-resident-extra-level N] [--seam-extra-level N]\n"
        "          [--donors]  add native OverSet receiver CSV alongside binary VTU\n"
        "          --domain <xmin> <ymin> <zmin> <xmax> <ymax> <zmax>\n"
        "          ( --root dx dy dz | --root-count nx ny nz ) --out <prefix>\n"
        "          [--seed <x> <y> <z>] [--parts] [--no-full] [--slice <axis> <value>]\n"
        "          [--inline-vtu]  inline Base64 for full IBM VTU files\n"
        "          Repeat --seed to retain separate static fluid components.\n"
        "          [--box x0 y0 z0 x1 y1 z1 L surface|volume] [--sphere cx cy cz r L surface|volume]\n"
        "          [--cylinder x0 y0 z0 x1 y1 z1 r L surface|volume]\n"
        "          [--region-mesh <file> L surface|volume]\n"
        "          [--feature-size [--sharp-angle deg] [--circle-points n] [--gap-layers n] [--gradation alpha]]\n"
        "          [--stable-contacts]  resolve equal radii by input face index (requires --feature-size)\n"
        "          [--cut-layers N]  raise N face-neighbor layers to the CUT level\n"
        "          [--periodic xyz]  select x, y, z or a combination; write periodic patch CSV\n"
        "          [--check-background]  audit complete background coverage, edges and face balance\n"
        "          [--resolve-quad-diagonals]  change conflicting VTK_QUAD splits on walls and Top\n"
        "          [--leaf-map]  write old/new background relationships between saved motion frames\n"
        "          IBM only, static or moving (fixed motion reports coverage only):\n"
        "          [--distance-band inside outside L] [--body-band bodyId inside outside L]\n"
        "          [--sample-points file]  x y z [level [maxEdge]] per row, world coordinates\n"
        "          [--leaf-budget N]  cap extra refinement, preserve the geometric layout on overflow\n"
        "          [--cut-faces]  save IBM leaf/triangle contacts, labels, areas and centroids\n"
        "          [--surface-frames]  also save indexed surface, displacements and normals as VTP\n"
        "          [--motion poses.txt [--adaptive-motion] [--pivot x y z] [--axis x y z] [--export-every N]]\n"
        "          or --body-motion file: time then pivot xyz, axis xyz, degrees, translation xyz per body\n"
        "          [--deform frames.txt]  per-wall coordinates or @mode displacements and time weights\n"
        "          motion needs --seed and a new or empty --out directory\n"
        "          [--medial-points path.vtp]  export retained medial points and sizes (requires --feature-size)\n"
        "          [--wall-distance] [--dat] [--iso <value>]\n"
#if defined(ARBORMESH_FOUNDATION_EXPORT)
        "          [( --dmh | --foundation-vtu ) --seed x y z --out <new-or-empty-directory>]\n"
        "          [--dmh-out <separate directory>]  add native DMH alongside binary VTU\n"
        "          [--repair-overlap | --repair-overlap-local]  subdivide overloaded HEX8 blocks or cells\n",
#else
        "          Foundation export unavailable in this build.\n",
#endif
        program,program,program
    );
    std::exit(status);
}

Options parse(int argc, char** argv) {
    Options o;
    std::vector<std::filesystem::path> inputs;
    std::optional<std::string> nearWall, top;
    bool oversetOptions = false;
    bool motionOptions = false;
    bool hasSizingParameter = false;
    bool hasDomain = false;
    bool hasRoot = false;
    unsigned roots[3]{};
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need = [&](int count) {
            if (i + count >= argc) {
                throw std::invalid_argument("missing values after " + key);
            }
        };
        auto number = [&]() {
            const std::string token = argv[++i];
            std::size_t used;
            const double value = std::stod(token, &used);
            if (used != token.size() || !std::isfinite(value)) {
                throw std::invalid_argument("invalid numeric value for " + key + ": " + token);
            }
            return value;
        };
        auto integer = [&]() {
            const std::string token = argv[++i];
            std::size_t used;
            const int value = std::stoi(token, &used);
            if (used != token.size()) {
                throw std::invalid_argument("invalid integer for " + key + ": " + token);
            }
            return value;
        };
        auto levelArg = [&]() {
            const int level = integer();
            if (level < octree::kBaseLevel || level > 255) {
                throw std::invalid_argument("region level must be in [1, 255] (1 = base grid)");
            }
            return static_cast<octree::Level>(level);
        };
        auto modeArg = [&]() {
            const std::string mode = argv[++i];
            if (mode == "surface") return refine::RefineMode::Surface;
            if (mode == "volume") return refine::RefineMode::Volume;
            throw std::invalid_argument("refine mode must be 'surface' or 'volume', got " + mode);
        };
        if (key == "--stl" || key == "--surface") {
            need(1);
            if (!o.surfacePath.empty()) {
                o.extraWalls.emplace_back(argv[++i],key == "--surface");
                continue;
            }
            o.surfacePath = argv[++i];
            o.surfaceVtu = key == "--surface";
        } else if (key == "--deform") {
            need(1);
            if (!o.deform.empty()) throw std::invalid_argument("select one deformation manifest");
            o.deform=argv[++i];
            if (o.deform.empty()) throw std::invalid_argument("empty --deform path");
        } else if (key == "--check-background") {
            o.checkBackground=true;
        } else if (key == "--resolve-quad-diagonals") {
            o.quadSplit=mesh::QuadSplit::ResolveConflicts;
        } else if (key == "--periodic") {
            need(1);
            const std::string axes=argv[++i];
            if (axes.empty()) throw std::invalid_argument("empty --periodic axis list");
            for (char axis:axes) {
                if (axis<'x' || axis>'z' || (unsigned(o.periodic)&(1u<<(axis-'x'))))
                    throw std::invalid_argument("--periodic expects distinct axes x, y, z");
                o.periodic=o.periodic|octree::PeriodicAxes(1u<<(axis-'x'));
            }
        } else if (key == "--leaf-map") {
            o.leafMap=true;
            motionOptions=true;
        } else if (key == "--adaptive-motion") {
            o.adaptive = true;
            motionOptions = true;
        } else if (key == "--motion" || key == "--body-motion") {
            need(1);
            if (!o.motion.empty()) throw std::invalid_argument("select one motion file");
            o.independent = key == "--body-motion";
            o.motion = argv[++i];
            if (o.motion.empty()) throw std::invalid_argument("empty --motion path");
        } else if (key == "--pivot" || key == "--axis") {
            need(3);
            o.globalAxis = true;
            motionOptions = true;
            const mesh::Vec3d value{number(),number(),number()};
            if (key == "--pivot") o.pivot = value;
            else o.axis = value;
        } else if (key == "--export-every") {
            need(1);
            motionOptions = true;
            const auto step = integer();
            if (step < 1) throw std::invalid_argument("--export-every must be positive");
            o.exportEvery = step;
        } else if (key == "--near-wall" || key == "--near-wall-top") {
            need(1);
            auto& target = key == "--near-wall" ? nearWall : top;
            if (target) throw std::invalid_argument("for multiple objects repeat --overset-block");
            target = argv[++i];
        } else if (key == "--overset-block") {
            need(3);
            o.blocks.push_back({argv[i+1], argv[i+2], argv[i+3]});
            i += 3;
        } else if (key == "--overset-config") {
            need(1);
            inputs.emplace_back(argv[++i]);
            const auto files = overset::readBlockList(inputs.back().string());
            o.blocks.insert(o.blocks.end(), files.begin(), files.end());
        } else if (key == "--co-resident-extra-level" || key == "--seam-extra-level") {
            need(1);
            const auto extra = integer();
            if (extra < 0 || extra > 255) throw std::invalid_argument("invalid extra level");
            if (key == "--seam-extra-level") o.seamExtra = extra;
            else o.extra = extra;
            oversetOptions = true;
        } else if (key == "--feature-size") {
            o.featureSizing = true;
        } else if (key == "--stable-contacts") {
            hasSizingParameter = true;
            o.sizing.stableContacts = true;
        } else if (key == "--sharp-angle" || key == "--circle-points" ||
                   key == "--gap-layers" || key == "--gradation") {
            need(1);
            hasSizingParameter = true;
            const double value = number();
            if (key == "--sharp-angle") o.sizing.sharpAngleDegrees = value;
            if (key == "--circle-points") o.sizing.pointsPerCircle = value;
            if (key == "--gap-layers") o.sizing.layersPerGap = value;
            if (key == "--gradation") o.sizing.gradation = value;
        } else if (key == "--distance-band" || key == "--body-band") {
            const bool single=key=="--body-band";
            need(single ? 4 : 3);
            octree::DistanceBand3D band;
            if (single) {
                const int id=integer();
                if (id<0) throw std::invalid_argument("body index must be nonnegative");
                band.body=id;
            }
            band.inside=number();
            band.outside=number();
            band.level=levelArg();
            if (band.inside<0 || band.outside<0)
                throw std::invalid_argument("distance band widths must be nonnegative");
            o.bands.push_back(band);
        } else if (key == "--sample-points") {
            need(1);
            if (!o.samplePoints.empty() || !*argv[i+1])
                throw std::invalid_argument("select one --sample-points file");
            o.samplePoints=argv[++i];
        } else if (key == "--surface-frames") {
            o.surfaceFrames=true;
        } else if (key == "--cut-faces") {
            o.cutFaces=true;
        } else if (key == "--leaf-budget") {
            need(1);
            const int n=integer();
            if (n<=0) throw std::invalid_argument("--leaf-budget must be positive");
            o.leafBudget=n;
        } else if (key == "--cut-layers") {
            need(1);
            const std::string token = argv[++i];
            std::size_t used;
            const long long value = std::stoll(token, &used);
            if (used != token.size() || value < 0 || value > std::numeric_limits<unsigned>::max()) {
                throw std::invalid_argument("cut-layers must be a nonnegative integer");
            }
            o.cutLayers = static_cast<unsigned>(value);
        } else if (key == "--level") {
            need(1);
            o.level = integer();
        } else if (key == "--domain") {
            need(6);
            for (double& v : o.domain) v = number();
            hasDomain = true;
        } else if (key == "--root") {
            need(3);
            if (roots[0]) throw std::invalid_argument("select --root or --root-count");
            for (double& v : o.root) v = number();
            hasRoot = true;
        } else if (key == "--root-count") {
            need(3);
            if (hasRoot) throw std::invalid_argument("select --root or --root-count");
            for (auto& n:roots) {
                const int count=integer();
                if (count<=0) throw std::invalid_argument("--root-count needs positive integers");
                n=count;
            }
            hasRoot=true;
        } else if (key == "--out") {
            need(1);
            o.out = argv[++i];
        } else if (key == "--medial-points") {
            need(1);
            o.medialPoints = argv[++i];
        } else if (key == "--seed") {
            need(3);
            mesh::Vec3d s;
            s.x = number();
            s.y = number();
            s.z = number();
            o.seed = s;
            o.seeds.push_back(s);
        } else if (key == "--parts") {
            o.parts = true;
        } else if (key == "--no-full") {
            o.full = false;
        } else if (key == "--slice") {
            need(2);
            const int axis = integer();
            o.slice = std::make_pair(axis, number());
        } else if (key == "--wall-distance") {
            o.wallDistance = true;
        } else if (key == "--donors") {
            o.donors = true;
        } else if (key == "--inline-vtu") {
            o.inlineVtu = true;
        } else if (key == "--repair-overlap" || key == "--repair-overlap-local") {
            if (o.repairOverlap!=overset::OverlapRepair::None)
                throw std::invalid_argument("select one OverSet repair policy");
            o.repairOverlap=key=="--repair-overlap" ? overset::OverlapRepair::Block : overset::OverlapRepair::Local;
        } else if (key == "--dmh-out") {
            need(1);
            o.dmhOut = argv[++i];
            if (o.dmhOut.empty()) throw std::invalid_argument("empty --dmh-out path");
        } else if (key == "--dmh") {
            o.dmh = true;
        } else if (key == "--foundation-vtu") {
            o.foundationVtu = true;
        } else if (key == "--dat") {
            o.dat = true;
        } else if (key == "--iso") {
            need(1);
            o.iso = number();
        } else if (key == "--box") {
            need(8);
            refine::BoxShape b;
            b.min.x = number(); b.min.y = number(); b.min.z = number();
            b.max.x = number(); b.max.y = number(); b.max.z = number();
            const octree::Level level = levelArg();
            o.regions.push_back(refine::RefineRegion::box(b, level, modeArg()));
        } else if (key == "--sphere") {
            need(6);
            refine::SphereShape sp;
            sp.center.x = number(); sp.center.y = number(); sp.center.z = number();
            sp.radius = number();
            const octree::Level level = levelArg();
            o.regions.push_back(refine::RefineRegion::sphere(sp, level, modeArg()));
        } else if (key == "--cylinder") {
            need(9);
            refine::CylinderShape c;
            c.p0.x = number(); c.p0.y = number(); c.p0.z = number();
            c.p1.x = number(); c.p1.y = number(); c.p1.z = number();
            c.radius = number();
            const octree::Level level = levelArg();
            o.regions.push_back(refine::RefineRegion::cylinder(c, level, modeArg()));
        } else if (key == "--region-mesh") {
            need(3);
            const std::string path = argv[++i];
            const octree::Level level = levelArg();
            inputs.push_back(path);
            o.regions.push_back(refine::RefineRegion::meshFile(path, level, modeArg()));
        } else {
            throw std::invalid_argument("unknown option " + key);
        }
    }
    if (motionOptions && !o.moving()) throw std::invalid_argument("motion options require a motion or deformation file");
    if (o.globalAxis && o.motion.empty()) throw std::invalid_argument("--axis/--pivot require --motion");
    if (o.independent && o.globalAxis)
        throw std::invalid_argument("--body-motion specifies its own pivots and axes");
    if (!o.extraWalls.empty() && ((!o.independent && o.deform.empty()) || nearWall || top || !o.blocks.empty()))
        throw std::invalid_argument("multiple IBM surfaces require --body-motion or --deform without OverSet inputs");
    if (o.moving() && (oversetOptions || o.seeds.size() != 1 ||
        !o.medialPoints.empty() || !o.regions.empty() || !o.full || o.parts || o.slice || o.wallDistance ||
        o.dat || o.dmh || o.foundationVtu || o.iso)) {
        throw std::invalid_argument("--motion requires one --seed and full VTU, without static refinement options");
    }
    if (nearWall || top) {
        if (!o.blocks.empty() || o.surfacePath.empty() || !nearWall || nearWall->empty() ||
            !top || top->empty()) {
            throw std::invalid_argument("Full OverSet requires wall, --near-wall and --near-wall-top together");
        }
        o.blocks.push_back({o.surfacePath, *nearWall, *top});
    } else if (!o.blocks.empty() && !o.surfacePath.empty()) {
        throw std::invalid_argument("IBM and OverSet blocks cannot be mixed");
    }
    if (o.repairOverlap!=overset::OverlapRepair::None && (o.blocks.empty() || (!o.dmh && o.dmhOut.empty()))) {
        throw std::invalid_argument("overlap repair requires Full OverSet and DMH output");
    }
    if (o.blocks.empty() && oversetOptions) throw std::invalid_argument("extra levels require OverSet");
    if (o.inlineVtu && (!o.blocks.empty() || !o.full || o.dmh || o.foundationVtu))
        throw std::invalid_argument("--inline-vtu requires full IBM VTU output");
    if (!o.blocks.empty() && (o.feedback() || o.surfaceFrames || o.leafBudget))
        throw std::invalid_argument("distance bands, sampling and surface frames require IBM");
    if (o.leafBudget && !o.feedback())
        throw std::invalid_argument("--leaf-budget requires a band or --sample-points");
    for (const auto& band:o.bands)
        if (band.body!=UINT32_MAX && band.body>o.extraWalls.size())
            throw std::invalid_argument("--body-band index exceeds the number of IBM surfaces");
    if (o.cutFaces && (!o.blocks.empty() || !o.full || o.dmh || o.foundationVtu))
        throw std::invalid_argument("--cut-faces requires full IBM VTU output");
    if (o.cutFaces && !o.moving() &&
        std::filesystem::exists(std::filesystem::symlink_status(o.out+"_cut_faces.csv")))
        throw std::invalid_argument("CUT table already exists");
    if (o.surfaceFrames || !o.samplePoints.empty()) {
        namespace fs = std::filesystem;
        if (o.dmh || o.foundationVtu)
            throw std::invalid_argument("use normal VTU with optional --dmh-out for VTP diagnostics");
        if (!o.samplePoints.empty() && !fs::is_regular_file(o.samplePoints))
            throw std::invalid_argument("missing --sample-points file");
        if (!o.moving()) {
            const auto check=[&](const std::string& path) {
                const auto dest=fs::weakly_canonical(fs::absolute(path));
                for (const auto& other:{o.medialPoints,o.dmhOut})
                    if (!other.empty() && dest==fs::weakly_canonical(fs::absolute(other)))
                        throw std::invalid_argument("conflicting output paths for "+path);
                if (fs::exists(fs::symlink_status(path)))
                    throw std::invalid_argument("VTP diagnostic already exists: "+path);
            };
            if (o.surfaceFrames) check(o.out+"_surface.vtp");
            if (!o.samplePoints.empty()) check(o.out+"_samples.vtp");
        }
    }
    if (o.donors && (o.blocks.empty() || o.dmh || o.foundationVtu || !o.full)) {
        throw std::invalid_argument("--donors requires full binary OverSet VTU output");
    }
    if (o.donors && !o.moving() && std::filesystem::exists(o.out+"_donors.csv")) {
        throw std::invalid_argument("donor CSV already exists");
    }
    if (!o.blocks.empty()) {
        if (!o.seed) throw std::invalid_argument("Full OverSet requires --seed");
        if (o.slice || o.iso || (!o.full && !o.parts && !o.dat && !o.dmh && !o.foundationVtu)) {
            throw std::invalid_argument("use full OverSet VTU, --parts, --dat or --dmh for mixed cells");
        }
        namespace fs = std::filesystem;
        for (const auto& block : o.blocks) {
            for (const auto& path : {block.wall, block.volume, block.top}) {
                if (!fs::is_regular_file(path)) throw std::invalid_argument("missing OverSet input: " + path);
                inputs.push_back(path);
            }
        }
    }
    if ((o.surfacePath.empty() && o.blocks.empty()) || o.out.empty() || !hasDomain || !hasRoot) {
        usage(argv[0]);
    }
    if (roots[0]) for (int a=0;a<3;++a)
        o.root[a]=mesh::rootSpacing(o.domain[a+3]-o.domain[a],roots[a]);
    if (o.level < octree::kBaseLevel || o.level > 255) {
        throw std::invalid_argument("level must be in [1, 255] (1 = base grid, Foundation numbering)");
    }
    if (hasSizingParameter && !o.featureSizing) throw std::invalid_argument("size parameters require --feature-size");
    if (o.featureSizing) {
        for (const auto& region : o.regions) {
            if (region.level() > o.level) throw std::invalid_argument("region exceeds feature-size max level");
        }
    }
    if (o.dmh && o.foundationVtu) throw std::invalid_argument("select --dmh or --foundation-vtu");
    if (!o.medialPoints.empty()) {
        if (!o.featureSizing) throw std::invalid_argument("--medial-points requires --feature-size");
        namespace fs = std::filesystem;
        const fs::path path(o.medialPoints);
        if (path.extension() != ".vtp") throw std::invalid_argument("--medial-points requires a .vtp path");
        if (!path.parent_path().empty() && !fs::is_directory(path.parent_path())) {
            throw std::invalid_argument("Medial points output parent does not exist");
        }
        const auto destination = fs::absolute(path).lexically_normal();
        if (!o.surfacePath.empty() && destination == fs::absolute(o.surfacePath).lexically_normal()) {
            throw std::invalid_argument("Medial points path must differ from input path");
        }
        if (o.dmh || o.foundationVtu) {
            const auto directory = fs::absolute(o.out).lexically_normal();
            const auto relative = destination.lexically_relative(directory);
            if (relative.empty() || (relative.begin() != relative.end() && *relative.begin() != "..")) {
                throw std::invalid_argument("Medial points must be outside the Foundation output directory");
            }
        }
    }
    if (!o.dmhOut.empty()) {
        namespace fs = std::filesystem;
        if (o.dmh || o.foundationVtu || !o.seed || !o.full) {
            throw std::invalid_argument("--dmh-out requires --seed and normal full VTU output");
        }
        const auto dir = fs::weakly_canonical(fs::absolute(o.dmhOut));
        const auto normal = fs::weakly_canonical(fs::absolute(o.moving() ? o.out : o.out+".vtu"));
        if (dir == normal || dir == normal.parent_path() || dir.parent_path() == normal ||
            !fs::is_directory(dir.parent_path()) ||
            (fs::exists(dir) && (!fs::is_directory(dir) || !fs::is_empty(dir)))) {
            throw std::invalid_argument("--dmh-out needs a separate new or empty directory");
        }
    }
    if (o.dmh || o.foundationVtu || !o.dmhOut.empty()) {
#if !defined(ARBORMESH_FOUNDATION_EXPORT)
        throw std::invalid_argument("Foundation output mode requires the Foundation SDK at build time");
#else
        if (o.blocks.empty()) ibmWriter();
        else oversetWriter();
#endif
    }
    if (o.dmh || o.foundationVtu) {
        if (!o.seed) throw std::invalid_argument("Foundation output requires --seed");
        if (o.parts || o.slice || o.wallDistance || o.dat || o.iso) {
            throw std::invalid_argument("Foundation export fixes the output layout; --parts, --slice, "
                                        "--wall-distance, --dat and --iso cannot be combined with it");
        }
        namespace fs = std::filesystem;
        fs::path output = fs::absolute(o.out).lexically_normal();
        if (!output.has_filename() && output.has_relative_path()) output = output.parent_path();
        if (!fs::is_directory(output.parent_path())) {
            throw std::invalid_argument("parent of DMH --out must be an existing directory");
        }
        const auto status = fs::symlink_status(output);
        if (fs::exists(status) && (!fs::is_directory(status) || !fs::is_empty(output))) {
            throw std::invalid_argument("DMH --out must be a new or empty directory");
        }
        o.full = false;
    }
    if ((o.parts || o.wallDistance || o.dat) && !o.seed) {
        throw std::invalid_argument("--parts, --wall-distance and --dat need --seed");
    }
    if (o.iso && !o.wallDistance) {
        throw std::invalid_argument("--iso needs --wall-distance");
    }
    if (o.periodic!=octree::PeriodicAxes::None && !o.moving()) {
        namespace fs=std::filesystem;
        if (fs::exists(fs::symlink_status(o.pairPath())))
            throw std::invalid_argument("periodic pair CSV already exists: "+o.pairPath().string());
        if (!o.dmhOut.empty() && fs::weakly_canonical(fs::absolute(o.dmhOut))==
                                fs::weakly_canonical(fs::absolute(o.pairPath())))
            throw std::invalid_argument("--dmh-out conflicts with periodic pair CSV");
    }
    if (!o.moving()) {
        inputs.push_back(o.surfacePath);
        inputs.push_back(o.samplePoints);
        std::vector<std::filesystem::path> outputs{o.medialPoints,o.dmhOut};
        if (o.full) outputs.emplace_back(o.out+".vtu");
        if (o.dat) outputs.emplace_back(o.out+".dat");
        if (o.iso) outputs.emplace_back(o.out+"_iso.stl");
        if (o.slice) outputs.emplace_back(o.out+"_slice.vtu");
        if (o.parts && o.blocks.empty()) {
            for (int z=0;z<mesh::kZoneCount;++z)
                outputs.emplace_back(o.out+"_"+std::string(mesh::zoneName(mesh::Zone(z)))+".vtu");
            for (int b=0;b<mesh::kDomainBoundaryCount;++b)
                outputs.emplace_back(o.out+"_"+std::string(mesh::domainBoundaryName(mesh::DomainBoundary(b)))+".vtu");
        } else if (o.parts) {
            outputs.emplace_back(o.out+"_background.vtu");
            outputs.emplace_back(o.out+"_near_wall.vtu");
        }
        if (o.donors) outputs.emplace_back(o.out+"_donors.csv");
        if (o.cutFaces) outputs.emplace_back(o.out+"_cut_faces.csv");
        if (o.surfaceFrames) outputs.emplace_back(o.out+"_surface.vtp");
        if (!o.samplePoints.empty()) outputs.emplace_back(o.out+"_samples.vtp");
        if (o.periodic!=octree::PeriodicAxes::None) outputs.push_back(o.pairPath());
        mesh_io::checkOutputs(inputs,outputs);
    }
    return o;
}

__global__ void sampleTargets(feature::SizeFieldView field, octree::OcTreeDeviceView tree,
                              overset::MotionView overlap, unsigned n, double* target) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    double p[3]{};
    if (overlap.active && i >= overlap.backgroundCount) {
        const auto cell = overlap.nearCells[i-overlap.backgroundCount];
        for (int j=0; j<cell.count; ++j) {
            const auto q = cell[j];
            p[0] += q.x/cell.count;
            p[1] += q.y/cell.count;
            p[2] += q.z/cell.count;
        }
    } else {
        const auto j = overlap.active ? overlap.active[i] : i;
        const auto box = octree::cellBox(tree.grid,tree.codes[j],tree.levels[j]);
        for (int a=0; a<3; ++a) p[a] = (box.lo[a]+box.hi[a])*0.5;
    }
    target[i] = field.at(p);
}

struct DeviceBasis {
    gpu::DeviceArray<mesh::Vec3d> values,points;
    gpu::DeviceArray<unsigned> columns;
};

__global__ void composeWall(motion_io::BasisView basis,const double* weights,mesh::Vec3d* points) {
    const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<basis.points) points[i]=basis.at(i,weights);
}

int runMotion(const Options& o, const octree::Domain& domain, mesh::Vec3d root,
              std::vector<mesh::Geometry> walls, std::vector<overset::Block> blocks = {},
              const mesh::Attributes& tags = {}) {
    namespace fs = std::filesystem;
    std::ifstream input;
    if (!o.motion.empty()) {
        input.open(o.motion);
        if (!input) throw std::invalid_argument("cannot open motion file " + o.motion);
    }
    std::vector<double> times;
    const auto bodies = blocks.empty() ? walls.size() : blocks.size();
    const auto stride = o.independent ? bodies : 1;
    std::vector<octree::Pose3D> poses;
    std::vector<std::vector<octree::Pose3D>> tracks(stride);
    std::string line;
    unsigned lineNo = 0;
    while (input.is_open() && std::getline(input, line)) {
        ++lineNo;
        std::istringstream fields(line.substr(0,line.find('#')));
        if ((fields >> std::ws).eof()) continue;
        double t;
        std::string extra;
        const auto error = "invalid time or pose columns at motion line "+std::to_string(lineNo);
        if (!(fields >> t) || !std::isfinite(t) || (!times.empty() && t <= times.back()))
            throw std::invalid_argument(error);
        for (std::size_t i=0; i<stride; ++i) {
            auto p = o.pivot, a = o.axis;
            mesh::Vec3d v;
            double deg;
            if (o.independent && !(fields >> p.x >> p.y >> p.z >> a.x >> a.y >> a.z))
                throw std::invalid_argument(error);
            if (!(fields >> deg >> v.x >> v.y >> v.z)) throw std::invalid_argument(error);
            poses.push_back({p,a,deg*(std::numbers::pi/180),v});
            tracks[i].push_back(poses.back());
        }
        if (fields >> extra) throw std::invalid_argument(error);
        times.push_back(t);
    }
    if (input.bad()) throw std::runtime_error("error reading motion file");
    auto mark = Clock::now();
    std::optional<motion_io::VertexSequence> sequence;
    std::vector<const mesh::Geometry*> reference;
    if (!o.deform.empty()) {
        for (std::size_t i=0;i<bodies;++i)
            reference.push_back(blocks.empty() ? &walls[i] : &blocks[i].wall.geometry);
        sequence.emplace(o.deform,reference,o.quadSplit);
        if (o.motion.empty()) {
            times=sequence->times();
            poses.resize(times.size());
            tracks.front()=poses;
        } else if (sequence->times()!=times) {
            throw std::invalid_argument("deformation and rigid times must match");
        }
    }
    if (times.empty()) throw std::invalid_argument("empty motion sequence");
    const fs::path dir(o.out);
    const auto status = fs::symlink_status(dir);
    if (fs::exists(status) && (!fs::is_directory(status) || !fs::is_empty(dir))) {
        throw std::invalid_argument("motion --out must be a new or empty directory");
    }
    octree::Domain envelope{domain.max,domain.min};
    auto include = [&](const mesh::Geometry& g, const std::vector<octree::Pose3D>& path) {
        const auto [a,b] = octree::motionEnvelope(g,path);
        auto& lo = envelope.min;
        auto& hi = envelope.max;
        lo = {std::min(lo.x,a.x),std::min(lo.y,a.y),std::min(lo.z,a.z)};
        hi = {std::max(hi.x,b.x),std::max(hi.y,b.y),std::max(hi.z,b.z)};
    };
    for (std::size_t i=0; i<bodies; ++i) {
        const auto& track=tracks[o.independent ? i : 0];
        if (sequence) {
            for (std::size_t f=0;f<times.size();++f) {
                mesh::Geometry shape;
                shape.positions=sequence->read(f,i,*reference[i]);
                include(shape,{track[f]});
            }
        } else include(blocks.empty() ? walls[i] : blocks[i].wall.geometry,track);
        if (!blocks.empty()) include(blocks[i].top.geometry,track);
    }
    octree::MotionGrid3D grid{domain,root,*o.seed,static_cast<octree::Level>(o.level),envelope,o.cutLayers};
    grid.periodic=o.periodic;
    grid.trackLeafMap=o.leafMap && o.adaptive && o.exportEvery==1;
    if (o.featureSizing) grid.sizing = o.sizing;
    std::vector<DeviceBasis> modes;
    gpu::DeviceArray<double> weights;
    if (sequence) {
        const auto basis=sequence->takeBasis();
        modes.resize(basis.size());
        for (std::size_t i=0;i<modes.size();++i) {
            modes[i].values.upload(basis[i].values);
            modes[i].columns.upload(basis[i].columns);
            if (!basis[i].columns.empty()) modes[i].points.resizeDiscard(reference[i]->positions.size());
        }
    }
    std::unique_ptr<octree::IbmMotion3D> ibm;
    std::unique_ptr<overset::Motion3D> overlap;
    motion_io::Sampling3D sampling;
    if (o.feedback()) sampling.setup(o.samplePoints,o.bands,o.leafBudget);
    std::vector<mesh::Vec3d> rest;
    if (o.surfaceFrames) for (const auto& wall:walls)
        rest.insert(rest.end(),wall.positions.begin(),wall.positions.end());
    if (blocks.empty()) ibm = std::make_unique<octree::IbmMotion3D>(grid,walls,o.adaptive);
    else overlap = std::make_unique<overset::Motion3D>(grid,std::move(blocks),o.adaptive);
    row(o.adaptive ? "adaptive setup" : "fixed setup", lap(mark));
    fs::create_directories(dir);
    if (!o.dmhOut.empty()) fs::create_directory(o.dmhOut);
    motion_io::Collection pvd(dir/"motion.pvd");
    std::optional<motion_io::Collection> surfaces,probes;
    if (o.surfaceFrames) surfaces.emplace(dir/"surface.pvd");
    if (!o.samplePoints.empty()) probes.emplace(dir/"samples.pvd");
    double updates = 0, exports = 0, dmhTime = 0, reads = 0, diagnostics = 0;
    motion_io::TopologyOutput3D topology;
    motion_io::CutOutput3D contacts;
    double topologyTime=0,auditTime=0;
    std::string dmhFailure;
    std::size_t reused = 0, samples = 0, cells = 0;
    unsigned maxIterations=0;
    double maxResidual=0;
    gpu::DeviceArray<double> targets;
    std::vector<std::vector<mesh::Vec3d>> coords(sequence ? bodies : 0);
    std::vector<octree::VertexFrame3D> shapes(coords.size());
    const auto advance=[&](std::size_t i) {
        mark = Clock::now();
        const std::span<const octree::Pose3D> frame(poses.data()+i*stride,stride);
        if (!modes.empty()) {
            const auto c=sequence->weights(i);
            weights.upload(c.data(),c.size());
            for (std::size_t b=0;b<bodies;++b) {
                auto& m=modes[b];
                const auto& pose=frame[o.independent ? b : 0];
                if (m.columns.empty()) {
                    shapes[b]={{m.values.data(),m.values.size()},pose,octree::VertexMemory::Device};
                    continue;
                }
                const auto n=m.points.size();
                const motion_io::BasisView basis{m.values.data(),m.columns.data(),n,m.columns.size()};
                composeWall<<<(n+255)/256,256>>>(basis,weights.data(),m.points.data());
                gpu::check(cudaGetLastError(),"compose modal wall");
                shapes[b]={{m.points.data(),n},pose,octree::VertexMemory::Device};
            }
        } else if (sequence) {
            for (std::size_t b=0;b<bodies;++b) {
                coords[b]=sequence->read(i,b,*reference[b]);
                shapes[b]={std::span<const mesh::Vec3d>(coords[b]),frame[o.independent ? b : 0]};
            }
            reads+=lap(mark);
        }
        if (sampling.refine && o.adaptive)
            cells = (sequence ? ibm->updateVertices(shapes,sampling.requests)
                              : ibm->updateBodies(frame,sampling.requests)).count;
        else if (ibm) cells = (sequence ? ibm->updateVertices(shapes) : ibm->updateBodies(frame)).count;
        else {
            const auto view = sequence ? overlap->updateVertices(shapes,o.donors)
                                       : overlap->updateBodies(frame,o.donors);
            maxIterations=std::max(maxIterations,view.displacementIterations);
            maxResidual=std::max(maxResidual,view.displacementResidual);
            cells = view.backgroundCount+view.nearCount;
            reused += view.reusedSamples;
            samples += view.totalSamples;
        }
        gpu::check(cudaDeviceSynchronize(), "complete motion frame");
        updates += lap(mark);
        if (o.checkBackground) {
            mesh_io::checkBackground(ibm ? ibm->deviceView() : overlap->deviceView().tree,
                                     "frame_"+std::to_string(i));
            auditTime+=lap(mark);
        }
        if (i % o.exportEvery && i+1 != times.size()) return;
        const auto stem = "frame_" + std::to_string(i);
        const auto file = stem + ".vtu";
        overset::Background bg;
        std::vector<overset::Block> posed;
        if (o.featureSizing) {
            targets.resizeDiscard(cells);
            const auto view = overlap ? overlap->deviceView() : overset::MotionView{};
            sampleTargets<<<(cells+127)/128,128>>>(ibm ? ibm->sizeField() : overlap->sizeField(),
                ibm ? ibm->deviceView() : view.tree,view,cells,targets.data());
            gpu::check(cudaGetLastError(),"sample moving size field");
        }
        const auto hostTargets = targets.download();
        if (ibm && o.inlineVtu) octree::writeVtuInline((dir/file).string(),ibm->tree(),hostTargets);
        else if (ibm) octree::writeVtu((dir/file).string(),ibm->tree(),hostTargets);
        else {
            bg = overlap->downloadBackground();
            posed = overlap->downloadBlocks();
            overset::writeVtu(dir/file,bg,posed,false,hostTargets);
            if (o.donors) overset::writeConnections(dir/(stem+"_donors.csv"),overlap->downloadConnections());
        }
        pvd.add(times[i],file);
        exports += lap(mark);
        if (o.periodic!=octree::PeriodicAxes::None || o.leafMap) {
            const auto tree=ibm ? ibm->deviceView() : overlap->deviceView().tree;
            if (o.periodic!=octree::PeriodicAxes::None)
                topology.periodic(dir/(stem+"_periodic.csv"),tree,bg.leaves,!o.adaptive);
            if (o.leafMap) {
                if (grid.trackLeafMap) {
                    const auto map=ibm ? ibm->leafMap() : overlap->leafMap();
                    topology.transition(dir/(stem+"_map.csv"),i,tree,bg.leaves,false,&map);
                } else topology.transition(dir/(stem+"_map.csv"),i,tree,bg.leaves,!o.adaptive);
            }
            topologyTime+=lap(mark);
        }
        if (o.feedback() || surfaces || o.cutFaces) {
            const auto wall=ibm->surfaceView(o.needNormals());
            if (o.cutFaces) contacts.save(dir/(stem+"_cut_faces.csv"),ibm->deviceView(),wall,tags);
            if (o.feedback()) {
                if (!sampling.refine || !o.adaptive)
                    sampling.requests.assess(ibm->deviceView(),grid.level,wall);
                sampling.report(stem);
            }
            if (surfaces) {
                const auto name=stem+"_surface.vtp";
                surface::writeSurfaceVtp(dir/name,wall,rest,{},tags);
                surfaces->add(times[i],name);
            }
            if (probes) {
                const auto name=stem+"_samples.vtp";
                sampling.save(dir/name,wall,tags);
                probes->add(times[i],name);
            }
            diagnostics+=lap(mark);
        }
#ifdef ARBORMESH_FOUNDATION_EXPORT
        if (!o.dmhOut.empty() && dmhFailure.empty()) {
            const auto path = fs::path(o.dmhOut)/stem;
            try {
                if (ibm) ibmWriter()(path,ibm->tree(),{},true,false);
                else oversetWriter()(path,overlap->tree(),bg,posed,true,o.repairOverlap,nullptr,false);
            } catch (const std::exception& e) {
                // Finish the independent VTU series, then report a failed command.
                dmhFailure = "DMH stopped at "+stem+"; VTU series completed. "+e.what();
            }
            dmhTime += lap(mark);
        }
#endif
    };
    for (std::size_t i=0;i<times.size();++i) {
        try {
            advance(i);
        } catch (const std::exception& e) {
            std::ostringstream detail;
            detail<<"motion frame "<<i<<" at time "<<std::setprecision(17)<<times[i]<<", "<<e.what();
            throw std::runtime_error(detail.str());
        }
    }
    pvd.close();
    if (surfaces) surfaces->close();
    if (probes) probes->close();
    if (!modes.empty())
        std::cout<<"  modal input: "<<weights.size()<<" coefficients, "<<weights.size()*sizeof(double)
                 <<" bytes per frame after initial upload\n";
    else if (sequence) row("vertex file reads",reads);
    if (sequence && overlap)
        std::printf("  volume displacement: max iterations %u, max relative residual %.4e\n",
                    maxIterations,maxResidual);
    row(o.adaptive ? "adaptive GPU updates" : "fixed GPU updates",updates,
        std::to_string(times.size())+" frames, "+std::to_string(cells)+" cells in last frame");
    if (samples) std::cout << "  reused donor samples: " << reused << " / " << samples << '\n';
    row("motion VTU and diagnostics", exports);
    if (o.checkBackground) row("background audit",auditTime);
    if (o.periodic!=octree::PeriodicAxes::None || o.leafMap)
        row("topology tables and CSV",topologyTime);
    if (o.feedback() || surfaces || o.cutFaces)
        row(o.cutFaces ? "coverage and surface diagnostics" : "coverage and VTP exports",diagnostics);
    if (!o.dmhOut.empty()) row("motion DMH exports", dmhTime);
    if (!dmhFailure.empty()) throw std::runtime_error(dmhFailure);
    return 0;
}

int runOverset(const Options& o, const octree::Domain& domain, const mesh::Vec3d& rootSize) {
    auto mark = Clock::now();
    const auto start = mark;
    std::vector<overset::Block> blocks;
    mesh::MeshIR walls;
    std::size_t nearCells = 0;
    for (const auto& paths : o.blocks) {
        auto& block = blocks.emplace_back();
        block.wall = mesh_io::readBoundary(paths.wall,o.quadSplit);
        block.top = mesh_io::readBoundary(paths.top,o.quadSplit);
        block.volume = overset::readVolume(paths.volume);
        nearCells += block.volume.types.size();
        if (o.moving() || (!o.featureSizing && !o.wallDistance)) continue;
        const auto& g = block.wall.geometry;
        const auto& normals = block.wall.attributes.corner_normals;
        auto& merged = walls.attributes.corner_normals;
        merged.insert(merged.end(), normals.begin(), normals.end());
        if (g.positions.size() > UINT32_MAX - walls.geometry.positions.size()) throw std::length_error("too many points");
        const unsigned offset = walls.geometry.positions.size();
        walls.geometry.positions.insert(walls.geometry.positions.end(), g.positions.begin(), g.positions.end());
        for (auto [a,b,c] : g.triangles) walls.geometry.triangles.push_back({offset+a,offset+b,offset+c});
    }
    row("Full OverSet input", lap(mark), std::to_string(blocks.size()) + " blocks, " +
        std::to_string(nearCells) + " near-wall cells");
    if (o.moving()) return runMotion(o,domain,rootSize,{},std::move(blocks));
    octree::OcTreeData tree;
    tree.buildOversetGrid(domain, rootSize, o.periodic);
    const auto& grid = tree.grid();
    if (unsigned(o.level) > grid.unitLevel) throw std::invalid_argument("level exceeds Morton depth");
    row("base grid", lap(mark));
    surface::SurfaceData wall;
    if (!walls.geometry.triangles.empty()) {
        const auto& normals = walls.attributes.corner_normals;
        if (normals.size() != 3 * walls.geometry.triangles.size()) walls.attributes.corner_normals.clear();
        wall.build(walls.geometry, normals);
        walls = {};
    }
    if (!wall.empty()) row("wall LBVH", lap(mark));
    std::optional<feature::SizeField> field;
    if (o.featureSizing) {
        const double bulk = grid.maxRootSize();
        field.emplace(wall, std::ldexp(bulk, octree::kBaseLevel - o.level), bulk, o.sizing);
    }
    if (field) row("feature size field", lap(mark));
    overset::Timings times;
    const overset::Refinement opt{unsigned(o.level), o.extra, o.cutLayers, o.seamExtra, o.dmh || !o.dmhOut.empty()};
    auto bg = overset::generate(tree, blocks, o.seeds, opt, field ? &*field : nullptr, o.regions, &times);
    row("refine, cut holes and compact", lap(mark), std::to_string(tree.leafCount()) + " leaves");
    row("  interface and volume LBVH", times.index);
    row("  adaptive and region refine", times.refinement);
    row("  balance and layers", times.balance);
    row("  adjacency and seed lookup", times.adjacency);
    row("  zone classification", times.zones, std::to_string(times.partitions) + " passes");
    row("  near-wall coverage", times.coverage, std::to_string(times.covered) + " extra holes");
    row("  background compaction", times.compact);
    if (o.checkBackground) {
        mesh_io::checkBackground(tree.deviceView(),"static");
        row("background audit",lap(mark));
    }
    const auto top = std::count_if(bg.topBlock.begin(), bg.topBlock.end(), [](auto id) { return id != 0; });
    std::cout << "  background: outer " << bg.mesh.cellCount()-top << ", top " << top
              << ", embedded " << bg.embedded << ", cut " << bg.cut << ", solid " << bg.solid
              << "\n  combined fluid cells: " << bg.mesh.cellCount()+nearCells << '\n';
    if (!o.medialPoints.empty()) exportMedialPoints(o.medialPoints, *field, o.sizing.layersPerGap);
    field.reset();
    if (o.wallDistance) {
        walldist::computeCornerWallDistance(wall, bg.mesh);
        for (auto& block : blocks) {
            std::vector<double> xyz;
            xyz.reserve(3*block.volume.points.size());
            for (const auto& p : block.volume.points) xyz.insert(xyz.end(), {p.x,p.y,p.z});
            block.volume.pointDistance = walldist::computeSignedDistance(wall, xyz);
        }
    }
#if defined(ARBORMESH_FOUNDATION_EXPORT)
    if (o.dmh || o.foundationVtu) {
        oversetWriter()(o.out, tree, bg, blocks, o.dmh, o.repairOverlap, &times, true);
        if (o.dmh) {
            row("  DMH face topology", times.topology, std::to_string(times.mixedFaces) + " mixed faces");
            row("  donor search and checks", times.donors, std::to_string(times.links) +
                " links, max receivers/donor " + std::to_string(times.peakReceivers));
            row("  DMH assembly and write", times.nativeWrite);
            if (times.repairedBlocks) {
                std::cout << "  repaired blocks: " << times.repairedBlocks
                          << ", final near-wall cells: " << times.nearCells
                          << ", final fluid cells: " << bg.mesh.cellCount()+times.nearCells << '\n';
            }
        }
        row("  Foundation VTU files", times.vtu);
    }
#endif
    if (o.periodic!=octree::PeriodicAxes::None) {
        auto begin=Clock::now();
        const auto count=motion_io::TopologyOutput3D{}.periodic(o.pairPath(),tree.deviceView(),bg.leaves);
        row("periodic pairs and CSV",lap(begin),std::to_string(count)+" patches");
    }
    if (o.full) overset::writeVtu(o.out + ".vtu", bg, blocks);
    if (o.donors) {
        auto begin = Clock::now();
        const auto links = overset::connectivity(tree,bg,blocks);
        row("native donor search",lap(begin),std::to_string(links.size())+" links");
        overset::writeConnections(o.out+"_donors.csv",links);
        row("donor CSV",lap(begin));
    }
    if (o.dat) overset::writeTecplot(o.out + ".dat", bg, blocks);
    if (o.parts) {
        overset::writeVtu(o.out + "_background.vtu", bg, {});
        overset::writeVtu(o.out + "_near_wall.vtu", {}, blocks);
    }
#ifdef ARBORMESH_FOUNDATION_EXPORT
    if (!o.dmhOut.empty()) {
        auto startDmh = Clock::now();
        oversetWriter()(o.dmhOut, tree, bg, blocks, true, o.repairOverlap, &times, false);
        row("optional DMH export", lap(startDmh));
    }
#endif
    row("diagnostics and export", lap(mark));
    row("Full OverSet total", std::chrono::duration<double>(mark-start).count());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") usage(argv[0], 0);
        if (argc>=2 && std::string(argv[1])=="--check-volume") {
            if (argc<3) usage(argv[0]);
            bool interfaces=false;
            double threshold=0;
            for (int i=3;i<argc;++i) {
                const std::string flag=argv[i];
                if (flag=="--check-interfaces") {interfaces=true; continue;}
                if (flag!="--min-scaled-jacobian" || i+1==argc) usage(argv[0]);
                std::size_t used=0;
                const std::string token=argv[++i];
                threshold=std::stod(token,&used);
                if (used!=token.size() || !(threshold>=0 && threshold<=1))
                    throw std::invalid_argument("min scaled Jacobian must be in [0,1]");
            }
            const auto volume=overset::readVolume(argv[2]);
            const auto q=overset::inspectVolume(volume,threshold);
            std::cout<<std::setprecision(17)<<"cells="<<q.cells<<" negative_volume="<<q.negativeVolume
                     <<" flipped="<<q.flipped<<" folded="<<q.folded<<" degenerate="<<q.degenerate
                     <<" unresolved="<<q.unresolved<<" sampled_high_order="<<q.sampledHighOrder
                     <<" below_threshold="<<q.belowThreshold<<"\nsigned_volume="<<q.signedVolume
                     <<" min_volume="<<q.minVolume<<" min_jacobian="<<q.minJacobian
                     <<" min_scaled_jacobian="<<q.minScaledJacobian<<" worst_scaled="<<q.worstScaled
                     <<" max_stretch="<<q.maxStretch<<'\n';
            if (!q.valid()) std::cout<<"first_bad="<<q.firstBad<<'\n';
            if (interfaces) {
                const auto f=overset::inspectVolumeFaces(volume);
                std::cout<<"conformal_pairs="<<f.conformal<<" hex8_fans="<<f.fans
                         <<" unpaired_faces="<<f.unpaired<<" invalid_interfaces="<<f.invalid<<'\n';
                if (f.invalid) {
                    std::cout<<"first_interface_cell="<<f.firstCell<<" first_interface_side="<<f.firstSide<<'\n';
                    return 1;
                }
            }
            return q.valid() ? 0 : 1;
        }
        if (argc>=2 && std::string(argv[1])=="--check-surface") {
            if (argc<3) usage(argv[0]);
            bool closed=false;
            auto split=mesh::QuadSplit::First;
            for (int i=3;i<argc;++i) {
                const std::string option=argv[i];
                if (option=="--require-closed") closed=true;
                else if (option=="--resolve-quad-diagonals") split=mesh::QuadSplit::ResolveConflicts;
                else usage(argv[0]);
            }
            return mesh_io::checkSurface(argv[2],closed,split);
        }
        const Options o = parse(argc, argv);
        if (o.periodic!=octree::PeriodicAxes::None && (o.dmh || o.foundationVtu || !o.dmhOut.empty()))
            std::cout<<"  Periodic partners are in the CSV. Foundation files retain separate domain patches.\n";
        const Clock::time_point start = Clock::now();
        Clock::time_point mark = start;
        const octree::Domain domain{
            {o.domain[0], o.domain[1], o.domain[2]},
            {o.domain[3], o.domain[4], o.domain[5]},
        };
        const mesh::Vec3d rootSize{o.root[0], o.root[1], o.root[2]};

        gpu::check(cudaFree(nullptr), "CUDA context");
        const double tContext = lap(mark);
        if (!o.blocks.empty()) return runOverset(o, domain, rootSize);

        mesh::MeshIR surfaceMesh = o.surfaceVtu
            ? mesh::readVtu(o.surfacePath,o.quadSplit) : mesh::readStl(o.surfacePath);
        const double tRead = lap(mark);
        if (o.moving()) {
            std::vector<mesh::Geometry> walls;
            walls.push_back(std::move(surfaceMesh.geometry));
            auto& tags=surfaceMesh.attributes;
            for (const auto& [path,vtu] : o.extraWalls) {
                auto extra=vtu ? mesh::readVtu(path,o.quadSplit) : mesh::readStl(path);
                if (o.surfaceFrames || o.cutFaces || !o.samplePoints.empty()) {
                    const auto& a=extra.attributes;
                    tags.region_ids.insert(tags.region_ids.end(),a.region_ids.begin(),a.region_ids.end());
                    tags.source_face_ids.insert(tags.source_face_ids.end(),a.source_face_ids.begin(),a.source_face_ids.end());
                }
                walls.push_back(std::move(extra.geometry));
            }
            return runMotion(o,domain,rootSize,std::move(walls),{},tags);
        }

        const surface::SurfaceData surfaceData(surfaceMesh);
        const double tLbvh = lap(mark);

        octree::OcTreeData tree(domain, rootSize, o.periodic);
        const double tBase = lap(mark);
        const std::size_t roots = tree.leafCount();

        const auto level = static_cast<octree::Level>(o.level);
        octree::RefineStats refine;
        octree::BalanceStats balance;
        std::optional<feature::SizeField> field;
        double tField = 0.0, tRefine = 0.0, tBalance = 0.0;
        if (o.featureSizing) {
            const auto& grid = tree.grid();
            if (level > grid.unitLevel) throw std::invalid_argument("max level exceeds Morton lattice depth");
            const double bulk = std::max({grid.rootSize[0], grid.rootSize[1], grid.rootSize[2]});
            field.emplace(surfaceData, std::ldexp(bulk, octree::kBaseLevel - o.level), bulk, o.sizing);
            tField = lap(mark);
            refine = tree.refineToSizeField(surfaceData, *field, level);
            tRefine = lap(mark);
        } else {
            refine = tree.refineToSurface(surfaceData, level);
            tRefine = lap(mark);
            balance = tree.balance();
            tBalance = lap(mark);
        }

        refine::RegionRefineStats regionStats;
        double tRegions = 0.0;
        if (!o.regions.empty()) {
            regionStats = refine::applyRefineRegions(tree, surfaceData, o.regions);
            // New region/balance children have new centers and corners.
            if (field && regionStats.regionSplits != 0) {
                tree.refineToSizeField(surfaceData, *field, level);
                regionStats.leafCount = tree.leafCount();
            }
            tRegions = lap(mark);
        }
        octree::BalanceStats cutLayerStats;
        double tCutLayers = 0.0;
        if (o.cutLayers != 0) {
            std::size_t previousCount;
            do {
                previousCount = tree.leafCount();
                const auto pass = tree.refineCutLayers(surfaceData, o.cutLayers);
                cutLayerStats.rounds += pass.rounds;
                cutLayerStats.splitCount += pass.splitCount;
                if (field && tree.leafCount() != previousCount) {
                    tree.refineToSizeField(surfaceData, *field, level);
                }
            } while (tree.leafCount() != previousCount);
            cutLayerStats.leafCount = tree.leafCount();
            tCutLayers = lap(mark);
        }
        double tRequests=0, tSurfaceOutput=0, tMedialPoints=0, tZones=0;
        octree::ZoneStats zones;
        {
            motion_io::Sampling3D sampling;
            surface::TriangleView3D wall{surfaceData.view(),surfaceData.sortedTriangleIds().data()};
            gpu::DeviceArray<mesh::Triangle> faces;
            surface::NormalCache3D normals;
            if (o.surfaceFrames || o.needNormals()) {
                faces.upload(surfaceMesh.geometry.triangles);
                wall.faces=faces.data();
                wall.vertexCount=surfaceMesh.geometry.positions.size();
                if (o.needNormals()) wall=normals.orient(wall);
            }
            if (o.feedback()) {
                sampling.setup(o.samplePoints,o.bands,o.leafBudget);
                if (!sampling.refine) sampling.requests.assess(tree.deviceView(),level,wall);
                else if (field) sampling.requests.apply(tree,level,wall,o.cutLayers,*field);
                else sampling.requests.apply(tree,level,wall,o.cutLayers);
                sampling.report("static");
            }
            if (o.feedback() || o.surfaceFrames) tRequests=lap(mark);
            if (o.checkBackground) {
                mesh_io::checkBackground(tree.deviceView(),"static");
                row("background audit",lap(mark));
            }
            if (!o.medialPoints.empty()) {
                exportMedialPoints(o.medialPoints, *field, o.sizing.layersPerGap);
                tMedialPoints = lap(mark);
            }
            field.reset();
            if (o.seed) {
                zones = tree.classifyZonesFromSeeds(o.seeds);
                tZones = lap(mark);
            }
            if (o.surfaceFrames || o.cutFaces || !o.samplePoints.empty()) {
                if (o.cutFaces) motion_io::CutOutput3D{}.save(o.out+"_cut_faces.csv",tree.deviceView(),
                                                             wall,surfaceMesh.attributes);
                if (o.surfaceFrames)
                    surface::writeSurfaceVtp(o.out+"_surface.vtp",wall,surfaceMesh.geometry.positions,
                                             {},surfaceMesh.attributes);
                if (!o.samplePoints.empty()) sampling.save(o.out+"_samples.vtp",wall,surfaceMesh.attributes);
                tSurfaceOutput=lap(mark);
            }
        }

        double tDmh = 0.0;
#if defined(ARBORMESH_FOUNDATION_EXPORT)
        if (o.dmh || o.foundationVtu) {
            ibmWriter()(o.out, tree, surfaceMesh.geometry, o.dmh, true);
            tDmh = lap(mark);
        }
#endif
        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        gpu::check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");

        if (o.periodic!=octree::PeriodicAxes::None) {
            const auto count=motion_io::TopologyOutput3D{}.periodic(o.pairPath(),tree.deviceView());
            row("periodic pairs and CSV",lap(mark),std::to_string(count)+" patches");
        }
        octree::VtuWriteStats full;
        double tFull = 0.0;
        if (o.full) {
            full = o.inlineVtu ? octree::writeVtuInline(o.out+".vtu",tree) : octree::writeVtu(o.out+".vtu",tree);
            tFull = lap(mark);
        }
        octree::VtuWriteStats slice;
        double tSlice = 0.0;
        if (o.slice) {
            slice = octree::writeVtuSlice(o.out + "_slice.vtu", tree, o.slice->first, o.slice->second);
            tSlice = lap(mark);
        }
        std::vector<std::string> partFiles;
        double tVolume = 0.0;
        double tWall = 0.0;
        double tParts = 0.0;
        double tDat = 0.0;
        double tIso = 0.0;
        walldist::WallDistanceStats wallStats;
        std::uint64_t datBytes = 0;
        iso::IsoSurfaceStats isoStats;
        if (o.parts || o.wallDistance || o.dat) {
            mesh::VolumeMesh volume = octree::toVolumeMesh(tree);
            tVolume = lap(mark);
            if (o.wallDistance) {
                wallStats = walldist::computeCornerWallDistance(surfaceData, volume);
                tWall = lap(mark);
            }
            if (o.parts) {
                partFiles = volume.writeParts(o.out);
                tParts = lap(mark);
            }
            if (o.dat) {
                datBytes = mesh::writeTecplotDat(o.out + ".dat", mesh::toTecplotZone(volume));
                tDat = lap(mark);
            }
            if (o.iso) {
                const mesh::MeshIR isoMesh = iso::extractIsoSurface(volume, *o.iso, &isoStats);
                if (!isoMesh.geometry.triangles.empty()) {
                    mesh::writeBinaryStl(o.out + "_iso.stl", isoMesh);
                }
                tIso = lap(mark);
            }
        }
#ifdef ARBORMESH_FOUNDATION_EXPORT
        if (!o.dmhOut.empty()) {
            ibmWriter()(o.dmhOut, tree, {}, true, false);
            tDmh = lap(mark);
            row("optional DMH export", tDmh);
        }
#endif
        const double tTotal = std::chrono::duration<double>(mark - start).count();

        const surface::BoxD& b = surfaceData.bounds();
        std::printf("input:  %s\n", o.surfacePath.c_str());
        std::printf("        %zu triangles, bounds [%g, %g, %g] - [%g, %g, %g]\n",
                    surfaceData.triangleCount(), b.lo[0], b.lo[1], b.lo[2],
                    b.hi[0], b.hi[1], b.hi[2]);
        const octree::GridGeometry& g = tree.grid();
        std::printf("domain: [%g, %g, %g] - [%g, %g, %g], target level %d (base grid = level 1)\n",
                    domain.min.x, domain.min.y, domain.min.z,
                    domain.max.x, domain.max.y, domain.max.z, o.level);
        std::printf("base:   requested %g x %g x %g -> %u x %u x %u cells of %.9g x %.9g x %.9g\n",
                    rootSize.x, rootSize.y, rootSize.z, g.rootCount[0], g.rootCount[1], g.rootCount[2],
                    g.rootSize[0], g.rootSize[1], g.rootSize[2]);
        for (const auto& seed:o.seeds)
            std::printf("seed:   (%g, %g, %g)\n",seed.x,seed.y,seed.z);
        std::printf("\nstage timings (wall clock, GPU synchronized after each stage)\n");
        row("CUDA context init", tContext);
        row(o.surfaceVtu ? "read surface VTU" : "read STL", tRead);
        row("build LBVH (GPU)", tLbvh, std::to_string(surfaceData.nodeCount()) + " nodes");
        row("base grid (GPU)", tBase, std::to_string(roots) + " roots");
        if (o.featureSizing) row("feature size field (GPU)", tField);
        row(o.featureSizing ? "field refine + balance (GPU)" : "surface refine (GPU)", tRefine,
            std::to_string(refine.iterations) + " iterations, " +
            std::to_string(refine.leafCount) + " leaves, " +
            std::to_string(refine.surfaceLeafCount) + " surface leaves");
        if (!o.featureSizing) row("2:1 balance (GPU)", tBalance,
            std::to_string(balance.rounds) + " rounds, " +
            std::to_string(balance.splitCount) + " splits, " +
            std::to_string(balance.leafCount) + " leaves");
        if (!o.regions.empty()) {
            row("refinement regions (GPU)", tRegions,
                std::to_string(o.regions.size()) + " regions, " +
                std::to_string(regionStats.iterations) + " iterations, " +
                std::to_string(regionStats.regionSplits) + " splits; balance " +
                std::to_string(regionStats.balanceRounds) + " rounds, " +
                std::to_string(regionStats.balanceSplits) + " splits; " +
                std::to_string(regionStats.leafCount) + " leaves");
        }
        if (o.cutLayers != 0) {
            row("CUT level layers (GPU)", tCutLayers,
                std::to_string(o.cutLayers) + " layers, " +
                std::to_string(cutLayerStats.splitCount) + " layer/balance splits, " +
                std::to_string(cutLayerStats.leafCount) + " leaves");
        }
        if (o.feedback() || o.surfaceFrames) row("indexed wall and refinement",tRequests);
        if (!o.medialPoints.empty()) row("write medial points VTP", tMedialPoints, o.medialPoints);
        if (o.seed) {
            row("zone classification (GPU)", tZones,
                "fluid " + std::to_string(zones.fluidCount) + ", cut " +
                std::to_string(zones.cutCount) + ", geom " + std::to_string(zones.geomCount) +
                ", " + std::to_string(zones.componentCount) + " non-cut components");
        }
        if (o.surfaceFrames || o.cutFaces || !o.samplePoints.empty())
            row(o.cutFaces ? "surface diagnostics" : "surface and sample VTP",tSurfaceOutput);
        if (o.full) {
            row("write full VTU", tFull,
                std::to_string(full.cellCount) + " cells, " + std::to_string(full.pointCount) +
                " points, " + std::to_string(full.fileBytes) + " bytes");
            row("  - merge corners (GPU)", full.gpuSeconds);
            row("  - device -> host copy", full.downloadSeconds);
            row("  - serialize to file", full.writeSeconds);
            row("  - fsync to disk", full.syncSeconds);
        }
        if (o.slice) {
            row("write slice VTU", tSlice, std::to_string(slice.cellCount) + " cells");
        }
        if (o.parts || o.wallDistance || o.dat) {
            row("build volume mesh", tVolume);
        }
        if (o.wallDistance) {
            row("corner wall distance (GPU)", tWall,
                std::to_string(wallStats.pointCount) + " points, kernel " +
                std::to_string(wallStats.seconds) + " s, " + std::to_string(wallStats.negativeCount) +
                " negative, range [" + std::to_string(wallStats.minDistance) + ", " +
                std::to_string(wallStats.maxDistance) + "]");
        }
        if (o.parts) {
            row("write zone/boundary parts", tParts, std::to_string(partFiles.size()) + " files");
        }
        if (o.dat) {
            row("write Tecplot DAT", tDat, std::to_string(datBytes) + " bytes");
        }
        if (o.iso) {
            row("iso-surface (GPU)", tIso,
                std::to_string(isoStats.triangleCount) + " triangles, " +
                std::to_string(isoStats.hangingPointCount) + " hanging points");
        }
        if (o.dmh || o.foundationVtu) row(
            o.dmh ? "Foundation ASCII VTU + DMH" : "Foundation ASCII VTU", tDmh, o.out);
        row("TOTAL", tTotal);
        row("  octree only (LBVH..zones)", tLbvh + tBase + tField + tRefine + tBalance +
            tRegions + tCutLayers + tRequests + tZones);
        std::printf("\nGPU memory in use after balance: %.0f MiB of %.0f MiB (whole device)\n",
                    (totalBytes - freeBytes) / 1048576.0, totalBytes / 1048576.0);
        for (const std::string& path : partFiles) {
            std::printf("wrote %s\n", path.c_str());
        }
    } catch (const std::exception& error) {
        std::cerr << argv[0] << " failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
