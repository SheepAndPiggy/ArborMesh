#include "Motion2D.hpp"
#include "OutputPaths.hpp"
#include "RootSpacing.hpp"
#include "SurfaceQueries2D.cuh"
#include "MedialPointsWriter.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>

namespace {
__global__ void sampleSizes(mesh2d::SizeFieldView field, const mesh2d::Vec2* points,
                            std::size_t count, double* values) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] = mesh2d::fieldAt(field, points[i]);
}
struct Options {
    std::string geometry, output, medialOutput, sizeOutput, medialPoints;
    std::vector<std::string> blocks;
    std::string motion;
    bool adaptiveMotion = false;
    bool checkBackground = false;
    bool cutFaces = false;
    std::string edgeRegions;
    unsigned exportEvery = 0;
    std::optional<mesh2d::Vec2> pivot;
    quadtree::Domain domain;
    quadtree::PeriodicAxes periodic=quadtree::PeriodicAxes::None;
    mesh2d::Vec2 root;
    std::vector<mesh2d::Vec2> seeds;
    quadtree::Level level = 1;
    mesh2d::SizeFieldOptions field;
    std::vector<quadtree::RefineRegion> regions;
    unsigned cutLayers = 0;
    bool feature = false, distance = false, tecplot = false;
};
void usage() {
    std::cout << "arbormesh2d (--geometry outline.xy | --overset-block layers.xy ...) --domain xmin ymin xmax ymax\n"
                 "  (--root dx dy | --root-count nx ny) (--level L | --finest-edge h) --seed x y --out prefix\n"
                 "  Repeat --seed for separate static IBM fluid components.\n"
                 "  [--periodic x|y|xy]  pair translational edges in prefix_periodic.csv\n"
                 "  [--check-background]  audit complete background coverage, edges and balance\n"
                 "  [--cut-faces [--edge-regions ids.txt]]  IBM edge fragments in prefix_cut_faces.csv\n"
                 "  [--export-every N]  with --motion, export every N steps plus the first and last frames\n"
                 "  [--adaptive-motion]  locally refine/coarsen with --motion; reuse validated OverSet donors\n"
                 "  [--motion poses.txt --pivot x y]  rigid frames: time degrees dx dy; --out is a directory\n"
                 "  [--feature-size] [--gradation A] [--gap-layers N]\n"
                 "  [--circle-points N] [--sharp-angle degrees] [--wall-distance] [--tecplot]\n"
                 "  [--cut-layers N]  raise N face-neighbor layers to the CUT level\n"
                 "  [--medial-axis-csv path]  export sampled circle centers and contacts\n"
                 "  [--medial-points path.vtp]  export retained medial points and sizes (requires --feature-size)\n"
                 "  [--size-field-csv path]  export cell-center target sizes (requires --feature-size)\n"
                 "  [--region-box xmin ymin xmax ymax L surface|volume]\n"
                 "  [--region-circle x y radius L surface|volume]\n"
                 "OverSet: each block file lists wall, optional layers and Top as matching rings.\n"
                 "Writes prefix_links.csv for OverSet interpolation.\n"
                 "Geometry has x y pairs, one closed ring per blank-line-separated block.\n"
                 "Writes prefix.vtu and, with --tecplot, prefix.dat.\n";
}
Options parse(int argc, char** argv) {
    Options o;
    bool domain = false, root = false, level = false;
    std::optional<double> finest;
    unsigned roots[2]{};
    int index = 1;
    auto token = [&]() -> std::string {
        if (index >= argc) throw std::invalid_argument("Missing option value");
        return argv[index++];
    };
    auto number = [&]() {
        const auto text = token();
        std::size_t used;
        const double value = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid number: " + text);
        return value;
    };
    auto point = [&]() {
        const double x = number(), y = number();
        return mesh2d::Vec2{x, y};
    };
    auto depth = [&]() {
        const auto text = token();
        std::size_t used;
        const int value = std::stoi(text, &used);
        if (used != text.size() || value < 1 || value > 32) throw std::invalid_argument("Level must be an integer in [1,32]");
        return static_cast<quadtree::Level>(value);
    };
    auto mode = [&]() {
        const auto value = token();
        if (value != "surface" && value != "volume") throw std::invalid_argument("Region mode must be surface or volume");
        return value == "surface";
    };
    while (index < argc) {
        const auto option = token();
        if (option == "--geometry") o.geometry = token();
        else if (option == "--check-background") o.checkBackground=true;
        else if (option == "--cut-faces") o.cutFaces=true;
        else if (option == "--edge-regions") {
            if (!o.edgeRegions.empty()) throw std::invalid_argument("select one --edge-regions file");
            o.edgeRegions=token();
            if (o.edgeRegions.empty()) throw std::invalid_argument("empty --edge-regions file name");
        }
        else if (option == "--periodic") {
            const auto axes=token();
            if (axes.empty()) throw std::invalid_argument("Empty --periodic axes");
            for (char c:axes) {
                if ((c!='x' && c!='y') || (unsigned(o.periodic)&(1u<<(c-'x'))))
                    throw std::invalid_argument("--periodic expects distinct axes x, y");
                o.periodic=o.periodic|quadtree::PeriodicAxes(1u<<(c-'x'));
            }
        }
        else if (option == "--overset-block") o.blocks.push_back(token());
        else if (option == "--adaptive-motion") o.adaptiveMotion = true;
        else if (option == "--export-every") {
            const auto text=token();
            std::size_t used;
            const auto n=std::stoll(text,&used);
            if (used!=text.size() || n<1 || n>std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("--export-every needs a positive integer");
            o.exportEvery=static_cast<unsigned>(n);
        }
        else if (option == "--motion") {
            o.motion = token();
            if (o.motion.empty()) throw std::invalid_argument("Empty motion path");
        }
        else if (option == "--pivot") o.pivot = point();
        else if (option == "--out") o.output = token();
        else if (option == "--medial-axis-csv") o.medialOutput = token();
        else if (option == "--medial-points") o.medialPoints = token();
        else if (option == "--size-field-csv") o.sizeOutput = token();
        else if (option == "--domain") { o.domain.min = point(); o.domain.max = point(); domain = true; }
        else if (option == "--root") {
            if (roots[0]) throw std::invalid_argument("select --root or --root-count");
            o.root=point();
            root=true;
        }
        else if (option == "--root-count") {
            if (root) throw std::invalid_argument("select --root or --root-count");
            for (auto& n:roots) {
                const auto text=token();
                std::size_t used;
                const auto count=std::stoll(text,&used);
                if (used!=text.size() || count<=0 || count>UINT32_MAX)
                    throw std::invalid_argument("--root-count needs positive integers");
                n=unsigned(count);
            }
            root=true;
        }
        else if (option == "--seed") o.seeds.push_back(point());
        else if (option == "--level") { o.level = depth(); level = true; }
        else if (option == "--finest-edge") finest=number();
        else if (option == "--feature-size") o.feature = true;
        else if (option == "--wall-distance") o.distance = true;
        else if (option == "--tecplot") o.tecplot = true;
        else if (option == "--gradation") o.field.gradation = number();
        else if (option == "--gap-layers") o.field.layersPerGap = number();
        else if (option == "--circle-points") o.field.pointsPerCircle = number();
        else if (option == "--sharp-angle") o.field.sharpAngleDegrees = number();
        else if (option == "--cut-layers") {
            const auto text = token();
            std::size_t used;
            const long long value = std::stoll(text, &used);
            if (used != text.size() || value < 0 || value > std::numeric_limits<unsigned>::max()) {
                throw std::invalid_argument("cut-layers must be a nonnegative integer");
            }
            o.cutLayers = static_cast<unsigned>(value);
        }
        else if (option == "--region-box") {
            const auto lo = point(), hi = point();
            const auto l = depth();
            o.regions.push_back(quadtree::RefineRegion::box({lo, hi}, l, mode()));
        } else if (option == "--region-circle") {
            const auto center = point();
            const auto radius = number();
            const auto l = depth();
            o.regions.push_back(quadtree::RefineRegion::circle(center, radius, l, mode()));
        } else throw std::invalid_argument("Unknown option: " + option);
    }
    if (o.geometry.empty() == o.blocks.empty() || o.output.empty() || !domain || !root || o.seeds.empty()) {
        throw std::invalid_argument("Required: --geometry or --overset-block, --root or --root-count, --domain --seed --out");
    }
    if (level==bool(finest)) throw std::invalid_argument("select --level or --finest-edge");
    if (roots[0]) o.root={mesh::rootSpacing(o.domain.max.x-o.domain.min.x,roots[0]),
                          mesh::rootSpacing(o.domain.max.y-o.domain.min.y,roots[1])};
    if (finest) {
        const auto g=quadtree::QuadTreeData::describeGrid(o.domain,o.root,o.periodic);
        o.level=mesh::levelForEdge(std::max(g.rootSize.x,g.rootSize.y),*finest,g.unitLevel);
        std::cout<<"selected_level="<<unsigned(o.level)<<'\n';
    }
    if (o.seeds.size()>1 && (!o.motion.empty() || !o.blocks.empty()))
        throw std::invalid_argument("2D motion and OverSet require exactly one --seed");
    if (o.cutFaces && !o.blocks.empty()) throw std::invalid_argument("--cut-faces requires 2D IBM");
    if (!o.edgeRegions.empty() && !o.cutFaces)
        throw std::invalid_argument("--edge-regions requires --cut-faces");
    if (o.exportEvery && o.motion.empty()) throw std::invalid_argument("--export-every requires --motion");
    if (o.adaptiveMotion && o.motion.empty()) throw std::invalid_argument("--adaptive-motion requires --motion");
    if (o.pivot && o.motion.empty()) throw std::invalid_argument("--pivot requires --motion");
    if (!o.motion.empty() && (!o.regions.empty() || !o.medialOutput.empty() ||
                             !o.medialPoints.empty() || !o.sizeOutput.empty()))
        throw std::invalid_argument("Motion uses target_size in VTU, without static regions or diagnostic paths");
    if (!o.blocks.empty()) {
        if (!o.sizeOutput.empty() || !o.medialOutput.empty() || !o.medialPoints.empty())
            throw std::invalid_argument("2D OverSet does not export IBM diagnostic files");
    }
    if (o.motion.empty()) {
        std::vector<std::filesystem::path> inputs(o.blocks.begin(),o.blocks.end());
        inputs.push_back(o.geometry);
        inputs.push_back(o.edgeRegions);
        std::vector<std::filesystem::path> outputs{o.output+".vtu",o.medialOutput,o.sizeOutput,o.medialPoints};
        if (!o.blocks.empty()) outputs.emplace_back(o.output+"_links.csv");
        if (o.tecplot) outputs.emplace_back(o.output+".dat");
        if (o.cutFaces) {
            outputs.emplace_back(o.output+"_cut_faces.csv");
            if (std::filesystem::exists(std::filesystem::symlink_status(outputs.back())))
                throw std::invalid_argument("CUT edge CSV already exists");
        }
        if (o.periodic!=quadtree::PeriodicAxes::None) {
            outputs.emplace_back(o.output+"_periodic.csv");
            if (std::filesystem::exists(std::filesystem::symlink_status(outputs.back())))
                throw std::invalid_argument("Periodic edge CSV already exists");
        }
        mesh_io::checkOutputs(inputs,outputs);
    }
    if (!o.sizeOutput.empty() && !o.feature) {
        throw std::invalid_argument("--size-field-csv requires --feature-size");
    }
    if (!o.medialPoints.empty()) {
        if (!o.feature) throw std::invalid_argument("--medial-points requires --feature-size");
        const std::filesystem::path path(o.medialPoints);
        if (path.extension() != ".vtp") throw std::invalid_argument("--medial-points requires a .vtp path");
        if (!path.parent_path().empty() && !std::filesystem::is_directory(path.parent_path())) {
            throw std::invalid_argument("Medial points output parent does not exist");
        }
    }
    if (!(o.domain.max.x > o.domain.min.x && o.domain.max.y > o.domain.min.y && o.root.x > 0 && o.root.y > 0)) {
        throw std::invalid_argument("Domain extents and root sizes must be positive");
    }
    if (!(o.field.gradation > 1 && o.field.layersPerGap > 0 && o.field.pointsPerCircle > 0 &&
          o.field.sharpAngleDegrees >= 0 && o.field.sharpAngleDegrees <= 180)) {
        throw std::invalid_argument("Invalid feature-size parameters");
    }
    for (auto r : o.regions) if (r.level > o.level) throw std::invalid_argument("Region level exceeds --level cap");
    const auto parent = std::filesystem::path(o.output).parent_path();
    if (!parent.empty() && !std::filesystem::is_directory(parent)) {
        throw std::invalid_argument("Output parent does not exist: " + parent.string());
    }
    return o;
}
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    try {
        const auto options = parse(argc, argv);
        const auto start = std::chrono::steady_clock::now();
        std::unique_ptr<mesh2d::OversetInput> blocks;
        if (!options.blocks.empty()) blocks = std::make_unique<mesh2d::OversetInput>(options.blocks);
        const auto geometry = blocks ? blocks->wall : mesh2d::readGeometry(options.geometry);
        if (!options.motion.empty()) {
            const auto run = options.adaptiveMotion ? runMotion<mesh2d::AdaptiveMotion2D> : runMotion<mesh2d::FixedMotion2D>;
            run({options.domain,options.root,options.seeds.front(),options.level,{},options.cutLayers,options.periodic,
                 options.feature ? std::optional(options.field) : std::nullopt},
                      readMotion(options.motion,options.pivot.value_or(mesh2d::Vec2{})),
                      geometry,blocks.get(),options.output,options.distance,options.tecplot,options.exportEvery,
                      options.checkBackground,options.cutFaces,options.edgeRegions);
            return 0;
        }
        const auto readEnd = std::chrono::steady_clock::now();
        mesh2d::SurfaceData surface(geometry);
        mesh_io::CutOutput2D contacts;
        if (options.cutFaces) contacts.readRegions(options.edgeRegions,surface.hostSegments().size());
        quadtree::QuadTreeData tree(options.domain, options.root,options.periodic);
        const auto buildEnd = std::chrono::steady_clock::now();
        std::unique_ptr<mesh2d::SizeField> field;
        if (options.feature) {
            const double hMax = std::max(tree.grid().rootSize.x, tree.grid().rootSize.y);
            field = std::make_unique<mesh2d::SizeField>(
                surface, std::ldexp(hMax, 1 - options.level), hMax, options.field);
            tree.refineToSizeField(surface, *field, options.level);
        }
        if (blocks) {
            mesh2d::SurfaceData top(blocks->top);
            if (top.signedDistances({options.seeds.front()}).front() <= 0)
                throw std::invalid_argument("OverSet seed must lie outside every Top");
            tree.refineToSurface(top, options.level);
            if (!options.regions.empty()) tree.refineRegions(top, options.regions);
            tree.refineCutLayers(top, options.cutLayers);
            if (options.checkBackground) mesh_io::checkBackground(tree.deviceView(),"static");
            tree.classifyZones(options.seeds.front());
            auto result = mesh2d::assembleOverset(*blocks, tree);
            if (options.periodic!=quadtree::PeriodicAxes::None)
                result.mesh.writePeriodic(options.output+"_periodic.csv",options.periodic);
            if (options.distance) mesh2d::computeWallDistance(surface, result.mesh);
            result.mesh.writeVtu(options.output+".vtu");
            result.writeLinks(options.output+"_links.csv");
            if (options.tecplot) result.mesh.writeTecplot(options.output+".dat");
            std::cout << "2D OverSet: " << blocks->blocks.size() << " blocks, "
                      << result.mesh.quads.size() << " cells, " << result.links.size()
                      << " interpolation spans\n";
            return 0;
        }
        if (!options.feature) tree.refineToSurface(surface, options.level);
        if (!options.regions.empty()) tree.refineRegions(surface, options.regions);
        tree.refineCutLayers(surface, options.cutLayers);
        if (options.checkBackground) mesh_io::checkBackground(tree.deviceView(),"static");
        const auto stats = tree.classifyZonesFromSeeds(options.seeds);
        const auto refineEnd = std::chrono::steady_clock::now();
        auto mesh = mesh2d::makeMesh(tree);
        if (options.cutFaces) contacts.save(options.output,tree.deviceView(),surface.view());
        if (options.periodic!=quadtree::PeriodicAxes::None)
            mesh.writePeriodic(options.output+"_periodic.csv",options.periodic);
        const auto meshEnd = std::chrono::steady_clock::now();
        if (options.distance) mesh2d::computeWallDistance(surface, mesh);
        const auto distanceEnd = std::chrono::steady_clock::now();
        mesh.writeVtu(options.output + ".vtu");
        if (options.tecplot) mesh.writeTecplot(options.output + ".dat");
        if (!options.sizeOutput.empty()) {
            std::vector<mesh2d::Vec2> centers;
            centers.reserve(mesh.quads.size());
            for (const auto& quad : mesh.quads) {
                centers.push_back(mesh.points[quad[0]] * 0.5 + mesh.points[quad[2]] * 0.5);
            }
            gpu::DeviceArray<mesh2d::Vec2> deviceCenters;
            deviceCenters.upload(centers);
            gpu::DeviceArray<double> values(centers.size());
            sampleSizes<<<(centers.size() + 255) / 256, 256>>>(
                field->view(), deviceCenters.data(), centers.size(), values.data());
            gpu::check(cudaGetLastError(), "sample 2D cell-center sizes");
            const auto sizes = values.download();
            std::ofstream output(options.sizeOutput);
            if (!output) throw std::runtime_error("Cannot open size output: " + options.sizeOutput);
            output << std::setprecision(17) << "cell_id,center_x,center_y,target_size\n";
            for (std::size_t i = 0; i < centers.size(); ++i) {
                output << i << ',' << centers[i].x << ',' << centers[i].y << ',' << sizes[i] << '\n';
            }
            output.close();
            if (!output) throw std::runtime_error("Failed writing size output: " + options.sizeOutput);
        }
        std::vector<mesh2d::MedialSample> samples;
        if (!options.medialOutput.empty() || !options.medialPoints.empty()) {
            samples = mesh2d::computeMedialSamples(surface, options.field);
        }
        if (!options.medialOutput.empty()) {
            std::ofstream output(options.medialOutput);
            if (!output) throw std::runtime_error("Cannot open medial output: " + options.medialOutput);
            output << std::setprecision(17)
                   << "center_x,center_y,radius,anchor_x,anchor_y,contact_x,contact_y,chord,anchor_segment,contact_segment,side,classification,contact_angle_degrees,contributes_to_gap\n";
            for (const auto& sample : samples) {
                output << sample.center.x << ',' << sample.center.y << ',' << sample.radius << ','
                       << sample.anchor.x << ',' << sample.anchor.y << ','
                       << sample.contact.x << ',' << sample.contact.y << ',' << sample.chord << ','
                       << sample.anchorSegment << ',' << sample.contactSegment << ',' << sample.side << ','
                       << medial::contactClassName(sample.classification) << ',' << sample.contactAngleDegrees << ','
                       << (sample.classification != medial::ContactClass::SmoothLocal) << '\n';
            }
            output.close();
            if (!output) throw std::runtime_error("Failed writing medial output: " + options.medialOutput);
            std::cout << "medial samples " << samples.size() << '\n';
        }
        if (!options.medialPoints.empty()) {
            std::vector<medial::Point> points;
            std::vector<mesh2d::Vec2> centers;
            const auto view = field->view();
            for (const auto& sample : samples) {
                if (sample.classification == medial::ContactClass::SmoothLocal) continue;
                const double size = std::clamp(sample.chord / options.field.layersPerGap, view.hMin, view.hMax);
                points.push_back({{sample.center.x, sample.center.y, 0}, sample.radius, sample.chord,
                                  size, 0, sample.contactAngleDegrees, sample.classification});
                centers.push_back(sample.center);
            }
            if (!centers.empty()) {
                gpu::DeviceArray<mesh2d::Vec2> deviceCenters;
                deviceCenters.upload(centers);
                gpu::DeviceArray<double> sizes(centers.size());
                sampleSizes<<<(centers.size() + 255) / 256, 256>>>(view, deviceCenters.data(), centers.size(), sizes.data());
                gpu::check(cudaGetLastError(), "sample 2D medial point sizes");
                const auto values = sizes.download();
                for (std::size_t i = 0; i < points.size(); ++i) points[i].targetSize = values[i];
            }
            medial::writePointsVtp(options.medialPoints, points);
            std::cout << "retained medial points " << points.size() << '\n';
        }
        const auto end = std::chrono::steady_clock::now();
        auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::cout << "cells " << mesh.quads.size() << ", points " << mesh.points.size()
                  << ", fluid " << stats.fluidCount << ", cut " << stats.cutCount << ", geom " << stats.geomCount << '\n'
                  << "read " << seconds(start, readEnd) << " s, build " << seconds(readEnd, buildEnd)
                  << " s, refine/classify " << seconds(buildEnd, refineEnd) << " s, assemble " << seconds(refineEnd, meshEnd)
                  << " s, wall distance " << seconds(meshEnd, distanceEnd) << " s, write " << seconds(distanceEnd, end)
                  << " s, total " << seconds(start, end) << " s\n";
    } catch (const std::exception& error) {
        std::cerr << "arbormesh2d failed: " << error.what() << '\n';
        return 1;
    }
}
