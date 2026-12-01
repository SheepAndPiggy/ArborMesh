#include "Mesh2D.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <limits>

namespace {
struct Options {
    std::string geometry, output;
    quadtree::Domain domain;
    mesh2d::Vec2 root, seed;
    quadtree::Level level = 1;
    mesh2d::SizeFieldOptions field;
    std::vector<quadtree::RefineRegion> regions;
    unsigned cutLayers = 0;
    bool feature = false, distance = false, tecplot = false;
};
void usage() {
    std::cout << "quadtree_to_vtu --geometry outline.xy --domain xmin ymin xmax ymax\n"
                 "  --root dx dy --level L --seed x y --out prefix\n"
                 "  [--feature-size] [--gradation A] [--gap-layers N]\n"
                 "  [--circle-points N] [--sharp-angle degrees] [--wall-distance] [--tecplot]\n"
                 "  [--cut-layers N]  raise N face-neighbor layers to the CUT level\n"
                 "  [--region-box xmin ymin xmax ymax L surface|volume]\n"
                 "  [--region-circle x y radius L surface|volume]\n"
                 "Geometry has x y pairs, one closed ring per blank-line-separated block.\n"
                 "Writes prefix.vtu and, with --tecplot, prefix.dat.\n";
}
Options parse(int argc, char** argv) {
    Options o;
    bool domain = false, root = false, seed = false, level = false;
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
        else if (option == "--out") o.output = token();
        else if (option == "--domain") { o.domain.min = point(); o.domain.max = point(); domain = true; }
        else if (option == "--root") { o.root = point(); root = true; }
        else if (option == "--seed") { o.seed = point(); seed = true; }
        else if (option == "--level") { o.level = depth(); level = true; }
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
    if (o.geometry.empty() || o.output.empty() || !domain || !root || !seed || !level) {
        throw std::invalid_argument("Required options: --geometry --domain --root --level --seed --out");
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
        const auto geometry = mesh2d::readGeometry(options.geometry);
        const auto readEnd = std::chrono::steady_clock::now();
        mesh2d::SurfaceData surface(geometry);
        quadtree::QuadTreeData tree(options.domain, options.root);
        const auto buildEnd = std::chrono::steady_clock::now();
        if (options.feature) {
            const double hMax = std::max(tree.grid().rootSize.x, tree.grid().rootSize.y);
            mesh2d::SizeField field(surface, std::ldexp(hMax, 1 - options.level), hMax, options.field);
            tree.refineToSizeField(surface, field, options.level);
        } else tree.refineToSurface(surface, options.level);
        if (!options.regions.empty()) tree.refineRegions(surface, options.regions);
        tree.refineCutLayers(surface, options.cutLayers);
        const auto stats = tree.classifyZones(options.seed);
        const auto refineEnd = std::chrono::steady_clock::now();
        auto mesh = mesh2d::makeMesh(tree);
        const auto meshEnd = std::chrono::steady_clock::now();
        if (options.distance) mesh2d::computeWallDistance(surface, mesh);
        const auto distanceEnd = std::chrono::steady_clock::now();
        mesh.writeVtu(options.output + ".vtu");
        if (options.tecplot) mesh.writeTecplot(options.output + ".dat");
        const auto end = std::chrono::steady_clock::now();
        auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::cout << "cells " << mesh.quads.size() << ", points " << mesh.points.size()
                  << ", fluid " << stats.fluidCount << ", cut " << stats.cutCount << ", geom " << stats.geomCount << '\n'
                  << "read " << seconds(start, readEnd) << " s, build " << seconds(readEnd, buildEnd)
                  << " s, refine/classify " << seconds(buildEnd, refineEnd) << " s, assemble " << seconds(refineEnd, meshEnd)
                  << " s, wall distance " << seconds(meshEnd, distanceEnd) << " s, write " << seconds(distanceEnd, end)
                  << " s, total " << seconds(start, end) << " s\n";
    } catch (const std::exception& error) {
        std::cerr << "quadtree_to_vtu failed: " << error.what() << '\n';
        return 1;
    }
}
