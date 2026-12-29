#pragma once
#include "FixedMotion3D.hpp"
#include <cmath>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace motion_io {
struct PoseSequence3D {
    std::vector<double> times;
    std::vector<octree::Pose3D> poses;
    std::vector<std::vector<octree::Pose3D>> tracks;

    PoseSequence3D(const std::string& path,bool independent,std::size_t bodies,
                   mesh::Vec3d pivot,mesh::Vec3d axis):tracks(independent ? bodies : 1) {
        std::ifstream input;
        if (!path.empty()) {
            input.open(path);
            if (!input) throw std::invalid_argument("cannot open motion file " + path);
        }
        const auto stride = tracks.size();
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
                auto p = pivot, a = axis;
                mesh::Vec3d v;
                double deg;
                if (independent && !(fields >> p.x >> p.y >> p.z >> a.x >> a.y >> a.z))
                    throw std::invalid_argument(error);
                if (!(fields >> deg >> v.x >> v.y >> v.z)) throw std::invalid_argument(error);
                poses.push_back({p,a,deg*(std::numbers::pi/180),v});
                tracks[i].push_back(poses.back());
            }
            if (fields >> extra) throw std::invalid_argument(error);
            times.push_back(t);
        }
        if (input.bad()) throw std::runtime_error("error reading motion file");
    }
};
} // namespace motion_io
