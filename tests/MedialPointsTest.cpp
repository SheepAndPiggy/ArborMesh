#include "MedialPointsWriter.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

int main() {
    try {
        medial::Point point{{1.25, -2.5, 0}, 0.4, 0.5, 0.125, 0.2, 77,
                             medial::ContactClass::SharpFeature};
        medial::writePointsVtp("medial_points_test.vtp", {point});
        std::ifstream input("medial_points_test.vtp");
        const std::string text((std::istreambuf_iterator<char>(input)), {});
        for (const auto* value : {"NumberOfPoints=\"1\"", "NumberOfVerts=\"1\"",
                                  "Name=\"feature_size\"", "Name=\"target_size\"",
                                  "Name=\"classification\"", "1.25 -2.5 0"}) {
            if (text.find(value) == std::string::npos) throw std::runtime_error("missing VTP content");
        }
        medial::writePointsVtp("medial_points_empty_test.vtp", {});
        bool rejected = false;
        point.targetSize = std::numeric_limits<double>::quiet_NaN();
        try { medial::writePointsVtp("medial_points_invalid_test.vtp", {point}); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected || std::filesystem::exists("medial_points_invalid_test.vtp")) {
            throw std::runtime_error("invalid record was written");
        }
        rejected = false;
        try { medial::writePointsVtp("missing_medial_directory/points.vtp", {}); }
        catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) throw std::runtime_error("missing output directory accepted");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
