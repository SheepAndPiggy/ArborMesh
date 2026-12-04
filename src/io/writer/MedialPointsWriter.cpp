#include "MedialPointsWriter.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace medial {
void writePointsVtp(const std::string& path, const std::vector<Point>& points) {
    for (const auto& p : points) {
        for (double x : p.center) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite medial point");
        if (!(p.radius > 0 && std::isfinite(p.radius) && p.chord > 0 && std::isfinite(p.chord) &&
              p.featureSize > 0 && std::isfinite(p.featureSize) && p.targetSize > 0 &&
              std::isfinite(p.targetSize) && p.contactAngleDegrees >= 0 &&
              p.contactAngleDegrees <= 180 && p.classification != ContactClass::SmoothLocal)) {
            throw std::invalid_argument("Invalid retained medial point attributes");
        }
    }
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open medial points output: " + path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17)
        << "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
        << "<PolyData><Piece NumberOfPoints=\"" << points.size() << "\" NumberOfVerts=\"" << points.size()
        << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
        << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (const auto& p : points) out << p.center[0] << ' ' << p.center[1] << ' ' << p.center[2] << '\n';
    out << "</DataArray></Points><Verts>\n<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
    for (std::size_t i = 0; i < points.size(); ++i) out << i << ' ';
    out << "</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
    for (std::size_t i = 0; i < points.size(); ++i) out << i + 1 << ' ';
    out << "</DataArray></Verts><PointData Scalars=\"feature_size\">\n";
    auto field = [&](const char* name, double Point::*member) {
        out << "<DataArray type=\"Float64\" Name=\"" << name << "\" format=\"ascii\">\n";
        for (const auto& p : points) out << p.*member << ' ';
        out << "</DataArray>\n";
    };
    field("radius", &Point::radius);
    field("chord", &Point::chord);
    field("feature_size", &Point::featureSize);
    field("target_size", &Point::targetSize);
    field("contact_angle_degrees", &Point::contactAngleDegrees);
    out << "<DataArray type=\"UInt8\" Name=\"classification\" format=\"ascii\">\n";
    for (const auto& p : points) out << static_cast<unsigned>(p.classification) << ' ';
    out << "</DataArray></PointData></Piece></PolyData></VTKFile>\n";
    out.close();
    if (!out) throw std::runtime_error("Failed writing medial points: " + path);
}
} // namespace medial
