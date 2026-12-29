#include "Geometry2D.hpp"
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mesh2d {
namespace {
bool equal(Vec2 a, Vec2 b) { return a.x == b.x && a.y == b.y; }
long double orient(Vec2 a, Vec2 b, Vec2 c) {
    return (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y)
         - (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x);
}
bool intersects(Segment a, Segment b) {
    if (!overlaps(bounds(a), bounds(b))) return false;
    const auto p = orient(a.a, a.b, b.a), q = orient(a.a, a.b, b.b);
    const auto r = orient(b.a, b.b, a.a), s = orient(b.a, b.b, a.b);
    return ((p <= 0 && q >= 0) || (q <= 0 && p >= 0)) &&
           ((r <= 0 && s >= 0) || (s <= 0 && r >= 0));
}
}
Geometry readGeometry(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open 2D geometry: " + path);
    Geometry result;
    std::vector<Vec2> loop;
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        const auto comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            if (comment != std::string::npos) continue;
            if (!loop.empty()) { result.loops.push_back(std::move(loop)); loop.clear(); }
            continue;
        }
        std::istringstream row(line);
        Vec2 point;
        std::string extra;
        if (!(row >> point.x >> point.y) || (row >> extra)) {
            throw std::invalid_argument("Expected x y at geometry line " + std::to_string(lineNumber));
        }
        loop.push_back(point);
    }
    if (!input.eof()) throw std::runtime_error("Failed reading 2D geometry: " + path);
    if (!loop.empty()) result.loops.push_back(std::move(loop));
    validateGeometry(result);
    return result;
}

std::vector<Segment> validateGeometry(const Geometry& geometry) {
    if (geometry.loops.empty()) throw std::invalid_argument("2D geometry needs a closed ring");
    std::vector<Segment> segments;
    std::vector<std::size_t> previous, next;
    for (const auto& input : geometry.loops) {
        std::size_t count = input.size();
        if (count > 1 && equal(input.front(), input.back())) --count;
        if (count < 3) throw std::invalid_argument("A ring needs at least three distinct vertices");
        const std::size_t start = segments.size();
        long double area = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const Vec2 a = input[i], b = input[(i + 1) % count];
            if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(length(b - a)) || equal(a, b)) {
                throw std::invalid_argument("Nonfinite or zero-length 2D edge");
            }
            segments.push_back({a, b, 0, 0, input[(i + count - 1) % count], input[(i + 2) % count]});
            previous.push_back(start + (i + count - 1) % count);
            next.push_back(start + (i + 1) % count);
            segments.back().previous = static_cast<int>(previous.back());
            segments.back().next = static_cast<int>(next.back());
            segments.back().ring = static_cast<int>(&input - geometry.loops.data());
            segments.back().inputId = static_cast<int>(start+i);
            area += orient(input[0], a, b);
        }
        if (area == 0) throw std::invalid_argument("Ring has zero area");
    }
    if (segments.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
        throw std::length_error("Too many 2D segments");
    }
    std::vector<std::size_t> order(segments.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return bounds(segments[a]).lo.x < bounds(segments[b]).lo.x;
    });
    for (std::size_t k = 0; k < order.size(); ++k) {
        const auto i = order[k];
        for (std::size_t l = k + 1; l < order.size(); ++l) {
            const auto j = order[l];
            if (bounds(segments[j]).lo.x > bounds(segments[i]).hi.x) break;
            if (!intersects(segments[i], segments[j])) continue;
            if (next[i] == j || previous[i] == j) {
                const auto first = next[i] == j ? i : j;
                const auto second = next[i] == j ? j : i;
                const auto a = segments[first], b = segments[second];
                if (orient(a.a, a.b, b.b) != 0 || dot(a.b - a.a, b.b - b.a) > 0) continue;
            }
            throw std::invalid_argument("2D rings intersect, touch, or overlap themselves");
        }
    }
    return segments;
}
} // namespace mesh2d
