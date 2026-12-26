#pragma once
#include "Overset.hpp"
#include "WallDistance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace overset::interface {
using Corners = std::array<std::uint32_t,4>;

constexpr int kTetCorners[4][3] = {
    {1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1},
};
// VTK midpoint of each oriented edge, then the quad center (if present).
constexpr int kHexExtra[6][5] = {
    {11, 10, 9, 8, 24}, {8, 17, 12, 16, 22}, {9, 18, 13, 17, 21},
    {10, 19, 14, 18, 23}, {11, 16, 15, 19, 20}, {12, 13, 14, 15, 25},
};
constexpr int kTetExtra[4][3] = {
    {5, 9, 8}, {7, 9, 6}, {4, 8, 7}, {6, 5, 4},
};

inline bool tetra(std::uint8_t type) {
    return type == 10 || type == 24;
}

// Adjacent VTU pieces may duplicate interface points. Identify coincident
// nodes exactly within this block, without welding across the OverSet gap.
inline std::vector<std::uint32_t> pointIds(const Volume& volume) {
    std::vector<std::uint32_t> order(volume.points.size()), ids(order.size());
    std::iota(order.begin(), order.end(), 0u);
    auto xyz = [&](std::uint32_t i) {
        const auto& p = volume.points[i];
        return std::tie(p.x, p.y, p.z);
    };
    std::sort(order.begin(), order.end(), [&](auto i, auto j) { return xyz(i) < xyz(j); });
    for (std::size_t i = 0; i < order.size(); ++i) {
        ids[order[i]] = i && xyz(order[i - 1]) == xyz(order[i]) ? ids[order[i - 1]] : order[i];
    }
    return ids;
}

inline Corners corners(const Volume& v, const std::vector<std::uint32_t>& ids, Face f) {
    const auto* nodes = v.connectivity.data() + v.offsets[f.cell];
    constexpr unsigned hex[][4] = {{0,3,2,1},{0,1,5,4},{1,2,6,5},{2,3,7,6},{3,0,4,7},{4,5,6,7}};
    Corners result{};
    if (tetra(v.types[f.cell])) {
        for (int k = 0; k < 3; ++k) result[k] = ids[nodes[kTetCorners[f.side][k]]];
        result[3] = std::numeric_limits<std::uint32_t>::max();
    } else {
        for (int k = 0; k < 4; ++k) {
            result[k] = ids[nodes[hex[f.side][k]]];
        }
    }
    return result;
}

inline int orientation(const Volume& v, const std::vector<std::uint32_t>& ids,
               Face a, Face b) {
    const auto left = corners(v, ids, a);
    const auto right = corners(v, ids, b);
    const int n = tetra(v.types[a.cell]) ? 3 : 4;
    const int start = std::find(right.begin(), right.end(), left[0]) - right.begin();
    int fixed = -1;
    auto extra = [&](Face f, int k) {
        const int slot = n == 3 ? kTetExtra[f.side][k] : kHexExtra[f.side][k];
        return ids[v.connectivity[v.offsets[f.cell] + slot]];
    };
    const bool leftQuadratic = v.types[a.cell] >= 24;
    const bool rightQuadratic = v.types[b.cell] >= 24;
    auto checkExtra = [&](int i, int j) {
        if (leftQuadratic && rightQuadratic) {
            if (extra(a, i) != extra(b, j)) {
                throw std::invalid_argument("inconsistent quadratic near-wall face nodes");
            }
        } else if (leftQuadratic || rightQuadratic) {
            // A linear neighbor fixes edge midpoints and the bilinear quad center.
            const auto& p = v.points[leftQuadratic ? extra(a, i) : extra(b, j)];
            const int count = i == 4 ? 4 : 2;
            mesh::Vec3d delta{};
            double scale = 0.0;
            for (int k = 0; k < count; ++k) {
                const auto& q = v.points[left[(i + k) % n]];
                delta.x += q.x - p.x;
                delta.y += q.y - p.y;
                delta.z += q.z - p.z;
                scale = std::max({scale, std::abs(q.x), std::abs(q.y), std::abs(q.z)});
            }
            if (std::max({std::abs(delta.x), std::abs(delta.y), std::abs(delta.z)}) >
                64 * std::numeric_limits<double>::epsilon() * scale) {
                throw std::invalid_argument("curved near-wall face does not match linear neighbor");
            }
        }
    };
    for (int k = 0; k < n; ++k) {
        const int other = (start + n - k) % n;
        if (left[k] != right[other]) throw std::invalid_argument("inconsistent near-wall face orientation");
        if (k == other) fixed = k;
        checkExtra(k, (other + n - 1) % n);
    }
    if (n == 4) checkExtra(4, 4);
    return fixed;
}

struct Side {
    Corners key;
    Face face;
};

// Shared surface ownership, conformity and orientation checks. Receivers
// use block-local IDs until the caller assigns its background offset.
template<class Add, class Join, class Boundary>
void visit(const Block& block, const std::vector<std::uint8_t>& parentTop,
           Add addCell, Join join, Boundary boundary) {
    const auto& v = block.volume;
    if (block.top.geometry.triangles.empty() || block.wall.geometry.triangles.empty() ||
        v.types.empty() || v.offsets.size() != v.types.size() + 1) {
        throw std::invalid_argument("OverSet requires explicit wall, near-wall volume and Top for every block");
    }
    const auto ids = pointIds(v);
    std::vector<Side> sides;
    sides.reserve(6 * v.types.size());
    for (std::uint32_t i = 0; i < v.types.size(); ++i) {
        const auto type = v.types[i];
        const unsigned width = type==12 ? 8 : type==29 ? 27 : type==10 ? 4 : type==24 ? 10 : 0;
        if (!width || v.offsets[i+1] > v.connectivity.size() || v.offsets[i]+std::size_t(width) != v.offsets[i+1]) {
            throw std::invalid_argument("invalid near-wall cell");
        }
        for (auto j = v.offsets[i]; j < v.offsets[i+1]; ++j) {
            if (v.connectivity[j] >= ids.size()) throw std::invalid_argument("invalid near-wall point");
        }
        addCell(i);
        const int count = tetra(v.types[i]) ? 4 : 6;
        for (int s = 0; s < count; ++s) {
            auto key = corners(v, ids, {i, s});
            std::sort(key.begin(), key.end());
            if (std::adjacent_find(key.begin(), key.end()) != key.end()) {
                throw std::invalid_argument("degenerate near-wall face");
            }
            sides.push_back({key, {i, s}});
        }
    }
    std::sort(sides.begin(), sides.end(), [](const Side& a, const Side& b) { return a.key < b.key; });
    std::size_t exposed = 0;
    for (std::size_t i = 0; i < sides.size();) {
        if (i + 1 == sides.size() || sides[i + 1].key != sides[i].key) {
            sides[exposed++] = sides[i++];
            continue;
        }
        if (i + 2 < sides.size() && sides[i + 2].key == sides[i].key) {
            throw std::invalid_argument("non-manifold near-wall face");
        }
        const auto a = sides[i].face, b = sides[i+1].face;
        join(ids,a,b,orientation(v,ids,a,b));
        i += 2;
    }
    sides.resize(exposed);

    std::vector<double> topDistance, wallDistance;
    double tolerance = 0;
    std::vector<std::uint32_t> index;
    if (parentTop.empty()) {
        // Surface files can have independent triangulations and point numbering.
        // Only query distinct exposed corners against the two supplied surfaces.
        std::vector<double> points;
        index.assign(v.points.size(), UINT32_MAX);
        for (const auto& side : sides) {
            for (const auto id : side.key) {
                if (id == UINT32_MAX || index[id] != UINT32_MAX) continue;
                index[id] = points.size() / 3;
                const auto& p = v.points[id];
                points.insert(points.end(), {p.x, p.y, p.z});
            }
        }
        const surface::SurfaceData top(block.top);
        const auto& box = top.bounds();
        for (int a = 0; a < 3; ++a) {
            const double scale = std::max(std::abs(box.lo[a]), std::abs(box.hi[a]));
            tolerance = std::max(tolerance, 1.e-6 * (box.hi[a] - box.lo[a]) +
                                             32 * std::numeric_limits<double>::epsilon() * scale);
        }
        topDistance = walldist::computeSignedDistance(top, points);
        wallDistance = walldist::computeSignedDistance(surface::SurfaceData(block.wall), points);
    }
    std::size_t walls = 0;
    for (const auto& side : sides) {
        bool onWall = true, onTop = true;
        if (!parentTop.empty()) {
            // The parametric subface stays on its parent, even if its center
            // is off the planar triangulation of a warped quad.
            onTop = parentTop.at(side.face.cell / 8) & (1u << side.face.side);
            onWall = !onTop;
        } else {
            for (const auto id : side.key) {
                if (id == UINT32_MAX) continue;
                const auto dWall = std::abs(wallDistance[index[id]]);
                const auto dTop = std::abs(topDistance[index[id]]);
                onWall &= dWall <= tolerance && dWall < dTop;
                onTop &= dTop <= tolerance && dTop < dWall;
            }
        }
        if (onTop || onWall) {
            boundary(side.face,onTop);
            walls += onWall;
        } else {
            throw std::invalid_argument("near-wall face does not match wall or Top at cell " +
                                        std::to_string(side.face.cell) + " side " + std::to_string(side.face.side));
        }
    }
    if (walls == 0 || walls == exposed) {
        throw std::invalid_argument("OverSet block requires both physical wall and Top faces");
    }
}
} // namespace overset::interface
