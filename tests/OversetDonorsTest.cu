#include "Overset.hpp"
#include "OcTreeVtuWriter.hpp"

#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using overset::Block;
using overset::Face;

Block makeBlock(const std::vector<mesh::Vec3d>& points, std::uint8_t type) {
    Block block;
    auto& v = block.volume;
    v.points = points;
    v.connectivity.resize(points.size());
    std::iota(v.connectivity.begin(), v.connectivity.end(), 0u);
    v.types = {type};
    v.offsets.push_back(static_cast<std::uint32_t>(points.size()));
    return block;
}

Block hex(double x0, double x1, double y0, double y1, bool curved = false) {
    const double m = (x0 + x1) / 2, n = (y0 + y1) / 2;
    std::vector<mesh::Vec3d> v{{x0,y0,0}, {x1,y0,0}, {x1,y1,0}, {x0,y1,0},
                               {x0,y0,1}, {x1,y0,1}, {x1,y1,1}, {x0,y1,1}};
    if (!curved) return makeBlock(v, 12);
    // Only the center of the low-x face protrudes into the left background cell.
    v.insert(v.end(), {{m,y0,0}, {x1,n,0}, {m,y1,0}, {x0,n,0},
                       {m,y0,1}, {x1,n,1}, {m,y1,1}, {x0,n,1},
                       {x0,y0,.5}, {x1,y0,.5}, {x1,y1,.5}, {x0,y1,.5},
                       {x0-.15,n,.5}, {x1,n,.5}, {m,y0,.5}, {m,y1,.5},
                       {m,n,0}, {m,n,1}, {m,n,.5}});
    return makeBlock(v, 29);
}

Block tet(bool curved) {
    const double x = curved ? 1.04 : 1.0;
    std::vector<mesh::Vec3d> v{{x,0,0}, {2,0,0}, {x,1,0}, {x,0,1}};
    if (!curved) return makeBlock(v, 10);
    const double m = (x + 2) / 2;
    v.insert(v.end(), {{m,0,0}, {m,.5,0}, {x,.5,0}, {x,0,.5}, {m,0,.5}, {x-.25,.5,.5}});
    return makeBlock(v, 24);
}

overset::Background background() {
    // Remove the middle of three unit cells. The right cell is compact ID 1.
    overset::Background bg;
    bg.leaves = {0, 2};
    mesh::VolumeData d;
    d.level = {1, 1};
    d.zone = d.boundaryMask = {0, 0};
    for (double x : {0.0, 2.0}) {
        const auto block = hex(x, x + 1, 0, 1);
        for (const auto& p : block.volume.points) d.points.insert(d.points.end(), {p.x, p.y, p.z});
    }
    d.connectivity.resize(16);
    std::iota(d.connectivity.begin(), d.connectivity.end(), 0);
    bg.mesh = mesh::VolumeMesh(std::move(d));
    return bg;
}

void mixedFaces() {
    // A coarse cell on the left faces the four low-x children of the right root.
    octree::OcTreeData tree({{0,0,0}, {2,1,1}}, {1,1,1});
    gpu::DeviceArray<std::uint8_t> split;
    split.upload(std::vector<std::uint8_t>{0,1});
    tree.splitLeaves(split.data());
    for (unsigned mask = 1; mask < 15; ++mask) {
        overset::Background bg;
        bg.leaves = {0};
        std::vector<Face> faces{{0,2}};
        for (unsigned q = 0; q < 4; ++q) {
            if (!(mask & (1u << q))) continue;
            faces.push_back({static_cast<unsigned>(bg.leaves.size()),4});
            bg.leaves.push_back(1+2*q);
        }
        gpu::DeviceArray<unsigned> ids;
        ids.upload(bg.leaves);
        bg.mesh = octree::extractLeafMesh(tree, ids.data(), bg.leaves.size());
        const auto links = overset::findDonors(tree, bg, {hex(1,2,0,1)}, faces);
        const auto n = bg.leaves.size();
        if (links.size() != 2*n-1) throw std::runtime_error("wrong mixed face link count");
        for (std::size_t k = 0; k < n; ++k) {
            if (links[k].receiver.cell != 0 || links[k].donor != k+1)
                throw std::runtime_error("missing fine or near-wall donor");
        }
        for (std::size_t k = 1; k < n; ++k) {
            if (links[n+k-1].receiver.cell != k || links[n+k-1].donor != 0)
                throw std::runtime_error("fine receiver did not use coarse donor");
        }
        if (mask == 1) {
            // The near-wall donor covers only one of the three removed quadrants.
            try {
                overset::findDonors(tree, bg, {hex(1,2,0,.5)}, faces);
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("quadrant") != std::string::npos) continue;
                throw;
            }
            throw std::runtime_error("uncovered mixed quadrant accepted");
        }
    }
}

void run() {
    octree::OcTreeData tree({{0,0,0}, {3,1,1}}, {1,1,1});
    const auto bg = background();
    auto check = [&](const std::vector<Block>& blocks, Face face, const std::vector<unsigned>& expected) {
        const auto connections = overset::findDonors(tree, bg, blocks, {face});
        if (connections.size() != expected.size()) throw std::runtime_error("wrong donor count");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto& c = connections[i];
            if (c.receiver.cell != face.cell || c.receiver.side != face.side || c.donor != expected[i])
                throw std::runtime_error("incorrect donor/receiver pair");
        }
    };
    const std::vector<Block> split{hex(1,2,0,.5), hex(1,2,.5,1)};
    check(split, {0,2}, {2,3});
    check(split, {1,4}, {2,3});
    check(split, {2,4}, {0});
    check(split, {3,2}, {1});
    check({hex(1.1,2,0,1,true)}, {0,2}, {2});
    check({hex(1.1,2,0,1,true)}, {2,4}, {0});
    for (bool curved : {false, true}) {
        check({tet(curved)}, {0,2}, {2});
        check({tet(curved)}, {2,1}, {0});
    }
    check({hex(1,1.5,0,1), hex(1.5,2,0,1)}, {2,2}, {3});
    check({hex(1,2,0,1), hex(1,2,0,1)}, {0,2}, {2});

    // Closest sample is 0.003 outside the skewed hex in reference space.
    // Use the relaxed result only when no strict donor exists on the face.
    auto skewed = hex(1,1.2,0,1);
    for (auto& p : skewed.volume.points) p.x += 0.8 * (p.y + p.z);
    check({skewed}, {0,2}, {2});
    check({skewed, hex(1,2,.5,1)}, {0,2}, {3});

    auto reject = [&](const Block& block, const std::string& reason) {
        try {
            overset::findDonors(tree, bg, {block}, {{2,2}});
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(reason) != std::string::npos) return;
            throw;
        }
        throw std::runtime_error("expected rejection for " + reason);
    };
    reject(hex(1,1.5,0,1), "no donor for receiver cell 2 side 2");
    reject(hex(2,1,0,1), "invalid Jacobian");
    reject(hex(1,1,0,1), "invalid Jacobian");
}
} // namespace

int main() {
    try {
        run();
        mixedFaces();
        std::cout << "OverSet donor checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
