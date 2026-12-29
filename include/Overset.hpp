#pragma once

#include "OcTreeData.hpp"
#include "RefineRegion.hpp"
#include "VolumeMesh.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace overset {

// VTU point and cell ordering, including all high-order nodes.
struct Volume {
    std::vector<mesh::Vec3d> points;
    std::vector<std::uint32_t> connectivity;
    std::vector<std::uint32_t> offsets{0};
    std::vector<std::uint8_t> types;
    std::vector<double> pointDistance;
};

struct BlockFiles {
    std::string wall, volume, top;
};

std::vector<BlockFiles> readBlockList(const std::filesystem::path& path);

struct Block {
    mesh::MeshIR wall;
    Volume volume;
    mesh::MeshIR top;
};

// Compact background cells follow increasing Morton order. Keep the original
// indices for topology queries on the complete, unperforated tree.
struct Background {
    mesh::VolumeMesh mesh;
    std::vector<std::uint32_t> leaves;
    std::vector<std::uint32_t> topBlock; // 0 exterior, otherwise 1-based block
    // Optional DMH acceleration. Each face stores the original leaf at
    // its minimum corner on the other side, in xmin..zmax order.
    std::vector<std::array<std::uint32_t, 6>> faceNeighbors;
    std::size_t embedded = 0;
    std::size_t solid = 0;
    std::size_t cut = 0;
};

// Accumulate stage times, including any near-wall repair at DMH export.
struct Timings {
    double index = 0, refinement = 0, balance = 0, adjacency = 0;
    double zones = 0, coverage = 0, compact = 0;
    double topology = 0, donors = 0, nativeWrite = 0, vtu = 0;
    unsigned partitions = 0, peakReceivers = 0;
    std::size_t mixedFaces = 0;
    std::size_t covered = 0, links = 0, repairedBlocks = 0, nearCells = 0;
};

struct StageClock {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last = Clock::now();

    void record(double& seconds) {
        const auto now = Clock::now();
        seconds += std::chrono::duration<double>(now - last).count();
        last = now;
    }
};

struct Refinement {
    unsigned level;
    unsigned extra = 0;
    unsigned layers = 0;
    unsigned seamExtra = 4;
    bool cacheDmhNeighbors = false;
};

Background generate(octree::OcTreeData& tree, const std::vector<Block>& blocks,
                    const std::vector<mesh::Vec3d>& seeds, const Refinement& options,
                    const feature::SizeField* field = nullptr,
                    const std::vector<refine::RefineRegion>& regions = {}, Timings* timings = nullptr);

Volume readVolume(const std::filesystem::path& path);
void writeVtu(const std::filesystem::path& path, const Background& bg,
              const std::vector<Block>& blocks, bool ascii = false);
void writeVtu(const std::filesystem::path& path, const Background& bg,
              const std::vector<Block>& blocks, bool ascii, const std::vector<double>& targets);
void writeTecplot(const std::filesystem::path& path, const Background& bg,
                  const std::vector<Block>& blocks);

// Global cell indices: compact background first, then each near-wall block.
// Side indices follow Foundation order. One receptor can have multiple donors.
struct Face {
    std::uint32_t cell;
    int side;
};
struct Connection {
    Face receiver;
    std::uint32_t donor;
};

// Native compact receiver links. No SDK dependency or DMH fan-in limit.
std::vector<Connection> connectivity(const octree::OcTreeData& tree, const Background& bg,
                                     const std::vector<Block>& blocks);
void writeConnections(const std::filesystem::path& file, const std::vector<Connection>& links);

std::vector<Connection> findDonors(const octree::OcTreeData& tree, const Background& bg,
                                   const std::vector<Block>& blocks, const std::vector<Face>& faces);

void exportFoundation(const std::filesystem::path& directory, const octree::OcTreeData& tree,
                      const Background& bg, const std::vector<Block>& blocks, bool native,
                      bool repairOverlap = false, Timings* timings = nullptr, bool ascii = true);

// Optional native export policy. Local subdivides only over-capacity HEX8
// cells once and registers the resulting complete 2:1 near-wall interfaces.
enum class OverlapRepair { None, Block, Local };
void exportFoundation(const std::filesystem::path& directory, const octree::OcTreeData& tree,
                      const Background& bg, const std::vector<Block>& blocks, bool native,
                      OverlapRepair repair, Timings* timings = nullptr, bool ascii = true);

// Optional Foundation target. Writes into an already allocated staging directory.
void writeDmh(const std::filesystem::path& file, const octree::OcTreeData& tree,
              const Background& bg, const std::vector<Block>& blocks);

} // namespace overset
