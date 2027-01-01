#pragma once

#include "FixedMotion3D.hpp"
#include "Overset.hpp"
#include <memory>

namespace overset {

// Linear volume cells in input order. HEX8 indices are in tensor order,
// x fastest. All pointers in a device view are borrowed until the next step.
struct DeviceNearCell {
    const mesh::Vec3d* points;
    const std::uint32_t* ids;
    int count;
    std::uint32_t block; // zero-based

    OCTREE_HD bool tet() const { return count == 4 || count == 10; }
    OCTREE_HD mesh::Vec3d operator[](int i) const { return points[ids[i]]; }
};

struct MotionView {
    octree::OcTreeDeviceView tree; // complete background, including holes
    const unsigned* active = nullptr;
    const unsigned* topBlock = nullptr;
    unsigned backgroundCount = 0;
    const DeviceNearCell* nearCells = nullptr;
    unsigned nearCount = 0;
    const Connection* links = nullptr;
    std::size_t linkCount = 0;
    std::size_t reusedSamples = 0;
    std::size_t totalSamples = 0;
    // Borrowed receiver rows. Null for updates without connectivity.
    const unsigned* compact = nullptr;
    const unsigned* receiverOffsets = nullptr;
    const unsigned char* receiverMasks = nullptr;
    const Face* receivers = nullptr;
    const std::uint64_t* linkOffsets = nullptr;
    unsigned backgroundReceivers = 0, receiverCount = 0;
    unsigned partitionLeaves = 0;
    unsigned displacementIterations = 0;
    double displacementResidual = 0;
    unsigned interiorFaces = 0; // whole receiver slabs verified inside a single HEX8
    unsigned replayedFaces = 0; // complete previous near-wall donor rows copied and renumbered
};

// Explicit blocks. Select connectivity independently from output.
class Motion3D {
public:
    Motion3D(const octree::MotionGrid3D& grid, std::vector<Block> blocks, bool adaptive);
    ~Motion3D();
    MotionView updateDevice(const octree::Pose3D& pose, bool connect = true);
    MotionView updateBodies(std::span<const octree::Pose3D> poses, bool connect = true);
    MotionView updateVertices(std::span<const octree::VertexFrame3D> frames, bool connect = true);
    MotionView deviceView() const;
    mesh3d::DeviceMesh3D deviceMesh() const;
    // Complete background indices, not active cell IDs or near-wall IDs.
    mesh3d::LeafMapView3D leafMap() const;
    const octree::OcTreeData& tree() const;
    feature::SizeFieldView sizeField() const;
    octree::ContactStats contactStats() const;
    Background downloadBackground() const;
    std::vector<Block> downloadBlocks() const;
    std::vector<Connection> downloadConnections() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace overset
