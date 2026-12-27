#pragma once
#include "OcTreeData.hpp"
#include <span>

namespace octree {

// Device input and output. Outside and nonfinite coordinates give UINT32_MAX.
// Optional hints are rechecked on the current tree, never accepted by ID alone.
// The result is a background leaf index, not a compact OverSet cell index.
void locatePoints(OcTreeDeviceView tree, std::span<const mesh::Vec3d> points,
                  std::span<unsigned> leaves, std::span<const unsigned> hints={},
                  cudaStream_t stream=nullptr);

// Level 1 is the root. Zero disables that constraint. When both fields
// are nonzero the stricter level applies. maxEdge uses world lengths.
struct PointTarget3D {
    mesh::Vec3d point;
    unsigned level=0;
    double maxEdge=0;
};

// A closed shell in world units. Equal widths work on open surfaces.
// A different width on each side requires a closed, outward-oriented wall.
struct DistanceBand3D {
    double inside=0, outside=0;
    unsigned level=0;
    double maxEdge=0;
    unsigned body=UINT32_MAX; // all bodies
};

enum class TargetStatus : std::uint8_t {
    Met, Disabled, Outside, Invalid, LevelLimit, Budget, Coarse
};

struct PointResult3D {
    unsigned leaf=UINT32_MAX;
    unsigned requested=0;
    double edge=0;
    Level actual=0;
    TargetStatus status=TargetStatus::Invalid;
};

// Active entries are compacted in the original Morton order. actual is
// the minimum achieved level anywhere in this old leaf's full interval.
struct LeafTarget3D {
    MortonCode code;
    unsigned sourceIndex;
    Level sourceLevel, requested, actual;
    TargetStatus status;
};

struct RefinementStats3D {
    unsigned initialLeaves=0, finalLeaves=0;
    unsigned unmetPoints=0, unmetLeaves=0;
    bool budgetExceeded=false;
    unsigned unmetBandLeaves=0; // unique underresolved leaves
};

// Solver-neutral requests. Set on the host, evaluated entirely on device.
// The object owns its leaf requests, results and reusable GPU workspaces.
class Refinement3D {
public:
    // Borrow a device array until replaced. Values may change between applies.
    void setPoints(std::span<const PointTarget3D> devicePoints);
    // Small host list copied to the GPU once. Empty clears the bands.
    void setBands(std::span<const DistanceBand3D> bands);
    // Snapshot an old layout's active constraints on device before the
    // producer advances. Either input can be empty. Both empty clears them.
    void setLeafTargets(OcTreeDeviceView source, std::span<const Level> deviceLevels,
                        std::span<const double> deviceMaxEdges={});
    void clearLeafTargets();
    // Zero means unlimited. Preserve the incoming geometric layout if the
    // entire extra refinement including balance cannot fit this leaf count.
    void setLeafBudget(unsigned count) { budget_=count; ready_=false; }

    // Refine a complete IBM layout. Supply its current surface when CUT
    // flags are present. Reclassify zones after any topology change.
    void apply(OcTreeData& tree, Level maxLevel, surface::TriangleView3D wall={}, unsigned layers=0);
    // Recheck the original geometric size field at new child locations.
    void apply(OcTreeData& tree, Level maxLevel, surface::TriangleView3D wall,
               unsigned layers, const feature::SizeField& field);
    // Check feedback only, e.g. on a frozen background.
    void assess(OcTreeDeviceView tree, Level maxLevel, surface::TriangleView3D wall={});

    // Device results are valid until inputs change or another apply/assess.
    // A failed motion update using these requests also invalidates feedback.
    std::span<const PointResult3D> pointResults() const;
    std::span<const LeafTarget3D> leafResults() const;
    // Underresolved leaf counts per band, in input order.
    std::span<const unsigned> bandShortfalls() const;
    RefinementStats3D stats() const; // optional download of diagnostic counts

private:
    friend class IbmMotion3D;
    friend class AdaptiveLayout3D;
    bool needsSecondPass(unsigned layers) const {
        return budget_ || multiLevel_ || layers>2 || !bands_.empty();
    }
    void refine(OcTreeData& tree,Level maxLevel,surface::TriangleView3D wall,unsigned layers,
                const feature::SizeFieldView* field,bool cutAtLimit=false);
    void check(OcTreeDeviceView tree,Level maxLevel,surface::TriangleView3D wall);
    void evaluate(OcTreeDeviceView tree,Level maxLevel,surface::TriangleView3D wall,
                  bool bandsApplied=false);
    void split(OcTreeData& tree,Level maxLevel,surface::TriangleView3D wall,unsigned layers,
               const feature::SizeFieldView* field);
    std::span<const PointTarget3D> points_;
    gpu::DeviceArray<PointResult3D> results_;
    gpu::DeviceArray<LeafTarget3D> regions_;
    gpu::DeviceArray<DistanceBand3D> bands_;
    gpu::DeviceArray<unsigned> shortfalls_;
    bool signedBands_=false;
    unsigned requiredBodies_=0;
    unsigned bandLevel_=0;
    double bandEdge_=0;
    GridGeometry sourceGrid_{};
    gpu::DeviceArray<unsigned> marks_,counts_;
    OcTreeData trial_;
    unsigned budget_=0;
    RefinementStats3D summary_{};
    bool ready_=false;
    bool multiLevel_=false;
};
} // namespace octree
