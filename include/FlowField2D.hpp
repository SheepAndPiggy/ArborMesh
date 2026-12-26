#pragma once
#include "DeviceMesh2D.hpp"
#include <vector>

namespace mesh2d {

// Each component is an intensive cell average, e.g. rho, rho*u, rho*v, rho*E.
// LimitedLinear bounds each component separately. Linear is unlimited.
enum class Reconstruction { Constant, Linear, LimitedLinear };

// A coarsened leaf can contain pieces from several sources.
enum RemapSource : unsigned {
    Kept = 1, Prolonged = 2, Restricted = 4,
    ExposedFromBackground = 8, ExposedFromNear = 16, ExposedFromAmbient = 32
};

struct RemapLeaf {
    double exposedFraction, coveredFraction;
    std::uint64_t sources;
};

// Borrowed until the next initialize/transfer or destruction. Device pointers
// only. Field indices follow the output mesh; the budget uses full leaves.
struct DeviceFlow2D {
    double* values;
    const RemapLeaf* changes;
    const double* exchange;
    unsigned components, cells, leaves;

    MESH2D_HD double& operator()(unsigned component,unsigned cell) const {
        return values[std::size_t(component)*cells+cell];
    }
    MESH2D_HD double integralChange(unsigned component,unsigned leaf) const {
        return exchange[std::size_t(component)*leaves+leaf];
    }
};

namespace flow_detail {
struct BoundaryCell {
    Vec2 center;
    double radius2;
    unsigned leaf;
};
}

class FlowField2D {
public:
    explicit FlowField2D(const std::vector<double>& ambient,
                         Reconstruction mode=Reconstruction::LimitedLinear);
    // Initialize once, then optionally overwrite device averages in a kernel.
    DeviceFlow2D initialize(DeviceMesh2D frame);
    // Use consecutive poses of the same motion object. Default CUDA stream.
    // The old mesh may already have been invalidated by updateDevice().
    DeviceFlow2D transfer(DeviceMesh2D next);
    DeviceFlow2D view();
    std::vector<double> download();

private:
    void remember(DeviceMesh2D frame);
    Reconstruction mode_;
    gpu::DeviceArray<double> ambient_, current_, next_, exchange_;
    gpu::DeviceArray<RemapLeaf> changes_;
    gpu::DeviceArray<quadtree::MortonCode> codes_;
    gpu::DeviceArray<quadtree::Level> levels_;
    gpu::DeviceArray<unsigned> neighbors_, active_, fresh_, count_;
    gpu::DeviceArray<flow_detail::BoundaryCell> interface_;
    gpu::DeviceArray<Box> nearBounds_;
    gpu::DeviceArray<DeviceNear2D> near_;
    quadtree::GridGeometry grid_{};
    unsigned leaves_=0, background_=0, nearCount_=0;
    bool compact_=false;
};

MESH2D_HD bool flowActive(DeviceMesh2D mesh,unsigned cell) {
    return cell>=mesh.backgroundCount || mesh.zones[mesh.leafId(cell)]!=mesh::GEOM_ZONE;
}
}
