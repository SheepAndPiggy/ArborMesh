#pragma once
#include "MultiGpuIbm3D.hpp"

namespace octree {

// A face between the two regions. Every row has a reverse row in the
// opposite region, including on the same device. The coarser leaf, or
// positive direction on an equal pair, owns the patch. 4 is a whole face.
struct WindowFace3D {
    unsigned local,peer,remote,reverse;
    std::uint8_t direction,quadrant;
    bool owner;
};

struct WindowFaces3D {
    const WindowFace3D* data;
    unsigned count;
};

// A moving IBM mesh with one fixed root window. Region 0 is the retained
// background and region 1 the advancing window. A single region means
// full-domain fallback. Offsets and interface tables are region-local.
class WindowIbm3D {
public:
    WindowIbm3D(const std::vector<int>& devices,const Domain& domain,const mesh::Vec3d& spacing,
                const mesh::Geometry& wall,Level level,std::span<const mesh::Vec3d> seeds,
                RootWindow3D window,PeriodicAxes axes=PeriodicAxes::None,
                const MultiGpuIbmOptions& options={});
    ~WindowIbm3D();
    void updateGeometry(const mesh::Geometry& wall);
    unsigned regionCount() const;
    const MultiGpuIbm3D& region(unsigned i) const;
    WindowFaces3D boundary(unsigned i,unsigned rank) const;
    const MultiGpuIbmStats& stats() const;
    void write(const std::filesystem::path& directory,bool inlineVtu=false) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace octree
