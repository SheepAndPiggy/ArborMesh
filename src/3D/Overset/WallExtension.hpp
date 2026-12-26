#pragma once

#include "Overset.hpp"

namespace overset::extension {

struct Pin {
    unsigned master, wall;
};
struct Row {
    unsigned point, begin, end;
    double diagonal;
};
inline constexpr unsigned historyLimit=4;
struct Mode {
    mesh::Vec3d rhs, solution;
};
struct Solve {
    double initial, start, rho, alpha, beta;
    double coefficient[historyLimit];
    unsigned iterations, state;
};

// A symmetric, positive definite Dirichlet problem on the welded reference
// edges. The three displacement components use the same matrix.
class Extension {
public:
    explicit Extension(const std::vector<Block>& blocks);
    Solve solve(const mesh::Vec3d* reference, const mesh::Vec3d* wall);
    const Pin* pins() const { return pins_.data(); }
    const mesh::Vec3d* displacement() const { return displacement_.data(); }
    std::size_t freePoints() const { return rows_.size(); }

private:
    Solve run(const mesh::Vec3d* reference, const mesh::Vec3d* wall);
    unsigned rank_=0, capacity_=0;
    gpu::DeviceArray<Mode> history_;
    gpu::DeviceArray<Pin> pins_, aliases_;
    gpu::DeviceArray<Row> rows_;
    gpu::DeviceArray<unsigned> column_, invalid_;
    gpu::DeviceArray<double> weights_, partial_;
    gpu::DeviceArray<mesh::Vec3d> displacement_, direction_, residual_, product_;
    gpu::DeviceArray<Solve> solve_;
};

} // namespace overset::extension
