#pragma once

#include "MeshIR.hpp"

#include <string>

namespace mesh {

enum class QuadSplit { First, ResolveConflicts };
struct QuadSplitReport {
    std::size_t nonManifoldInputEdges=0;
    std::size_t diagonalConflicts=0;
    std::size_t rotatedQuads=0;
};

MeshIR readVtu(const std::string& path);
MeshIR readVtu(const std::string& path,QuadSplit split,QuadSplitReport* report=nullptr);

}  // namespace mesh
