#pragma once

#include "Overset.hpp"

namespace foundation {
// Matching CLI and shared module only. Spell out the pointer types because
// CUDA 12.2 propagates default arguments into deduced function signatures.
using IbmWriter = void (*)(const std::filesystem::path&, const octree::OcTreeData&,
                           const mesh::Geometry&, bool, bool);
using OversetWriter = void (*)(const std::filesystem::path&, const octree::OcTreeData&,
                               const overset::Background&, const std::vector<overset::Block>&,
                               bool, bool, overset::Timings*, bool);
using OversetWriterV2 = void (*)(const std::filesystem::path&, const octree::OcTreeData&,
                                 const overset::Background&, const std::vector<overset::Block>&,
                                 bool, overset::OverlapRepair, overset::Timings*, bool);
}
