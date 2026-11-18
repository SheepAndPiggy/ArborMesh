#pragma once

#include "MeshIR.hpp"

#include <string>

namespace mesh {

MeshIR readVtu(const std::string& path);

}  // namespace mesh
