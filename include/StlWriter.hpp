#pragma once

#include "MeshIR.hpp"

#include <string>

namespace mesh {

void writeBinaryStl(const std::string& path, const MeshIR& mesh);

}  // namespace mesh
