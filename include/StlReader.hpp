#pragma once

#include "MeshIR.hpp"

#include <string>

namespace mesh {

MeshIR readStl(const std::string& path);

}  // namespace mesh
