#pragma once

#include "MeshIR.hpp"

#include <string>
#include <string_view>

namespace mesh {

enum class VtuOutputEncoding {
    Ascii,
    AppendedRaw,
};

std::string_view vtuOutputEncodingName(VtuOutputEncoding encoding) noexcept;

void writeVtu(
    const std::string& path,
    const MeshIR& mesh,
    VtuOutputEncoding encoding = VtuOutputEncoding::Ascii
);

}  // namespace mesh
