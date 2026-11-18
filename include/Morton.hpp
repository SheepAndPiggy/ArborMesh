#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MORTON_HD __host__ __device__ __forceinline__
#else
#define MORTON_HD inline
#endif

// 63-bit 3D Morton codes: 21 bits per axis, x in bit 0, y in bit 1, z in bit 2.
namespace morton {

inline constexpr unsigned kBitsPerAxis = 21;
inline constexpr std::uint32_t kAxisMask = (1u << kBitsPerAxis) - 1u;

MORTON_HD std::uint64_t spreadBits(std::uint32_t value) {
    std::uint64_t x = value & kAxisMask;
    x = (x | (x << 32)) & 0x001F00000000FFFFull;
    x = (x | (x << 16)) & 0x001F0000FF0000FFull;
    x = (x | (x << 8)) & 0x100F00F00F00F00Full;
    x = (x | (x << 4)) & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2)) & 0x1249249249249249ull;
    return x;
}

MORTON_HD std::uint32_t compactBits(std::uint64_t value) {
    std::uint64_t x = value & 0x1249249249249249ull;
    x = (x ^ (x >> 2)) & 0x10C30C30C30C30C3ull;
    x = (x ^ (x >> 4)) & 0x100F00F00F00F00Full;
    x = (x ^ (x >> 8)) & 0x001F0000FF0000FFull;
    x = (x ^ (x >> 16)) & 0x001F00000000FFFFull;
    x = (x ^ (x >> 32)) & 0x00000000001FFFFFull;
    return static_cast<std::uint32_t>(x);
}

MORTON_HD std::uint64_t encode(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return spreadBits(x) | (spreadBits(y) << 1) | (spreadBits(z) << 2);
}

MORTON_HD void decode(
    std::uint64_t code,
    std::uint32_t& x,
    std::uint32_t& y,
    std::uint32_t& z
) {
    x = compactBits(code);
    y = compactBits(code >> 1);
    z = compactBits(code >> 2);
}

}  // namespace morton
