#include "StlReader.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("StlReader: " + path + ": " + message);
}

bool isWhitespace(char character) {
    return std::isspace(static_cast<unsigned char>(character)) != 0;
}

bool equalsIgnoreCase(std::string_view left, std::string_view right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(left[index])) !=
            std::tolower(static_cast<unsigned char>(right[index]))) {
            return false;
        }
    }
    return true;
}

std::string readFile(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        fail(path, "unable to open file");
    }

    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0) {
        fail(path, "unable to determine file size");
    }
    input.seekg(0, std::ios::beg);

    std::string contents(static_cast<std::size_t>(size), '\0');
    if (!contents.empty()) {
        input.read(contents.data(), size);
        if (!input) {
            fail(path, "unable to read the complete file");
        }
    }
    return contents;
}

std::uint32_t readUInt32LittleEndian(
    std::string_view data,
    std::size_t offset
) {
    return static_cast<std::uint32_t>(
        static_cast<unsigned char>(data[offset])
    ) |
        (static_cast<std::uint32_t>(
            static_cast<unsigned char>(data[offset + 1])
        ) << 8) |
        (static_cast<std::uint32_t>(
            static_cast<unsigned char>(data[offset + 2])
        ) << 16) |
        (static_cast<std::uint32_t>(
            static_cast<unsigned char>(data[offset + 3])
        ) << 24);
}

float readFloatLittleEndian(std::string_view data, std::size_t offset) {
    const std::uint32_t bits = readUInt32LittleEndian(data, offset);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void requireFinite(
    const Vec3d& point,
    const std::string& path,
    std::string_view description
) {
    if (!std::isfinite(point.x) ||
        !std::isfinite(point.y) ||
        !std::isfinite(point.z)) {
        fail(path, std::string(description) + " contains a non-finite value");
    }
}

Vec3d normalize(Vec3d value) {
    const double length = std::sqrt(
        value.x * value.x + value.y * value.y + value.z * value.z
    );
    if (length == 0.0) {
        return {};
    }
    return {value.x / length, value.y / length, value.z / length};
}

Vec3d triangleNormal(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    const Vec3d ab{b.x - a.x, b.y - a.y, b.z - a.z};
    const Vec3d ac{c.x - a.x, c.y - a.y, c.z - a.z};
    return normalize({
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    });
}

struct VertexKey {
    std::uint64_t x;
    std::uint64_t y;
    std::uint64_t z;

    bool operator==(const VertexKey&) const = default;
};

std::uint64_t coordinateBits(double value) {
    if (value == 0.0) {
        value = 0.0;
    }
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

VertexKey makeVertexKey(const Vec3d& point) {
    return {
        coordinateBits(point.x),
        coordinateBits(point.y),
        coordinateBits(point.z),
    };
}

struct VertexKeyHash {
    std::size_t operator()(const VertexKey& key) const noexcept {
        std::uint64_t value = key.x;
        const auto mix = [&value](std::uint64_t component) {
            value ^= component + 0x9e3779b97f4a7c15ULL +
                (value << 6) + (value >> 2);
        };
        mix(key.y);
        mix(key.z);
        return static_cast<std::size_t>(value);
    }
};

class MeshBuilder {
public:
    MeshBuilder(const std::string& path, std::size_t estimatedFacetCount)
        : path_(path) {
        mesh_.metadata.source_file = path;
        reserveFacets(estimatedFacetCount);
    }

    void reserveFacets(std::size_t facetCount) {
        if (facetCount == 0) {
            return;
        }
        mesh_.geometry.triangles.reserve(facetCount);
        mesh_.attributes.region_ids.reserve(facetCount);
        mesh_.attributes.source_face_ids.reserve(facetCount);
        mesh_.attributes.corner_normals.reserve(facetCount * 3);
        vertexIds_.reserve(facetCount);
    }

    void addFacet(
        const Vec3d& fileNormal,
        const Vec3d& first,
        const Vec3d& second,
        const Vec3d& third
    ) {
        requireFinite(fileNormal, path_, "facet normal");
        requireFinite(first, path_, "vertex");
        requireFinite(second, path_, "vertex");
        requireFinite(third, path_, "vertex");

        const VertexID v0 = vertexId(first);
        const VertexID v1 = vertexId(second);
        const VertexID v2 = vertexId(third);

        Vec3d normal = normalize(fileNormal);
        if (normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0) {
            normal = triangleNormal(first, second, third);
        }

        mesh_.geometry.triangles.push_back({v0, v1, v2});
        mesh_.attributes.region_ids.push_back(0);
        mesh_.attributes.source_face_ids.push_back(facetIndex_);
        mesh_.attributes.corner_normals.push_back(normal);
        mesh_.attributes.corner_normals.push_back(normal);
        mesh_.attributes.corner_normals.push_back(normal);
        ++facetIndex_;
    }

    MeshIR finish(std::string sourceFormat) {
        if (mesh_.geometry.triangles.empty()) {
            fail(path_, "file contains no facets");
        }
        mesh_.metadata.source_format = std::move(sourceFormat);
        return std::move(mesh_);
    }

private:
    const std::string& path_;
    MeshIR mesh_;
    std::uint64_t facetIndex_ = 0;
    std::unordered_map<VertexKey, VertexID, VertexKeyHash> vertexIds_;

    VertexID vertexId(const Vec3d& point) {
        const VertexKey key = makeVertexKey(point);
        const auto existing = vertexIds_.find(key);
        if (existing != vertexIds_.end()) {
            return existing->second;
        }

        if (mesh_.geometry.positions.size() >
            std::numeric_limits<VertexID>::max()) {
            fail(path_, "vertex count exceeds VertexID range");
        }

        const VertexID id = static_cast<VertexID>(
            mesh_.geometry.positions.size()
        );
        mesh_.geometry.positions.push_back(point);
        vertexIds_.emplace(key, id);
        return id;
    }
};

class TokenStream {
public:
    TokenStream(const std::string& text, const std::string& path)
        : text_(text), path_(path) {
        if (text_.substr(0, 3) == std::string_view("\xEF\xBB\xBF", 3)) {
            position_ = 3;
        }
    }

    bool next(std::string_view& token) {
        while (position_ < text_.size() && isWhitespace(text_[position_])) {
            ++position_;
        }
        if (position_ >= text_.size()) {
            return false;
        }

        const std::size_t begin = position_;
        while (position_ < text_.size() && !isWhitespace(text_[position_])) {
            ++position_;
        }
        token = std::string_view(text_).substr(begin, position_ - begin);
        return true;
    }

    void expect(std::string_view expected) {
        std::string_view token;
        if (!next(token) || !equalsIgnoreCase(token, expected)) {
            fail(path_, "expected '" + std::string(expected) +
                "' near byte " + std::to_string(position_));
        }
    }

    double nextDouble(std::string_view description) {
        std::string_view token;
        if (!next(token)) {
            fail(path_, "missing " + std::string(description));
        }

        double value = 0.0;
        const char* begin = token.data();
        const char* end = token.data() + token.size();
        const auto parsed = std::from_chars(
            begin,
            end,
            value,
            std::chars_format::general
        );
        if (parsed.ec != std::errc() || parsed.ptr != end ||
            !std::isfinite(value)) {
            fail(path_, "invalid " + std::string(description) + " '" +
                std::string(token) + "'");
        }
        return value;
    }

private:
    const std::string& text_;
    const std::string& path_;
    std::size_t position_ = 0;
};

bool startsWithAsciiSolid(std::string_view text) {
    std::size_t position = 0;
    if (text.substr(0, 3) == std::string_view("\xEF\xBB\xBF", 3)) {
        position = 3;
    }
    while (position < text.size() && isWhitespace(text[position])) {
        ++position;
    }
    return equalsIgnoreCase(text.substr(position, 5), "solid");
}

bool containsAsciiFacetKeyword(std::string_view text) {
    const std::size_t searchLength = std::min<std::size_t>(text.size(), 65536);
    for (std::size_t position = 0; position + 5 <= searchLength; ++position) {
        if (equalsIgnoreCase(text.substr(position, 5), "facet")) {
            return true;
        }
    }
    return false;
}

MeshIR readAsciiStl(const std::string& path, const std::string& contents) {
    TokenStream tokens(contents, path);
    const std::size_t estimatedFacets = contents.size() / 250;
    MeshBuilder builder(path, estimatedFacets);

    std::string_view token;
    while (tokens.next(token)) {
        if (!equalsIgnoreCase(token, "facet")) {
            continue;
        }

        std::string_view keyword;
        if (!tokens.next(keyword)) {
            break;
        }
        if (!equalsIgnoreCase(keyword, "normal")) {
            // Ignore names in the optional text after "solid".
            continue;
        }

        const Vec3d normal{
            tokens.nextDouble("facet normal X"),
            tokens.nextDouble("facet normal Y"),
            tokens.nextDouble("facet normal Z"),
        };
        tokens.expect("outer");
        tokens.expect("loop");

        std::array<Vec3d, 3> vertices{};
        for (Vec3d& vertex : vertices) {
            tokens.expect("vertex");
            vertex.x = tokens.nextDouble("vertex X");
            vertex.y = tokens.nextDouble("vertex Y");
            vertex.z = tokens.nextDouble("vertex Z");
        }

        tokens.expect("endloop");
        tokens.expect("endfacet");
        builder.addFacet(normal, vertices[0], vertices[1], vertices[2]);
    }

    return builder.finish("STL ASCII");
}

MeshIR readBinaryStl(const std::string& path, const std::string& contents) {
    const std::uint32_t facetCount = readUInt32LittleEndian(contents, 80);
    const std::uint64_t expectedSize =
        84ULL + static_cast<std::uint64_t>(facetCount) * 50ULL;
    if (expectedSize > contents.size()) {
        fail(path, "binary STL is shorter than its declared facet count");
    }

    MeshBuilder builder(path, facetCount);
    std::size_t offset = 84;
    for (std::uint32_t facet = 0; facet < facetCount; ++facet) {
        const Vec3d normal{
            readFloatLittleEndian(contents, offset),
            readFloatLittleEndian(contents, offset + 4),
            readFloatLittleEndian(contents, offset + 8),
        };

        std::array<Vec3d, 3> vertices{};
        for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex) {
            const std::size_t vertexOffset = offset + 12 + vertex * 12;
            vertices[vertex] = {
                readFloatLittleEndian(contents, vertexOffset),
                readFloatLittleEndian(contents, vertexOffset + 4),
                readFloatLittleEndian(contents, vertexOffset + 8),
            };
        }
        builder.addFacet(normal, vertices[0], vertices[1], vertices[2]);
        offset += 50;
    }

    return builder.finish("STL Binary");
}

}  // namespace

MeshIR readStl(const std::string& path) {
    const std::string contents = readFile(path);

    if (contents.size() >= 84) {
        const std::uint32_t facetCount =
            readUInt32LittleEndian(contents, 80);
        const std::uint64_t binarySize =
            84ULL + static_cast<std::uint64_t>(facetCount) * 50ULL;
        if (binarySize == contents.size()) {
            return readBinaryStl(path, contents);
        }
    }

    if (startsWithAsciiSolid(contents) ||
        containsAsciiFacetKeyword(contents)) {
        return readAsciiStl(path, contents);
    }

    if (contents.size() >= 84) {
        const std::uint32_t facetCount =
            readUInt32LittleEndian(contents, 80);
        const std::uint64_t binarySize =
            84ULL + static_cast<std::uint64_t>(facetCount) * 50ULL;
        if (binarySize <= contents.size()) {
            return readBinaryStl(path, contents);
        }
    }

    fail(path, "file is neither a recognized ASCII nor binary STL");
}

}  // namespace mesh
