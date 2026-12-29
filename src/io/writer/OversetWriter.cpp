#include "Overset.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace overset {
namespace {

struct Counts {
    std::size_t points;
    std::size_t cells;
    std::size_t indices;
    bool distance;
};

Counts validate(const Background& bg, const std::vector<Block>& blocks) {
    const auto& data = bg.mesh.data();
    Counts result{bg.mesh.pointCount(), bg.mesh.cellCount(), data.connectivity.size(),
                  bg.mesh.empty() || bg.mesh.hasPointDistance()};
    if (bg.topBlock.size() != result.cells ||
        (!blocks.empty() && std::any_of(bg.topBlock.begin(), bg.topBlock.end(),
                    [&](auto id) { return id > blocks.size(); }))) {
        throw std::invalid_argument("Overset: invalid background block indices");
    }
    for (const auto& block : blocks) {
        const auto& v = block.volume;
        if (v.types.empty() || v.offsets.size() != v.types.size() + 1 ||
            v.offsets.front() != 0 || v.offsets.back() != v.connectivity.size()) {
            throw std::invalid_argument("Overset: inconsistent volume arrays");
        }
        for (std::size_t i = 0; i < v.types.size(); ++i) {
            const auto type = v.types[i];
            const unsigned count = type == 10 ? 4 : type == 12 ? 8 : type == 24 ? 10 : type == 29 ? 27 : 0;
            if (!count || v.offsets[i + 1] < v.offsets[i] ||
                v.offsets[i + 1] - v.offsets[i] != count) {
                throw std::invalid_argument("Overset: inconsistent volume cell type or size");
            }
        }
        for (auto id : v.connectivity) {
            if (id >= v.points.size()) {
                throw std::invalid_argument("Overset: missing volume point");
            }
        }
        if (!v.pointDistance.empty() && v.pointDistance.size() != v.points.size()) {
            throw std::invalid_argument("Overset: inconsistent volume wall distances");
        }
        result.points += v.points.size();
        result.cells += v.types.size();
        result.indices += v.connectivity.size();
        result.distance = result.distance && !v.pointDistance.empty();
    }
    if (!result.cells) throw std::invalid_argument("Overset: no cells to write");
    return result;
}

std::ofstream openOutput(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Overset: cannot open " + path.string());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out.precision(std::numeric_limits<double>::max_digits10);
    return out;
}

// Format directly into a bounded chunk, with the same precision as openOutput.
class AsciiBuffer {
public:
    explicit AsciiBuffer(std::ostream& out) : out_(&out) {}
    explicit AsciiBuffer(std::FILE* file) : file_(file) {}

    template <typename T>
    void put(T value, char separator) {
        // Leave room for a signed 64-bit integer or a double and its separator.
        if (sizeof(data_) - size_ < 32) flush();
        auto* first = data_ + size_;
        auto* last = data_ + sizeof(data_) - 1;
        std::to_chars_result result;
        if constexpr (std::is_floating_point_v<T>) {
            result = std::to_chars(first, last, value, std::chars_format::general,
                                   std::numeric_limits<double>::max_digits10);
        } else {
            result = std::to_chars(first, last, value);
        }
        if (result.ec != std::errc{}) throw std::runtime_error("Overset: cannot format value");
        *result.ptr = separator;
        size_ = result.ptr - data_ + 1;
    }

    void flush() {
        if (out_) out_->write(data_, size_);
        else if (std::fwrite(data_, 1, size_, file_) != size_)
            throw std::runtime_error("Overset: cannot write donor CSV");
        size_ = 0;
    }

private:
    std::ostream* out_ = nullptr;
    std::FILE* file_ = nullptr;
    char data_[65536];
    std::size_t size_ = 0;
};

// Generate rebased indices and cell fields in bounded chunks, without building
// a second copy of the combined mesh.
template <typename T, typename Get>
void values(std::ostream& out, bool ascii, std::size_t count, Get get) {
    if (ascii) {
        AsciiBuffer buffer(out);
        for (std::size_t i = 0; i < count; ++i) {
            buffer.put(get(i), i % 8 == 7 || i + 1 == count ? '\n' : ' ');
        }
        buffer.flush();
        return;
    }
    std::array<T, 8192> buffer;
    for (std::size_t start = 0; start < count; start += buffer.size()) {
        const auto size = std::min(count - start, buffer.size());
        for (std::size_t i = 0; i < size; ++i) buffer[i] = get(start + i);
        out.write(reinterpret_cast<const char*>(buffer.data()), size * sizeof(T));
    }
}

template <typename T>
void arrayValues(std::ostream& out, bool ascii, const std::vector<T>& data) {
    if (data.empty()) return;
    if (!ascii) {
        out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    } else {
        values<T>(out, true, data.size(), [&](auto i) { return data[i]; });
    }
}

}  // namespace

void writeConnections(const std::filesystem::path& file, const std::vector<Connection>& links) {
    // Keep exclusive creation even on platforms without C++23 ios::noreplace.
    std::unique_ptr<std::FILE, decltype(&std::fclose)> out(std::fopen(file.c_str(), "wx"), std::fclose);
    if (!out) throw std::runtime_error("cannot create new donor CSV: " + file.string());
    std::fputs("receiver,side,donor\n", out.get());
    AsciiBuffer buffer(out.get());
    for (const auto& link : links) {
        buffer.put(link.receiver.cell, ',');
        buffer.put(link.receiver.side, ',');
        buffer.put(link.donor, '\n');
    }
    buffer.flush();
    const bool error = std::ferror(out.get());
    if (std::fclose(out.release()) || error) throw std::runtime_error("cannot write " + file.string());
}

void writeVtu(const std::filesystem::path& path, const Background& bg,
              const std::vector<Block>& blocks, bool ascii) {
    writeVtu(path,bg,blocks,ascii,{});
}

void writeVtu(const std::filesystem::path& path, const Background& bg,
              const std::vector<Block>& blocks, bool ascii, const std::vector<double>& targets) {
    static_assert(std::endian::native == std::endian::little);
    const auto totals = validate(bg, blocks);
    if (!targets.empty() && targets.size()!=totals.cells) throw std::invalid_argument("wrong target count");
    const auto& data = bg.mesh.data();
    auto out = openOutput(path);
    std::uint64_t offset = 0;
    std::vector<std::function<void()>> payload;
    const auto array = [&](const char* type, const char* name, int components,
                           std::uint64_t bytes, auto write) {
        out << "        <DataArray type=\"" << type << "\" Name=\"" << name
            << "\" NumberOfComponents=\"" << components << "\"";
        if (ascii) {
            out << " format=\"ascii\">\n";
            write();
            out << "        </DataArray>\n";
        } else {
            out << " format=\"appended\" offset=\"" << offset << "\"/>\n";
            offset += sizeof(bytes) + bytes;
            payload.emplace_back([&out, bytes, write] {
                out.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
                write();
            });
        }
    };

    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" "
           "header_type=\"UInt64\">\n  <UnstructuredGrid>\n"
        << "    <Piece NumberOfPoints=\"" << totals.points << "\" NumberOfCells=\""
        << totals.cells << "\">\n      <Points>\n";
    array("Float64", "Points", 3, totals.points * 3 * sizeof(double), [&] {
        if (ascii) {
            AsciiBuffer buffer(out);
            for (std::size_t i = 0; i < data.points.size(); i += 3) {
                buffer.put(data.points[i], ' ');
                buffer.put(data.points[i + 1], ' ');
                buffer.put(data.points[i + 2], '\n');
            }
            buffer.flush();
        } else {
            arrayValues(out, false, data.points);
        }
        for (const auto& block : blocks) {
            const auto& points = block.volume.points;
            if (ascii) {
                AsciiBuffer buffer(out);
                for (const auto& p : points) {
                    buffer.put(p.x, ' ');
                    buffer.put(p.y, ' ');
                    buffer.put(p.z, '\n');
                }
                buffer.flush();
            } else {
                static_assert(sizeof(mesh::Vec3d) == 3 * sizeof(double));
                out.write(reinterpret_cast<const char*>(points.data()), points.size() * sizeof(mesh::Vec3d));
            }
        }
    });
    out << "      </Points>\n      <Cells>\n";
    // Write the background connectivity directly whenever the combined point
    // range still fits in its native Int32 representation.
    const bool wide = totals.points > std::numeric_limits<std::int32_t>::max();
    array(wide ? "Int64" : "Int32", "connectivity", 1, totals.indices * (wide ? 8 : 4), [&] {
        if (wide) {
            values<std::int64_t>(out, ascii, data.connectivity.size(), [&](auto i) {
                return data.connectivity[i];
            });
        } else {
            arrayValues(out, ascii, data.connectivity);
        }
        auto base = bg.mesh.pointCount();
        for (const auto& block : blocks) {
            const auto& v = block.volume;
            const auto index = [&](auto i) { return base + v.connectivity[i]; };
            if (ascii) {
                AsciiBuffer buffer(out);
                for (std::size_t i = 0; i < v.types.size(); ++i) {
                    for (auto j = v.offsets[i]; j < v.offsets[i + 1]; ++j) {
                        buffer.put(index(j), j + 1 == v.offsets[i + 1] ? '\n' : ' ');
                    }
                }
                buffer.flush();
            } else if (wide) {
                values<std::int64_t>(out, false, v.connectivity.size(), index);
            } else {
                values<std::int32_t>(out, false, v.connectivity.size(), index);
            }
            base += v.points.size();
        }
    });
    array("Int64", "offsets", 1, totals.cells * sizeof(std::int64_t), [&] {
        values<std::int64_t>(out, ascii, bg.mesh.cellCount(), [](auto i) { return 8 * (i + 1); });
        auto base = data.connectivity.size();
        for (const auto& block : blocks) {
            const auto& v = block.volume;
            values<std::int64_t>(out, ascii, v.types.size(), [&](auto i) {
                return base + v.offsets[i + 1];
            });
            base += v.connectivity.size();
        }
    });
    array("UInt8", "types", 1, totals.cells, [&] {
        values<std::uint8_t>(out, ascii, bg.mesh.cellCount(), [](auto) { return 12; });
        for (const auto& block : blocks) arrayValues(out, ascii, block.volume.types);
    });
    out << "      </Cells>\n";
    if (totals.distance) {
        out << "      <PointData Scalars=\"wall_distance\">\n";
        array("Float64", "wall_distance", 1, totals.points * sizeof(double), [&] {
            arrayValues(out, ascii, data.pointDistance);
            for (const auto& block : blocks) arrayValues(out, ascii, block.volume.pointDistance);
        });
        out << "      </PointData>\n";
    }
    out << "      <CellData Scalars=\"overset_state\">\n";
    const auto nearWallCells = totals.cells - bg.mesh.cellCount();
    array("UInt8", "level", 1, totals.cells, [&] {
        arrayValues(out, ascii, data.level);
        values<std::uint8_t>(out, ascii, nearWallCells, [](auto) { return 0; });
    });
    array("UInt8", "overset_state", 1, totals.cells, [&] {
        values<std::uint8_t>(out, ascii, bg.mesh.cellCount(), [&](auto i) {
            return bg.topBlock[i] ? 2 : 1;
        });
        values<std::uint8_t>(out, ascii, nearWallCells, [](auto) { return 3; });
    });
    array("UInt32", "block_id", 1, totals.cells * sizeof(std::uint32_t), [&] {
        arrayValues(out, ascii, bg.topBlock);
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            values<std::uint32_t>(out, ascii, blocks[b].volume.types.size(), [&](auto) { return b + 1; });
        }
    });
    if (!targets.empty()) array("Float64","target_size",1,totals.cells*sizeof(double),[&] {
        arrayValues(out,ascii,targets);
    });
    out << "      </CellData>\n    </Piece>\n  </UnstructuredGrid>\n";
    if (!ascii) {
        out << "  <AppendedData encoding=\"raw\">\n_";
        for (const auto& write : payload) write();
        out << "\n  </AppendedData>\n";
    }
    out << "</VTKFile>\n";
    out.close();
}

void writeTecplot(const std::filesystem::path& path, const Background& bg,
                  const std::vector<Block>& blocks) {
    const auto totals = validate(bg, blocks);
    auto out = openOutput(path);
    out << "TITLE = \"ArborMesh Overset\"\nVARIABLES = \"X\" \"Y\" \"Z\"";
    if (totals.distance) out << " \"wall_distance\"";
    out << " \"level\" \"overset_state\" \"block_id\"\n";
    const auto zone = [&](const std::string& name, std::size_t nodes, std::size_t cells, bool hex) {
        out << "ZONE T=\"" << name << "\", NODES=" << nodes << ", ELEMENTS=" << cells
            << ", DATAPACKING=BLOCK, ZONETYPE=" << (hex ? "FEBRICK" : "FETETRAHEDRON")
            << ", VARLOCATION=([" << (totals.distance ? "5-7" : "4-6") << "]=CELLCENTERED)\n";
    };

    if (!bg.mesh.empty()) {
        const auto& data = bg.mesh.data();
        zone("background", bg.mesh.pointCount(), bg.mesh.cellCount(), true);
        for (int a = 0; a < 3; ++a) {
            values<double>(out, true, bg.mesh.pointCount(), [&](auto i) { return data.points[3*i + a]; });
        }
        if (totals.distance) arrayValues(out, true, data.pointDistance);
        arrayValues(out, true, data.level);
        values<int>(out, true, bg.mesh.cellCount(), [&](auto i) { return bg.topBlock[i] ? 2 : 1; });
        arrayValues(out, true, bg.topBlock);
        values<std::int64_t>(out, true, data.connectivity.size(), [&](auto i) {
            return data.connectivity[i] + 1;
        });
    }

    // Tecplot FEBRICK and FETETRAHEDRON are linear. Compact the corner nodes
    // separately for each shape and block. VTU retains all high-order nodes.
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        const auto& v = blocks[b].volume;
        for (bool hex : {true, false}) {
            const auto matches = [hex](auto type) { return (type == 12 || type == 29) == hex; };
            const auto cells = std::count_if(v.types.begin(), v.types.end(), matches);
            if (!cells) continue;
            const auto corners = hex ? 8 : 4;
            std::vector<std::uint32_t> ids(v.points.size(), 0);
            std::vector<std::uint32_t> nodes;
            for (std::size_t i = 0; i < v.types.size(); ++i) {
                if (!matches(v.types[i])) continue;
                for (int j = 0; j < corners; ++j) {
                    const auto id = v.connectivity[v.offsets[i] + j];
                    if (!ids[id]) {
                        nodes.push_back(id);
                        ids[id] = nodes.size();
                    }
                }
            }
            zone("near_wall_" + std::to_string(b + 1) + (hex ? "_hex" : "_tet"),
                 nodes.size(), cells, hex);
            for (int a = 0; a < 3; ++a) {
                values<double>(out, true, nodes.size(), [&](auto i) {
                    const auto& p = v.points[nodes[i]];
                    return a == 0 ? p.x : a == 1 ? p.y : p.z;
                });
            }
            if (totals.distance) {
                values<double>(out, true, nodes.size(), [&](auto i) { return v.pointDistance[nodes[i]]; });
            }
            values<int>(out, true, cells, [](auto) { return 0; });
            values<int>(out, true, cells, [](auto) { return 3; });
            values<int>(out, true, cells, [&](auto) { return b + 1; });
            for (std::size_t i = 0; i < v.types.size(); ++i) {
                if (!matches(v.types[i])) continue;
                for (int j = 0; j < corners; ++j) {
                    out << ids[v.connectivity[v.offsets[i] + j]] << (j + 1 == corners ? '\n' : ' ');
                }
            }
        }
    }
    out.close();
}

}  // namespace overset
