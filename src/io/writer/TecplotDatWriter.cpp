#include "TecplotDat.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("TecplotDatWriter: " + path + ": " + message);
}

// Buffered text output; std::to_chars keeps the formatting fast and
// locale independent.
class Buffer {
public:
    explicit Buffer(std::ofstream& out) : out_(out) {
        data_.reserve(kCapacity + 64);
    }
    ~Buffer() {
        flush();
    }

    void text(const std::string& value) {
        data_ += value;
        maybeFlush();
    }

    void real(double value) {
        char buffer[32];
        const std::to_chars_result r = std::to_chars(
            buffer, buffer + sizeof(buffer), value, std::chars_format::general, 17
        );
        data_.append(buffer, r.ptr);
        separator();
    }

    void integer(long long value) {
        char buffer[24];
        const std::to_chars_result r = std::to_chars(buffer, buffer + sizeof(buffer), value);
        data_.append(buffer, r.ptr);
        separator();
    }

    // Ends the current line.
    void newline() {
        if (column_ != 0) {
            data_.back() = '\n';
            column_ = 0;
        }
        maybeFlush();
    }

    void flush() {
        out_.write(data_.data(), static_cast<std::streamsize>(data_.size()));
        data_.clear();
    }

private:
    static constexpr std::size_t kCapacity = 1u << 22;
    static constexpr int kPerLine = 8;

    void separator() {
        if (++column_ == kPerLine) {
            data_ += '\n';
            column_ = 0;
        } else {
            data_ += ' ';
        }
        maybeFlush();
    }

    void maybeFlush() {
        if (data_.size() >= kCapacity) {
            flush();
        }
    }

    std::ofstream& out_;
    std::string data_;
    int column_ = 0;
};

void writeValues(Buffer& buffer, const std::vector<double>& values) {
    for (const double v : values) {
        if (v == std::trunc(v) && std::fabs(v) < 9.0e15) {
            buffer.integer(static_cast<long long>(v));
        } else {
            buffer.real(v);
        }
    }
    buffer.newline();
}

std::string quoted(const std::string& value) {
    if (value.find('"') != std::string::npos) {
        throw std::invalid_argument("TecplotDatWriter: names must not contain '\"'");
    }
    return "\"" + value + "\"";
}

}  // namespace

std::uint64_t writeTecplotDat(const std::string& path, const TecplotZone& zone) {
    const std::size_t nodes = zone.nodeCount();
    const std::size_t elements = zone.elementCount();
    if (zone.points.size() % 3 != 0 || zone.connectivity.size() % 8 != 0) {
        fail(path, "points must be triples and connectivity must hold 8 ids per element");
    }
    if (nodes == 0 || elements == 0) {
        fail(path, "the zone has no nodes or no elements");
    }
    if (zone.pointVariableNames.size() != zone.pointVariables.size() ||
        zone.cellVariableNames.size() != zone.cellVariables.size()) {
        fail(path, "variable names and values do not match");
    }
    for (const std::vector<double>& v : zone.pointVariables) {
        if (v.size() != nodes) fail(path, "a point variable has the wrong size");
    }
    for (const std::vector<double>& v : zone.cellVariables) {
        if (v.size() != elements) fail(path, "a cell variable has the wrong size");
    }
    for (const std::int32_t id : zone.connectivity) {
        if (id < 0 || static_cast<std::size_t>(id) >= nodes) {
            fail(path, "connectivity references a missing node");
        }
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        fail(path, "cannot open the file");
    }
    {
        Buffer buffer(out);
        std::string header = "TITLE = " + quoted(zone.title.empty() ? "MeshRefineCUDA" : zone.title) + "\n";
        header += "VARIABLES = \"X\" \"Y\" \"Z\"";
        for (const std::string& name : zone.pointVariableNames) header += " " + quoted(name);
        for (const std::string& name : zone.cellVariableNames) header += " " + quoted(name);
        header += "\nZONE T=" + quoted(zone.zoneName.empty() ? "volume" : zone.zoneName) +
                  ", NODES=" + std::to_string(nodes) + ", ELEMENTS=" + std::to_string(elements) +
                  ", DATAPACKING=BLOCK, ZONETYPE=FEBRICK";
        if (!zone.cellVariableNames.empty()) {
            const std::size_t first = 4 + zone.pointVariableNames.size();
            const std::size_t last = first + zone.cellVariableNames.size() - 1;
            header += ", VARLOCATION=([" + std::to_string(first) +
                      (last > first ? "-" + std::to_string(last) : "") + "]=CELLCENTERED)";
        }
        header += "\n";
        buffer.text(header);

        for (int a = 0; a < 3; ++a) {
            for (std::size_t i = 0; i < nodes; ++i) {
                buffer.real(zone.points[3 * i + a]);
            }
            buffer.newline();
        }
        for (const std::vector<double>& v : zone.pointVariables) {
            for (const double value : v) buffer.real(value);
            buffer.newline();
        }
        for (const std::vector<double>& v : zone.cellVariables) {
            writeValues(buffer, v);
        }
        for (std::size_t e = 0; e < elements; ++e) {
            for (int k = 0; k < 8; ++k) {
                buffer.integer(static_cast<long long>(zone.connectivity[8 * e + k]) + 1);
            }
        }
        buffer.newline();
    }
    out.flush();
    if (!out) {
        fail(path, "write failed");
    }
    return static_cast<std::uint64_t>(out.tellp());
}

}  // namespace mesh
