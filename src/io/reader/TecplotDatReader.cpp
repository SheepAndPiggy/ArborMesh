#include "TecplotDat.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("TecplotDatReader: " + path + ": " + message);
}

std::string upper(std::string_view value) {
    std::string out(value);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return out;
}

bool isSpace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',';
}

// Whole-file tokenizer for the numeric data that follows a zone header.
class Scanner {
public:
    Scanner(const std::string& text, std::size_t position, const std::string& path)
        : text_(text), position_(position), path_(path) {
    }

    double number() {
        skip();
        if (position_ >= text_.size()) {
            fail(path_, "unexpected end of file while reading data");
        }
        const char* begin = text_.data() + position_;
        char* end = nullptr;
        errno = 0;
        const double value = std::strtod(begin, &end);
        if (end == begin) {
            fail(path_, "expected a number near byte " + std::to_string(position_));
        }
        // Tecplot repeat syntax "n*value".
        if (*end == '*') {
            const long count = std::strtol(begin, nullptr, 10);
            const char* valueBegin = end + 1;
            char* valueEnd = nullptr;
            const double repeated = std::strtod(valueBegin, &valueEnd);
            if (valueEnd == valueBegin || count <= 0) {
                fail(path_, "malformed repeat value near byte " + std::to_string(position_));
            }
            pendingValue_ = repeated;
            pendingCount_ = count - 1;
            position_ = static_cast<std::size_t>(valueEnd - text_.data());
            return repeated;
        }
        position_ = static_cast<std::size_t>(end - text_.data());
        return value;
    }

    double next() {
        if (pendingCount_ > 0) {
            --pendingCount_;
            return pendingValue_;
        }
        return number();
    }

    std::size_t position() const noexcept {
        return position_;
    }

private:
    void skip() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (isSpace(c)) {
                ++position_;
            } else if (c == '#') {
                while (position_ < text_.size() && text_[position_] != '\n') ++position_;
            } else {
                break;
            }
        }
    }

    const std::string& text_;
    std::size_t position_;
    const std::string& path_;
    double pendingValue_ = 0.0;
    long pendingCount_ = 0;
};

// Reads the header keyword list starting at `position`. A header record is
// a sequence of KEY=VALUE items that ends before the first token that is a
// number (the data) or the next TITLE/VARIABLES/ZONE record.
struct Header {
    std::vector<std::pair<std::string, std::string>> items;
};

std::size_t skipBlank(const std::string& text, std::size_t p) {
    while (p < text.size()) {
        if (isSpace(text[p])) {
            ++p;
        } else if (text[p] == '#') {
            while (p < text.size() && text[p] != '\n') ++p;
        } else {
            break;
        }
    }
    return p;
}

bool startsNumber(char c) {
    return std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' || c == '.';
}

// Value: quoted string, parenthesized list, or a bare word.
std::string readValue(const std::string& text, std::size_t& p, const std::string& path) {
    p = skipBlank(text, p);
    if (p >= text.size()) fail(path, "unexpected end of header");
    if (text[p] == '"') {
        const std::size_t end = text.find('"', p + 1);
        if (end == std::string::npos) fail(path, "unterminated string");
        std::string value = text.substr(p + 1, end - p - 1);
        p = end + 1;
        return value;
    }
    if (text[p] == '(') {
        int depth = 0;
        const std::size_t begin = p;
        while (p < text.size()) {
            if (text[p] == '(') ++depth;
            if (text[p] == ')' && --depth == 0) break;
            ++p;
        }
        if (p >= text.size()) fail(path, "unterminated parenthesis");
        ++p;
        return text.substr(begin, p - begin);
    }
    const std::size_t begin = p;
    while (p < text.size() && !isSpace(text[p]) && text[p] != '=') ++p;
    return text.substr(begin, p - begin);
}

// Parses "KEY = value" items until the data starts.
Header readZoneHeader(const std::string& text, std::size_t& p, const std::string& path) {
    Header header;
    while (true) {
        p = skipBlank(text, p);
        if (p >= text.size() || startsNumber(text[p])) {
            return header;
        }
        const std::size_t begin = p;
        while (p < text.size() && !isSpace(text[p]) && text[p] != '=') ++p;
        const std::string key = upper(text.substr(begin, p - begin));
        if (key == "ZONE" || key == "TITLE" || key == "VARIABLES" || key == "TEXT" || key == "GEOMETRY") {
            p = begin;
            return header;
        }
        p = skipBlank(text, p);
        if (p >= text.size() || text[p] != '=') {
            fail(path, "expected '=' after " + key + " in a zone header");
        }
        ++p;
        header.items.emplace_back(key, readValue(text, p, path));
    }
}

const std::string* find(const Header& header, std::initializer_list<const char*> keys) {
    for (const auto& item : header.items) {
        for (const char* key : keys) {
            if (item.first == key) return &item.second;
        }
    }
    return nullptr;
}

// "([4-6,8]=CELLCENTERED, [1-3]=NODAL)" -> per-variable cell flags (1-based).
std::vector<bool> parseVarLocation(const std::string& value, std::size_t variables, const std::string& path) {
    std::vector<bool> cell(variables, false);
    std::size_t p = 0;
    while ((p = value.find('[', p)) != std::string::npos) {
        const std::size_t close = value.find(']', p);
        const std::size_t eq = value.find('=', close);
        if (close == std::string::npos || eq == std::string::npos) {
            fail(path, "malformed VARLOCATION");
        }
        std::size_t end = eq + 1;
        while (end < value.size() && (std::isalpha(static_cast<unsigned char>(value[end])) || value[end] == ' ')) ++end;
        const std::string location = upper(value.substr(eq + 1, end - eq - 1));
        const bool isCell = location.find("CELLCENTERED") != std::string::npos;
        std::stringstream list(value.substr(p + 1, close - p - 1));
        std::string item;
        while (std::getline(list, item, ',')) {
            const std::size_t dash = item.find('-');
            const long first = std::stol(item.substr(0, dash));
            const long last = dash == std::string::npos ? first : std::stol(item.substr(dash + 1));
            for (long v = first; v <= last; ++v) {
                if (v < 1 || static_cast<std::size_t>(v) > variables) fail(path, "VARLOCATION index out of range");
                cell[static_cast<std::size_t>(v - 1)] = isCell;
            }
        }
        p = close;
    }
    return cell;
}

}  // namespace

int TecplotZone::pointVariable(const std::string& name) const {
    for (std::size_t i = 0; i < pointVariableNames.size(); ++i) {
        if (upper(pointVariableNames[i]) == upper(name)) return static_cast<int>(i);
    }
    return -1;
}

int TecplotZone::cellVariable(const std::string& name) const {
    for (std::size_t i = 0; i < cellVariableNames.size(); ++i) {
        if (upper(cellVariableNames[i]) == upper(name)) return static_cast<int>(i);
    }
    return -1;
}

TecplotZone readTecplotDat(const std::string& path, const std::string& zoneName) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail(path, "cannot open the file");
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::string title;
    std::vector<std::string> variables;
    std::size_t p = 0;
    while (true) {
        p = skipBlank(text, p);
        if (p >= text.size()) {
            fail(path, zoneName.empty() ? "no FEBRICK zone found" : "zone '" + zoneName + "' not found");
        }
        const std::size_t begin = p;
        while (p < text.size() && !isSpace(text[p]) && text[p] != '=') ++p;
        const std::string key = upper(text.substr(begin, p - begin));
        if (key == "TITLE") {
            p = skipBlank(text, p);
            if (p < text.size() && text[p] == '=') ++p;
            title = readValue(text, p, path);
            continue;
        }
        if (key == "VARIABLES") {
            p = skipBlank(text, p);
            if (p < text.size() && text[p] == '=') ++p;
            variables.clear();
            while (true) {
                p = skipBlank(text, p);
                if (p >= text.size() || text[p] != '"') break;
                variables.push_back(readValue(text, p, path));
            }
            if (variables.empty()) fail(path, "VARIABLES lists no quoted names");
            continue;
        }
        if (key != "ZONE") {
            fail(path, "unexpected token '" + text.substr(begin, p - begin) + "'");
        }
        if (variables.size() < 3) {
            fail(path, "VARIABLES must start with the three coordinates");
        }
        const Header header = readZoneHeader(text, p, path);
        const std::string* nodesValue = find(header, {"NODES", "N"});
        const std::string* elementsValue = find(header, {"ELEMENTS", "E"});
        const std::string* typeValue = find(header, {"ZONETYPE", "ET"});
        const std::string* packingValue = find(header, {"DATAPACKING", "F"});
        const std::string* nameValue = find(header, {"T"});
        const std::string name = nameValue ? *nameValue : "";
        const std::string type = typeValue ? upper(*typeValue) : "";
        const bool brick = type == "FEBRICK" || type == "BRICK";
        if (!nodesValue || !elementsValue || !brick) {
            fail(path, "only FEBRICK zones are supported (zone '" + name + "')");
        }
        const std::size_t nodes = std::stoull(*nodesValue);
        const std::size_t elements = std::stoull(*elementsValue);
        std::string packing = packingValue ? upper(*packingValue) : "POINT";
        if (packing == "FEPOINT") packing = "POINT";
        if (packing == "FEBLOCK") packing = "BLOCK";
        std::vector<bool> cellCentered(variables.size(), false);
        if (const std::string* location = find(header, {"VARLOCATION"})) {
            cellCentered = parseVarLocation(*location, variables.size(), path);
        }
        for (int a = 0; a < 3; ++a) {
            if (cellCentered[static_cast<std::size_t>(a)]) fail(path, "coordinates must be nodal");
        }

        TecplotZone zone;
        zone.title = title;
        zone.zoneName = name;
        zone.points.resize(3 * nodes);
        for (std::size_t v = 3; v < variables.size(); ++v) {
            if (cellCentered[v]) {
                zone.cellVariableNames.push_back(variables[v]);
                zone.cellVariables.emplace_back(elements);
            } else {
                zone.pointVariableNames.push_back(variables[v]);
                zone.pointVariables.emplace_back(nodes);
            }
        }

        Scanner scan(text, p, path);
        if (packing == "BLOCK") {
            std::size_t pointIndex = 0;
            std::size_t cellIndex = 0;
            for (std::size_t v = 0; v < variables.size(); ++v) {
                if (v < 3) {
                    for (std::size_t i = 0; i < nodes; ++i) zone.points[3 * i + v] = scan.next();
                } else if (cellCentered[v]) {
                    for (double& x : zone.cellVariables[cellIndex]) x = scan.next();
                    ++cellIndex;
                } else {
                    for (double& x : zone.pointVariables[pointIndex]) x = scan.next();
                    ++pointIndex;
                }
            }
        } else if (packing == "POINT") {
            for (std::size_t v = 3; v < variables.size(); ++v) {
                if (cellCentered[v]) fail(path, "POINT packing cannot hold cell-centered variables");
            }
            for (std::size_t i = 0; i < nodes; ++i) {
                for (int a = 0; a < 3; ++a) zone.points[3 * i + a] = scan.next();
                for (std::vector<double>& values : zone.pointVariables) values[i] = scan.next();
            }
        } else {
            fail(path, "unsupported DATAPACKING " + packing);
        }
        zone.connectivity.resize(8 * elements);
        for (std::int32_t& id : zone.connectivity) {
            const double value = scan.next();
            if (value < 1.0 || value > static_cast<double>(nodes) || value != static_cast<double>(static_cast<long long>(value))) {
                fail(path, "element connectivity holds an invalid node id");
            }
            id = static_cast<std::int32_t>(value) - 1;
        }
        p = scan.position();
        if (zoneName.empty() || name == zoneName) {
            return zone;
        }
    }
}

}  // namespace mesh
