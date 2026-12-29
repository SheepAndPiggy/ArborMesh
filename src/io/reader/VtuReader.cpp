#include "VtuReader.hpp"
#include "Overset.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef ARBORMESH_HAVE_ZLIB
#include <zlib.h>
#endif

namespace mesh {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& message) {
    throw std::runtime_error("VtuReader: " + path + ": " + message);
}

std::string_view trim(std::string_view value) {
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.front())) != 0) {
        value.remove_prefix(1);
    }
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.back())) != 0) {
        value.remove_suffix(1);
    }
    return value;
}

std::string toLower(std::string_view value) {
    std::string result(value);
    std::transform(
        result.begin(),
        result.end(),
        result.begin(),
        [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        }
    );
    return result;
}

std::string normalizedIdentifier(std::string_view value) {
    std::string result;
    result.reserve(value.size());
    for (const unsigned char character : value) {
        if (std::isalnum(character) != 0) {
            result.push_back(static_cast<char>(std::tolower(character)));
        }
    }
    return result;
}

std::string_view localName(std::string_view name) {
    const std::size_t separator = name.rfind(':');
    if (separator == std::string_view::npos) {
        return name;
    }
    return name.substr(separator + 1);
}

std::string decodeXmlEntities(std::string_view value) {
    std::string result;
    result.reserve(value.size());

    for (std::size_t index = 0; index < value.size();) {
        if (value[index] != '&') {
            result.push_back(value[index]);
            ++index;
            continue;
        }

        const std::size_t semicolon = value.find(';', index + 1);
        if (semicolon == std::string_view::npos) {
            result.push_back(value[index]);
            ++index;
            continue;
        }

        const std::string_view entity =
            value.substr(index + 1, semicolon - index - 1);
        if (entity == "amp") {
            result.push_back('&');
        } else if (entity == "lt") {
            result.push_back('<');
        } else if (entity == "gt") {
            result.push_back('>');
        } else if (entity == "quot") {
            result.push_back('"');
        } else if (entity == "apos") {
            result.push_back('\'');
        } else {
            result.append(value.substr(index, semicolon - index + 1));
        }
        index = semicolon + 1;
    }

    return result;
}

struct XmlNode {
    std::string name;
    std::unordered_map<std::string, std::string> attributes;
    // The input file outlives the parsed document. Most arrays are one span.
    std::vector<std::string_view> text;
    std::vector<XmlNode> children;

    std::string_view content(std::string& joined) const {
        if (text.size() == 1) return text.front();
        // Comments and CDATA may split a number or a Base64 quartet.
        for (auto part : text) joined.append(part);
        return joined;
    }
};

const std::string* findAttribute(const XmlNode& node, std::string_view name) {
    const auto iterator = node.attributes.find(std::string(name));
    if (iterator == node.attributes.end()) {
        return nullptr;
    }
    return &iterator->second;
}

std::string attributeOr(
    const XmlNode& node,
    std::string_view name,
    std::string defaultValue = {}
) {
    const std::string* value = findAttribute(node, name);
    return value == nullptr ? std::move(defaultValue) : *value;
}

const XmlNode* findChild(const XmlNode& node, std::string_view name) {
    for (const XmlNode& child : node.children) {
        if (localName(child.name) == name) {
            return &child;
        }
    }
    return nullptr;
}

class XmlParser {
public:
    XmlParser(std::string_view text, const std::string& path)
        : text_(text), path_(path) {
    }

    XmlNode parseDocument() {
        if (text_.substr(0, 3) ==
            std::string_view("\xEF\xBB\xBF", 3)) {
            position_ = 3;
        }
        skipMiscellaneous();
        if (position_ >= text_.size() || text_[position_] != '<') {
            fail(path_, "XML root element was not found");
        }

        XmlNode root = parseElement();
        skipMiscellaneous();
        return root;
    }

    bool hasAppendedData() const noexcept {
        return hasAppendedData_;
    }

    std::string_view appendedData() const noexcept {
        if (!hasAppendedData_) {
            return {};
        }
        return text_.substr(
            appendedDataBegin_,
            appendedDataEnd_ - appendedDataBegin_
        );
    }

private:
    std::string_view text_;
    const std::string& path_;
    std::size_t position_ = 0;
    std::size_t appendedDataBegin_ = 0;
    std::size_t appendedDataEnd_ = 0;
    bool hasAppendedData_ = false;

    bool startsWith(std::string_view token) const {
        return text_.substr(position_, token.size()) == token;
    }

    void skipWhitespace() {
        while (position_ < text_.size() &&
               std::isspace(
                   static_cast<unsigned char>(text_[position_])
               ) != 0) {
            ++position_;
        }
    }

    void skipUntil(std::string_view terminator, std::string_view description) {
        const std::size_t end = text_.find(terminator, position_);
        if (end == std::string_view::npos) {
            fail(path_, "unterminated " + std::string(description));
        }
        position_ = end + terminator.size();
    }

    void skipMiscellaneous() {
        for (;;) {
            skipWhitespace();
            if (startsWith("<?")) {
                skipUntil("?>", "processing instruction");
            } else if (startsWith("<!--")) {
                skipUntil("-->", "XML comment");
            } else if (startsWith("<!")) {
                skipUntil(">", "XML declaration");
            } else {
                return;
            }
        }
    }

    std::string_view readName() {
        const std::size_t begin = position_;
        while (position_ < text_.size()) {
            const unsigned char character =
                static_cast<unsigned char>(text_[position_]);
            if (std::isalnum(character) == 0 && character != '_' &&
                character != '-' && character != ':' && character != '.') {
                break;
            }
            ++position_;
        }

        if (position_ == begin) {
            fail(path_, "invalid XML name at byte " +
                std::to_string(position_));
        }
        return text_.substr(begin, position_ - begin);
    }

    std::string readQuotedValue() {
        if (position_ >= text_.size() ||
            (text_[position_] != '"' && text_[position_] != '\'')) {
            fail(path_, "XML attribute value is not quoted at byte " +
                std::to_string(position_));
        }

        const char quote = text_[position_++];
        const std::size_t begin = position_;
        const std::size_t end = text_.find(quote, position_);
        if (end == std::string_view::npos) {
            fail(path_, "unterminated XML attribute at byte " +
                std::to_string(begin));
        }

        position_ = end + 1;
        return decodeXmlEntities(text_.substr(begin, end - begin));
    }

    XmlNode parseElement() {
        if (position_ >= text_.size() || text_[position_] != '<') {
            fail(path_, "expected '<' at byte " + std::to_string(position_));
        }
        ++position_;

        XmlNode node;
        node.name = std::string(readName());

        bool selfClosing = false;
        bool startTagClosed = false;
        while (!startTagClosed) {
            skipWhitespace();
            if (position_ >= text_.size()) {
                fail(path_, "unterminated start tag for " + node.name);
            }

            if (startsWith("/>")) {
                position_ += 2;
                selfClosing = true;
                startTagClosed = true;
                continue;
            }
            if (text_[position_] == '>') {
                ++position_;
                startTagClosed = true;
                continue;
            }

            const std::string name(readName());
            skipWhitespace();
            if (position_ >= text_.size() || text_[position_] != '=') {
                fail(path_, "missing '=' after XML attribute " + name);
            }
            ++position_;
            skipWhitespace();
            node.attributes[name] = readQuotedValue();
        }

        if (localName(node.name) == "AppendedData") {
            const std::size_t closing = text_.rfind("</AppendedData");
            if (closing == std::string_view::npos || closing < position_) {
                fail(path_, "closing </AppendedData> tag was not found");
            }

            std::size_t dataBegin = position_;
            while (dataBegin < closing &&
                   std::isspace(
                       static_cast<unsigned char>(text_[dataBegin])
                   ) != 0) {
                ++dataBegin;
            }
            if (dataBegin >= closing || text_[dataBegin] != '_') {
                fail(path_, "AppendedData is missing its leading '_' marker");
            }

            appendedDataBegin_ = dataBegin + 1;
            appendedDataEnd_ = closing;
            hasAppendedData_ = true;

            const std::size_t closingEnd = text_.find('>', closing);
            if (closingEnd == std::string_view::npos) {
                fail(path_, "unterminated </AppendedData> tag");
            }
            position_ = closingEnd + 1;
            return node;
        }

        if (selfClosing) {
            return node;
        }

        while (position_ < text_.size()) {
            if (startsWith("</")) {
                position_ += 2;
                const std::string_view endName = readName();
                if (localName(endName) != localName(node.name)) {
                    fail(
                        path_,
                        "mismatched XML end tag: expected " + node.name +
                        ", found " + std::string(endName)
                    );
                }
                skipWhitespace();
                if (position_ >= text_.size() || text_[position_] != '>') {
                    fail(path_, "unterminated closing tag for " + node.name);
                }
                ++position_;
                return node;
            }

            if (startsWith("<!--")) {
                skipUntil("-->", "XML comment");
                continue;
            }
            if (startsWith("<?")) {
                skipUntil("?>", "processing instruction");
                continue;
            }
            if (startsWith("<![CDATA[")) {
                position_ += 9;
                const std::size_t end = text_.find("]]>", position_);
                if (end == std::string_view::npos) {
                    fail(path_, "unterminated CDATA block");
                }
                node.text.push_back(text_.substr(position_, end - position_));
                position_ = end + 3;
                continue;
            }

            if (text_[position_] == '<') {
                node.children.push_back(parseElement());
                continue;
            }

            const std::size_t end = text_.find('<', position_);
            if (end == std::string_view::npos) {
                fail(path_, "unterminated element " + node.name);
            }
            node.text.push_back(text_.substr(position_, end - position_));
            position_ = end;
        }

        fail(path_, "unterminated element " + node.name);
    }
};

enum class ScalarType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
};

ScalarType parseScalarType(
    const std::string& value,
    const std::string& path,
    std::string_view context
) {
    const std::string normalized = toLower(trim(value));
    if (normalized == "int8") {
        return ScalarType::Int8;
    }
    if (normalized == "uint8") {
        return ScalarType::UInt8;
    }
    if (normalized == "int16") {
        return ScalarType::Int16;
    }
    if (normalized == "uint16") {
        return ScalarType::UInt16;
    }
    if (normalized == "int32") {
        return ScalarType::Int32;
    }
    if (normalized == "uint32") {
        return ScalarType::UInt32;
    }
    if (normalized == "int64") {
        return ScalarType::Int64;
    }
    if (normalized == "uint64") {
        return ScalarType::UInt64;
    }
    if (normalized == "float32") {
        return ScalarType::Float32;
    }
    if (normalized == "float64") {
        return ScalarType::Float64;
    }

    fail(path, "unsupported VTK scalar type '" + value + "' in " +
        std::string(context));
}

std::size_t scalarByteSize(ScalarType type) {
    switch (type) {
    case ScalarType::Int8:
    case ScalarType::UInt8:
        return 1;
    case ScalarType::Int16:
    case ScalarType::UInt16:
        return 2;
    case ScalarType::Int32:
    case ScalarType::UInt32:
    case ScalarType::Float32:
        return 4;
    case ScalarType::Int64:
    case ScalarType::UInt64:
    case ScalarType::Float64:
        return 8;
    }
    return 0;
}

template <typename T>
T readRawValue(const char* data, bool littleEndian) {
    std::array<unsigned char, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), data, sizeof(T));

    const bool hostIsLittleEndian = [] {
        const std::uint16_t value = 1;
        unsigned char byte = 0;
        std::memcpy(&byte, &value, 1);
        return byte == 1;
    }();

    if (littleEndian != hostIsLittleEndian) {
        std::reverse(bytes.begin(), bytes.end());
    }

    T value{};
    std::memcpy(&value, bytes.data(), sizeof(T));
    return value;
}

struct NumericArray {
    ScalarType type = ScalarType::Float64;
    std::size_t components = 1;
    std::vector<std::int64_t> signedValues;
    std::vector<std::uint64_t> unsignedValues;
    std::vector<double> floatingValues;

    std::size_t valueCount() const {
        return signedValues.size() + unsignedValues.size() +
            floatingValues.size();
    }
};

struct ParseContext {
    const std::string& path;
    bool littleEndian = true;
    std::size_t headerSize = 4;
    std::string_view appendedData;
    bool hasAppendedData = false;
    bool hasAsciiArrays = false;
    bool hasAppendedArrays = false;
    bool hasInlineArrays = false;
    bool appendedBase64 = false;
    bool compressed = false;
    bool legacyBlockSize = false;
    std::vector<std::uint64_t> offsets{};
};

std::uint64_t readUnsignedInteger(
    std::string_view data,
    std::size_t offset,
    std::size_t byteCount,
    bool littleEndian
) {
    std::uint64_t value = 0;
    if (littleEndian) {
        for (std::size_t index = 0; index < byteCount; ++index) {
            value |= static_cast<std::uint64_t>(
                static_cast<unsigned char>(data[offset + index])
            ) << (index * 8);
        }
    } else {
        for (std::size_t index = 0; index < byteCount; ++index) {
            value = (value << 8) |
                static_cast<unsigned char>(data[offset + index]);
        }
    }
    return value;
}

std::string_view appendedBlock(
    const ParseContext& context,
    std::uint64_t offset,
    std::string_view label
) {
    if (!context.hasAppendedData) {
        fail(context.path, std::string(label) +
            " requests appended data, but <AppendedData> is missing");
    }
    if (offset > context.appendedData.size()) {
        fail(context.path, std::string(label) +
            " has an appended-data offset outside the payload");
    }

    // Appended offsets count bytes in the file, including Base64 padding.
    const auto next = std::upper_bound(context.offsets.begin(), context.offsets.end(), offset);
    const auto end = next == context.offsets.end() ? context.appendedData.size() : *next;
    return context.appendedData.substr(offset, end - offset);
}

std::string decodeBase64(
    std::string_view encoded, const ParseContext& context, std::string_view label
) {
    static constexpr auto table = [] {
        std::array<unsigned char, 256> t{};
        t.fill(255);
        constexpr std::string_view alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (unsigned i = 0; i < alphabet.size(); ++i) t[alphabet[i]] = i;
        t['='] = 64;
        return t;
    }();
    auto invalid = [&] { fail(context.path, "invalid Base64 in " + std::string(label)); };
    std::string bytes;
    bytes.reserve(encoded.size() / 4 * 3);
    unsigned q[4], n = 0;
    bool padded = false;
    for (unsigned char c : encoded) {
        if (table[c] == 255) {
            if (std::isspace(c)) continue;
            invalid();
        }
        // Only a separately encoded VTK header can precede another packet.
        if (padded) {
            const auto width = context.headerSize;
            if (context.compressed) {
                if (bytes.size() < 3*width || bytes.size() % width ||
                    readUnsignedInteger(bytes, 0, width, context.littleEndian) != bytes.size()/width - 3)
                    invalid();
            } else if (bytes.size() != width) invalid();
            padded = false;
        }
        q[n++] = table[c];
        if (n < 4) continue;
        if (q[0] == 64 || q[1] == 64 || (q[2] == 64 && q[3] != 64)) invalid();
        bytes.push_back(static_cast<char>((q[0] << 2) | (q[1] >> 4)));
        if (q[2] != 64) bytes.push_back(static_cast<char>((q[1] << 4) | (q[2] >> 2)));
        if (q[3] != 64) bytes.push_back(static_cast<char>((q[2] << 6) | q[3]));
        padded = q[3] == 64;
        n = 0;
    }
    if (n) invalid();
    return bytes;
}

std::string_view uncompressedBlock(
    std::string_view bytes, const ParseContext& context, std::string_view label, bool encoded
) {
    if (bytes.size() < context.headerSize) {
        fail(context.path, std::string(label) + " has a truncated block header");
    }
    const std::uint64_t blockSize = readUnsignedInteger(
        bytes,
        0,
        context.headerSize,
        context.littleEndian
    );
    const std::size_t includedHeader = !encoded && context.legacyBlockSize ? context.headerSize : 0;
    if (blockSize < includedHeader) {
        fail(context.path, std::string(label) + " has an invalid block size");
    }

    const std::uint64_t dataSize = blockSize - includedHeader;
    bytes.remove_prefix(context.headerSize);
    if (dataSize > bytes.size() || (encoded && dataSize != bytes.size())) {
        fail(context.path, std::string(label) + " has an inconsistent binary payload size");
    }
    return bytes.substr(0, dataSize);
}

std::uint64_t parseUnsignedAttribute(
    const XmlNode& node,
    std::string_view name,
    const std::string& path,
    std::string_view context
) {
    const std::string* value = findAttribute(node, name);
    if (value == nullptr) {
        fail(path, "missing XML attribute '" + std::string(name) +
            "' in " + std::string(context));
    }

    auto normalized = trim(*value);
    if (normalized.starts_with('+')) normalized.remove_prefix(1);
    std::uint64_t result = 0;
    const auto* end = normalized.data() + normalized.size();
    const auto parsed = std::from_chars(normalized.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        fail(path, "invalid unsigned integer '" + *value +
            "' for XML attribute '" + std::string(name) + "'");
    }
    return result;
}

template <typename Value>
void ensureRange(
    std::int64_t value,
    const std::string& path,
    std::string_view description
) {
    if (value < static_cast<std::int64_t>(std::numeric_limits<Value>::min()) ||
        value > static_cast<std::int64_t>(std::numeric_limits<Value>::max())) {
        fail(path, std::string(description) + " is outside the target range");
    }
}

template <typename Value>
void ensureUnsignedRange(
    std::uint64_t value,
    const std::string& path,
    std::string_view description
) {
    if (value > std::numeric_limits<Value>::max()) {
        fail(path, std::string(description) + " is outside the target range");
    }
}

void parseAsciiValues(
    const XmlNode& node,
    ScalarType type,
    const ParseContext& context,
    std::string_view label,
    NumericArray& result
) {
    std::string joined;
    const auto text = trim(node.content(joined));
    if (text.empty()) {
        return;
    }

    const char* first = text.data();
    const char* end = first + text.size();
    auto next = [&](auto& value) {
        if (first == end) return false;
        // from_chars accepts an exponent sign but not a leading plus.
        if (*first == '+' && first + 1 != end && first[1] != '-') ++first;
        const auto parsed = std::from_chars(first, end, value);
        if (parsed.ec != std::errc{} ||
            (parsed.ptr != end && !std::isspace(static_cast<unsigned char>(*parsed.ptr)))) {
            fail(context.path, "invalid ASCII value in " + std::string(label));
        }
        first = parsed.ptr;
        while (first != end && std::isspace(static_cast<unsigned char>(*first))) ++first;
        return true;
    };
    switch (type) {
    case ScalarType::Int8:
    case ScalarType::Int16:
    case ScalarType::Int32:
    case ScalarType::Int64: {
        std::int64_t value = 0;
        while (next(value)) {
            if (type == ScalarType::Int8) {
                ensureRange<std::int8_t>(value, context.path, label);
            } else if (type == ScalarType::Int16) {
                ensureRange<std::int16_t>(value, context.path, label);
            } else if (type == ScalarType::Int32) {
                ensureRange<std::int32_t>(value, context.path, label);
            }
            result.signedValues.push_back(value);
        }
        break;
    }
    case ScalarType::UInt8:
    case ScalarType::UInt16:
    case ScalarType::UInt32:
    case ScalarType::UInt64: {
        std::uint64_t value = 0;
        while (next(value)) {
            if (type == ScalarType::UInt8) {
                ensureUnsignedRange<std::uint8_t>(value, context.path, label);
            } else if (type == ScalarType::UInt16) {
                ensureUnsignedRange<std::uint16_t>(value, context.path, label);
            } else if (type == ScalarType::UInt32) {
                ensureUnsignedRange<std::uint32_t>(value, context.path, label);
            }
            result.unsignedValues.push_back(value);
        }
        break;
    }
    case ScalarType::Float32:
    case ScalarType::Float64: {
        double value = 0.0;
        while (next(value)) {
            if (!std::isfinite(value)) {
                fail(context.path, "non-finite ASCII value in " + std::string(label));
            }
            result.floatingValues.push_back(value);
        }
        break;
    }
    }
}

void parseRawValues(
    const std::string& path,
    std::string_view data,
    ScalarType type,
    bool littleEndian,
    NumericArray& result
) {
    const std::size_t itemSize = scalarByteSize(type);
    if (data.size() % itemSize != 0) {
        fail(path, "raw appended data size is not a multiple of its scalar type");
    }

    const std::size_t count = data.size() / itemSize;
    switch (type) {
    case ScalarType::Int8:
        result.signedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.signedValues.push_back(
                readRawValue<std::int8_t>(data.data() + index, littleEndian)
            );
        }
        break;
    case ScalarType::UInt8:
        result.unsignedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.unsignedValues.push_back(
                readRawValue<std::uint8_t>(data.data() + index, littleEndian)
            );
        }
        break;
    case ScalarType::Int16:
        result.signedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.signedValues.push_back(
                readRawValue<std::int16_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::UInt16:
        result.unsignedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.unsignedValues.push_back(
                readRawValue<std::uint16_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::Int32:
        result.signedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.signedValues.push_back(
                readRawValue<std::int32_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::UInt32:
        result.unsignedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.unsignedValues.push_back(
                readRawValue<std::uint32_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::Int64:
        result.signedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.signedValues.push_back(
                readRawValue<std::int64_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::UInt64:
        result.unsignedValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.unsignedValues.push_back(
                readRawValue<std::uint64_t>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::Float32:
        result.floatingValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.floatingValues.push_back(
                readRawValue<float>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    case ScalarType::Float64:
        result.floatingValues.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            result.floatingValues.push_back(
                readRawValue<double>(
                    data.data() + index * itemSize,
                    littleEndian
                )
            );
        }
        break;
    }
}

#ifdef ARBORMESH_HAVE_ZLIB
void parseCompressedValues(
    std::string_view bytes, const ParseContext& context, std::string_view name,
    bool encoded, NumericArray& result
) {
    auto invalid = [&] { fail(context.path, "invalid zlib block in " + std::string(name)); };
    // VTK stores the block count, full and last uncompressed sizes, then
    // one compressed byte count per independent zlib stream.
    const auto width = context.headerSize;
    auto word = [&](std::size_t i) {
        return readUnsignedInteger(bytes, i*width, width, context.littleEndian);
    };
    if (bytes.size() < 3*width) invalid();
    const auto count = word(0), full = word(1), last = word(2);
    if (count > bytes.size()/width - 3 || last > full || (count && !full) || (!count && last))
        invalid();
    auto payload = bytes.substr((count+3)*width);

    // Bound scratch space independently of the declared block size. A
    // partial scalar may span two blocks, so flush only complete chunks.
    std::array<char, 65536> buffer;
    std::size_t used = 0;
    auto flush = [&] {
        parseRawValues(context.path, {buffer.data(), used}, result.type, context.littleEndian, result);
        used = 0;
    };
    z_stream stream{};
    if (inflateInit(&stream) != Z_OK) fail(context.path, "cannot initialize zlib");
    std::unique_ptr<z_stream, decltype(&inflateEnd)> cleanup(&stream, inflateEnd);
    for (std::size_t i = 0; i < count; ++i) {
        const auto packed = word(i+3);
        if (!packed || packed > payload.size()) invalid();
        auto input = payload.substr(0, packed);
        payload.remove_prefix(packed);
        auto remaining = i+1 == count && last ? last : full;
        if (i && inflateReset(&stream) != Z_OK) invalid();
        for (;;) {
            if (!stream.avail_in && !input.empty()) {
                stream.avail_in = std::min<std::size_t>(input.size(), std::numeric_limits<uInt>::max());
                stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(input.data()));
                input.remove_prefix(stream.avail_in);
            }
            stream.next_out = reinterpret_cast<Bytef*>(buffer.data() + used);
            stream.avail_out = buffer.size() - used;
            const int status = inflate(&stream, Z_NO_FLUSH);
            if (status != Z_OK && status != Z_STREAM_END) invalid();
            const auto produced = buffer.size() - used - stream.avail_out;
            if (produced > remaining) invalid();
            remaining -= produced;
            used += produced;
            if (used == buffer.size()) flush();
            if (status == Z_STREAM_END) break;
        }
        if (remaining || stream.avail_in || !input.empty()) invalid();
    }
    if (!payload.empty() && (encoded || !trim(payload).empty())) invalid();
    if (used) flush();
}
#endif

NumericArray parseNumericArray(
    const XmlNode& node,
    ParseContext& context
) {
    const std::string name = attributeOr(node, "Name", "DataArray");
    const std::string typeText = attributeOr(node, "type");
    if (typeText.empty()) {
        fail(context.path, name + " is missing its VTK 'type' attribute");
    }

    NumericArray result;
    result.type = parseScalarType(typeText, context.path, name);

    if (findAttribute(node, "NumberOfComponents")) {
        const auto count = parseUnsignedAttribute(node, "NumberOfComponents", context.path, name);
        if (count == 0 || count > std::numeric_limits<std::size_t>::max()) {
            fail(context.path, name + " has invalid NumberOfComponents");
        }
        result.components = static_cast<std::size_t>(count);
    }

    const std::string format = toLower(trim(attributeOr(node, "format")));
    const std::string* offsetAttribute = findAttribute(node, "offset");
    const bool requestsAppended =
        format == "appended" || offsetAttribute != nullptr;

    const bool inlineBinary = format == "binary";
    if (inlineBinary && requestsAppended) {
        fail(context.path, name + " cannot be both inline and appended");
    }
    if (!format.empty() && format != "ascii" && format != "appended" && !inlineBinary) {
        fail(context.path, name + " uses unsupported format '" + format + "'");
    }

    if (requestsAppended || inlineBinary) {
        std::string joined, decoded;
        std::string_view bytes;
        if (inlineBinary) {
            context.hasInlineArrays = true;
            bytes = node.content(joined);
        } else {
            context.hasAppendedArrays = true;
            const auto offset = parseUnsignedAttribute(node, "offset", context.path, name);
            bytes = appendedBlock(context, offset, name);
        }
        const bool encoded = inlineBinary || context.appendedBase64;
        if (encoded) {
            decoded = decodeBase64(bytes, context, name);
            bytes = decoded;
        }
        if (context.compressed) {
#ifdef ARBORMESH_HAVE_ZLIB
            parseCompressedValues(bytes, context, name, encoded, result);
#else
            fail(context.path, "compressed VTU input requires a build with zlib");
#endif
        } else {
            const auto data = uncompressedBlock(bytes, context, name, encoded);
            parseRawValues(context.path, data, result.type, context.littleEndian, result);
        }
    } else {
        context.hasAsciiArrays = true;
        parseAsciiValues(
            node,
            result.type,
            context,
            name,
            result
        );
    }

    return result;
}

NumericArray parseArrayInSection(
    const XmlNode* section,
    std::initializer_list<std::string_view> names,
    ParseContext& context,
    std::string_view sectionDescription,
    bool required
) {
    if (section == nullptr) {
        if (required) {
            fail(context.path, "missing " + std::string(sectionDescription));
        }
        NumericArray empty;
        return empty;
    }

    for (const XmlNode& child : section->children) {
        if (localName(child.name) != "DataArray") {
            continue;
        }

        const std::string arrayName =
            normalizedIdentifier(trim(attributeOr(child, "Name")));
        for (const std::string_view candidate : names) {
            if (arrayName == normalizedIdentifier(candidate)) {
                return parseNumericArray(child, context);
            }
        }
    }

    if (required) {
        fail(context.path, "missing required DataArray in " +
            std::string(sectionDescription));
    }
    NumericArray empty;
    return empty;
}

const XmlNode* firstDataArray(const XmlNode* section) {
    if (section == nullptr) {
        return nullptr;
    }
    for (const XmlNode& child : section->children) {
        if (localName(child.name) == "DataArray") {
            return &child;
        }
    }
    return nullptr;
}

std::uint64_t valueAsUnsigned(
    const NumericArray& array,
    std::size_t index,
    const std::string& path,
    std::string_view description
) {
    if (index >= array.valueCount()) {
        fail(path, std::string(description) + " index is out of range");
    }

    if (!array.unsignedValues.empty()) {
        return array.unsignedValues[index];
    }
    if (!array.signedValues.empty()) {
        const std::int64_t value = array.signedValues[index];
        if (value < 0) {
            fail(path, std::string(description) + " contains a negative value");
        }
        return static_cast<std::uint64_t>(value);
    }

    const double value = array.floatingValues[index];
    if (!std::isfinite(value) || value < 0.0 || std::trunc(value) != value) {
        fail(path, std::string(description) +
            " must contain non-negative integer values");
    }
    // UINT64_MAX rounds up to 2^64 as a double. Reject that endpoint too.
    if (value >= 0x1p64) {
        fail(path, std::string(description) + " is too large");
    }
    return static_cast<std::uint64_t>(value);
}

double valueAsDouble(
    const NumericArray& array,
    std::size_t index,
    const std::string& path,
    std::string_view description
) {
    if (index >= array.valueCount()) {
        fail(path, std::string(description) + " index is out of range");
    }

    if (!array.floatingValues.empty()) {
        return array.floatingValues[index];
    }
    if (!array.signedValues.empty()) {
        return static_cast<double>(array.signedValues[index]);
    }
    return static_cast<double>(array.unsignedValues[index]);
}

void requireValueCount(
    const NumericArray& array,
    std::size_t expected,
    const std::string& path,
    std::string_view description
) {
    if (array.valueCount() != expected) {
        fail(
            path,
            std::string(description) + " has " +
            std::to_string(array.valueCount()) + " values; expected " +
            std::to_string(expected)
        );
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

std::string readTextFile(const std::string& path, const std::string& errorPath) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        fail(errorPath, "unable to open file");
    }

    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0) {
        fail(errorPath, "unable to determine file size");
    }
    input.seekg(0, std::ios::beg);

    std::string contents(static_cast<std::size_t>(size), '\0');
    if (!contents.empty()) {
        input.read(contents.data(), size);
        if (!input) {
            fail(errorPath, "unable to read the complete file");
        }
    }
    return contents;
}

struct TriangleRecord {
    std::array<VertexID, 3> vertices;
    std::array<std::size_t, 3> localVertexIndices;
    std::size_t originalCellIndex = 0;
};

// Reserve both original perimeter edges and fixed fan diagonals of polygons.
// Other entries point to the first triangle in an explicit VTK_QUAD pair.
using EdgeUse=std::pair<std::uint64_t,std::uint64_t>;
constexpr auto perimeter=UINT64_MAX,polygonFan=UINT64_MAX-1;

std::uint64_t edgeKey(VertexID a,VertexID b) {
    return (std::uint64_t(std::min(a,b))<<32)|std::max(a,b);
}

// Six times the volume enclosed between a quad's two triangulations.
// Work relative to the first point so a global translation does not
// dominate the scalar triple product.
long double splitChange(Vec3d a,Vec3d b,Vec3d c,Vec3d d) {
    const auto diff=[&](Vec3d p) {
        return std::array<long double,3>{static_cast<long double>(p.x)-a.x,
            static_cast<long double>(p.y)-a.y,static_cast<long double>(p.z)-a.z};
    };
    const auto x=diff(b),y=diff(c),z=diff(d);
    return std::abs(x[0]*(y[1]*z[2]-y[2]*z[1])+x[1]*(y[2]*z[0]-y[0]*z[2])+
                    x[2]*(y[0]*z[1]-y[1]*z[0]));
}

void checkDiagonals(std::vector<EdgeUse>& edges,std::vector<TriangleRecord>& faces,
                    const std::vector<Vec3d>& points,QuadSplit split,QuadSplitReport& report,
                    const std::string& path) {
    std::sort(edges.begin(),edges.end());
    std::unordered_set<std::uint64_t> claimed;
    for (std::size_t i=0,j;i<edges.size();i=j) {
        j=i+1;
        while (j<edges.size() && edges[j].first==edges[i].first) ++j;
        auto end=i;
        while (end<j && edges[end].second<polygonFan) ++end;
        if (j-i>2 && edges[j-3].second==perimeter) ++report.nonManifoldInputEdges;
        if (end==i || j-i==1) continue;
        ++report.diagonalConflicts;
        if (split==QuadSplit::First) continue;

        // Keep at most one original diagonal. Never move a disjoint quad
        // or steal an existing edge to unblock another choice.
        std::size_t keep=end;
        std::size_t mostWarped=i;
        long double largest=-1;
        std::unordered_set<std::uint64_t> alternatives;
        for (auto k=i;k<end;++k) {
            const auto f=edges[k].second;
            const auto [a,b,c]=faces[f].vertices;
            const auto d=faces[f+1].vertices[2];
            const auto alt=edgeKey(b,d);
            if (!alternatives.insert(alt).second)
                fail(path,"duplicate quad connectivity at input cell "+std::to_string(faces[f].originalCellIndex));
            const auto it=std::lower_bound(edges.begin(),edges.end(),EdgeUse{alt,0});
            const auto u=triangleNormal(points[b],points[c],points[d]);
            const auto v=triangleNormal(points[b],points[d],points[a]);
            if ((it!=edges.end() && it->first==alt) || claimed.contains(alt) ||
                !(u.x*v.x+u.y*v.y+u.z*v.z>0)) {
                if (end!=j || keep!=end)
                    fail(path,"no free, consistently oriented alternate diagonal at input cell "+
                         std::to_string(faces[f].originalCellIndex));
                keep=k;
            }
            const auto change=splitChange(points[a],points[b],points[c],points[d]);
            if (change>largest) {largest=change; mostWarped=k;}
        }
        // If no choice is forced, keep the split with the largest change.
        // Input order breaks ties without using potentially repeated labels.
        if (end==j && keep==end) keep=mostWarped;
        for (auto k=i;k<end;++k) if (k!=keep) {
            const auto f=edges[k].second;
            auto& first=faces[f];
            auto& second=faces[f+1];
            const auto rotate=[](auto& left,auto& right) {
                const auto a=left[0],b=left[1],c=left[2],d=right[2];
                left={b,c,d};
                right={b,d,a};
            };
            claimed.insert(edgeKey(first.vertices[1],second.vertices[2]));
            rotate(first.vertices,second.vertices);
            rotate(first.localVertexIndices,second.localVertexIndices);
            ++report.rotatedQuads;
        }
    }
}

struct PieceCells {
    NumericArray connectivity;
    std::vector<std::uint64_t> offsets;
    NumericArray types;
};

PieceCells readPiece(
    const XmlNode& piece,
    bool unstructured,
    ParseContext& context,
    std::vector<Vec3d>& positions
) {
    const XmlNode* points = findChild(piece, "Points");
    if (points == nullptr) {
        fail(context.path, "Piece is missing <Points>");
    }

    const XmlNode* pointArrayNode = firstDataArray(points);
    if (pointArrayNode == nullptr) {
        fail(context.path, "<Points> contains no DataArray");
    }

    NumericArray pointArray = parseNumericArray(*pointArrayNode, context);
    if (pointArray.components != 3) {
        fail(context.path, "Points must have 3 components");
    }
    if (pointArray.valueCount() % 3 != 0) {
        fail(context.path, "Points value count is not divisible by 3");
    }

    const std::size_t localPointCount = pointArray.valueCount() / 3;
    if (findAttribute(piece, "NumberOfPoints") &&
        parseUnsignedAttribute(piece, "NumberOfPoints", context.path, "Piece") != localPointCount) {
        fail(context.path, "Piece NumberOfPoints does not match <Points>");
    }

    const std::size_t vertexOffset = positions.size();
    if (vertexOffset > std::numeric_limits<VertexID>::max() ||
        localPointCount >
            std::numeric_limits<VertexID>::max() - vertexOffset) {
        fail(context.path, "vertex count exceeds VertexID range");
    }

    positions.reserve(vertexOffset + localPointCount);
    for (std::size_t point = 0; point < localPointCount; ++point) {
        positions.push_back({
            valueAsDouble(pointArray, point * 3, context.path, "Points"),
            valueAsDouble(pointArray, point * 3 + 1, context.path, "Points"),
            valueAsDouble(pointArray, point * 3 + 2, context.path, "Points"),
        });
    }
    pointArray = {};

    std::string_view cellSectionName;
    if (unstructured) {
        cellSectionName = "Cells";
    } else if (findChild(piece, "Polys") != nullptr) {
        cellSectionName = "Polys";
    } else if (findChild(piece, "Faces") != nullptr) {
        cellSectionName = "Faces";
    } else {
        fail(context.path, "surface Piece contains neither <Polys> nor <Faces>");
    }

    const XmlNode* cellSection = findChild(piece, cellSectionName);
    NumericArray connectivity = parseArrayInSection(
        cellSection,
        {"connectivity"},
        context,
        std::string(cellSectionName) + "/connectivity",
        true
    );
    NumericArray offsets = parseArrayInSection(
        cellSection,
        {"offsets"},
        context,
        std::string(cellSectionName) + "/offsets",
        true
    );
    NumericArray types = parseArrayInSection(
        cellSection,
        {"types"},
        context,
        std::string(cellSectionName) + "/types",
        unstructured
    );

    if (offsets.components != 1 || connectivity.components != 1) {
        fail(context.path, "connectivity and offsets must be scalar arrays");
    }
    if (offsets.valueCount() == 0) {
        fail(context.path, "offsets must contain at least one cell end");
    }
    // VTK cell end offsets omit the initial zero. Our legacy surface VTUs
    // also have files that store the initial zero explicitly.
    const bool hasInitialZero = valueAsUnsigned(offsets, 0, context.path, "offsets") == 0;
    const std::size_t localCellCount = offsets.valueCount() - (hasInitialZero ? 1 : 0);
    if (localCellCount == 0) {
        fail(context.path, "offsets must contain at least one cell end");
    }
    if (findAttribute(piece, "NumberOfCells") &&
        parseUnsignedAttribute(piece, "NumberOfCells", context.path, "Piece") != localCellCount) {
        fail(context.path, "Piece NumberOfCells does not match offsets");
    }

    std::vector<std::uint64_t> parsedOffsets(localCellCount + 1, 0);
    for (std::size_t cell = 0; cell < localCellCount; ++cell) {
        parsedOffsets[cell + 1] = valueAsUnsigned(
            offsets, cell + (hasInitialZero ? 1 : 0), context.path, "offsets"
        );
        if (parsedOffsets[cell + 1] < parsedOffsets[cell]) {
            fail(context.path, "offsets must be monotonically increasing");
        }
    }
    if (parsedOffsets.back() != connectivity.valueCount()) {
        fail(context.path, "final offset does not match connectivity length");
    }

    if (!types.signedValues.empty() || !types.unsignedValues.empty() ||
        !types.floatingValues.empty()) {
        if (types.components != 1) {
            fail(context.path, "types must be a scalar array");
        }
        requireValueCount(types, localCellCount, context.path, "types");
    } else if (unstructured) {
        fail(context.path, "UnstructuredGrid cells require a types array");
    }

    return {std::move(connectivity), std::move(parsedOffsets), std::move(types)};
}

void appendPiece(
    const XmlNode& piece,
    bool unstructured,
    ParseContext& context,
    MeshIR& result,
    std::uint64_t& nextSourceFaceId,
    QuadSplit split,
    QuadSplitReport* report
) {
    const std::size_t vertexOffset = result.geometry.positions.size();
    auto [connectivity, parsedOffsets, types] =
        readPiece(piece, unstructured, context, result.geometry.positions);
    const std::size_t localPointCount = result.geometry.positions.size() - vertexOffset;
    const std::size_t localCellCount = parsedOffsets.size() - 1;
    const XmlNode* cellData = findChild(piece, "CellData");
    const XmlNode* pointData = findChild(piece, "PointData");

    NumericArray regionIds = parseArrayInSection(
        cellData,
        {
            "region_ids",
            "region_id",
            "material_id",
            "cell_entity_ids",
        },
        context,
        "CellData/region_ids",
        false
    );
    NumericArray sourceFaceIds = parseArrayInSection(
        cellData,
        {
            "source_face_ids",
            "source_face_id",
            "source_cell_ids",
            "cell_id",
            "global_cell_id",
            "vtkOriginalCellIds",
        },
        context,
        "CellData/source_face_ids",
        false
    );
    NumericArray pointNormals = parseArrayInSection(
        pointData,
        {"normals", "normal", "point_normals"},
        context,
        "PointData/Normals",
        false
    );
    NumericArray cellNormals = parseArrayInSection(
        cellData,
        {"normals", "normal", "cell_normals"},
        context,
        "CellData/Normals",
        false
    );
    NumericArray cornerNormals = parseArrayInSection(
        cellData,
        {"corner_normals"},
        context,
        "CellData/corner_normals",
        false
    );

    if (regionIds.valueCount() != 0) {
        if (regionIds.components != 1) {
            fail(context.path, "region_ids must have one component");
        }
        requireValueCount(
            regionIds,
            localCellCount,
            context.path,
            "region_ids"
        );
    }
    if (sourceFaceIds.valueCount() != 0) {
        if (sourceFaceIds.components != 1) {
            fail(context.path, "source_face_ids must have one component");
        }
        requireValueCount(
            sourceFaceIds,
            localCellCount,
            context.path,
            "source_face_ids"
        );
    }

    const bool hasPointNormals = pointNormals.valueCount() != 0;
    const bool hasCellNormals = cellNormals.valueCount() != 0;
    const bool hasCornerNormals = cornerNormals.valueCount() != 0;
    if (hasPointNormals) {
        if (pointNormals.components != 3) {
            fail(context.path, "point normals must have three components");
        }
        requireValueCount(
            pointNormals,
            localPointCount * 3,
            context.path,
            "PointData/Normals"
        );
    }
    if (hasCellNormals) {
        if (cellNormals.components != 3) {
            fail(context.path, "cell normals must have three components");
        }
        requireValueCount(
            cellNormals,
            localCellCount * 3,
            context.path,
            "CellData/Normals"
        );
    }
    if (hasCornerNormals) {
        if (cornerNormals.components != 9) {
            fail(context.path, "corner_normals must have nine components");
        }
        requireValueCount(
            cornerNormals,
            localCellCount * 9,
            context.path,
            "CellData/corner_normals"
        );
    }

    std::vector<TriangleRecord> localTriangles;
    std::vector<EdgeUse> edges;
    for (std::size_t cell = 0; cell < localCellCount; ++cell) {
        const std::uint64_t begin = parsedOffsets[cell];
        const std::uint64_t end = parsedOffsets[cell + 1];
        const std::size_t vertexCount =
            static_cast<std::size_t>(end - begin);
        if (vertexCount < 3) {
            fail(context.path, "surface cells must have at least three vertices");
        }
        if (hasCornerNormals && vertexCount != 3) {
            fail(
                context.path,
                "corner_normals currently require triangular cells"
            );
        }

        bool quad=false;
        if (!types.floatingValues.empty() || !types.signedValues.empty() ||
            !types.unsignedValues.empty()) {
            const std::uint64_t cellType = valueAsUnsigned(
                types,
                cell,
                context.path,
                "types"
            );
            if (cellType == 5 && vertexCount != 3) {
                fail(context.path, "VTK_TRIANGLE cell does not have 3 vertices");
            }
            if (cellType == 9 && vertexCount != 4) {
                fail(context.path, "VTK_QUAD cell does not have 4 vertices");
            }
            if (cellType == 9) {
                quad=true;
                result.metadata.quad_starts.push_back(result.geometry.triangles.size() + localTriangles.size());
            }
            if (cellType != 5 && cellType != 7 && cellType != 9) {
                fail(
                    context.path,
                    "unsupported surface VTK cell type " +
                    std::to_string(cellType)
                );
            }
        }

        std::vector<std::size_t> localIndices;
        localIndices.reserve(vertexCount);
        for (std::size_t index = 0;
             index < vertexCount;
             ++index) {
            const std::uint64_t localVertex = valueAsUnsigned(
                connectivity,
                static_cast<std::size_t>(begin) + index,
                context.path,
                "connectivity"
            );
            if (localVertex >= localPointCount) {
                fail(context.path, "connectivity references a missing point");
            }
            localIndices.push_back(static_cast<std::size_t>(localVertex));
        }

        if (report) {
            for (std::size_t k=0;k<localIndices.size();++k)
                edges.emplace_back(edgeKey(localIndices[k],localIndices[(k+1)%localIndices.size()]),perimeter);
            if (quad) edges.emplace_back(edgeKey(localIndices[0],localIndices[2]),localTriangles.size());
            else for (std::size_t k=2;k+1<localIndices.size();++k)
                edges.emplace_back(edgeKey(localIndices[0],localIndices[k]),polygonFan);
        }
        for (std::size_t index = 1; index + 1 < localIndices.size(); ++index) {
            TriangleRecord triangle;
            triangle.localVertexIndices = {
                localIndices[0],
                localIndices[index],
                localIndices[index + 1],
            };
            for (std::size_t corner = 0; corner < 3; ++corner) {
                triangle.vertices[corner] = static_cast<VertexID>(
                    vertexOffset + triangle.localVertexIndices[corner]
                );
            }
            triangle.originalCellIndex = cell;
            localTriangles.push_back(triangle);
        }
    }

    if (report) checkDiagonals(edges,localTriangles,result.geometry.positions,split,*report,context.path);
    result.geometry.triangles.reserve(
        result.geometry.triangles.size() + localTriangles.size()
    );
    result.attributes.region_ids.reserve(
        result.attributes.region_ids.size() + localTriangles.size()
    );
    result.attributes.source_face_ids.reserve(
        result.attributes.source_face_ids.size() + localTriangles.size()
    );
    result.attributes.corner_normals.reserve(
        result.attributes.corner_normals.size() + localTriangles.size() * 3
    );

    for (const TriangleRecord& triangle : localTriangles) {
        result.geometry.triangles.push_back({
            triangle.vertices[0],
            triangle.vertices[1],
            triangle.vertices[2],
        });

        std::uint32_t regionId = 0;
        if (regionIds.valueCount() != 0) {
            const std::uint64_t parsedRegionId = valueAsUnsigned(
                regionIds,
                triangle.originalCellIndex,
                context.path,
                "region_ids"
            );
            ensureUnsignedRange<std::uint32_t>(
                parsedRegionId,
                context.path,
                "region_ids"
            );
            regionId = static_cast<std::uint32_t>(parsedRegionId);
        }
        result.attributes.region_ids.push_back(regionId);

        const std::uint64_t sourceFaceId = sourceFaceIds.valueCount() == 0
            ? nextSourceFaceId + triangle.originalCellIndex
            : valueAsUnsigned(
                sourceFaceIds,
                triangle.originalCellIndex,
                context.path,
                "source_face_ids"
            );
        result.attributes.source_face_ids.push_back(sourceFaceId);

        for (std::size_t corner = 0; corner < 3; ++corner) {
            Vec3d normal;
            if (hasCornerNormals) {
                const std::size_t normalIndex =
                    triangle.originalCellIndex * 9 + corner * 3;
                normal = {
                    valueAsDouble(
                        cornerNormals,
                        normalIndex,
                        context.path,
                        "CellData/corner_normals"
                    ),
                    valueAsDouble(
                        cornerNormals,
                        normalIndex + 1,
                        context.path,
                        "CellData/corner_normals"
                    ),
                    valueAsDouble(
                        cornerNormals,
                        normalIndex + 2,
                        context.path,
                        "CellData/corner_normals"
                    ),
                };
            } else if (hasPointNormals) {
                const std::size_t normalIndex =
                    triangle.localVertexIndices[corner] * 3;
                normal = normalize({
                    valueAsDouble(
                        pointNormals,
                        normalIndex,
                        context.path,
                        "PointData/Normals"
                    ),
                    valueAsDouble(
                        pointNormals,
                        normalIndex + 1,
                        context.path,
                        "PointData/Normals"
                    ),
                    valueAsDouble(
                        pointNormals,
                        normalIndex + 2,
                        context.path,
                        "PointData/Normals"
                    ),
                });
            } else if (hasCellNormals) {
                const std::size_t normalIndex =
                    triangle.originalCellIndex * 3;
                normal = normalize({
                    valueAsDouble(
                        cellNormals,
                        normalIndex,
                        context.path,
                        "CellData/Normals"
                    ),
                    valueAsDouble(
                        cellNormals,
                        normalIndex + 1,
                        context.path,
                        "CellData/Normals"
                    ),
                    valueAsDouble(
                        cellNormals,
                        normalIndex + 2,
                        context.path,
                        "CellData/Normals"
                    ),
                });
            } else {
                const Vec3d& a = result.geometry.positions[
                    triangle.vertices[0]
                ];
                const Vec3d& b = result.geometry.positions[
                    triangle.vertices[1]
                ];
                const Vec3d& c = result.geometry.positions[
                    triangle.vertices[2]
                ];
                normal = triangleNormal(a, b, c);
            }
            result.attributes.corner_normals.push_back(normal);
        }
    }

    nextSourceFaceId += localCellCount;
}

void appendVolumePiece(const XmlNode& piece, ParseContext& context, overset::Volume& volume) {
    const auto& path = context.path;
    const auto base = volume.points.size();
    auto [connectivity, offsets, types] = readPiece(piece, true, context, volume.points);
    const auto pointCount = volume.points.size() - base;
    for (std::size_t i = base; i < volume.points.size(); ++i) {
        const auto& p = volume.points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            fail(path, "volume contains a non-finite coordinate");
        }
    }
    if (!types.floatingValues.empty() || !connectivity.floatingValues.empty()) {
        fail(path, "volume types and connectivity must be integer arrays");
    }
    if (connectivity.valueCount() > std::numeric_limits<std::uint32_t>::max() -
            volume.connectivity.size()) {
        fail(path, "volume connectivity exceeds UInt32 offset range");
    }
    volume.connectivity.reserve(volume.connectivity.size() + connectivity.valueCount());
    volume.types.reserve(volume.types.size() + types.valueCount());
    volume.offsets.reserve(volume.offsets.size() + types.valueCount());
    for (std::size_t cell = 0; cell < types.valueCount(); ++cell) {
        const auto type = valueAsUnsigned(types, cell, path, "types");
        const auto count = offsets[cell + 1] - offsets[cell];
        std::size_t expected;
        switch (type) {
        case 10: expected = 4; break;   // VTK_TETRA
        case 12: expected = 8; break;   // VTK_HEXAHEDRON
        case 24: expected = 10; break;  // VTK_QUADRATIC_TETRA
        case 29: expected = 27; break;  // VTK_TRIQUADRATIC_HEXAHEDRON
        default: fail(path, "unsupported volume VTK cell type " + std::to_string(type));
        }
        if (count != expected) {
            fail(path, "wrong node count for volume VTK cell type " + std::to_string(type));
        }
        const auto start = volume.connectivity.size();
        for (auto i = offsets[cell]; i < offsets[cell + 1]; ++i) {
            const auto id = valueAsUnsigned(connectivity, i, path, "connectivity");
            if (id >= pointCount) {
                fail(path, "volume connectivity references a missing point");
            }
            const auto globalId = static_cast<std::uint32_t>(base + id);
            if (std::find(volume.connectivity.begin() + start, volume.connectivity.end(),
                          globalId) != volume.connectivity.end()) {
                fail(path, "volume cell contains a repeated point index");
            }
            volume.connectivity.push_back(globalId);
        }
        volume.offsets.push_back(static_cast<std::uint32_t>(volume.connectivity.size()));
        volume.types.push_back(static_cast<std::uint8_t>(type));
    }

    const auto distance = parseArrayInSection(findChild(piece, "PointData"), {"wall_distance"},
                                              context, "PointData/wall_distance", false);
    if (distance.valueCount() != 0) {
        if (distance.components != 1 || volume.pointDistance.size() != base) {
            fail(path, "expected scalar wall_distance on all pieces");
        }
        requireValueCount(distance, pointCount, path, "wall_distance");
        for (std::size_t i = 0; i < pointCount; ++i) {
            volume.pointDistance.push_back(valueAsDouble(distance, i, path, "wall_distance"));
        }
    } else if (!volume.pointDistance.empty()) {
        fail(path, "missing wall_distance on a volume piece");
    }
}

void collectOffsets(const XmlNode& node, ParseContext& context) {
    if (localName(node.name) == "DataArray" && findAttribute(node, "offset")) {
        context.offsets.push_back(parseUnsignedAttribute(node, "offset", context.path, "DataArray"));
    }
    for (const auto& child : node.children) collectOffsets(child, context);
}

ParseContext readHeader(const std::string& path, const XmlParser& parser, const XmlNode& root) {
    if (localName(root.name) != "VTKFile") {
        fail(path, "root XML element must be <VTKFile>");
    }
    ParseContext context{
        path,
        true,
        4,
        parser.appendedData(),
        parser.hasAppendedData(),
    };
    if (const auto* compressor = findAttribute(root, "compressor"); compressor && !trim(*compressor).empty()) {
        if (trim(*compressor) != "vtkZLibDataCompressor") {
            fail(path, "unsupported VTU compressor '" + *compressor + "'");
        }
        context.compressed = true;
    }

    const std::string byteOrder =
        toLower(trim(attributeOr(root, "byte_order", "LittleEndian")));
    if (byteOrder == "bigendian") {
        context.littleEndian = false;
    } else if (byteOrder != "littleendian") {
        fail(path, "unsupported byte_order '" + byteOrder + "'");
    }

    const std::string headerType =
        toLower(trim(attributeOr(root, "header_type", "UInt32")));
    if (headerType == "uint32") {
        context.headerSize = 4;
    } else if (headerType == "uint64") {
        context.headerSize = 8;
    } else {
        fail(path, "unsupported header_type '" + headerType + "'");
    }

    if (const XmlNode* appended = findChild(root, "AppendedData")) {
        const std::string encoding =
            toLower(trim(attributeOr(*appended, "encoding", "raw")));
        context.appendedBase64 = encoding == "base64";
        if (!context.appendedBase64 && encoding != "raw") {
            fail(path, "unsupported AppendedData encoding '" + encoding + "'");
        }
        collectOffsets(root, context);
        auto& offsets = context.offsets;
        std::sort(offsets.begin(), offsets.end());
        if (!offsets.empty() && offsets.back() > context.appendedData.size()) {
            fail(path, "appended-data offset outside the payload");
        }
        // Older raw surface writers counted the size word in each block.
        if (!context.compressed && !context.appendedBase64 && context.appendedData.size() >= context.headerSize) {
            const auto next = std::upper_bound(offsets.begin(), offsets.end(), 0);
            const auto firstSize = readUnsignedInteger(
                context.appendedData, 0, context.headerSize, context.littleEndian
            );
            context.legacyBlockSize = next != offsets.end() && *next == firstSize;
        }
    }

    const XmlNode* polyData = findChild(root, "PolyData");
    const XmlNode* unstructuredData = findChild(root, "UnstructuredGrid");
    if ((polyData == nullptr) == (unstructuredData == nullptr)) {
        fail(path, "expected exactly one <PolyData> or <UnstructuredGrid>");
    }

    return context;
}

}  // namespace

MeshIR readVtu(const std::string& path) {
    return readVtu(path,QuadSplit::First);
}

MeshIR readVtu(const std::string& path,QuadSplit split,QuadSplitReport* report) {
    const std::string contents = readTextFile(path, path);
    XmlParser parser(contents, path);
    const XmlNode root = parser.parseDocument();
    ParseContext context = readHeader(path, parser, root);
    const XmlNode* polyData = findChild(root, "PolyData");
    const XmlNode* unstructuredData = findChild(root, "UnstructuredGrid");
    const bool unstructured = unstructuredData != nullptr;
    const XmlNode& dataset = unstructured ? *unstructuredData : *polyData;

    MeshIR result;
    QuadSplitReport summary;
    result.metadata.source_file = path;
    std::uint64_t nextSourceFaceId = 0;
    std::size_t pieceCount = 0;

    for (const XmlNode& child : dataset.children) {
        if (localName(child.name) != "Piece") {
            continue;
        }
        appendPiece(
            child,
            unstructured,
            context,
            result,
            nextSourceFaceId,
            split,
            report || split!=QuadSplit::First ? &summary : nullptr
        );
        ++pieceCount;
    }
    if (pieceCount == 0) {
        fail(path, "dataset contains no <Piece>");
    }

    const XmlNode* fieldData = findChild(dataset, "FieldData");
    if (fieldData != nullptr) {
        NumericArray lengthScale = parseArrayInSection(
            fieldData,
            {"length_scale"},
            context,
            "FieldData/length_scale",
            false
        );
        if (lengthScale.valueCount() != 0) {
            requireValueCount(
                lengthScale,
                1,
                path,
                "length_scale"
            );
            result.metadata.length_scale = valueAsDouble(
                lengthScale,
                0,
                path,
                "length_scale"
            );
        }
    }

    if (context.hasAsciiArrays + context.hasAppendedArrays + context.hasInlineArrays > 1) {
        result.metadata.source_format = "VTU Mixed";
    } else if (context.hasInlineArrays) {
        result.metadata.source_format = "VTU Inline Base64";
    } else if (context.hasAppendedArrays) {
        result.metadata.source_format = context.appendedBase64 ? "VTU Appended Base64" : "VTU Appended Raw";
    } else {
        result.metadata.source_format = "VTU ASCII";
    }

    if (report) *report=summary;
    return result;
}

}  // namespace mesh

overset::Volume overset::readVolume(const std::filesystem::path& file) {
    const auto path = file.string();
    const auto contents = mesh::readTextFile(path, path);
    mesh::XmlParser parser(contents, path);
    const auto root = parser.parseDocument();
    auto context = mesh::readHeader(path, parser, root);
    const auto* grid = mesh::findChild(root, "UnstructuredGrid");
    if (!grid) mesh::fail(path, "expected an UnstructuredGrid volume");
    Volume result;
    for (const auto& child : grid->children) {
        if (mesh::localName(child.name) == "Piece") {
            mesh::appendVolumePiece(child, context, result);
        }
    }
    if (result.types.empty()) mesh::fail(path, "volume contains no cells");
    return result;
}
