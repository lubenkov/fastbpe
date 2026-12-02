#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace fastbpe {

struct Utf8Decoded {
    char32_t codepoint = 0;
    std::size_t length = 0;
    bool valid = false;
};

constexpr bool is_continuation_byte(unsigned char byte) noexcept { return (byte & 0xC0u) == 0x80u; }

[[nodiscard]] constexpr Utf8Decoded decode_utf8(std::string_view input, std::size_t pos) noexcept {
    if (pos >= input.size()) {
        return {};
    }
    const auto byte0 = static_cast<unsigned char>(input[pos]);
    if (byte0 < 0x80u) {
        return {static_cast<char32_t>(byte0), 1, true};
    }

    std::size_t length = 0;
    char32_t codepoint = 0;
    char32_t minimum = 0;
    if ((byte0 & 0xE0u) == 0xC0u) {
        length = 2;
        codepoint = byte0 & 0x1Fu;
        minimum = 0x80u;
    } else if ((byte0 & 0xF0u) == 0xE0u) {
        length = 3;
        codepoint = byte0 & 0x0Fu;
        minimum = 0x800u;
    } else if ((byte0 & 0xF8u) == 0xF0u) {
        length = 4;
        codepoint = byte0 & 0x07u;
        minimum = 0x10000u;
    } else {
        return {0, 1, false};
    }

    if (pos + length > input.size()) {
        return {0, 1, false};
    }
    for (std::size_t i = 1; i < length; ++i) {
        const auto byte = static_cast<unsigned char>(input[pos + i]);
        if (!is_continuation_byte(byte)) {
            return {0, 1, false};
        }
        codepoint = (codepoint << 6) | (byte & 0x3Fu);
    }

    if (codepoint < minimum || codepoint > 0x10FFFFu || (codepoint >= 0xD800u && codepoint <= 0xDFFFu)) {
        return {0, 1, false};
    }
    return {codepoint, length, true};
}

constexpr std::size_t encode_utf8(char32_t codepoint, char* out) noexcept {
    if (codepoint <= 0x7Fu) {
        out[0] = static_cast<char>(codepoint);
        return 1;
    }
    if (codepoint <= 0x7FFu) {
        out[0] = static_cast<char>(0xC0u | (codepoint >> 6));
        out[1] = static_cast<char>(0x80u | (codepoint & 0x3Fu));
        return 2;
    }
    if (codepoint <= 0xFFFFu) {
        out[0] = static_cast<char>(0xE0u | (codepoint >> 12));
        out[1] = static_cast<char>(0x80u | ((codepoint >> 6) & 0x3Fu));
        out[2] = static_cast<char>(0x80u | (codepoint & 0x3Fu));
        return 3;
    }
    out[0] = static_cast<char>(0xF0u | (codepoint >> 18));
    out[1] = static_cast<char>(0x80u | ((codepoint >> 12) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | ((codepoint >> 6) & 0x3Fu));
    out[3] = static_cast<char>(0x80u | (codepoint & 0x3Fu));
    return 4;
}

inline void append_utf8(std::string& out, char32_t codepoint) {
    if (codepoint >= 0xDC80u && codepoint <= 0xDCFFu) {
        out.push_back(static_cast<char>(codepoint - 0xDC00u));
        return;
    }
    char buffer[4];
    const auto length = encode_utf8(codepoint, buffer);
    out.append(buffer, length);
}

}  // namespace fastbpe
