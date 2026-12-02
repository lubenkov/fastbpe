#pragma once

#include <cstdint>

namespace fastbpe {
namespace detail {

struct ByteUnicodeTables {
    char32_t encode[256];
    std::uint16_t decode[0x144 - 0x20];
};

constexpr ByteUnicodeTables make_byte_unicode_tables() noexcept {
    ByteUnicodeTables tables{};
    constexpr std::size_t decode_size = sizeof(tables.decode) / sizeof(tables.decode[0]);
    for (std::size_t index = 0; index < decode_size; ++index) {
        tables.decode[index] = 0xFFFFu;
    }
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable = (byte >= 0x21 && byte <= 0x7E) || (byte >= 0xA1 && byte <= 0xAC) ||
                               (byte >= 0xAE && byte <= 0xFF);
        const char32_t codepoint = printable ? static_cast<char32_t>(byte)
                                             : static_cast<char32_t>(256 + extra);
        if (!printable) {
            ++extra;
        }
        tables.encode[byte] = codepoint;
        tables.decode[codepoint - 0x20] = static_cast<std::uint16_t>(byte);
    }
    return tables;
}

inline constexpr ByteUnicodeTables kByteUnicode = make_byte_unicode_tables();

}  // namespace detail

[[nodiscard]] constexpr char32_t byte_to_unicode(unsigned char byte) noexcept {
    return detail::kByteUnicode.encode[byte];
}

[[nodiscard]] constexpr int unicode_to_byte(char32_t codepoint) noexcept {
    if (codepoint < 0x20) {
        return -1;
    }
    const auto index = static_cast<std::size_t>(codepoint - 0x20);
    constexpr std::size_t decode_size = sizeof(detail::kByteUnicode.decode) / sizeof(detail::kByteUnicode.decode[0]);
    if (index >= decode_size) {
        return -1;
    }
    const std::uint16_t byte = detail::kByteUnicode.decode[index];
    return byte == 0xFFFFu ? -1 : static_cast<int>(byte);
}

}  // namespace fastbpe
