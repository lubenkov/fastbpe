#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "fastbpe/unicode_tables.hpp"

namespace fastbpe::unicode {

template <std::size_t N>
[[nodiscard]] constexpr bool contains(const Range (&ranges)[N], std::uint32_t codepoint) noexcept {
    std::size_t low = 0;
    std::size_t high = N;
    while (low < high) {
        const std::size_t mid = low + (high - low) / 2;
        if (codepoint < ranges[mid].first) {
            high = mid;
        } else if (codepoint > ranges[mid].last) {
            low = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

[[nodiscard]] constexpr bool is_letter(std::uint32_t codepoint) noexcept {
    return contains(kLetterRanges, codepoint);
}

[[nodiscard]] constexpr bool is_number(std::uint32_t codepoint) noexcept {
    return contains(kNumberRanges, codepoint);
}

[[nodiscard]] constexpr bool is_space(std::uint32_t codepoint) noexcept {
    return contains(kSpaceRanges, codepoint);
}

[[nodiscard]] constexpr bool needs_normalization(std::uint32_t codepoint) noexcept {
    return contains(kUnsafeRanges, codepoint);
}

[[nodiscard]] constexpr bool is_safe(std::uint32_t codepoint) noexcept {
    return !needs_normalization(codepoint);
}

[[nodiscard]] constexpr std::uint8_t combining_class(std::uint32_t codepoint) noexcept {
    std::size_t low = 0;
    std::size_t high = sizeof(kCombiningClasses) / sizeof(kCombiningClasses[0]);
    while (low < high) {
        const std::size_t mid = low + (high - low) / 2;
        if (codepoint < kCombiningClasses[mid].codepoint) {
            high = mid;
        } else if (codepoint > kCombiningClasses[mid].codepoint) {
            low = mid + 1;
        } else {
            return kCombiningClasses[mid].combining_class;
        }
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view version() noexcept {
    return std::string_view(kUnicodeVersion, sizeof(kUnicodeVersion) - 1);
}

}  // namespace fastbpe::unicode
