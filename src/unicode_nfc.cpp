#include "fastbpe/unicode_nfc.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastbpe/unicode.hpp"
#include "fastbpe/utf8.hpp"

namespace fastbpe {
namespace {

constexpr char32_t kSBase = 0xAC00;
constexpr char32_t kLBase = 0x1100;
constexpr char32_t kVBase = 0x1161;
constexpr char32_t kTBase = 0x11A7;
constexpr char32_t kLCount = 19;
constexpr char32_t kVCount = 21;
constexpr char32_t kTCount = 28;
constexpr char32_t kNCount = kVCount * kTCount;
constexpr char32_t kSCount = kLCount * kNCount;

constexpr std::size_t kDecompositionCount =
    sizeof(unicode::kDecompositions) / sizeof(unicode::kDecompositions[0]);
constexpr std::size_t kCompositionCount =
    sizeof(unicode::kCompositions) / sizeof(unicode::kCompositions[0]);

[[nodiscard]] const unicode::DecompositionEntry* find_decomposition(char32_t codepoint) noexcept {
    std::size_t low = 0;
    std::size_t high = kDecompositionCount;
    while (low < high) {
        const std::size_t mid = low + (high - low) / 2;
        if (codepoint < unicode::kDecompositions[mid].codepoint) {
            high = mid;
        } else if (codepoint > unicode::kDecompositions[mid].codepoint) {
            low = mid + 1;
        } else {
            return &unicode::kDecompositions[mid];
        }
    }
    return nullptr;
}

[[nodiscard]] bool find_composition(char32_t first, char32_t second, char32_t& composed) noexcept {
    std::size_t low = 0;
    std::size_t high = kCompositionCount;
    while (low < high) {
        const std::size_t mid = low + (high - low) / 2;
        const auto& entry = unicode::kCompositions[mid];
        if (first < entry.first || (first == entry.first && second < entry.second)) {
            high = mid;
        } else if (first > entry.first || (first == entry.first && second > entry.second)) {
            low = mid + 1;
        } else {
            composed = entry.composed;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool is_hangul_l(char32_t codepoint) noexcept {
    return codepoint >= kLBase && codepoint < kLBase + kLCount;
}

[[nodiscard]] bool is_hangul_v(char32_t codepoint) noexcept {
    return codepoint >= kVBase && codepoint < kVBase + kVCount;
}

[[nodiscard]] bool is_hangul_t(char32_t codepoint) noexcept {
    return codepoint > kTBase && codepoint < kTBase + kTCount;
}

[[nodiscard]] bool is_hangul_syllable(char32_t codepoint) noexcept {
    return codepoint >= kSBase && codepoint < kSBase + kSCount;
}

void decompose_codepoint(char32_t codepoint, std::vector<char32_t>& out) {
    if (is_hangul_syllable(codepoint)) {
        const char32_t index = codepoint - kSBase;
        out.push_back(kLBase + index / kNCount);
        out.push_back(kVBase + (index % kNCount) / kTCount);
        const char32_t trailing = index % kTCount;
        if (trailing != 0) {
            out.push_back(kTBase + trailing);
        }
        return;
    }
    const auto* entry = find_decomposition(codepoint);
    if (entry == nullptr) {
        out.push_back(codepoint);
        return;
    }
    for (std::uint32_t i = 0; i < entry->length; ++i) {
        out.push_back(unicode::kDecompositionPool[entry->offset + i]);
    }
}

void canonical_order(std::vector<char32_t>& buffer) {
    const std::size_t size = buffer.size();
    std::size_t index = 0;
    while (index < size) {
        if (unicode::combining_class(buffer[index]) == 0) {
            ++index;
            continue;
        }
        const std::size_t begin = index;
        while (index < size && unicode::combining_class(buffer[index]) != 0) {
            ++index;
        }
        for (std::size_t current = begin + 1; current < index; ++current) {
            const char32_t value = buffer[current];
            const std::uint8_t value_class = unicode::combining_class(value);
            std::size_t target = current;
            while (target > begin && unicode::combining_class(buffer[target - 1]) > value_class) {
                buffer[target] = buffer[target - 1];
                --target;
            }
            buffer[target] = value;
        }
    }
}

[[nodiscard]] bool try_compose(char32_t first, char32_t second, char32_t& composed) noexcept {
    if (is_hangul_l(first) && is_hangul_v(second)) {
        composed = kSBase + ((first - kLBase) * kVCount + (second - kVBase)) * kTCount;
        return true;
    }
    if (is_hangul_syllable(first) && (first - kSBase) % kTCount == 0 && is_hangul_t(second)) {
        composed = first + (second - kTBase);
        return true;
    }
    return find_composition(first, second, composed);
}

void compose_in_place(std::vector<char32_t>& buffer) {
    constexpr std::size_t kNoStarter = static_cast<std::size_t>(-1);
    std::size_t written = 0;
    std::size_t starter = kNoStarter;
    std::uint8_t last_class = 0;

    for (std::size_t index = 0; index < buffer.size(); ++index) {
        const char32_t current = buffer[index];
        const std::uint8_t current_class = unicode::combining_class(current);
        if (starter != kNoStarter) {
            char32_t composed = 0;
            if ((last_class == 0 || last_class < current_class) &&
                try_compose(buffer[starter], current, composed)) {
                buffer[starter] = composed;
                continue;
            }
        }
        if (current_class == 0) {
            starter = written;
            last_class = 0;
        } else {
            last_class = current_class;
        }
        buffer[written] = current;
        ++written;
    }
    buffer.resize(written);
}

}  // namespace

bool NfcNormalizer::is_normalized(std::string_view text) noexcept {
    std::size_t pos = 0;
    const std::size_t size = text.size();
    while (pos < size && static_cast<unsigned char>(text[pos]) < 0x80u) {
        ++pos;
    }
    while (pos < size) {
        const auto decoded = decode_utf8(text, pos);
        if (!decoded.valid || !unicode::is_safe(decoded.codepoint)) {
            return false;
        }
        pos += decoded.length;
    }
    return true;
}

std::string_view NfcNormalizer::normalize(std::string_view input, std::string& scratch) {
    if (is_normalized(input)) {
        return input;
    }

    thread_local std::vector<char32_t> buffer;
    buffer.clear();
    buffer.reserve(input.size());

    std::size_t pos = 0;
    while (pos < input.size()) {
        const auto decoded = decode_utf8(input, pos);
        if (!decoded.valid) {
            buffer.push_back(static_cast<char32_t>(0xDC00u + static_cast<unsigned char>(input[pos])));
            ++pos;
            continue;
        }
        decompose_codepoint(decoded.codepoint, buffer);
        pos += decoded.length;
    }

    canonical_order(buffer);
    compose_in_place(buffer);

    scratch.clear();
    scratch.reserve(input.size());
    for (const char32_t codepoint : buffer) {
        append_utf8(scratch, codepoint);
    }
    return scratch;
}

}  // namespace fastbpe
