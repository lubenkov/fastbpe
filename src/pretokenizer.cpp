#include "fastbpe/pretokenizer.hpp"

#include <cstddef>
#include <cstdint>

#include "fastbpe/unicode.hpp"
#include "fastbpe/utf8.hpp"

namespace fastbpe {
namespace {

enum class Category : std::uint8_t { space, letter, number, other };

constexpr Category ascii_category(unsigned char byte) noexcept {
    if (byte == 0x20 || (byte >= 0x09 && byte <= 0x0D)) {
        return Category::space;
    }
    if ((byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z')) {
        return Category::letter;
    }
    if (byte >= '0' && byte <= '9') {
        return Category::number;
    }
    return Category::other;
}

struct Classified {
    Category category;
    std::size_t length;
};

[[nodiscard]] Classified classify(std::string_view text, std::size_t pos) noexcept {
    const auto byte = static_cast<unsigned char>(text[pos]);
    if (byte < 0x80u) {
        return {ascii_category(byte), 1};
    }
    const auto decoded = decode_utf8(text, pos);
    if (!decoded.valid) {
        return {Category::other, 1};
    }
    const auto codepoint = static_cast<std::uint32_t>(decoded.codepoint);
    if (unicode::is_space(codepoint)) {
        return {Category::space, decoded.length};
    }
    if (unicode::is_letter(codepoint)) {
        return {Category::letter, decoded.length};
    }
    if (unicode::is_number(codepoint)) {
        return {Category::number, decoded.length};
    }
    return {Category::other, decoded.length};
}

[[nodiscard]] constexpr std::size_t contraction_length(std::string_view text, std::size_t pos) noexcept {
    if (text[pos] != '\'' || pos + 1 >= text.size()) {
        return 0;
    }
    switch (text[pos + 1]) {
        case 's':
        case 't':
        case 'm':
        case 'd':
            return 2;
        case 'r':
        case 'v':
            return (pos + 2 < text.size() && text[pos + 2] == 'e') ? 3 : 0;
        case 'l':
            return (pos + 2 < text.size() && text[pos + 2] == 'l') ? 3 : 0;
        default:
            return 0;
    }
}

void gpt2_split_impl(std::string_view text, std::size_t base, std::vector<Span>& out) {
    const std::size_t size = text.size();
    std::size_t pos = 0;
    while (pos < size) {
        const auto byte = static_cast<unsigned char>(text[pos]);
        if (byte == '\'') {
            const std::size_t length = contraction_length(text, pos);
            if (length != 0) {
                out.push_back({base + pos, base + pos + length});
                pos += length;
                continue;
            }
        }

        Category category = Category::other;
        std::size_t length = 1;
        if (byte < 0x80u) {
            category = ascii_category(byte);
        } else {
            const auto classified = classify(text, pos);
            category = classified.category;
            length = classified.length;
        }

        if (category == Category::space) {
            if (byte == 0x20u && pos + 1 < size) {
                const auto next = classify(text, pos + 1);
                if (next.category != Category::space) {
                    std::size_t run = pos + 1;
                    while (run < size) {
                        const auto item = classify(text, run);
                        if (item.category != next.category) {
                            break;
                        }
                        run += item.length;
                    }
                    out.push_back({base + pos, base + run});
                    pos = run;
                    continue;
                }
            }
            std::size_t run = pos;
            std::size_t last_space = pos;
            while (run < size) {
                const auto item = classify(text, run);
                if (item.category != Category::space) {
                    break;
                }
                last_space = run;
                run += item.length;
            }
            if (run < size && last_space > pos) {
                out.push_back({base + pos, base + last_space});
                pos = last_space;
            } else {
                out.push_back({base + pos, base + run});
                pos = run;
            }
            continue;
        }

        std::size_t run = pos;
        while (run < size) {
            const auto item = classify(text, run);
            if (item.category != category || item.category == Category::space) {
                break;
            }
            run += item.length;
        }
        if (run == pos) {
            run += length;
        }
        out.push_back({base + pos, base + run});
        pos = run;
    }
}

void digits_split_impl(std::string_view text, std::size_t base, std::vector<Span>& out) {
    const std::size_t size = text.size();
    std::size_t pos = 0;
    while (pos < size) {
        const auto item = classify(text, pos);
        if (item.category == Category::number) {
            out.push_back({base + pos, base + pos + item.length});
            pos += item.length;
            continue;
        }
        std::size_t run = pos;
        while (run < size) {
            const auto next = classify(text, run);
            if (next.category == Category::number) {
                break;
            }
            run += next.length;
        }
        out.push_back({base + pos, base + run});
        pos = run;
    }
}

}  // namespace

void gpt2_split(std::string_view text, std::vector<Span>& out) {
    out.clear();
    gpt2_split_impl(text, 0, out);
}

void digits_split(std::string_view text, std::vector<Span>& out) {
    out.clear();
    digits_split_impl(text, 0, out);
}

void PreTokenizer::split(std::string_view text, std::vector<Span>& out) const {
    out.clear();
    if (text.empty()) {
        return;
    }
    if (!config_.byte_level) {
        out.push_back({0, text.size()});
        return;
    }
    if (!config_.digits) {
        gpt2_split_impl(text, 0, out);
        return;
    }

    const std::size_t size = text.size();
    std::size_t pos = 0;
    while (pos < size) {
        const auto item = classify(text, pos);
        if (item.category == Category::number) {
            out.push_back({pos, pos + item.length});
            pos += item.length;
            continue;
        }
        std::size_t run = pos;
        while (run < size) {
            const auto next = classify(text, run);
            if (next.category == Category::number) {
                break;
            }
            run += next.length;
        }
        gpt2_split_impl(text.substr(pos, run - pos), pos, out);
        pos = run;
    }
}

}  // namespace fastbpe
