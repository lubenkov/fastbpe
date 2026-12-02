#include "fastbpe/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/bytes_unicode.hpp"
#include "fastbpe/unicode_nfc.hpp"
#include "fastbpe/utf8.hpp"
#include "fastbpe/workspace.hpp"

namespace fastbpe {
namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

[[nodiscard]] constexpr int utf8_width(unsigned char byte) noexcept {
    if (byte < 0x80u) {
        return 1;
    }
    if (byte < 0xC2u) {
        return -1;
    }
    if (byte < 0xE0u) {
        return 2;
    }
    if (byte < 0xF0u) {
        return 3;
    }
    if (byte < 0xF5u) {
        return 4;
    }
    return -1;
}

[[nodiscard]] std::size_t rust_error_length(std::string_view bytes, std::size_t pos) noexcept {
    const auto first = static_cast<unsigned char>(bytes[pos]);
    const int width = utf8_width(first);
    if (width <= 1) {
        return 1;
    }
    if (pos + 1 >= bytes.size()) {
        return bytes.size() - pos;
    }
    const auto second = static_cast<unsigned char>(bytes[pos + 1]);
    if (!is_continuation_byte(second)) {
        return 1;
    }
    if (first == 0xE0u && second < 0xA0u) {
        return 1;
    }
    if (first == 0xEDu && second > 0x9Fu) {
        return 1;
    }
    if (first == 0xF0u && second < 0x90u) {
        return 1;
    }
    if (first == 0xF4u && second > 0x8Fu) {
        return 1;
    }
    if (width == 2) {
        return 2;
    }
    if (pos + 2 >= bytes.size()) {
        return bytes.size() - pos;
    }
    if (!is_continuation_byte(static_cast<unsigned char>(bytes[pos + 2]))) {
        return 2;
    }
    if (width == 3) {
        return 3;
    }
    if (pos + 3 >= bytes.size()) {
        return bytes.size() - pos;
    }
    if (!is_continuation_byte(static_cast<unsigned char>(bytes[pos + 3]))) {
        return 3;
    }
    return 4;
}

void append_lossy_utf8(std::string_view bytes, std::string& out) {
    std::size_t pos = 0;
    while (pos < bytes.size()) {
        const auto decoded = decode_utf8(bytes, pos);
        if (decoded.valid) {
            out.append(bytes.substr(pos, decoded.length));
            pos += decoded.length;
            continue;
        }
        out.append(kReplacement);
        pos += rust_error_length(bytes, pos);
    }
}

}  // namespace

std::vector<std::uint32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> ids;
    encode(text, ids);
    return ids;
}

void Tokenizer::encode(std::string_view text, std::vector<std::uint32_t>& out) const {
    thread_local Workspace workspace;
    encode(text, out, workspace);
}

void Tokenizer::encode_thread_local(std::string_view text, std::vector<std::uint32_t>& out) const {
    thread_local Workspace workspace;
    encode(text, out, workspace);
}

void Tokenizer::decode_thread_local(std::span<const std::uint32_t> ids, std::string& out,
                                    bool skip_special_tokens) const {
    decode_to(ids, out, skip_special_tokens);
}

void Tokenizer::encode(std::string_view text, std::vector<std::uint32_t>& out,
                       Workspace& workspace) const {
    out.clear();
    if (text.empty()) {
        return;
    }
    if (raw_added_.empty()) {
        encode_plain(text, out, workspace);
        return;
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t match_pos = 0;
        std::size_t match_len = 0;
        std::uint32_t id = 0;
        if (!raw_added_.find(text, pos, match_pos, match_len, id)) {
            encode_plain(text.substr(pos), out, workspace);
            break;
        }
        if (match_pos > pos) {
            encode_plain(text.substr(pos, match_pos - pos), out, workspace);
        }
        out.push_back(id);
        pos = match_pos + match_len;
    }
}

void Tokenizer::encode_plain(std::string_view text, std::vector<std::uint32_t>& out,
                             Workspace& workspace) const {
    if (text.empty()) {
        return;
    }
    const std::string_view normalized =
        normalizer_ ? NfcNormalizer::normalize(text, workspace.normalize_scratch) : text;
    if (normalized_added_.empty()) {
        encode_chunk(normalized, out, workspace);
        return;
    }

    std::size_t pos = 0;
    while (pos < normalized.size()) {
        std::size_t match_pos = 0;
        std::size_t match_len = 0;
        std::uint32_t id = 0;
        if (!normalized_added_.find(normalized, pos, match_pos, match_len, id)) {
            encode_chunk(normalized.substr(pos), out, workspace);
            break;
        }
        if (match_pos > pos) {
            encode_chunk(normalized.substr(pos, match_pos - pos), out, workspace);
        }
        out.push_back(id);
        pos = match_pos + match_len;
    }
}

void Tokenizer::encode_chunk(std::string_view text, std::vector<std::uint32_t>& out,
                             Workspace& workspace) const {
    if (text.empty()) {
        return;
    }
    pretokenizer_.split(text, workspace.spans);
    workspace.mapped.clear();
    workspace.mapped.reserve(text.size() * 2);
    for (const Span& span : workspace.spans) {
        const std::size_t begin = workspace.mapped.size();
        for (std::size_t index = span.begin; index < span.end; ++index) {
            append_utf8(workspace.mapped, byte_to_unicode(static_cast<unsigned char>(text[index])));
        }
        const std::string_view mapped(workspace.mapped.data() + begin,
                                      workspace.mapped.size() - begin);
        model_.encode(mapped, workspace.token_buffer, workspace);
        out.insert(out.end(), workspace.token_buffer.begin(), workspace.token_buffer.end());
    }
}

bool Tokenizer::is_special(std::uint32_t id) const noexcept {
    return id < special_flags_.size() && special_flags_[id] != 0;
}

void Tokenizer::decode_to(std::span<const std::uint32_t> ids, std::string& out,
                          bool skip_special_tokens) const {
    out.clear();
    std::string bytes;
    bytes.reserve(ids.size() * 2);
    const std::size_t vocabulary = model_.vocabulary_size();
    for (const std::uint32_t id : ids) {
        if (id >= vocabulary) {
            continue;
        }
        if (skip_special_tokens && is_special(id)) {
            continue;
        }
        const std::string& token = model_.token(id);
        for (std::size_t pos = 0; pos < token.size();) {
            const auto decoded = decode_utf8(token, pos);
            if (!decoded.valid) {
                bytes.push_back(token[pos]);
                ++pos;
                continue;
            }
            const int byte = unicode_to_byte(decoded.codepoint);
            if (byte >= 0) {
                bytes.push_back(static_cast<char>(byte));
            } else {
                bytes.append(token, pos, decoded.length);
            }
            pos += decoded.length;
        }
    }
    append_lossy_utf8(bytes, out);
}

std::string Tokenizer::decode(std::span<const std::uint32_t> ids, bool skip_special_tokens) const {
    std::string text;
    decode_to(ids, text, skip_special_tokens);
    return text;
}

}  // namespace fastbpe
