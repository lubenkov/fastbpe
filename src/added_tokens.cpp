#include "fastbpe/added_tokens.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace fastbpe {

void AddedTokenMatcher::add(std::string_view content, std::uint32_t id) {
    if (content.empty()) {
        return;
    }
    std::uint32_t node = 0;
    for (const char character : content) {
        const auto byte = static_cast<unsigned char>(character);
        std::uint32_t next = kNoMatch;
        for (const auto& [child_byte, child_index] : nodes_[node].children) {
            if (child_byte == byte) {
                next = child_index;
                break;
            }
        }
        if (next == kNoMatch) {
            next = static_cast<std::uint32_t>(nodes_.size());
            nodes_.emplace_back();
            nodes_[node].children.push_back({byte, next});
        }
        node = next;
    }
    nodes_[node].token_id = id;
    first_bytes_[static_cast<unsigned char>(content.front())] = true;
    ++entries_;
}

void AddedTokenMatcher::finalize() {
    for (auto& node : nodes_) {
        node.children.shrink_to_fit();
    }
}

bool AddedTokenMatcher::match(std::string_view text, std::size_t pos, std::uint32_t& id,
                              std::size_t& length) const noexcept {
    std::uint32_t node = 0;
    std::uint32_t best_id = kNoMatch;
    std::size_t best_length = 0;
    for (std::size_t index = pos; index < text.size(); ++index) {
        const auto byte = static_cast<unsigned char>(text[index]);
        std::uint32_t next = kNoMatch;
        for (const auto& [child_byte, child_index] : nodes_[node].children) {
            if (child_byte == byte) {
                next = child_index;
                break;
            }
        }
        if (next == kNoMatch) {
            break;
        }
        node = next;
        if (nodes_[node].token_id != kNoMatch) {
            best_id = nodes_[node].token_id;
            best_length = index - pos + 1;
        }
    }
    if (best_id == kNoMatch) {
        return false;
    }
    id = best_id;
    length = best_length;
    return true;
}

bool AddedTokenMatcher::find(std::string_view text, std::size_t from, std::size_t& match_pos,
                             std::size_t& match_len, std::uint32_t& id) const noexcept {
    for (std::size_t pos = from; pos < text.size(); ++pos) {
        if (!first_bytes_[static_cast<unsigned char>(text[pos])]) {
            continue;
        }
        if (match(text, pos, id, match_len)) {
            match_pos = pos;
            return true;
        }
    }
    return false;
}

}  // namespace fastbpe
