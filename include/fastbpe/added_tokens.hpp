#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace fastbpe {

class AddedTokenMatcher {
public:
    static constexpr std::uint32_t kNoMatch = 0xFFFFFFFFu;

    void add(std::string_view content, std::uint32_t id);

    void finalize();

    [[nodiscard]] bool empty() const noexcept { return nodes_.size() <= 1; }

    [[nodiscard]] std::size_t size() const noexcept { return entries_; }

    [[nodiscard]] bool match(std::string_view text, std::size_t pos, std::uint32_t& id,
                             std::size_t& length) const noexcept;

    [[nodiscard]] bool find(std::string_view text, std::size_t from, std::size_t& match_pos,
                            std::size_t& match_len, std::uint32_t& id) const noexcept;

private:
    struct Node {
        std::vector<std::pair<unsigned char, std::uint32_t>> children;
        std::uint32_t token_id = kNoMatch;
    };

    std::vector<Node> nodes_{1};
    std::array<bool, 256> first_bytes_{};
    std::size_t entries_ = 0;
};

}  // namespace fastbpe
