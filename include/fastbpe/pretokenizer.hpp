#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace fastbpe {

struct Span {
    std::size_t begin = 0;
    std::size_t end = 0;

    [[nodiscard]] constexpr std::size_t size() const noexcept { return end - begin; }
    [[nodiscard]] constexpr bool empty() const noexcept { return begin == end; }
};

struct PretokenizerConfig {
    bool digits = false;
    bool byte_level = true;
};

class PreTokenizer {
public:
    explicit PreTokenizer(PretokenizerConfig config = {}) noexcept : config_(config) {}

    [[nodiscard]] const PretokenizerConfig& config() const noexcept { return config_; }

    void split(std::string_view text, std::vector<Span>& out) const;

private:
    PretokenizerConfig config_;
};

void gpt2_split(std::string_view text, std::vector<Span>& out);
void digits_split(std::string_view text, std::vector<Span>& out);

}  // namespace fastbpe
