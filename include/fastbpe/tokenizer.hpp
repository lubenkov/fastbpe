#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/added_tokens.hpp"
#include "fastbpe/bpe.hpp"
#include "fastbpe/pretokenizer.hpp"

namespace fastbpe {

struct Workspace;

class Tokenizer {
public:
    Tokenizer() = default;

    [[nodiscard]] static Tokenizer from_file(const std::string& path);

    [[nodiscard]] static Tokenizer from_json(std::string_view json_text);

    void encode(std::string_view text, std::vector<std::uint32_t>& out, Workspace& workspace) const;

    void encode(std::string_view text, std::vector<std::uint32_t>& out) const;

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;

    void decode_to(std::span<const std::uint32_t> ids, std::string& out,
                   bool skip_special_tokens = true) const;

    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids,
                                     bool skip_special_tokens = true) const;

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids,
                                     bool skip_special_tokens = true) const {
        return decode(std::span<const std::uint32_t>(ids.data(), ids.size()), skip_special_tokens);
    }

    [[nodiscard]] const BpeModel& model() const noexcept { return model_; }

    [[nodiscard]] const PretokenizerConfig& pretokenizer_config() const noexcept {
        return pretokenizer_.config();
    }

    [[nodiscard]] bool has_normalizer() const noexcept { return normalizer_; }

    [[nodiscard]] bool is_special(std::uint32_t id) const noexcept;

    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return model_.vocabulary_size(); }

    [[nodiscard]] std::size_t added_token_count() const noexcept { return added_ids_.size(); }

private:
    void encode_plain(std::string_view text, std::vector<std::uint32_t>& out,
                      Workspace& workspace) const;

    void encode_chunk(std::string_view text, std::vector<std::uint32_t>& out,
                      Workspace& workspace) const;

    BpeModel model_;
    PreTokenizer pretokenizer_;
    AddedTokenMatcher raw_added_;
    AddedTokenMatcher normalized_added_;
    std::vector<std::uint32_t> added_ids_;
    std::vector<char> special_flags_;
    bool normalizer_ = false;
};

}  // namespace fastbpe
