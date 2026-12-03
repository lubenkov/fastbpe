#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/flat_pair_map.hpp"

namespace fastbpe {

struct Workspace;

struct BpeMerge {
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t merged;
};

class BpeModel {
public:
    static constexpr std::uint32_t kInvalidId = 0xFFFFFFFFu;
    static constexpr std::uint32_t kMinByteCodepoint = 0x20;
    static constexpr std::uint32_t kMaxByteCodepoint = 0x144;

    BpeModel();

    void set_vocabulary(std::vector<std::string> tokens);

    void set_merges(std::vector<BpeMerge> merges);

    void set_unknown_id(std::uint32_t id) noexcept;

    void finalize();

    [[nodiscard]] bool finalized() const noexcept { return finalized_; }

    [[nodiscard]] std::uint32_t unknown_id() const noexcept { return unknown_id_; }

    [[nodiscard]] std::uint32_t vocabulary_size() const noexcept {
        return static_cast<std::uint32_t>(tokens_.size());
    }

    [[nodiscard]] const std::string& token(std::uint32_t id) const noexcept;

    [[nodiscard]] std::uint32_t id_for_codepoint(char32_t codepoint) const noexcept;

    void encode(std::string_view mapped, std::vector<std::uint32_t>& out, Workspace& workspace) const;

    [[nodiscard]] std::size_t pair_count() const noexcept { return pairs_.size(); }

    [[nodiscard]] std::size_t merge_count() const noexcept { return merges_.size(); }

    [[nodiscard]] std::uint64_t model_id() const noexcept { return model_id_; }

private:
    void encode_uncached(std::string_view mapped, std::vector<std::uint32_t>& out,
                         Workspace& workspace) const;

    std::vector<std::string> tokens_;
    std::vector<BpeMerge> merges_;
    FlatPairMap pairs_;
    std::array<std::uint32_t, kMaxByteCodepoint - kMinByteCodepoint> codepoint_ids_{};
    std::uint32_t unknown_id_ = 0;
    std::uint64_t model_id_ = 0;
    bool finalized_ = false;
};

}  // namespace fastbpe
