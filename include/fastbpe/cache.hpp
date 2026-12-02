#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace fastbpe {

class PretokenCache {
public:
    static constexpr std::size_t kDefaultCapacity = 8192;
    static constexpr std::size_t kMaxKeyLength = 64;

    explicit PretokenCache(std::size_t capacity = kDefaultCapacity);

    [[nodiscard]] bool lookup(std::string_view key, std::vector<std::uint32_t>& out) const;

    void store(std::string_view key, const std::vector<std::uint32_t>& ids);

    void clear() noexcept;

    [[nodiscard]] std::size_t capacity() const noexcept { return entries_.size(); }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    struct Entry {
        std::uint64_t hash = 0;
        bool valid = false;
        std::string key;
        std::vector<std::uint32_t> ids;
    };

    [[nodiscard]] static std::uint64_t hash(std::string_view key) noexcept;

    std::vector<Entry> entries_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

}  // namespace fastbpe
