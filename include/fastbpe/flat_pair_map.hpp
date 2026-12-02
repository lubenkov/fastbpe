#pragma once

#include <cstdint>
#include <vector>

namespace fastbpe {

class FlatPairMap {
public:
    struct Value {
        std::uint32_t rank;
        std::uint32_t merged_id;
    };

    static constexpr std::uint64_t kEmptyKey = ~std::uint64_t{0};

    FlatPairMap() = default;

    explicit FlatPairMap(std::size_t expected) { reserve(expected); }

    void reserve(std::size_t expected);

    void clear() noexcept;

    void insert(std::uint64_t key, std::uint32_t rank, std::uint32_t merged_id);

    [[nodiscard]] const Value* find(std::uint64_t key) const noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return slots_.capacity() * sizeof(slots_[0]);
    }

private:
    struct Slot {
        std::uint64_t key = kEmptyKey;
        Value value{};
    };

    [[nodiscard]] static std::uint64_t hash_key(std::uint64_t key) noexcept;

    void rehash(std::size_t new_capacity);

    std::vector<Slot> slots_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

}  // namespace fastbpe
