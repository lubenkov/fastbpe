#include "fastbpe/flat_pair_map.hpp"

#include <cstddef>
#include <cstdint>

namespace fastbpe {
namespace {

[[nodiscard]] constexpr std::size_t next_power_of_two(std::size_t value) noexcept {
    std::size_t result = 8;
    while (result < value) {
        result <<= 1;
    }
    return result;
}

}  // namespace

std::uint64_t FlatPairMap::hash_key(std::uint64_t key) noexcept {
    std::uint64_t mixed = key;
    mixed ^= mixed >> 30;
    mixed *= 0xBF58476D1CE4E5B9ULL;
    mixed ^= mixed >> 27;
    mixed *= 0x94D049BB133111EBULL;
    mixed ^= mixed >> 31;
    return mixed;
}

void FlatPairMap::reserve(std::size_t expected) {
    const std::size_t wanted = next_power_of_two(expected * 2 + 8);
    if (wanted <= slots_.size()) {
        return;
    }
    std::vector<Slot> fresh(wanted);
    for (const Slot& slot : slots_) {
        if (slot.key == kEmptyKey) {
            continue;
        }
        std::size_t index = static_cast<std::size_t>(hash_key(slot.key)) & (wanted - 1);
        while (fresh[index].key != kEmptyKey) {
            index = (index + 1) & (wanted - 1);
        }
        fresh[index] = slot;
    }
    slots_.swap(fresh);
    mask_ = wanted - 1;
}

void FlatPairMap::clear() noexcept {
    for (Slot& slot : slots_) {
        slot.key = kEmptyKey;
    }
    size_ = 0;
}

void FlatPairMap::insert(std::uint64_t key, std::uint32_t rank, std::uint32_t merged_id) {
    if (slots_.empty()) {
        rehash(64);
    }
    std::size_t index = static_cast<std::size_t>(hash_key(key)) & mask_;
    while (true) {
        Slot& slot = slots_[index];
        if (slot.key == kEmptyKey) {
            slot.key = key;
            slot.value = {rank, merged_id};
            ++size_;
            break;
        }
        if (slot.key == key) {
            slot.value = {rank, merged_id};
            return;
        }
        index = (index + 1) & mask_;
    }
    if (size_ * 2 >= slots_.size()) {
        rehash(slots_.size() * 2);
    }
}

const FlatPairMap::Value* FlatPairMap::find(std::uint64_t key) const noexcept {
    if (slots_.empty()) {
        return nullptr;
    }
    std::size_t index = static_cast<std::size_t>(hash_key(key)) & mask_;
    while (true) {
        const Slot& slot = slots_[index];
        if (slot.key == kEmptyKey) {
            return nullptr;
        }
        if (slot.key == key) {
            return &slot.value;
        }
        index = (index + 1) & mask_;
    }
}

void FlatPairMap::rehash(std::size_t new_capacity) {
    const std::size_t capacity = next_power_of_two(new_capacity);
    std::vector<Slot> fresh(capacity);
    for (const Slot& slot : slots_) {
        if (slot.key == kEmptyKey) {
            continue;
        }
        std::size_t index = static_cast<std::size_t>(hash_key(slot.key)) & (capacity - 1);
        while (fresh[index].key != kEmptyKey) {
            index = (index + 1) & (capacity - 1);
        }
        fresh[index] = slot;
    }
    slots_.swap(fresh);
    mask_ = capacity - 1;
}

}  // namespace fastbpe
