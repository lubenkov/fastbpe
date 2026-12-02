#include "fastbpe/cache.hpp"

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

std::uint64_t PretokenCache::hash(std::string_view key) noexcept {
    std::uint64_t value = 0xCBF29CE484222325ULL;
    for (const char character : key) {
        value ^= static_cast<unsigned char>(character);
        value *= 0x100000001B3ULL;
    }
    return value;
}

PretokenCache::PretokenCache(std::size_t capacity) {
    const std::size_t slots = next_power_of_two(capacity == 0 ? 8 : capacity);
    entries_.resize(slots);
    mask_ = slots - 1;
}

bool PretokenCache::lookup(std::string_view key, std::vector<std::uint32_t>& out) const {
    if (entries_.empty()) {
        return false;
    }
    const std::uint64_t key_hash = hash(key);
    const Entry& entry = entries_[static_cast<std::size_t>(key_hash) & mask_];
    if (!entry.valid || entry.hash != key_hash || entry.key != key) {
        return false;
    }
    out = entry.ids;
    return true;
}

void PretokenCache::store(std::string_view key, const std::vector<std::uint32_t>& ids) {
    if (entries_.empty() || key.size() > kMaxKeyLength) {
        return;
    }
    const std::uint64_t key_hash = hash(key);
    Entry& entry = entries_[static_cast<std::size_t>(key_hash) & mask_];
    if (!entry.valid) {
        ++size_;
        entry.valid = true;
    }
    entry.hash = key_hash;
    entry.key.assign(key.data(), key.size());
    entry.ids = ids;
}

void PretokenCache::clear() noexcept {
    for (Entry& entry : entries_) {
        entry.valid = false;
        entry.key.clear();
        entry.ids.clear();
    }
    size_ = 0;
}

}  // namespace fastbpe
