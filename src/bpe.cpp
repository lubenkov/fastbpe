#include "fastbpe/bpe.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastbpe/cache.hpp"
#include "fastbpe/utf8.hpp"
#include "fastbpe/workspace.hpp"

namespace fastbpe {
namespace {

constexpr std::uint32_t kInvalid = BpeModel::kInvalidId;

std::uint64_t next_model_id() noexcept {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] constexpr std::uint64_t pack(std::uint32_t first, std::uint32_t second) noexcept {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint64_t>(second);
}

}  // namespace

BpeModel::BpeModel() { codepoint_ids_.fill(kInvalidId); }

void BpeModel::set_vocabulary(std::vector<std::string> tokens) {
    tokens_ = std::move(tokens);
    finalized_ = false;
    model_id_ = next_model_id();
}

void BpeModel::set_merges(std::vector<BpeMerge> merges) {
    merges_ = std::move(merges);
    finalized_ = false;
    model_id_ = next_model_id();
}

void BpeModel::set_unknown_id(std::uint32_t id) noexcept {
    unknown_id_ = id;
    model_id_ = next_model_id();
}

void BpeModel::finalize() {
    pairs_.clear();
    pairs_.reserve(merges_.size());
    for (std::size_t rank = 0; rank < merges_.size(); ++rank) {
        const BpeMerge& merge = merges_[rank];
        pairs_.insert(pack(merge.left, merge.right), static_cast<std::uint32_t>(rank), merge.merged);
    }

    codepoint_ids_.fill(kInvalidId);
    for (std::size_t id = 0; id < tokens_.size(); ++id) {
        const std::string& token = tokens_[id];
        if (token.empty()) {
            continue;
        }
        const auto decoded = decode_utf8(token, 0);
        if (!decoded.valid || decoded.length != token.size()) {
            continue;
        }
        const auto codepoint = static_cast<std::uint32_t>(decoded.codepoint);
        if (codepoint < kMinByteCodepoint || codepoint >= kMaxByteCodepoint) {
            continue;
        }
        std::uint32_t& slot = codepoint_ids_[codepoint - kMinByteCodepoint];
        if (slot == kInvalidId) {
            slot = static_cast<std::uint32_t>(id);
        }
    }
    finalized_ = true;
}

const std::string& BpeModel::token(std::uint32_t id) const noexcept {
    static const std::string kEmpty;
    if (id >= tokens_.size()) {
        return kEmpty;
    }
    return tokens_[id];
}

std::uint32_t BpeModel::id_for_codepoint(char32_t codepoint) const noexcept {
    if (codepoint < kMinByteCodepoint || codepoint >= kMaxByteCodepoint) {
        return kInvalidId;
    }
    return codepoint_ids_[codepoint - kMinByteCodepoint];
}

void BpeModel::encode(std::string_view mapped, std::vector<std::uint32_t>& out,
                      Workspace& workspace) const {
    if (mapped.empty()) {
        out.clear();
        return;
    }
    if (mapped.size() <= PretokenCache::kMaxKeyLength && workspace.cache.capacity() != 0) {
        if (workspace.cache_owner_id != model_id_) {
            workspace.cache.clear();
            workspace.cache_owner_id = model_id_;
        }
        if (workspace.cache.lookup(mapped, out)) {
            return;
        }
        encode_uncached(mapped, out, workspace);
        workspace.cache.store(mapped, out);
        return;
    }
    encode_uncached(mapped, out, workspace);
}

void BpeModel::encode_uncached(std::string_view mapped, std::vector<std::uint32_t>& out,
                               Workspace& workspace) const {
    std::size_t count = 0;
    for (std::size_t pos = 0; pos < mapped.size(); ++count) {
        const auto decoded = decode_utf8(mapped, pos);
        if (!decoded.valid) {
            pos += 1;
            continue;
        }
        pos += decoded.length;
    }
    if (count == 0) {
        out.clear();
        return;
    }

    workspace.ids.resize(count);
    workspace.prev.resize(count);
    workspace.next.resize(count);

    std::size_t index = 0;
    for (std::size_t pos = 0; pos < mapped.size();) {
        const auto decoded = decode_utf8(mapped, pos);
        if (!decoded.valid) {
            pos += 1;
            continue;
        }
        std::uint32_t id = id_for_codepoint(decoded.codepoint);
        if (id == kInvalidId) {
            id = unknown_id_;
        }
        workspace.ids[index] = id;
        workspace.prev[index] = index == 0 ? kInvalid : static_cast<std::uint32_t>(index - 1);
        workspace.next[index] = index + 1 < count ? static_cast<std::uint32_t>(index + 1) : kInvalid;
        ++index;
        pos += decoded.length;
    }

    workspace.heap.clear();
    for (std::size_t pos = 0; pos + 1 < count; ++pos) {
        const std::uint64_t key = pack(workspace.ids[pos], workspace.ids[pos + 1]);
        if (const auto* value = pairs_.find(key)) {
            workspace.heap.push_back((static_cast<std::uint64_t>(value->rank) << 32) |
                                     static_cast<std::uint64_t>(pos));
        }
    }
    std::make_heap(workspace.heap.begin(), workspace.heap.end(), std::greater<>{});

    while (!workspace.heap.empty()) {
        std::pop_heap(workspace.heap.begin(), workspace.heap.end(), std::greater<>{});
        const std::uint64_t item = workspace.heap.back();
        workspace.heap.pop_back();
        const auto rank = static_cast<std::uint32_t>(item >> 32);
        const auto pos = static_cast<std::uint32_t>(item & 0xFFFFFFFFu);
        if (pos >= count || workspace.ids[pos] == kInvalid) {
            continue;
        }
        const std::uint32_t right = workspace.next[pos];
        if (right == kInvalid) {
            continue;
        }
        const std::uint64_t key = pack(workspace.ids[pos], workspace.ids[right]);
        const auto* value = pairs_.find(key);
        if (value == nullptr || value->rank != rank) {
            continue;
        }
        workspace.ids[pos] = value->merged_id;

        const std::uint32_t after = workspace.next[right];
        workspace.next[pos] = after;
        if (after != kInvalid) {
            workspace.prev[after] = pos;
        }
        workspace.ids[right] = kInvalid;

        const std::uint32_t left = workspace.prev[pos];
        if (left != kInvalid) {
            const std::uint64_t left_key = pack(workspace.ids[left], workspace.ids[pos]);
            if (const auto* left_value = pairs_.find(left_key)) {
                workspace.heap.push_back((static_cast<std::uint64_t>(left_value->rank) << 32) |
                                         static_cast<std::uint64_t>(left));
                std::push_heap(workspace.heap.begin(), workspace.heap.end(), std::greater<>{});
            }
        }
        if (after != kInvalid) {
            const std::uint64_t right_key = pack(workspace.ids[pos], workspace.ids[after]);
            if (const auto* right_value = pairs_.find(right_key)) {
                workspace.heap.push_back((static_cast<std::uint64_t>(right_value->rank) << 32) |
                                         static_cast<std::uint64_t>(pos));
                std::push_heap(workspace.heap.begin(), workspace.heap.end(), std::greater<>{});
            }
        }
    }

    out.clear();
    for (std::uint32_t cur = 0; cur != kInvalid; cur = workspace.next[cur]) {
        out.push_back(workspace.ids[cur]);
    }
}

}  // namespace fastbpe
