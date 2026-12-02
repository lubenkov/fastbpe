#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fastbpe/cache.hpp"
#include "fastbpe/pretokenizer.hpp"

namespace fastbpe {

struct Workspace {
    std::vector<std::uint32_t> ids;
    std::vector<std::uint32_t> prev;
    std::vector<std::uint32_t> next;
    std::vector<std::uint64_t> heap;
    std::vector<Span> spans;
    std::vector<std::uint32_t> token_buffer;
    std::string mapped;
    std::string normalize_scratch;
    PretokenCache cache;
    const void* cache_owner = nullptr;

    void clear() {
        ids.clear();
        prev.clear();
        next.clear();
        heap.clear();
        spans.clear();
        token_buffer.clear();
        mapped.clear();
        normalize_scratch.clear();
        cache.clear();
        cache_owner = nullptr;
    }
};

}  // namespace fastbpe
