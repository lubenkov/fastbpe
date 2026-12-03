#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastbpe/thread_pool.hpp"
#include "fastbpe/tokenizer.hpp"
#include "fastbpe/workspace.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kTargetBytes = 256 * 1024;

const char* kRussianSeed =
    "Съешь же ещё этих мягких французских булок, да выпей чаю. "
    "Быстрая проверка токенизатора на русском тексте: ёлка, йод, объявление, съёмка. ";

const char* kEnglishSeed =
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. ";

const char* kCodeSeed =
    "std::vector<std::uint32_t> ids;\n"
    "for (const auto& token : tokens) { ids.push_back(token); }\n"
    "def encode(text: str) -> list[int]:\n"
    "    return tokenizer.encode(text)\n"
    "if (x != nullptr && y->size() > 0) { return x->at(0); }\n";

std::string build_corpus(const char* seed) {
    const std::string_view unit(seed);
    std::string text;
    text.reserve(kTargetBytes + unit.size());
    while (text.size() < kTargetBytes) {
        text.append(unit);
    }
    return text;
}

double now_seconds() {
    static const auto start = Clock::now();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Result {
    double megabytes_per_second;
    double milliseconds_per_call;
    std::size_t tokens;
};

std::vector<std::string_view> split_chunks(const std::string& text) {
    std::vector<std::string_view> chunks;
    constexpr std::size_t chunk_size = 8192;
    for (std::size_t offset = 0; offset < text.size();) {
        std::size_t end = std::min(offset + chunk_size, text.size());
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0u) == 0x80u) {
            ++end;
        }
        chunks.emplace_back(text.data() + offset, end - offset);
        offset = end;
    }
    return chunks;
}

Result measure_serial(const fastbpe::Tokenizer& tokenizer, const std::string& text,
                      std::size_t rounds) {
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    tokenizer.encode(text, ids, workspace);
    const std::size_t tokens = ids.size();

    const double begin = now_seconds();
    for (std::size_t round = 0; round < rounds; ++round) {
        tokenizer.encode(text, ids, workspace);
    }
    const double elapsed = now_seconds() - begin;
    const double megabytes = static_cast<double>(text.size()) * static_cast<double>(rounds) /
                             (1024.0 * 1024.0);
    return {megabytes / elapsed, elapsed * 1000.0 / static_cast<double>(rounds), tokens};
}

Result measure_parallel(const fastbpe::Tokenizer& tokenizer, const std::string& text,
                        unsigned threads, std::size_t rounds) {
    const std::vector<std::string_view> chunks = split_chunks(text);
    fastbpe::ThreadPool pool(threads);
    std::vector<std::vector<std::uint32_t>> output;
    tokenizer.encode_batch(chunks, output, pool);
    std::size_t tokens = 0;
    for (const auto& ids : output) {
        tokens += ids.size();
    }

    const double begin = now_seconds();
    for (std::size_t round = 0; round < rounds; ++round) {
        tokenizer.encode_batch(chunks, output, pool);
    }
    const double elapsed = now_seconds() - begin;
    const double megabytes = static_cast<double>(text.size()) * static_cast<double>(rounds) /
                             (1024.0 * 1024.0);
    return {megabytes / elapsed, elapsed * 1000.0 / static_cast<double>(rounds), tokens};
}

Result measure_latency(const fastbpe::Tokenizer& tokenizer, const std::string& text,
                       std::size_t iterations) {
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    tokenizer.encode(text, ids, workspace);

    const double begin = now_seconds();
    for (std::size_t index = 0; index < iterations; ++index) {
        tokenizer.encode(text, ids, workspace);
    }
    const double elapsed = now_seconds() - begin;
    const double microseconds = elapsed * 1e6 / static_cast<double>(iterations);
    const double megabytes = static_cast<double>(text.size()) * static_cast<double>(iterations) /
                             (1024.0 * 1024.0);
    return {megabytes / elapsed, microseconds / 1000.0, ids.size()};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: fastbpe_bench <tokenizer.json> [rounds]\n");
        return 1;
    }
    const std::size_t rounds = argc > 2 ? static_cast<std::size_t>(std::stoul(argv[2])) : 5;
    const fastbpe::Tokenizer tokenizer = fastbpe::Tokenizer::from_file(argv[1]);
    const unsigned threads = fastbpe::ThreadPool::default_worker_count();

    std::printf("corpus,mode,threads,mb_per_s,ms_per_call,tokens\n");
    const std::pair<const char*, const char*> corpora[] = {
        {"russian", kRussianSeed},
        {"english", kEnglishSeed},
        {"code", kCodeSeed},
    };
    for (const auto& [name, seed] : corpora) {
        const std::string text = build_corpus(seed);
        const Result serial = measure_serial(tokenizer, text, rounds);
        std::printf("%s,serial,1,%.2f,%.3f,%zu\n", name, serial.megabytes_per_second,
                    serial.milliseconds_per_call, serial.tokens);
        const Result parallel = measure_parallel(tokenizer, text, threads, rounds);
        std::printf("%s,parallel,%u,%.2f,%.3f,%zu\n", name, threads,
                    parallel.megabytes_per_second, parallel.milliseconds_per_call,
                    parallel.tokens);
    }

    const std::string sentence = "Привет, мир! Как дела? Hello world, 12345!";
    const Result latency = measure_latency(tokenizer, sentence, 5000);
    std::printf("sentence,latency,1,%.2f,%.4f,%zu\n", latency.megabytes_per_second,
                latency.milliseconds_per_call, latency.tokens);
    return 0;
}
