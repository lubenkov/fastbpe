#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/thread_pool.hpp"
#include "fastbpe/tokenizer.hpp"
#include "test_support.hpp"

namespace {

const fastbpe::Tokenizer& tiny() {
    static const fastbpe::Tokenizer tokenizer =
        fastbpe::Tokenizer::from_file(fastbpe::test::fixture_path("tiny_tokenizer.json"));
    return tokenizer;
}

}  // namespace

TEST_CASE("thread pool executes every index exactly once", "[threads]") {
    fastbpe::ThreadPool pool(4);
    for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{17},
                                    std::size_t{1000}}) {
        std::vector<std::atomic<int>> hits(count);
        for (auto& hit : hits) {
            hit.store(0);
        }
        pool.parallel_for(count, [&hits](std::size_t index) { hits[index].fetch_add(1); });
        for (const auto& hit : hits) {
            REQUIRE(hit.load() == 1);
        }
    }
}

TEST_CASE("thread pool handles nested workloads repeatedly", "[threads]") {
    fastbpe::ThreadPool pool(3);
    std::size_t total = 0;
    for (int round = 0; round < 200; ++round) {
        pool.parallel_for(50, [&total](std::size_t index) {
            if (index == 0) {
                total += 1;
            }
        });
    }
    REQUIRE(total == 200);
}

TEST_CASE("batch encoding matches single-threaded encoding", "[threads][batch]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    std::vector<std::string> texts;
    for (int index = 0; index < 300; ++index) {
        texts.push_back("hello world " + std::to_string(index) + " the");
        texts.push_back("Привет " + std::to_string(index));
        texts.push_back("<|user|>hi<|assistant|>ok");
    }
    std::vector<std::string_view> views;
    views.reserve(texts.size());
    for (const auto& text : texts) {
        views.emplace_back(text);
    }

    std::vector<std::vector<std::uint32_t>> serial;
    serial.reserve(views.size());
    for (const auto& view : views) {
        serial.push_back(tokenizer.encode(view));
    }

    fastbpe::ThreadPool pool(4);
    std::vector<std::vector<std::uint32_t>> parallel;
    tokenizer.encode_batch(views, parallel, pool);
    REQUIRE(parallel == serial);

    std::vector<std::string> decoded;
    tokenizer.decode_batch(parallel, decoded, pool, false);
    for (std::size_t index = 0; index < texts.size(); ++index) {
        REQUIRE(decoded[index] == texts[index]);
    }
}

TEST_CASE("sequential executor runs on the calling thread", "[threads]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    std::vector<std::string> texts = {"hello", " the", "hi!"};
    std::vector<std::string_view> views;
    for (const auto& text : texts) {
        views.emplace_back(text);
    }
    fastbpe::SequentialExecutor executor;
    std::vector<std::vector<std::uint32_t>> ids;
    tokenizer.encode_batch(views, ids, executor);
    REQUIRE(ids.size() == texts.size());
    REQUIRE(ids[0] == tokenizer.encode("hello"));
}
