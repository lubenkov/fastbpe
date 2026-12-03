#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/tokenizer.hpp"
#include "test_support.hpp"

namespace {

const fastbpe::Tokenizer& tiny() {
    static const fastbpe::Tokenizer tokenizer =
        fastbpe::Tokenizer::from_file(fastbpe::test::fixture_path("tiny_tokenizer.json"));
    return tokenizer;
}

bool file_exists(const std::string& path) {
    std::ifstream input(path);
    return input.good();
}

const std::string kHello = "hello";
const std::string kThe = " the";
const std::string kHelloWorld = "hello world";
const std::string kRussian = "\u041F\u0440\u0438\u0432\u0435\u0442, \u043C\u0438\u0440!";
const std::string kChat = "<|user|>\u043F\u0440\u0438\u0432\u0435\u0442<|assistant|>ok";

}  // namespace

TEST_CASE("tiny tokenizer loads and reports configuration", "[tokenizer]") {
    REQUIRE(tiny().vocabulary_size() == 272);
    REQUIRE(tiny().added_token_count() == 4);
    REQUIRE(tiny().has_normalizer());
    REQUIRE(tiny().model().unknown_id() == 268);
}

TEST_CASE("tiny tokenizer matches golden ids", "[tokenizer][golden]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    REQUIRE(tokenizer.encode("").empty());
    REQUIRE(tokenizer.encode("hi") == std::vector<std::uint32_t>{260});
    REQUIRE(tokenizer.encode(kHello) == std::vector<std::uint32_t>{259, 262});
    REQUIRE(tokenizer.encode(" hello") == std::vector<std::uint32_t>{32, 259, 262});
    REQUIRE(tokenizer.encode(kThe) == std::vector<std::uint32_t>{258});
    REQUIRE(tokenizer.encode("hello  world") == std::vector<std::uint32_t>{259, 262, 32, 267});
    REQUIRE(tokenizer.encode("12 34") == std::vector<std::uint32_t>{49, 50, 32, 51, 52});
    REQUIRE(tokenizer.encode("hi!") == std::vector<std::uint32_t>{260, 33});
    REQUIRE(tokenizer.encode("don't") == std::vector<std::uint32_t>{100, 111, 110, 39, 116});
}

TEST_CASE("special tokens are extracted before pre-tokenization", "[tokenizer][specials]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    REQUIRE(tokenizer.encode("<|endoftext|>") == std::vector<std::uint32_t>{269});
    REQUIRE(tokenizer.encode("<|user|>hi<|assistant|>ok") ==
            std::vector<std::uint32_t>{270, 260, 271, 111, 107});
    REQUIRE(tokenizer.encode("a<|endoftext|>b") == std::vector<std::uint32_t>{97, 269, 98});
    REQUIRE(tokenizer.is_special(269));
    REQUIRE_FALSE(tokenizer.is_special(97));
}

TEST_CASE("decode round-trips text", "[tokenizer][decode]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    const std::vector<std::string> texts = {"", kHelloWorld, kThe, "12 34", kRussian, "a  b",
                                            "\u00A0x"};
    for (const std::string& text : texts) {
        const auto ids = tokenizer.encode(text);
        INFO("text: " << text);
        REQUIRE(tokenizer.decode(ids) == text);
    }
}

TEST_CASE("decode skips special tokens on demand", "[tokenizer][decode]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    const auto ids = tokenizer.encode("a<|endoftext|>b");
    REQUIRE(tokenizer.decode(ids, true) == "ab");
    REQUIRE(tokenizer.decode(ids, false) == "a<|endoftext|>b");
}

TEST_CASE("decode replaces invalid byte sequences", "[tokenizer][decode]") {
    const fastbpe::Tokenizer& tokenizer = tiny();
    const std::vector<std::uint32_t> ids = {255};
    REQUIRE(tokenizer.decode(ids) == "\uFFFD");
}

TEST_CASE("invalid tokenizer configurations are rejected", "[tokenizer][errors]") {
    REQUIRE_THROWS_AS(fastbpe::Tokenizer::from_json("{}"), std::exception);
    REQUIRE_THROWS_AS(fastbpe::Tokenizer::from_json("not json"), std::exception);
    REQUIRE_THROWS_AS(fastbpe::Tokenizer::from_file("does-not-exist.json"), std::exception);
}

TEST_CASE("real tokenizers match recorded hugging face ids", "[tokenizer][parity]") {
    const std::string jarvis_path = fastbpe::test::real_tokenizer_path("jarvis_tokenizer.json");
    if (!file_exists(jarvis_path)) {
        SKIP("jarvis tokenizer fixture is not available");
    }
    const fastbpe::Tokenizer tokenizer = fastbpe::Tokenizer::from_file(jarvis_path);
    REQUIRE(tokenizer.encode(kRussian) == std::vector<std::uint32_t>{3768, 17, 2461, 6});
    REQUIRE(tokenizer.encode("12345") == std::vector<std::uint32_t>{22, 23, 24, 25, 26});
    REQUIRE(tokenizer.encode(kChat) == std::vector<std::uint32_t>{3, 21237, 4, 5643});
    REQUIRE(tokenizer.encode(" don't") == std::vector<std::uint32_t>{1802, 600, 25760});
    REQUIRE(tokenizer.decode({3, 21237, 4, 5643}, false) == kChat);
}

TEST_CASE("gpt2 tokenizer matches recorded ids", "[tokenizer][parity]") {
    const std::string gpt2_path = fastbpe::test::real_tokenizer_path("gpt2_tokenizer.json");
    if (!file_exists(gpt2_path)) {
        SKIP("gpt2 tokenizer fixture is not available");
    }
    const fastbpe::Tokenizer tokenizer = fastbpe::Tokenizer::from_file(gpt2_path);
    REQUIRE(tokenizer.encode(kHelloWorld) == std::vector<std::uint32_t>{31373, 995});
    REQUIRE(tokenizer.encode("a<|endoftext|>b") == std::vector<std::uint32_t>{64, 50256, 65});
}

namespace {

std::string minimal_document() {
    return std::string(
        R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],)"
        R"("normalizer":null,)"
        R"("pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},)"
        R"("post_processor":null,)"
        R"("decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,)"
        R"("use_regex":true},)"
        R"("model":{"type":"BPE","unk_token":null,"fuse_unk":false,"byte_fallback":false,)"
        R"("ignore_merges":false,"vocab":{"a":0,"b":1},"merges":[]}})");
}

std::string replace_once(std::string text, const std::string& from, const std::string& to) {
    const std::size_t position = text.find(from);
    REQUIRE(position != std::string::npos);
    return text.replace(position, from.size(), to);
}

}  // namespace

TEST_CASE("minimal tokenizer document is accepted", "[tokenizer][config]") {
    const fastbpe::Tokenizer tokenizer = fastbpe::Tokenizer::from_json(minimal_document());
    REQUIRE(tokenizer.encode("ab") == std::vector<std::uint32_t>{0, 1});
    REQUIRE(tokenizer.decode({0, 1}) == "ab");
}

TEST_CASE("truncation and padding are rejected", "[tokenizer][config]") {
    const std::string base = minimal_document();
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            base, R"("truncation":null)",
            R"("truncation":{"max_length":4,"stride":0,"strategy":"LongestFirst","direction":"Right"})")),
        std::exception);
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            base, R"("padding":null)",
            R"("padding":{"strategy":"Fixed","length":8,"pad_to_multiple_of":null,"pad_id":0,)"
            R"("pad_type_id":0,"pad_token":"[UNK]","direction":"Right"})")),
        std::exception);
}

TEST_CASE("fuse_unk is rejected", "[tokenizer][config]") {
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(
            replace_once(minimal_document(), R"("fuse_unk":false)", R"("fuse_unk":true)")),
        std::exception);
}

TEST_CASE("missing byte level decoder is rejected", "[tokenizer][config]") {
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            minimal_document(),
            R"("decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,)"
            R"("use_regex":true})",
            R"("decoder":null)")),
        std::exception);
}

TEST_CASE("digits pre-tokenizer without byte level is rejected", "[tokenizer][config]") {
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            minimal_document(),
            R"("pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true})",
            R"("pre_tokenizer":{"type":"Digits","individual_digits":true})")),
        std::exception);
}

TEST_CASE("added token without id is rejected", "[tokenizer][config]") {
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            minimal_document(), R"("added_tokens":[])",
            R"("added_tokens":[{"content":"<|x|>","special":true,"normalized":false}])")),
        std::exception);
}

TEST_CASE("added token with mismatched id is rejected", "[tokenizer][config]") {
    REQUIRE_THROWS_AS(
        fastbpe::Tokenizer::from_json(replace_once(
            minimal_document(), R"("added_tokens":[])",
            R"("added_tokens":[{"id":5,"content":"a","special":false,"normalized":false}])")),
        std::exception);
}
