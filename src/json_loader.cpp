#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "fastbpe/tokenizer.hpp"

namespace fastbpe {
namespace {

using json = nlohmann::json;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("fastbpe: " + message);
}

std::string optional_string(const json& node, const char* key) {
    if (!node.contains(key) || node.at(key).is_null()) {
        return {};
    }
    return node.at(key).get<std::string>();
}

bool optional_bool(const json& node, const char* key, bool fallback) {
    if (!node.contains(key) || node.at(key).is_null()) {
        return fallback;
    }
    return node.at(key).get<bool>();
}

struct AddedToken {
    std::uint32_t id = 0;
    std::string content;
    bool special = false;
    bool normalized = false;
};

struct PretokenizerParseResult {
    PretokenizerConfig config;
    std::vector<std::string> order;
};

void parse_pretokenizer(const json& node, PretokenizerParseResult& result) {
    const std::string type = node.at("type").get<std::string>();
    if (type == "Sequence") {
        for (const json& child : node.at("pretokenizers")) {
            parse_pretokenizer(child, result);
        }
        return;
    }
    result.order.push_back(type);
    if (type == "ByteLevel") {
        if (optional_bool(node, "add_prefix_space", false)) {
            fail("pre-tokenizer ByteLevel(add_prefix_space=true) is not supported");
        }
        if (!optional_bool(node, "use_regex", true)) {
            fail("pre-tokenizer ByteLevel(use_regex=false) is not supported");
        }
        result.config.byte_level = true;
        return;
    }
    if (type == "Digits") {
        if (!optional_bool(node, "individual_digits", false)) {
            fail("pre-tokenizer Digits(individual_digits=false) is not supported");
        }
        result.config.digits = true;
        return;
    }
    fail("unsupported pre-tokenizer: " + type);
}

bool is_byte_level(const json& node) {
    return node.is_object() && node.contains("type") && node.at("type").is_string() &&
           node.at("type").get<std::string>() == "ByteLevel";
}

}  // namespace

Tokenizer Tokenizer::from_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        fail("cannot open tokenizer file: " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    return from_json(text);
}

Tokenizer Tokenizer::from_json(std::string_view json_text) {
    json document;
    try {
        document = json::parse(json_text);
    } catch (const json::exception& error) {
        fail(std::string("invalid tokenizer.json: ") + error.what());
    }
    if (!document.is_object()) {
        fail("tokenizer.json root must be an object");
    }
    if (document.contains("truncation") && !document.at("truncation").is_null()) {
        fail("truncation is not supported, truncate after encoding");
    }
    if (document.contains("padding") && !document.at("padding").is_null()) {
        fail("padding is not supported, pad after encoding");
    }

    const json& model_json = document.at("model");
    std::string model_type = "BPE";
    if (model_json.contains("type") && !model_json.at("type").is_null()) {
        model_type = model_json.at("type").get<std::string>();
    }
    if (model_type != "BPE") {
        fail("unsupported model type: " + model_type);
    }
    if (optional_bool(model_json, "byte_fallback", false)) {
        fail("BPE byte_fallback is not supported");
    }
    if (optional_bool(model_json, "ignore_merges", false)) {
        fail("BPE ignore_merges is not supported");
    }
    if (optional_bool(model_json, "fuse_unk", false)) {
        fail("BPE fuse_unk is not supported");
    }
    const std::string continuing = optional_string(model_json, "continuing_subword_prefix");
    const std::string suffix = optional_string(model_json, "end_of_word_suffix");
    if (!continuing.empty() || !suffix.empty()) {
        fail("BPE affixes are not supported");
    }

    std::unordered_map<std::string, std::uint32_t> vocab;
    std::uint32_t max_id = 0;
    for (auto it = model_json.at("vocab").begin(); it != model_json.at("vocab").end(); ++it) {
        const auto id = it.value().get<std::uint32_t>();
        vocab.emplace(it.key(), id);
        max_id = std::max(max_id, id);
    }

    std::vector<AddedToken> added_tokens;
    if (document.contains("added_tokens") && !document.at("added_tokens").is_null()) {
        for (const json& item : document.at("added_tokens")) {
            AddedToken token;
            token.content = item.at("content").get<std::string>();
            token.special = optional_bool(item, "special", false);
            token.normalized = optional_bool(item, "normalized", false);
            if (optional_bool(item, "lstrip", false) || optional_bool(item, "rstrip", false) ||
                optional_bool(item, "single_word", false)) {
                fail("added token lstrip/rstrip/single_word are not supported");
            }
            if (!item.contains("id") || item.at("id").is_null()) {
                fail("added token requires an explicit id: " + token.content);
            }
            token.id = item.at("id").get<std::uint32_t>();
            const auto existing = vocab.find(token.content);
            if (existing != vocab.end() && existing->second != token.id) {
                fail("added token id does not match the vocabulary: " + token.content);
            }
            max_id = std::max(max_id, token.id);
            added_tokens.push_back(std::move(token));
        }
    }

    std::vector<std::string> tokens(static_cast<std::size_t>(max_id) + 1);
    for (const auto& entry : vocab) {
        tokens[entry.second] = entry.first;
    }
    for (const AddedToken& token : added_tokens) {
        if (tokens[token.id].empty()) {
            tokens[token.id] = token.content;
            vocab.emplace(token.content, token.id);
        }
    }

    std::vector<BpeMerge> merges;
    merges.reserve(model_json.at("merges").size());
    for (const json& entry : model_json.at("merges")) {
        std::string left;
        std::string right;
        if (entry.is_array()) {
            left = entry.at(0).get<std::string>();
            right = entry.at(1).get<std::string>();
        } else {
            const std::string text = entry.get<std::string>();
            const auto space = text.find(' ');
            if (space == std::string::npos) {
                fail("malformed merge entry: " + text);
            }
            left = text.substr(0, space);
            right = text.substr(space + 1);
        }
        const auto left_id = vocab.find(left);
        const auto right_id = vocab.find(right);
        const auto merged_id = vocab.find(left + right);
        if (left_id == vocab.end() || right_id == vocab.end() || merged_id == vocab.end()) {
            fail("merge references a token missing from the vocabulary: " + left + " + " + right);
        }
        merges.push_back({left_id->second, right_id->second, merged_id->second});
    }

    bool nfc = false;
    if (document.contains("normalizer") && !document.at("normalizer").is_null()) {
        const json& normalizer = document.at("normalizer");
        const std::string type = normalizer.at("type").get<std::string>();
        if (type != "NFC") {
            fail("unsupported normalizer: " + type);
        }
        nfc = true;
    }

    PretokenizerParseResult pretokenizer;
    if (document.contains("pre_tokenizer") && !document.at("pre_tokenizer").is_null()) {
        parse_pretokenizer(document.at("pre_tokenizer"), pretokenizer);
    }
    if (pretokenizer.order.empty()) {
        fail("missing pre-tokenizer");
    }
    if (pretokenizer.config.digits) {
        const auto digits_it =
            std::find(pretokenizer.order.begin(), pretokenizer.order.end(), "Digits");
        const auto bytes_it =
            std::find(pretokenizer.order.begin(), pretokenizer.order.end(), "ByteLevel");
        if (bytes_it == pretokenizer.order.end()) {
            fail("pre-tokenizer Digits requires a ByteLevel stage");
        } else if (digits_it > bytes_it) {
            fail("pre-tokenizer Digits must run before ByteLevel");
        }
    }

    if (!document.contains("decoder") || document.at("decoder").is_null()) {
        fail("decoder is required and must be ByteLevel");
    }
    if (!is_byte_level(document.at("decoder"))) {
        fail("unsupported decoder");
    }

    if (document.contains("post_processor") && !document.at("post_processor").is_null()) {
        if (!is_byte_level(document.at("post_processor"))) {
            fail("unsupported post-processor");
        }
    }

    Tokenizer tokenizer;
    BpeModel model;
    model.set_vocabulary(std::move(tokens));
    model.set_merges(std::move(merges));
    const std::string unk_token = optional_string(model_json, "unk_token");
    auto unknown = vocab.find(unk_token);
    if (unknown == vocab.end()) {
        unknown = vocab.find("<unk>");
    }
    model.set_unknown_id(unknown != vocab.end() ? unknown->second : 0);
    model.finalize();

    tokenizer.model_ = std::move(model);
    tokenizer.pretokenizer_ = PreTokenizer(pretokenizer.config);
    tokenizer.normalizer_ = nfc;
    tokenizer.special_flags_.assign(tokenizer.model_.vocabulary_size(), 0);

    for (const AddedToken& token : added_tokens) {
        tokenizer.added_ids_.push_back(token.id);
        if (token.special) {
            tokenizer.special_flags_[token.id] = 1;
        }
        if (token.normalized) {
            tokenizer.normalized_added_.add(token.content, token.id);
        } else {
            tokenizer.raw_added_.add(token.content, token.id);
        }
    }
    tokenizer.raw_added_.finalize();
    tokenizer.normalized_added_.finalize();
    return tokenizer;
}

}  // namespace fastbpe
