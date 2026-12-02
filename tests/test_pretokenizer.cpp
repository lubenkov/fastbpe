#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/pretokenizer.hpp"

namespace {

struct PieceCase {
    const char* text;
    std::vector<fastbpe::Span> spans;
};

const std::vector<PieceCase>& cases() {
    static const std::vector<PieceCase> table = {
        {"don't", {{0, 3}, {3, 5}}},
        {"'s 't 're 've 'm 'll 'd x",
         {{0, 2}, {2, 4}, {4, 5}, {5, 7}, {7, 9}, {9, 11}, {11, 13}, {13, 15}, {15, 16}, {16, 18},
          {18, 20}, {20, 22}, {22, 23}, {23, 25}}},
        {"hello  world", {{0, 5}, {5, 6}, {6, 12}}},
        {"abc   ", {{0, 3}, {3, 6}}},
        {"abc  \t ", {{0, 3}, {3, 7}}},
        {"  ,", {{0, 1}, {1, 3}}},
        {"12 34", {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}},
        {"3.14", {{0, 1}, {1, 2}, {2, 3}, {3, 4}}},
        {"a1b2", {{0, 1}, {1, 2}, {2, 3}, {3, 4}}},
        {"hi!?", {{0, 2}, {2, 4}}},
        {"\U0001F642\U0001F642", {{0, 8}}},
        {"a\u00A0b", {{0, 1}, {1, 3}, {3, 4}}},
        {"a\u200Bb", {{0, 1}, {1, 4}, {4, 5}}},
        {"\u041F\u0440\u0438\u0432\u0435\u0442, \u043C\u0438\u0440!",
         {{0, 12}, {12, 13}, {13, 20}, {20, 21}}},
        {"x'y'z", {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}},
    };
    return table;
}

std::vector<std::string> pieces(const fastbpe::PreTokenizer& pretokenizer, std::string_view text) {
    std::vector<fastbpe::Span> spans;
    pretokenizer.split(text, spans);
    std::vector<std::string> result;
    result.reserve(spans.size());
    for (const auto& span : spans) {
        result.emplace_back(text.substr(span.begin, span.size()));
    }
    return result;
}

}  // namespace

TEST_CASE("gpt2 pre-tokenizer matches golden span table", "[pretok]") {
    const fastbpe::PreTokenizer pretokenizer({true, true});
    for (const auto& item : cases()) {
        const std::string_view text = item.text;
        std::vector<fastbpe::Span> spans;
        pretokenizer.split(text, spans);
        INFO("text: " << item.text);
        REQUIRE(spans.size() == item.spans.size());
        for (std::size_t index = 0; index < spans.size(); ++index) {
            REQUIRE(spans[index].begin == item.spans[index].begin);
            REQUIRE(spans[index].end == item.spans[index].end);
        }
    }
}

TEST_CASE("pre-tokenizer spans always partition the input", "[pretok]") {
    const std::vector<std::string> inputs = {
        "", " ", "  ", "abc", " a", "a b c", "1 2 3", "Привет мир", "🙂 a", "\t\n  ",
        "word" + std::string(100, ' ') + "end", "a-b-c", "x'y", "'", "''",
    };
    for (const bool digits : {false, true}) {
        const fastbpe::PreTokenizer pretokenizer({digits, true});
        for (const auto& text : inputs) {
            std::vector<fastbpe::Span> spans;
            pretokenizer.split(text, spans);
            std::size_t expected = 0;
            for (const auto& span : spans) {
                REQUIRE(span.begin == expected);
                REQUIRE(span.end > span.begin);
                expected = span.end;
            }
            REQUIRE(expected == text.size());
        }
    }
}

TEST_CASE("digits pre-tokenizer isolates every digit", "[pretok][digits]") {
    std::vector<fastbpe::Span> spans;
    fastbpe::digits_split("a12b", spans);
    REQUIRE(spans.size() == 4);
    REQUIRE(spans[0].begin == 0);
    REQUIRE(spans[0].end == 1);
    REQUIRE(spans[1].begin == 1);
    REQUIRE(spans[1].end == 2);
    REQUIRE(spans[2].begin == 2);
    REQUIRE(spans[2].end == 3);
    REQUIRE(spans[3].begin == 3);
    REQUIRE(spans[3].end == 4);

    fastbpe::digits_split("\u0661\u0662", spans);
    REQUIRE(spans.size() == 2);
}

TEST_CASE("contractions are split like the gpt2 regex", "[pretok]") {
    const fastbpe::PreTokenizer pretokenizer({false, true});
    REQUIRE(pieces(pretokenizer, "don't") == std::vector<std::string>{"don", "'t"});
    REQUIRE(pieces(pretokenizer, "we're") == std::vector<std::string>{"we", "'re"});
    REQUIRE(pieces(pretokenizer, "I'll") == std::vector<std::string>{"I", "'ll"});
    REQUIRE(pieces(pretokenizer, "it's") == std::vector<std::string>{"it", "'s"});
    REQUIRE(pieces(pretokenizer, "they've") == std::vector<std::string>{"they", "'ve"});
    REQUIRE(pieces(pretokenizer, "he'd") == std::vector<std::string>{"he", "'d"});
    REQUIRE(pieces(pretokenizer, "I'm") == std::vector<std::string>{"I", "'m"});
    REQUIRE(pieces(pretokenizer, "'x") == std::vector<std::string>{"'", "x"});
}

TEST_CASE("trailing whitespace uses the lookahead alternative", "[pretok]") {
    const fastbpe::PreTokenizer pretokenizer({false, true});
    REQUIRE(pieces(pretokenizer, "abc   ") == std::vector<std::string>{"abc", "   "});
    REQUIRE(pieces(pretokenizer, "a  b") == std::vector<std::string>{"a", " ", " b"});
    REQUIRE(pieces(pretokenizer, "a   b") == std::vector<std::string>{"a", "  ", " b"});
    REQUIRE(pieces(pretokenizer, " \t\n") == std::vector<std::string>{" \t\n"});
}

TEST_CASE("byte level pretokenizer keeps unicode letters together", "[pretok]") {
    const fastbpe::PreTokenizer pretokenizer({false, true});
    const auto russian = pieces(pretokenizer, "Привет, мир!");
    REQUIRE(russian.size() == 4);
    REQUIRE(russian[0] == "Привет");
    REQUIRE(russian[1] == ",");
    REQUIRE(russian[2] == " мир");
    REQUIRE(russian[3] == "!");
}
