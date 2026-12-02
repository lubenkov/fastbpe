#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "fastbpe/unicode.hpp"
#include "fastbpe/unicode_nfc.hpp"

namespace {

using fastbpe::NfcNormalizer;

std::string normalize(std::string_view input) {
    std::string scratch;
    const std::string_view result = NfcNormalizer::normalize(input, scratch);
    return std::string(result);
}

}  // namespace

TEST_CASE("nfc fast path is zero copy for normalized text", "[unicode][nfc]") {
    const std::string text = "plain ascii text";
    REQUIRE(NfcNormalizer::is_normalized(text));
    std::string scratch = "sentinel";
    const std::string_view result = NfcNormalizer::normalize(text, scratch);
    REQUIRE(result.data() == text.data());
    REQUIRE(scratch == "sentinel");

    const std::string cyrillic = "Привет, мир!";
    REQUIRE(NfcNormalizer::is_normalized(cyrillic));
    REQUIRE(NfcNormalizer::normalize(cyrillic, scratch).data() == cyrillic.data());
}

TEST_CASE("nfc composes decomposed cyrillic", "[unicode][nfc]") {
    const std::string decomposed = "\u0438\u0306";
    REQUIRE_FALSE(NfcNormalizer::is_normalized(decomposed));
    REQUIRE(normalize(decomposed) == "\u0439");

    REQUIRE(normalize("\u0435\u0308") == "\u0451");
    REQUIRE(normalize("\u0418\u0306") == "\u0419");
    REQUIRE(normalize("\u0415\u0308") == "\u0401");
    REQUIRE(normalize("\u0439\u0306") == "\u0439\u0306");
}

TEST_CASE("nfc composes latin accents", "[unicode][nfc]") {
    REQUIRE(normalize("e\u0301") == "\u00E9");
    REQUIRE(normalize("a\u0300") == "\u00E0");
    REQUIRE(normalize("A\u030A") == "\u00C5");
    REQUIRE(normalize("o\u0308") == "\u00F6");
    REQUIRE(normalize("c\u0327") == "\u00E7");
}

TEST_CASE("nfc reorders combining marks canonically", "[unicode][nfc]") {
    const std::string reversed = "a\u0301\u0323";
    const std::string ordered = "a\u0323\u0301";
    REQUIRE(normalize(reversed) == normalize(ordered));
}

TEST_CASE("nfc composes hangul jamo", "[unicode][nfc]") {
    REQUIRE(normalize("\u1100\u1161") == "\uAC00");
    REQUIRE(normalize("\uAC00\u11A8") == "\uAC01");
    REQUIRE(normalize("\u1100\u1161\u11A8") == "\uAC01");
}

TEST_CASE("nfc leaves already composed text alone", "[unicode][nfc]") {
    REQUIRE(normalize("\u0439\u0451") == "\u0439\u0451");
    REQUIRE(normalize("\u00E9") == "\u00E9");
    REQUIRE(NfcNormalizer::is_normalized("\u00E9"));
}

TEST_CASE("nfc preserves invalid utf8 bytes", "[unicode][nfc]") {
    const std::string invalid("\xFF\xFE", 2);
    REQUIRE_FALSE(NfcNormalizer::is_normalized(invalid));
    REQUIRE(normalize(invalid) == invalid);
}

TEST_CASE("unicode category helpers", "[unicode]") {
    REQUIRE(fastbpe::unicode::is_letter(U'a'));
    REQUIRE(fastbpe::unicode::is_letter(0x0439));
    REQUIRE_FALSE(fastbpe::unicode::is_letter(U'1'));
    REQUIRE(fastbpe::unicode::is_number(U'7'));
    REQUIRE(fastbpe::unicode::is_number(0x0661));
    REQUIRE(fastbpe::unicode::is_space(U' '));
    REQUIRE(fastbpe::unicode::is_space(0x00A0));
    REQUIRE_FALSE(fastbpe::unicode::is_space(0x200B));
    REQUIRE(fastbpe::unicode::combining_class(0x0306) == 230);
    REQUIRE(fastbpe::unicode::combining_class(0x0327) == 202);
    REQUIRE(fastbpe::unicode::combining_class(U'a') == 0);
    REQUIRE(fastbpe::unicode::version() == "14.0.0");
}
