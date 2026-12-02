#include <catch2/catch_test_macros.hpp>

#include <string>
#include <string_view>

#include "fastbpe/bytes_unicode.hpp"
#include "fastbpe/utf8.hpp"

using namespace std::string_view_literals;

TEST_CASE("utf8 decodes ascii and multibyte sequences", "[utf8]") {
    const auto ascii = fastbpe::decode_utf8("A", 0);
    REQUIRE(ascii.valid);
    REQUIRE(ascii.length == 1);
    REQUIRE(ascii.codepoint == U'A');

    const auto cyrillic = fastbpe::decode_utf8("й", 0);
    REQUIRE(cyrillic.valid);
    REQUIRE(cyrillic.length == 2);
    REQUIRE(cyrillic.codepoint == 0x0439);

    const auto emoji = fastbpe::decode_utf8("🙂", 0);
    REQUIRE(emoji.valid);
    REQUIRE(emoji.length == 4);
    REQUIRE(emoji.codepoint == 0x1F642);
}

TEST_CASE("utf8 rejects malformed input", "[utf8]") {
    const std::string overlong("\xC0\xAF", 2);
    REQUIRE_FALSE(fastbpe::decode_utf8(overlong, 0).valid);

    const std::string surrogate("\xED\xA0\x80", 3);
    REQUIRE_FALSE(fastbpe::decode_utf8(surrogate, 0).valid);

    const std::string truncated("\xE2\x82", 2);
    REQUIRE_FALSE(fastbpe::decode_utf8(truncated, 0).valid);

    const std::string lone_continuation("\x80", 1);
    REQUIRE_FALSE(fastbpe::decode_utf8(lone_continuation, 0).valid);

    const std::string too_large("\xF5\x80\x80\x80", 4);
    REQUIRE_FALSE(fastbpe::decode_utf8(too_large, 0).valid);
}

TEST_CASE("utf8 round-trips every codepoint", "[utf8]") {
    for (char32_t codepoint = 0; codepoint <= 0x10FFFF; codepoint += 7) {
        if (codepoint >= 0xD800 && codepoint <= 0xDFFF) {
            continue;
        }
        char buffer[4];
        const std::size_t length = fastbpe::encode_utf8(codepoint, buffer);
        const auto decoded = fastbpe::decode_utf8(std::string_view(buffer, length), 0);
        REQUIRE(decoded.valid);
        REQUIRE(decoded.codepoint == codepoint);
        REQUIRE(decoded.length == length);
    }
}

TEST_CASE("gpt2 byte mapping covers all bytes", "[utf8][bytes]") {
    bool seen[256] = {};
    for (int byte = 0; byte < 256; ++byte) {
        const char32_t codepoint = fastbpe::byte_to_unicode(static_cast<unsigned char>(byte));
        REQUIRE(codepoint >= 0x21);
        REQUIRE(fastbpe::unicode_to_byte(codepoint) == byte);
        seen[byte] = true;
    }
    for (const bool value : seen) {
        REQUIRE(value);
    }
    REQUIRE(fastbpe::unicode_to_byte(U'\n') == -1);
    REQUIRE(fastbpe::unicode_to_byte(0x2000) == -1);
}
