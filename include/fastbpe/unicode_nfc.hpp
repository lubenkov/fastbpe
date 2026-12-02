#pragma once

#include <string>
#include <string_view>

namespace fastbpe {

class NfcNormalizer {
public:
    [[nodiscard]] static bool is_normalized(std::string_view text) noexcept;

    [[nodiscard]] static std::string_view normalize(std::string_view input, std::string& scratch);
};

}  // namespace fastbpe
