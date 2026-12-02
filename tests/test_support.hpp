#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

namespace fastbpe::test {

inline std::string env_or_empty(const char* name) {
#if defined(_MSC_VER)
    char* buffer = nullptr;
    std::size_t size = 0;
    if (_dupenv_s(&buffer, &size, name) == 0 && buffer != nullptr) {
        std::string value(buffer);
        std::free(buffer);
        return value;
    }
    return {};
#else
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
#endif
}

inline std::string fixture_dir() {
    const std::string env = env_or_empty("FASTBPE_FIXTURE_DIR");
    return env.empty() ? std::string(FASTBPE_FIXTURE_DIR) : env;
}

inline std::string fixture_path(std::string_view name) {
    std::string path = fixture_dir();
    path += '/';
    path += name;
    return path;
}

inline std::string real_tokenizer_dir() {
    const std::string env = env_or_empty("FASTBPE_REAL_TOKENIZER_DIR");
    return env.empty() ? std::string(FASTBPE_SOURCE_DIR) + "/.cache/fixtures" : env;
}

inline std::string real_tokenizer_path(std::string_view name) {
    std::string path = real_tokenizer_dir();
    path += '/';
    path += name;
    return path;
}

}  // namespace fastbpe::test
