include(FetchContent)

FetchContent_Declare(
    Catch2
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(Catch2)

add_executable(fastbpe_tests
    test_bpe.cpp
    test_pretokenizer.cpp
    test_threads.cpp
    test_tokenizer.cpp
    test_unicode.cpp
    test_utf8.cpp
)
target_link_libraries(fastbpe_tests PRIVATE fastbpe Catch2::Catch2WithMain)
target_include_directories(fastbpe_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
fastbpe_set_warnings(fastbpe_tests)
target_compile_definitions(fastbpe_tests PRIVATE
    FASTBPE_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    FASTBPE_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/data"
)

include(Catch)
catch_discover_tests(fastbpe_tests)
