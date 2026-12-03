cmake_minimum_required(VERSION 3.20)

project(fastbpe VERSION 0.1.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(FastBpeWarnings)

option(FASTBPE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(DEFINED SKBUILD)
    set(FASTBPE_BUILD_TESTS_DEFAULT OFF)
    set(FASTBPE_BUILD_BENCHMARKS_DEFAULT OFF)
    set(FASTBPE_BUILD_PYTHON_DEFAULT ON)
else()
    set(FASTBPE_BUILD_TESTS_DEFAULT ON)
    set(FASTBPE_BUILD_BENCHMARKS_DEFAULT ON)
    set(FASTBPE_BUILD_PYTHON_DEFAULT OFF)
endif()

option(FASTBPE_BUILD_TESTS "Build the Catch2 test suite" ${FASTBPE_BUILD_TESTS_DEFAULT})
option(FASTBPE_BUILD_BENCHMARKS "Build the C++ benchmarks" ${FASTBPE_BUILD_BENCHMARKS_DEFAULT})
option(FASTBPE_BUILD_PYTHON "Build the nanobind Python extension" ${FASTBPE_BUILD_PYTHON_DEFAULT})

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

set(FASTBPE_SOURCES
    src/added_tokens.cpp
    src/bpe.cpp
    src/cache.cpp
    src/flat_pair_map.cpp
    src/json_loader.cpp
    src/pretokenizer.cpp
    src/thread_pool.cpp
    src/tokenizer.cpp
    src/unicode_nfc.cpp
    src/version.cpp
)

add_library(fastbpe ${FASTBPE_SOURCES})
add_library(fastbpe::fastbpe ALIAS fastbpe)

configure_file(
    "${PROJECT_SOURCE_DIR}/include/fastbpe/version.hpp.in"
    "${PROJECT_BINARY_DIR}/include/fastbpe/version.hpp"
    @ONLY
)

target_include_directories(fastbpe
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

fastbpe_set_warnings(fastbpe)

target_link_libraries(fastbpe PRIVATE nlohmann_json::nlohmann_json)

find_package(Threads REQUIRED)
target_link_libraries(fastbpe PUBLIC Threads::Threads)

if(FASTBPE_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()

if(FASTBPE_BUILD_BENCHMARKS AND EXISTS "${PROJECT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
    add_subdirectory(benchmarks)
endif()

if(FASTBPE_BUILD_PYTHON)
    find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT DEFINED nanobind_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_VARIABLE FASTBPE_NANOBIND_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE FASTBPE_NANOBIND_PROBE
        )
        if(FASTBPE_NANOBIND_PROBE EQUAL 0)
            set(nanobind_DIR "${FASTBPE_NANOBIND_CMAKE_DIR}")
        endif()
    endif()
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_fastbpe NB_STATIC src/python/bindings.cpp)
    target_link_libraries(_fastbpe PRIVATE fastbpe)
    fastbpe_set_warnings(_fastbpe NO_WERROR)
    install(TARGETS _fastbpe LIBRARY DESTINATION fastbpe)
endif()


