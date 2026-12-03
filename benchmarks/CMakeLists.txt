add_executable(fastbpe_bench bench.cpp)
target_link_libraries(fastbpe_bench PRIVATE fastbpe)
fastbpe_set_warnings(fastbpe_bench)
target_compile_definitions(fastbpe_bench PRIVATE FASTBPE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
