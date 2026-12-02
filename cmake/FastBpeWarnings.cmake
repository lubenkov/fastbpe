function(fastbpe_set_warnings target)
    cmake_parse_arguments(ARG "NO_WERROR" "" "" ${ARGN})
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            /permissive-
            /utf-8
            /Zc:__cplusplus
            /EHsc
        )
        if(FASTBPE_WARNINGS_AS_ERRORS AND NOT ARG_NO_WERROR)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wnon-virtual-dtor
            -Wold-style-cast
            -Wcast-qual
            -Wunused
            -Woverloaded-virtual
            -Wnull-dereference
        )
        if(FASTBPE_WARNINGS_AS_ERRORS AND NOT ARG_NO_WERROR)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()
