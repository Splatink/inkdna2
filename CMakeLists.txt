cmake_minimum_required(VERSION 3.21)
project(InkDNA2 LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(INK_ROCBLAS "AUTO" CACHE STRING "Enable FP32 rocBLAS prefill (AUTO, ON, or OFF)")
set_property(CACHE INK_ROCBLAS PROPERTY STRINGS AUTO ON OFF)
find_program(INK_HIPCC NAMES hipcc HINTS ENV ROCM_PATH PATH_SUFFIXES bin REQUIRED)
find_path(INK_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS ENV ROCM_PATH PATH_SUFFIXES include REQUIRED)
find_library(INK_HIP_RUNTIME amdhip64 HINTS ENV ROCM_PATH PATH_SUFFIXES lib lib64 REQUIRED)
find_path(INK_PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
find_library(INK_PCRE2_LIBRARY pcre2-8 REQUIRED)
find_package(CURL 7.85 REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PkgConfig REQUIRED)
pkg_check_modules(INK_SOUP REQUIRED IMPORTED_TARGET libsoup-3.0>=3.2)
find_path(INK_JSON_INCLUDE_DIR json-c/json.h REQUIRED)
find_library(INK_JSON_LIBRARY json-c REQUIRED)
set(CURSES_NEED_WIDE TRUE)
find_package(Curses REQUIRED)

add_executable(inkdna
    src/api_reply.c
    src/api_request.c
    src/chat_decode.c
    src/common.c
    src/engine.c
    src/gguf.c
    src/main.c
    src/model.c
    src/sampling.c
    src/server.c
    src/telemetry.c
    src/tokenizer.c
    src/tui.c
    src/verify.c
    src/verify_quant.c
)
set_target_properties(inkdna PROPERTIES
    C_STANDARD 23
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
)
target_compile_definitions(inkdna PRIVATE _GNU_SOURCE __HIP_PLATFORM_AMD__)
target_compile_options(inkdna PRIVATE -Wall -Wextra)
target_include_directories(inkdna PRIVATE "${INK_HIP_INCLUDE_DIR}" "${INK_PCRE2_INCLUDE_DIR}"
    "${INK_JSON_INCLUDE_DIR}" ${CURSES_INCLUDE_DIRS})
target_link_libraries(inkdna PRIVATE "${INK_HIP_RUNTIME}" "${INK_PCRE2_LIBRARY}" "${CMAKE_DL_LIBS}"
    CURL::libcurl OpenSSL::Crypto PkgConfig::INK_SOUP "${INK_JSON_LIBRARY}" ${CURSES_LIBRARIES} m)

set(ink_hip_definitions)
if(INK_ROCBLAS)
    find_path(INK_ROCBLAS_INCLUDE_DIR rocblas/rocblas.h HINTS ENV ROCM_PATH PATH_SUFFIXES include)
    find_library(INK_ROCBLAS_LIBRARY rocblas HINTS ENV ROCM_PATH PATH_SUFFIXES lib lib64)
    if(INK_ROCBLAS_INCLUDE_DIR AND INK_ROCBLAS_LIBRARY)
        message(STATUS "rocBLAS prefill enabled")
        target_compile_definitions(inkdna PRIVATE INK_ROCBLAS)
        target_include_directories(inkdna PRIVATE "${INK_ROCBLAS_INCLUDE_DIR}")
        target_link_libraries(inkdna PRIVATE "${INK_ROCBLAS_LIBRARY}")
        list(APPEND ink_hip_definitions -DINK_ROCBLAS)
    elseif(INK_ROCBLAS STREQUAL "AUTO")
        message(STATUS "rocBLAS development files unavailable, using native prefill")
    else()
        message(FATAL_ERROR "INK_ROCBLAS requires rocBLAS headers and library")
    endif()
endif()

# Embed the HIP code object in the executable. Retain the intermediate for replay probes.
set(ink_code_object "${CMAKE_CURRENT_BINARY_DIR}/kernels.co")
add_custom_command(
    OUTPUT "${ink_code_object}"
    COMMAND "${INK_HIPCC}" --genco --offload-arch=gfx1030 -mno-wavefrontsize64
            "$<IF:$<CONFIG:Debug>,-O0,-O3>" "$<$<CONFIG:Debug>:-g>"
            ${ink_hip_definitions} "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.hip" -o "${ink_code_object}"
    DEPENDS "${INK_HIPCC}" src/kernels.hip src/kernel_types.h src/quant_device.h src/codebooks.inc
    COMMENT "Compiling wave32 HIP kernels for gfx1030"
    COMMAND_EXPAND_LISTS
    VERBATIM
)
set(ink_embedded_kernels "${CMAKE_CURRENT_BINARY_DIR}/embedded_kernels.c")
configure_file(src/embedded_kernels.c.in "${ink_embedded_kernels}" @ONLY)
set_source_files_properties("${ink_embedded_kernels}" PROPERTIES OBJECT_DEPENDS "${ink_code_object}")
target_sources(inkdna PRIVATE "${ink_embedded_kernels}")
