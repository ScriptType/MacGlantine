# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# glantine-shader-corpus: runs the shader recompiler over cached and dumped guest shaders
# without the emulator. Not part of `all`: build it with --target glantine-shader-corpus.
# The pipeline cache version the emulator in this tree writes. Paths start at CMAKE_SOURCE_DIR:
# in a shadow tree (tools/shader_corpus.py --src) this directory is a symlink to another worktree.
# With direct memory there are two (CACHE_VERSION_SHARED, CACHE_VERSION_DIRECT): the newer.
file(STRINGS ${CMAKE_SOURCE_DIR}/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp
     cache_version_line REGEX "constexpr u32 CACHE_VERSION(_DIRECT)? = [0-9]+;")
string(REGEX MATCH "= ([0-9]+)" cache_version_match "${cache_version_line}")
set(cache_version "${CMAKE_MATCH_1}")
if (NOT cache_version)
    # Never break the emulator's configure over this tool: leave it out.
    message(WARNING "glantine-shader-corpus: CACHE_VERSION not found in vk_pipeline_cache.cpp; "
                    "not building the tool")
    return()
endif()
add_executable(glantine-shader-corpus EXCLUDE_FROM_ALL
    main.cpp
    # IsPixelFormatInteger, for texture pixel formats read from the cache.
    ${CMAKE_SOURCE_DIR}/src/video_core/surface.cpp
)
target_compile_definitions(glantine-shader-corpus PRIVATE CORPUS_CACHE_VERSION=${cache_version})
# Environment queries that only some trees have: the tool overrides those that exist.
file(READ ${CMAKE_SOURCE_DIR}/src/shader_recompiler/environment.h environment_header)
foreach(query IsNativeProgram HasNativeInstructions IsCbufStorageBufferPointer)
    if (environment_header MATCHES "virtual [^;]*[ ]${query}\\(")
        string(REGEX REPLACE "([a-z])([A-Z])" "\\1_\\2" define "${query}")
        string(TOUPPER "${define}" define)
        target_compile_definitions(glantine-shader-corpus PRIVATE CORPUS_ENV_${define})
    endif()
endforeach()
# Storage warnings: helpers and Info fields that only some trees have.
if (EXISTS ${CMAKE_SOURCE_DIR}/src/shader_recompiler/backend/nvn_storage_descriptor.h)
    target_compile_definitions(glantine-shader-corpus PRIVATE CORPUS_HAS_NVN_STORAGE_DESCRIPTOR)
endif()
file(READ ${CMAKE_SOURCE_DIR}/src/shader_recompiler/shader_info.h info_header)
if (info_header MATCHES "bool native_global_bounds")
    target_compile_definitions(glantine-shader-corpus PRIVATE CORPUS_INFO_NATIVE_GLOBAL_BOUNDS)
endif()
if (info_header MATCHES "u32 static_size")
    target_compile_definitions(glantine-shader-corpus PRIVATE CORPUS_DESC_STATIC_SIZE)
endif()
target_link_libraries(glantine-shader-corpus PRIVATE shader_recompiler common)
create_target_directory_groups(glantine-shader-corpus)
