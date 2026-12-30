# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project SPDX-License-Identifier:
# GPL-2.0-or-later

if(DEFINED ENV{AZURECIREPO})
    set(BUILD_REPOSITORY $ENV{AZURECIREPO})
endif()
if(DEFINED ENV{TITLEBARFORMATIDLE})
    set(TITLE_BAR_FORMAT_IDLE $ENV{TITLEBARFORMATIDLE})
endif()
if(DEFINED ENV{TITLEBARFORMATRUNNING})
    set(TITLE_BAR_FORMAT_RUNNING $ENV{TITLEBARFORMATRUNNING})
endif()
if(DEFINED ENV{DISPLAYVERSION})
    set(DISPLAY_VERSION $ENV{DISPLAYVERSION})
endif()

include(GenerateSCMRev)

add_library(
    common STATIC
    address_space.cpp
    awake_wait.h
    address_space.h
    algorithm.h
    alignment.h
    announce_multiplayer_room.h
    assert.cpp
    assert.h
    atomic_ops.h
    awake_mutex.h
    bit_field.h
    bit_util.h
    bounded_threadsafe_queue.h
    cityhash.cpp
    cityhash.h
    common_funcs.h
    common_types.h
    concepts.h
    container_hash.h
    data_lock.cpp
    data_lock.h
    demangle.cpp
    demangle.h
    device_power_state.cpp
    device_power_state.h
    display_hdr.cpp
    display_hdr.h
    div_ceil.h
    dynamic_library.cpp
    dynamic_library.h
    elf.h
    error.cpp
    error.h
    fiber.cpp
    fiber.h
    fiber_tls.h
    nx2_frame_timeline.cpp
    nx2_mem_census.cpp
    memory_pressure.cpp
    memory_pressure.h
    nx2_guest_writable.h
    nx2_host_fault.cpp
    nx2_host_fault.h
    nx2_mem_census.h
    nx2_mem_profile.cpp
    nx2_mem_profile.h
    nx2_sched_class.cpp
    nx2_sched_class.h
    nx2_direct_hook.h
    nx2_early_done.h
    nx2_page_gate.h
    nx2_env.h
    nx2_switch_registry.inc
    nx2_switches.cpp
    nx2_switches.h
    start_request.cpp
    start_request.h
    nx2_frame_timeline.h
    fixed_point.h
    free_region_manager.h
    fs/file.cpp
    fs/file.h
    fs/fs.cpp
    fs/fs.h
    fs/fs_paths.h
    fs/fs_types.h
    fs/fs_util.cpp
    fs/fs_util.h
    fs/path_util.cpp
    fs/path_util.h
    hash.h
    heap_tracker.cpp
    heap_tracker.h
    hex_util.cpp
    hex_util.h
    host_memory.cpp
    host_memory.h
    input.h
    intrusive_red_black_tree.h
    literals.h
    logging.cpp
    logging.h
    lz4_compression.cpp
    lz4_compression.h
    math_util.h
    memory_detect.cpp
    memory_detect.h
    multi_level_page_table.cpp
    multi_level_page_table.h
    overflow.h
    page_table.cpp
    page_table.h
    paged_scalar.h
    param_package.cpp
    param_package.h
    parent_of_member.h
    point.h
    range_map.h
    range_mutex.h
    range_sets.h
    range_sets.inc
    ring_buffer.h
    ${CMAKE_CURRENT_BINARY_DIR}/scm_rev.cpp
    scm_rev.h
    scope_exit.h
    spin_recursive_mutex.h
    scratch_buffer.h
    settings.cpp
    settings.h
    settings_common.cpp
    settings_common.h
    settings_enums.h
    settings_input.cpp
    settings_input.h
    settings_setting.h
    slot_vector.h
    socket_types.h
    sound_hold.h
    sparse_large_vector.cpp
    sparse_large_vector.h
    stb.cpp
    stb.h
    display_clock.cpp
    display_clock.h
    steady_clock.cpp
    steady_clock.h
    stream.cpp
    stream.h
    string_util.cpp
    string_util.h
    swap.h
    thread.cpp
    thread.h
    adpf.cpp
    adpf.h
    thread_queue_list.h
    thread_worker.h
    threadsafe_queue.h
    time_zone.cpp
    time_zone.h
    tiny_mt.h
    tree.h
    typed_address.h
    uint128.h
    unique_function.h
    random.cpp
    random.h
    uuid.cpp
    uuid.h
    vector_math.h
    web_result.h
    zbic_compression.cpp
    zbic_compression.h
    zstd_compression.cpp
    zstd_compression.h
    fs/ryujinx_compat.h fs/ryujinx_compat.cpp
    fs/symlink.h fs/symlink.cpp
    cpu_features.cpp
    cpu_features.h
    httplib.h
    net/net.h net/net.cpp
    container/unordered_map.h container/unordered_set.h)

# Built with -fprofile-use (dist.profdata, clang -O2 and up), the bundled ZBIC decoder reports "Data
# corruption detected" on Ocarina of Time's main NSO, which decodes without the profile. The
# instrumented build (-fprofile-generate, pgo/pgogen-dist.sh) fails the same way, so it is neither
# instrumented nor optimized with the profile.
set_source_files_properties(zbic_compression.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${ZBIC_INCLUDE_DIR}"
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wno-unused-function;-Wno-missing-declarations;-Wno-shadow>;$<$<CXX_COMPILER_ID:AppleClang,Clang>:-fno-profile-instr-use;-fno-profile-generate>;$<$<CXX_COMPILER_ID:MSVC>:/wd4505;/wd5245>")

if(WIN32)
    target_sources(common PRIVATE windows/timer_resolution.cpp
        windows/timer_resolution.h)
    target_link_libraries(common PRIVATE ntdll)
endif()

if(NOT WIN32)
    target_sources(common PRIVATE signal_chain.cpp signal_chain.h)
endif()

if(ARCHITECTURE_x86_64)
    target_sources(
        common
        PRIVATE
        x64/rdtsc.cpp
        x64/rdtsc.h
        x64/xbyak.h)
    target_link_libraries(common PRIVATE xbyak::xbyak)
endif()

if(MSVC)
    target_compile_definitions(
        common
        PRIVATE # The standard library doesn't provide any replacement for codecvt
        # yet so we can disable this deprecation warning for the time being.
        _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING)
    target_compile_options(
        common
        PRIVATE /we4242 # 'identifier': conversion from 'type1' to 'type2', possible
        # loss of data
        /we4254 # 'operator': conversion from 'type1:field_bits' to
        # 'type2:field_bits', possible loss of data
        /we4800 # Implicit conversion from 'type' to bool. Possible
        # information loss
    )
else()
    set_source_files_properties(
        stb.cpp
        PROPERTIES
        COMPILE_OPTIONS
        "-Wno-implicit-fallthrough;-Wno-missing-declarations;-Wno-missing-field-initializers")

    # Get around GCC failing with intrinsics in Debug
    if(CXX_GCC AND CMAKE_BUILD_TYPE MATCHES "Debug")
        set_property(
            SOURCE stb.cpp
            APPEND
            PROPERTY COMPILE_OPTIONS ";-O2")
    endif()
endif()

if(CXX_CLANG)
    target_compile_options(common PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-fsized-deallocation>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wunreachable-code-aggressive>)
    target_compile_definitions(
        common
        PRIVATE
        # Clang 14 and earlier have errors when explicitly instantiating
        # Settings::Setting
        $<$<VERSION_LESS:$<CXX_COMPILER_VERSION>,15>:CANNOT_EXPLICITLY_INSTANTIATE>)
endif()

if (BOOST_NO_HEADERS)
    target_link_libraries(common PUBLIC Boost::algorithm Boost::heap Boost::icl Boost::pool)
else()
    target_link_libraries(common PUBLIC Boost::headers)
endif()
target_link_libraries(common PRIVATE OpenSSL::SSL)
target_link_libraries(common PUBLIC Boost::filesystem Boost::context httplib::httplib nlohmann_json::nlohmann_json)

if (lz4_ADDED)
    target_include_directories(common PRIVATE ${lz4_SOURCE_DIR}/lib)
endif()

target_link_libraries(common PUBLIC fmt::fmt stb::headers Threads::Threads)
target_link_libraries(common PRIVATE lz4::lz4 zstd::zstd)
if (APPLE)
    target_link_libraries(common PRIVATE "-framework CoreVideo" "-framework CoreGraphics")
endif()

# Please refer to src/common/demangle.cpp
if (WIN32)
    target_link_libraries(common PRIVATE LLVM::Demangle)
endif()

create_target_directory_groups(common)

# Switch registry check (not part of the build): every EDEN_*/MESA_KK_* name the code reads is in
# nx2_switch_registry.jsonl, every row has a reader and nx2_switch_registry.inc is up to date.
# cmake --build build --target nx2_switch_registry_check
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_custom_target(nx2_switch_registry_check
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/nx2/switch_registry.py check
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMENT "Checking the switch registry against the code"
        VERBATIM)
endif()

# Part of every build: a new way to a writable pointer into guest memory needs a row with its reason
# (tools/nx2/guest_writers.tsv), or its stores would tell no cache.
if (Python3_Interpreter_FOUND)
    add_custom_target(nx2_guest_writers_check
        COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/nx2/guest_writers.py check
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMENT "Checking the writers of guest memory against their list"
        VERBATIM)
    add_dependencies(common nx2_guest_writers_check)
else()
    message(WARNING "No Python: the writers of guest memory are not checked against their list")
endif()
