# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2023 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_library(frontend_common STATIC
    config.cpp
    config.h
    content_manager.h
    controller_hotkeys.h controller_hotkeys.cpp
    emu_thread.h emu_thread.cpp
    firmware_install.h
    firmware_install.cpp
    harness_hooks.h harness_hooks.cpp
    firmware_manager.h
    firmware_manager.cpp
    data_manager.h data_manager.cpp
    atomic_file.h atomic_file.cpp
    game_library.h game_library.cpp
    key_codes.h key_codes.cpp
    library_service.h library_service.cpp
    play_time_manager.cpp
    play_time_manager.h
    save_history.h save_history.cpp save_history_paths.cpp
    settings_generator.h settings_generator.cpp
    setting_labels.h setting_labels.cpp
    shell_config.h shell_config.cpp
    shell_settings.h shell_settings.cpp
    mod_manager.h mod_manager.cpp
    move_in.h move_in.cpp move_in_copy.cpp)

if (ENABLE_UPDATE_CHECKER)
    target_link_libraries(frontend_common PRIVATE httplib::httplib)
    target_link_libraries(frontend_common PRIVATE nlohmann_json::nlohmann_json)
    target_sources(frontend_common PRIVATE
        update_checker.cpp
        update_checker.h)
    target_link_libraries(frontend_common PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()

create_target_directory_groups(frontend_common)
target_link_libraries(frontend_common
    PUBLIC core SimpleIni::SimpleIni frozen::frozen-headers
    PRIVATE common input_common Boost::headers nlohmann_json::nlohmann_json)

# Prints the library records of game files as JSON lines (extractor checks and scan timings).
add_executable(glantine-library-dump EXCLUDE_FROM_ALL library_dump.cpp)
target_link_libraries(glantine-library-dump PRIVATE frontend_common common core video_core
    OpenSSL::Crypto ${PLATFORM_LIBRARIES} Threads::Threads)
if (NOT MSVC)
    target_compile_options(glantine-library-dump PRIVATE -Wno-conversion -Wno-unused-variable
        -Wno-unused-parameter -Wno-missing-field-initializers)
endif()
