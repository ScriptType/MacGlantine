# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# The app (bin/glantine.app): the native host under the SwiftUI/AppKit shell. The Swift library
# and the bridge files are in src/yuzu/native_shell; the host side (NativeShell::Host, host.mm)
# is here. Included from src/yuzu/CMakeLists.txt (Swift and Objective-C++ are enabled there).

set(_bridge "${CMAKE_SOURCE_DIR}/src/yuzu/native_shell/bridge")
set(_dist "${CMAKE_SOURCE_DIR}/dist")
set(_resources "${_dist}/glantine.icns" "${_dist}/Assets.car" "${_dist}/nx2_switches.txt")

add_executable(glantine_native MACOSX_BUNDLE
    app.h
    app.mm
    game_window.h
    game_window.mm
    host.mm
    main.mm
    open_instance.mm
    path_watcher.h
    path_watcher.mm
    picture_watch.h
    vma.cpp
    ${CMAKE_SOURCE_DIR}/src/yuzu/startup_checks.cpp
    ${CMAKE_SOURCE_DIR}/src/yuzu/startup_checks.h
    ${CMAKE_SOURCE_DIR}/src/yuzu/util/macos_sleep.cpp
    ${CMAKE_SOURCE_DIR}/src/yuzu/util/macos_sleep.h
    ${CMAKE_SOURCE_DIR}/src/yuzu/native_shell/native_shell.h
    ${_bridge}/bridge_app.mm
    ${_bridge}/bridge_applets.mm
    ${_bridge}/bridge_input.cpp
    ${_bridge}/bridge_internal.h
    ${_bridge}/bridge_history.cpp
    ${_bridge}/bridge_library.cpp
    ${_bridge}/bridge_movein.cpp
    ${_bridge}/bridge_pads.cpp
    ${_bridge}/bridge_session.cpp
    ${_bridge}/bridge_settings.cpp
    ${_bridge}/bridge_setup.cpp
    ${_bridge}/bridge_tools.cpp
    ${_bridge}/bridge_users.cpp
    ${_bridge}/eg_bridge.h
    ${_bridge}/eg_shell.h
    ${_resources})

# The host's own Objective-C++ uses ARC (the bridge files manage their objects by hand).
set_source_files_properties(app.mm game_window.mm host.mm main.mm open_instance.mm path_watcher.mm
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(${_resources} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)

set_target_properties(glantine_native PROPERTIES
    OUTPUT_NAME "glantine"
    AUTOMOC OFF AUTOUIC OFF AUTORCC OFF
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_SOURCE_DIR}/src/yuzu/Info.plist"
    # CMake would pick swiftc to link (Swift dependency), which drops the C++ deployment target.
    LINKER_LANGUAGE CXX)

target_link_libraries(glantine_native PRIVATE
    glantine_native_shell
    common core input_common frontend_common hid_core network video_core
    nlohmann_json::nlohmann_json Boost::headers Threads::Threads
    "-framework AppKit" "-framework SwiftUI" "-framework QuartzCore" "-framework ImageIO"
    "-framework UniformTypeIdentifiers" "-framework IOKit" "-framework CoreGraphics"
    "-framework CoreSpotlight")

# Official builds: Sparkle.framework goes into Contents/Frameworks (package.sh drops its headers
# and XPC services, sign.sh signs its helpers).
if (GLANTINE_UPDATER)
    target_link_options(glantine_native PRIVATE "-F${Sparkle_SOURCE_DIR}"
        "-Wl,-rpath,@loader_path/../Frameworks")
    target_link_libraries(glantine_native PRIVATE "-framework Sparkle")
    add_custom_command(TARGET glantine_native POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
                $<TARGET_BUNDLE_CONTENT_DIR:glantine_native>/Frameworks
        COMMAND ${CMAKE_COMMAND} -E rm -rf
                $<TARGET_BUNDLE_CONTENT_DIR:glantine_native>/Frameworks/Sparkle.framework
        COMMAND ditto ${Sparkle_SOURCE_DIR}/Sparkle.framework
                $<TARGET_BUNDLE_CONTENT_DIR:glantine_native>/Frameworks/Sparkle.framework
        COMMENT "Copying Sparkle.framework into the app")
else()
    # A build folder that had the option on keeps no framework the executable no longer links.
    add_custom_command(TARGET glantine_native POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -rf
                $<TARGET_BUNDLE_CONTENT_DIR:glantine_native>/Frameworks/Sparkle.framework)
endif()

target_compile_definitions(glantine_native PRIVATE
    GLANTINE_SOURCE_URL="${GLANTINE_SOURCE_URL}")

target_compile_options(glantine_native PRIVATE
    $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-Wno-conversion>
    $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-Wno-unused-variable>
    $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-Wno-missing-field-initializers>)

# Hypervisor.framework needs this entitlement; an ad-hoc signature carries it for local builds.
# Signed outside the bundle: in place, codesign checks the whole bundle.
add_custom_command(TARGET glantine_native POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:glantine_native>
            ${CMAKE_CURRENT_BINARY_DIR}/glantine-sign
    COMMAND codesign --force --sign - --entitlements
            ${CMAKE_SOURCE_DIR}/src/yuzu/hypervisor.entitlements
            ${CMAKE_CURRENT_BINARY_DIR}/glantine-sign
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_BINARY_DIR}/glantine-sign
            $<TARGET_FILE:glantine_native>
    COMMENT "Signing the native host with the hypervisor entitlement")

create_target_directory_groups(glantine_native)
