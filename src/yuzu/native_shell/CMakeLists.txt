# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Native shell (the macOS UI): the SwiftUI/AppKit code
# as a static library, linked into the yuzu (glantine) target together with the bridge
# (bridge/*.mm, *.cpp, compiled as part of yuzu; see src/yuzu/CMakeLists.txt). Swift reaches C++
# only through bridge/eg_bridge.h, imported as the clang module GlantineBridge
# (bridge/module.modulemap).

# Directory-wide definitions such as BUILD_ID="..." are C/C++ only; swiftc takes names without
# values and refuses the rest.
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")

add_library(glantine_native_shell STATIC
    Sources/App/AboutWindow.swift
    Sources/App/Diagnostics.swift
    Sources/App/DockMenu.swift
    Sources/App/EntryPoints.swift
    Sources/App/MainMenu.swift
    Sources/App/Shell.swift
    Sources/App/Spotlight.swift
    Sources/App/Updates.swift
    Sources/Common/AppPad.swift
    Sources/Common/Bridge.swift
    Sources/Common/ControllerWatch.swift
    Sources/Common/Log.swift
    Sources/Common/SheetHost.swift
    Sources/Common/Theme.swift
    Sources/Game/Applets.swift
    Sources/Game/GameBar.swift
    Sources/Game/GameController.swift
    Sources/Game/GameViews.swift
    Sources/Game/HUD.swift
    Sources/Game/OverlayPanel.swift
    Sources/Game/SeatLostPause.swift
    Sources/Game/SessionModel.swift
    Sources/Library/GameActions.swift
    Sources/Library/Covers.swift
    Sources/Library/GameArtwork.swift
    Sources/Library/GameSettingsSheet.swift
    Sources/Library/HistoryViews.swift
    Sources/Library/InspectorView.swift
    Sources/Library/LibraryModel.swift
    Sources/Library/LibraryView.swift
    Sources/Library/LibraryWindow.swift
    Sources/Library/MoveIn.swift
    Sources/Library/SetupView.swift
    Sources/Library/Showcase.swift
    Sources/Library/WelcomeFlow.swift
    Sources/Settings/ControllersSheet.swift
    Sources/Settings/HelpPane.swift
    Sources/Settings/HotkeysSection.swift
    Sources/Settings/OverlaysPane.swift
    Sources/Settings/OverviewPane.swift
    Sources/Settings/PadActions.swift
    Sources/Settings/Preferences.swift
    Sources/Settings/LowMemory.swift
    Sources/Settings/Presets.swift
    Sources/Settings/SettingRow.swift
    Sources/Settings/SettingsDesign.swift
    Sources/Settings/SettingsGuide.swift
    Sources/Settings/SettingsModel.swift
    Sources/Settings/SettingsPanes.swift
    Sources/Settings/SettingsWindow.swift
    Sources/Settings/UIScript.swift
    Sources/Settings/UsersSection.swift
    Sources/Setup/SetupModel.swift
    Sources/Setup/TaskSheet.swift
)
set_target_properties(glantine_native_shell PROPERTIES
    Swift_LANGUAGE_VERSION 6 AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
# Same deployment target as the C++ code (swiftc defaults to the host OS).
target_compile_options(glantine_native_shell PRIVATE
    $<$<COMPILE_LANGUAGE:Swift>:-parse-as-library>
    # No path of the build machine in the Swift objects.
    "SHELL:-file-prefix-map ${CMAKE_SOURCE_DIR}/="
    "SHELL:-target ${CMAKE_SYSTEM_PROCESSOR}-apple-macosx${CMAKE_OSX_DEPLOYMENT_TARGET}")
target_include_directories(glantine_native_shell PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bridge")
# Official builds (GLANTINE_UPDATER): Sparkle for "Check for Updates…" (Sources/App/Updates.swift).
if (GLANTINE_UPDATER)
    target_compile_definitions(glantine_native_shell PRIVATE GLANTINE_UPDATER)
    target_compile_options(glantine_native_shell PRIVATE "SHELL:-F ${Sparkle_SOURCE_DIR}")
endif()

# The executable links with clang++ (see src/yuzu/CMakeLists.txt), so the Swift runtime libraries the
# object autolinks (-lswiftCore, ...) are looked up in the SDK (.tbd stubs for /usr/lib/swift) and the
# toolchain (static back-deployment shims).
set(_sdk "${CMAKE_OSX_SYSROOT}")
if (NOT _sdk)
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE _sdk OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
execute_process(COMMAND xcrun --find swiftc OUTPUT_VARIABLE _swiftc OUTPUT_STRIP_TRAILING_WHITESPACE)
get_filename_component(_toolchain "${_swiftc}" DIRECTORY)
target_link_directories(glantine_native_shell INTERFACE
    "${_sdk}/usr/lib/swift" "${_toolchain}/../lib/swift/macosx")
