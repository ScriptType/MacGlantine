# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# The app: the SwiftUI/AppKit shell (native_shell) on the native host (src/native_host). What is
# left in this folder is shared by both: the shell's sources and bridge, the bundle's Info.plist
# and entitlements, the startup driver check and the sleep assertion.

# Swift and Objective-C++ are enabled here, the highest directory whose targets use them.
enable_language(Swift)
enable_language(OBJCXX)
add_subdirectory(native_shell)
add_subdirectory(${CMAKE_SOURCE_DIR}/src/native_host ${CMAKE_BINARY_DIR}/src/native_host)
