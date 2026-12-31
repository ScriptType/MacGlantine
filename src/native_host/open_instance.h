// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Another instance of the app, opened the way Finder opens it. The only way to a further game and
// to a relaunch: see common/start_request.h for why the program never replaces itself.

#pragma once

#include <functional>
#include <string>

#include "common/start_request.h"

namespace NativeHost {

/// Why no other instance could be opened now, for the player ("": it could). Asked before a
/// running game is stopped.
[[nodiscard]] std::string WhyNotOpen(const Common::StartRequest& request);
/// The graphics chip stands still (Common::HostFault::Standstill): no instance is opened.
constexpr const char* chip_stands =
    "The graphics chip stopped responding. Save your work in other apps, quit MacGlantine, then "
    "restart the Mac.";

/// Asks macOS to open one with `request`. `answered` runs at most once, on the main thread: with ""
/// and the new process's id when macOS has opened it, else with the reason and 0. "Opened" does not
/// mean that the new instance works: this process stays until that one has said so itself.
/// `activate`: the new instance comes to the front.
void OpenInstance(const Common::StartRequest& request, bool activate,
                  std::function<void(const std::string& error, int process)> answered);

} // namespace NativeHost
