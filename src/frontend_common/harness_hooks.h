// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Hooks the test harness drives a run with, shared by every frontend that hosts a game (the
// command-line frontend and the app). Each is off unless its environment variable is set, and
// each is polled from the frontend's main loop.

#pragma once

#include "common/common_types.h"

namespace Core {
class System;
}
namespace InputCommon {
class InputSubsystem;
}

namespace HarnessHooks {

/// EDEN_NX2_KEY_SCRIPT="seconds:code,f<presents>:-code,..." (or "@<file>"): presses (code) or
/// releases (-code) keyboard keys that many seconds (`elapsed`, the frontend's key clock) or
/// presents after start.
/// EDEN_NX2_KEY_LIVE=<file>: lines appended to that file are applied as they arrive, one key code
/// per line (negative releases); "<code>@<presents>" presses the key and releases it once that
/// many more presents are done.
/// The codes are those of the frontend's keyboard mapping (its config file).
void RunKeyScript(InputCommon::InputSubsystem& input_subsystem, double elapsed);

/// EDEN_NX2_QUIT_TRIGGER=<file>: true (checked about once a second) while that file exists: the
/// frontend quits as if its window were closed, so a driver ends a run without a signal.
bool QuitTriggerFound();

/// Where a run stands: the window app's new instance for a further game (common/start_request.h)
/// goes on from there instead of starting the scripts over. The clock and the picture count of
/// EDEN_NX2_KEY_SCRIPT start over with each game: a key for 300 s that is still to come is pressed
/// 300 s into the next game. (The command line program runs one game; a script starts the next.)
struct Position {
    u64 key_live_offset{};
    u64 key_script_next{};
};
[[nodiscard]] Position CurrentPosition();
/// Before the first use of the hooks above.
void Resume(Position position);

/// EDEN_NX2_PAUSE_TRIGGER=<file> (test): while that file exists (checked about every 200 ms) the
/// emulation is paused, and it runs again once the file is gone.
void PollPauseTrigger(Core::System& system);

} // namespace HarnessHooks
