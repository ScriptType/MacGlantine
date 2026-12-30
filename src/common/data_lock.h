// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Only one process at a time may write the saves of a data folder. A session that did not stop is
// left behind in its process while another instance of the program goes on, and a second instance
// can be opened by hand. Model: formal-v3/next-game (formal5); its rules are named below.

#pragma once

#include <chrono>
#include <filesystem>

namespace Common {

enum class DataLock {
    Ours,   ///< From now on until this process has ended (its last thread is gone)
    Open,   ///< Another process has it
    Ending, ///< The same, and that one is about to end (MarkDataLockEnding)
    /// The volume has no file locks (some network volumes), or it is full and the file was never
    /// made (it is never deleted): nobody can have it. Playing goes on
    /// there as it did without a lock; only an instance that was opened for a further game waits
    /// until the process that asked for it is gone (common/start_request.h, StarterIsGone).
    Unsupported,
    Failed, ///< The file cannot be made or locked: treated like Open, nothing may be written
};

/// Takes the lock of `folder` and keeps it: every process that loads a game or writes saves asks
/// first. There is no way to give it back or to ask without taking it (two that only look would
/// both find it free). Called again it answers at once. Waits up to `wait` for another process.
[[nodiscard]] DataLock TakeDataLock(const std::filesystem::path& folder,
                                    std::chrono::milliseconds wait = {});

/// This process has the lock and is about to end, though a thread stuck in the driver can keep it
/// (`ending` false: it stays after all). Only for what another instance tells the player.
void MarkDataLockEnding(bool ending);

} // namespace Common
