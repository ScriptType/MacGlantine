// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

/// The system's memory pressure (macOS: a dispatch memory-pressure source), published as a level
/// that slow periodic code reads. The handler itself only stores the level, counts the event and
/// hands the allocator's free pages back (malloc_zone_pressure_relief): nothing in it sweeps a
/// cache or takes a lock of the emulation.
namespace Common::MemoryPressure {

enum class Level : u32 {
    Normal,
    Warning,
    Critical,
};

/// Starts the source (once per process; later calls do nothing).
void Start();

[[nodiscard]] Level Current() noexcept;

/// Warning and critical notifications so far: a reader that remembers the count sees each one.
[[nodiscard]] u64 Events() noexcept;

} // namespace Common::MemoryPressure
