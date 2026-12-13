// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "common/settings_enums.h"

namespace Tegra {

/// Report timestamps. `ns` (a Switch 2 title with the GPU clock Normal): nanoseconds, the clock
/// such titles calibrate against CPU time and the display. Else GPU ticks scaled by the clock, as
/// Maxwell has them.
template <typename Timing>
[[nodiscard]] u64 ReadGpuTimestamp(const Timing& timing, bool ns, Settings::GpuClock clock) {
    if (ns) {
        return static_cast<u64>(timing.GetGlobalTimeNs().count());
    }
    const u64 ticks = timing.GetGPUTicks();
    switch (clock) {
    case Settings::GpuClock::Boost:
        return ticks / 256;
    case Settings::GpuClock::Overclock:
        return ticks / 512;
    default:
        return ticks;
    }
}

} // namespace Tegra
