// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

// The host display's vblank grid, for pacing presents to the screen rather than to a free-running
// timer. On macOS a CVDisplayLink on the main display reports each vblank; elsewhere (or until the
// link has fired) the grid is a 60 Hz steady-clock grid. Times are nanoseconds of NowNs(): on
// macOS mach_absolute_time (CLOCK_UPTIME_RAW), the clock of CVDisplayLink host times, CAMetal
// presentAtTime: and presentedTime, and so of VK_GOOGLE_display_timing on Vulkan-on-Metal drivers.
namespace Common::DisplayClock {

struct Grid {
    u64 period_ns;     ///< Refresh period of the display.
    u64 vblank_ns;     ///< A recent vblank (any vblank: the grid is vblank_ns + k * period_ns).
    bool from_display; ///< False: steady 60 Hz fallback, not locked to a display.
};

/// The frame cadence for a target interval (16.67 ms at 60 fps and 100 % speed) on a grid.
struct Cadence {
    u64 tick_ns; ///< stride * period when locked, else the interval itself.
    u32 stride;  ///< Vblanks per frame when locked (2 at 60 fps on a 120 Hz display), else 0.
    bool locked; ///< The interval is a whole number of display refreshes (within 0.5 %).
};

/// Display pacing on/off. EDEN_NX2_VSYNC_PACING=1 forces it on, =0 off (steady-clock pacing
/// as before); unset, it is on only where presents can name their vblank
/// (SetTargetTimePresents: VK_GOOGLE_display_timing). Without that (KosmicKrisp) sleeping to the
/// target measured worse than presenting at once.
[[nodiscard]] bool PacingEnabled();

/// The renderer reports whether its presents carry a target time.
void SetTargetTimePresents(bool supported);

[[nodiscard]] u64 NowNs();

/// Sleeps until NowNs() >= deadline_ns (returns at once for a past deadline).
void SleepUntil(u64 deadline_ns);

/// The current grid; starts the display link on first use.
[[nodiscard]] Grid Get();

[[nodiscard]] Cadence CadenceFor(const Grid& grid, u64 interval_ns);

/// The guest's frame cadence, from its presents (nx2:vi2 229 word 12): a frame every
/// `swap_interval` refreshes of a `refresh_rate` Hz display. 1 at 60 Hz until a present sets it.
/// Published by the guest's present pacing, read by the host present's cadence.
void SetGuestSwap(u32 swap_interval, u32 refresh_rate);

/// The guest frame interval at `speed_percent` % speed (16.67 ms at interval 1, 60 Hz, 100 %).
[[nodiscard]] u64 GuestFrameIntervalNs(u32 speed_percent);

/// First vblank at or after t.
[[nodiscard]] u64 NextVblank(const Grid& grid, u64 t);

/// The vblank nearest to t.
[[nodiscard]] u64 NearestVblank(const Grid& grid, u64 t);

} // namespace Common::DisplayClock
