// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>

#include "common/common_types.h"

namespace VideoCommon {

/// The texture collector's limits, in the terms of the memory use it compares them with.
struct CollectorLimits {
    /// Idle frames an image that can be loaded again stays below `expected` (10 s at 60 fps), and
    /// at `soft` or more.
    static constexpr u64 IdleFrames = 600;
    static constexpr u64 ShortIdleFrames = 120;

    u64 soft;     ///< Shorter idle age, never a write-back
    u64 expected; ///< Write-backs, 25 idle frames
    u64 critical; ///< More of them, 10 idle frames

    /// `budget`: what the driver says this process may use now. KosmicKrisp's follows the
    /// system's free memory: other programs move it, and past it nothing fails.
    /// `ceiling`: the use to stay under where the budget says nothing about that
    /// (Device::GetDeviceMemoryCeiling; nothing enforces it), or 0 where allocations fail at the
    /// budget (a graphics card's memory).
    static constexpr CollectorLimits Make(u64 budget, u64 ceiling) {
        constexpr auto margin = [](u64 limit) { return (std::min)(limit / 8, u64{1} << 30); };
        const u64 hard = ceiling != 0 ? ceiling : budget;
        return {
            .soft = budget - 2 * margin(budget),
            .expected = hard - 2 * margin(hard),
            .critical = hard - margin(hard),
        };
    }

    /// Below `expected`: idle frames before an image that can be loaded again goes.
    static constexpr u64 IdleAge(u64 used, u64 soft) {
        return used >= soft ? ShortIdleFrames : IdleFrames;
    }
};

} // namespace VideoCommon
