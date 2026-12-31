// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <chrono>

#include "common/common_types.h"

namespace Common {

struct SteadyClock {
    using rep = s64;
    using period = std::nano;
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<SteadyClock>;

    static constexpr bool is_steady = true;

    [[nodiscard]] static time_point Now() noexcept;
};

struct RealTimeClock {
    using rep = s64;
    using period = std::nano;
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<RealTimeClock>;

    static constexpr bool is_steady = false;

    [[nodiscard]] static time_point Now() noexcept;
};

/// How long the host has slept since it booted. The guest's counter (WallClock) stands still then.
/// Zero where that is not known.
[[nodiscard]] std::chrono::nanoseconds HostSuspendedTime() noexcept;

} // namespace Common
