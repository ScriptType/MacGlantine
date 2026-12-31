// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <utility>

#include "common/common_types.h"

namespace NativeHost {

/// What the log, and with it the diagnostics export, says about the pictures of a running game: one
/// line a minute, and one when it stands still. Fed by the stats tick (App::StatsTick, twice a
/// second), whose numbers it uses; it only keeps when the last picture came.
class PictureWatch {
public:
    using Clock = std::chrono::steady_clock;

    /// Loading screens of some games hold one picture for a few seconds.
    static constexpr std::chrono::seconds StandsStill{10};
    /// Ticks further apart than this: the Mac slept or the app was held up, not the game.
    static constexpr std::chrono::seconds TickGap{5};

    enum class Event {
        None,
        StoodStill, ///< No new picture for StandsStill, told once
        GoesOn,     ///< The first picture after that; `seconds` without one
        Minute,     ///< `average` and `lowest` pictures a second of the last minute
    };

    struct Result {
        Event event{Event::None};
        s64 seconds{};
        double average{};
        double lowest{};
    };

    /// The game does not run (paused, loading, stopping): nothing is expected of it.
    void Reset() {
        *this = {};
    }

    Result Tick(Clock::time_point now, double fps) {
        if (last_tick == Clock::time_point{} || now - last_tick > TickGap) {
            *this = {};
            last_picture = minute_start = now;
        }
        last_tick = now;
        ++ticks;
        sum += fps;
        lowest = ticks == 1 ? fps : (std::min)(lowest, fps);
        if (fps > 0.0) {
            const auto without = now - std::exchange(last_picture, now);
            if (std::exchange(told, false)) {
                return {Event::GoesOn, std::chrono::round<std::chrono::seconds>(without).count()};
            }
        } else if (!told && now - last_picture >= StandsStill) {
            told = true;
            return {Event::StoodStill,
                    std::chrono::round<std::chrono::seconds>(now - last_picture).count()};
        }
        if (now - minute_start < std::chrono::minutes{1}) {
            return {};
        }
        const Result minute{Event::Minute, 60, sum / ticks, lowest};
        minute_start = now;
        ticks = 0;
        sum = 0.0;
        return minute;
    }

private:
    Clock::time_point last_tick{};
    Clock::time_point last_picture{};
    Clock::time_point minute_start{};
    bool told{};
    u32 ticks{};
    double sum{};
    double lowest{};
};

} // namespace NativeHost
