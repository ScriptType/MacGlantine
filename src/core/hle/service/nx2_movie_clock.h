// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <optional>

#include "common/common_types.h"

namespace Service {

// The clock a video decoder session (nx2:vdecsvc) drops late frames by: the pts the movie's
// audio has reached. Times are host microseconds; pause_end is when emulation last resumed.
class Nx2MovieClock {
public:
    // A longer gap between acquires is a pause, a longer lag a jump in the stream; both restart
    // the clock.
    static constexpr s64 PauseGap = 1'000'000;
    static constexpr s64 MaxCatchUp = 3'000'000;

    void Reset() {
        offset.reset();
        last_acquire_interval = 0;
    }

    // A client that holds the frame it acquired last through this many of its own presents before
    // it gives an older image back shows frames at its own time.
    static constexpr u64 PacedPresents = 2;

    // The client acquired the frame at pts, at present count presents. The clock starts from the
    // first acquire and runs in real time from there. A frame acquired ahead of the clock doesn't
    // move it: Kirby Air Riders takes a frame before it shows it and holds it until its own clock
    // reaches it, and following those acquires ran the clock ahead of the picture, so 563 of 588
    // frames came out late.
    void Acquired(s64 now, u64 pts, s64 pause_end, u64 presents, s64 frame_interval = 0) {
        const s64 acquired_offset = now - static_cast<s64>(pts);
        if (!offset || now - last_acquire > PauseGap || pause_end > last_acquire ||
            pts < last_acquired_pts || acquired_offset - *offset > MaxCatchUp) {
            offset = acquired_offset;
        }
        last_acquire = now;
        last_acquired_pts = pts;
        last_acquire_presents = presents;
        last_acquire_interval = frame_interval > 0 ? frame_interval : 0;
    }

    // Records the acquired frame's interval when the following frame is decoded while the client
    // still holds it, without overwriting an interval already known for that frame.
    void SetFrameInterval(u64 pts, s64 frame_interval) {
        if (offset && last_acquire_interval == 0 && last_acquired_pts == pts &&
            frame_interval > 0) {
            last_acquire_interval = frame_interval;
        }
    }

    // A held image has neither returned to the free pool nor been filled again. A release
    // of that very image (single-output clients) has a stricter pacing test than an older one.
    template <typename Registered, typename Free, typename Outputs>
    static std::optional<bool> HeldRelease(std::optional<u32> acquired, u32 released,
                                           const Registered& registered, const Free& free,
                                           const Outputs& outputs) {
        if (!acquired || !registered.contains(*acquired) ||
            std::ranges::find(free, *acquired) != std::ranges::end(free) ||
            std::ranges::any_of(outputs,
                                [&](const auto& output) { return output.image == *acquired; })) {
            return std::nullopt;
        }
        return *acquired == released;
    }

    void Released(s64 now, u64 presents, bool own_image = false) {
        const u64 held = presents - last_acquire_presents;
        // Only a PTS delta for this frame qualifies. The decoder's default drop interval
        // and a previous stream's last interval are not measurements of this image.
        const s64 interval = last_acquire_interval;
        // A 30 Hz movie at 60 Hz normally keeps its own image for two presents. Do not
        // re-anchor on every such release: that would prevent late-frame drops entirely.
        const bool paced = own_image ? held > PacedPresents && interval > 0 &&
                                           now - last_acquire >= interval * 3 / 2
                                     : held >= PacedPresents;
        if (offset && paced) {
            offset = now - static_cast<s64>(last_acquired_pts);
        }
    }

    // The pts the movie's audio has reached, unless the client hasn't acquired a frame yet or for
    // a while (paused; the next acquire restarts the clock).
    std::optional<u64> Due(s64 now, s64 pause_end) const {
        if (!offset) {
            return std::nullopt;
        }
        const s64 due = now - *offset;
        if (due < 0 || now - last_acquire > PauseGap || pause_end > last_acquire) {
            return std::nullopt;
        }
        return static_cast<u64>(due);
    }

    // The pts of the frame the client acquired last.
    u64 LastAcquiredPts() const {
        return last_acquired_pts;
    }

private:
    std::optional<s64> offset; ///< Host time minus pts of the frame the clock started from
    s64 last_acquire{};
    u64 last_acquired_pts{};
    u64 last_acquire_presents{};
    s64 last_acquire_interval{};
};

} // namespace Service
