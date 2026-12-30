// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>

#include "common/common_types.h"
#include "common/settings.h"

/// Sound waits with the picture. While the game's next picture is late because pipelines are still
/// being built, the outputs play silence and take nothing from the game's streams, so the sound
/// cannot run away from the picture. (Tears of the Kingdom stops its film music when the music gains
/// 133 ms within one picture; if the film ends meanwhile, the game waits for that music for good.)
///
/// The host threads that wait for a build report it (BuildWait), the guest's present starts a new
/// picture (OnPicture), and the outputs ask Held(), which takes no lock. The player's setting
/// pause_sound_for_shaders switches it at any time; EDEN_NX2_SOUND_HOLD=0/1, if set, wins.
namespace Common::SoundHold {

/// A picture is late after this time. The sound may lead by it.
inline constexpr s64 LateNs = 100'000'000;
/// The sound goes on after this time without a picture, whatever is still being built.
inline constexpr s64 LongestNs = 10'000'000'000;
/// Builds are the reason when a thread waited for them for at least 1/BuildShare of the picture,
inline constexpr s64 BuildShare = 4;
/// and still waits or did so this short a time ago: a game may need sound for its next picture.
inline constexpr s64 AfterBuildNs = 200'000'000;

/// Asked by the outputs only: reports go on while it is off, so switching it finds them right.
inline bool Enabled() {
    static const char* const value = std::getenv("EDEN_NX2_SOUND_HOLD");
    return value != nullptr ? value[0] != '0'
                            : Settings::values.pause_sound_for_shaders.GetValue();
}

inline s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct State {
    std::mutex mutex; ///< the writers' (presents and build waits); the outputs never take it
    u32 waiters{};    ///< threads waiting for a build
    std::atomic<s64> picture_begin{}; ///< the last present, 0 before the first
    std::atomic<s64> waited{};        ///< build waits that ended in this picture
    std::atomic<s64> wait_begin{};    ///< since when (in this picture) a thread waits, 0: none does
    std::atomic<s64> wait_end{};      ///< when the last build wait ended
};
inline State state;

/// Whether the sound stands still at `now`. Two changes seen half cost one callback's silence or
/// sound: a new picture shows first, and an ended wait counts twice rather than not at all.
inline bool HeldAt(s64 now) {
    const s64 begin = state.picture_begin.load(std::memory_order_acquire);
    const s64 late = now - begin;
    if (begin == 0 || late <= LateNs || late > LongestNs) {
        return false;
    }
    const s64 wait_begin = state.wait_begin.load(std::memory_order_acquire);
    if (wait_begin == 0 && now - state.wait_end.load(std::memory_order_acquire) > AfterBuildNs) {
        return false;
    }
    const s64 waited = state.waited.load(std::memory_order_acquire) +
                       (wait_begin != 0 && now > wait_begin ? now - wait_begin : 0);
    return waited * BuildShare >= late;
}

inline bool Held() {
    return Enabled() && HeldAt(NowNs());
}

/// The game presented a picture.
inline void OnPicture() {
    std::scoped_lock lock{state.mutex};
    const s64 now = NowNs();
    state.picture_begin.store(now, std::memory_order_release);
    state.waited.store(0, std::memory_order_release);
    if (state.waiters != 0) {
        state.wait_begin.store(now, std::memory_order_release);
    }
}

/// Held by a thread while it waits for a pipeline build that a picture needs.
class BuildWait {
public:
    BuildWait() {
        std::scoped_lock lock{state.mutex};
        if (state.waiters++ == 0) {
            state.wait_begin.store(NowNs(), std::memory_order_release);
        }
    }
    ~BuildWait() {
        std::scoped_lock lock{state.mutex};
        if (--state.waiters == 0) {
            const s64 now = NowNs();
            const s64 begin = state.wait_begin.load(std::memory_order_relaxed);
            state.waited.fetch_add(now - begin, std::memory_order_release);
            state.wait_end.store(now, std::memory_order_release);
            state.wait_begin.store(0, std::memory_order_release);
        }
    }
    BuildWait(const BuildWait&) = delete;
    BuildWait& operator=(const BuildWait&) = delete;
};

} // namespace Common::SoundHold
