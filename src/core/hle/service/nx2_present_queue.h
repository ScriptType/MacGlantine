// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>

#include "common/common_types.h"
#include "common/display_clock.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "video_core/host1x/syncpoint_manager.h"

namespace Service {

/// Releases presented buffers the way the console's compositor does: every present gets the next
/// value of the session's release syncpoint, reached at that present's display tick. A thread
/// sleeps to each tick in present order and increments the syncpoint, so the game waits for its
/// buffer in its own fence wait instead of inside the present call (after upstream 7c5c9d1bb7 /
/// beaf9c350d; the ticks stay INx2Vi2Session's grid).
class Nx2PresentReleases {
public:
    /// @param on_release_ Runs on the release thread right before each increment, with the
    ///                    present's value.
    /// Values count from the syncpoint's completed value, the one a guest wait reads: an id that
    /// comes back from another owner can have guest increments that never completed.
    Nx2PresentReleases(Tegra::Host1x::SyncpointManager& syncpoints_, u32 syncpoint_,
                       std::function<void(u32)> on_release_)
        : syncpoints{syncpoints_}, syncpoint{syncpoint_}, on_release{std::move(on_release_)},
          next_value{syncpoints_.GetCompletedGuestSyncpointValue(syncpoint_)}, released{next_value},
          thread{[this](std::stop_token stop) { Run(stop); }} {}

    /// Wakes every outstanding release at once (in order), then stops.
    ~Nx2PresentReleases() {
        thread.request_stop();
        thread.join();
    }

    /// Queues a release at deadline_ns (Common::DisplayClock time; a past time releases at once).
    /// @return The release syncpoint's value that marks it.
    u32 Queue(u64 deadline_ns) {
        u32 value;
        {
            std::scoped_lock lock{mutex};
            value = ++next_value;
            pending.push_back({deadline_ns, value});
        }
        wake.notify_one();
        return value;
    }

    /// Whether the release thread has got to this value (set before its on_release call).
    bool Reached(u32 value) const {
        return static_cast<s32>(released.load() - value) >= 0;
    }

private:
    struct Release {
        u64 deadline_ns;
        u32 value;
    };

    /// Sleeps to the deadline; a stop ends the coarse part of the wait (the last 2 ms are a
    /// precise sleep that nothing interrupts).
    void SleepUntil(std::unique_lock<std::mutex>& lock, std::stop_token stop, u64 deadline_ns) {
        constexpr u64 PreciseNs = 2'000'000;
        const u64 now = Common::DisplayClock::NowNs();
        if (deadline_ns > now + PreciseNs) {
            wake.wait_for(lock, stop, std::chrono::nanoseconds{deadline_ns - now - PreciseNs},
                          [] { return false; });
        }
        lock.unlock();
        if (!stop.stop_requested()) {
            Common::DisplayClock::SleepUntil(deadline_ns);
        }
    }

    void Run(std::stop_token stop) {
        Common::SetCurrentThreadName("nx2:vi2 release");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::VeryHigh);
        std::unique_lock lock{mutex};
        while (true) {
            wake.wait(lock, stop, [this] { return !pending.empty(); });
            if (pending.empty()) {
                return; // stopped and drained
            }
            const Release release = pending.front();
            pending.pop_front();
            SleepUntil(lock, stop, release.deadline_ns);
            released.store(release.value);
            on_release(release.value);
            // Runs the syncpoint's due guest actions on this thread: not under the lock.
            syncpoints.IncrementGuest(syncpoint);
            lock.lock();
        }
    }

    Tegra::Host1x::SyncpointManager& syncpoints;
    const u32 syncpoint;
    const std::function<void(u32)> on_release;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::deque<Release> pending;
    u32 next_value;
    std::atomic<u32> released;
    std::jthread thread; // last: starts in the constructor
};

} // namespace Service
