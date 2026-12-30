// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <thread>

#include "common/display_clock.h"
#include "common/logging.h"
#include "common/thread.h"

#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <CoreVideo/CoreVideo.h>
#include <mach/mach_time.h>
#include <sys/event.h>
#include <unistd.h>
#endif

namespace Common::DisplayClock {
namespace {

constexpr u64 FallbackPeriodNs = 1'000'000'000ULL / 60;
/// A grid whose last vblank report is older than this is stale (display asleep, link stopped).
constexpr u64 StaleNs = 250'000'000ULL;

std::atomic<u64> g_period_ns{0}; // 0 until the display link has reported a vblank
std::atomic<u64> g_vblank_ns{0};

#ifdef __APPLE__
// CVDisplayLink is deprecated since macOS 15 for NSScreen/CAMetalDisplayLink, which need AppKit
// and a run loop; it still reports exact vblank host times from its own thread.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

mach_timebase_info_data_t Timebase() {
    static const mach_timebase_info_data_t timebase = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return timebase;
}

u64 TicksToNs(u64 ticks) {
    const auto tb = Timebase();
    return static_cast<u64>(static_cast<unsigned __int128>(ticks) * tb.numer / tb.denom);
}

u64 NsToTicks(u64 ns) {
    const auto tb = Timebase();
    return static_cast<u64>(static_cast<unsigned __int128>(ns) * tb.denom / tb.numer);
}

// Runs on CoreVideo's display link thread once per vblank. inOutputTime is the vblank the next
// frame will be shown at; its host time is exact, so the grid never drifts.
CVReturn OnVblank(CVDisplayLinkRef link, const CVTimeStamp*, const CVTimeStamp* output,
                  CVOptionFlags, CVOptionFlags*, void*) {
    if ((output->flags & kCVTimeStampHostTimeValid) == 0) {
        return kCVReturnSuccess;
    }
    double period_s = CVDisplayLinkGetActualOutputVideoRefreshPeriod(link);
    const CVTime nominal = CVDisplayLinkGetNominalOutputVideoRefreshPeriod(link);
    const double nominal_s = (nominal.flags & kCVTimeIsIndefinite) == 0 && nominal.timeScale != 0
                                 ? static_cast<double>(nominal.timeValue) / nominal.timeScale
                                 : 0.0;
    // The measured period settles after a few frames; trust it within 5 % of the nominal one.
    if (period_s <= 0.0 || (nominal_s > 0.0 && std::fabs(period_s - nominal_s) > nominal_s * 0.05)) {
        period_s = nominal_s;
    }
    if (period_s <= 0.0) {
        return kCVReturnSuccess;
    }
    const u64 period_ns = static_cast<u64>(std::llround(period_s * 1e9));
    g_vblank_ns.store(TicksToNs(output->hostTime), std::memory_order_relaxed);
    if (g_period_ns.exchange(period_ns, std::memory_order_release) == 0) {
        LOG_INFO(Render, "display clock: CVDisplayLink on display {:#x}, {:.3f} Hz (nominal {:.3f} Hz)",
                 CVDisplayLinkGetCurrentCGDisplay(link), 1.0 / period_s,
                 nominal_s > 0.0 ? 1.0 / nominal_s : 0.0);
    }
    return kCVReturnSuccess;
}

// The display under the centre of this process' largest on-screen window, 0 if none. CGWindowList
// is thread safe and needs no AppKit, so this works for the SDL and the Qt frontend alike.
CGDirectDisplayID WindowDisplay() {
    const CFArrayRef windows = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID);
    if (!windows) {
        return 0;
    }
    const int pid = getpid();
    CGRect best{};
    double best_area = 0.0;
    for (CFIndex i = 0; i < CFArrayGetCount(windows); ++i) {
        const auto info = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(windows, i));
        int owner = 0, layer = -1;
        const auto owner_ref = static_cast<CFNumberRef>(CFDictionaryGetValue(info, kCGWindowOwnerPID));
        const auto layer_ref = static_cast<CFNumberRef>(CFDictionaryGetValue(info, kCGWindowLayer));
        const auto bounds_ref = static_cast<CFDictionaryRef>(CFDictionaryGetValue(info, kCGWindowBounds));
        CGRect bounds{};
        if (!owner_ref || !layer_ref || !bounds_ref ||
            !CFNumberGetValue(owner_ref, kCFNumberIntType, &owner) || owner != pid ||
            !CFNumberGetValue(layer_ref, kCFNumberIntType, &layer) || layer != 0 ||
            !CGRectMakeWithDictionaryRepresentation(bounds_ref, &bounds)) {
            continue;
        }
        const double area = bounds.size.width * bounds.size.height;
        if (area > best_area) {
            best_area = area;
            best = bounds;
        }
    }
    CFRelease(windows);
    if (best_area == 0.0) {
        return 0;
    }
    CGDirectDisplayID display = 0;
    uint32_t count = 0;
    const CGPoint centre = CGPointMake(CGRectGetMidX(best), CGRectGetMidY(best));
    if (CGGetDisplaysWithPoint(centre, 1, &display, &count) != kCGErrorSuccess || count == 0) {
        return 0;
    }
    return display;
}

// Once a second: follow the game window to the display it is on.
void FollowWindow(CVDisplayLinkRef link) {
    Common::SetCurrentThreadName("DisplayClock");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds{1});
        const CGDirectDisplayID display = WindowDisplay();
        if (display == 0 || display == CVDisplayLinkGetCurrentCGDisplay(link)) {
            continue;
        }
        LOG_INFO(Render, "display clock: game window moved to display {:#x}", display);
        CVDisplayLinkStop(link);
        g_period_ns.store(0, std::memory_order_release); // steady grid until the new one reports
        CVDisplayLinkSetCurrentCGDisplay(link, display);
        CVDisplayLinkStart(link);
    }
}

void StartLink() {
    CVDisplayLinkRef link{};
    if (CVDisplayLinkCreateWithCGDisplay(CGMainDisplayID(), &link) != kCVReturnSuccess || !link) {
        LOG_WARNING(Render, "display clock: no CVDisplayLink, pacing to a steady 60 Hz grid");
        return;
    }
    CVDisplayLinkSetOutputCallback(link, &OnVblank, nullptr);
    if (CVDisplayLinkStart(link) != kCVReturnSuccess) {
        LOG_WARNING(Render, "display clock: CVDisplayLinkStart failed, pacing to a steady 60 Hz grid");
        CVDisplayLinkRelease(link);
        return;
    }
    // The link and its window follower live for the process.
    std::thread(FollowWindow, link).detach();
}

#pragma clang diagnostic pop
#else
void StartLink() {}
#endif

} // namespace

namespace {
std::atomic<bool> g_target_time_presents{false};
}

void SetTargetTimePresents(bool supported) {
    g_target_time_presents.store(supported, std::memory_order_relaxed);
}

bool PacingEnabled() {
    static const int forced = [] {
        const char* value = std::getenv("EDEN_NX2_VSYNC_PACING");
        return value == nullptr || value[0] == '\0' ? -1 : (value[0] != '0' ? 1 : 0);
    }();
    return forced >= 0 ? forced == 1 : g_target_time_presents.load(std::memory_order_relaxed);
}

u64 NowNs() {
#ifdef __APPLE__
    return TicksToNs(mach_absolute_time());
#else
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
#endif
}

#ifdef __APPLE__
namespace {
/// The calling thread's kqueue for SleepUntil, closed when the thread ends.
struct TimerQueue {
    const int fd{kqueue()};
    ~TimerQueue() {
        if (fd >= 0) {
            close(fd);
        }
    }
};
} // namespace
#endif

void SleepUntil(u64 deadline_ns) {
#ifdef __APPLE__
    // The kernel may fire a mach_wait_until timer late by a share of the sleep: at frame length
    // up to 1 ms, 2 ms while it counts the user as idle, enough to miss a vblank. NOTE_CRITICAL
    // timers are not held back.
    if (deadline_ns <= NowNs()) {
        return;
    }
    static thread_local const TimerQueue queue;
    const u64 deadline = NsToTicks(deadline_ns);
    do {
        const struct kevent64_s timer{
            .ident = 1,
            .filter = EVFILT_TIMER,
            .flags = EV_ADD | EV_ONESHOT,
            .fflags = NOTE_ABSOLUTE | NOTE_MACHTIME | NOTE_CRITICAL,
            .data = static_cast<s64>(deadline),
        };
        struct kevent64_s event{};
        const int count = kevent64(queue.fd, &timer, 1, &event, 1, 0, nullptr);
        if (count < 0 ? errno != EINTR : (event.flags & EV_ERROR) != 0) {
            mach_wait_until(deadline);
            return;
        }
    } while (mach_absolute_time() < deadline); // interrupted by a signal: arm it again
#else
    const u64 now = NowNs();
    if (deadline_ns > now) {
        std::this_thread::sleep_for(std::chrono::nanoseconds{deadline_ns - now});
    }
#endif
}

Grid Get() {
    static std::once_flag started;
    std::call_once(started, StartLink);
    const u64 period = g_period_ns.load(std::memory_order_acquire);
    const u64 vblank = g_vblank_ns.load(std::memory_order_relaxed);
    if (period == 0 || NowNs() > vblank + StaleNs) {
        return Grid{.period_ns = FallbackPeriodNs, .vblank_ns = 0, .from_display = false};
    }
    return Grid{.period_ns = period, .vblank_ns = vblank, .from_display = true};
}

Cadence CadenceFor(const Grid& grid, u64 interval_ns) {
    if (grid.from_display && grid.period_ns != 0) {
        const u64 stride = (interval_ns + grid.period_ns / 2) / grid.period_ns;
        const u64 tick = stride * grid.period_ns;
        const u64 error = tick > interval_ns ? tick - interval_ns : interval_ns - tick;
        if (stride >= 1 && error * 200 <= interval_ns) {
            return Cadence{.tick_ns = tick, .stride = static_cast<u32>(stride), .locked = true};
        }
    }
    return Cadence{.tick_ns = interval_ns, .stride = 0, .locked = false};
}

namespace {
/// (swap interval << 16) | refresh rate, as SetGuestSwap stored them.
std::atomic<u32> g_guest_swap{(1U << 16) | 60U};
} // Anonymous namespace

void SetGuestSwap(u32 swap_interval, u32 refresh_rate) {
    g_guest_swap.store((swap_interval << 16) | (refresh_rate & 0xffff), std::memory_order_relaxed);
}

u64 GuestFrameIntervalNs(u32 speed_percent) {
    const u32 swap = g_guest_swap.load(std::memory_order_relaxed);
    return 100'000'000'000ULL * (swap >> 16) / (swap & 0xffff) / speed_percent;
}

u64 NextVblank(const Grid& grid, u64 t) {
    if (t <= grid.vblank_ns) {
        return grid.vblank_ns - (grid.vblank_ns - t) / grid.period_ns * grid.period_ns;
    }
    const u64 since = t - grid.vblank_ns;
    return grid.vblank_ns + (since + grid.period_ns - 1) / grid.period_ns * grid.period_ns;
}

u64 NearestVblank(const Grid& grid, u64 t) {
    const u64 next = NextVblank(grid, t);
    return next - t > grid.period_ns / 2 ? next - grid.period_ns : next;
}

} // namespace Common::DisplayClock
