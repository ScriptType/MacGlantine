// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#ifdef __APPLE__
#include <os/os_sync_wait_on_address.h>
#endif
#include <cstdio>

#include "common/nx2_host_fault.h"
#include "common/nx2_direct_hook.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/scope_exit.h"
#include "common/spin_recursive_mutex.h"
#include "common/nx2_sched_class.h"
#include "common/thread.h"
#include "core/core.h"
#include "video_core/gpu.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/draw_prep.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_profile.h"

#ifdef NX2_COH_MEASURE
#include "video_core/nx2_coh_measure.inc"
#endif

namespace VideoCommon {

namespace {

void Pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

[[maybe_unused]] std::atomic<u32> g_back_thread_id{};
std::atomic<bool> g_back_busy{};

/// The host's own counter (mach_absolute_time on Apple), not steady_clock's
/// mach_continuous_time; only read for sampled waits and batches (perf on).
u64 NowNs() {
    return Nx2Profile::Now();
}

/// Waits: one of 16 is timed (perf on), counted 16 times; drains all, once. Back batches: one
/// of 64.
constexpr u32 WaitSampleMask = 15;
constexpr u32 BatchSampleMask = 63;

/// Blocks while `word` holds `expected`, in the kernel (ulock on Apple). Not std::atomic::wait:
/// libc++ polls the clock in its backoff (up to 64 us of clock reads) before it sleeps.
template <typename T>
void WaitOnWord(std::atomic<T>& word, T expected) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
#ifdef __APPLE__
    // Spurious returns (EINTR, a wake for another value) are fine: the callers re-check.
    os_sync_wait_on_address(static_cast<void*>(&word), static_cast<u64>(expected), sizeof(T),
                            OS_SYNC_WAIT_ON_ADDRESS_NONE);
#else
    word.wait(expected, std::memory_order_seq_cst);
#endif
}

/// WaitOnWord for at most `ns` nanoseconds. Returns whether the time ran out.
template <typename T>
bool WaitOnWordFor(std::atomic<T>& word, T expected, u64 ns) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
#ifdef __APPLE__
    return os_sync_wait_on_address_with_timeout(
               static_cast<void*>(&word), static_cast<u64>(expected), sizeof(T),
               OS_SYNC_WAIT_ON_ADDRESS_NONE, OS_CLOCK_MACH_ABSOLUTE_TIME, ns) < 0 &&
           errno == ETIMEDOUT;
#else
    (void)ns;
    word.wait(expected, std::memory_order_seq_cst);
    return false;
#endif
}

/// EDEN_NX2_BACK_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, Nx2Perf::ResolveHotWaits):
/// before the back thread sleeps in BackLoop (WaitOnWord on `wake`), it polls `wake`, the word
/// Publish, Kick and Stop bump before their notify, for up to EDEN_NX2_BACK_HOT_WAIT_US
/// microseconds (default 30): LDAXR arms the exclusive monitor on the word, WFE sleeps until a
/// store to its line or the event stream's next tick (about 1.33 us on macOS), CLREX, then the
/// clock. The sleep after it is unchanged, with its own predicate (no wake is lost); a timed
/// sleep's 250 us bound holds: the poll is capped there and the sleep gets what is left. `ab`: in
/// A/B phase 1 only. Counters: back_hot_wait_* (Nx2Perf::back_hot_wait holds the switch). The GPU
/// thread's hot wait (gpu_thread.cpp HotWait) is the same.
const auto back_hot_wait_window = std::chrono::microseconds{[] {
    const char* text = std::getenv("EDEN_NX2_BACK_HOT_WAIT_US");
    return text != nullptr ? std::strtoll(text, nullptr, 10) : 30LL;
}()};

bool BackHotWaitOn() {
    return Nx2Perf::AbOn(Nx2Perf::back_hot_wait.load(std::memory_order_relaxed));
}

/// EDEN_NX2_BACK_HOT_WAIT: polls while `word` holds `idle`, for `window` at most or until a stop
/// request; returns the time it polled. A hit: the exclusive load saw the wake, or the look after
/// the deadline did.
std::chrono::nanoseconds BackHotWait(const std::atomic<u32>& word, u32 idle,
                                     std::chrono::microseconds window,
                                     const std::stop_token& stop_token) {
    using Clock = std::chrono::steady_clock;
    if (word.load(std::memory_order_acquire) != idle) {
        return {};
    }
    const auto start = Clock::now();
    const auto deadline = start + window;
    bool hit = false;
    bool stopped = false;
    while (true) {
#if defined(__aarch64__)
        // LDAXR reads the atomic's bytes: it must be exactly that wide, lock-free.
        static_assert(sizeof(std::atomic<u32>) == sizeof(u32) &&
                      std::atomic<u32>::is_always_lock_free);
        u32 value;
        __asm__ volatile("ldaxr %w0, %1"
                         : "=r"(value)
                         : "Q"(*reinterpret_cast<const volatile u32*>(&word))
                         : "memory");
        if (value != idle) {
            // The wake is there (the load-acquire orders what follows): a hit.
            __asm__ volatile("clrex" ::: "memory");
            hit = true;
            break;
        }
        __asm__ volatile("wfe" ::: "memory");
        __asm__ volatile("clrex" ::: "memory");
#else
        if (word.load(std::memory_order_acquire) != idle) {
            hit = true;
            break;
        }
        std::this_thread::yield();
#endif
        if (stop_token.stop_requested()) {
            stopped = true;
            break;
        }
        if (Clock::now() >= deadline) {
            // The wake may have come during the last step: a timeout only when it is not there.
            hit = word.load(std::memory_order_acquire) != idle;
            break;
        }
    }
    const auto polled = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    if (Nx2Perf::enabled && !stopped) {
        Nx2Perf::Add(hit ? Nx2Perf::Counter::BackHotWaitHits
                         : Nx2Perf::Counter::BackHotWaitTimeouts);
        Nx2Perf::Add(Nx2Perf::Counter::BackHotWaitNs, static_cast<u64>(polled.count()));
    }
    return polled;
}

template <typename T>
void WakeWord(std::atomic<T>& word) {
#ifdef __APPLE__
    os_sync_wake_by_address_any(static_cast<void*>(&word), sizeof(T),
                                OS_SYNC_WAKE_BY_ADDRESS_NONE);
#else
    word.notify_one();
#endif
}

} // Anonymous namespace

void GpuSplit::CheckOwner(const char* where) {
#ifdef _WIN32
    if (!g_back_busy.load(std::memory_order_acquire)) {
        return;
    }
    const DWORD thread = GetCurrentThreadId();
    if (thread == g_back_thread_id.load(std::memory_order_relaxed)) {
        return;
    }
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1) >= 12) {
        return;
    }
    std::fprintf(stderr, "GPU split owner check: %s on thread %lu while the back runs\n", where,
                 thread);
    void* frames[40];
    const USHORT count = RtlCaptureStackBackTrace(1, 40, frames, nullptr);
    for (USHORT i = 0; i < count; ++i) {
        HMODULE module{};
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCSTR>(frames[i]), &module)) {
            GetModuleFileNameA(module, name, sizeof(name));
        }
        const char* base_name = std::strrchr(name, '\\');
        std::fprintf(stderr, "  frame %s+%#llx\n", base_name ? base_name + 1 : name,
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(frames[i]) -
                                                     reinterpret_cast<uintptr_t>(module)));
    }
    std::fflush(stderr);
#else
    (void)where;
#endif
}

GpuSplit GpuSplit::instance;

void GpuSplit::Start(Core::System& system_, bool worker) {
    if (queued) {
        return;
    }
    system = &system_;
    check_owner = std::getenv("EDEN_NX2_SPLIT_CHECK") != nullptr;
    ring = std::make_unique<u64[]>(RingWords);
    queued = true;
    inline_mode = !worker;
    handoff_stats = worker && Nx2Perf::HandoffStats();
    if (worker) {
        back_thread = std::jthread([this](std::stop_token stop_token) { BackLoop(stop_token); });
        active = true;
    }
}

void GpuSplit::Stop() {
    if (back_thread.joinable()) {
        back_thread.request_stop();
        wake.fetch_add(1, std::memory_order_seq_cst);
        WakeWord(wake);
        back_thread.join();
    }
    active = false;
    queued = false;
    inline_mode = false;
    submit_owed = false;
    // The split is static and outlives the emulation session. The next session's back thread
    // starts reading at 0: with the old positions kept it skipped through the new, empty ring a
    // wrap at a time and never reached the old write position (the next game's first GPU work
    // never ran, it waited on its syncpoint forever).
    ring.reset();
    write_position = 0;
    published_local = 0;
    consumed_cache = 0;
    publish_every = PublishEvery;
    entries_committed = 0;
    inline_read = 0;
    inline_running = false;
    published.store(0, std::memory_order_relaxed);
    consumed.store(0, std::memory_order_relaxed);
    back_waiting.store(BackBusy, std::memory_order_relaxed);
    front_target.store(~0ULL, std::memory_order_relaxed);
    wake_at.store(~0ULL, std::memory_order_relaxed);
    front_sleeping.store(false, std::memory_order_relaxed);
    front_wake.store(0, std::memory_order_relaxed);
    kicked.store(false, std::memory_order_relaxed);
    urgent_posted.store(0, std::memory_order_relaxed);
    urgent_done.store(0, std::memory_order_relaxed);
    urgent_sleeping.store(false, std::memory_order_relaxed);
    front_wait_ns = 0;
    // EDEN_NX2_DRAWPREP_STATS (StatsResume): the next session starts with no window or span.
    {
        std::scoped_lock lock{stats_mutex};
        stats_window_begin = 0;
        stats_window_end = 0;
        stats_idle_since = 0;
    }
}

void GpuSplit::SetLagCap(u32 entries) {
    lag_cap = std::min<u32>(entries, static_cast<u32>(MaxLagCap));
}

void GpuSplit::CommitLag() {
    // The position after the entry `lag_cap` entries back: the back must have run it before
    // this one is queued (backpressure, never dropping anything).
    const u64 index = entries_committed++;
    lag_positions[index % MaxLagCap] = write_position;
    if (index < lag_cap) {
        return;
    }
    const u64 limit = lag_positions[(index - lag_cap) % MaxLagCap];
    if (Consumed(limit)) {
        return;
    }
    Publish();
    // Hysteresis: wait until the lag is a quarter of the cap below it, so the next entries go
    // through without waiting (at the cap itself the front woke and slept again for each entry).
    const u32 slack = lag_cap / 4;
    const u64 target = lag_positions[(index - lag_cap + slack) % MaxLagCap];
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    Nx2Perf::Add(Nx2Perf::Counter::SplitLagWaits);
    Nx2Perf::Add(Nx2Perf::Counter::SplitSpaceNs,
                 WaitForConsumed(target, 4096,
                                 static_cast<u32>(Nx2Perf::Counter::SplitSleepsLag)));
}

u64* GpuSplit::ReserveSlow(size_t words) {
    size_t index = write_position & RingMask;
    if (index + words > RingWords) {
        // Entries never wrap: skip to the start of the ring.
        const size_t rest = RingWords - index;
        WaitForSpace(rest);
        ring[index] = static_cast<u64>(Kind::Wrap);
        write_position += rest;
        index = 0;
    }
    WaitForSpace(words);
    return &ring[index];
}

void GpuSplit::WaitForSpace(size_t words) {
    if (write_position + words - consumed_cache <= RingWords) {
        return;
    }
    Publish();
    if (write_position + words - consumed.load(std::memory_order_acquire) <= RingWords) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        return;
    }
    // Hysteresis as for the lag cap: an eighth of the ring more than this entry needs (never
    // past what was published), else a full ring wakes the front for each entry the back runs.
    const u64 required = write_position + words - RingWords;
    const u64 target = (std::min<u64>)(write_position, required + RingWords / 8);
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    Nx2Perf::Add(Nx2Perf::Counter::SplitSpaceNs,
                 WaitForConsumed(target, 4096,
                                 static_cast<u32>(Nx2Perf::Counter::SplitSleepsSpace)));
}

u64 GpuSplit::WaitForConsumed(u64 target, u32 spins, u32 sleep_counter, bool exact) {
    const bool timed = Nx2Perf::enabled && (exact || (++wait_tick & WaitSampleMask) == 0);
    const u64 start = timed ? NowNs() : 0;
    // The back hands `consumed` over once it reaches the target (else in batches).
    front_target.store(target, std::memory_order_relaxed);
    // Spin briefly (the back usually hands space back within microseconds), then sleep in the
    // kernel (ulock on Apple) until the back wakes it. No clock reads.
    bool met = false;
    for (u32 spin = 0; spin < spins; ++spin) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (consumed_cache >= target) {
            met = true;
            break;
        }
        Pause();
    }
    while (!met) {
        // EDEN_NX2_WAKE_STAMPS: begun before the last look (a wake after it keeps its stamp).
        u64 wait_begin = 0;
        if (Nx2Perf::wake_stamps) [[unlikely]] {
            wait_begin = Nx2Perf::HostWaitBegin(Nx2Perf::HostWait::FrontSpace);
        }
        // The back stores `consumed`, then reads front_sleeping (and front_target, stored
        // before it); the front stores front_sleeping, then reads `consumed` (both sequentially
        // consistent): one sees the other. The back's exchange makes it one wake per sleep, and
        // the wake bumps front_wake: the front sleeps on the count it read before it set
        // front_sleeping, so any wake after that (also one a preempted back meant for an earlier
        // sleep, which clears this sleep's flag) ends the wait at once and the front sets the
        // flag again; one on `consumed` was lost then and the real one skipped the cleared flag.
        const u32 wake_seen = front_wake.load(std::memory_order_seq_cst);
        front_sleeping.store(true, std::memory_order_seq_cst);
        consumed_cache = consumed.load(std::memory_order_seq_cst);
        if (consumed_cache >= target) {
            break;
        }
        Nx2Perf::Add(static_cast<Nx2Perf::Counter>(sleep_counter));
        // A safety net on Apple (elsewhere an untimed wait): a 1 ms sleep at most. One that runs
        // out with the target met and the flag unclaimed is a lost wake, or the back between its
        // store and its wake.
        if (WaitOnWordFor(front_wake, wake_seen, 1'000'000)) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::SplitWakeTimeouts);
            if (consumed.load(std::memory_order_seq_cst) >= target &&
                front_sleeping.load(std::memory_order_seq_cst)) {
                Nx2Perf::Add(Nx2Perf::Counter::SplitWakeTargetMetAfterTimeout);
            }
        }
        if (wait_begin != 0) [[unlikely]] {
            Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::FrontSpace, wait_begin);
        }
    }
    front_sleeping.store(false, std::memory_order_relaxed);
    front_target.store(~0ULL, std::memory_order_relaxed);
    if (!timed) {
        return 0;
    }
    const u64 ns = (NowNs() - start) * (exact ? 1 : WaitSampleMask + 1);
    AddFrontWait(ns);
    return ns;
}

void GpuSplit::StoreConsumed(u64 position) {
    consumed.store(position, std::memory_order_seq_cst);
    // Only at the front's target (WaitForConsumed); the exchange: one wake per sleep.
    if (front_sleeping.load(std::memory_order_seq_cst) &&
        position >= front_target.load(std::memory_order_seq_cst)) [[unlikely]] {
        if (front_sleeping.exchange(false, std::memory_order_seq_cst)) {
            Nx2Perf::Add(Nx2Perf::Counter::SplitBackWakes);
            front_wake.fetch_add(1, std::memory_order_seq_cst);
            if (Nx2Perf::wake_stamps) [[unlikely]] {
                Nx2Perf::HostWaitNotify(Nx2Perf::HostWait::FrontSpace);
            }
            WakeWord(front_wake);
        }
    }
    // A parked acquire's gate passed (GatePassed: the front stores it, then reads `consumed`;
    // this stores `consumed`, then reads it): the GPU thread looks at its pending channels now.
    if (u64 gate = wake_at.load(std::memory_order_seq_cst); position >= gate) [[unlikely]] {
        if (wake_at.compare_exchange_strong(gate, ~0ULL, std::memory_order_seq_cst)) {
            Nx2Perf::Add(Nx2Perf::Counter::PrepGateWakes);
            Tegra::Nx2SemaphoreWaiters::Get().Wake();
        }
    }
}

void GpuSplit::WakeBack() {
    const u32 waiting = back_waiting.load(std::memory_order_seq_cst);
    if (waiting == BackBusy) {
        return;
    }
    wake.fetch_add(1, std::memory_order_seq_cst);
    // Polling (eager publish): the bump ends its spin or hot wait. Dekker with its move
    // to the kernel sleep (BackLoop): it stores BackSleepingEager, then reads `wake`; this bumped
    // `wake`, then reads back_waiting: one of them sees the other.
    if (waiting == BackPolling &&
        back_waiting.load(std::memory_order_seq_cst) == BackPolling) {
        Nx2Perf::Add(Nx2Perf::Counter::SplitWakeSyscallsSkipped);
        return;
    }
    if (Nx2Perf::wake_stamps) [[unlikely]] {
        Nx2Perf::HostWaitNotify(Nx2Perf::HostWait::BackSleep);
    }
    WakeWord(wake);
}

void GpuSplit::Kick() {
    // Dekker with the back's sleep (BackLoop): it stores back_waiting, then reads `kicked`.
    kicked.store(true, std::memory_order_seq_cst);
    WakeBack();
}

void GpuSplit::AddFrontWait(u64 ns) {
    front_wait_ns += ns;
    Nx2Perf::Add(Nx2Perf::Counter::PrepFrontWaitNs, ns);
}

u64 GpuSplit::Urgent(void (*func)(void*), void* arg) {
    if (!active) {
        func(arg);
        return 0;
    }
    const bool timed = Nx2Perf::enabled && (++wait_tick & WaitSampleMask) == 0;
    const u64 start = timed ? NowNs() : 0;
    // The back reads the call after it sees the new count (release / acquire).
    urgent_func = func;
    urgent_arg = arg;
    const u32 mine = urgent_posted.fetch_add(1, std::memory_order_release) + 1;
    Publish();
    Kick();
    for (u32 spin = 0; spin < 16384; ++spin) {
        if (urgent_done.load(std::memory_order_acquire) == mine) {
            break;
        }
        Pause();
    }
    if (urgent_done.load(std::memory_order_acquire) != mine) {
        for (;;) {
            // As WaitForConsumed: the back stores urgent_done, then reads urgent_sleeping.
            urgent_sleeping.store(true, std::memory_order_seq_cst);
            const u32 done = urgent_done.load(std::memory_order_seq_cst);
            if (done == mine) {
                break;
            }
            WaitOnWord(urgent_done, done);
        }
        urgent_sleeping.store(false, std::memory_order_relaxed);
    }
    if (!timed) {
        return 0;
    }
    const u64 ns = (NowNs() - start) * (WaitSampleMask + 1);
    Nx2Perf::Add(Nx2Perf::Counter::PrepUrgentWaitNs, ns);
    AddFrontWait(ns);
    return ns;
}

void GpuSplit::RunUrgent() {
    const u32 posted = urgent_posted.load(std::memory_order_acquire);
    urgent_func(urgent_arg);
    urgent_done.store(posted, std::memory_order_seq_cst);
    if (urgent_sleeping.load(std::memory_order_seq_cst)) {
        WakeWord(urgent_done);
    }
}

void GpuSplit::Publish() {
    if (inline_mode) {
        // Inline: the front runs what it sent at once (an entry that publishes while it runs
        // leaves the rest to the loop already running).
        if (inline_running || inline_read == write_position) {
            return;
        }
        inline_running = true;
        SCOPE_EXIT {
            inline_running = false;
        };
        RunEntries(inline_read, write_position);
        consumed_cache = inline_read;
        return;
    }
    if (published_local == write_position) {
        return;
    }
    published_local = write_position;
    publish_every = std::min<size_t>(publish_every * 2, PublishEvery);
    published.store(write_position, std::memory_order_seq_cst);
    WakeBack();
}

void GpuSplit::Drain() {
    DrainTo(write_position);
}

u64 GpuSplit::CensusBackIdleNs() const {
    // The back closes a span by bumping census_idle_seq around adding it and clearing its
    // start: retried until no close overlapped the reads (no span counted twice or missed).
    while (true) {
        const u32 seq = census_idle_seq.load(std::memory_order_acquire);
        const u64 since = census_idle_since.load(std::memory_order_acquire);
        const u64 idle = census_idle_ns.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_acquire);
        if ((seq & 1) != 0 || census_idle_seq.load(std::memory_order_relaxed) != seq) {
            continue;
        }
        if (since == 0) {
            return idle;
        }
        const u64 now = NowNs();
        return idle + (now > since ? now - since : 0);
    }
}

void GpuSplit::StatsResume() {
    constexpr u64 Window = 50'000;
    std::scoped_lock lock{stats_mutex};
    const u64 now = NowNs();
    const u64 end = stats_window_end;
    if (now <= end) {
        stats_window_end = now + Window;
        return;
    }
    // A new window: the open idle span's part in the old one counts now (the back counts its
    // span's part in the window it sees when it closes the span: the new one, from `now`).
    const u64 since = stats_idle_since;
    const u64 from = (std::max)(since, stats_window_begin);
    if (since != 0 && end > from) {
        Nx2Perf::Add(Nx2Perf::Counter::SemResumeBackIdleNs, end - from);
    }
    stats_window_begin = now;
    stats_window_end = now + Window;
}

void GpuSplit::CensusDrainExpired() {
    GpuCensus::Add(GpuCensus::Key::ParkDrainNone, 1);
    census_drain_producer = 0;
}

void GpuSplit::CensusArmDrain(u64 producer) {
    if (census_drain_producer != 0) {
        // The previous park saw no front drain before this one.
        GpuCensus::Add(GpuCensus::Key::ParkDrainNone, 1);
    }
    census_drain_producer = producer;
    census_drain_packets = 0;
}

u64 GpuSplit::DrainTo(u64 position, u32 reason) {
    if (census_drain_producer != 0 && !census_drain_hold) [[unlikely]] {
        using GpuCensus::Key;
        GpuCensus::Add(position >= census_drain_producer ? Key::ParkDrainSame
                                                         : Key::ParkDrainOther,
                       1);
        census_drain_producer = 0;
    }
    if (!queued || Consumed(position)) {
        return 0;
    }
    if (inline_mode) {
        // Runs it now (nothing to wait for; an entry that drains while it runs goes on).
        Publish();
        return 0;
    }
    // Whether the back was asleep (read before Publish wakes it).
    const bool back_asleep =
        Nx2Perf::enabled && back_waiting.load(std::memory_order_relaxed) != BackBusy;
    Publish();
    if (Consumed(position)) {
        return 0;
    }
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    Nx2Perf::Add(Nx2Perf::Counter::SplitDrains);
    if (Nx2Perf::enabled) {
        Nx2Perf::Add(Nx2Perf::Counter::PrepDrainBacklogWords, write_position - consumed_cache);
        Nx2Perf::Add(Nx2Perf::Counter::PrepDrainTargetWords, position - consumed_cache);
        if (back_asleep) {
            Nx2Perf::Add(Nx2Perf::Counter::PrepDrainBackAsleep);
        }
    }
    if (reason != ~0U) {
        Nx2Perf::Add(static_cast<Nx2Perf::Counter>(reason));
    }
    // Every drain timed (front busy subtracts the waits; a sampled drain over-subtracted).
    const u64 ns = WaitForConsumed(position, 16384,
                                   static_cast<u32>(Nx2Perf::Counter::SplitSleepsDrain), true);
    Nx2Perf::Add(Nx2Perf::Counter::SplitDrainNs, ns);
    // By reason (the drain counters and their time counters share an order).
    constexpr u32 first = static_cast<u32>(Nx2Perf::Counter::PrepDrainGpfifo);
    constexpr u32 last = static_cast<u32>(Nx2Perf::Counter::PrepDrainOther);
    static_assert(static_cast<u32>(Nx2Perf::Counter::PrepDrainOtherNs) -
                      static_cast<u32>(Nx2Perf::Counter::PrepDrainGpfifoNs) ==
                  last - first);
    if (ns != 0 && reason >= first && reason <= last) {
        Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                         static_cast<u32>(Nx2Perf::Counter::PrepDrainGpfifoNs) + reason - first),
                     ns);
    }
    publish_every = 8;
    return ns;
}

void GpuSplit::DeferFunction(std::function<void()>&& func) {
    auto* const heap = new std::function<void()>(std::move(func));
    Defer([heap] {
        const std::unique_ptr<std::function<void()>> owned{heap};
        (*owned)();
    });
}

void GpuSplit::RunEntries(u64& read_position, u64 available) {
    if (Nx2Perf::enabled) {
        ++Nx2Perf::t_entry_batch; // one report_ns clock read per batch (query reports)
    }
    u64 last_store = read_position;
    while (read_position != available) {
        const size_t index = read_position & RingMask;
        const u64* const entry = &ring[index];
        const u64 head = entry[0];
        if (static_cast<Kind>(head & 0xf) == Kind::Wrap) {
            read_position += RingWords - index;
            continue;
        }
        const size_t payload = static_cast<size_t>((head >> 8) & 0xffffff);
        // Past the entry before it runs: an exception it throws (inline, a rejected shader)
        // leaves the ring consistent, and the entry is not run again.
        read_position += 2 + payload;
        if (inline_mode) {
            consumed.store(read_position, std::memory_order_relaxed);
        }
        if (Nx2Perf::enabled) {
            Nx2Perf::LcPacketBegin(); // legacycost: lc_pkt_*
        }
        if (handoff_stats) [[unlikely]] {
            // EDEN_NX2_HANDOFF_STATS: the entry's time by the front's state when it began.
            const u8 front = hs_front_state.load(std::memory_order_relaxed);
            hs_entry_kind = 7;
            const u64 start = NowNs();
            reinterpret_cast<Thunk>(entry[1])(entry + 2);
            const u64 ns = NowNs() - start; // the entry only, not the service hook after it
            if (Nx2Perf::enabled) {
                Nx2Perf::LcPacketEnd();
            }
            Service();
            constexpr u32 kinds = 8;
            static_assert(static_cast<u32>(Nx2Perf::Counter::HsBackParkNsDraw) -
                              static_cast<u32>(Nx2Perf::Counter::HsBackRunNsDraw) ==
                          2 * kinds);
            static_assert(static_cast<u32>(Nx2Perf::Counter::HsBackIdleNRing) -
                              static_cast<u32>(Nx2Perf::Counter::HsBackRunNsDraw) + 1 ==
                          6 * kinds);
            const u32 base = static_cast<u32>(Nx2Perf::Counter::HsBackRunNsDraw) +
                             (front < 3 ? front : 0) * 2 * kinds + (hs_entry_kind & 7);
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(base), ns);
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(base + kinds));
        } else {
            reinterpret_cast<Thunk>(entry[1])(entry + 2);
            if (Nx2Perf::enabled) {
                Nx2Perf::LcPacketEnd();
            }
            Service();
        }
        // Hand ring space back now and then while working through a long batch (no wake below
        // the front's target), and once the entries reach the target the front waits for.
        if (!inline_mode && read_position != available &&
            (read_position - last_store >= 4096 ||
             read_position >= front_target.load(std::memory_order_relaxed))) {
            StoreConsumed(read_position);
            last_store = read_position;
        }
        if (inline_mode) {
            available = write_position;
        }
    }
}

void GpuSplit::RunEntriesGuarded(u64& read_position, u64 available) {
    // A host graphics fault thrown by an entry that is no draw packet (the frame tick, say: a
    // draw packet's is latched by its own catch) ends the session, not the process: reported,
    // and the back goes on with the entries after it (RunEntries is past the entry before it
    // runs). Out of line, so that the back loop and RunEntries keep their profiled control flow.
    try {
        RunEntries(read_position, available);
    } catch (const std::exception& error) {
        if (!Common::HostFault::ReportText(error.what())) {
            throw;
        }
    }
}

void GpuSplit::PaySubmitDebt() {
    switch (system->GPU().PayCommandEpoch()) {
    case VideoCore::EpochPay::Paid:
        Nx2Perf::Add(Nx2Perf::Counter::PrepParkOwedPaidIdle);
        submit_owed = false;
        break;
    case VideoCore::EpochPay::None:
        submit_owed = false;
        break;
    }
}

void GpuSplit::BackLoop(std::stop_token stop_token) {
    back_thread_context = true;
    Common::SetCurrentThreadName("GPUBack");
    // The back records GPU work: its guest memory reads wait for pending direct GPU writes.
    Common::Nx2Direct::t_reader_mode = Common::Nx2Direct::ReaderMode::Recorder;
    Common::SpinRecursiveMutex::t_wait_class = 1; // EDEN_NX2_GPU_CENSUS: the back's lock waits
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::SetCurrentThreadToPerformanceCores();
    auto* const sched_slot =
        Common::SchedClass::Register(Common::SchedClass::Role::GpuBack, "GPUBack");
    system->RegisterHostThread();
#ifdef _WIN32
    g_back_thread_id.store(GetCurrentThreadId(), std::memory_order_relaxed);
#endif
    u64 read_position = 0;
    // Busy and idle time (perf on): one batch of 64 is timed, with the idle time before it,
    // and counted 64 times (three clock reads per 64 batches, none per entry or spin).
    u32 batch_tick = 0;
    u64 batch_end = 0;
    // Frame timeline: the idle spans (nothing published to run).
    bool idle = false;
    // EDEN_NX2_GPU_CENSUS (step 7a): the idle time (CensusBackIdleNs).
    const bool census = GpuCensus::On();
    const bool stats = Nx2Perf::DrawPrepStats(); // sem_resume_back_idle_ns (StatsResume)
    bool stats_idle = false; // stats_idle_since is set (only this thread sets or clears it)
    u64 tier_present = 0; // EDEN_NX2_WAKE_STAMPS: CountCpuTierPerPresent
    // Eager publish: whether back_waiting may be left at BackPolling (cleared before a batch).
    bool polling = false;
#ifdef NX2_COH_MEASURE
    CohMeasure::Recording recording;
#endif
    while (!stop_token.stop_requested()) {
        Common::SchedClass::Tick(sched_slot);
#ifdef NX2_COH_MEASURE
        if (sched_slot) recording.Tick(sched_slot->seen_frame);
#endif
        Nx2Profile::Report("GPU back thread");
        u64 available = published.load(std::memory_order_acquire);
        if (available == read_position) {
            Nx2Profile::Scope scope{Nx2Profile::Zone::SplitWait};
            if (!polling) {
                // The front publishes each packet at once from now on (Commit).
                polling = true;
                back_waiting.store(BackPolling, std::memory_order_seq_cst);
                available = published.load(std::memory_order_acquire);
                if (available != read_position) {
                    continue;
                }
            }
            if (census && census_idle_since.load(std::memory_order_relaxed) == 0) [[unlikely]] {
                census_idle_since.store(NowNs(), std::memory_order_release);
            }
            if (Common::FrameTimeline::enabled && !idle) [[unlikely]] {
                idle = true;
                Common::FrameTimeline::Record(Common::FrameTimeline::Ev::BackIdleBegin,
                                              read_position);
            }
            if (stats && !stats_idle) [[unlikely]] {
                stats_idle = true;
                std::scoped_lock lock{stats_mutex};
                stats_idle_since = NowNs();
            }
            // Reading the kick (acquire) makes what the front asked for before it visible.
            kicked.exchange(false, std::memory_order_acq_rel);
            Service();
            // The front usually sends more within microseconds: spin briefly (a few
            // microseconds), then block until Publish or Kick wakes it.
            for (u32 spins = 0; spins < 1024 && available == read_position &&
                                !kicked.load(std::memory_order_relaxed);
                 ++spins) {
                Pause();
                available = published.load(std::memory_order_acquire);
            }
            if (available == read_position) {
                if (kicked.load(std::memory_order_relaxed)) {
                    continue; // the service hook again
                }
                // An owed submit: made once the GPU ran out of submitted work or the debt is 1 ms
                // old; till then the back sleeps 250 us at a time and looks again (parks often
                // resume within that: one submit for several). The flag is a hint (a park noted a
                // debt); the scheduler's debt and its age decide (an ordinary submit may have
                // paid it since).
                bool timed = false;
                if (submit_owed) {
                    using IdleDebt = VideoCore::IdleDebt;
                    switch (system->GPU().IdleDebtState()) {
                    case IdleDebt::None:
                        submit_owed = false;
                        break;
                    case IdleDebt::Due:
                        PaySubmitDebt();
                        continue;

                    case IdleDebt::Wait:
                        timed = true;
                        break;
                    }
                }
                // EDEN_NX2_WAKE_STAMPS: begun before the last look and the hot wait (its poll is
                // part of the wait; a wake after the look keeps its stamp), kept only for the wait.
                u64 wait_begin = 0;
                if (Nx2Perf::wake_stamps) [[unlikely]] {
                    wait_begin = Nx2Perf::HostWaitBegin(Nx2Perf::HostWait::BackSleep);
                }
                // Publish and Kick bump `wake` when they see back_waiting: read it before the
                // last look at `published` and `kicked`, so one in between ends the wait at once.
                back_waiting.store(BackPolling, std::memory_order_seq_cst);
                const u32 seen = wake.load(std::memory_order_seq_cst);
                available = published.load(std::memory_order_seq_cst);
                if (available == read_position && !kicked.load(std::memory_order_seq_cst) &&
                    !stop_token.stop_requested()) {
                    // The timed sleep's bound holds with the hot wait too: its poll is capped
                    // there, the sleep gets the rest (none left: the loop looks again).
                    constexpr auto sleep_bound = std::chrono::microseconds{250};
                    std::chrono::nanoseconds sleep_timeout = sleep_bound;
                    if (BackHotWaitOn()) [[unlikely]] {
                        const auto polled = BackHotWait(
                            wake, seen,
                            timed ? (std::min)(back_hot_wait_window, sleep_bound)
                                  : back_hot_wait_window,
                            stop_token);
                        sleep_timeout = sleep_bound - polled;
                    }
                    // The front bumps `wake` without a syscall while it sees BackPolling.
                    // Store the kernel sleep, then look at `wake` (Dekker with WakeBack): a bump
                    // since `seen` ends the wait here, one after the look comes with its syscall.
                    back_waiting.store(BackSleepingEager, std::memory_order_seq_cst);
                    const bool sleep = wake.load(std::memory_order_seq_cst) == seen;
                    if (!sleep) {
                        // A wake came since `seen`: the loop looks again.
                    } else if (timed) {
                        if (sleep_timeout.count() > 0) {
                            WaitOnWordFor(wake, seen, static_cast<u64>(sleep_timeout.count()));
                        }
                    } else {
                        WaitOnWord(wake, seen);
                    }
                    if (wait_begin != 0) [[unlikely]] {
                        Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::BackSleep, wait_begin);
                    }
                }
                // Polling again (the loop looks once more before it sleeps).
                back_waiting.store(BackPolling, std::memory_order_relaxed);
                continue;
            }
        }
        if (polling) {
            // Busy: the front goes back to publishing in batches.
            polling = false;
            back_waiting.store(BackBusy, std::memory_order_relaxed);
        }
        if (idle) [[unlikely]] {
            idle = false;
            Common::FrameTimeline::Record(Common::FrameTimeline::Ev::BackIdleEnd, available);
        }
        if (stats && stats_idle) [[unlikely]] {
            stats_idle = false;
            std::scoped_lock lock{stats_mutex};
            const u64 now = NowNs();
            const u64 end = (std::min)(now, stats_window_end);
            const u64 begin = (std::max)(stats_idle_since, stats_window_begin);
            stats_idle_since = 0;
            if (end > begin) {
                Nx2Perf::Add(Nx2Perf::Counter::SemResumeBackIdleNs, end - begin);
            }
        }
        if (census) [[unlikely]] {
            if (const u64 since = census_idle_since.load(std::memory_order_relaxed); since != 0) {
                const u64 now = NowNs();
                const u32 seq = census_idle_seq.load(std::memory_order_relaxed);
                census_idle_seq.store(seq + 1, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                census_idle_ns.fetch_add(now > since ? now - since : 0, std::memory_order_relaxed);
                census_idle_since.store(0, std::memory_order_relaxed);
                census_idle_seq.store(seq + 2, std::memory_order_release);
            }
        }
        if (Nx2Perf::wake_stamps) [[unlikely]] {
            Nx2Perf::CountCpuTierPerPresent(
                Core::g_nx2_present_count.load(std::memory_order_relaxed), tier_present,
                Nx2Perf::Counter::BackTier0);
        }
        const bool timed = batch_end != 0;
        const u64 batch_start = timed ? NowNs() : 0;
        g_back_busy.store(true, std::memory_order_relaxed);
        RunEntriesGuarded(read_position, available);
        g_back_busy.store(false, std::memory_order_release);
        StoreConsumed(read_position);
        if (timed) {
            constexpr u64 scale = BatchSampleMask + 1;
            Nx2Perf::Add(Nx2Perf::Counter::PrepBackIdleNs, (batch_start - batch_end) * scale);
            Nx2Perf::Add(Nx2Perf::Counter::PrepBackBusyNs, (NowNs() - batch_start) * scale);
            batch_end = 0;
        }
        // The next batch is timed: the idle time before it starts here.
        if (Nx2Perf::enabled && (++batch_tick & BatchSampleMask) == 0) {
            batch_end = NowNs();
        }
    }
}

} // namespace VideoCommon
