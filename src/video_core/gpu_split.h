// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace VideoCommon {

// An ordered queue from the GPU thread (the front) to the work behind the rasterizer (the back),
// a single-producer single-consumer ring of entries: deferred calls (Defer) and the draw-prep
// packets (draw_prep.h). Inline, the front runs each entry itself as soon as it is published
// (Queued, not Active); with a back thread (Active) the front waits for it (Drain, DrainTo)
// only where it needs a result of the work queued before.
class GpuSplit {
public:
    using Thunk = void (*)(const u64* payload);

    static GpuSplit& Get() {
        return instance;
    }

    static bool IsBackThread() {
        return back_thread_context;
    }

    /// Whether a back thread runs the queued work (front thread only).
    [[nodiscard]] bool Active() const {
        return active;
    }
    /// Whether work goes through the ring (a back thread, or inline on the front).
    [[nodiscard]] bool Queued() const {
        return queued;
    }

    /// Starts the ring: with a back thread when `worker`, else consumed inline by the front.
    void Start(Core::System& system, bool worker);
    void Stop();

    /// Runs `func` on the back after everything sent before it. Must be trivially copyable.
    template <typename Func>
    void Defer(const Func& func) {
        static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
        constexpr size_t payload = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        u64* const entry = BeginPacket(&CallThunk<Func>, payload);
        std::memcpy(entry, &func, sizeof(Func));
        EndPacket(payload);
    }
    void DeferFunction(std::function<void()>&& func);

    /// Room for an entry of `words` payload words that `thunk` runs on the back (it gets the
    /// payload). EndPacket(words) sends it and returns the position after it (DrainTo).
    u64* BeginPacket(Thunk thunk, size_t words) {
        u64* const entry = Reserve(2 + words);
        entry[0] = static_cast<u64>(Kind::Call) | (u64{words} << 8);
        entry[1] = reinterpret_cast<u64>(thunk);
        return entry + 2;
    }
    u64 EndPacket(size_t words) {
        Commit(2 + words);
        return write_position;
    }

    /// The position after the last entry sent (front).
    [[nodiscard]] u64 WritePosition() const {
        return write_position;
    }
    /// The ring words written and not yet consumed by the back (front).
    [[nodiscard]] u64 FrontLead() {
        consumed_cache = consumed.load(std::memory_order_acquire);
        return write_position - consumed_cache;
    }
    /// Whether the back ran everything up to `position` (front).
    [[nodiscard]] bool Consumed(u64 position) {
        if (consumed_cache >= position) {
            return true;
        }
        consumed_cache = consumed.load(std::memory_order_acquire);
        return consumed_cache >= position;
    }
    /// Whether the back ran everything published to it (any thread; true without a back
    /// thread). The qrw_ordered_idle/busy split.
    [[nodiscard]] bool BackDrained() const {
        return consumed.load(std::memory_order_acquire) >=
               published.load(std::memory_order_acquire);
    }

    /// Front: whether the back ran everything up to `position`, a parked acquire's gate. If not,
    /// the back wakes the GPU thread's pending wait (Nx2SemaphoreWaiters::Wake)
    /// once it has: the lowest gate asked for counts, and the caller asks again at each check.
    /// Both sides are sequentially consistent (this stores the gate, then reads `consumed`; the
    /// back stores `consumed`, then reads the gate): one of them sees the other.
    /// Invariant: ClearGateWake (a resume) is always followed by a ResumePending pass, whose
    /// checks of the still parked acquires ask again, before the GPU thread's WaitForWake.
    [[nodiscard]] bool GatePassed(u64 position) {
        // Passed already: nothing to register.
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (consumed_cache >= position) {
            return true;
        }
        u64 current = wake_at.load(std::memory_order_seq_cst);
        while (position < current &&
               !wake_at.compare_exchange_weak(current, position, std::memory_order_seq_cst)) {
        }
        consumed_cache = consumed.load(std::memory_order_seq_cst);
        return consumed_cache >= position;
    }
    /// Front: no gate to wake at (a parked acquire resumed; the others ask again).
    void ClearGateWake() {
        wake_at.store(~0ULL, std::memory_order_relaxed);
    }

    /// The front waits while more than `entries` entries are queued (0: no cap).
    void SetLagCap(u32 entries);

    /// Back: a park's command list end closed the command epoch without its submit
    /// (EndCommandEpoch); the back makes it before it sleeps (PaySubmitDebt), if no submit came
    /// since.
    void NoteSubmitOwed() {
        submit_owed = true;
    }

    /// Called by the back after each entry and before it sleeps (direct memory submit
    /// requests a guest CPU thread waits for, which only the recording thread can serve).
    void SetService(void (*service)(void*), void* user) {
        service_fn = service;
        service_user = user;
    }

    /// EDEN_NX2_SPLIT_CHECK=1 (debug): reports, with its stack, a thread other than the back
    /// using back-owned state (the Vulkan scheduler) while the back runs entries.
    static inline bool check_owner{};
    static void CheckOwner(const char* where);

    /// Makes what was sent visible to the back (inline: runs it).
    void Publish();
    /// Waits until the back executed everything sent so far.
    void Drain();
    /// Waits until the back executed everything up to `position` (EndPacket, WritePosition).
    /// `reason`: the perf counter a wait adds to (Count: none). Returns the nanoseconds it
    /// waited when that wait was timed (perf on, one wait of 16, counted 16 times), else 0.
    u64 DrainTo(u64 position, u32 reason = ~0U);

    /// Front: wakes the back to run its service hook now (a direct memory submit request).
    void Kick();
    /// Front: runs `func(arg)` on the back between two entries, before the ones still queued,
    /// and waits for it (no back thread: runs it now). Only for calls whose result the queued
    /// entries can't change (draw prep drained their writers to the range first). Returns the
    /// wait's sampled nanoseconds, as DrainTo.
    u64 Urgent(void (*func)(void*), void* arg);
    /// Front: nanoseconds it waited for the back so far (perf on).
    [[nodiscard]] u64 FrontWaitNs() const {
        return front_wait_ns;
    }
    /// Front: a wait for the back elsewhere (GPU writes the back must submit).
    void AddFrontWait(u64 ns);

    /// EDEN_NX2_GPU_CENSUS (step 7a): the back's idle nanoseconds so far (with the open idle
    /// span; the census only, else 0).
    [[nodiscard]] u64 CensusBackIdleNs() const;
    /// ... front: a proven park's producer (its packet's ring end): the next DrainTo within 64
    /// packets (CensusPacket) is counted as park_drain_same (at or past it) or _other, none
    /// as park_drain_none.
    void CensusArmDrain(u64 producer);
    /// ... front: while held, DrainTo does not count (a parked acquire's resume reads).
    void CensusHoldDrain(bool hold) {
        census_drain_hold = hold;
    }
    /// EDEN_NX2_DRAWPREP_STATS, front: a parked acquire resumed now. The back's idle time in the
    /// 50 us after it counts as sem_resume_back_idle_ns (overlapping windows merged).
    void StatsResume();

    /// EDEN_NX2_HANDOFF_STATS: the GPU thread's state (0 running, 1 only parked channels, 2 no
    /// work), and the kind of the ring entry the back runs (draw prep's packet kind; 7: not a
    /// draw prep packet), for the back's entry time by both (hs_back_*).
    static inline std::atomic<u8> hs_front_state{};
    static inline thread_local u8 hs_entry_kind = 7;

    /// ... front: a packet sent (draw prep's Emit); the 65th since the arm counts
    /// park_drain_none.
    void CensusPacket() {
        if (census_drain_producer != 0 && ++census_drain_packets > 64) [[unlikely]] {
            CensusDrainExpired();
        }
    }

private:
    enum class Kind : u64 {
        Wrap, ///< The rest of the ring is unused: continue at its start
        Call, ///< Bits 8-31 payload size in words; word 1 thunk, then the payload
    };

    /// back_waiting: busy; idle without a kernel sleep (its spin and hot wait: a `wake` bump is
    /// enough, no syscall); in or entering the kernel sleep. Eager publish: while the back has
    /// nothing to run, the front's Commit publishes each packet at once (from BackPolling on)
    /// instead of every PublishEvery words. Counter: split_wake_syscalls_skipped.
    enum BackWait : u32 { BackBusy, BackPolling, BackSleepingEager };

    static constexpr size_t RingWords = size_t{1} << 20; // 8 MiB
    static constexpr size_t RingMask = RingWords - 1;
    static constexpr size_t PublishEvery = 256;
    static constexpr size_t MaxLagCap = 4096;

    template <typename Func>
    static void CallThunk(const u64* payload) {
        (*reinterpret_cast<const Func*>(payload))();
    }

    /// Room for an entry of `words` at the write position (never across the ring's end).
    u64* Reserve(size_t words) {
        const size_t index = write_position & RingMask;
        if (index + words <= RingWords && write_position + words - consumed_cache <= RingWords)
            [[likely]] {
            return &ring[index];
        }
        return ReserveSlow(words);
    }
    u64* ReserveSlow(size_t words);
    void Commit(size_t words) {
        write_position += words;
        if (lag_cap != 0) {
            CommitLag();
        }
        // Eager publish: at once while the back polls or sleeps for work.
        if (inline_mode || write_position - published_local >= publish_every ||
            back_waiting.load(std::memory_order_relaxed) >= BackPolling) {
            Publish();
        }
    }
    void CommitLag();
    /// Front, after it stored `published` or `kicked`: wakes the back if it waits (BackWait).
    void WakeBack();
    void WaitForSpace(size_t words);
    /// Front: until `consumed` reaches `target`, spinning `spins` times, then sleeping (each
    /// sleep adds to the perf counter `sleep_counter`). Returns the sampled wait nanoseconds
    /// (`exact`: every wait timed, unscaled).
    u64 WaitForConsumed(u64 target, u32 spins, u32 sleep_counter, bool exact = false);
    /// Back: hands ring space back, waking the front if it sleeps in WaitForConsumed and this
    /// reaches its target.
    void StoreConsumed(u64 position);

    void BackLoop(std::stop_token stop_token);
    /// Runs the entries up to `available` from `read_position` on (the back, or inline).
    void RunEntries(u64& read_position, u64 available);
    [[gnu::noinline]] void RunEntriesGuarded(u64& read_position, u64 available);
    void Service() {
        if (urgent_posted.load(std::memory_order_acquire) !=
            urgent_done.load(std::memory_order_relaxed)) [[unlikely]] {
            RunUrgent();
        }
        if (service_fn != nullptr) {
            service_fn(service_user);
        }
    }
    void RunUrgent();
    /// EDEN_NX2_GPU_CENSUS: an armed proven park saw no front drain within 64 packets.
    void CensusDrainExpired();
    /// Back, before it sleeps: the submit NoteSubmitOwed noted.
    void PaySubmitDebt();

    Core::System* system{};
    bool submit_owed{}; ///< Back only (NoteSubmitOwed)
    bool active{};
    bool queued{};
    bool inline_mode{};
    bool handoff_stats{}; ///< EDEN_NX2_HANDOFF_STATS with the back thread: RunEntries times entries
    std::unique_ptr<u64[]> ring;
    void (*service_fn)(void*){};
    void* service_user{};

    // Front side, in its own 128-byte block (Apple's cache line): the back writes the fields
    // before it (submit_owed), which made the front's ring writes share that line.
    alignas(128) u64 write_position{};
    u64 published_local{};
    u64 consumed_cache{};
    /// Words between publishes: small right after a drain, while the back has nothing to do.
    size_t publish_every{PublishEvery};
    u32 lag_cap{};
    u64 entries_committed{};
    std::array<u64, MaxLagCap> lag_positions{};

    // Inline: the front's read position.
    u64 inline_read{};
    bool inline_running{};

    static GpuSplit instance;
    static inline thread_local bool back_thread_context{};

    // Shared words grouped by the thread that writes them, each group on its own 128-byte line
    // (Apple's cache line), so a back-written and a front-written hot field never share one.
    alignas(128) std::atomic<u64> published{}; ///< Front
    alignas(128) std::atomic<u64> consumed{};  ///< Back
    /// What the back does while it has nothing to run (BackWait; Back): Publish and Kick bump
    /// `wake` unless it is busy, and wake it in the kernel only while it may sleep there.
    alignas(128) std::atomic<u32> back_waiting{};
    /// GatePassed's wake position (~0: none). Front and back (the back's CAS takes it).
    alignas(128) std::atomic<u64> wake_at{~0ULL};
    /// Front: the `consumed` position it waits for (the back stores `consumed` once there; ~0:
    /// none), and whether it sleeps (the back wakes it)...
    alignas(128) std::atomic<u64> front_target{~0ULL};
    std::atomic<bool> front_sleeping{};
    /// ... on this word, which each wake bumps (back).
    alignas(128) std::atomic<u32> front_wake{};
    /// The front asked for the service hook (Kick); the back clears it.
    alignas(128) std::atomic<bool> kicked{};
    // Front: urgent calls, one at a time (the front waits for each), and its wait bookkeeping.
    alignas(128) std::atomic<u32> urgent_posted{};
    void (*urgent_func)(void*){};
    void* urgent_arg{};
    std::atomic<bool> urgent_sleeping{};
    u64 front_wait_ns{};
    u32 wait_tick{}; ///< Front: waits so far (one of 16 is timed)
    /// EDEN_NX2_GPU_CENSUS (step 7a), front: CensusArmDrain's producer (0: none) and packets
    /// since.
    u64 census_drain_producer{};
    u32 census_drain_packets{};
    bool census_drain_hold{};
    alignas(128) std::atomic<u32> urgent_done{}; ///< Back
    /// EDEN_NX2_GPU_CENSUS, back: its idle time and the open idle span's start (0: busy).
    alignas(128) std::atomic<u64> census_idle_ns{};
    std::atomic<u64> census_idle_since{};
    /// ... odd while the back closes an idle span (CensusBackIdleNs retries).
    std::atomic<u32> census_idle_seq{};
    /// EDEN_NX2_DRAWPREP_STATS: StatsResume's window [begin, end) (front) and the back's open
    /// idle span's start (0: busy). The front's window replacement, the back's span start and
    /// its close each run under stats_mutex (taken only with the stats on), so a close always
    /// counts against the window it sees and no part of a span is lost or counted twice.
    alignas(128) std::mutex stats_mutex;
    u64 stats_window_begin{};
    u64 stats_window_end{};
    u64 stats_idle_since{};
    alignas(128) std::atomic<u32> wake{}; ///< Front (Publish, Kick, Stop), the back sleeps on it
    std::jthread back_thread;
};

} // namespace VideoCommon
