// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#ifdef __APPLE__
#include <os/os_sync_wait_on_address.h>
#endif

namespace Common {

/// A recursive mutex that spins briefly before sleeping. The GPU caches' locks are taken tens of
/// thousands of times a second by the GPU thread, the fencing thread and CPU write traps, and
/// held for microseconds: std::recursive_mutex put a waiting thread to sleep at once, and its
/// wake-up took longer than the critical section (title 1's GPU thread spent ~8% asleep there).
class SpinRecursiveMutex {
public:
    void lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            LockContended();
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
        NoteHolder();
    }

    bool try_lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return true;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            return false;
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
        NoteHolder();
        return true;
    }

    /// What holds the mutex while a wait begins (WaitStats): by default the holder's thread
    /// kind (t_wait_class), or the hold its owner marked (SetHolder).
    enum Holder : std::uint8_t {
        HolderOther,     ///< A thread of wait class 0 (e.g. the fencing thread outside its pops)
        HolderFence,     ///< The fencing thread's download pops (SetHolderTag)
        HolderBack,      ///< The GPU back thread
        HolderFront,     ///< The GPU thread
        HolderVcpu,      ///< A guest CPU core thread, unmarked
        HolderXferGpu,   ///< ... a store's ownership transfer over buffer GPU data
        HolderXferNoGpu, ///< ... a store's ownership transfer without buffer GPU data
        HolderRead,      ///< ... a read's ownership transfer
        NumHolders,
    };

    /// Contended lock() calls that began while the holder had its tag set (SetHolderTag), and
    /// their nanoseconds of spinning and sleeping.
    struct WaitStats {
        std::atomic<std::uint64_t> waits{};
        std::atomic<std::uint64_t> ns{};
        /// ... ns by the waiting thread's t_wait_class.
        std::array<std::atomic<std::uint64_t>, 4> class_ns{};
        /// EDEN_NX2_HANDOFF_STATS: every contended lock() (holder, waiter's t_wait_class, ns),
        /// tagged or not (null: only the tagged ones count, above).
        void (*holder_hook)(std::uint8_t holder, std::uint8_t wait_class, std::uint64_t ns){};
    };
    /// The kind of thread a tagged wait is counted for (WaitStats::class_ns): 0 other, 1 the
    /// GPU back thread, 2 the GPU thread (draw prep's front), 3 a guest CPU core thread.
    static constexpr std::size_t NumWaitClasses = 4;
    static inline thread_local std::uint8_t t_wait_class = 0;

    /// Counts tagged waits into `stats` from now on (null: none). Set before other threads use
    /// the mutex; uncontended locks never look at it.
    void EnableWaitStats(WaitStats* stats) {
        wait_stats = stats;
    }

    /// The owner marks (or unmarks) its hold: waits that begin while it is marked are counted.
    void SetHolderTag(bool tag) {
        SetHolder(tag ? HolderFence : ClassHolder());
    }

    /// The owner marks what its hold is (with wait stats only; the next lock sets it again).
    void SetHolder(Holder kind) {
        if (wait_stats != nullptr) {
            holder.store(kind, std::memory_order_relaxed);
        }
    }

    /// Whether the calling thread holds the mutex (a callee that may only run under it).
    [[nodiscard]] bool HeldByThisThread() const noexcept {
        return owner.load(std::memory_order_relaxed) == std::this_thread::get_id();
    }

    void unlock() {
        if (--depth != 0) {
            return;
        }
        owner.store(std::thread::id{}, std::memory_order_relaxed);
        const std::uint32_t old = state.exchange(0, std::memory_order_release);
        // Both kinds marked (critical and other waits, rare): all of both wake, so no kind is left
        // asleep unmarked should libc++ ever wait on the state word itself (one kernel queue).
        const bool both = (old & (LibSleepers | OsSleepers)) == (LibSleepers | OsSleepers);
        if ((old & LibSleepers) != 0) {
            if (both) {
                state.notify_all();
            } else {
                state.notify_one();
            }
        }
#ifdef __APPLE__
        if ((old & OsSleepers) != 0) {
            if (both) {
                os_sync_wake_by_address_all(static_cast<void*>(&state), sizeof(state),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
            } else {
                os_sync_wake_by_address_any(static_cast<void*>(&state), sizeof(state),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
            }
        }
#endif
    }

    /// Set by video_core (Nx2Perf::InitCacheLockSpin; 0 until then): the GPU threads' waits
    /// (t_wait_class 1 and 2) spin with ISB for critical_spin_ticks of the ARM generic timer
    /// before they sleep, and then sleep in os_sync_wait_on_address (Apple) instead of the
    /// libc++ wait (which polls the clock for up to 64 us before its ulock sleep). Read per wait.
    static inline std::atomic<std::uint64_t> critical_spin_ticks{0};

private:
    // About 10 microseconds of spinning before sleeping.
    static constexpr int SpinCount = 1024;

    static void Pause() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

    static Holder ClassHolder() {
        constexpr std::array<Holder, NumWaitClasses> holders{HolderOther, HolderBack, HolderFront,
                                                             HolderVcpu};
        return holders[t_wait_class < NumWaitClasses ? t_wait_class : 0];
    }

    void NoteHolder() {
        if (wait_stats != nullptr) [[unlikely]] {
            holder.store(ClassHolder(), std::memory_order_relaxed);
        }
    }

    void LockContended() {
        WaitStats* const stats = wait_stats;
        if (stats == nullptr) [[likely]] {
            WaitForLock();
            return;
        }
        const std::uint8_t held_by = holder.load(std::memory_order_relaxed);
        const bool tagged = held_by == HolderFence;
        if (!tagged && stats->holder_hook == nullptr) {
            WaitForLock();
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        WaitForLock();
        const auto waited = std::chrono::steady_clock::now() - start;
        const auto ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count());
        if (tagged) {
            stats->waits.fetch_add(1, std::memory_order_relaxed);
            stats->ns.fetch_add(ns, std::memory_order_relaxed);
            stats->class_ns[t_wait_class < NumWaitClasses ? t_wait_class : 0].fetch_add(
                ns, std::memory_order_relaxed);
        }
        if (stats->holder_hook != nullptr) {
            stats->holder_hook(held_by, t_wait_class, ns);
        }
    }

    bool TryTake() {
        if (state.load(std::memory_order_relaxed) != 0) {
            return false;
        }
        std::uint32_t expected = 0;
        return state.compare_exchange_weak(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed);
    }

    void WaitForLock() {
#if defined(__APPLE__) && defined(__aarch64__)
        if ((t_wait_class == 1 || t_wait_class == 2) &&
            critical_spin_ticks.load(std::memory_order_relaxed) != 0) {
            WaitCritical();
            return;
        }
#endif
        for (int spin = 0; spin < SpinCount; ++spin) {
            Pause();
            if (TryTake()) {
                return;
            }
        }
        // Held with (possible) sleepers; taken this way it stays marked, so its unlock wakes
        // the next sleeper.
        for (;;) {
            const std::uint32_t old =
                state.fetch_or(Held | LibSleepers, std::memory_order_acquire);
            if ((old & Held) == 0) {
                return;
            }
            state.wait(old | Held | LibSleepers, std::memory_order_relaxed);
        }
    }

#if defined(__APPLE__) && defined(__aarch64__)
    /// The GPU threads' wait: ISB between looks (a pipeline refill, where yield is close to a
    /// nop on Apple cores), the timer read every 32 looks; then the os_sync sleep.
    void WaitCritical() {
        const std::uint64_t deadline = __builtin_arm_rsr64("CNTVCT_EL0") +
                                       critical_spin_ticks.load(std::memory_order_relaxed);
        for (std::uint32_t look = 1;; ++look) {
            asm volatile("isb" ::: "memory");
            if (TryTake()) {
                return;
            }
            if ((look & 31) == 0 && __builtin_arm_rsr64("CNTVCT_EL0") >= deadline) {
                break;
            }
        }
        for (;;) {
            const std::uint32_t old = state.fetch_or(Held | OsSleepers, std::memory_order_acquire);
            if ((old & Held) == 0) {
                return;
            }
            // Spurious returns (EINTR, another value) are fine: the loop looks again.
            os_sync_wait_on_address(static_cast<void*>(&state), old | Held | OsSleepers,
                                    sizeof(state), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        }
    }
#endif

    /// state: 0 free; Held, with LibSleepers (libc++ waits) and OsSleepers (os_sync waits,
    /// the GPU threads' critical waits) marked while threads may sleep for it (unlock wakes one of each).
    static constexpr std::uint32_t Held = 1;
    static constexpr std::uint32_t LibSleepers = 2;
    static constexpr std::uint32_t OsSleepers = 4;

    std::atomic<std::uint32_t> state{0};
    std::atomic<std::thread::id> owner{};
    std::uint32_t depth{}; ///< Recursion depth, touched only by the owner
    WaitStats* wait_stats{};
    std::atomic<std::uint8_t> holder{}; ///< Holder (with wait stats only)
};

} // namespace Common
