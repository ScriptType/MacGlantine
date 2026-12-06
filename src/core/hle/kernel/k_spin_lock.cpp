// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/hle/kernel/k_spin_lock.h"
#include "video_core/nx2_perf_counters.h"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace Kernel {

namespace {

// Spins of about 30-140 cycles each before a contended Lock sleeps (a few microseconds).
constexpr int SpinCount = 128;

void Pause() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

/// Read when the scheduler lock is made (KAlignedSpinLock's constructor), not on the lock path.
u64 tick_frequency = 0;

u64 Ticks() {
#if defined(__aarch64__)
    return __builtin_arm_rsr64("CNTVCT_EL0");
#else
    return 0;
#endif
}

} // Anonymous namespace

void KSpinLock::Lock() {
    u32 expected = 0;
    if (m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
        return;
    }
    LockContended();
}

bool KSpinLock::LockContended() {
    for (int spin = 0; spin < SpinCount; ++spin) {
        Pause();
        if (m_state.load(std::memory_order_relaxed) == 0) {
            u32 expected = 0;
            if (m_state.compare_exchange_weak(expected, 1, std::memory_order_acquire,
                                              std::memory_order_relaxed)) {
                return false;
            }
        }
    }
    // Mark the lock contended and sleep until it is released; taken this way it stays marked,
    // so its Unlock wakes the next sleeper.
    bool slept = false;
    while (m_state.exchange(2, std::memory_order_acquire) != 0) {
        m_state.wait(2, std::memory_order_relaxed);
        slept = true;
    }
    return slept;
}

void KSpinLock::Unlock() {
    if (m_state.exchange(0, std::memory_order_release) == 2) {
        m_state.notify_one();
    }
}

bool KSpinLock::TryLock() {
    u32 expected = 0;
    return m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed);
}

KAlignedSpinLock::KAlignedSpinLock() {
#if defined(__aarch64__)
    tick_frequency = __builtin_arm_rsr64("CNTFRQ_EL0");
#endif
}

void KAlignedSpinLock::Lock() {
    namespace Perf = VideoCommon::Nx2Perf;
    u32 expected = 0;
    if (m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
        return;
    }
    const bool stats = Perf::DrawPrepStats();
    const u64 start = stats ? Ticks() : 0;
    const bool slept = LockContended();
    if (stats) {
        Perf::Add(Perf::Counter::SchedLockContended);
        if (slept) {
            Perf::Add(Perf::Counter::SchedLockSleeps);
        }
        if (tick_frequency != 0) {
            Perf::Add(Perf::Counter::SchedLockWaitNs,
                      (Ticks() - start) * 1'000'000'000 / tick_frequency);
        }
    }
}

} // namespace Kernel
