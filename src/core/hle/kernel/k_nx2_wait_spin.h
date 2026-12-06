// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/memory.h"
#include "video_core/nx2_perf_counters.h"

// A short watch of a guest word before a wait sleeps. Guest job systems hand work between
// threads through mutex waits many times a frame, and the signal often comes
// a few microseconds later. Sleeping costs the scheduler lock, a context switch, then the
// signaller's EndWait, an interrupt and the switch back; a thread that watches the word briefly
// (no lock, not a registered waiter) and sees it change returns what the kernel returns to a
// thread that entered the SVC that much later. Not being a registered waiter, a spinner can miss
// an ABA transient (the word changes and changes back between two samples); that only costs the
// spin window: after it the normal path reads the word again under the scheduler lock and does
// not sleep when it changed. While it spins (up to the window) the thread is not on the owner's
// waiter list either, so the owner gets no priority inheritance from it. Judged by A/B: the mutex
// spin measured faster and is on by default; the same spin before address arbiter waits did not
// pay and was removed.
namespace Kernel::Nx2WaitSpin {

/// The spin window in microseconds (measured best for the mutex spin; heavy -0.26..-0.50 ms).
constexpr u64 WindowUs = 8;

/// The window in CNTVCT ticks.
inline u64 WindowTicks() {
#if defined(__aarch64__)
    return WindowUs * __builtin_arm_rsr64("CNTFRQ_EL0") / 1'000'000;
#else
    return 0;
#endif
}

#if defined(__aarch64__)
inline u64 Now() {
    return __builtin_arm_rsr64("CNTVCT_EL0");
}

/// LDAXR of the word: arms the exclusive monitor, so the WFE after it ends on the line's next
/// write (or the event stream's tick, about 1 us).
inline s64 LoadExclusive(const u8* pointer, bool is_64_bit) {
    if (is_64_bit) {
        u64 value;
        __asm__ volatile("ldaxr %0, %1"
                         : "=r"(value)
                         : "Q"(*reinterpret_cast<const volatile u64*>(pointer))
                         : "memory");
        return static_cast<s64>(value);
    }
    u32 value;
    __asm__ volatile("ldaxr %w0, %1"
                     : "=r"(value)
                     : "Q"(*reinterpret_cast<const volatile u32*>(pointer))
                     : "memory");
    return static_cast<s32>(value);
}
#endif

/// Watches the guest word at `addr` (32 or 64 bits) while `still_waits(value)` holds, for the
/// window of `ticks`. True: it stopped holding, and the caller ends its wait without sleeping.
/// False (sleep as before): single core, an unaligned or
/// unbacked word, the window ran out, the core was interrupted (something else must run here),
/// the thread's spins rarely paid off lately (`credit` 0: only every 16th wait probes), or the
/// thread is terminating (the normal path reports that). The raw word read bypasses the
/// rasterizer download (GetPointerSilent), so a change it sees is only a hint: the word is read
/// again the coherent way the normal path reads it (Read32/Read64) before the wait ends, and a
/// word that still satisfies the wait there sleeps as before. Counts hit / timeout / interrupted
/// / credit skip / stale (that re-read still satisfied the wait) at `first`..`first + 4` with
/// EDEN_NX2_DRAWPREP_STATS.
// Spin's counters: five, in this order.
static_assert(static_cast<u32>(VideoCommon::Nx2Perf::Counter::LockSpinStale) ==
              static_cast<u32>(VideoCommon::Nx2Perf::Counter::LockSpinHit) + 4);

template <typename StillWaits>
bool Spin(KernelCore& kernel, KThread* thread, KThread::Nx2SpinCredit& credit,
          u64 ticks, VideoCommon::Nx2Perf::Counter first, u64 addr, bool is_64_bit,
          StillWaits&& still_waits) {
    namespace Perf = VideoCommon::Nx2Perf;
#if defined(__aarch64__)
    if (!kernel.IsMulticore() || (addr & (is_64_bit ? 7 : 3)) != 0) {
        return false;
    }
    const auto count = [first](u32 offset) {
        if (Perf::DrawPrepStats()) {
            Perf::Add(static_cast<Perf::Counter>(static_cast<u32>(first) + offset));
        }
    };
    if (credit.credit == 0 && (++credit.probe & 15) != 0) {
        count(3);
        return false;
    }
    const u8* const pointer = GetCurrentMemory(kernel).GetPointerSilent(addr);
    if (pointer == nullptr) {
        return false;
    }
    const PhysicalCore& core = kernel.CurrentPhysicalCore();
    // WFE where a bare one ends within about 1 us (the probe), else YIELD.
    const bool wfe = Perf::WfeEventStreamUsable();
    const u64 deadline = Now() + ticks;
    for (;;) {
        if (!still_waits(LoadExclusive(pointer, is_64_bit))) {
            __asm__ volatile("clrex" ::: "memory");
            auto& memory = GetCurrentMemory(kernel);
            const s64 coherent = is_64_bit ? static_cast<s64>(memory.Read64(addr))
                                           : static_cast<s64>(static_cast<s32>(memory.Read32(addr)));
            if (still_waits(coherent)) {
                count(4);
                return false;
            }
            credit.credit = static_cast<u8>(credit.credit + 2 > 16 ? 16 : credit.credit + 2);
            count(0);
            return !thread->IsTerminationRequested();
        }
        if (wfe) {
            __asm__ volatile("wfe" ::: "memory");
        } else {
            __builtin_arm_yield();
        }
        __asm__ volatile("clrex" ::: "memory");
        if (core.IsInterrupted()) {
            count(2);
            return false;
        }
        if (Now() >= deadline) {
            if (credit.credit > 0) {
                --credit.credit;
            }
            count(1);
            return false;
        }
    }
#else
    return false;
#endif
}

} // namespace Kernel::Nx2WaitSpin
