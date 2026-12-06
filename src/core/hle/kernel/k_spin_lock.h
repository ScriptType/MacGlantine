// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <mutex> // Kernel headers that use std::mutex get it through this one

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "core/hle/kernel/k_scoped_lock.h"

namespace Kernel {

class KSpinLock {
public:
    explicit KSpinLock() = default;

    YUZU_NON_COPYABLE(KSpinLock);
    YUZU_NON_MOVEABLE(KSpinLock);

    void Lock();
    void Unlock();
    bool TryLock();

protected:
    /// Lock after the first try failed: spins, then sleeps. Returns whether it slept.
    bool LockContended();

    // 0 free, 1 held, 2 held with (possible) sleepers. The scheduler lock is taken by every
    // core thousands of times a frame and held for microseconds: a contended Lock spins briefly
    // before sleeping, instead of putting the host thread to sleep at once and paying its
    // wake-up latency (std::mutex did).
    std::atomic<u32> m_state{0};
};

/// The scheduler lock's spin lock (KAbstractSchedulerLock): its word alone on a 128-byte line
/// (Apple's cache line), so the holder's writes beside it (lock count, owner, the priority
/// queues) do not bounce the waiters' line. KSpinLock's contended path;
/// EDEN_NX2_DRAWPREP_STATS counts it (sched_lock_*).
class alignas(128) KAlignedSpinLock final : public KSpinLock {
public:
    /// Reads the tick frequency for the counters here, off the lock path.
    explicit KAlignedSpinLock();

    void Lock();
};
static_assert(sizeof(KAlignedSpinLock) == 128);

using KNotAlignedSpinLock = KSpinLock;

using KScopedSpinLock = KScopedLock<KSpinLock>;
using KScopedAlignedSpinLock = KScopedLock<KAlignedSpinLock>;
using KScopedNotAlignedSpinLock = KScopedLock<KNotAlignedSpinLock>;

} // namespace Kernel
