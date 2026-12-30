// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstdint>
#include <thread>

namespace Common {

/// Between two looks at something another thread is about to change. sched_yield is no short pause on macOS: if another thread could use the core, the kernel puts the caller
/// at the lowest priority for up to 10 ms, whatever its own is. So a wait of the threads that make the picture stays awake first, and behind Limit it sleeps in short pieces,
/// because the other thread may need this core (a Mac with eight): 25 us each, with free and with full cores.
class AwakeWait {
public:
    static constexpr std::chrono::microseconds Limit{100};
    static constexpr std::chrono::microseconds Nap{20};

    /// `n` pipeline refills, about 8 ns each.
    static void Pause([[maybe_unused]] std::uint32_t n = 32) {
#if defined(__aarch64__)
        for (std::uint32_t i = 0; i < n; ++i) asm volatile("isb" ::: "memory");
#endif
    }

    void Step() {
#if defined(__aarch64__)
        const std::uint64_t now = __builtin_arm_rsr64("CNTVCT_EL0");
        if (begin == 0) {
            begin = now;
            limit = __builtin_arm_rsr64("CNTFRQ_EL0") / 1'000'000 * Limit.count();
        }
        if (now - begin < limit) {
            Pause();
            return;
        }
        std::this_thread::sleep_for(Nap);
#else
        std::this_thread::yield();
#endif
    }

private:
    std::uint64_t begin{}, limit{}; ///< Of the generic timer; 0: no step yet
};

/// std::lock for two, by its own rule and without its system call: take one, try the other, let go, and begin with the other one. So no order is needed among those who take both,
/// and whoever is held up waits in that lock's own way (which sleeps).
template <class A, class B>
void LockBoth(A& a, B& b) {
    for (std::uint32_t round = 1;; ++round) {
        a.lock();
        if (b.try_lock()) return;
        a.unlock();
        AwakeWait::Pause(round & 15);
        b.lock();
        if (a.try_lock()) return;
        b.unlock();
        AwakeWait::Pause(round & 7); // (two that do the same do not stay in step)
    }
}

/// std::scoped_lock for two, by LockBoth.
template <class A, class B>
class [[nodiscard]] BothLocks {
public:
    BothLocks(A& a_, B& b_) : a{a_}, b{b_} {
        LockBoth(a, b);
    }
    ~BothLocks() {
        a.unlock();
        b.unlock();
    }
    BothLocks(const BothLocks&) = delete;
    BothLocks& operator=(const BothLocks&) = delete;

private:
    A& a;
    B& b;
};

} // namespace Common
