// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef __APPLE__
#include <os/lock.h>
#else
#include <mutex>
#endif

namespace Common {

/// A mutex for short holds on threads that make the picture: who waits stays awake as long as the holder runs, and lends him its priority. std::mutex sleeps at once, and the
/// wake-up takes longer than most holds. Not recursive (the system ends the process, where std::mutex would hang), not for std::condition_variable (the _any one works).
class AwakeMutex {
public:
#ifdef __APPLE__
    void lock() noexcept {
        os_unfair_lock_lock_with_flags(&native, OS_UNFAIR_LOCK_FLAG_ADAPTIVE_SPIN);
    }
    [[nodiscard]] bool try_lock() noexcept {
        return os_unfair_lock_trylock(&native);
    }
    void unlock() noexcept {
        os_unfair_lock_unlock(&native);
    }

private:
    os_unfair_lock native = OS_UNFAIR_LOCK_INIT;
#else
    void lock() {
        native.lock();
    }
    [[nodiscard]] bool try_lock() {
        return native.try_lock();
    }
    void unlock() {
        native.unlock();
    }

private:
    std::mutex native;
#endif
};

} // namespace Common
