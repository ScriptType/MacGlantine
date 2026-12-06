// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace Common {

/// Returns the calling host thread's instance of a thread_local, as `get()` names it, e.g.
/// `FiberSafeTls([] { return &tls_var; })`.
///
/// Guest threads run on fibers, and a fiber can resume on another host thread (a core
/// migration, or a wake-up on another core). The compiler assumes a function runs on one thread
/// and may compute a thread_local's address once and reuse it after a call that switched fibers;
/// inlining (LTO in particular) makes that likely, and the fiber then uses the old host thread's
/// instance. This getter is never inlined and its result is opaque, so every call computes the
/// address on the thread that makes it.
template <typename Get>
[[gnu::noinline]] auto* FiberSafeTls(Get get) {
    auto* pointer = get();
    asm volatile("" : "+r"(pointer) : : "memory");
    return pointer;
}

} // namespace Common
