// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"
#include "common/thread_worker.h"

namespace Kernel {

class KernelCore;
class KWorkerTask;

class KWorkerTaskManager final {
public:
    enum class WorkerType : u32 {
        Exit,
        Count,
    };

    KWorkerTaskManager();

    static void AddTask(KernelCore& kernel, WorkerType type, KWorkerTask* task);

    /// Shutdown: waits until every queued task ran, polling every 250 ms; ERROR once after 2 s
    /// without progress, naming the running task. A task that has not finished within 30 s ends
    /// the process (CRITICAL log, logging flushed, _Exit(3)): nothing may be torn down under it.
    void Drain();

private:
    void AddTask(KernelCore& kernel, KWorkerTask* task);

private:
    /// The task running now (Drain's log), one coherent snapshot: the kind in the top 2 bits
    /// (0 none, 1 thread, 2 process), the object id below.
    static constexpr u64 KindShift = 62;
    std::atomic<u64> m_current{};

    Common::ThreadWorker m_waiting_thread;
};

} // namespace Kernel
