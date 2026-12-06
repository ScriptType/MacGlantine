// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "common/assert.h"
#include "common/logging.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_worker_task.h"
#include "core/hle/kernel/k_worker_task_manager.h"
#include "core/hle/kernel/kernel.h"

#ifdef EDEN_PGO_GEN
// PGO training build (-fprofile-generate): compiler-rt's profile writer.
extern "C" int __llvm_profile_dump(void);
#endif

namespace Kernel {

KWorkerTask::KWorkerTask(KernelCore& kernel) : KSynchronizationObject{kernel} {}

void KWorkerTask::DoWorkerTask(KernelCore& kernel) {
    if (auto* const thread = this->DynamicCast<KThread*>(); thread != nullptr) {
        return thread->DoWorkerTaskImpl(kernel);
    } else {
        auto* const process = this->DynamicCast<KProcess*>();
        ASSERT(process != nullptr);

        return process->DoWorkerTaskImpl(kernel);
    }
}

KWorkerTaskManager::KWorkerTaskManager() : m_waiting_thread(1, "KWorkerTaskManager") {}

void KWorkerTaskManager::AddTask(KernelCore& kernel, WorkerType type, KWorkerTask* task) {
    ASSERT(type <= WorkerType::Count);
    kernel.WorkerTaskManager().AddTask(kernel, task);
}

void KWorkerTaskManager::AddTask(KernelCore& kernel, KWorkerTask* task) {
    KScopedSchedulerLock sl(kernel);
    m_waiting_thread.QueueWork([this, &kernel, task]() {
        // Noted for Drain's log (an id, never the pointer: the task may be freed by it).
        const u64 kind = task->DynamicCast<KThread*>() != nullptr ? 1 : 2;
        m_current.store(kind << KindShift | (task->GetId() & ((u64{1} << KindShift) - 1)),
                        std::memory_order_relaxed);

        // Do the task.
        task->DoWorkerTask(kernel);

        m_current.store(0, std::memory_order_relaxed);
    });
}

void KWorkerTaskManager::Drain() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto progress_at = start;
    size_t done = m_waiting_thread.WorkDone();
    bool warned = false;
    while (!m_waiting_thread.WaitForRequestsFor(std::chrono::milliseconds{250})) {
        const auto now = Clock::now();
        if (const size_t now_done = m_waiting_thread.WorkDone(); now_done != done) {
            done = now_done;
            progress_at = now;
        }
        const u64 current = m_current.load(std::memory_order_relaxed);
        const u64 kind = current >> KindShift;
        const u64 id = current & ((u64{1} << KindShift) - 1);
        const char* const kind_name = kind == 1 ? "thread" : kind == 2 ? "process" : "none";
        if (!warned && now - progress_at >= std::chrono::seconds{2}) {
            warned = true;
            LOG_ERROR(Kernel, "Exit worker: no progress for 2 s at shutdown, running {} {}",
                      kind_name, id);
        }
        if (now - start >= std::chrono::seconds{30}) {
            // Terminal: no teardown may run under the task (services, GPU, schedulers, objects),
            // and the worker cannot be joined, so the process ends here.
            LOG_CRITICAL(Kernel, "Exit worker still busy after 30 s at shutdown (running {} {}): "
                                 "ending the process",
                         kind_name, id);
            Common::Log::Stop();
#ifdef EDEN_PGO_GEN
            // A training run that stalls here still writes its profile (_Exit skips atexit).
            __llvm_profile_dump();
#endif
            // Every open FILE* (save files written through IOFile, stdout): _Exit drops stdio
            // buffers. The guest's own Flush/Commit of save data are no-ops here; writing those
            // through properly is out of scope.
            std::fflush(nullptr);
            std::_Exit(3);
        }
    }
}

} // namespace Kernel
