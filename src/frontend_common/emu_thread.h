// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The thread that runs a game session: loads the disk shader caches, starts the GPU and the CPU
// cores, pauses and resumes them, and shuts the main process down when it is asked to stop.
// The same steps as the earlier QThread (qt_common/render/emu_thread), without a UI toolkit:
// what were signals are callbacks, called on this thread.

#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

#include "common/common_types.h"
#include "common/thread.h"

namespace Core {
class System;
}
namespace VideoCore {
enum class LoadCallbackStage;
}

namespace FrontendCommon {

class EmuThread {
public:
    struct Callbacks {
        /// Disk shader cache progress (stage, value, total).
        std::function<void(VideoCore::LoadCallbackStage, std::size_t, std::size_t)> load_progress;
        /// The running game changed its program: its shader cache is loaded again.
        std::function<void()> shader_reload_started;
        std::function<void()> shader_reload_finished;
        /// The thread's function has returned (the main process is shut down). Last call.
        std::function<void()> finished;
    };

    /// The system must be loaded. The thread runs from Start().
    EmuThread(Core::System& system, Callbacks callbacks);
    void Start();
    /// The thread must have finished (WaitFinished) or been abandoned (Abandon).
    ~EmuThread();

    /// Runs or pauses emulation; pausing returns once the cores have stopped (at once when the
    /// thread has not reached its loop yet, has been asked to stop, or the graphics chip stands
    /// still).
    void SetRunning(bool should_run);
    bool IsRunning() const {
        return should_run;
    }

    /// Asks the thread to leave its loop and shut the main process down.
    void ForceStop();
    void RequestDiskShaderCacheReload(u64 program_id);

    /// Waits until the thread's function has returned; false when it has not within
    /// `milliseconds`.
    bool WaitFinished(int milliseconds);
    /// The thread's function has returned (the main process is shut down).
    bool Finished();
    /// A loading step runs (the disk shader cache, the precaches): its workers use the thread's
    /// stack and locks, so it must drain after ForceStop and never be cancelled.
    bool Loading() const {
        return loading;
    }
    /// The thread did not stop: it is cancelled (it ends at its next cancellation point without
    /// shutting the main process down, as QThread::terminate did). True when it has ended within
    /// `milliseconds`. False: it still runs, and this object must never be destroyed (the
    /// caller leaks it); nothing may use the system it runs on afterwards.
    bool Cancel(int milliseconds);

private:
    void Run(std::stop_token stop_token);
    /// should_run_mutex; without it when the graphics chip stands still, as the thread may hold it
    /// in a pause that never ends.
    std::unique_lock<std::mutex> LockRun();
    static void Ended(void* self);
    void ReloadDiskShaderCache(u64 program_id, std::stop_token stop_token);

    Core::System& system;
    Callbacks callbacks;

    std::stop_source stop_source;
    std::mutex should_run_mutex;
    std::condition_variable_any should_run_cv;
    Common::Event stopped;
    std::atomic_bool should_run{true};
    std::atomic_bool in_loop{false}; ///< The run/pause loop has been reached
    std::atomic_bool loading{true};  ///< Before the loop, and while a shader cache reloads
    std::atomic_bool stop_asked{false}; ///< ForceStop was called (pairs with `loading`)
    std::optional<u64> pending_shader_cache_title;

    std::mutex finished_mutex;
    std::condition_variable finished_cv;
    bool finished{}; ///< The function returned
    bool ended{};    ///< The thread is gone (returned or cancelled)

    std::thread thread;
};

} // namespace FrontendCommon
