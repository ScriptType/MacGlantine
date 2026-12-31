// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>

#include <pthread.h>

#include "common/logging.h"
#include "common/nx2_host_fault.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/cpu_manager.h"
#include "frontend_common/emu_thread.h"
#include "video_core/gpu.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"

namespace FrontendCommon {

EmuThread::EmuThread(Core::System& system_, Callbacks callbacks_)
    : system{system_}, callbacks{std::move(callbacks_)} {}

void EmuThread::Start() {
    thread = std::thread([this] { Run(stop_source.get_token()); });
}

EmuThread::~EmuThread() {
    if (thread.joinable()) {
        thread.join();
    }
}

void EmuThread::Ended(void* self) {
    auto* const thread = static_cast<EmuThread*>(self);
    {
        std::scoped_lock lk{thread->finished_mutex};
        thread->ended = true;
    }
    thread->finished_cv.notify_all();
}

void EmuThread::Run(std::stop_token stop_token) {
    Common::SetCurrentThreadName("EmuControlThread");
    // Also runs when the thread is cancelled (Cancel).
    pthread_cleanup_push(&EmuThread::Ended, this);

    auto& gpu = system.GPU();
    system.RegisterHostThread();

    // Main process has been loaded. Make the context current to this thread and begin GPU and
    // CPU execution.
    gpu.ObtainContext();

    callbacks.load_progress(VideoCore::LoadCallbackStage::Prepare, 0, 0);
    if (Settings::values.use_disk_shader_cache.GetValue()) {
        system.Renderer().ReadRasterizer()->LoadDiskResources(
            system.GetShaderRecordId(system.GetApplicationProcessProgramID()), stop_token,
            [this](VideoCore::LoadCallbackStage stage, std::size_t value, std::size_t total) {
                callbacks.load_progress(stage, value, total);
            });
    }
    callbacks.load_progress(VideoCore::LoadCallbackStage::Complete, 0, 0);
    loading = false;

    gpu.ReleaseContext();
    gpu.Start();

    system.GetCpuManager().OnGpuReady();

    // A stop during loading: the guest runs until the shutdown's wait for AM's start is over, as
    // a game stopped just after it started. Paused (no Run), its services sleep on core timing
    // and AM would be ended inside its start, holding the applet manager's lock (fs1 deadlock).
    if (stop_token.stop_requested()) {
        system.Run();
    }

    if (system.DebuggerEnabled()) {
        system.InitializeDebugger();
    }

    in_loop = true;
    while (!stop_token.stop_requested()) {
        std::unique_lock lk{should_run_mutex};
        if (should_run) {
            system.Run();
            stopped.Reset();

            should_run_cv.wait(lk, stop_token, [&] {
                return !should_run || pending_shader_cache_title.has_value();
            });

            if (should_run && pending_shader_cache_title.has_value()) {
                const u64 program_id = *pending_shader_cache_title;
                pending_shader_cache_title.reset();

                // Loading is set before the stop is checked, and ForceStop sets the stop before
                // the shell reads Loading(): the shell either sees the reload or it never starts.
                loading = true;
                if (!stop_asked) {
                    lk.unlock();
                    ReloadDiskShaderCache(program_id, stop_token);
                    lk.lock();
                }
                loading = false;
            }
        } else {
            system.Pause();
            stopped.Set();

            should_run_cv.wait(lk, stop_token, [&] { return should_run.load(); });
        }
    }

    // Shutdown the main emulated process
    system.Renderer().StopBuilds();
    system.DetachDebugger();
    system.ShutdownMainProcess();

    {
        std::scoped_lock lk{finished_mutex};
        finished = true;
    }
    finished_cv.notify_all();
    if (callbacks.finished) {
        callbacks.finished();
    }
    pthread_cleanup_pop(1);
}

void EmuThread::ReloadDiskShaderCache(u64 program_id, std::stop_token stop_token) {
    if (!Settings::values.use_disk_shader_cache.GetValue()) {
        return;
    }

    LOG_INFO(Frontend, "Reloading disk shader cache for {:016X}", program_id);

    auto& gpu = system.GPU();

    system.Pause();
    gpu.WaitForIdle();
    gpu.ObtainContext();

    callbacks.shader_reload_started();
    callbacks.load_progress(VideoCore::LoadCallbackStage::Prepare, 0, 0);
    system.Renderer().ReadRasterizer()->LoadDiskResources(
        system.GetShaderRecordId(program_id), stop_token,
        [this](VideoCore::LoadCallbackStage stage, std::size_t value, std::size_t total) {
            callbacks.load_progress(stage, value, total);
        });
    callbacks.load_progress(VideoCore::LoadCallbackStage::Complete, 0, 0);
    callbacks.shader_reload_finished();

    gpu.ReleaseContext();
}

std::unique_lock<std::mutex> EmuThread::LockRun() {
    std::unique_lock lock{should_run_mutex, std::try_to_lock};
    while (!lock.owns_lock() && !Common::HostFault::Standstill()) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        void(lock.try_lock());
    }
    return lock;
}

void EmuThread::SetRunning(bool should_run_) {
    {
        // Notify the running thread to change state.
        const std::unique_lock run_lk{LockRun()};
        if (!run_lk) {
            return;
        }
        should_run = should_run_;
        should_run_cv.notify_one();
    }
    // Wait until paused, if pausing. A thread that is still loading pauses when it reaches its
    // loop; one that was asked to stop leaves the loop without pausing.
    if (!should_run_ && in_loop) {
        while (!stopped.WaitFor(std::chrono::milliseconds{20})) {
            if (stop_source.stop_requested() || Common::HostFault::Standstill()) {
                return;
            }
        }
    }
}

void EmuThread::ForceStop() {
    LOG_WARNING(Frontend, "Force stopping EmuThread");
    stop_asked = true;
    stop_source.request_stop();
}

void EmuThread::RequestDiskShaderCacheReload(u64 program_id) {
    const std::unique_lock run_lk{LockRun()};
    if (!run_lk) {
        return;
    }
    pending_shader_cache_title = program_id;
    should_run_cv.notify_one();
}

bool EmuThread::WaitFinished(int milliseconds) {
    {
        std::unique_lock lk{finished_mutex};
        if (!finished_cv.wait_for(lk, std::chrono::milliseconds{milliseconds},
                                  [this] { return finished; })) {
            return false;
        }
    }
    // The function has returned (the last callback included); the thread ends at once.
    if (thread.joinable()) {
        thread.join();
    }
    return true;
}

bool EmuThread::Finished() {
    std::scoped_lock lk{finished_mutex};
    return finished;
}

bool EmuThread::Cancel(int milliseconds) {
    if (!thread.joinable()) {
        return true;
    }
    pthread_cancel(thread.native_handle());
    {
        std::unique_lock lk{finished_mutex};
        if (!finished_cv.wait_for(lk, std::chrono::milliseconds{milliseconds},
                                  [this] { return ended; })) {
            lk.unlock();
            thread.detach();
            return false;
        }
    }
    thread.join();
    return true;
}

} // namespace FrontendCommon
