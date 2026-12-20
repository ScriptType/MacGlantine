// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "common/assert.h"
#include "common/nx2_host_fault.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_frame_timeline.h"
#include "common/scope_exit.h"
#include "common/spin_recursive_mutex.h"
#include "common/settings.h"
#include "common/nx2_sched_class.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/frontend/graphics_context.h"
#include "core/hardware_properties.h"
#include "video_core/nx2_coh.h"
#include "video_core/control/scheduler.h"
#include "video_core/dma_pusher.h"
#include "video_core/draw_prep.h"
#include "video_core/gpu.h"
#include "video_core/gpu_thread.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2.h"
#include "video_core/nx2_profile.h"
#include "video_core/readback_diagnostics.h"
#include "video_core/host1x/host1x.h"
#include "video_core/renderer_base.h"

namespace VideoCommon::GPUThread {

namespace {

VideoCore::RasterizerDownloadArea ReadMemory(VideoCore::RasterizerInterface& rasterizer,
                                           const ThreadManager& manager, const SynchState& state,
                                           DAddr addr, u64 size, u64 published_work_sequence,
                                           ReadbackDependencyDiagnostics::Record* diagnostic,
                                           bool defer_wait = false) {
    // back_wait_ordered_read_*: its host GPU waits (downloads, query syncs) count as its own.
    Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::OrderedRead};
    if (diagnostic) {
        diagnostic->backend_start = ReadbackDependencyDiagnostics::Now();
    }
    const u64 generation = manager.ReadbackGeneration();
    auto area = rasterizer.GetFlushArea(addr, size);
    if (defer_wait) {
        // Read buffer wait: a download that would wait for the host GPU here (on the
        // pacing thread) is not done: the reader waits for the tick and reads again.
        if (const u64 tick =
                rasterizer.PendingReadbackTick(area.start_address,
                                               area.end_address - area.start_address);
            tick != 0) {
            area.wait_tick = tick;
            area.completed_generation = 0;
            return area;
        }
    }
    if (diagnostic) {
        diagnostic->backend_generation = generation;
        diagnostic->area_end = ReadbackDependencyDiagnostics::Now();
        diagnostic->preemptive_flag = area.preemtive;
    }
    Nx2Perf::t_query_host_sync = false;
    rasterizer.FlushRegion(area.start_address, area.end_address - area.start_address);
    area.preemtive = true;
    if (diagnostic) {
        diagnostic->host_sync = Nx2Perf::t_query_host_sync;
        diagnostic->flush_end = ReadbackDependencyDiagnostics::Now();
        diagnostic->checked_generation = manager.ReadbackGeneration();
        diagnostic->checked_sequence = state.published_work_sequence.load(std::memory_order_acquire);
        area.completed_generation =
            generation != 0 && diagnostic->checked_generation == generation &&
                    diagnostic->checked_sequence == published_work_sequence
                ? generation
                : 0;
    } else {
        area.completed_generation =
            generation != 0 && manager.ReadbackGeneration() == generation &&
                    state.published_work_sequence.load(std::memory_order_acquire) == published_work_sequence
                ? generation
                : 0;
    }
    return area;
}

// Tells a CPU thread waiting in PushCommand that its command ran.
void SignalCommand(SynchState& state, u64 fence, bool block) {
    state.signaled_fence.store(fence, std::memory_order_release);
    if (block) {
        if (Nx2Perf::wake_stamps) [[unlikely]] {
            Nx2Perf::PushSyncNotify(fence); // this fence's waiter takes it
        }
        state.signaled_fence.notify_all();
    }
}

/// EDEN_NX2_GPU_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, Nx2Perf::ResolveHotWaits):
/// before the GPU thread blocks in its two waits, the command queue pop and the semaphore park
/// (Nx2SemaphoreWaiters::WaitForWake), it polls the word its waker stores (the queue's write index;
/// the park's wake flag) for up to EDEN_NX2_GPU_HOT_WAIT_US microseconds (default 30): LDAXR arms
/// the exclusive monitor on the word, WFE sleeps until a store to its line or the event stream's
/// next tick (about 1.33 us on macOS), CLREX, then the clock. The blocking wait after it is
/// unchanged, with its own predicate (no wake is lost); at the park the poll is capped at the
/// wait's bound (EDEN_NX2_GPU_PARK_US, 200 us) and the wait gets what is left. `ab`: in A/B
/// phase 1 only. Counters: gpu_hot_wait_* (Nx2Perf::gpu_hot_wait holds the switch).
const auto gpu_hot_wait_window = std::chrono::microseconds{[] {
    const char* text = std::getenv("EDEN_NX2_GPU_HOT_WAIT_US");
    return text != nullptr ? std::strtoll(text, nullptr, 10) : 30LL;
}()};

/// EDEN_NX2_GPU_PARK_US=<n> (unset, or not a positive number: 200): the bound of each semaphore
/// park wait (Nx2SemaphoreWaiters::WaitForWake) once the GPU thread has polled its suspended
/// channels for 500 us without progress. A guest CPU store releasing a semaphore wakes nothing,
/// so the thread looks again at the latest after this step. With the hot wait its poll is capped
/// at the step and the wait gets what is left, as with the default.
const auto gpu_park_bound = std::chrono::microseconds{[] {
    const char* text = std::getenv("EDEN_NX2_GPU_PARK_US");
    const long long value = text != nullptr ? std::strtoll(text, nullptr, 10) : 0LL;
    return value > 0 ? value : 200LL;
}()};

bool GpuHotWaitOn() {
    return Nx2Perf::AbOn(Nx2Perf::gpu_hot_wait.load(std::memory_order_relaxed));
}

/// EDEN_NX2_GPU_HOT_WAIT: polls while `word` holds `idle`, for `window` at most or until a stop
/// request; returns the time it polled. A hit: the exclusive load saw the wake, or the look after
/// the deadline did.
template <typename T>
std::chrono::nanoseconds HotWait(const std::atomic<T>& word, T idle,
                                 std::chrono::microseconds window,
                                 const std::stop_token& stop_token) {
    using Clock = std::chrono::steady_clock;
    if (word.load(std::memory_order_acquire) != idle) {
        return {};
    }
    const auto start = Clock::now();
    const auto deadline = start + window;
    bool hit = false;
    bool stopped = false;
    while (true) {
#if defined(__aarch64__)
        // LDAXR reads the atomic's bytes: it must be exactly that wide, lock-free.
        static_assert(sizeof(std::atomic<T>) == sizeof(T) && std::atomic<T>::is_always_lock_free);
        static_assert(sizeof(T) == 1 || sizeof(T) == 8);
        u64 value;
        if constexpr (sizeof(T) == 1) {
            __asm__ volatile("ldaxrb %w0, %1"
                             : "=r"(value)
                             : "Q"(*reinterpret_cast<const volatile u8*>(&word))
                             : "memory");
        } else {
            __asm__ volatile("ldaxr %0, %1"
                             : "=r"(value)
                             : "Q"(*reinterpret_cast<const volatile u64*>(&word))
                             : "memory");
        }
        if (value != static_cast<u64>(idle)) {
            // The wake is there (the load-acquire orders what follows): a hit.
            __asm__ volatile("clrex" ::: "memory");
            hit = true;
            break;
        }
        __asm__ volatile("wfe" ::: "memory");
        __asm__ volatile("clrex" ::: "memory");
#else
        if (word.load(std::memory_order_acquire) != idle) {
            hit = true;
            break;
        }
        std::this_thread::yield();
#endif
        if (stop_token.stop_requested()) {
            stopped = true;
            break;
        }
        if (Clock::now() >= deadline) {
            // The wake may have come during the last step: a timeout only when it is not there.
            hit = word.load(std::memory_order_acquire) != idle;
            break;
        }
    }
    const auto polled = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    if (Nx2Perf::enabled && !stopped) {
        Nx2Perf::Add(hit ? Nx2Perf::Counter::GpuHotWaitHits : Nx2Perf::Counter::GpuHotWaitTimeouts);
        Nx2Perf::Add(Nx2Perf::Counter::GpuHotWaitNs, static_cast<u64>(polled.count()));
    }
    return polled;
}

} // Anonymous namespace

ThreadManager::ThreadManager(Core::System& system_)
    : system{system_}
{}

ThreadManager::~ThreadManager() = default;

void ThreadManager::StartThread(VideoCore::RendererBase& renderer, Core::Frontend::GraphicsContext& context, Tegra::Control::Scheduler& scheduler) {
    rasterizer = renderer.ReadRasterizer();
    // Direct guest memory: a new mapping's wait for in-flight GPU work is fatal again from here
    // (DirectMemory::WaitBacking returns while the GPU thread stops).
    Common::Nx2Direct::g_gpu_stopping.store(false, std::memory_order_release);
    // Acquire forwarding: asked on the GPU thread (the queue's consumer). The resume loop
    // returns to queued commands after a forwarded resume, and forwards wait for them.
    Nx2Perf::acq_forward_reader_stamp.store(0, std::memory_order_relaxed); // a new session
    Nx2Perf::acq_forward_commands_queued = [this] {
        return state.queue.WriteIndex().load(std::memory_order_acquire) != state.queue.ReadIndex();
    };
    // (The loop stays a lambda of its own, as it was profiled; the thread's entry below adds
    // only the fault handling around it.)
    const auto run = [&](std::stop_token stop_token) {
        Common::SetCurrentThreadName("GPU");
        Common::SpinRecursiveMutex::t_wait_class = 2; // EDEN_NX2_GPU_CENSUS: the front's lock waits
        // Records GPU work unless the split back thread does (GpuSplit::BackLoop changes it).
        Common::Nx2Direct::t_reader_mode = Common::Nx2Direct::ReaderMode::Recorder;
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
        Common::SetCurrentThreadToPerformanceCores();
        auto* const sched_slot =
            Common::SchedClass::Register(Common::SchedClass::Role::Gpu, "GPU");
        system.RegisterHostThread();

        auto current_context = context.Acquire();
        CommandDataContainer next;
        // When a pending channel last moved or a command arrived (see the polling below).
        auto last_progress = std::chrono::steady_clock::now();
        namespace Profile = VideoCommon::Nx2Profile;
        auto& split = VideoCommon::GpuSplit::Get();
        namespace Tl = Common::FrameTimeline;
        bool timeline_pending = false;
        auto& waiters = Tegra::Nx2SemaphoreWaiters::Get();
        u64 tier_present = 0; // EDEN_NX2_WAKE_STAMPS: CountCpuTierPerPresent
        // EDEN_NX2_HANDOFF_STATS: the front's stalls (1 only parked channels, 2 no work), for the
        // back's entries by front state (GpuSplit::hs_front_state) and hs_front_{park,idle}_ns.
        const bool handoff_stats = Nx2Perf::HandoffStats();
        const auto stall = [handoff_stats](u8 kind) -> u64 {
            if (!handoff_stats) [[likely]] {
                return 0;
            }
            VideoCommon::GpuSplit::hs_front_state.store(kind, std::memory_order_relaxed);
            return Nx2Perf::CsNowNs();
        };
        const auto stall_end = [handoff_stats](u8 kind, u64 since) {
            if (!handoff_stats) [[likely]] {
                return;
            }
            VideoCommon::GpuSplit::hs_front_state.store(0, std::memory_order_relaxed);
            Nx2Perf::Add(kind == 1 ? Nx2Perf::Counter::HsFrontParkNs
                                   : Nx2Perf::Counter::HsFrontIdleNs,
                         Nx2Perf::CsNowNs() - since);
        };
        while (true) {
            next = {};
            Common::SchedClass::Tick(sched_slot);
            if (Tl::enabled && timeline_pending != scheduler.HasPendingChannels()) [[unlikely]] {
                timeline_pending = !timeline_pending;
                Tl::Record(timeline_pending ? Tl::Ev::GpuPendingBegin : Tl::Ev::GpuPendingEnd);
            }
            Profile::Report();
            if (stop_token.stop_requested()) {
                if (!state.queue.TryPop(next)) {
                    break;
                }
            } else if (scheduler.HasPendingChannels()) {
                // Suspended channels wait on semaphores the CPU releases: poll them meanwhile.
                // Armed before the checks, so a release or push after them wakes the wait below.
                waiters.ArmWake();
                {
                    Profile::Scope scope{Profile::Zone::ResumePending};
                    if (scheduler.ResumePending(system.GPU())) {
                        // A channel moved: keep polling (not the 200 us wait below).
                        last_progress = std::chrono::steady_clock::now();
                    }
                }
                if (!state.queue.TryPop(next)) {
                    const u64 stall_since = stall(1);
                    SCOPE_EXIT {
                        stall_end(1, stall_since);
                    };
                    // The CPU usually releases the semaphore soon after: poll for half a
                    // millisecond, then wait for a wake (a GPU release, a fence batch, a
                    // syncpoint increment, a pushed command). A guest CPU store wakes nothing:
                    // the short timeout (EDEN_NX2_GPU_PARK_US, 200 us) bounds its wait (it was a
                    // 1 ms sleep, on the critical path several times a frame).
                    Profile::Scope scope{Profile::Zone::PendingSleep};
                    if (std::chrono::steady_clock::now() - last_progress <
                        std::chrono::microseconds{500}) {
                        std::this_thread::yield();
                    } else {
                        // EDEN_NX2_WAKE_STAMPS: begun before the last look and the hot wait
                        // (its poll is part of the wait), kept when no wake is there yet.
                        u64 wait_begin = 0;
                        if (Nx2Perf::wake_stamps) [[unlikely]] {
                            wait_begin = Nx2Perf::HostWaitBegin(Nx2Perf::HostWait::GpuPark);
                            if (waiters.WakeSignaled().load(std::memory_order_relaxed)) {
                                wait_begin = 0;
                            }
                        }
                        // The park bound holds with the hot wait too (a guest CPU store
                        // wakes nothing): its poll is capped there, the wait gets the rest.
                        const auto park_bound = gpu_park_bound;
                        auto park_timeout = park_bound;
                        if (GpuHotWaitOn()) [[unlikely]] {
                            const auto polled =
                                HotWait(waiters.WakeSignaled(), false,
                                        (std::min)(gpu_hot_wait_window, park_bound), stop_token);
                            park_timeout = (std::max)(
                                std::chrono::duration_cast<std::chrono::microseconds>(park_bound -
                                                                                      polled),
                                std::chrono::microseconds{0});
                        }
                        waiters.WaitForWake(park_timeout);
                        if (wait_begin != 0) [[unlikely]] {
                            Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::GpuPark, wait_begin);
                        }
                    }
                    continue;
                }
            } else {
                waiters.DisarmWake();
                Profile::Scope scope{Profile::Zone::Idle};
                const u64 stall_since = stall(2);
                SCOPE_EXIT {
                    stall_end(2, stall_since);
                };
                // EDEN_NX2_WAKE_STAMPS: begun before the last look and the hot wait (its poll is
                // part of the wait), kept when the queue is still empty.
                u64 wait_begin = 0;
                if (Nx2Perf::wake_stamps) [[unlikely]] {
                    wait_begin = Nx2Perf::HostWaitBegin(Nx2Perf::HostWait::GpuPop);
                    if (state.queue.WriteIndex().load(std::memory_order_acquire) !=
                        state.queue.ReadIndex()) {
                        wait_begin = 0;
                    }
                }
                if (GpuHotWaitOn()) [[unlikely]] {
                    HotWait(state.queue.WriteIndex(), state.queue.ReadIndex(), gpu_hot_wait_window,
                            stop_token);
                }
                state.queue.PopWait(next, stop_token);
                if (wait_begin != 0) [[unlikely]] {
                    Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::GpuPop, wait_begin);
                }
            }
            if (std::holds_alternative<std::monostate>(next.data)) {
                continue;
            }
            if (Nx2Perf::wake_stamps) [[unlikely]] {
                Nx2Perf::CountCpuTierPerPresent(
                    Core::g_nx2_present_count.load(std::memory_order_relaxed), tier_present,
                    Nx2Perf::Counter::GpuTier0);
            }
            if (next.block && std::holds_alternative<CpuReadCommand>(next.data)) {
                // EDEN_NX2_ACQ_FORWARD_HOLDOFF: a guest read its core waits on (synchronous GPU
                // mode blocks on every command; only reads count).
                Nx2Perf::acq_forward_reader_stamp.store(
                    Core::g_nx2_present_count.load(std::memory_order_relaxed) + 1,
                    std::memory_order_relaxed);
            }
            if (const auto* read = std::get_if<CpuReadCommand>(&next.data);
                read && read->diagnostic) {
                read->diagnostic->front_popped = ReadbackDependencyDiagnostics::Now();
                read->diagnostic->split = split.Active();
            }
            last_progress = std::chrono::steady_clock::now();
            Tl::Record(Tl::Ev::GpuCmdBegin, next.fence, next.data.index());
            if (split.Active()) {
                // Only command lists are parsed here; everything else runs on the back thread
                // in order, and so does the signal that the command ran.
                auto* const rasterizer_ptr = renderer.ReadRasterizer();
                if (auto* submit_list = std::get_if<SubmitListCommand>(&next.data)) {
                    Profile::Scope scope{Profile::Zone::Push};
                    // Held-back guest CPU writes first (see the single-thread path below).
                    split.Defer([gpu = &system.GPU()] { gpu->InvalidateGPUCache(); });
                    scheduler.Push(system.GPU(), submit_list->channel, std::move(submit_list->entries));
                } else if (std::holds_alternative<GPUTickCommand>(next.data)) {
                    split.Defer([gpu = &system.GPU()] { gpu->TickWork(); });
                } else if (auto* run = std::get_if<RunCommand>(&next.data)) {
                    if (run->page_table != nullptr) {
                        // Draw prep's front reads the page tables (command lists, QMDs,
                        // constant buffer pointers) as it parses: the change is made here, at
                        // its place in the stream, the GPU thread their only writer. Over
                        // pages the queued packets may still use (mapped or reserved), once
                        // the back ran them; the caches hear of it in order, on the back.
                        Nx2Perf::Add(Nx2Perf::Counter::PrepPageTableFront);
                        if (!run->page_table->IsRangeFree(run->page_addr, run->page_size)) {
                            Nx2Perf::Add(Nx2Perf::Counter::PrepPageTableDrains);
                            split.Drain();
                        }
                        const Tegra::MemoryManager::DeferCacheNotices defer;
                        run->func();
                    } else {
                        split.DeferFunction(std::move(run->func));
                    }
                } else if (const auto* read = std::get_if<CpuReadCommand>(&next.data)) {
                    split.Defer([this, rasterizer_ptr, command = *read,
                                 sequence = next.published_work_sequence] {
                        *command.result = GPUThread::ReadMemory(
                            *rasterizer_ptr, *this, state, command.addr, command.size, sequence,
                            command.diagnostic, command.defer_wait);
                        if (command.invalidate && command.result->wait_tick == 0) {
                            // EDEN_NX2_COH: as below, a read fault's unprotect
                            VideoCommon::Coh::t_read_fault = command.addr;
                            rasterizer_ptr->OnCacheInvalidation(command.addr, command.size);
                        }
                    });
                } else if (const auto* flush = std::get_if<FlushRegionCommand>(&next.data)) {
                    split.Defer([rasterizer_ptr, addr = flush->addr, size = flush->size] {
                        Nx2Perf::HostWaitClassScope wait_class{
                            Nx2Perf::HostWaitClass::OrderedRead}; // back_wait_ordered_read_*
                        rasterizer_ptr->FlushRegion(addr, size);
                    });
                } else if (const auto* invalidate = std::get_if<InvalidateRegionCommand>(&next.data)) {
                    split.Defer([rasterizer_ptr, addr = invalidate->addr, size = invalidate->size] {
                        rasterizer_ptr->OnCacheInvalidation(addr, size);
                    });
                } else {
                    ASSERT(false);
                }
                // The command ends where the back signals it: the timeline pairs this end with
                // the front's begin by fence (without it the GPU thread showed 0 % busy).
                split.Defer([state_ptr = &state, fence = next.fence, block = next.block,
                             kind = next.data.index()] {
                    SignalCommand(*state_ptr, fence, block);
                    Tl::Record(Tl::Ev::GpuCmdEnd, fence, kind);
                });
                split.Publish();
                continue;
            }
            if (auto* submit_list = std::get_if<SubmitListCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::Push};
                // Guest CPU writes to GPU-written memory are held back until the GPU thread
                // applies them, by default at the next fence. The guest made them before it
                // submitted this list, which may read them: apply them first. Pokemon Pokopia
                // keeps constants in pages its native storage bindings mark GPU-written, and some
                // frames drew stale ones (flickering shadows, stretched geometry).
                system.GPU().InvalidateGPUCache();
                scheduler.Push(system.GPU(), submit_list->channel, std::move(submit_list->entries));
            } else if (std::holds_alternative<GPUTickCommand>(next.data)) {
                Profile::Scope scope{Profile::Zone::Tick};
                system.GPU().TickWork();
            } else if (auto* run = std::get_if<RunCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::Run};
                run->func();
            } else if (const auto* read = std::get_if<CpuReadCommand>(&next.data)) {
                *read->result = GPUThread::ReadMemory(*renderer.ReadRasterizer(), *this, state,
                                                    read->addr, read->size,
                                                    next.published_work_sequence, read->diagnostic,
                                                    read->defer_wait);
                if (read->invalidate && read->result->wait_tick == 0) {
                    // EDEN_NX2_COH: a read fault's invalidation is an unprotect, not a write
                    // (OnCacheInvalidation takes the flag)
                    VideoCommon::Coh::t_read_fault = read->addr;
                    renderer.ReadRasterizer()->OnCacheInvalidation(read->addr, read->size);
                }
            } else if (const auto* flush = std::get_if<FlushRegionCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::FlushInvalidate};
                renderer.ReadRasterizer()->FlushRegion(flush->addr, flush->size);
            } else if (const auto* invalidate = std::get_if<InvalidateRegionCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::FlushInvalidate};
                renderer.ReadRasterizer()->OnCacheInvalidation(invalidate->addr, invalidate->size);
            } else {
                ASSERT(false);
            }
            SignalCommand(state, next.fence, next.block);
            Tl::Record(Tl::Ev::GpuCmdEnd, next.fence, next.data.index());
        }
        if (split.Active()) {
            split.Drain();
        }
        Nx2Perf::acq_forward_commands_queued = nullptr; // it reads this thread's queue
    };
    thread = std::jthread([this, run](std::stop_token stop_token) {
        try {
            run(stop_token);
        } catch (const std::exception& error) {
            // A host graphics fault (device lost, out of memory) ends the session, not the
            // process. Nothing runs commands any more: until the frontend stops the session,
            // their fences are signalled so that nobody waits for this thread for ever.
            if (!Common::HostFault::ReportText(error.what())) {
                throw;
            }
            CommandDataContainer next;
            while (!stop_token.stop_requested()) {
                state.queue.PopWait(next, stop_token);
                if (stop_token.stop_requested()) {
                    break;
                }
                SignalCommand(state, next.fence, next.block);
            }
        }
    });
}

void ThreadManager::SubmitList(s32 channel, Tegra::CommandList&& entries, bool is_async) {
    PushCommand(SubmitListCommand(channel, std::move(entries)), false, is_async);
}

void ThreadManager::FlushRegion(DAddr addr, u64 size, bool is_async) {
    if (!is_async) {
        // Always flush with synchronous GPU mode
        PushCommand(FlushRegionCommand(addr, size), false, is_async);
    }
}

void ThreadManager::TickGPU(bool is_async) {
    PushCommand(GPUTickCommand(), false, is_async);
}

VideoCore::RasterizerDownloadArea ThreadManager::ReadMemory(DAddr addr, u64 size, bool is_async,
                                                            bool invalidate) {
    ReadbackDiagnostics::Scope diagnostic{ReadbackDiagnostics::Event::OrderedRead, size};
    // hv_read_block_*: how long a guest CPU core's read held it.
    const bool timed = Nx2Perf::enabled &&
                       system.GetCurrentHostThreadID() < Core::Hardware::NUM_CPU_CORES;
    const u64 start = timed ? Nx2Profile::Now() : 0;
    SCOPE_EXIT {
        if (timed) {
            const u64 ns = Nx2Profile::Now() - start;
            if (ns > 2'000'000) {
                Nx2Perf::Add(Nx2Perf::Counter::HvReadBlockOver2ms);
            }
            Nx2Perf::RaiseMax(Nx2Perf::Counter::HvReadBlockMaxUs, ns / 1000);
        }
    };
    VideoCore::RasterizerDownloadArea result{};
    auto dependency = ReadbackDependencyDiagnostics::Begin();
    const bool reported = dependency.has_value();
    // qrw_ordered_*: a read fault's ordered read after a refusal for unsynced query results only
    // records its times as a sampled one does (not logged unless sampled).
    const bool query_refused = Nx2Perf::enabled && Nx2Perf::t_query_refused_read;
    if (query_refused && !dependency) {
        dependency.emplace();
    }
    if (reported) {
        dependency->core = system.GetCurrentHostThreadID();
        dependency->address = addr;
        dependency->size = size;
        dependency->requested_generation = ReadbackGeneration();
        dependency->docked_mode = static_cast<u32>(Settings::values.use_docked_mode.GetValue());
        dependency->gpu_accuracy = static_cast<u32>(Settings::values.gpu_accuracy.GetValue());
        dependency->runtime_gpu_accuracy = static_cast<u32>(Settings::values.current_gpu_accuracy);
        dependency->dma_accuracy = static_cast<u32>(Settings::values.dma_accuracy.GetValue());
        dependency->cpu_accuracy = static_cast<u32>(Settings::values.cpu_accuracy.GetValue());
    }
    PushCommand(CpuReadCommand{addr, size, &result, dependency ? &*dependency : nullptr,
                               invalidate, Nx2Perf::t_read_defer_wait},
                true, is_async);
    // One command per device alias (Memory::ReadInvalidateNCE): any deferral holds.
    Nx2Perf::t_read_wait_tick = (std::max)(Nx2Perf::t_read_wait_tick, result.wait_tick);
    if (reported || query_refused) {
        dependency->cpu_return = ReadbackDependencyDiagnostics::Now();
    }
    if (reported) {
        dependency->return_generation = ReadbackGeneration();
        ReadbackDependencyDiagnostics::Report(*dependency, result);
    }
    if (query_refused && dependency->flush_end != 0) {
        const auto& times = *dependency;
        Nx2Perf::Add(Nx2Perf::Counter::QrwOrdered);
        Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedPopNs, times.front_popped - times.before_lock);
        Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedBackNs, times.backend_start - times.front_popped);
        Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedFlushNs, times.flush_end - times.area_end);
        if (times.host_sync) {
            Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedHostSync);
        }
        const u64 ns = times.cpu_return - times.before_lock;
        if (times.pipeline_idle) {
            Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedIdle);
            Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedIdleNs, ns);
        } else {
            Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedBusy);
            Nx2Perf::Add(Nx2Perf::Counter::QrwOrderedBusyNs, ns);
        }
    }
    return result;
}

u64 ThreadManager::ReadbackGeneration() const {
    if (state.async_guest_writes.load(std::memory_order_acquire) != 0) {
        return 0;
    }
    const u64 generation = state.readback_generation.load(std::memory_order_acquire);
    if (state.async_guest_writes.load(std::memory_order_acquire) != 0) {
        return 0;
    }
    return generation;
}

void ThreadManager::InvalidateReadbackCache() {
    state.readback_generation.fetch_add(1, std::memory_order_acq_rel);
}

void ThreadManager::BeginAsyncGuestWrite() {
    state.async_guest_writes.fetch_add(1, std::memory_order_acq_rel);
    InvalidateReadbackCache();
}

void ThreadManager::EndAsyncGuestWrite() {
    InvalidateReadbackCache();
    state.async_guest_writes.fetch_sub(1, std::memory_order_acq_rel);
}

void ThreadManager::Run(std::function<void()>&& func, bool is_async) {
    PushCommand(RunCommand{std::move(func)}, false, is_async);
}

bool ThreadManager::TryRun(std::function<void()>&& func) {
    // Never waits for the write lock, queue space or the command. The only waits left are the
    // short leaf mutexes taken to notify (the queue's consumer cv_mutex, the semaphore waiters'
    // wake mutex): held only around a notify or a predicate check, accepted.
    std::unique_lock lk(state.write_lock, std::try_to_lock);
    if (!lk.owns_lock() || state.shutting_down) {
        return false;
    }
    // As PushCommand, but the sequence and the fence move only once the command is queued.
    const u64 sequence = state.published_work_sequence.load(std::memory_order_acquire) + 1;
    const u64 fence = state.last_fence + 1;
    CommandData command{RunCommand{std::move(func)}};
    const auto index = command.index();
    if (!state.queue.TryEmplace(std::move(command), fence, false, sequence)) {
        return false;
    }
    // The consumer may already run the callback before the sequence and the readback generation
    // move here: acceptable for what this carries (scheduler.Flush, no guest data); it must not
    // carry callbacks that read guest data or depend on the readback generation. The
    // timeline's push event may likewise land after the consumer's pop of it (ordering of the
    // diagnostic only).
    state.published_work_sequence.store(sequence, std::memory_order_release);
    InvalidateReadbackCache();
    state.last_fence = fence;
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::GpuQueuePush, fence, index, false);
    lk.unlock();
    Tegra::Nx2SemaphoreWaiters::Get().Wake();
    return true;
}

void ThreadManager::RunPageTableChange(Tegra::MemoryManager& memory, GPUVAddr addr, u64 size,
                                       std::function<void()>&& func, bool is_async) {
    PushCommand(RunCommand{std::move(func), &memory, addr, size}, false, is_async);
}

void ThreadManager::InvalidateRegion(DAddr addr, u64 size) {
    BeginAsyncGuestWrite();
    SCOPE_EXIT { EndAsyncGuestWrite(); };
    rasterizer->OnCacheInvalidation(addr, size);
}

void ThreadManager::FlushAndInvalidateRegion(DAddr addr, u64 size, bool is_async) {
    BeginAsyncGuestWrite();
    SCOPE_EXIT { EndAsyncGuestWrite(); };
    if (Settings::IsGPULevelHigh()) {
        if (!is_async) {
            PushCommand(FlushRegionCommand(addr, size), false, is_async);
        } else {
            auto& gpu = system.GPU();
            const u64 fence = gpu.RequestFlush(addr, size);
            TickGPU(is_async);
            gpu.WaitForSyncOperation(fence);
        }
    }
    rasterizer->OnCacheInvalidation(addr, size);
}

u64 ThreadManager::PushCommand(CommandData&& command_data, bool block, bool is_async) {
    if (!is_async) {
        // In synchronous GPU mode, block the caller until the command has executed
        block = true;
    }

    ReadbackDependencyDiagnostics::Record* read_diagnostic = nullptr;
    if (const auto* read = std::get_if<CpuReadCommand>(&command_data);
        read && read->diagnostic) {
        read_diagnostic = read->diagnostic;
        read_diagnostic->before_lock = ReadbackDependencyDiagnostics::Now();
    }
    std::unique_lock lk(state.write_lock);
    if (state.shutting_down) {
        return 0;
    }
    if (read_diagnostic) {
        // qrw_ordered_idle/busy: nothing queued ahead (every command signalled, on the split's
        // back, after its work) and nothing the front sent the back on its own left to run.
        read_diagnostic->pipeline_idle =
            state.signaled_fence.load(std::memory_order_acquire) == state.last_fence &&
            VideoCommon::GpuSplit::Get().BackDrained();
    }
    if (!std::holds_alternative<CpuReadCommand>(command_data)) {
        state.published_work_sequence.fetch_add(1, std::memory_order_acq_rel);
        InvalidateReadbackCache();
    }
    const u64 fence{++state.last_fence};
    namespace Tl = Common::FrameTimeline;
    Tl::Record(Tl::Ev::GpuQueuePush, fence, command_data.index(), block);
    // EDEN_NX2_WAKE_STAMPS: the push notifies the GPU thread; stamped once the command is
    // published (after a wait for queue space), just before that notify.
    state.queue.EmplaceWaitHooked(
        [] {
            if (Nx2Perf::wake_stamps) [[unlikely]] {
                Nx2Perf::HostWaitNotify(Nx2Perf::HostWait::GpuPop);
            }
        },
        std::move(command_data), fence, block,
        state.published_work_sequence.load(std::memory_order_acquire));

    lk.unlock();
    // A GPU thread waiting on suspended channels takes the command now (the new list may
    // release what they wait for).
    Tegra::Nx2SemaphoreWaiters::Get().Wake();
    if (block) {
        // EDEN_NX2_WAKE_STAMPS: the start before the look (this fence's notify stamp is per
        // fence, nothing to clear), kept when the command has not run yet.
        u64 wait_begin = 0;
        if (Nx2Perf::wake_stamps) [[unlikely]] {
            wait_begin = Nx2Perf::WakeStamp();
        }
        u64 signaled = state.signaled_fence.load(std::memory_order_acquire);
        if (signaled < fence) {
            Tl::Record(Tl::Ev::HostBlockBegin, static_cast<u64>(Tl::HostBlock::GpuThreadSync), fence);
        }
        const bool waited = signaled < fence;
        while (signaled < fence) {
            state.signaled_fence.wait(signaled, std::memory_order_acquire);
            signaled = state.signaled_fence.load(std::memory_order_acquire);
        }
        if (wait_begin != 0 && waited) [[unlikely]] {
            Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::PushSync, wait_begin,
                                 Nx2Perf::PushSyncNotifyStamp(fence));
        }
        if (waited) {
            Tl::Record(Tl::Ev::HostBlockEnd, static_cast<u64>(Tl::HostBlock::GpuThreadSync), fence);
        }
    }

    return fence;
}

void ThreadManager::NotifyShutdown() {
    // Before the join: emulation ends, a mapping waiting for GPU work stops waiting.
    Common::Nx2Direct::g_gpu_stopping.store(true, std::memory_order_release);
    if (thread.joinable()) {
        {
            std::scoped_lock lk{state.write_lock};
            state.shutting_down = true;
            InvalidateReadbackCache();
            thread.request_stop();
        }
        thread.join();
    }
    VideoCommon::GpuSplit::Get().Stop();
    VideoCommon::PrepSessionReset();
}

} // namespace VideoCommon::GPUThread
