// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <thread>

#include <ranges>
#ifdef __APPLE__
#include <mach/mach_time.h>
#include <os/clock.h>
#include <os/os_sync_wait_on_address.h>
#endif
#include "common/nx2_frame_timeline.h"
#include "common/nx2_host_fault.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_dma_way.h"
#include "video_core/nx2_last_done.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

constexpr u64 FENCE_RESERVE_SIZE = 8;

MasterSemaphore::MasterSemaphore(const Device& device_) : device(device_) {
    if (!device.HasTimelineSemaphore()) {
        static constexpr VkFenceCreateInfo fence_ci{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        free_queue.resize(FENCE_RESERVE_SIZE);
        std::ranges::generate(free_queue,
                              [&] { return device.GetLogical().CreateFence(fence_ci); });
        wait_thread = std::jthread([this](std::stop_token token) { WaitThread(token); });
        return;
    }

    static constexpr VkSemaphoreTypeCreateInfo semaphore_type_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = nullptr,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    static constexpr VkSemaphoreCreateInfo semaphore_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &semaphore_type_ci,
        .flags = 0,
    };
    semaphore = device.GetLogical().CreateSemaphore(semaphore_ci);

    if (Common::FrameTimeline::enabled) {
        // EDEN_NX2_FRAME_TIMELINE: stamp each tick's completion as the host GPU reaches it.
        timeline_thread = std::jthread([this](std::stop_token stop_token) {
            Common::SetCurrentThreadName("VkTickObserver");
            u64 next = 1;
            while (!stop_token.stop_requested()) {
                if (semaphore.Wait(next, 10'000'000)) {
                    const u64 reached = semaphore.GetCounter();
                    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::VkTickDone, reached,
                                                  next);
                    next = reached + 1;
                }
            }
        });
    }

    // The tick waits sleep in an address wait (WaitSubmit, WaitGpu) on the current tick
    // or the GPU progress generation, which this pump raises at each completion.
    pump_thread = std::jthread([this](std::stop_token token) { PumpThread(token); });

    if (!Settings::values.renderer_debug) {
        return;
    }
    // Validation layers have a bug where they fail to track resource usage when using timeline
    // semaphores and synchronizing with GetSemaphoreCounterValue. To workaround this issue, have
    // a separate thread waiting for each timeline semaphore value.
    debug_thread = std::jthread([this](std::stop_token stop_token) {
        u64 counter = 0;
        while (!stop_token.stop_requested()) {
            if (semaphore.Wait(counter, 10'000'000)) {
                ++counter;
            }
        }
    });
}

MasterSemaphore::~MasterSemaphore() = default;

namespace {
#ifdef __APPLE__
/// The mach absolute time of steady_clock `deadline` (both clocks read together, so a
/// preemption before the wait does not move it).
u64 MachDeadline(std::chrono::steady_clock::time_point deadline) {
    static const mach_timebase_info_data_t timebase = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    const auto now = std::chrono::steady_clock::now();
    const u64 mach_now = mach_absolute_time();
    const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now);
    const u64 ns = static_cast<u64>((std::max)(left.count(), std::chrono::nanoseconds::rep{1}));
    return mach_now + ns * timebase.denom / timebase.numer;
}
#endif
} // namespace

u64 MasterSemaphore::NextTick() noexcept {
    // The submission stamp first, so a waiter the wake below runs at once finds it (one recorder:
    // the tick is the current one; restamped should it not be).
    u64 stamped = 0;
    if (VideoCommon::Nx2Perf::enabled) {
        stamped = current_tick.load(std::memory_order_relaxed);
        VideoCommon::Nx2Perf::StampTick(VideoCommon::Nx2Perf::submit_stamps, stamped,
                                        VideoCommon::Nx2Perf::WakeStamp());
    }
    // seq_cst with the sleepers' load below, and WaitSubmit's increment before its look: either
    // the waiter sees the new tick, or this sees the waiter (no lost wake).
    const u64 tick = current_tick.fetch_add(1, std::memory_order_seq_cst);
#ifdef __APPLE__
    if (submit_sleepers.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_all(static_cast<void*>(&current_tick), sizeof(current_tick),
                                    OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
#endif
    if (VideoCommon::Nx2Perf::enabled && tick != stamped) {
        VideoCommon::Nx2Perf::StampTick(VideoCommon::Nx2Perf::submit_stamps, tick,
                                        VideoCommon::Nx2Perf::WakeStamp());
    }
    return tick;
}

void MasterSemaphore::WaitSubmit(u64 seen, std::chrono::nanoseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
#ifdef __APPLE__
    if (semaphore) {
        submit_sleepers.fetch_add(1, std::memory_order_seq_cst);
        if (current_tick.load(std::memory_order_seq_cst) == seen && !Cancelled()) {
            // Woken, timed out, the tick moved before the kernel's look, or EINTR: the caller
            // looks again either way.
            os_sync_wait_on_address_with_deadline(static_cast<void*>(&current_tick), seen,
                                                  sizeof(current_tick),
                                                  OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                  OS_CLOCK_MACH_ABSOLUTE_TIME,
                                                  MachDeadline(deadline));
        }
        submit_sleepers.fetch_sub(1, std::memory_order_relaxed);
        return;
    }
#endif
    (void)seen;
    std::this_thread::sleep_until(deadline);
}

void MasterSemaphore::WaitGpu(u32 seen, std::chrono::nanoseconds timeout) {
    WaitGpu(seen, std::chrono::steady_clock::now() + timeout);
}

void MasterSemaphore::WaitGpu(u32 seen, std::chrono::steady_clock::time_point deadline) {
#ifdef __APPLE__
    if (semaphore) {
        gpu_sleepers.fetch_add(1, std::memory_order_seq_cst);
        if (gpu_generation.load(std::memory_order_seq_cst) == seen && !Cancelled()) {
            os_sync_wait_on_address_with_deadline(static_cast<void*>(&gpu_generation), seen,
                                                  sizeof(gpu_generation),
                                                  OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                  OS_CLOCK_MACH_ABSOLUTE_TIME,
                                                  MachDeadline(deadline));
        }
        gpu_sleepers.fetch_sub(1, std::memory_order_relaxed);
        return;
    }
#endif
    (void)seen;
    std::this_thread::sleep_until(deadline);
}

void MasterSemaphore::PumpThread(std::stop_token token) {
    namespace Perf = VideoCommon::Nx2Perf;
    Common::SetCurrentThreadName("VkGpuPump");
    u64 observed = gpu_tick.load(std::memory_order_acquire);
    while (!token.stop_requested()) {
        // The next tick, submitted or not (a host wait may come before the signal's submit);
        // bounded so a stop request is seen.
        try {
            if (!semaphore.Wait(observed + 1, 10'000'000)) {
                continue;
            }
            const u64 reached = semaphore.GetCounter();
#ifdef NX2_COH_DIAG
            for (u64 tick = (std::max)(observed + 1, reached > 512 ? reached - 512 : u64{1}); tick <= reached; ++tick) VideoCommon::LastDone::completed.Stamp(tick);
#endif
            if (Perf::wake_stamps) {
                const u64 stamp = Perf::WakeStamp();
                const u64 first = (std::max)(observed + 1, reached > Perf::TickStampMask
                                                               ? reached - Perf::TickStampMask
                                                               : u64{1});
                for (u64 tick = first; tick <= reached; ++tick) {
                    Perf::StampTick(Perf::complete_stamps, tick, stamp);
                }
            }
            observed = (std::max)(observed, reached);
            Refresh(); // raises gpu_tick, wakes WaitGpu's sleepers
        } catch (const vk::Exception& exception) {
            // Device lost (reported by the submit and wait paths); the pumped waits refresh
            // themselves, so they only lose their wake-ups.
            LOG_ERROR(Render_Vulkan, "wake: completion pump stopped: {}", exception.what());
            return;
        }
    }
}

void MasterSemaphore::Refresh() {
    if (!semaphore) {
        // If we don't support timeline semaphores, there's nothing to refresh
        return;
    }

    u64 this_tick{};
    u64 counter{};
    do {
        this_tick = gpu_tick.load(std::memory_order_acquire);
        counter = semaphore.GetCounter();
        if (counter < this_tick) {
            return;
        }
    } while (!gpu_tick.compare_exchange_weak(this_tick, counter, std::memory_order_seq_cst,
                                             std::memory_order_relaxed));
    if (counter != this_tick) {
        WakeGpuWaiters();
    }
}

bool MasterSemaphore::ReleaseWaiters() noexcept {
    // A submit holds the mutex across the driver call, which may never return when the chip
    // stands still. Then there is nothing to drain: what that submit hands over is unknown.
    constexpr auto SubmitBound = std::chrono::milliseconds{250};
    released.store(true, std::memory_order_seq_cst);
    u64 last = 0;
    std::unique_lock lock{release_mutex, std::try_to_lock};
    for (const auto until = std::chrono::steady_clock::now() + SubmitBound;
         !lock.owns_lock() && std::chrono::steady_clock::now() < until;) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        void(lock.try_lock());
    }
    const bool closed = lock.owns_lock();
    if (closed) {
        last = submitted_tick;
        lock.unlock();
    }
    // Cancel is not completion: older submissions may still run on a healthy GPU (the fault
    // was an allocation that failed, say), and the tick-based reuse and frees all over the
    // renderer trust a reached tick. So the real completion of the last submission comes
    // first, bounded; nothing is submitted after it. (A chip that stands still has had its
    // time already.)
    constexpr auto ReleaseBound = std::chrono::seconds{2};
    constexpr u64 SliceNs = 50'000'000;
    bool finished = false;
    try {
        if (semaphore && closed && !Common::HostFault::Standstill()) {
            const auto deadline = std::chrono::steady_clock::now() + ReleaseBound;
            do {
                finished = last == 0 || semaphore.Wait(last, SliceNs);
            } while (!finished && std::chrono::steady_clock::now() < deadline);
        }
    } catch (...) {
        finished = false; // the device is lost
    }
    // The closed queue cannot signal anything above last. Never credit unsubmitted
    // work, even after a successful drain. On failure retain the last real sample.
    if (finished && last != 0) {
        gpu_tick.store(last, std::memory_order_seq_cst);
    }
    cancelled.store(true, std::memory_order_release);
    WakeGpuWaiters();
    gpu_generation.notify_all(); // fallback fence waiters use atomic::wait, not os_sync
    return finished;
}

void MasterSemaphore::WakeGpuWaiters() {
    // seq_cst with WaitGpu's increment before its look at the generation: either it sees the
    // raised generation, or this sees it (no lost wake).
    gpu_generation.fetch_add(1, std::memory_order_seq_cst);
#ifdef __APPLE__
    if (gpu_sleepers.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_all(static_cast<void*>(&gpu_generation), sizeof(gpu_generation),
                                    OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
#endif
}

bool MasterSemaphore::Wait(u64 tick, std::stop_token stop) try {
    if (IsFree(tick)) {
        return true;
    }
    if (!semaphore) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SemWaits);
        VideoCommon::Nx2Perf::ScopedUs nx2_wait{VideoCommon::Nx2Perf::Counter::SemWaitUs};
        VideoCommon::Nx2Perf::BackHostWaitScope back_wait{&VideoCommon::GpuSplit::IsBackThread};
        std::stop_callback wake{stop, [this] {
            WakeGpuWaiters();
            gpu_generation.notify_all();
        }};
        for (;;) {
            // Arm first. Both real fence completion and cancellation change this word.
            const u32 seen = GpuGeneration();
            if (IsFree(tick)) {
                return true;
            }
            if (Cancelled() || stop.stop_requested()) {
                return false;
            }
            gpu_generation.wait(seen, std::memory_order_acquire);
        }
    }

    if (Cancelled()) {
        return false;
    }
    Refresh();
    if (IsFree(tick)) {
        return true;
    }

    // If none of the above is hit, fallback to a regular wait
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SemWaits);
    VideoCommon::Nx2Perf::ScopedUs nx2_wait{VideoCommon::Nx2Perf::Counter::SemWaitUs};
    VideoCommon::Nx2Perf::BackHostWaitScope back_wait{&VideoCommon::GpuSplit::IsBackThread};
#ifdef NX2_COH_DIAG
    const VideoCommon::DmaWay::WaitTimer recorder_wait{VideoCommon::GpuSplit::IsBackThread() ? &VideoCommon::DmaWay::counts.waits : nullptr, &VideoCommon::DmaWay::counts.wait_us};
#endif
    namespace Tl = Common::FrameTimeline;
    Tl::Record(Tl::Ev::HostBlockBegin, static_cast<u64>(Tl::HostBlock::VkWait), tick);
    // A Vulkan wait cannot be woken by a host store. Recheck between bounded slices.
    constexpr u64 WaitSliceNs = 50'000'000;
    bool reached = false;
    while (!Cancelled() && !stop.stop_requested() &&
           !(reached = semaphore.Wait(tick, WaitSliceNs)) && !IsFree(tick)) {
    }
    Tl::Record(Tl::Ev::HostBlockEnd, static_cast<u64>(Tl::HostBlock::VkWait), tick);
    if (reached) {
        Refresh();
    }
    return IsFree(tick);
} catch (const vk::Exception& error) {
    if (!Common::HostFault::ReportText(error.what())) {
        Common::HostFault::Report(Common::HostFault::Kind::DriverError, error.what());
    }
    return false;
}

bool MasterSemaphore::WaitGpuTick(u64 tick, std::chrono::steady_clock::time_point deadline,
                                  bool pumped) try {
    if (IsFree(tick)) {
        return true;
    }
    if (Cancelled()) {
        return false;
    }
    if (!semaphore) {
        return Wait(tick); // only the fence thread can advance the real watermark
    }
    Refresh();
    if (IsFree(tick)) {
        return true;
    }
    VideoCommon::Nx2Perf::BackHostWaitScope back_wait{&VideoCommon::GpuSplit::IsBackThread};
    if (pumped && pump_thread.joinable()) {
        // The pump's Refresh at each completion raises the GPU progress generation; wait on it
        // to the exact deadline (KK rounds a timeline wait's timeout up to whole milliseconds),
        // in 1 ms slices.
        for (;;) {
            Refresh(); // the semaphore's own value decides, the pump only wakes
            const u32 seen = GpuGeneration();
            if (IsFree(tick)) {
                return true;
            }
            const auto now = std::chrono::steady_clock::now();
            if (Cancelled() || now >= deadline) {
                return false;
            }
            WaitGpu(seen, (std::min)(deadline, now + std::chrono::milliseconds{1}));
        }
    }
    while (!Cancelled()) {
        const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(
            deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) {
            break;
        }
        if (semaphore.Wait(tick, (std::min)(static_cast<u64>(left.count()), u64{50'000'000}))) {
            Refresh();
            return true;
        }
    }
    return IsFree(tick);
} catch (const vk::Exception& error) {
    if (!Common::HostFault::ReportText(error.what())) {
        Common::HostFault::Report(Common::HostFault::Kind::DriverError, error.what());
    }
    return false;
}

VkResult MasterSemaphore::SubmitQueue(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                                      VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                      u64 host_tick) {
    // (Against ReleaseWaiters: after a host graphics fault nothing more goes to the queue, so
    // what it waits for is all there is. The command buffers stay unsubmitted.)
    std::scoped_lock lock{release_mutex};
    if (released.load(std::memory_order_seq_cst)) {
        return VK_SUCCESS;
    }
    submitted_tick = host_tick;
#ifdef NX2_COH_DIAG
    VideoCommon::LastDone::submitted.Stamp(host_tick);
#endif
    if (semaphore) {
        return SubmitQueueTimeline(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore,
                                   host_tick);
    } else {
        return SubmitQueueFence(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, host_tick);
    }
}

static constexpr VkPipelineStageFlags wait_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

VkResult MasterSemaphore::SubmitQueueTimeline(vk::CommandBuffer& cmdbuf,
                                              vk::CommandBuffer& upload_cmdbuf,
                                              VkSemaphore signal_semaphore,
                                              VkSemaphore wait_semaphore, u64 host_tick) {
    const VkSemaphore timeline_semaphore = *semaphore;
    // A null upload command buffer: no upload used it (Scheduler::EnsureUploadCmdbuf), left out.
    const u32 first_cmdbuf = *upload_cmdbuf == VK_NULL_HANDLE ? 1 : 0;

    if (device.HasSynchronization2()) {
        const std::array<VkCommandBufferSubmitInfo, 2> cmdbuffer_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *upload_cmdbuf,
                .deviceMask = 0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *cmdbuf,
                .deviceMask = 0,
            },
        }};

        std::array<VkSemaphoreSubmitInfo, 2> signal_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = timeline_semaphore,
                .value = host_tick,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .deviceIndex = 0,
            },
            {},
        }};
        u32 num_signal_semaphores = 1;
        if (signal_semaphore) {
            signal_infos[1] = VkSemaphoreSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = signal_semaphore,
                .value = 0,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .deviceIndex = 0,
            };
            num_signal_semaphores = 2;
        }

        const VkSemaphoreSubmitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = wait_semaphore,
            .value = 0,
            .stageMask = static_cast<VkPipelineStageFlags2>(wait_stage_mask),
            .deviceIndex = 0,
        };
        const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;

        const VkSubmitInfo2 submit_info2{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = num_wait_semaphores,
            .pWaitSemaphoreInfos = num_wait_semaphores ? &wait_info : nullptr,
            .commandBufferInfoCount = static_cast<u32>(cmdbuffer_infos.size()) - first_cmdbuf,
            .pCommandBufferInfos = cmdbuffer_infos.data() + first_cmdbuf,
            .signalSemaphoreInfoCount = num_signal_semaphores,
            .pSignalSemaphoreInfos = signal_infos.data(),
        };
        return device.GetGraphicsQueue().Submit2(submit_info2);
    }

    const u32 num_signal_semaphores = signal_semaphore ? 2 : 1;
    const std::array signal_values{host_tick, u64(0)};
    const std::array signal_semaphores{timeline_semaphore, signal_semaphore};

    const std::array cmdbuffers{*upload_cmdbuf, *cmdbuf};

    const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;
    // Pointers must be null when the count is zero (best-practices)
    const VkSemaphore* p_wait_sems =
        (num_wait_semaphores > 0) ? &wait_semaphore : nullptr;
    const VkPipelineStageFlags* p_wait_masks =
        (num_wait_semaphores > 0) ? &wait_stage_mask : nullptr;
    const VkSemaphore* p_signal_sems =
        (num_signal_semaphores > 0) ? signal_semaphores.data() : nullptr;
    const u64 wait_zero = 0; // dummy for binary wait
    const VkTimelineSemaphoreSubmitInfo timeline_si{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreValueCount = num_wait_semaphores,
        .pWaitSemaphoreValues    = num_wait_semaphores ? &wait_zero : nullptr,
        .signalSemaphoreValueCount = num_signal_semaphores,
        .pSignalSemaphoreValues = signal_values.data(),
    };
    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &timeline_si,
        .waitSemaphoreCount = num_wait_semaphores,
        .pWaitSemaphores = p_wait_sems,
        .pWaitDstStageMask = p_wait_masks,
        .commandBufferCount = static_cast<u32>(cmdbuffers.size()) - first_cmdbuf,
        .pCommandBuffers = cmdbuffers.data() + first_cmdbuf,
        .signalSemaphoreCount = num_signal_semaphores,
        .pSignalSemaphores = p_signal_sems,
    };

    return device.GetGraphicsQueue().Submit(submit_info);
}

VkResult MasterSemaphore::SubmitQueueFence(vk::CommandBuffer& cmdbuf,
                                           vk::CommandBuffer& upload_cmdbuf,
                                           VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                           u64 host_tick) {
    // A null upload command buffer: no upload used it (Scheduler::EnsureUploadCmdbuf), left out.
    const u32 first_cmdbuf = *upload_cmdbuf == VK_NULL_HANDLE ? 1 : 0;
    if (device.HasSynchronization2()) {
        const std::array<VkCommandBufferSubmitInfo, 2> cmdbuffer_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *upload_cmdbuf,
                .deviceMask = 0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *cmdbuf,
                .deviceMask = 0,
            },
        }};

        const u32 num_signal_semaphores = signal_semaphore ? 1 : 0;
        const VkSemaphoreSubmitInfo signal_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = signal_semaphore,
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .deviceIndex = 0,
        };

        const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;
        const VkSemaphoreSubmitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = wait_semaphore,
            .value = 0,
            .stageMask = static_cast<VkPipelineStageFlags2>(wait_stage_mask),
            .deviceIndex = 0,
        };

        const VkSubmitInfo2 submit_info2{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = num_wait_semaphores,
            .pWaitSemaphoreInfos = num_wait_semaphores ? &wait_info : nullptr,
            .commandBufferInfoCount = static_cast<u32>(cmdbuffer_infos.size()) - first_cmdbuf,
            .pCommandBufferInfos = cmdbuffer_infos.data() + first_cmdbuf,
            .signalSemaphoreInfoCount = num_signal_semaphores,
            .pSignalSemaphoreInfos = num_signal_semaphores ? &signal_info : nullptr,
        };

        auto fence = GetFreeFence();
        auto result = device.GetGraphicsQueue().Submit2(submit_info2, *fence);

        if (result == VK_SUCCESS) {
            std::scoped_lock lock{wait_mutex};
            wait_queue.emplace(host_tick, std::move(fence));
            wait_cv.notify_one();
        }

        return result;
    }

    const u32 num_signal_semaphores = signal_semaphore ? 1 : 0;
    const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;

    const VkSemaphore* p_wait_sems =
            (num_wait_semaphores > 0) ? &wait_semaphore : nullptr;
    const VkPipelineStageFlags* p_wait_masks =
        (num_wait_semaphores > 0) ? &wait_stage_mask : nullptr;
    const VkSemaphore* p_signal_sems =
        (num_signal_semaphores > 0) ? &signal_semaphore : nullptr;
    const std::array cmdbuffers{*upload_cmdbuf, *cmdbuf};

    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = num_wait_semaphores,
        .pWaitSemaphores = p_wait_sems,
        .pWaitDstStageMask = p_wait_masks,
        .commandBufferCount = static_cast<u32>(cmdbuffers.size()) - first_cmdbuf,
        .pCommandBuffers = cmdbuffers.data() + first_cmdbuf,
        .signalSemaphoreCount = num_signal_semaphores,
        .pSignalSemaphores = p_signal_sems,
    };

    auto fence = GetFreeFence();
    auto result = device.GetGraphicsQueue().Submit(submit_info, *fence);

    if (result == VK_SUCCESS) {
        std::scoped_lock lock{wait_mutex};
        wait_queue.emplace(host_tick, std::move(fence));
        wait_cv.notify_one();
    }

    return result;
}

void MasterSemaphore::WaitThread(std::stop_token token) {
    while (!token.stop_requested()) {
        u64 host_tick;
        vk::Fence fence;
        {
            std::unique_lock lock{wait_mutex};
            wait_cv.wait(lock, token, [this] { return !wait_queue.empty(); });
            if (token.stop_requested()) {
                return;
            }
            std::tie(host_tick, fence) = std::move(wait_queue.front());
            wait_queue.pop();
        }

        VkResult result;
        do {
            result = fence.Wait(50'000'000);
        } while (result == VK_TIMEOUT && !Cancelled() && !token.stop_requested());
        if (result != VK_SUCCESS) {
            // The fence can still be in use. Do not reset it or publish its tick.
            quarantined_fence = std::move(fence);
            if (result != VK_TIMEOUT) {
                Common::HostFault::Report(result == VK_ERROR_DEVICE_LOST
                                              ? Common::HostFault::Kind::DeviceLost
                                              : Common::HostFault::Kind::DriverError,
                                          "Vulkan fence wait failed");
            }
            return;
        }
        try {
            fence.Reset();
        } catch (const vk::Exception& error) {
            if (!Common::HostFault::ReportText(error.what())) {
                Common::HostFault::Report(Common::HostFault::Kind::DriverError, error.what());
            }
            return;
        }

        {
            std::scoped_lock lock{free_mutex};
            free_queue.push_front(std::move(fence));
            gpu_tick.store(host_tick, std::memory_order_release);
        }
        WakeGpuWaiters();
        gpu_generation.notify_all();
    }
}

vk::Fence MasterSemaphore::GetFreeFence() {
    std::scoped_lock lock{free_mutex};
    if (free_queue.empty()) {
        static constexpr VkFenceCreateInfo fence_ci{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        return device.GetLogical().CreateFence(fence_ci);
    }

    auto fence = std::move(free_queue.back());
    free_queue.pop_back();
    return fence;
}

} // namespace Vulkan
