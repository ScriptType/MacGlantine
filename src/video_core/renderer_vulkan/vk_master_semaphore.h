// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <queue>

#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

class MasterSemaphore {
    using Waitable = std::pair<u64, vk::Fence>;

public:
    explicit MasterSemaphore(const Device& device);
    ~MasterSemaphore();

    /// Returns the current logical tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return current_tick.load(std::memory_order_acquire);
    }

    /// Returns the last known GPU tick.
    [[nodiscard]] u64 KnownGpuTick() const noexcept {
        return gpu_tick.load(std::memory_order_acquire);
    }

    /// Returns true when a tick has been hit by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return KnownGpuTick() >= tick;
    }

    /// Advance to the logical tick and return the old one (wakes WaitSubmit's sleepers)
    [[nodiscard]] u64 NextTick() noexcept;

    /// A tick wait's sleep between its looks while its tick is not submitted: until the current
    /// tick is no longer `seen` or `timeout` passed. With a timeline semaphore an address wait on
    /// current_tick that NextTick wakes, else a plain sleep of `timeout`.
    /// Returns at once when the current tick moved past `seen` already.
    void WaitSubmit(u64 seen, std::chrono::nanoseconds timeout);

    /// The GPU progress generation (GpuGeneration then the waiter's looks, then WaitGpu): raised
    /// by every Refresh that raises the GPU tick and by WakeGpuWaiters.
    [[nodiscard]] u32 GpuGeneration() const noexcept {
        return gpu_generation.load(std::memory_order_seq_cst);
    }

    /// The same for a submitted tick's completion: until the GPU progress generation is no
    /// longer `seen` (taken before the caller's looks) or `timeout` passed: an address wait on
    /// the generation, which the pump thread's Refresh (and every Refresh that raises the GPU
    /// tick) and WakeGpuWaiters raise (without a timeline semaphore a plain sleep).
    void WaitGpu(u32 seen, std::chrono::nanoseconds timeout);
    void WaitGpu(u32 seen, std::chrono::steady_clock::time_point deadline);

    /// Raises the GPU progress generation, waking WaitGpu's sleepers (they look again): a
    /// releaser has new work that does not wait for a completion. Call after making it visible.
    void WakeGpuWaiters();

    /// An outstanding wait may abort. Never substitute this for a real tick comparison.
    [[nodiscard]] bool Cancelled() const noexcept {
        return cancelled.load(std::memory_order_acquire);
    }

    /// Close submissions, drain the last submitted tick for a bounded time, then wake
    /// waiters even on failure. Returns whether all submitted work finished: false too when
    /// a submit does not come back from the driver.
    [[nodiscard]] bool ReleaseWaiters() noexcept;

    /// Refresh the known GPU tick
    void Refresh();

    /// True only for actual GPU completion. False cancels the caller, not the resource.
    [[nodiscard]] bool Wait(u64 tick, std::stop_token stop = {});

    /// Waits for the GPU to reach `tick` on the timeline semaphore itself, not counted as a
    /// semaphore wait, until `deadline` (false). MME DMA reads of report values (diagnostics
    /// split the wait at the GPU's completion).
    /// `pumped` (the bounded guest read only, RasterizerVulkan::WaitReadTick): wait on the
    /// pump's progress generation to the exact deadline instead.
    bool WaitGpuTick(u64 tick, std::chrono::steady_clock::time_point deadline,
                     bool pumped = false);

    /// Submits the device graphics queue, updating the tick as necessary
    VkResult SubmitQueue(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                         VkSemaphore signal_semaphore, VkSemaphore wait_semaphore, u64 host_tick);

private:
    VkResult SubmitQueueTimeline(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                                 VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                 u64 host_tick);
    VkResult SubmitQueueFence(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                              VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                              u64 host_tick);

    void WaitThread(std::stop_token token);

    /// Follows the timeline's completions, blocked on the next tick: refreshes gpu_tick
    /// at each one (which wakes WaitGpu's sleepers); EDEN_NX2_WAKE_STAMPS: stamps them
    /// (Nx2Perf::complete_stamps).
    void PumpThread(std::stop_token token);

    vk::Fence GetFreeFence();

private:
    const Device& device;             ///< Device.
    vk::Semaphore semaphore;          ///< Timeline semaphore.
    std::atomic<u64> gpu_tick{0};     ///< Current known GPU tick.
    std::mutex release_mutex;         ///< A submit against ReleaseWaiters' cancel
    std::atomic<bool> released{};     ///< SubmitQueue is closed
    std::atomic<bool> cancelled{};    ///< Drain ended; abort waits for outstanding work
    u64 submitted_tick{};             ///< The last tick handed to the queue (release_mutex)
    std::atomic<u64> current_tick{1}; ///< Current logical tick.
    std::atomic<u32> submit_sleepers{}; ///< WaitSubmit address waiters (NextTick wakes them).
    std::atomic<u32> gpu_generation{};  ///< GpuGeneration (WaitGpu's address word).
    std::atomic<u32> gpu_sleepers{};    ///< WaitGpu address waiters (WakeGpuWaiters wakes them).
    std::mutex wait_mutex;
    std::mutex free_mutex;
    std::condition_variable_any wait_cv;
    std::queue<Waitable> wait_queue;  ///< Queue for the fences to be waited on by the wait thread.
    std::deque<vk::Fence> free_queue; ///< Holds available fences for submission.
    vk::Fence quarantined_fence;     ///< Failed wait: retain until teardown, never recycle.
    std::jthread debug_thread;        ///< Debug thread to workaround validation layer bugs.
    std::jthread timeline_thread;     ///< EDEN_NX2_FRAME_TIMELINE tick completion stamps.
    std::jthread wait_thread;         ///< Helper thread that waits for submitted fences.
    std::jthread pump_thread;         ///< PumpThread (last: joined before the rest goes).
};

} // namespace Vulkan
