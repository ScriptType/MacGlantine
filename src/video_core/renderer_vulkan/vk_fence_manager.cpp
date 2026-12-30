// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <memory>

#include "common/nx2_frame_timeline.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_fence_manager.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

InnerFence::InnerFence(Scheduler& scheduler_, bool is_stubbed_)
    : FenceBase{is_stubbed_}, scheduler{scheduler_} {}

InnerFence::~InnerFence() = default;

bool InnerFence::Ride(std::stop_token stop, bool save) {
    if (!scheduler.CanRide(save)) return false;
    ride_stop = std::move(stop);
    return true;
}

void InnerFence::NoteReleased() {
    if (queued_at != std::chrono::steady_clock::time_point{}) scheduler.FenceReleased(queued_at);
}

void InnerFence::Queue(VideoCore::RasterizerInterface& rasterizer) {
    if (scheduler.MeasuringRide()) queued_at = std::chrono::steady_clock::now();
    if (is_stubbed) {
        return;
    }
    // Get the current tick so we can wait for it
    wait_tick = scheduler.CurrentTick();
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::FenceQueued, wait_tick);
    if (scheduler.MeasuringRide()) scheduler.FenceQueued(queued_at);
    if (ride_stop.stop_possible()) {
        scheduler.EndFenceEpoch();
        return;
    }
    rasterizer.FlushCommands();
    if (scheduler.CurrentTick() == wait_tick) {
        scheduler.Flush();
    }
}

bool InnerFence::IsSignaled() const {
    if (is_stubbed) {
        return true;
    }
    return scheduler.IsFree(wait_tick);
}

bool InnerFence::Wait() {
    if (is_stubbed) {
        return true;
    }
    // The recorder may still be adding work to this tick. Neither submit from
    // the fencing thread nor turn the present thread's 20 ms limit into a stop.
    if (ride_stop.stop_possible()) return scheduler.GetMasterSemaphore().Wait(wait_tick, ride_stop);
    return scheduler.Wait(wait_tick);
}

FenceManager::FenceManager(VideoCore::RasterizerInterface& rasterizer_, Tegra::GPU& gpu_,
                           TextureCache& texture_cache_, BufferCache& buffer_cache_,
                           QueryCache& query_cache_, const Device& device_, Scheduler& scheduler_)
    : GenericFenceManager{rasterizer_, gpu_, texture_cache_, buffer_cache_, query_cache_},
      scheduler{scheduler_} {}

FenceManager::~FenceManager() {
    // First: the fencing thread calls IsFenceSignaled and WaitFence until it is joined.
    StopFenceThread();
}

Fence FenceManager::CreateFence(bool is_stubbed) {
    return std::make_shared<InnerFence>(scheduler, is_stubbed);
}

void FenceManager::QueueFence(Fence& fence) {
    fence->Queue(rasterizer);
    // Right after the fence was counted (SignalFence, under its guard): its tick, for the waits
    // of MME DMA reads and their diagnostics.
    query_cache.NoteFenceQueued(fence->WaitTick());
}

bool FenceManager::IsFenceSignaled(Fence& fence) const {
    return fence->IsSignaled();
}

bool FenceManager::WaitFence(Fence& fence) {
    return fence->Wait();
}

} // namespace Vulkan
