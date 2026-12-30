// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>

#include "video_core/fence_manager.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"

namespace Core {
class System;
}

namespace VideoCore {
class RasterizerInterface;
}

namespace Vulkan {

class Device;
class Scheduler;

class InnerFence : public VideoCommon::FenceBase {
public:
    explicit InnerFence(Scheduler& scheduler_, bool is_stubbed_);
    ~InnerFence();

    void Queue(VideoCore::RasterizerInterface& rasterizer);

    bool IsSignaled() const;

    bool Wait();
    bool Ride(std::stop_token stop, bool save);
    void NoteReleased();

    /// The host GPU tick it waits for (0: stubbed). Set by Queue.
    u64 WaitTick() const noexcept {
        return wait_tick;
    }

private:
    Scheduler& scheduler;
    u64 wait_tick = 0;
    std::stop_token ride_stop;
    std::chrono::steady_clock::time_point queued_at{};
};
using Fence = std::shared_ptr<InnerFence>;

struct FenceManagerParams {
    using FenceType = Fence;
    using BufferCacheType = BufferCache;
    using TextureCacheType = TextureCache;
    using QueryCacheType = QueryCache;

    static constexpr bool HAS_ASYNC_CHECK = true;
};

using GenericFenceManager = VideoCommon::FenceManager<FenceManagerParams>;

// MME DMA reads of report values wait for the fences that write them (QueryCacheBase::
// FindPendingReportWrites): the generic fence manager counts fences only for a query cache that
// takes the counts.
static_assert(requires(QueryCache& cache) {
    cache.FencesCommitted();
    cache.NoteFenceCommitted();
    cache.NoteFenceQueued(u64{});
    cache.NoteFenceReleased();
});

class FenceManager final : public GenericFenceManager {
public:
    explicit FenceManager(VideoCore::RasterizerInterface& rasterizer, Tegra::GPU& gpu,
                          TextureCache& texture_cache, BufferCache& buffer_cache,
                          QueryCache& query_cache, const Device& device, Scheduler& scheduler);
    ~FenceManager() override;

    using GenericFenceManager::StopFenceThread; ///< StopFencing: before the GPU object goes

protected:
    Fence CreateFence(bool is_stubbed) override;
    void QueueFence(Fence& fence) override;
    bool IsFenceSignaled(Fence& fence) const override;
    bool WaitFence(Fence& fence) override;

private:
    Scheduler& scheduler;
};

} // namespace Vulkan
