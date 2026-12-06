// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <atomic>
#include <mutex>
#include <optional>
#include <thread>
#include <variant>

#include "common/bounded_threadsafe_queue.h"
#include "common/polyfill_thread.h"
#include "video_core/dma_pusher.h"
#include "video_core/framebuffer_config.h"
#include "video_core/rasterizer_download_area.h"
#include "video_core/readback_dependency_diagnostics.h"

namespace Tegra {
struct FramebufferConfig;
class MemoryManager;
namespace Control {
class Scheduler;
}
} // namespace Tegra

namespace Core {
namespace Frontend {
class GraphicsContext;
}
class System;
} // namespace Core

namespace VideoCore {
class RasterizerInterface;
class RendererBase;
} // namespace VideoCore

namespace VideoCommon::GPUThread {

/// Command to signal to the GPU thread that a command list is ready for processing
struct SubmitListCommand final {
    explicit SubmitListCommand(s32 channel_, Tegra::CommandList&& entries_)
        : channel{channel_}, entries{std::move(entries_)} {}

    s32 channel;
    Tegra::CommandList entries;
};

/// Command to signal to the GPU thread to flush a region
struct FlushRegionCommand final {
    explicit constexpr FlushRegionCommand(DAddr addr_, u64 size_) : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to signal to the GPU thread to invalidate a region
struct InvalidateRegionCommand final {
    explicit constexpr InvalidateRegionCommand(DAddr addr_, u64 size_) : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to signal to the GPU thread to flush and invalidate a region
struct FlushAndInvalidateRegionCommand final {
    explicit constexpr FlushAndInvalidateRegionCommand(DAddr addr_, u64 size_)
        : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to make the gpu look into pending requests
struct GPUTickCommand final {};

struct CpuReadCommand final {
    DAddr addr;
    u64 size;
    VideoCore::RasterizerDownloadArea* result;
    ReadbackDependencyDiagnostics::Record* diagnostic{};
    /// Also invalidates [addr, addr + size) in the same command, after the flush (a read fault
    /// of a page the GPU caches protect: no GPU work can land in between).
    bool invalidate{};
    /// Read buffer wait: if the buffer download would wait for the host GPU, do nothing
    /// and hand the tick back (RasterizerDownloadArea::wait_tick): the reader waits for it.
    bool defer_wait{};
};

/// Command to run a function on the GPU thread after the commands queued before it
struct RunCommand final {
    std::function<void()> func;
    /// A change to these page tables over [page_addr, page_addr + page_size) (null: none).
    Tegra::MemoryManager* page_table{};
    GPUVAddr page_addr{};
    u64 page_size{};
};

using CommandData =
    std::variant<std::monostate, SubmitListCommand, FlushRegionCommand, InvalidateRegionCommand,
                 FlushAndInvalidateRegionCommand, GPUTickCommand, RunCommand, CpuReadCommand>;

struct CommandDataContainer {
    CommandDataContainer() = default;

    explicit CommandDataContainer(CommandData&& data_, u64 next_fence_, bool block_,
                                  u64 published_work_sequence_)
        : data{std::move(data_)}, fence{next_fence_}, block(block_),
          published_work_sequence{published_work_sequence_} {
        if (const auto* read = std::get_if<CpuReadCommand>(&data); read && read->diagnostic) {
            read->diagnostic->fence = fence;
            read->diagnostic->published_sequence = published_work_sequence;
            read->diagnostic->enqueued = ReadbackDependencyDiagnostics::Now();
        }
    }

    CommandData data;
    u64 fence{};
    bool block{};
    u64 published_work_sequence{};
};

/// Struct used to synchronize the GPU thread
struct SynchState final {
    using CommandQueue = Common::SPSCQueue<CommandDataContainer>;
    std::mutex write_lock;
    CommandQueue queue;
    u64 last_fence{};
    std::atomic<u64> signaled_fence{};
    std::atomic<u64> readback_generation{1};
    std::atomic<u64> published_work_sequence{};
    std::atomic<u64> async_guest_writes{};
    bool shutting_down{};
};

/// Class used to manage the GPU thread
class ThreadManager final {
public:
    explicit ThreadManager(Core::System& system_);
    ~ThreadManager();

    /// Creates and starts the GPU thread.
    void StartThread(VideoCore::RendererBase& renderer, Core::Frontend::GraphicsContext& context,
                     Tegra::Control::Scheduler& scheduler);

    /// Push GPU command entries to be processed
    void SubmitList(s32 channel, Tegra::CommandList&& entries, bool is_async);

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    void FlushRegion(DAddr addr, u64 size, bool is_async);

    /// Notify rasterizer that any caches of the specified region should be invalidated
    void InvalidateRegion(DAddr addr, u64 size);

    /// Notify rasterizer that any caches of the specified region should be flushed and invalidated
    void FlushAndInvalidateRegion(DAddr addr, u64 size, bool is_async);

    void TickGPU(bool is_async);

    VideoCore::RasterizerDownloadArea ReadMemory(DAddr addr, u64 size, bool is_async,
                                                 bool invalidate = false);

    u64 ReadbackGeneration() const;
    void InvalidateReadbackCache();
    void BeginAsyncGuestWrite();
    void EndAsyncGuestWrite();

    bool IsCurrentThread() const {
        return thread.get_id() == std::this_thread::get_id();
    }

    /// Runs func on the GPU thread once the commands queued before it have been processed.
    void Run(std::function<void()>&& func, bool is_async);
    /// Run that never blocks (not on the queue's lock, its space, nor the command, also in
    /// synchronous GPU mode): false when it could not be queued now. Not for callbacks that read
    /// guest data or depend on the readback generation (the consumer may run it before the
    /// sequence and the generation move).
    bool TryRun(std::function<void()>&& func);
    /// Run for a change to `memory`'s page tables over [addr, addr + size) that func makes.
    void RunPageTableChange(Tegra::MemoryManager& memory, GPUVAddr addr, u64 size,
                            std::function<void()>&& func, bool is_async);

    void NotifyShutdown();

private:
    /// Pushes a command to be executed by the GPU thread
    u64 PushCommand(CommandData&& command_data, bool block, bool is_async);

    Core::System& system;
    VideoCore::RasterizerInterface* rasterizer = nullptr;
    SynchState state;
    std::jthread thread;
};

} // namespace VideoCommon::GPUThread
