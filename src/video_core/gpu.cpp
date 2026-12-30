// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <string_view>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <list>
#include <memory>
#include <utility>

#include "common/nx2_early_done.h"
#include "common/nx2_host_fault.h"
#include "common/assert.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/service/nvdrv/nvdata.h"
#include "core/perf_stats.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh.h"
#include "video_core/cdma_pusher.h"
#include "video_core/control/channel_state.h"
#include "video_core/control/scheduler.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/gpu_thread.h"
#include "video_core/gpu_timestamp.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_notify.h"

namespace Tegra {

struct GPU::Impl {
    explicit Impl(Core::System& system_, bool is_async_, bool use_nvdec_)
        : system{system_}
        , gpu_thread{system_}
        , use_nvdec{use_nvdec_}
        , shader_notify()
        , is_async{is_async_}
    {}

    ~Impl() {
        if (UpCensus::on) {
            UpCensus::Dump("stop");
        }
    }

    std::shared_ptr<Control::ChannelState> CreateChannel(s32 channel_id) {
        auto channel_state = std::make_shared<Tegra::Control::ChannelState>(channel_id);
        channels.emplace(channel_id, channel_state);
        scheduler.DeclareChannel(channel_state);
        return channel_state;
    }

    void BindChannel(s32 channel_id) {
        if (bound_channel != channel_id) {
            auto it = channels.find(channel_id);
            ASSERT(it != channels.end());
            bound_channel = channel_id;
            current_channel = it->second.get();
            renderer->ReadRasterizer()->BindChannel(*current_channel);
        }
    }

    std::shared_ptr<Control::ChannelState> AllocateChannel() {
        return CreateChannel(new_channel_id++);
    }

    void InitChannel(Control::ChannelState& to_init, u64 program_id) {
        to_init.Init(system, program_id);
        to_init.BindRasterizer(renderer->ReadRasterizer());
        renderer->ReadRasterizer()->InitializeChannel(to_init);
    }

    void InitAddressSpace(Tegra::MemoryManager& memory_manager) {
        memory_manager.BindRasterizer(renderer->ReadRasterizer());
    }

    void ReleaseChannel(Control::ChannelState& to_release) {
        UNIMPLEMENTED();
    }

    /// Binds a renderer to the GPU.
    void BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer_) {
        renderer = std::move(renderer_);
        system.Host1x().memory_manager.BindInterface(renderer->ReadRasterizer());
        system.Host1x().gmmu_manager.BindRasterizer(renderer->ReadRasterizer());
    }

    /// Flush all current written commands into the host GPU for execution.
    void FlushCommands() {
        renderer->ReadRasterizer()->FlushCommands();
    }

    /// Synchronizes CPU writes with Host GPU memory.
    void InvalidateGPUCache() {
        gpu_thread.BeginAsyncGuestWrite();
        SCOPE_EXIT { gpu_thread.EndAsyncGuestWrite(); };
        std::function<void(PAddr, size_t)> callback_writes([this](PAddr address, size_t size) {
            renderer->ReadRasterizer()->OnCachedWrite(address, size);
        });
        system.GatherGPUDirtyMemory(callback_writes);
    }

    /// Signal the ending of command list.
    void OnCommandListEnd() {
        renderer->ReadRasterizer()->ReleaseFences(false);
        Settings::UpdateGPUAccuracy();
    }

    /// Request a host GPU memory flush from the CPU.
    template <typename Func>
    [[nodiscard]] u64 RequestSyncOperation(Func&& action) {
        std::unique_lock lck{sync_request_mutex};
        gpu_thread.InvalidateReadbackCache();
        const u64 fence = ++last_sync_fence;
        sync_requests.emplace_back(std::forward<Func>(action));
        return fence;
    }

    /// Obtains current flush request fence id.
    [[nodiscard]] u64 CurrentSyncRequestFence() const {
        return current_sync_fence.load(std::memory_order_relaxed);
    }

    void WaitForSyncOperation(const u64 fence) {
        std::unique_lock lck{sync_request_mutex};
        sync_request_cv.wait(lck, [this, fence] {
            return shutting_down.load(std::memory_order_relaxed) ||
                   CurrentSyncRequestFence() >= fence;
        });
    }

    void WaitForIdle() {
        const u64 fence = RequestSyncOperation([] {});
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(fence);
    }

    /// Tick pending requests within the GPU.
    void TickWork() {
        std::unique_lock lck{sync_request_mutex};
        while (!sync_requests.empty()) {
            auto request = std::move(sync_requests.front());
            sync_requests.pop_front();
            sync_request_mutex.unlock();
            request();
            current_sync_fence.fetch_add(1, std::memory_order_release);
            sync_request_mutex.lock();
            sync_request_cv.notify_all();
        }
    }

    [[nodiscard]] u64 GetTicks() const {
        UpCensus::Add(UpCensus::C::TsReads);
        const bool ns =
            ts_ns.load(std::memory_order_relaxed) && g_nx2_ampere.load(std::memory_order_relaxed);
        return ReadGpuTimestamp(system.CoreTiming(), ns, gpu_clock);
    }

    /// GetGpuTime: under GPU clock Auto, a Switch 2 title that reads the GPU clock gets report
    /// timestamps on that clock (exact ns) for the rest of the session.
    void NoteGpuClockRead() {
        if (!auto_clock || !g_nx2_ampere.load(std::memory_order_relaxed)) {
            return;
        }
        if (!ts_ns.exchange(true, std::memory_order_relaxed)) {
            LOG_INFO(HW_GPU, "GPU report timestamps: ns from here (the title read the GPU clock)");
        }
    }

    void RendererFrameEndNotify() {
        UpCensus::OnPresent();
        Engines::Blitter::SoftwareBlitEngine::TickFrame();
        system.GetPerfStats().EndGameFrame();
    }

    /// Performs any additional setup necessary in order to begin GPU emulation.
    /// This can be used to launch any necessary threads and register any necessary
    /// core timing events.
    void Start() {
        Settings::UpdateGPUAccuracy();
        // The GPU clock setting is latched for the session (it applies at the next game start).
        // Under Auto the timestamp unit switches once, from ticks to ns, at the title's first
        // GetGpuTime (NoteGpuClockRead); otherwise it never changes mid-game.
        // Auto runs as Boost until a Switch 2 title reads the GPU clock (NoteGpuClockRead).
        const Settings::GpuClock setting = Settings::values.gpu_clock.GetValue();
        auto_clock = setting == Settings::GpuClock::Auto;
        gpu_clock = auto_clock ? Settings::GpuClock::Boost : setting;
        ts_ns.store(gpu_clock == Settings::GpuClock::Normal, std::memory_order_relaxed);
        LOG_INFO(HW_GPU, "GPU report timestamps: {} (GPU clock {})",
                 gpu_clock == Settings::GpuClock::Normal ? "ns on Switch 2 titles, ticks on Switch 1"
                                                         : "ticks",
                 Settings::CanonicalizeEnum(setting));
        gpu_thread.StartThread(*renderer, renderer->Context(), scheduler);
    }

    void NotifyShutdown() {
        gpu_thread.NotifyShutdown();
        std::unique_lock lk{sync_request_mutex};
        shutting_down.store(true, std::memory_order::relaxed);
        sync_request_cv.notify_all();
    }

    /// Obtain the CPU Context
    void ObtainContext() {
        if (!cpu_context) {
            cpu_context = renderer->GetRenderWindow().CreateSharedContext();
        }
        cpu_context->MakeCurrent();
    }

    /// Release the CPU Context
    void ReleaseContext() {
        cpu_context->DoneCurrent();
    }

    /// Push GPU command entries to be processed
    void PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
#ifdef NX2_COH_DIAG
        if (const u64 p = VideoCommon::BookDoor::TracePicture()) {
            u64 words = entries.prefetch_command_list.size();
            for (const auto& entry : entries.command_lists) words += entry.size.Value();
            LOG_INFO(HW_GPU, "draw_cause push p={} channel={} entries={} words={}", p, channel,
                     entries.command_lists.size(), words);
        }
#endif
        entries.lookahead_submit_ns = ComputeLookaheadNowNs();
        gpu_thread.SubmitList(channel, std::move(entries), is_async);
    }

    void RunInOrder(std::function<void()>&& func) {
        gpu_thread.Run(std::move(func), is_async);
    }

    bool TryRunInOrder(std::function<void()>&& func) {
        return gpu_thread.TryRun(std::move(func));
    }

    void RunPageTableChange(MemoryManager& memory, GPUVAddr addr, u64 size,
                            std::function<void()>&& func) {
        gpu_thread.RunPageTableChange(memory, addr, size, std::move(func), is_async);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    void FlushRegion(DAddr addr, u64 size) {
        gpu_thread.FlushRegion(addr, size, is_async);
    }

    VideoCore::RasterizerDownloadArea OnCPURead(DAddr addr, u64 size) {
        if (gpu_thread.IsCurrentThread()) {
            auto& split = VideoCommon::GpuSplit::Get();
            if (split.Active()) {
                VideoCore::RasterizerDownloadArea area{};
                split.Defer([this, addr, size, &area] { area = OnCPURead(addr, size); });
                split.Drain();
                return area;
            }
        }
        if (gpu_thread.IsCurrentThread() || VideoCommon::GpuSplit::IsBackThread()) {
            auto raster_area = renderer->ReadRasterizer()->GetFlushArea(addr, size);
            renderer->ReadRasterizer()->FlushRegion(
                raster_area.start_address, raster_area.end_address - raster_area.start_address);
            raster_area.completed_generation = 0;
            return raster_area;
        }
        return gpu_thread.ReadMemory(addr, size, is_async);
    }

    VideoCore::RasterizerDownloadArea ReadAndInvalidate(DAddr addr, u64 size) {
        if (gpu_thread.IsCurrentThread() || VideoCommon::GpuSplit::IsBackThread()) {
            // Guest read faults never arrive here; flush and invalidate in place.
            auto area = OnCPURead(addr, size);
            // EDEN_NX2_COH: a read fault's invalidation is an unprotect, not a guest write
            // (OnCacheInvalidation takes the flag)
            VideoCommon::Coh::t_read_fault = addr;
            renderer->ReadRasterizer()->OnCacheInvalidation(addr, size);
            return area;
        }
        return gpu_thread.ReadMemory(addr, size, is_async, true);
    }

    bool TryReadInvalidation(DAddr addr, u64 size, u64 generation) {
        return generation != 0 &&
               renderer->ReadRasterizer()->TryReadInvalidation(
                   addr, size, [&] { return gpu_thread.ReadbackGeneration() == generation; });
    }

    /// Notify rasterizer that any caches of the specified region should be invalidated
    void InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
        if (preserve_gpu_writes) {
            gpu_thread.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu_thread.EndAsyncGuestWrite(); };
            VideoCore::RasterizerInterface* rasterizer = renderer->ReadRasterizer();
            if (!rasterizer->TryCacheInvalidation(addr, size)) {
                const u64 fence = RequestSyncOperation([rasterizer, addr, size] {
                    VideoCommon::Nx2Perf::ReadbackSiteScope readback_site{
                        VideoCommon::Nx2Perf::ReadbackSite::Invalidate};
                    rasterizer->FlushRegion(addr, size, VideoCommon::CacheType::TextureCache | VideoCommon::CacheType::BufferCache);
                    rasterizer->OnCacheInvalidation(addr, size);
                });
                gpu_thread.TickGPU(is_async);
                WaitForSyncOperation(fence);
            }
            return;
        }
        gpu_thread.InvalidateRegion(addr, size);
    }

    bool OnCPUWrite(DAddr addr, u64 size) {
        gpu_thread.BeginAsyncGuestWrite();
        SCOPE_EXIT { gpu_thread.EndAsyncGuestWrite(); };
        return renderer->ReadRasterizer()->OnCPUWrite(addr, size);
    }

    void RunSynchronized(std::function<void()>&& action) {
        const u64 fence = RequestSyncOperation(std::move(action));
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(fence);
    }

    bool TryTransferGpuOwnership(DAddr addr, u64 size, const std::function<bool(u64&)>& cpu_chunks, u8* predicted, bool cpu_read) {
        // The rasterizer brackets only the change itself (BeginAsyncGuestWrite).
        return renderer->ReadRasterizer()->TryTransferGpuOwnership(addr, size, cpu_chunks,
                                                                   predicted, cpu_read);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed and invalidated
    void FlushAndInvalidateRegion(DAddr addr, u64 size) {
        gpu_thread.FlushAndInvalidateRegion(addr, size, is_async);
    }

    void RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers, std::vector<Service::Nvidia::NvFence>&& fences,
                          std::shared_ptr<VideoCore::FrameCapture> capture) {
        if (Common::EarlyDone::on) {
            // The recorder reads a picture that has no image straight from guest memory, and must not wait there.
            for (auto& layer : layers) {
                layer.raw = FindRawSpan(layer, system.Host1x().MemoryManager());
                if (layer.raw.size != 0) {
                    Common::EarlyDone::AskRound(Common::PageGate::g_backing + layer.raw.offset, layer.raw.size,
                                                Common::EarlyDone::Who::Present, [] { return true; });
                }
            }
        }
        const size_t num_fences{fences.size()};
        size_t current_request_counter{};
        if (num_fences != 0) {
            std::unique_lock<std::mutex> lk(request_swap_mutex);
            if (free_swap_counters.empty()) {
                current_request_counter = request_swap_counters.size();
                request_swap_counters.emplace_back(num_fences);
            } else {
                current_request_counter = free_swap_counters.front();
                request_swap_counters[current_request_counter] = num_fences;
                free_swap_counters.pop_front();
            }
        }
        pending_composite_fence = RequestSyncOperation(
            [this, current_request_counter, num_fences, composite_layers = std::move(layers),
             composite_fences = std::move(fences), capture = std::move(capture)] {
                if (num_fences == 0) {
                    CompositeGuarded(composite_layers, capture.get());
                    return;
                }
                auto& syncpoint_manager = system.Host1x().GetSyncpointManager();
                const auto executer = [this, current_request_counter, composite_layers, capture]() {
                    {
                        std::unique_lock<std::mutex> lk(request_swap_mutex);
                        if (--request_swap_counters[current_request_counter] != 0) {
                            return;
                        }
                        free_swap_counters.push_back(current_request_counter);
                    }
                    CompositeGuarded(composite_layers, capture.get());
                };
                for (size_t i = 0; i < num_fences; i++) {
                    syncpoint_manager.RegisterGuestAction(composite_fences[i].id,
                                                          composite_fences[i].value, executer);
                }
            });
        gpu_thread.TickGPU(is_async);
    }

    /// renderer->Composite for RequestComposite's sync operation. A host graphics fault thrown
    /// in it (the frame tick allocates) ends the session, not the process, and must not leave
    /// through its caller: with fences that is the syncpoint manager, which runs this from its
    /// list of registered actions. An exception there left the list half-walked, and the next
    /// DeregisterAction (a service request, or the session's end) crashed on it.
    template <typename Layers, typename Capture>
    void CompositeGuarded(const Layers& layers, Capture* capture) {
        try {
            renderer->Composite(layers, capture);
        } catch (const std::exception& error) {
            if (!Common::HostFault::ReportText(error.what())) {
                throw;
            }
        }
    }

    void WaitForComposite() {
        const u64 fence = pending_composite_fence;
        if (fence == 0) {
            return;
        }
        pending_composite_fence = 0;
        if (shutting_down.load(std::memory_order_relaxed)) {
            return;
        }
        WaitForSyncOperation(fence);
    }

    std::vector<u8> GetAppletCaptureBuffer() {
        std::vector<u8> out;

        const auto wait_fence =
            RequestSyncOperation([&] { out = renderer->GetAppletCaptureBuffer(); });
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(wait_fence);

        return out;
    }

    Core::System& system;

    // Destruction of thread must be done before all (non trivial)
    // previous members has been destroyed
    VideoCommon::GPUThread::ThreadManager gpu_thread;

    std::unique_ptr<VideoCore::RendererBase> renderer;
    const bool use_nvdec;

    s32 new_channel_id{1};
    /// Shader build notifier
    VideoCore::ShaderNotify shader_notify;
    /// When true, we are about to shut down emulation session, so terminate outstanding tasks
    std::atomic_bool shutting_down{};

    std::array<std::atomic<u32>, Service::Nvidia::MaxSyncPoints> syncpoints{};

    std::array<std::list<u32>, Service::Nvidia::MaxSyncPoints> syncpt_interrupts;

    std::mutex device_mutex;

    std::list<std::function<void()>> sync_requests;
    std::atomic<u64> current_sync_fence{};
    /// Latched once in Start(), before the GPU thread starts and the guest cores are released
    /// (OnGpuReady): every later reader sees it without synchronization, and it never changes.
    Settings::GpuClock gpu_clock{Settings::GpuClock::Boost};
    bool auto_clock{}; ///< GPU clock Auto (gpu_clock is then Boost); latched as gpu_clock
    /// Report timestamps in exact ns on Switch 2 titles: Normal, or Auto after the title read
    /// the GPU clock (set once, by a guest thread, while the GPU threads read it).
    std::atomic<bool> ts_ns{};
    u64 last_sync_fence{};
    std::mutex sync_request_mutex;
    std::condition_variable sync_request_cv;

    const bool is_async;

    std::unique_ptr<Core::Frontend::GraphicsContext> cpu_context;

    Tegra::Control::Scheduler scheduler;
    ::Common::unordered_map<s32, std::shared_ptr<Tegra::Control::ChannelState>> channels;
    Tegra::Control::ChannelState* current_channel;
    s32 bound_channel{-1};

    std::deque<size_t> free_swap_counters;
    std::deque<size_t> request_swap_counters;
    std::mutex request_swap_mutex;
    u64 pending_composite_fence{};
};

GPU::GPU(Core::System& system, bool is_async, bool use_nvdec)
    : impl{std::make_unique<Impl>(system, is_async, use_nvdec)}
{}

GPU::~GPU() {
    // The fencing thread uses this object, its Impl and the caches while it releases fences.
    // unique_ptr clears `impl` before Impl goes, so the thread is ended before that.
    if (impl->renderer) {
        impl->renderer->ReadRasterizer()->StopFencing();
    }
}

std::shared_ptr<Control::ChannelState> GPU::AllocateChannel() {
    return impl->AllocateChannel();
}

void GPU::InitChannel(Control::ChannelState& to_init, u64 program_id) {
    impl->InitChannel(to_init, program_id);
}

void GPU::BindChannel(s32 channel_id) {
    impl->BindChannel(channel_id);
}

void GPU::ReleaseChannel(Control::ChannelState& to_release) {
    impl->ReleaseChannel(to_release);
}

void GPU::InitAddressSpace(Tegra::MemoryManager& memory_manager) {
    impl->InitAddressSpace(memory_manager);
}

void GPU::BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer) {
    impl->BindRenderer(std::move(renderer));
}

void GPU::FlushCommands() {
    impl->FlushCommands();
}

bool GPU::EndCommandEpoch() {
    return impl->renderer->ReadRasterizer()->EndCommandEpoch();
}

VideoCore::IdleDebt GPU::IdleDebtState() {
    return impl->renderer->ReadRasterizer()->IdleDebtState();
}

VideoCore::EpochPay GPU::PayCommandEpoch() {
    return impl->renderer->ReadRasterizer()->PayCommandEpoch();
}

void GPU::InvalidateGPUCache() {
    impl->InvalidateGPUCache();
}

void GPU::OnCommandListEnd() {
    impl->OnCommandListEnd();
}

u64 GPU::RequestFlush(DAddr addr, std::size_t size) {
    return impl->RequestSyncOperation([this, addr, size]() {
        impl->renderer->ReadRasterizer()->FlushRegion(addr, size);
    });
}

u64 GPU::RunOnGpuThread(std::function<void()>&& action) {
    return impl->RequestSyncOperation(std::move(action));
}

u64 GPU::CurrentSyncRequestFence() const {
    return impl->CurrentSyncRequestFence();
}

void GPU::WaitForSyncOperation(u64 fence) {
    return impl->WaitForSyncOperation(fence);
}

void GPU::TickWork() {
    // Also service a deferred release whose nonblocking fence wake met a full queue.
    Host1x().MemoryManager().preserves.Drain();
    impl->TickWork();
}

/// Gets a mutable reference to the Host1x interface
Host1x::Host1x& GPU::Host1x() {
    return impl->system.Host1x();
}

/// Gets an immutable reference to the Host1x interface.
const Host1x::Host1x& GPU::Host1x() const {
    return impl->system.Host1x();
}

Engines::Maxwell3D& GPU::Maxwell3D() {
    return impl->current_channel->payload->maxwell_3d;
}

const Engines::Maxwell3D& GPU::Maxwell3D() const {
    return impl->current_channel->payload->maxwell_3d;
}

Engines::KeplerCompute& GPU::KeplerCompute() {
    return impl->current_channel->payload->kepler_compute;
}

const Engines::KeplerCompute& GPU::KeplerCompute() const {
    return impl->current_channel->payload->kepler_compute;
}

Tegra::DmaPusher& GPU::DmaPusher() {
    return impl->current_channel->payload->dma_pusher;
}

const Tegra::DmaPusher& GPU::DmaPusher() const {
    return impl->current_channel->payload->dma_pusher;
}

VideoCore::RendererBase& GPU::Renderer() {
    return *impl->renderer;
}

const VideoCore::RendererBase& GPU::Renderer() const {
    return *impl->renderer;
}

VideoCore::ShaderNotify& GPU::ShaderNotify() {
    return impl->shader_notify;
}

const VideoCore::ShaderNotify& GPU::ShaderNotify() const {
    return impl->shader_notify;
}

void GPU::RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers,
                           std::vector<Service::Nvidia::NvFence>&& fences,
                           std::shared_ptr<VideoCore::FrameCapture> capture) {
    impl->RequestComposite(std::move(layers), std::move(fences), std::move(capture));
}

void GPU::WaitForComposite() {
    impl->WaitForComposite();
}

std::vector<u8> GPU::GetAppletCaptureBuffer() {
    return impl->GetAppletCaptureBuffer();
}

u64 GPU::GetTicks() const {
    return impl->GetTicks();
}

void GPU::NoteGpuClockRead() {
    impl->NoteGpuClockRead();
}

bool GPU::IsAsync() const {
    return impl->is_async;
}

bool GPU::UseNvdec() const {
    return impl->use_nvdec;
}

void GPU::RendererFrameEndNotify() {
    impl->RendererFrameEndNotify();
}

void GPU::Start() {
    impl->Start();
}

void GPU::NotifyShutdown() {
    impl->NotifyShutdown();
}

void GPU::WaitForIdle() {
    impl->WaitForIdle();
}

void GPU::ObtainContext() {
    impl->ObtainContext();
}

void GPU::ReleaseContext() {
    impl->ReleaseContext();
}

void GPU::PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
    impl->PushGPUEntries(channel, std::move(entries));
}

VideoCore::RasterizerDownloadArea GPU::OnCPURead(PAddr addr, u64 size) {
    return impl->OnCPURead(addr, size);
}

VideoCore::RasterizerDownloadArea GPU::ReadAndInvalidate(DAddr addr, u64 size) {
    return impl->ReadAndInvalidate(addr, size);
}

bool GPU::TryReadInvalidation(DAddr addr, u64 size, u64 generation) {
    return impl->TryReadInvalidation(addr, size, generation);
}

u64 GPU::ReadbackGeneration() const {
    return impl->gpu_thread.ReadbackGeneration();
}

void GPU::InvalidateReadbackCache() {
    impl->gpu_thread.InvalidateReadbackCache();
}

void GPU::BeginAsyncGuestWrite() {
    impl->gpu_thread.BeginAsyncGuestWrite();
}

void GPU::EndAsyncGuestWrite() {
    impl->gpu_thread.EndAsyncGuestWrite();
}

void GPU::FlushRegion(DAddr addr, u64 size) {
    impl->FlushRegion(addr, size);
}

void GPU::RunInOrder(std::function<void()>&& func) {
    impl->RunInOrder(std::move(func));
}

bool GPU::TryRunInOrder(std::function<void()>&& func) {
    return impl->TryRunInOrder(std::move(func));
}

void GPU::PreserveTiles(GPUVAddr address, u64 size, bool destroy) {
    using namespace VideoCommon::Preserve;
    const Range range{address, size};
    impl->renderer->ReadRasterizer()->PreserveImages(
        {Change::Kind::Tiles, 0, {&range, 1}, {}, destroy});
}

void GPU::RunPageTableChange(MemoryManager& memory, GPUVAddr addr, u64 size,
                             std::function<void()>&& func) {
    impl->RunPageTableChange(memory, addr, size, std::move(func));
}

void GPU::InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
    impl->InvalidateRegion(addr, size, preserve_gpu_writes);
}

bool GPU::OnCPUWrite(DAddr addr, u64 size) {
    return impl->OnCPUWrite(addr, size);
}

void GPU::RunSynchronized(std::function<void()>&& action) {
    impl->RunSynchronized(std::move(action));
}

bool GPU::TryTransferGpuOwnership(DAddr addr, u64 size, const std::function<bool(u64&)>& cpu_chunks, u8* predicted, bool cpu_read) {
    return impl->TryTransferGpuOwnership(addr, size, cpu_chunks, predicted, cpu_read);
}

VideoCore::QueryReadEarly GPU::EarlyQueryRead(DAddr addr, u64 size) {
    return impl->renderer->ReadRasterizer()->EarlyQueryRead(addr, size);
}

bool GPU::WaitReadTick(u64 tick) {
    return impl->renderer->ReadRasterizer()->WaitReadTick(tick);
}

bool GPU::TryNoCpuChunks(DAddr page) {
    u64 mask = 0;
    for (auto& manager : impl->system.GetGPUDirtyMemoryManager()) {
        if (manager.AnyCollected() && (!manager.PendingChunks(page, mask) || mask)) return false;
    }
    return true;
}

void GPU::CollectedCpuChunks(DAddr page, u64& mask, bool page_locked) {
    for (auto& manager : impl->system.GetGPUDirtyMemoryManager()) {
        // The lookup takes the manager's lock and walks its buffers: skipped when it has nothing
        // collected, which is only conclusive with the page's CachedWriteLock held
        // (AnyCollected).
        if (!page_locked || manager.AnyCollected()) {
            manager.CollectedChunks(page, mask);
        }
    }
}

bool GPU::AnyCollectedCpuWrites() {
    // Behind the caller's earlier reads: a write collected before a value it read is seen.
    std::atomic_thread_fence(std::memory_order_acquire);
    return std::ranges::any_of(impl->system.GetGPUDirtyMemoryManager(),
                               [](auto& manager) { return manager.AnyCollected(); });
}

void GPU::FlushAndInvalidateRegion(DAddr addr, u64 size) {
    impl->FlushAndInvalidateRegion(addr, size);
}

} // namespace Tegra
