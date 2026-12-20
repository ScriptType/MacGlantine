// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <array>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/nx2_coh_witness_gfx.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_fence_manager.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core {
class System;
}

namespace Core::Frontend {
class EmuWindow;
}

namespace Tegra {

namespace Engines {
class Maxwell3D;
}

} // namespace Tegra

namespace Vulkan {

struct FramebufferTextureInfo;

class StateTracker;
struct NativeIndirectPoolLifetime;
struct NativeIndirectBufferVulkan;

class AccelerateDMA : public Tegra::Engines::AccelerateDMAInterface {
public:
    explicit AccelerateDMA(BufferCache& buffer_cache, TextureCache& texture_cache,
                           Scheduler& scheduler);

    Tegra::DMA::CopyResult BufferCopy(GPUVAddr start_address, GPUVAddr end_address, u64 amount) override;

    bool WaitForRead(DAddr address, u64 size) override;

    bool BufferClear(GPUVAddr src_address, u64 amount, u32 value) override;

    bool BufferClearInPlace(GPUVAddr address, u64 amount, u32 value) override;

    bool ImageToBuffer(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::ImageOperand& src,
                       const Tegra::DMA::BufferOperand& dst) override;

    bool BufferToImage(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& src,
                       const Tegra::DMA::ImageOperand& dst) override;

    bool MaxwellOrderAt(GPUVAddr address, u64 size) override;

private:
    template <bool IS_IMAGE_UPLOAD>
    bool DmaBufferImageCopy(const Tegra::DMA::ImageCopy& copy_info,
                            const Tegra::DMA::BufferOperand& src,
                            const Tegra::DMA::ImageOperand& dst);
    /// D3.2: an image-to-buffer DMA into guest memory on the GPU timeline (window slice).
    bool DmaImageToGuest(const Tegra::DMA::ImageCopy& copy_info,
                         const Tegra::DMA::BufferOperand& buffer_operand,
                         const Tegra::DMA::ImageOperand& image_operand,
                         VideoCommon::ImageId image_id, u32 buffer_size);

    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    Scheduler& scheduler;
};

class RasterizerVulkan final : public VideoCore::RasterizerInterface,
                               protected VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
public:
    explicit RasterizerVulkan(Core::Frontend::EmuWindow& emu_window_, Tegra::GPU& gpu_,
                              Tegra::MaxwellDeviceMemoryManager& device_memory_,
                              const Device& device_, MemoryAllocator& memory_allocator_,
                              StateTracker& state_tracker_, Scheduler& scheduler_);
    ~RasterizerVulkan() override;

    void Draw(bool is_indexed, u32 instance_count) override;
    void DrawIndirect() override;
    void DrawTexture() override;
    void Clear(u32 layer_count) override;
    void DispatchCompute() override;
    bool CanUseNativeDrawIndirect(u32 draw_count) override;
    bool CanUseNativeDrawIndirectProven(u32 draw_count,
                                        VideoCore::NativeIndirectProof& proof) override;
    bool GetNativeIndirectHostView(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                                   VideoCore::NativeIndirectHostView& view) override;
    bool DirectWritesQuiet(DAddr addr, u64 size) override;
    std::optional<bool> FrontBufferGpuModified(DAddr addr, u64 size) override;
    std::optional<bool> FrontDirectWritePending(DAddr addr, u64 size, u32& why) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeIndirectParameters(GPUVAddr source,
                                                                                   u32 byte_size) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeArrayDraw(GPUVAddr source,
                                                                          u32 instances,
                                                                          u32 base_instance) override;
    bool ReadNativeIndirectParameters(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                                      std::span<u32> output) override;
    bool TryReadNativeIndirectParameters(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                                         std::span<u32> output) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeIndirectDimensions(GPUVAddr source) override;
    bool ReadNativeIndirectDimensions(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                                      std::span<u32, 3> output) override;
    bool CopyNativeIndirectDimensions(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                                      GPUVAddr destination, bool* direct_guest = nullptr) override;
    void ResetCounter(VideoCommon::QueryType type) override;
    void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
               VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) override;
    std::optional<u32> PendingSemaphoreRelease(DAddr addr) override;
    void PublishPrepSignature(bool is_indexed) override;
    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size) override;
    void DisableGraphicsUniformBuffer(size_t stage, u32 index) override;
    void FlushAll() override;
    void Nx2HostDump(GPUVAddr va, u64 size, const std::string& path) override;
    void FlushRegion(DAddr addr, u64 size,
                     VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    /// EDEN_NX2_COH_R1 (draw prep's lock-timeout back query): BufferCache::R1Owes.
    [[nodiscard]] bool R1Owes(DAddr addr, u64 size) override;
    bool MustFlushRegion(DAddr addr, u64 size,
                         VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) override;
    u32 GuestProfCacheOwner(DAddr addr, u64 size) override;
    void InvalidateRegion(DAddr addr, u64 size,
                          VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) override;
    size_t DropNoOpInvalidations(std::span<std::pair<DAddr, std::size_t>> ranges) override;
    void OnCacheInvalidation(DAddr addr, u64 size) override;
    void OnCachedWrite(DAddr addr, u64 size) override;
    bool TryCacheInvalidation(DAddr addr, u64 size) override;
    bool TryReadInvalidation(DAddr addr, u64 size, const std::function<bool()>& fresh) override;
    bool OnCPUWrite(DAddr addr, u64 size) override;
    bool TryTransferGpuOwnership(DAddr addr, u64 size, const std::function<bool(u64&)>& cpu_chunks, u8* predicted, bool cpu_read) override;
    std::string DescribeGpuOwnership(DAddr addr, u64 size) override;
    VideoCore::QueryReadEarly EarlyQueryRead(DAddr addr, u64 size) override;
    bool WaitReadTick(u64 tick) override;
    u64 PendingReadbackTick(DAddr addr, u64 size) override;
    void ApplyDeferredCpuWrites() override {
        ApplyDeferredCpuWrites(true);
    }
    void InvalidateGPUCache() override;
    void AcknowledgeDirectLeases() override;
    void PreserveImages(const VideoCommon::Preserve::Change& change) override;
    void UnmapMemory(DAddr addr, u64 size) override;
    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override;
    std::optional<u32> SignalFence(std::function<void()>&& func) override;
    std::optional<u32> SyncOperation(std::function<void()>&& func) override;
    void SignalSyncPoint(u32 value) override;
    void SignalReference() override;
    void ReleaseFences(bool force = true) override;
    VideoCore::QueryReadWait WaitQueryWrites(Tegra::MemoryManager& memory, GPUVAddr addr,
                                             u64 size) override;
    void FlushAndInvalidateRegion(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void WaitForIdle() override;
    void FragmentBarrier() override;
    void TiledCacheBarrier() override;
    void FlushCommands() override;
    bool EndCommandEpoch() override;
    EpochPay PayCommandEpoch() override;
    IdleDebt IdleDebtState() override;
    void TickFrame() override;
    bool AccelerateConditionalRendering() override;
    bool HasDrawTransformFeedback() override;
    bool AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                               const Tegra::Engines::Fermi2D::Surface& dst,
                               const Tegra::Engines::Fermi2D::Config& copy_config) override;
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override;
    void ServiceSubmitRequest() override {
        buffer_cache_runtime.Direct().ServiceSubmitRequest();
    }

    void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                  std::span<const u8> memory) override;
    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback) override;

    void InitializeChannel(Tegra::Control::ChannelState& channel) override;

    void BindChannel(Tegra::Control::ChannelState& channel) override;

    void ReleaseChannel(s32 channel_id) override;
    std::optional<FramebufferTextureInfo> AccelerateDisplay(const Tegra::FramebufferConfig& config,
                                                            VAddr framebuffer_addr,
                                                            u32 pixel_stride);

private:
    /// Early query read: what a read of a page with query results still to land may do
    /// (ClassifyQueryPage): the ordered read, or pass the query results, after waiting for
    /// `wait_seq` (the newest page fence due soon) if set. `reason`: the counter it adds.
    struct QueryPageState {
        enum class Kind : u8 { Ordered, Pass } kind{Kind::Ordered};
        std::optional<u32> wait_seq;
        VideoCommon::Nx2Perf::Counter reason{VideoCommon::Nx2Perf::Counter::Count};
    };
    QueryPageState ClassifyQueryPage(DAddr addr, u64 size);

    static constexpr const u64 NEEDS_D24[] = {
        0x01006A800016E000ULL, // SSBU
        0x0100E95004038000ULL, // XC2
        0x0100A6301214E000ULL, // FE:Engage
    };
    static constexpr size_t MAX_TEXTURES = 192;
    static constexpr size_t MAX_IMAGES = 48;
    static constexpr size_t MAX_IMAGE_VIEWS = MAX_TEXTURES + MAX_IMAGES;

    static constexpr VkDeviceSize DEFAULT_BUFFER_SIZE = 4 * sizeof(float);

    template <typename Func>
    void PrepareDraw(bool is_indexed, Func&&);

    void FlushWork();

    /// Records the native indirect parameter snapshots deferred while a render pass was open.
    void FlushNativeIndirectCaptures();

    /// A snapshot of `byte_size` bytes at `source`, or with `array` (instances, base instance) a
    /// native array draw's command made from the two words there (CaptureNativeArrayDraw).
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNative(
        GPUVAddr source, u32 byte_size, const std::array<u32, 2>* array);

    /// A snapshot slot of `staging_size` bytes from the pool (or a new one).
    std::shared_ptr<NativeIndirectBufferVulkan> AcquireNativeSnapshot(u32 staging_size);

    /// Array capture groups: CaptureNative of an array draw that takes a snapshot the
    /// last pass break made ahead for it, else breaks the pass as CaptureNative does, copying
    /// ahead the sources that followed this one last time in the same pass window.
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeArrayGrouped(
        GPUVAddr source, const std::array<u32, 2>& constants);

    /// Drops the pass window's array snapshots (counting those never used, and in the first
    /// source's history each follower's wasted prefetches in a row).
    void ReleaseArrayGroup();

    /// EDEN_NX2_ARRAY_CAPTURE_GROUP=verify, at a hit (under buffer_cache.mutex): an ungrouped
    /// copy of `source` into a scratch snapshot, compared with `grouped` once both are readable.
    void RecordArrayGroupCheck(const std::shared_ptr<NativeIndirectBufferVulkan>& grouped,
                               GPUVAddr source, DAddr device);

    /// Compares the checks whose copies are done, in capture order, without waiting.
    void PollArrayGroupChecks();

    void UpdateDynamicStates();

    void HandleTransformFeedback();

    /// Write evidence for the texture cache (TextureCache::NoteRecordedWrites) once a draw,
    /// clear or dispatch is recorded that runs for certain. Out of line and called without a
    /// condition: the control flow of their hot callers (and with it their PGO profile) stays
    /// as it is.
    /// The draw PrepareDraw configured: only when it was recorded with a count known not to be
    /// zero (draw_emitted), cannot be dropped any more (GraphicsPipeline::CertainWriteSlots) and
    /// no GPU predicate is set; and only until the bound targets are all stamped for this frame
    /// (TextureCache::DrawWritesNoted).
    [[gnu::noinline]] void CommitDrawWrites() noexcept;
    /// A guest clear of colour slot `slot` (`color`: all channels) and of depth/stencil (each
    /// in full); `covers`: the render area and all layers.
    [[gnu::noinline]] void CommitClearWrites(const Framebuffer& framebuffer, u32 slot, bool color,
                                             bool depth, bool stencil, bool covers) noexcept;
    /// A direct dispatch of grid `dim` (its storage images).
    [[gnu::noinline]] void CommitDispatchWrites(const ComputePipeline& pipeline,
                                                const std::array<u32, 3>& dim) noexcept;

    /// Enables or pauses the Z-pass pixel count counter from the guest register.
    void UpdateOcclusionCounter();

    void UpdateViewportsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateScissorsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBias(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlendConstants(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBounds(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilFaces(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineWidth(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateCullMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBoundsTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthCompareOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdatePrimitiveRestartEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateRasterizerDiscardEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateConservativeRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStippleEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStipple(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBiasEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOpEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthClampEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateAlphaToCoverageEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateAlphaToOneEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateFrontFace(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlending(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateColorWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateVertexInput(Tegra::Engines::Maxwell3D::Regs& regs);

    const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* nx2_current_indirect{};
    /// A native array draw of the indirect reset program whose words could not be read: skipped.
    bool nx2_reset_words_unread{};
    /// Index count of the CPU-rotated flat-shading list bound for the current draw.
    std::optional<u32> flat_rotated_count;
    bool mesh_draw{}; ///< the draw being prepared uses a task/mesh pipeline
    /// Hoisted GPU predicates: the draw being prepared is direct with one instance (Draw), and so
    /// it takes a hoisted predicate as its instance count when not mesh (hoist_args).
    bool hoist_args_candidate{};
    bool hoist_args{};
    /// The pipeline of the draw PrepareDraw configured, and whether its draw function recorded
    /// it with a count known not to be zero (CommitDrawWrites).
    const GraphicsPipeline* draw_pipeline{};
    bool draw_emitted{};
    /// The scheduler when the draw being prepared was configured before its pipeline finished
    /// building (its draw commands then check the build result), else null.
    const Scheduler* draw_guard{};
    const GraphicsPipeline* mesh_pipeline{}; ///< that pipeline, for the draw trace

    // Provenance recorder (nx2_prov.h, EDEN_NX2_PROV): the draw being prepared (its drw record
    // is written when PrepareDraw returns), and indirect arguments copied from GPU memory at
    // their draws, written as arg records once the copies completed (polled in TickFrame).
    void ProvRecordDraw(bool is_indexed);
    void ProvRecordDispatch(const ComputePipeline* pipeline, std::string_view why, bool dispatched,
                            bool split);
    void ProvPollArgs();

    struct R1Plan {
        u64 address{}, size{}, begin{}, end{};
        u32 pattern{};
    };
    [[gnu::noinline]] R1Plan R1Qualify(u32 slot, bool color, bool covers) noexcept;
    [[gnu::noinline]] void R1ClearReserve(const R1Plan& plan) noexcept;
    [[gnu::noinline]] void ConstantClear(const R1Plan& plan) noexcept;
    /// EDEN_NX2_COH_R1: why an accepted full-channel colour clear was not recorded
    /// (coh_r1_unsupported by reason; R1RefusalNames in the same order).
    enum class R1Refusal : u8 {
        Predicated, Partial, Shape, NotTarget, Sparse, Converted, Msaa,
        Layout, Gaps, Format, Value, Rect, Mapping, Exception, Count,
    };
    /// Counts one (and, with the counters on, whether a buffer copy lies over the image); the
    /// first of each reason is logged with the image. Under Clear's texture cache lock.
    [[gnu::noinline]] void R1Refuse(R1Refusal reason, u64 device_addr, u64 guest_size, u32 width,
                                    u32 height, u32 format, u32 flags) noexcept;
    /// The totals by reason, one log line (when the rasterizer goes).
    void R1LogRefusals() noexcept;
    std::array<std::array<u64, 2>, static_cast<size_t>(R1Refusal::Count)> r1_refusals{};
    /// EDEN_NX2_COH_R1 boot self-test: each candidate format cleared on the GPU and read back
    /// against the encoder (r1_formats: those that match).
    void R1SelfTest() noexcept;
    /// Plan Stage 2C step 1 (EDEN_NX2_COH_XFER; once, at the first channel): the private
    /// guest-layout legs (VideoCommon::SwizzleImageToSpan / UnswizzleImageFromSpan) round-trip a
    /// host layout.
    void XferSelfTest() noexcept;
    /// ... step 1b: the buffer-to-buffer block-linear pass against those legs, on staging buffers.
    void XferPassSelfTest(bool native) noexcept;
    /// ... step 1c: the image transfers (TextureCacheRuntime::XferImageToGuest /
    /// XferGuestToImage) against the CPU paths, per format; fills the runtime's xfer_formats.
    /// And the upload path's 3D BCn unswizzle pass with this tiling.
    void XferImageSelfTest(bool native) noexcept;
    bool xfer_selftest_done = false;
    /// Failed cases of the self-tests above, for the boot's one summary line.
    u32 xfer_selftest_failures = 0;
    std::array<bool, VideoCore::Surface::MaxPixelFormat> r1_formats{};

    /// A clr record per 3D clear (render target, zeta, mask, values, scissor). Out of line and
    /// called unconditionally: Clear keeps its PGO profile.
    [[gnu::noinline]] void ProvRecordClear(u32 layer_count) noexcept;

    // EDEN_NX2_COH_CENSUS (nx2_coh_census.h). Out of line and called unconditionally (no
    // branch in the callers); no-ops when the variable is unset.
    /// Before a draw (`graphics`: its pipeline's program hashes) or dispatch (`compute`: its
    /// shader hash) is configured, no cache lock held: names it for the oracle's loggers,
    /// records the events noted so far and runs a content probe that waits for this reader.
    [[gnu::noinline]] void CohBeforeOp(const GraphicsPipeline* graphics, u64 compute) noexcept;
    /// EDEN_NX2_COH_CENSUS: the indirect dimensions copy begins (CopyNativeIndirectDimensions):
    /// a guest operation of its own, whose copy out of the snapshot writes 12 guest bytes.
    [[gnu::noinline]] void CohSnapshotCopy(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
        GPUVAddr destination) noexcept;
    /// Records the events noted so far (before other recorded work: clears, DMA, blits).
    [[gnu::noinline]] void CohDrain() noexcept;
    /// EDEN_NX2_COH (plan, amendment 3): the image emits of an accepted draw, clear or dispatch,
    /// at its commit (the first statement of Commit*Writes), and the end of the operation.
    [[gnu::noinline]] void CohCommitDraw() noexcept;
    [[gnu::noinline]] void CohCommitClear(const Framebuffer& framebuffer, u32 slot, bool color,
                                          bool depth, bool stencil, bool covers) noexcept;
    [[gnu::noinline]] void CohCommitDispatch(const ComputePipeline* pipeline,
                                             const u32* dim) noexcept;
    [[gnu::noinline]] void CohResolveReservations(bool mint, bool defer = false) noexcept;
    /// Coh::image_end_query: TextureCache::CohImageEndAt, answered only while this thread holds
    /// the texture cache's lock (else 0, counted).
    [[gnu::noinline]] u64 CohImageEnd(DAddr device_addr) noexcept;
    [[gnu::noinline]] void CohDrawTexture() noexcept;
    /// EDEN_NX2_COH: the hypervisor's ownership transfer of a page to the CPU (a store or a
    /// read fault that is retried natively).
    [[gnu::noinline]] void CohOwnershipTransfer(DAddr addr, u64 size, bool cpu_read) noexcept;
    /// EDEN_NX2_COH: the draw being set up may write although draw_emitted is false (its count
    /// is the GPU's); and what the clear being committed was accepted for (bit 0 colour, 1
    /// depth, 2 stencil).
    bool coh_draw_possible{};
    u8 coh_clear_accepted{};
    [[gnu::noinline]] void CohBeforeClear() noexcept;
    /// An inline write of `size` bytes to `cpu_addr` (none: unmapped), noted before what it
    /// records.
    [[gnu::noinline]] bool CohInlineWrite(GPUVAddr address, DAddr device, size_t copy_size,
                                         std::span<const u8> memory) noexcept;
    [[gnu::noinline]] void CohInline(const std::optional<DAddr>& cpu_addr, size_t size) noexcept;
    /// EDEN_NX2_COH (nx2_coh.h): the fabric's emit of that write, on the paths that do not
    /// hand it to the next FlushCaching batch (`direct`: into a direct window).
    [[gnu::noinline]] void CohInlineEmit(const std::optional<DAddr>& cpu_addr, size_t size,
                                         bool direct) noexcept;
    /// The content probe: waits for the GPU, reads the image at the request's address, the
    /// buffer cache copy and guest memory of its range, and writes their comparison.
    void CohProbe(const VideoCommon::CohCensus::ProbeRequest& request) noexcept;

    // Host readback (EDEN_NX2_HOSTDUMP, diagnostic; see HostDumpDispatch in vk_rasterizer.cpp):
    // copies the host image or buffer behind GPU addresses to files around chosen dispatches.
    // Out of line and called unconditionally (no branch in DispatchCompute); no-ops when unset.
    [[gnu::noinline]] void HostDumpDispatch(u64 shader_hash, bool after) noexcept;
    /// Reads the host bytes behind `va`: kind 'i' the image starting there (level 0, linear),
    /// 'b' the buffer cache copies of [va, va + size) (guest memory where no buffer covers a
    /// page), 'g' guest memory, 'a' the image if one starts there, else 'b'. Waits for the GPU
    /// before and after the copy. Returns the record fields describing what was read.
    std::string HostDumpRead(char kind, GPUVAddr va, u64 size, std::vector<u8>& out);
    u64 prov_draw_seq{};
    u32 prov_draw_instances{};
    const GraphicsPipeline* prov_draw_pipeline{};
    std::string_view prov_draw_type; ///< what reached the host, when the draw lambda says
    std::string_view prov_draw_why;  ///< why it was skipped/emulated
    bool prov_draw_recorded{};       ///< the draw lambda ran
    u32 prov_draw_depth_override{~0U}; ///< depth compare a diagnostic drew with (~0: none)
    std::string prov_draw_host;      ///< host draw parameters (JSON object)
    struct ProvPendingArgs {
        u64 draw_seq;
        u64 window;
        std::shared_ptr<VideoCore::NativeIndirectBuffer> words;
        std::shared_ptr<VideoCore::NativeIndirectBuffer> count;
        std::vector<u32> guest;
        u32 guest_count;
    };
    std::vector<ProvPendingArgs> prov_args;

    Tegra::GPU& gpu;
    Tegra::MaxwellDeviceMemoryManager& device_memory;

    const Device& device;
    MemoryAllocator& memory_allocator;
    StateTracker& state_tracker;
    Scheduler& scheduler;

    StagingBufferPool staging_pool;
    DescriptorPool descriptor_pool;
    GuestDescriptorQueue guest_descriptor_queue;
    ComputePassDescriptorQueue compute_pass_descriptor_queue;
    std::shared_ptr<NativeIndirectPoolLifetime> native_indirect_lifetime;
    std::optional<NativeDispatchPass> native_dispatch_pass;
    u64 native_capture_sequence{};
    struct PendingNativeCapture {
        VkBuffer src;
        VkBuffer dst;
        VkBufferCopy copy;
    };
    std::vector<PendingNativeCapture> pending_native_captures;
    u64 native_host_visible_sequence{};
    /// Array capture groups: the array snapshots copied in the out-of-pass window that
    /// began at pass-window serial `serial` (the group's first source first), and by first
    /// source the order of the array capture sources that followed it in its last window.
    struct ArrayGroupSnapshot {
        GPUVAddr source;
        DAddr device;        ///< Its device address then
        bool direct;         ///< Copied from its direct window (ObtainDirectRead)
        bool prefetched;     ///< Copied ahead (not the capture that broke the pass)
        bool used;           ///< Handed out (its constants written)
        std::array<u32, 2> constants; ///< Instances and base instance, once used
        std::shared_ptr<NativeIndirectBufferVulkan> snapshot;
    };
    /// A first source's followers over its windows (a deduped union, in first-seen order), and
    /// the followers whose prefetches were wasted in a row (two: dropped, never added again).
    struct ArrayGroupHistory {
        struct Waste {
            GPUVAddr source;
            u32 streak;
        };
        std::vector<GPUVAddr> followers;
        std::vector<Waste> waste;
        [[nodiscard]] bool Dropped(GPUVAddr source) const {
            const auto it = std::ranges::find(waste, source, &Waste::source);
            return it != waste.end() && it->streak >= 2;
        }
    };
    struct ArrayGroupKey {
        const Tegra::MemoryManager* memory;
        GPUVAddr source;
        bool operator==(const ArrayGroupKey&) const = default;
    };
    struct ArrayGroupKeyHash {
        size_t operator()(const ArrayGroupKey& key) const noexcept {
            return std::hash<GPUVAddr>{}(key.source) ^
                   (std::hash<const void*>{}(key.memory) * 0x9E3779B97F4A7C15ULL);
        }
    };
    struct ArrayGroup {
        u64 serial{~u64{0}};
        const Tegra::MemoryManager* memory{};
        std::vector<ArrayGroupSnapshot> snapshots;
        ArrayGroupHistory* history{}; ///< The first source's history, being recorded
    } array_group;
    std::unordered_map<ArrayGroupKey, ArrayGroupHistory, ArrayGroupKeyHash> array_group_history;
    /// EDEN_NX2_ARRAY_CAPTURE_GROUP=verify: hits whose check copy is not compared yet (and
    /// EDEN_NX2_ARRAY_CAPTURE_HOIST=verify: hoisted snapshots).
    struct ArrayGroupCheck {
        std::shared_ptr<NativeIndirectBufferVulkan> grouped;
        std::shared_ptr<NativeIndirectBufferVulkan> check;
        GPUVAddr source;
        DAddr device;
        bool hoist{}; ///< EDEN_NX2_ARRAY_CAPTURE_HOIST=verify: a hoisted copy and an in-place one
    };
    std::vector<ArrayGroupCheck> array_group_checks;
    DescriptorBufferRing descriptor_buffer_ring;
    BlitImageHelper blit_image;
    RenderPassCache render_pass_cache;

    TextureCacheRuntime texture_cache_runtime;
    TextureCache texture_cache;
    BufferCacheRuntime buffer_cache_runtime;
    // Reverse member destruction: after pipeline_cache workers, before the runtime and device.
    WitnessGfx::Owner graphics_witness;
    BufferCache buffer_cache;
    QueryCacheRuntime query_cache_runtime;
    QueryCache query_cache;
    /// Guest occlusion counter epoch (Nx2Perf occl_* counters): enabled since the last guest
    /// reset, and reported since.
    bool occlusion_epoch_open{};
    bool occlusion_epoch_reported{};
    /// A guest Z-pass report since its last reset (async shader building: counted draws wait).
    bool zpass_reported_since_reset{};
    PipelineCache pipeline_cache;

    /// Without `wait`, gives up when another thread holds a cache lock (the writes stay queued).
    void ApplyDeferredCpuWrites(bool wait);
    /// Guest CPU writes whose cache invalidation the GPU thread applies (Nx2DeferCpuWrites).
    std::mutex deferred_cpu_write_mutex;
    std::vector<std::pair<DAddr, u64>> deferred_cpu_writes;
    std::atomic<bool> has_deferred_cpu_writes{false};
    AccelerateDMA accelerate_dma;
    FenceManager fence_manager;
    /// WaitQueryWrites timed out waiting for this fence: reads go unwaited until it is released
    /// (GPU thread, or the split front with it drained).
    std::optional<u32> occl_wait_stuck_seq;
    u32 occl_wait_timeouts = 0;

    boost::container::static_vector<u32, MAX_IMAGE_VIEWS> image_view_indices;
    std::array<VideoCommon::ImageViewId, MAX_IMAGE_VIEWS> image_view_ids;
    boost::container::static_vector<VkSampler, MAX_TEXTURES> sampler_handles;

    u32 draw_counter = 0;
    /// Draws (FlushWork) since the last EndCommandEpoch.
    bool draws_since_epoch = false;
};

} // namespace Vulkan
