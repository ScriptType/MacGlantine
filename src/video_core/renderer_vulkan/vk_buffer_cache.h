// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <deque>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string_view>

#include <boost/container/small_vector.hpp>

#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/memory_tracker_base.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_direct_memory.h"
#include "video_core/renderer_vulkan/vk_multi_range_buffer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class DescriptorPool;
class Scheduler;
struct HostVertexBinding;

class BufferCacheRuntime;

class Buffer : public VideoCommon::BufferBase {
public:
    explicit Buffer(BufferCacheRuntime&, VideoCommon::NullBufferParams null_params);
    explicit Buffer(BufferCacheRuntime& runtime, VAddr cpu_addr_, u64 size_bytes_,
                    bool sparse_compatible_);

    [[nodiscard]] VkBufferView View(u32 offset, u32 size, VideoCore::Surface::PixelFormat format);

    [[nodiscard]] VkBuffer Handle() const noexcept {
        return *buffer;
    }

    [[nodiscard]] VkDeviceAddress DeviceAddress() const noexcept {
        return device_address;
    }

    [[nodiscard]] bool IsSparseCompatible() const noexcept {
        return sparse_compatible;
    }

    [[nodiscard]] vk::MemoryLocation Location() const noexcept {
        return buffer.Location();
    }

    [[nodiscard]] std::span<const u8> HostReadbackMemory() const noexcept {
        return buffer.IsHostCoherent() ? buffer.Mapped() : std::span<const u8>{};
    }

    /// Mapped memory whose CPU writes the device sees without a flush, empty otherwise.
    [[nodiscard]] std::span<u8> HostWriteMemory() noexcept {
        return buffer.IsHostCoherent() ? buffer.Mapped() : std::span<u8>{};
    }

    [[nodiscard]] bool IsRegionUsed(u64 offset, u64 size) const noexcept {
        return tracker.IsUsed(offset, size);
    }

    /// Kinds of pending transfer writes, a mask for HasPendingTransfer.
    enum PendingTransferKind : u8 {
        PendingUpload = 1 << 0,   ///< Guest bytes copied in by an upload
        PendingInMain = 1 << 1,   ///< Recorded in the main command buffer, not the upload one
        PendingGpuData = 1 << 2,  ///< GPU-produced data (query values) guest memory lacks
        PendingAny = 0xff,
    };

    /// Notes a transfer recorded to write [offset, offset + size) of the given kind, until the
    /// GPU has run the current command buffer.
    void MarkPendingTransfer(u64 offset, u64 size, u8 kind) noexcept;

    /// True when a noted transfer of one of `kinds` may still write into the range.
    [[nodiscard]] bool HasPendingTransfer(u64 offset, u64 size, u8 kinds = PendingAny) noexcept;

    /// The latest command buffer tick of a noted transfer that may still write into the range,
    /// 0 when none may.
    [[nodiscard]] u64 PendingTransferTick(u64 offset, u64 size) noexcept;

    /// A GPU use of [offset, offset + size) recorded now. `may_write`: it may write the range
    /// without a GPU-modified mark of its own (copies, clears, ObtainBuffer users); reads and
    /// marked writers (storage, texture buffers, transform feedback) pass false.
    void MarkUsage(u64 offset, u64 size, bool may_write = true) noexcept;

    void ResetUsageTracking() noexcept {
        if (has_usage) {
            tracker.Reset();
            use_ranges.clear();
            has_usage = false;
        }
    }

    /// The latest command buffer tick of a use (MarkUsage) of [offset, offset + size) that may not
    /// have run yet, 0 when none; with `writes_only`, only uses that may write it unmarked. Unlike
    /// IsRegionUsed (kept until the whole buffer is idle), each use is dropped once the GPU has
    /// run its own command buffer: a busy pool still frees ranges.
    [[nodiscard]] u64 RangeUseTick(u64 offset, u64 size, bool writes_only = false) noexcept {
        return LiveUseTick(offset, size, writes_only, false);
    }

    /// RangeUseTick (every use) without dropping the uses found to have run: inspection only
    /// (measurement counters), the use list is left as it is.
    [[nodiscard]] u64 PeekRangeUseTick(u64 offset, u64 size) const noexcept;

    /// A use of [offset, offset + size) that may not have run yet: the usage bitmap (cheap, but a
    /// set bit stays until the whole buffer is idle), confirmed by the uses by range. Reads count
    /// too: a CPU write must not change bytes a recorded or running command still reads. So do
    /// uses without may_write: storage and transform feedback writers are not tracked by it
    /// (they mark GPU-modified instead), so only every use (writes_only false) covers them.
    /// Grouped array captures (EDEN_NX2_ARRAY_CAPTURE_GROUP) rely on it for correctness: their
    /// copies ahead from cache buffers are fenced against uploads only by MarkUsage and this.
    [[nodiscard]] bool IsRangeBusy(u64 offset, u64 size) noexcept {
        return IsRegionUsed(offset, size) && LiveUseTick(offset, size, false, true) != 0;
    }

    [[nodiscard]] u64 LastUsageTick() const noexcept {
        return last_usage_tick;
    }

    /// EDEN_NX2_RP_KEEP_UPLOAD: whether a use of [offset, offset + size) was noted at use stamp
    /// `stamp` (Scheduler::UseStamp) or later: work that may be recorded after the begin of the
    /// pass whose stamp it is.
    [[nodiscard]] bool UsedSince(u64 offset, u64 size, u64 stamp) const noexcept {
        const u64 end = offset + size;
        return std::ranges::any_of(use_ranges, [&](const UseRange& use) {
            return use.stamp >= stamp && use.begin < end && offset < use.end;
        });
    }

    /// A vertex buffer binding of [offset, offset + size) was recorded. Its draws note no use while
    /// it stays bound, so the hull of the command buffer's ones stands for their uses.
    void NoteVertexBind(u64 offset, u64 size) noexcept;

    /// Whether a vertex buffer bound in the current command buffer (or the one before: a submit
    /// may come between a bind's note and its recording) may cover [offset, offset + size).
    [[nodiscard]] bool VertexBoundNear(u64 offset, u64 size) const noexcept;

    operator VkBuffer() const noexcept {
        return *buffer;
    }

private:
    /// RangeUseTick's scan, against one read of the GPU's progress; with `first_only` it stops at
    /// the first matching use (its tick). Drops the uses found to have run.
    u64 LiveUseTick(u64 offset, u64 size, bool writes_only, bool first_only) noexcept;

    struct BufferView {
        u32 offset;
        u32 size;
        VideoCore::Surface::PixelFormat format;
        vk::BufferView handle;
    };

    const Device* device{};
    Scheduler* scheduler{};
    vk::Buffer buffer;
    std::vector<BufferView> views;
    VideoCommon::UsageTracker tracker;
    VkDeviceAddress device_address{};
    u64 last_usage_tick{};
    bool has_usage{}; ///< MarkUsage ran since the last ResetUsageTracking
    struct UseRange {
        u64 begin;
        u64 end;
        u64 tick;       ///< Command buffer recording the use(s)
        bool may_write; ///< MarkUsage's may_write
        u64 stamp;      ///< Latest Scheduler::UseStamp of the use(s)
    };
    /// NoteVertexBind: hull of the vertex buffer bindings of command buffer vertex_tick, and of
    /// the one before it (empty if none).
    u64 vertex_tick{};
    u64 vertex_begin{};
    u64 vertex_end{};
    u64 vertex_prev_begin{};
    u64 vertex_prev_end{};
    static constexpr size_t MaxUseRanges = 16;
    /// Uses not known run, by range (RangeUseTick); merged conservatively when full.
    boost::container::small_vector<UseRange, MaxUseRanges> use_ranges;
    struct PendingTransfer {
        u64 begin;
        u64 end;
        u64 tick; ///< Command buffer recording it: pending until the GPU has run that one
        u8 kind;
    };
    static constexpr size_t MaxPendingTransfers = 8;
    /// Uploads, each pending until the GPU has run its own command buffer.
    boost::container::small_vector<PendingTransfer, MaxPendingTransfers + 1> pending_transfers;
    /// Query values (PendingGpuData): guest memory gets them only at a later fence, which no
    /// cache-side state tracks. They stay pending until the GPU has run the command buffer of the
    /// latest of them, as all ranges did before. Only query copies renew that, never a staged
    /// upload, so they can't feed the upload ranges' latch.
    static constexpr size_t MaxPendingGpuData = 4;
    boost::container::small_vector<PendingTransfer, MaxPendingGpuData> pending_gpu_data;
    u64 pending_gpu_data_tick{};
    bool is_null{};
    bool sparse_compatible{};
};

class QuadArrayIndexBuffer;
class QuadStripIndexBuffer;

/// Whether guest indices of `format` hold the index type's maximum, the index the host restarts
/// on while restart is on (perf-v031 P1: a list draw without one draws the same with restart
/// off). `indices` holds whole indices; NEON block compare on AArch64.
[[nodiscard]] bool HasListRestartMarker(std::span<const u8> indices,
                                        Tegra::Engines::Maxwell3D::Regs::IndexFormat format);

class BufferCacheRuntime {
    friend Buffer;

    using PrimitiveTopology = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    using IndexFormat = Tegra::Engines::Maxwell3D::Regs::IndexFormat;

public:
    explicit BufferCacheRuntime(const Device& device_, MemoryAllocator& memory_manager_,
                                Scheduler& scheduler_, StagingBufferPool& staging_pool_,
                                GuestDescriptorQueue& guest_descriptor_queue,
                                ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                                DescriptorPool& descriptor_pool);

    void TickFrame(Common::SlotVector<Buffer>& slot_buffers) noexcept;

    /// A window buffer handle, as ObtainDirectRead returns it.
    using DirectBufferHandle = VkBuffer;
    /// Direct guest memory windows (direct storage buffers).
    [[nodiscard]] DirectMemory& Direct() noexcept {
        return direct;
    }

    void InitDirect(Tegra::MaxwellDeviceMemoryManager& device_memory) {
        direct.Init(device_memory);
    }

    /// Binds a direct window slice as the next storage buffer descriptor. Its hazards are keyed
    /// by host address: every window over the same bytes is one resource to the dispatch checks.
    void BindDirectStorageBuffer(const DirectMemory::Slice& slice, u32 size, bool is_written) {
        scheduler.NoteDispatchBuffer(GuestMemoryHazardKey(), slice.host, size, is_written);
        guest_descriptor_queue.AddBuffer(slice.buffer, slice.address,
                                         static_cast<u32>(slice.offset), size);
    }

    /// EDEN_NX2_GPU_CENSUS: the provable reach of the next bound storage buffer (a native one).
    void SetDispatchReach(std::optional<u64> reach) {
        scheduler.SetDispatchReach(reach);
    }

    /// EDEN_NX2_DEP_CENSUS: the device address the next bound storage buffer begins at.
    void SetDispatchDevice(u64 device_addr) noexcept {
        scheduler.SetDispatchDevice(device_addr);
    }

    /// EDEN_NX2_DEP_CENSUS: the census capture runs (the dump window, EDEN_NX2_DEP_VERIFY):
    /// the provable reaches of guessed storage sizes are worked out for it.
    [[nodiscard]] bool DepCensusCapture() const noexcept {
        return scheduler.DepCensusCapture();
    }

    /// The hazard tracking's resource for guest memory itself (no real buffer handle).
    [[nodiscard]] static VkBuffer GuestMemoryHazardKey() noexcept {
        return reinterpret_cast<VkBuffer>(uintptr_t{1});
    }

    u64 CurrentTick();

    bool IsFree(u64 tick);

    /// IsFree for many ticks against one read of the completion state (pruning lists).
    [[nodiscard]] Scheduler::FreeRecordedState LoadFreeRecorded() const noexcept {
        return scheduler.LoadFreeRecorded();
    }
    [[nodiscard]] bool IsFree(const Scheduler::FreeRecordedState& state, u64 tick) {
        return scheduler.IsFreeRecorded(state, tick);
    }

    /// Reads the GPU's progress afresh for IsFree.
    void RefreshGpuTick();

    /// BufferCache::BindHostComputeBuffers' retry after a refused storage admission: the
    /// descriptor queue's position, its rewind, and the dispatch capture begun again.
    [[nodiscard]] DescriptorUpdateEntry* DescriptorMark() const noexcept {
        return guest_descriptor_queue.Mark();
    }
    void RewindDescriptors(DescriptorUpdateEntry* mark) noexcept {
        guest_descriptor_queue.Rewind(mark);
    }
    void RestartDispatchCapture() {
        scheduler.BeginDispatchCapture();
    }

    /// A record window is open (Scheduler::OpenRecordWindow): work noted now counts for the
    /// command buffer the window's work is recorded in.
    [[nodiscard]] bool InRecordWindow() const noexcept {
        return scheduler.RecordWindowDepth() != 0;
    }

    /// Scheduler::RecordedTick: the command buffer work noted at `tick` is recorded in.
    [[nodiscard]] u64 RecordedTick(u64 tick) {
        return scheduler.RecordedTick(tick);
    }

    /// Scheduler::SubmitOwed: a park epoch ended without its submit.
    [[nodiscard]] bool SubmitOwed() const noexcept {
        return scheduler.SubmitOwed();
    }

    /// Scheduler::RequestEarlySubmit / SubmitIfRequested.
    void RequestEarlySubmit() noexcept {
        scheduler.RequestEarlySubmit();
    }
    void SubmitIfRequested() {
        scheduler.SubmitIfRequested();
    }

    [[nodiscard]] bool Wait(u64 tick);

    [[nodiscard]] bool Finish();

    /// The buffer's coherent mapping once the GPU work up to `tick` (the latest that writes the
    /// bytes to be read, BufferCache::ReadbackTick) is done and visible to the host; empty for a
    /// buffer without one. `watch_owner` (EDEN_NX2_MARK_WATCH): logged with a waited readback.
    std::span<const u8> ReadBufferMapped(Buffer& buffer, u64 tick, DAddr addr, u64 size,
                                         std::string_view watch_owner = {});

    /// EDEN_NX2_READBACK_TRACE=1: logs one readback of [addr, addr + size) (the first 20000).
    void TraceReadback(const char* what, VideoCommon::Nx2Perf::ReadbackWait wait, DAddr addr,
                       u64 size, u64 tick, u64 current, u64 us);

    u64 GetDeviceLocalMemory() const;

    u64 GetDeviceMemoryUsage() const;

    bool CanReportMemoryUsage() const;

    u32 GetUniformBufferAlignment() const;

    u32 GetStorageBufferAlignment() const;

    /// maxStorageBufferRange: the largest range of a storage buffer binding.
    u64 GetMaxStorageBufferRange() const {
        return device.GetMaxStorageBufferRange();
    }

    [[nodiscard]] StagingBufferRef UploadStagingBuffer(size_t size);

    [[nodiscard]] StagingBufferRef DownloadStagingBuffer(size_t size, bool deferred = false);

    /// EDEN_NX2_RP_KEEP_UPLOAD: whether an upload that can't go to the upload command buffer may go
    /// to the active pass's slot: the switch is on, the site notes every use, and no use of the
    /// pass (nor a vertex buffer binding) covers a destination range.
    bool UploadSlotAllowed(Buffer& buffer, std::span<const VideoCommon::BufferCopy> copies);

    /// Whether the upload may go to the upload command buffer. When not, it notes whether the
    /// CopyBuffer call that follows may put it in the active pass's slot (EDEN_NX2_RP_KEEP_UPLOAD).
    bool CanReorderUpload(Buffer& buffer, std::span<const VideoCommon::BufferCopy> copies);

    /// Whether the last CopyBuffer put its upload in the active pass's slot (EDEN_NX2_RP_KEEP_UPLOAD),
    /// which records its own post-copy barrier; resets it.
    bool TakeUploadInSlot() noexcept {
        return std::exchange(upload_in_slot, false);
    }

    void FreeDeferredStagingBuffer(StagingBufferRef& ref);

    void PreCopyBarrier(VideoCommon::Nx2Perf::BreakReason reason);

    /// Returns true when the copy went into the upload command buffer.
    bool CopyBuffer(VkBuffer dst_buffer, VkBuffer src_buffer,
                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                    VideoCommon::Nx2Perf::BreakReason reason, bool can_reorder_upload = false);

    void PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason reason);

    void ClearBuffer(VkBuffer dest_buffer, u32 offset, size_t size, u32 value,
                     VideoCommon::Nx2Perf::BreakReason reason);

    void BindIndexBuffer(PrimitiveTopology topology, IndexFormat index_format, u32 num_indices,
                         u32 base_vertex, VkBuffer buffer, u32 offset, u32 size, bool restart);

    /// Binds CPU-current guest 8-bit indices widened to 16 or 32 bits in the upload ring.
    void BindWidenedU8IndexBuffer(PrimitiveTopology topology, bool restart,
                                  std::span<const u8> indices);

    /// Binds CPU-current guest triangle (list or strip) indices as a list rotated for first-vertex
    /// provoking in place of the guest's last-vertex one. Returns the index count to draw.
    u32 BindFlatRotatedIndexBuffer(IndexFormat index_format, bool strip, bool restart,
                                   std::span<const u8> indices);

    /// Binds CPU-current guest quad (list or strip) indices expanded to a 32-bit triangle list
    /// in the upload ring, as QuadIndexedPass writes it for a draw whose first index is 0.
    /// `indices` holds at least 4 whole indices.
    void BindExpandedQuadIndexBuffer(IndexFormat index_format, bool strip,
                                     std::span<const u8> indices);

    void BindQuadIndexBuffer(PrimitiveTopology topology, u32 first, u32 count);

    void BindVertexBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size, u32 stride);

    void BindVertexBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    void BindTransformFeedbackBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size);

    void BindTransformFeedbackBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    /// Binds a small graphics uniform buffer from the upload ring: the slot's previous copy when
    /// it was made in this command buffer from the same, unchanged guest bytes, else a new copy.
    /// `may_untag`: the bytes read are what the slot shows until something the front tags
    /// changes them (false: a misaligned slot streamed over GPU-modified memory, whose download
    /// lands later with no tag).
    bool BindSmallUniformReusing(Tegra::MaxwellDeviceMemoryManager& device_memory,
                                size_t stage, u32 index, DAddr device_addr, u32 size,
                                bool may_untag);

    /// Binds the root tables' bytes as bank 17 of `stage` from the upload ring, `size` bytes
    /// (zeros past the tables): the slot's previous copy when it was made in this command buffer
    /// from the same `version` of the tables.
    void BindRootTableUniform(size_t stage, std::span<const u8> tables, u32 size, u64 version);

    /// EDEN_NX2_UBO_TAGS: binds the slot's ring slice again when it was made in this command
    /// buffer from these bytes and the front tagged no change of them since the back last
    /// compared or copied them (UboTags): no look at guest memory. False: the caller takes the
    /// ordinary path.
    [[gnu::always_inline]] bool BindCleanUniform(
        Tegra::MaxwellDeviceMemoryManager& device_memory, size_t stage, u32 index,
        DAddr device_addr, u32 size) {
        namespace Perf = VideoCommon::Nx2Perf;
        namespace UboTags = VideoCommon::UboTags;
        if (Perf::ubo_tags == Perf::AbMode::Off) {
            return false;
        }
        // Acquire: the bytes written before the count moved are read by the compare that follows.
        if (const u64 writebacks = UboTags::guest_writebacks.load(std::memory_order_acquire);
            writebacks != UboTags::back_writebacks_seen) [[unlikely]] {
            // A texture download reached guest memory: any slot's bytes may be its.
            UboTags::back_writebacks_seen = writebacks;
            UboTags::back_tags.fill(~0U);
            return false;
        }
        if (stage >= UboTags::NumStages || index >= UboTags::NumSlots ||
            ((UboTags::back_tags[stage] >> index) & 1) != 0 || !Perf::AbOn(Perf::ubo_tags)) {
            return false;
        }
        const UniformStreamReuse::Slot& slot = uniform_stream_reuse.slots[stage][index];
        if (slot.device_addr != device_addr || slot.size != size || size == 0 ||
            slot.tick != scheduler.CurrentTick()) {
            return false;
        }
        if (Perf::ubo_tags_verify && !VerifyCleanUniform(device_memory, stage, index)) [[unlikely]] {
            return false;
        }
        Perf::Add(Perf::Counter::UbsSkip);
        Perf::Add(Perf::Counter::CcUboReuseBytes, size); // copycensus: reused without a compare
        scheduler.NoteDispatchBuffer(slot.ref.buffer, slot.ref.offset, size, false);
        guest_descriptor_queue.AddBuffer(slot.ref.buffer, slot.ref.device_address,
                                         static_cast<u32>(slot.ref.offset), size);
        return true;
    }

    /// Copies guest bytes of a read-only binding into the upload ring. Within one command buffer
    /// the previous snapshot of the same address is reused when the bytes did not change.
    [[nodiscard]] StagingBufferRef ShadowUpload(std::span<const u8> bytes, DAddr device_addr);

    /// Binds a ShadowUpload slice as the next uniform or storage buffer descriptor.
    void BindShadowBuffer(const StagingBufferRef& ref, u32 size) {
        scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, size, false);
        guest_descriptor_queue.AddBuffer(ref.buffer, ref.device_address,
                                         static_cast<u32>(ref.offset), size);
    }

    /// Binds a scratch buffer whose first word is first_word as the next storage buffer
    /// descriptor. The GPU is done with it before it is handed out again.
    void BindScratchStorageBuffer(u32 size, u32 first_word) {
        const StagingBufferRef ref = staging_pool.Request(size, MemoryUsage::Upload);
        std::memcpy(ref.mapped_span.data(), &first_word, sizeof(first_word));
        scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, size, true);
        guest_descriptor_queue.AddBuffer(ref.buffer, ref.device_address, ref.offset, size);
    }

    /// BindMappedUniformBuffer, with the staging buffer and offset (for GPU copies into it).
    StagingBufferRef BindMappedUniformBufferRef(u32 size) {
        const StagingBufferRef ref = staging_pool.RequestUniform(size);
        scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, size, false);
        guest_descriptor_queue.AddBuffer(ref.buffer, ref.device_address,
                                         static_cast<u32>(ref.offset), size);
        return ref;
    }

    std::span<u8> BindMappedUniformBuffer([[maybe_unused]] size_t stage,
                                          [[maybe_unused]] u32 binding_index,
                                          u32 size) {
        const StagingBufferRef ref = staging_pool.RequestUniform(size);
        scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, size, false);
        guest_descriptor_queue.AddBuffer(ref.buffer, ref.device_address,
                                         static_cast<u32>(ref.offset), size);
        return ref.mapped_span;
    }

    [[nodiscard]] VkDeviceSize SparseAlignmentFor(bool sparse_compatible) const noexcept {
        if (!sparse_compatible || !multi_range_buffers.use_sparse) {
            return 0;
        }
        return multi_range_buffers.block_size;
    }

    [[nodiscard]] bool PrefersSparseSources() const noexcept {
        return multi_range_buffers.use_sparse;
    }

    void ResetMultiRange() noexcept {
        multi_range_sources.clear();
        multi_range_total = 0;
    }

    void PushMultiRangeSource(const Buffer& buffer, u32 offset, u32 size) {
        const vk::MemoryLocation location = buffer.Location();
        multi_range_sources.push_back(MultiRangeSource{
            .handle = buffer.Handle(),
            .memory = location.memory,
            .memory_offset = location.offset,
            .offset = offset,
            .size = size,
            .write_tick = buffer.getWriteTick(),
            .memory_type = location.memory_type,
        });
        multi_range_total += size;
    }

    bool BindMultiRangeStorageBuffer(u64 key, bool is_written);

    void InvalidateMultiRange(u64 key) {
        multi_range_buffers.Invalidate(key);
    }

    /// True when the buffer backs a sparse alias the GPU may still read: the caller hands it to
    /// RetireSparseSource instead of destroying it by frame count.
    [[nodiscard]] bool OnBufferDeleted(const Buffer& buffer) {
        return multi_range_buffers.DropOwner(scheduler, buffer.Handle());
    }

    /// Keeps a deleted buffer whose memory a sparse alias binds until the GPU has passed the tick
    /// it is retired at (upstream 107ce81036: the alias went by tick, its source by frame count).
    void RetireSparseSource(Buffer&& buffer);

    void BindUniformBuffer(const Buffer& buffer, u32 offset, u32 size) {
        scheduler.NoteDispatchBuffer(buffer.Handle(), offset, size, false);
        BindBuffer(buffer, offset, size);
    }

    void BindStorageBuffer(const Buffer& buffer, u32 offset, u32 size, bool is_written) {
        scheduler.NoteDispatchBuffer(buffer.Handle(), offset, size, is_written);
        BindBuffer(buffer, offset, size);
    }

    void BindTextureBuffer(Buffer& buffer, u32 offset, u32 size,
                           VideoCore::Surface::PixelFormat format) {
        // An unmapped texture buffer has no format (Invalid): with nullDescriptor its view is
        // the null one anyway, but any other buffer would reach MaxwellToVK::SurfaceFormat's
        // unreachable "unknown format Invalid" (upstream: Hyrule Warriors: Age of Imprisonment).
        if (format == VideoCore::Surface::PixelFormat::Invalid) {
            format = VideoCore::Surface::PixelFormat::R8_UNORM;
        }
        // Texture and image buffers share this path: taken as written
        scheduler.NoteDispatchBuffer(buffer.Handle(), offset, size, true);
        if (guest_descriptor_queue.UsesDescriptorBuffer()) {
            const VkDeviceAddress address = buffer.DeviceAddress();
            const VkFormat vk_format = address == 0 ? VK_FORMAT_UNDEFINED : TexelBufferFormat(format);
            guest_descriptor_queue.AddTexelBuffer(VK_NULL_HANDLE, address, offset, size, vk_format);
        } else {
            guest_descriptor_queue.AddTexelBuffer(buffer.View(offset, size, format));
        }
    }

    bool ShouldLimitDynamicStorageBuffers() const {
        return limit_dynamic_storage_buffers;
    }

    u32 GetMaxDynamicStorageBuffers() const {
        return max_dynamic_storage_buffers;
    }

private:
    void BindBuffer(const Buffer& buffer, u32 offset, u32 size) {
        const VkBuffer handle = buffer.Handle();
        if (handle == VK_NULL_HANDLE) {
            guest_descriptor_queue.AddBuffer(handle, 0, 0, VK_WHOLE_SIZE);
        } else {
            guest_descriptor_queue.AddBuffer(handle, buffer.DeviceAddress(), offset, size);
        }
    }

    VkFormat TexelBufferFormat(VideoCore::Surface::PixelFormat format) const;

    void ReserveNullBuffer();
    vk::Buffer CreateNullBuffer();

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    GuestDescriptorQueue& guest_descriptor_queue;

    /// CanReorderUpload's verdict for the next CopyBuffer: its upload may go to the pass slot.
    bool upload_slot_ok{};
    /// The last CopyBuffer put its upload in the pass slot (TakeUploadInSlot).
    bool upload_in_slot{};

    std::shared_ptr<QuadArrayIndexBuffer> quad_array_index_buffer;
    std::shared_ptr<QuadStripIndexBuffer> quad_strip_index_buffer;

    vk::Buffer null_buffer;

    std::unique_ptr<Uint8Pass> uint8_pass;
    QuadIndexedPass quad_index_pass;

    DirectMemory direct;

    struct RetiredSparseSource {
        Buffer buffer;
        u64 tick{};
    };
    std::deque<RetiredSparseSource> retired_sparse_sources;
    MultiRangeBufferCache multi_range_buffers;
    boost::container::small_vector<MultiRangeSource, 16> multi_range_sources;
    VkDeviceSize multi_range_total{};

    /// The last ring copy of each graphics stage's small uniform buffer slot (BindSmallUniformReusing).
    struct UniformStreamReuse {
        static constexpr u32 MaxBytes = 4096;
        struct Slot {
            StagingBufferRef ref{};
            u64 tick{};
            DAddr device_addr{};
            u32 size{};
        };
        std::array<std::array<Slot, 18>, 5> slots{};
    };
    UniformStreamReuse uniform_stream_reuse;
    /// EDEN_NX2_UBO_TAGS_VERIFY: the compare BindCleanUniform skips, made (false: the bytes
    /// differ; counted, logged, and the slot is tagged so the caller compares it again).
    bool VerifyCleanUniform(Tegra::MaxwellDeviceMemoryManager& device_memory, size_t stage,
                            u32 index);

    struct ShadowSlot {
        DAddr device_addr{};
        u64 tick{};
        StagingBufferRef ref{};
    };
    std::array<ShadowSlot, 64> shadow_slots{};

    bool limit_dynamic_storage_buffers = false;
    u32 max_dynamic_storage_buffers = (std::numeric_limits<u32>::max)();
};

struct BufferCacheParams {
    using Runtime = Vulkan::BufferCacheRuntime;
    using Buffer = Vulkan::Buffer;
    using Async_Buffer = Vulkan::StagingBufferRef;
    using MemoryTracker = VideoCommon::MemoryTrackerBase<Tegra::MaxwellDeviceMemoryManager>;

    static constexpr bool IS_OPENGL = false;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS = false;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT = false;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = false;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = false;
    static constexpr bool USE_MEMORY_MAPS = true;
    static constexpr bool SEPARATE_IMAGE_BUFFER_BINDINGS = false;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = true;
};

using BufferCache = VideoCommon::BufferCache<BufferCacheParams>;

} // namespace Vulkan
