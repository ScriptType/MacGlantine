// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "video_core/nx2_upcensus.h"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/closest_uses.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_held_words.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_same_bytes.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"

#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/texture_cache/util.h"

namespace Vulkan {
namespace {
VkBufferCopy MakeBufferCopy(const VideoCommon::BufferCopy& copy) {
    return VkBufferCopy{
        .srcOffset = copy.src_offset,
        .dstOffset = copy.dst_offset,
        .size = copy.size,
    };
}

VkIndexType IndexTypeFromNumElements(u32 num_elements) {
    if (num_elements <= 0xffff) {
        return VK_INDEX_TYPE_UINT16;
    }
    return VK_INDEX_TYPE_UINT32;
}

size_t BytesPerIndex(VkIndexType index_type) {
    switch (index_type) {
    case VK_INDEX_TYPE_UINT16:
        return 2;
    case VK_INDEX_TYPE_UINT32:
        return 4;
    default:
        ASSERT_MSG(false, "Invalid index type={}", index_type);
        return 2;
    }
}

/// Widens guest 8-bit indices; 0xFF becomes the host restart index only while restart is on.
template <typename T>
void WidenU8Indices(std::span<const u8> src, u8* dst, bool restart) {
    const T restart_index = restart ? (std::numeric_limits<T>::max)() : T{0xFF};
    for (size_t i = 0; i < src.size(); ++i) {
        const T index = src[i] == 0xFF ? restart_index : T{src[i]};
        std::memcpy(dst + i * sizeof(T), &index, sizeof(T));
    }
}

/// Assembles a guest triangle list or strip into a list whose triangles start at the guest's last
/// vertex (cyclic rotation, winding kept), so first-vertex provoking picks the vertex the guest's
/// last-vertex provoking would. Restart indices end the current primitive. Returns indices written.
template <typename In, typename Out>
u32 RotateFlatIndices(std::span<const u8> src, u8* dst, bool strip, bool restart) {
    const size_t count = src.size() / sizeof(In);
    std::array<In, 2> prev{};
    u32 pending = 0;
    u32 odd = 0;
    u32 written = 0;
    const auto emit = [&](In a, In b, In c) {
        const std::array<Out, 3> tri{static_cast<Out>(a), static_cast<Out>(b), static_cast<Out>(c)};
        std::memcpy(dst + size_t{written} * sizeof(Out), tri.data(), sizeof(tri));
        written += 3;
    };
    for (size_t i = 0; i < count; ++i) {
        In index;
        std::memcpy(&index, src.data() + i * sizeof(In), sizeof(In));
        if (restart && index == (std::numeric_limits<In>::max)()) {
            pending = 0;
            odd = 0;
            continue;
        }
        if (pending < 2) {
            prev[pending++] = index;
            continue;
        }
        if (!strip) {
            emit(index, prev[0], prev[1]);
            pending = 0;
            continue;
        }
        // Strip triangle k is (k, k+1, k+2) when k is even and (k+1, k, k+2) when odd.
        if (odd) {
            emit(index, prev[1], prev[0]);
        } else {
            emit(index, prev[0], prev[1]);
        }
        prev = {prev[1], index};
        odd ^= 1;
    }
    return written;
}

/// QuadIndexedPass on the CPU (vulkan_quad_indexed.comp, base 0): each quad (4 indices) becomes
/// triangles (0, 1, 2) and (0, 2, 3), each quad strip step (2 indices) (0, 3, 1) and (0, 2, 3), as
/// 32-bit indices, the guest values unchanged (no restart index mapping, as the shader). Indices
/// past the last whole primitive are not read. Returns indices written.
template <typename In>
u32 ExpandQuadIndices(std::span<const u8> src, u8* dst, bool strip) {
    static constexpr std::array<size_t, 6> quads{0, 1, 2, 0, 2, 3};
    static constexpr std::array<size_t, 6> quad_strip{0, 3, 1, 0, 2, 3};
    const size_t count = src.size() / sizeof(In);
    const size_t primitives = strip ? (count >= 2 ? (count - 2) / 2 : 0) : count / 4;
    const auto& swizzle = strip ? quad_strip : quads;
    const size_t step = strip ? 2 : 4;
    for (size_t primitive = 0; primitive < primitives; ++primitive) {
        std::array<u32, 6> out;
        for (size_t vertex = 0; vertex < out.size(); ++vertex) {
            In index;
            std::memcpy(&index, src.data() + (primitive * step + swizzle[vertex]) * sizeof(In),
                        sizeof(In));
            out[vertex] = index;
        }
        std::memcpy(dst + primitive * sizeof(out), out.data(), sizeof(out));
    }
    return static_cast<u32>(primitives * 6);
}

#if defined(__aarch64__)
/// Lanes of 16 index bytes whose sizeof(T)-wide index is all ones: all ones, else zero.
template <typename T>
uint8x16_t EqualsMaxIndex(uint8x16_t bytes) {
    if constexpr (sizeof(T) == 1) {
        return vceqq_u8(bytes, vdupq_n_u8(0xFF));
    } else if constexpr (sizeof(T) == 2) {
        return vreinterpretq_u8_u16(vceqq_u16(vreinterpretq_u16_u8(bytes), vdupq_n_u16(0xFFFF)));
    } else {
        return vreinterpretq_u8_u32(
            vceqq_u32(vreinterpretq_u32_u8(bytes), vdupq_n_u32(0xFFFFFFFFU)));
    }
}
#endif

/// Whether [data, data + size) holds T's maximum at an index boundary (offsets from data, which
/// need no alignment). 64 bytes per NEON step, a horizontal max per step for the early exit.
template <typename T>
bool HasMaxIndex(const u8* data, size_t size) {
    size_t offset = 0;
#if defined(__aarch64__)
    for (; offset + 64 <= size; offset += 64) {
        const uint8x16_t a = EqualsMaxIndex<T>(vld1q_u8(data + offset));
        const uint8x16_t b = EqualsMaxIndex<T>(vld1q_u8(data + offset + 16));
        const uint8x16_t c = EqualsMaxIndex<T>(vld1q_u8(data + offset + 32));
        const uint8x16_t d = EqualsMaxIndex<T>(vld1q_u8(data + offset + 48));
        const uint8x16_t any = vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d));
        if (vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0) {
            return true;
        }
    }
    for (; offset + 16 <= size; offset += 16) {
        if (vmaxvq_u32(vreinterpretq_u32_u8(EqualsMaxIndex<T>(vld1q_u8(data + offset)))) != 0) {
            return true;
        }
    }
#endif
    for (; offset + sizeof(T) <= size; offset += sizeof(T)) {
        T index;
        std::memcpy(&index, data + offset, sizeof(T));
        if (index == (std::numeric_limits<T>::max)()) {
            return true;
        }
    }
    return false;
}

vk::Buffer CreateBuffer(const Device& device, const MemoryAllocator& memory_allocator, u64 size,
                        VkDeviceSize sparse_alignment) {
    VkBufferUsageFlags flags =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (device.IsExtTransformFeedbackSupported()) {
        flags |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsExtConditionalRendering()) {
        flags |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    const VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = flags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (sparse_alignment > 1) {
        return memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal, sparse_alignment);
    }
    // Mapped readback: on unified coherent memory the cache buffers are host-visible, so the
    // CPU reads GPU results directly (no staging copies).
    const auto usage =
        device.HasUnifiedCoherentMemory() ? MemoryUsage::Stream : MemoryUsage::DeviceLocal;
    return memory_allocator.CreateBuffer(buffer_ci, usage);
}
} // Anonymous namespace

bool HasListRestartMarker(std::span<const u8> indices,
                          Tegra::Engines::Maxwell3D::Regs::IndexFormat format) {
    using IndexFormat = Tegra::Engines::Maxwell3D::Regs::IndexFormat;
    switch (format) {
    case IndexFormat::UnsignedByte:
        return HasMaxIndex<u8>(indices.data(), indices.size());
    case IndexFormat::UnsignedShort:
        return HasMaxIndex<u16>(indices.data(), indices.size());
    case IndexFormat::UnsignedInt:
        return HasMaxIndex<u32>(indices.data(), indices.size());
    }
    return true; // unknown format: unprovable, restart stays on
}

Buffer::Buffer(BufferCacheRuntime& runtime, VideoCommon::NullBufferParams null_params)
    : VideoCommon::BufferBase(null_params), scheduler{&runtime.scheduler}, tracker{4096} {
    if (runtime.device.HasNullDescriptor()) {
        return;
    }
    device = &runtime.device;
    buffer = runtime.CreateNullBuffer();
    is_null = true;
    if (device->IsBufferDeviceAddressSupported()) {
        device_address = device->GetLogical().GetBufferDeviceAddress(*buffer);
    }
}

Buffer::Buffer(BufferCacheRuntime& runtime, DAddr cpu_addr_, u64 size_bytes_,
               bool sparse_compatible_)
    : VideoCommon::BufferBase(cpu_addr_, size_bytes_), device{&runtime.device},
      scheduler{&runtime.scheduler},
      buffer{CreateBuffer(*device, runtime.memory_allocator, SizeBytes(),
                          runtime.SparseAlignmentFor(sparse_compatible_))},
      tracker{SizeBytes()} {
    sparse_compatible = sparse_compatible_;
    if (runtime.device.HasDebuggingToolAttached()) {
        buffer.SetObjectNameEXT(fmt::format("Buffer {:#x}", CpuAddr()).c_str());
    }
    if (device->IsBufferDeviceAddressSupported()) {
        device_address = device->GetLogical().GetBufferDeviceAddress(*buffer);
    }
}

void Buffer::MarkUsage(u64 offset, u64 size, bool may_write) noexcept {
    tracker.Track(offset, size);
    has_usage = true;
    const u64 tick = scheduler->CurrentTick();
    last_usage_tick = tick;
    const u64 end = offset + size;
    const u64 stamp = scheduler->UseStamp();
    if (now_stamp != stamp) {
        now_stamp = stamp;
        now_uses.clear();
    }
    now_uses.emplace_back(offset, end);
    VideoCommon::CohBook::bound_proofs.Used(stamp);
    // Draws bind the same ranges again and again: grow a use of this command buffer (and kind)
    // the range touches. Newest first: this command buffer's uses were appended last (every
    // draw's bindings come here; a full scan of a long list cost MKW ~1 ms a frame).
    for (auto it = use_ranges.rbegin(); it != use_ranges.rend(); ++it) {
        UseRange& use = *it;
        if (use.tick == tick && use.may_write == may_write && use.begin <= end &&
            offset <= use.end) {
            if (use.stamp != stamp) {
                use.was_begin = use.begin;
                use.was_end = use.end;
                use.was_stamp = use.stamp;
            }
            use.begin = (std::min)(use.begin, offset);
            use.end = (std::max)(use.end, end);
            use.stamp = stamp;
            return;
        }
    }
    if (use_ranges.size() == MaxUseRanges) {
        // One read of the GPU's progress for the whole purge.
        const Scheduler::FreeRecordedState state = scheduler->LoadFreeRecorded();
        use_ranges.erase(std::remove_if(use_ranges.begin(), use_ranges.end(),
                                        [this, &state](const UseRange& use) {
                                            return scheduler->IsFreeRecorded(state, use.tick);
                                        }),
                         use_ranges.end());
    }
#ifdef NX2_COH_DIAG
    const size_t full = use_ranges.size() == MaxUseRanges ? MaxUseRanges : 0;
    if (full != 0) {
        // Would another search for the closest two pay? How often the list is full, how often all of it is of one command buffer, and then in the order of the begins.
        using VideoCommon::Nx2Perf::Counter;
        const bool one_tick = std::ranges::all_of(use_ranges, [&](const UseRange& use) { return use.tick == use_ranges[0].tick; });
        VideoCommon::Nx2Perf::Add(Counter::UseListFull);
        VideoCommon::Nx2Perf::Add(Counter::UseListOneTick, one_tick);
        VideoCommon::Nx2Perf::Add(Counter::UseListOrdered, one_tick && std::ranges::is_sorted(use_ranges, {}, &UseRange::begin));
    }
#endif
    if (use_ranges.size() == MaxUseRanges) {
        // Still full: merge pairs conservatively (the merged use covers both ranges and the gap
        // between, at the newer tick, writing if either may) down to 3/4 full, so the next uses
        // don't each pay a purge and a merge. Each time the closest two uses of one command
        // buffer (their ticks stay exact), else two touching ones of different ones.
        VideoCommon::MergeClosestUses<MaxUseRanges>(use_ranges, MaxUseRanges * 3 / 4, [this](size_t first, size_t second) {
            UseRange& into = use_ranges[first];
            const UseRange& use = use_ranges[second];
            u64 older_lo = 0, older_hi = 0, older_stamp = 0;
            for (const UseRange* const one : {&std::as_const(into), &use}) one->Older((std::max)(into.stamp, use.stamp), older_lo, older_hi, older_stamp);
            into.was_begin = older_lo;
            into.was_end = older_hi;
            into.was_stamp = older_stamp;
            into.begin = (std::min)(into.begin, use.begin);
            into.end = (std::max)(into.end, use.end);
            into.tick = (std::max)(into.tick, use.tick);
            into.may_write = into.may_write || use.may_write;
            into.stamp = (std::max)(into.stamp, use.stamp);
            use_ranges.erase(use_ranges.begin() + second);
        });
    }
#ifdef NX2_COH_DIAG
    if (full != 0) VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::UseListMerges, full - use_ranges.size());
#endif
    if (use_ranges.size() == MaxUseRanges) {
        // Full of unfinished uses: one use covering them all, at the newest tick, writing if any
        // of them may.
        UseRange hull{offset, end, tick, may_write, stamp};
        for (const UseRange& use : use_ranges) {
            use.Older(stamp, hull.was_begin, hull.was_end, hull.was_stamp);
            hull.begin = (std::min)(hull.begin, use.begin);
            hull.end = (std::max)(hull.end, use.end);
            hull.may_write = hull.may_write || use.may_write;
        }
        use_ranges.assign(1, hull);
        return;
    }
    use_ranges.push_back({offset, end, tick, may_write, stamp});
}

void Buffer::NoteVertexBind(u64 offset, u64 size) noexcept {
    const u64 tick = scheduler->CurrentTick();
    if (vertex_tick != tick) {
        // VertexBoundNear spans this command buffer and the one before.
        const bool previous = vertex_tick + 1 == tick;
        vertex_prev_begin = previous ? vertex_begin : 0;
        vertex_prev_end = previous ? vertex_end : 0;
        vertex_tick = tick;
        vertex_begin = offset;
        vertex_end = offset + size;
        return;
    }
    vertex_begin = (std::min)(vertex_begin, offset);
    vertex_end = (std::max)(vertex_end, offset + size);
}

bool Buffer::VertexBoundNear(u64 offset, u64 size) const noexcept {
    const u64 current = scheduler->CurrentTick();
    const u64 end = offset + size;
    if (vertex_tick + 1 < current) {
        return false;
    }
    return (vertex_begin < end && offset < vertex_end) ||
           (vertex_tick == current && vertex_prev_begin < end && offset < vertex_prev_end);
}

u64 Buffer::LiveUseTick(u64 offset, u64 size, bool writes_only, bool first_only) noexcept {
    if (use_ranges.empty()) {
        return 0;
    }
    const u64 end = offset + size;
    const Scheduler::FreeRecordedState state = scheduler->LoadFreeRecorded();
    u64 tick = 0;
    for (size_t i = 0; i < use_ranges.size();) {
        const UseRange& use = use_ranges[i];
        if (scheduler->IsFreeRecorded(state, use.tick)) {
            use_ranges[i] = use_ranges.back(); // run: dropped (the list has no order)
            use_ranges.pop_back();
            continue;
        }
        if (use.begin < end && offset < use.end && (use.may_write || !writes_only)) {
            tick = (std::max)(tick, use.tick);
            if (first_only) {
                return tick;
            }
        }
        ++i;
    }
    return tick;
}

bool Buffer::UsedNow(u64 offset, u64 size) const noexcept {
    const u64 now = scheduler->UseStamp();
    return now_stamp == now && std::ranges::any_of(now_uses, [&](const auto& use) { return use.first <= offset && offset + size <= use.second; });
}

bool Buffer::UsedBefore(u64 offset, u64 size, u64 since) noexcept {
    const u64 end = offset + size, now = scheduler->UseStamp();
    const Scheduler::FreeRecordedState state = scheduler->LoadFreeRecorded();
    return std::ranges::any_of(use_ranges, [&](const UseRange& use) {
        if (scheduler->IsFreeRecorded(state, use.tick)) {
            return false;
        }
        if (use.may_write && use.stamp >= now) {
            return use.begin < end && offset < use.end;
        }
        u64 lo = 0, hi = 0, last = 0;
        use.Older(now, lo, hi, last);
        return lo < end && offset < hi && last >= since;
    });
}

void Buffer::MarkPendingTransfer(u64 offset, u64 size, u8 kind) noexcept {
    const u64 tick = scheduler->CurrentTick();
    const u64 end = offset + size;
    if (kind & PendingGpuData) {
        if (scheduler->IsFreeRecorded(pending_gpu_data_tick)) {
            pending_gpu_data.clear();
        }
        pending_gpu_data_tick = tick;
        for (PendingTransfer& pending : pending_gpu_data) {
            if (offset <= pending.end && pending.begin <= end) {
                pending.begin = (std::min)(pending.begin, offset);
                pending.end = (std::max)(pending.end, end);
                pending.kind |= kind;
                return;
            }
        }
        if (pending_gpu_data.size() == MaxPendingGpuData) {
            PendingTransfer hull{.begin = offset, .end = end, .tick = tick, .kind = kind};
            for (const PendingTransfer& pending : pending_gpu_data) {
                hull.begin = (std::min)(hull.begin, pending.begin);
                hull.end = (std::max)(hull.end, pending.end);
                hull.kind |= pending.kind;
            }
            pending_gpu_data.clear();
            pending_gpu_data.push_back(hull);
            return;
        }
        pending_gpu_data.push_back(PendingTransfer{.begin = offset, .end = end, .tick = tick, .kind = kind});
        return;
    }
    // Each upload range is pending until the GPU has run its own command buffer. One tick for
    // all of them (moved on by every new mark) and one hull of everything at 8 ranges latched: a
    // buffer written each command buffer never drained, every later write in the hull became a
    // staged in-pass copy and marked it again (title 1: ~900 in-pass copies per frame for the
    // rest of the run, about +1.3 ms of GPU). A range must therefore never take on a newer tick
    // than its own unless the list is full of ranges of different command buffers.
    pending_transfers.erase(
        std::remove_if(pending_transfers.begin(), pending_transfers.end(),
                       [this](const PendingTransfer& p) { return scheduler->IsFreeRecorded(p.tick); }),
        pending_transfers.end());
    for (PendingTransfer& pending : pending_transfers) {
        if (pending.tick == tick && offset <= pending.end && pending.begin <= end) {
            pending.begin = (std::min)(pending.begin, offset);
            pending.end = (std::max)(pending.end, end);
            pending.kind |= kind;
            return;
        }
    }
    pending_transfers.push_back(PendingTransfer{.begin = offset, .end = end, .tick = tick, .kind = kind});
    if (pending_transfers.size() <= MaxPendingTransfers) {
        return;
    }
    // Full: merge two ranges of the same command buffer, the newest one first (the closest
    // pair); ranges of different command buffers only when every range has its own.
    const u64 newest = tick;
    size_t first = 0;
    size_t second = 1;
    std::pair<u32, u64> best{~u32{0}, ~u64{0}};
    for (size_t i = 0; i < pending_transfers.size(); ++i) {
        for (size_t j = i + 1; j < pending_transfers.size(); ++j) {
            const PendingTransfer& a = pending_transfers[i];
            const PendingTransfer& b = pending_transfers[j];
            const u32 rank = a.tick != b.tick ? 2 : a.tick == newest ? 0 : 1;
            const u64 low_end = (std::min)(a.end, b.end);
            const u64 high_begin = (std::max)(a.begin, b.begin);
            const u64 gap = high_begin > low_end ? high_begin - low_end : 0;
            if (std::pair{rank, gap} < best) {
                best = {rank, gap};
                first = i;
                second = j;
            }
        }
    }
    PendingTransfer& merged = pending_transfers[first];
    const PendingTransfer& other = pending_transfers[second];
    if (merged.tick != other.tick) {
        VideoCommon::Nx2Inline::pending_tick_raises.fetch_add(1, std::memory_order_relaxed);
    }
    merged.begin = (std::min)(merged.begin, other.begin);
    merged.end = (std::max)(merged.end, other.end);
    merged.tick = (std::max)(merged.tick, other.tick);
    merged.kind |= other.kind;
    pending_transfers.erase(pending_transfers.begin() + second);
}

bool Buffer::HasPendingTransfer(u64 offset, u64 size, u8 kinds) noexcept {
    const u64 end = offset + size;
    const auto overlaps = [offset, end, kinds](const PendingTransfer& p) {
        return (p.kind & kinds) != 0 && offset < p.end && p.begin < end;
    };
    if (!pending_gpu_data.empty()) {
        if (scheduler->IsFreeRecorded(pending_gpu_data_tick)) {
            pending_gpu_data.clear();
        } else if (std::ranges::any_of(pending_gpu_data, overlaps)) {
            return true;
        }
    }
    if (pending_transfers.empty()) {
        return false;
    }
    pending_transfers.erase(
        std::remove_if(pending_transfers.begin(), pending_transfers.end(),
                       [this](const PendingTransfer& p) { return scheduler->IsFreeRecorded(p.tick); }),
        pending_transfers.end());
    return std::ranges::any_of(pending_transfers, overlaps);
}

u64 Buffer::PendingTransferTick(u64 offset, u64 size) noexcept {
    if (!HasPendingTransfer(offset, size)) {
        return 0; // also drops the finished ones
    }
    const u64 end = offset + size;
    u64 tick = 0;
    if (std::ranges::any_of(pending_gpu_data, [offset, end](const PendingTransfer& p) {
            return offset < p.end && p.begin < end;
        })) {
        tick = pending_gpu_data_tick;
    }
    for (const PendingTransfer& p : pending_transfers) {
        if (offset < p.end && p.begin < end) {
            tick = (std::max)(tick, p.tick);
        }
    }
    return tick;
}

VkBufferView Buffer::View(u32 offset, u32 size, VideoCore::Surface::PixelFormat format) {
    if (!device) {
        // Null buffer supported, return a null descriptor
        return VK_NULL_HANDLE;
    } else if (is_null) {
        // Null buffer not supported, adjust offset and size
        offset = 0;
        size = 0;
    }
    const auto it{std::ranges::find_if(views, [offset, size, format](const BufferView& view) {
        return offset == view.offset && size == view.size && format == view.format;
    })};
    if (it != views.end()) {
        return *it->handle;
    }
    views.push_back({
        .offset = offset,
        .size = size,
        .format = format,
        .handle = device->GetLogical().CreateBufferView({
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .buffer = *buffer,
            .format = MaxwellToVK::SurfaceFormat(*device, FormatType::Buffer, false, format).format,
            .offset = offset,
            .range = size,
        }),
    });
    Tegra::UpCensus::Add(Tegra::UpCensus::C::TexelViews);
    Tegra::UpCensus::Max(Tegra::UpCensus::C::TexelViewsMax, views.size());
    return *views.back().handle;
}

class QuadIndexBuffer {
public:
    QuadIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                    Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
          staging_pool{staging_pool_} {}

    virtual ~QuadIndexBuffer() = default;

    void UpdateBuffer(u32 num_indices_) {
        if (num_indices_ <= num_indices) {
            return;
        }

        if (!scheduler.Finish()) [[unlikely]] {
            return;
        }

        num_indices = num_indices_;
        index_type = IndexTypeFromNumElements(num_indices);

        const u32 num_quads = GetQuadsNum(num_indices);
        const u32 num_triangle_indices = num_quads * 6;
        const u32 num_first_offset_copies = 4;
        const size_t bytes_per_index = BytesPerIndex(index_type);
        const size_t size_bytes = num_triangle_indices * bytes_per_index * num_first_offset_copies;
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = size_bytes,
            .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffer = VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Tables, memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal));
        if (device.HasDebuggingToolAttached()) {
            buffer.SetObjectNameEXT("Quad LUT");
        }

        const bool host_visible = buffer.IsHostVisible();
        const StagingBufferRef staging = [&] {
            if (host_visible) {
                return StagingBufferRef{};
            }
            return staging_pool.Request(size_bytes, MemoryUsage::Upload);
        }();

        u8* staging_data = host_visible ? buffer.Mapped().data() : staging.mapped_span.data();
        const size_t quad_size = bytes_per_index * 6;

        for (u32 first = 0; first < num_first_offset_copies; ++first) {
            for (u32 quad = 0; quad < num_quads; ++quad) {
                MakeAndUpdateIndices(staging_data, quad_size, quad, first);
                staging_data += quad_size;
            }
        }

        if (!host_visible) {
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Upload);
            scheduler.Record([src_buffer = staging.buffer, src_offset = staging.offset,
                              dst_buffer = *buffer, size_bytes](vk::CommandBuffer cmdbuf) {
                const VkBufferCopy copy{
                    .srcOffset = src_offset,
                    .dstOffset = 0,
                    .size = size_bytes,
                };
                const VkBufferMemoryBarrier write_barrier{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = dst_buffer,
                    .offset = 0,
                    .size = size_bytes,
                };
                cmdbuf.CopyBuffer(src_buffer, dst_buffer, copy);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, write_barrier);
            });
        } else {
            buffer.Flush();
        }
    }

    void BindBuffer(u32 first) {
        const VkIndexType index_type_ = index_type;
        const size_t sub_first_offset = static_cast<size_t>(first % 4) * GetQuadsNum(num_indices);
        const size_t offset =
            (sub_first_offset + GetQuadsNum(first)) * 6ULL * BytesPerIndex(index_type);
        scheduler.Record([buffer_ = *buffer, index_type_, offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindIndexBuffer(buffer_, offset, index_type_);
        });
    }

protected:
    virtual u32 GetQuadsNum(u32 num_indices) const = 0;

    virtual void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) = 0;

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;

    vk::Buffer buffer{};
    MemoryCommit memory_commit{};
    VkIndexType index_type{};
    u32 num_indices = 0;
};

class QuadArrayIndexBuffer : public QuadIndexBuffer {
public:
    QuadArrayIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                         Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : QuadIndexBuffer(device_, memory_allocator_, scheduler_, staging_pool_) {}

    ~QuadArrayIndexBuffer() = default;

private:
    u32 GetQuadsNum(u32 num_indices_) const override {
        return num_indices_ / 4;
    }

    template <typename T>
    static std::array<T, 6> MakeIndices(u32 quad, u32 first) {
        std::array<T, 6> indices{0, 1, 2, 0, 2, 3};
        for (T& index : indices) {
            index = static_cast<T>(first + index + quad * 4);
        }
        return indices;
    }

    void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) override {
        switch (index_type) {
        case VK_INDEX_TYPE_UINT16:
            std::memcpy(staging_data, MakeIndices<u16>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT32:
            std::memcpy(staging_data, MakeIndices<u32>(quad, first).data(), quad_size);
            break;
        default:
            ASSERT(false);
            break;
        }
    }
};

class QuadStripIndexBuffer : public QuadIndexBuffer {
public:
    QuadStripIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                         Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : QuadIndexBuffer(device_, memory_allocator_, scheduler_, staging_pool_) {}

    ~QuadStripIndexBuffer() = default;

private:
    u32 GetQuadsNum(u32 num_indices_) const override {
        return num_indices_ >= 4 ? (num_indices_ - 2) / 2 : 0;
    }

    template <typename T>
    static std::array<T, 6> MakeIndices(u32 quad, u32 first) {
        std::array<T, 6> indices{0, 3, 1, 0, 2, 3};
        for (T& index : indices) {
            index = static_cast<T>(first + index + quad * 2);
        }
        return indices;
    }

    void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) override {
        switch (index_type) {
        case VK_INDEX_TYPE_UINT16:
            std::memcpy(staging_data, MakeIndices<u16>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT32:
            std::memcpy(staging_data, MakeIndices<u32>(quad, first).data(), quad_size);
            break;
        default:
            ASSERT(false);
            break;
        }
    }
};

namespace {
/// MESA_KK_GS_FOLD as the driver reads it; OpenLibrary has set it for this game.
bool DriverFoldsGeometry() {
    // Every word the driver takes for "on" (1, y, yes, t, true in any case) starts like this
    const char* const value = std::getenv("MESA_KK_GS_FOLD");
    return value != nullptr && *value != '\0' && std::strchr("1yYtT", *value) != nullptr;
}
} // Anonymous namespace

BufferCacheRuntime::BufferCacheRuntime(const Device& device_, MemoryAllocator& memory_allocator_,
                                       Scheduler& scheduler_, StagingBufferPool& staging_pool_,
                                       GuestDescriptorQueue& guest_descriptor_queue_,
                                       ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                                       DescriptorPool& descriptor_pool)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      staging_pool{staging_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      quad_index_pass(device, scheduler, descriptor_pool, staging_pool,
                      compute_pass_descriptor_queue),
      direct(device_, scheduler_), multi_range_buffers(device_),
      folds_geometry{DriverFoldsGeometry()} {
    // Only the host writes the upload ring: copies from it need no read tracking
    scheduler.SetHostWrittenCopySource(staging_pool.StreamBuf());
    const VkDriverIdKHR driver_id = device.GetDriverID();
    limit_dynamic_storage_buffers = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                    driver_id == VK_DRIVER_ID_ARM_PROPRIETARY;
    if (limit_dynamic_storage_buffers) {
        max_dynamic_storage_buffers = device.GetMaxDescriptorSetStorageBuffersDynamic();
    }    
    if (device.SupportsUint8Indices()) {
        uint8_pass = std::make_unique<Uint8Pass>(device, scheduler, descriptor_pool, staging_pool,
                                                 compute_pass_descriptor_queue);
    }
    quad_array_index_buffer = std::make_shared<QuadArrayIndexBuffer>(device_, memory_allocator_,
                                                                     scheduler_, staging_pool_);
    quad_strip_index_buffer = std::make_shared<QuadStripIndexBuffer>(device_, memory_allocator_,
                                                                     scheduler_, staging_pool_);
}

StagingBufferRef BufferCacheRuntime::UploadStagingBuffer(size_t size) {
    return staging_pool.Request(size, MemoryUsage::Upload);
}

StagingBufferRef BufferCacheRuntime::DownloadStagingBuffer(size_t size, bool deferred) {
    return staging_pool.Request(size, MemoryUsage::Download, deferred);
}

VkFormat BufferCacheRuntime::TexelBufferFormat(VideoCore::Surface::PixelFormat format) const {
    return MaxwellToVK::SurfaceFormat(device, FormatType::Buffer, false, format).format;
}

void BufferCacheRuntime::FreeDeferredStagingBuffer(StagingBufferRef& ref) {
    staging_pool.FreeDeferred(ref);
}

u64 BufferCacheRuntime::GetDeviceLocalMemory() const {
    return device.GetDeviceLocalMemory();
}

u64 BufferCacheRuntime::GetDeviceMemoryUsage() const {
    return device.GetDeviceMemoryUsage();
}

bool BufferCacheRuntime::CanReportMemoryUsage() const {
    return device.CanReportMemoryUsage();
}

u32 BufferCacheRuntime::GetUniformBufferAlignment() const {
    return static_cast<u32>(device.GetUniformBufferAlignment());
}

u32 BufferCacheRuntime::GetStorageBufferAlignment() const {
    return static_cast<u32>(device.GetStorageBufferAlignment());
}

void BufferCacheRuntime::TickFrame(Common::SlotVector<Buffer>& slot_buffers) noexcept {
    direct.TickFrame();
    multi_range_buffers.TickFrame(scheduler);
    while (!retired_sparse_sources.empty() &&
           scheduler.IsFreeRecorded(retired_sparse_sources.front().tick)) {
        retired_sparse_sources.pop_front();
    }
    for (auto it = slot_buffers.begin(); it != slot_buffers.end(); it++) {
        if (scheduler.IsFreeRecorded(it->LastUsageTick())) {
            it->ResetUsageTracking();
        }
    }
}

void BufferCacheRuntime::RetireSparseSource(Buffer&& buffer) {
    retired_sparse_sources.push_back({.buffer = std::move(buffer), .tick = scheduler.CurrentTick()});
}

bool BufferCacheRuntime::VerifyCleanUniform(Tegra::MaxwellDeviceMemoryManager& device_memory,
                                            size_t stage, u32 index) {
    using VideoCommon::Nx2Perf::Counter;
    const UniformStreamReuse::Slot& slot = uniform_stream_reuse.slots[stage][index];
    std::array<u8, UniformStreamReuse::MaxBytes> fresh;
    Common::Nx2Direct::BeforeGuestRead(slot.device_addr, slot.size);
    device_memory.ReadBlockUnsafe(slot.device_addr, fresh.data(), slot.size);
    if (std::memcmp(fresh.data(), slot.ref.mapped_span.data(), slot.size) == 0) {
        return true;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        size_t first = 0;
        while (fresh[first] == slot.ref.mapped_span[first]) {
            ++first;
        }
        LOG_ERROR(Render_Vulkan,
                  "cpuback verify: untagged uniform slot differs: stage={} index={} addr={:#x} "
                  "size={} first_byte={} tick={}",
                  stage, index, slot.device_addr, slot.size, first, slot.tick);
    }
    VideoCommon::UboTags::back_tags[stage] |= 1U << index;
    return false;
}

bool BufferCacheRuntime::BindSmallUniformReusing(
    Tegra::MaxwellDeviceMemoryManager& device_memory, size_t stage, u32 index,
    DAddr device_addr, u32 size, bool may_untag) {
    using VideoCommon::Nx2Perf::Counter;
    // EDEN_NX2_UBOREUSE_VERIFY=1: also read each reused range the old way and compare.
    static const bool verify = [] {
        const char* value = std::getenv("EDEN_NX2_UBOREUSE_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    if (size == 0 || size > UniformStreamReuse::MaxBytes || stage >= 5 || index >= 18) {
        return false;
    }
    UniformStreamReuse::Slot& slot = uniform_stream_reuse.slots[stage][index];
    const u64 tick = scheduler.CurrentTick();
    // EDEN_NX2_UBO_TAGS: the slot's tag goes where the bytes this call reads are the slot's
    // until the front tags it again; a slice is kept only for a range inside one device page.
    const bool one_page =
        (device_addr & Core::DEVICE_PAGEMASK) + size <= Core::DEVICE_PAGESIZE;
    const bool tags_on = VideoCommon::Nx2Perf::ubo_tags != VideoCommon::Nx2Perf::AbMode::Off;
    if (tags_on) {
        const u32 tag_bit = 1U << index;
        if (may_untag && one_page) {
            VideoCommon::UboTags::back_tags[stage] &= ~tag_bit;
        } else {
            VideoCommon::UboTags::back_tags[stage] |= tag_bit;
        }
    }
    // The previous copy of this slot is still the bytes the guest has: bind its ring slice again.
    // Nothing writes a ring slice after it was filled, and the ring hands it out again only once
    // the GPU ran the command buffer it was allocated in. Guest memory is compared here (a guest
    // CPU write to an untracked page is seen by nothing else); with EDEN_NX2_UBO_TAGS an
    // untagged slot does not get here (BindCleanUniform).
    if (slot.tick == tick && slot.device_addr == device_addr && slot.size == size && one_page) {
        Common::Nx2Direct::BeforeGuestRead(device_addr, size);
        const u8* const guest = device_memory.GetPointer<u8>(device_addr);
        if (guest != nullptr && !VideoCommon::HeldWords::In(device_addr, size) &&
            VideoCommon::SameSnapshot(guest, slot.ref.mapped_span.data(), size)) {
            if (verify) [[unlikely]] {
                std::array<u8, UniformStreamReuse::MaxBytes> fresh;
                device_memory.ReadBlockUnsafe(device_addr, fresh.data(), size);
                const bool mismatch =
                    std::memcmp(fresh.data(), slot.ref.mapped_span.data(), size) != 0;
                if (mismatch) {
                    static std::atomic<u32> logged{};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
                        LOG_ERROR(Render_Vulkan,
                                  "UBO reuse mismatch: stage={} index={} addr={:#x} size={}",
                                  stage, index, device_addr, size);
                    }
                }
            }
            scheduler.NoteDispatchBuffer(slot.ref.buffer, slot.ref.offset, size, false);
            guest_descriptor_queue.AddBuffer(slot.ref.buffer, slot.ref.device_address,
                                             static_cast<u32>(slot.ref.offset), size);
            return true;
        }
    }
    const StagingBufferRef ref = staging_pool.RequestUniform(size);
    device_memory.ReadBlockUnsafe(device_addr, ref.mapped_span.data(), size);
    slot = UniformStreamReuse::Slot{
        .ref = ref, .tick = tick, .device_addr = device_addr, .size = size};
    scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, size, false);
    guest_descriptor_queue.AddBuffer(ref.buffer, ref.device_address, static_cast<u32>(ref.offset),
                                     size);
    return true;
}

void BufferCacheRuntime::BindRootTableUniform(size_t stage, std::span<const u8> tables, u32 size,
                                              u64 version) {
    // The slot's key is no device address (bit 63): no guest range bound to bank 17 later
    // matches it (BindCleanUniform, BindSmallUniformReusing).
    static constexpr DAddr RootTableKey = DAddr{1} << 63;
    static constexpr u32 Bank = 17;
    UniformStreamReuse::Slot& slot = uniform_stream_reuse.slots[stage][Bank];
    const u64 tick = scheduler.CurrentTick();
    const DAddr key = RootTableKey | version;
    Tegra::UpCensus::Add(Tegra::UpCensus::C::RootTableBinds);
    if (slot.tick != tick || slot.device_addr != key || slot.size != size) {
        Tegra::UpCensus::Add(Tegra::UpCensus::C::RootTableStreams);
        const StagingBufferRef ref = staging_pool.RequestUniform(size);
        const size_t copied = (std::min)(size_t{size}, tables.size());
        std::memcpy(ref.mapped_span.data(), tables.data(), copied);
        std::memset(ref.mapped_span.data() + copied, 0, size - copied);
        slot = UniformStreamReuse::Slot{.ref = ref, .tick = tick, .device_addr = key, .size = size};
    }
    scheduler.NoteDispatchBuffer(slot.ref.buffer, slot.ref.offset, size, false);
    guest_descriptor_queue.AddBuffer(slot.ref.buffer, slot.ref.device_address,
                                     static_cast<u32>(slot.ref.offset), size);
}

const BufferCacheRuntime::ShadowSlot* BufferCacheRuntime::KeptShadow(DAddr device_addr,
                                                                     size_t size) const {
    const ShadowSlot& slot = shadow_slots[ShadowSlotOf(device_addr, size)];
    return slot.tick == scheduler.CurrentTick() && slot.device_addr == device_addr &&
                   slot.ref.mapped_span.size() == size
               ? &slot
               : nullptr;
}

StagingBufferRef BufferCacheRuntime::ShadowUpload(
    std::span<const u8> bytes, DAddr device_addr,
    VideoCommon::CohBook::SnapshotProof& proof) {
    using VideoCommon::Nx2Perf::Counter;
    const u64 tick = scheduler.CurrentTick();
    ShadowSlot& slot = shadow_slots[ShadowSlotOf(device_addr, bytes.size())];
    std::swap(slot.proof, proof); // (either way the slot has these bytes from here on)
    // A slice of this command buffer is neither read by the GPU yet nor handed out again.
    if (slot.tick == tick && slot.device_addr == device_addr &&
        slot.ref.mapped_span.size() == bytes.size() &&
        VideoCommon::SameSnapshot(slot.ref.mapped_span.data(), bytes.data(), bytes.size())) {
        return slot.ref;
    }
    // May be bound as a uniform buffer (BindShadowBuffer).
    const StagingBufferRef ref = staging_pool.RequestUniform(bytes.size());
    std::memcpy(ref.mapped_span.data(), bytes.data(), bytes.size());
    slot.device_addr = device_addr;
    slot.tick = tick;
    slot.ref = ref;
    VideoCommon::Nx2Perf::Add(Counter::UploadShadow);
    return ref;
}

u64 BufferCacheRuntime::CurrentTick() {
    return scheduler.CurrentTick();
}

bool BufferCacheRuntime::IsFree(u64 tick) {
    return scheduler.IsFreeRecorded(tick);
}

void BufferCacheRuntime::RefreshGpuTick() {
    scheduler.GetMasterSemaphore().Refresh();
}

bool BufferCacheRuntime::Wait(u64 tick) {
    return scheduler.Wait(scheduler.RecordedTick(tick));
}

bool BufferCacheRuntime::Finish() {
    return scheduler.Finish();
}

std::span<const u8> BufferCacheRuntime::ReadBufferMapped(Buffer& buffer, u64 tick, DAddr addr,
                                                         u64 size) {
    using namespace VideoCommon::Nx2Perf;
    const auto mapped = buffer.HostReadbackMemory();
    if (mapped.empty()) {
        return {};
    }
    const ReadbackSite site = readback_site;
    // Marks and uses note CurrentTick() before their work is recorded: lift past any submit
    // that came in between (Scheduler::RecordedTick).
    tick = scheduler.RecordedTick(tick);
    const u64 current = scheduler.CurrentTick();
    if (!scheduler.IsFree(tick)) {
        scheduler.GetMasterSemaphore().Refresh();
    }
    if (scheduler.IsFree(tick)) {
        // Every submitted command buffer ends with a MEMORY_WRITE -> HOST_READ barrier
        // (Scheduler::SubmitExecution): once its tick is signaled, its writes are visible here.
        Readback(site, ReadbackWait::Free);
        return mapped;
    }
    if (tick < current) {
        // Submitted already: its own closing barrier makes the writes host-visible.
        const auto start = std::chrono::steady_clock::now();
        if (!scheduler.Wait(tick)) [[unlikely]] {
            return {};
        }
        const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count());
        Readback(site, ReadbackWait::Wait);
        Add(Counter::RbWaitUs, us);
        Add(Counter::RbWaitLag, current - tick);
        return mapped;
    }
    const auto start = std::chrono::steady_clock::now();
    BreakSite nx2_site{Counter::SiteRbBufferMapped};
    scheduler.RequestOutsideRenderPassOperationContext(BreakReason::Readback);
    scheduler.Record([handle = buffer.Handle()](vk::CommandBuffer cmdbuf) {
        const VkBufferMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = handle,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, nullptr, barrier, nullptr);
    });
    if (!Finish()) [[unlikely]] {
        return {};
    }
    const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count());
    Readback(site, ReadbackWait::Flush);
    Add(Counter::RbFlushUs, us);
    [[maybe_unused]] static const bool reported = [] {
        LOG_INFO(Render_Vulkan, "Using coherent mapped GPU buffers for direct CPU readback");
        return true;
    }();
    return mapped;
}

bool BufferCacheRuntime::UploadSlotAllowed(Buffer& buffer,
                                           std::span<const VideoCommon::BufferCopy> copies) {
    namespace Perf = VideoCommon::Nx2Perf;
    // A guest dispatch's uploads gain nothing: the dispatch ends the pass right after.
    if (!Perf::AbOn(Perf::rp_keep_upload) || !scheduler.IsRenderPassActive() ||
        scheduler.DispatchCaptureActive()) {
        return false;
    }
    // Sites whose bindings note a use at every draw (uniform and storage buffers): a vertex
    // buffer's draws note none while it stays bound.
    if (Perf::upload_site != Perf::UploadSite::UboGfx &&
        Perf::upload_site != Perf::UploadSite::SsboRo) {
        return false;
    }
    // Moved before the pass's draws: none of them may use the range.
    const u64 stamp = scheduler.PassSlotStamp();
    for (const VideoCommon::BufferCopy& copy : copies) {
        if (buffer.UsedSince(copy.dst_offset, copy.size, stamp)) {
            return false;
        }
        if (buffer.VertexBoundNear(copy.dst_offset, copy.size)) {
            return false;
        }
    }
    return true;
}

void BufferCacheRuntime::OrderPassDraw(const VideoCommon::PassRanges::Draw& draw,
                                       bool geometry_writes, bool samples, bool samples_target) {
    using VideoCommon::Nx2Perf::Counter;
    using Meets = VideoCommon::PassRanges::Meets;
    if (!geometry_writes) {
        return;
    }
    VideoCommon::Nx2Perf::Add(Counter::FoldWriters);
    const u64 serial = scheduler.RenderPassSerial();
    Meets meets = Meets::Nothing;
    if (!pass_ranges_on) {
        // The draws of the open pass were not noted
        pass_ranges_on = true;
        meets = serial != 0 ? Meets::Unknown : Meets::Nothing;
    } else if (serial != 0 && serial == pass_ranges_serial) {
        meets = pass_ranges.Check(draw);
        if (meets == Meets::Nothing && samples && pass_image_written) {
            meets = Meets::Own;
        }
    }
    if (meets == Meets::Nothing && samples_target) {
        // The same image, so no refresh ends the pass for it
        meets = Meets::Own;
    }
    switch (meets) {
    case Meets::Nothing:
        return;
    case Meets::Written:
        VideoCommon::Nx2Perf::Add(Counter::FoldEndWritten);
        break;
    case Meets::Read:
        VideoCommon::Nx2Perf::Add(Counter::FoldEndRead);
        break;
    case Meets::Own:
        VideoCommon::Nx2Perf::Add(Counter::FoldEndOwn);
        break;
    case Meets::Unknown:
        VideoCommon::Nx2Perf::Add(Counter::FoldEndUnknown);
        break;
    }
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
}

void BufferCacheRuntime::OrderPassReader(bool samples_target) {
    if (!scheduler.PassWroteMemory() && !samples_target) {
        return;
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FoldEndReader);
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
}

void BufferCacheRuntime::NotePassDraw(const VideoCommon::PassRanges::Draw& draw,
                                      bool writes_image) {
    if (const u64 serial = scheduler.RenderPassSerial(); serial != pass_ranges_serial) {
        pass_ranges.Begin();
        pass_ranges_serial = serial;
        pass_image_written = false;
    }
    pass_image_written |= writes_image;
    pass_ranges.Add(draw);
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FoldNoted);
}

bool BufferCacheRuntime::CanReorderUpload(Buffer& buffer,
                                          std::span<const VideoCommon::BufferCopy> copies) {
    upload_slot_ok = false;
    if (Settings::values.disable_buffer_reorder) {
        if (VideoCommon::Nx2Perf::enabled) {
            VideoCommon::Nx2Perf::reorder_refusal = VideoCommon::Nx2Perf::UploadReorderFail::Off;
        }
        return false;
    }
    // The upload command buffer runs before the main one: no use of the range may be still to
    // run (IsRangeBusy: every use, as storage and transform feedback writers lack may_write), and
    // a write already recorded there must not be overtaken, even once the uses that forced it
    // into the main one have completed. Nor may it overlap an upload already in the upload command
    // buffer: its copies have no transfer-write barrier between them (the newer bytes must win).
    // Grouped array captures (EDEN_NX2_ARRAY_CAPTURE_GROUP) rely on this for correctness: a
    // snapshot copied ahead from a cache buffer is still taken once its range is used
    // (MarkUsage), and IsRangeBusy keeps a later upload from running before that copy.
    const bool can_use_upload_cmdbuf =
        std::ranges::all_of(copies, [&](const VideoCommon::BufferCopy& copy) {
            return !buffer.IsRangeBusy(copy.dst_offset, copy.size) &&
                   !buffer.HasPendingTransfer(copy.dst_offset, copy.size);
        });
    upload_slot_ok = !can_use_upload_cmdbuf && UploadSlotAllowed(buffer, copies);
    if (!can_use_upload_cmdbuf && VideoCommon::Nx2Perf::enabled) {
        // For the pass end CopyBuffer then causes (Nx2Perf::UploadBreak).
        const bool busy = std::ranges::any_of(copies, [&](const VideoCommon::BufferCopy& copy) {
            return buffer.IsRangeBusy(copy.dst_offset, copy.size);
        });
        VideoCommon::Nx2Perf::reorder_refusal = busy ? VideoCommon::Nx2Perf::UploadReorderFail::Busy
                                                     : VideoCommon::Nx2Perf::UploadReorderFail::Pending;
    }
    return can_use_upload_cmdbuf;
}

bool BufferCacheRuntime::CopyBuffer(VkBuffer dst_buffer, VkBuffer src_buffer,
                                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                                    VideoCommon::Nx2Perf::BreakReason reason,
                                    bool can_reorder_upload) {
    // CanReorderUpload's verdict holds for this call only.
    const bool slot_ok = std::exchange(upload_slot_ok, false);
    upload_in_slot = false;
    if (dst_buffer == VK_NULL_HANDLE || src_buffer == VK_NULL_HANDLE) {
        return false;
    }

    // Measuring a popular game, this number never exceeds the specified size once data is warmed up
    boost::container::small_vector<VkBufferCopy, 8> vk_copies(copies.size());
    std::ranges::transform(copies, vk_copies.begin(), MakeBufferCopy);
    const bool reorder = src_buffer == staging_pool.StreamBuf() && can_reorder_upload;
    // Perf mode: the bytes and the reorder refusal of a pass end this copy causes, with the
    // caller's note (Nx2Perf::UploadBreak).
    VideoCommon::Nx2Perf::UploadBreakNote note{};
    const bool upload_note =
        reason == VideoCommon::Nx2Perf::BreakReason::Upload && VideoCommon::Nx2Perf::enabled;
    if (upload_note) {
        u64 bytes = 0;
        for (const VideoCommon::BufferCopy& copy : copies) {
            bytes += copy.size;
        }
        VideoCommon::Nx2Perf::UploadCopy(reorder, bytes);
        if (VideoCommon::Nx2Perf::upload_break_note.active) {
            note = VideoCommon::Nx2Perf::upload_break_note;
        }
        note.bytes = bytes;
        note.reorder = can_reorder_upload ? VideoCommon::Nx2Perf::UploadReorderFail::NotStream
                                          : VideoCommon::Nx2Perf::reorder_refusal;
        VideoCommon::Nx2Perf::reorder_refusal = VideoCommon::Nx2Perf::UploadReorderFail::NotTried;
    }
    const VideoCommon::Nx2Perf::UploadBreakScope break_note{note, upload_note};
    if (reorder) {
        scheduler.CensusSite(reason); // no RequestOutsideRenderPassOperationContext names it
        scheduler.RecordWithUploadBuffer(
            [sched = &scheduler, src_buffer, dst_buffer, vk_copies](vk::CommandBuffer) {
                sched->EnsureUploadCmdbuf().CopyBuffer(src_buffer, dst_buffer, vk_copies);
            });
        return true;
    }

    // An upload may join the last copy batch, before the guest dispatches since (no pass end,
    // no compute write barrier then).
    if (barrier && reason == VideoCommon::Nx2Perf::BreakReason::Upload &&
        scheduler.TryHoistBufferCopy(src_buffer, dst_buffer,
                                     std::span{vk_copies.data(), vk_copies.size()})) {
        return false;
    }
    // EDEN_NX2_RP_KEEP_UPLOAD: before the active pass's begin (no draw of it uses the range, and
    // its source is the staging ring, written by the host only).
    if (barrier && slot_ok && reason == VideoCommon::Nx2Perf::BreakReason::Upload &&
        scheduler.TryPassSlotCopy(src_buffer, dst_buffer,
                                  std::span{vk_copies.data(), vk_copies.size()}, true)) {
        upload_in_slot = true;
        return false;
    }
    scheduler.RequestOutsideRenderPassOperationContext(reason);
    // Copies with barriers are batched: one pre- and one post-copy barrier per batch.
    if (barrier) {
        scheduler.RecordBatchedBufferCopy(src_buffer, dst_buffer,
                                          std::span{vk_copies.data(), vk_copies.size()});
        return false;
    }
    scheduler.Record([src_buffer, dst_buffer, vk_copies](vk::CommandBuffer cmdbuf) {
        cmdbuf.CopyBuffer(src_buffer, dst_buffer, vk_copies);
    });
    return false;
}

u64 BufferCacheRuntime::UseStamp() const {
    return scheduler.UseStamp();
}

u64 BufferCacheRuntime::BookPass() const {
    return scheduler.RenderPassSerial();
}

BufferCacheRuntime::BookDoor BufferCacheRuntime::BookAtDoor() const {
    namespace Perf = VideoCommon::Nx2Perf;
    return {.in_pass = scheduler.IsRenderPassActive() || scheduler.IsClearDeferred(),
            .slot = Perf::AbOn(Perf::rp_keep_upload) && scheduler.IsRenderPassActive() && scheduler.PassSlotOpen() && !scheduler.DispatchCaptureActive(),
            .slot_stamp = scheduler.PassSlotStamp()};
}

BufferCacheRuntime::BookWay BufferCacheRuntime::BookWayOf(Buffer& buffer, u64 offset, u64 size, bool noted, const BookDoor& door) {
    if (!buffer.HasPendingTransfer(offset, size) && !buffer.UsedBefore(offset, size)) {
        if (!buffer.HostWriteMemory().empty()) {
            return BookWay::Direct;
        }
        if (!Settings::values.disable_buffer_reorder) {
            return BookWay::Ahead;
        }
    }
    if (!door.in_pass) {
        return BookWay::Main;
    }
    // (UploadSlotAllowed's questions, without the operation's own uses)
    const bool slot = door.slot && noted && !buffer.UsedBefore(offset, size, door.slot_stamp) && !buffer.VertexBoundNear(offset, size);
    return slot ? BookWay::Slot : BookWay::WouldEnd;
}

bool BufferCacheRuntime::BookCopy(Buffer& buffer, const StagingBufferRef& from, std::span<const VideoCommon::BufferCopy> copies, BookWay way, const BookDoor& door) {
    using Reason = VideoCommon::Nx2Perf::BreakReason;
    const auto pending = [&](u8 kind) {
        for (const VideoCommon::BufferCopy& copy : copies) {
            buffer.MarkPendingTransfer(copy.dst_offset, copy.size, kind);
        }
        return true;
    };
    upload_slot_ok = false;
    if (way == BookWay::Ahead && from.buffer == staging_pool.StreamBuf()) { // (else CopyBuffer takes the main one)
        (void)CopyBuffer(buffer, from.buffer, copies, true, Reason::Upload, true);
        return pending(Buffer::PendingUpload);
    }
    const bool pass_open = scheduler.IsRenderPassActive() || scheduler.IsClearDeferred();
    if (way == BookWay::Slot && pass_open) {
        boost::container::small_vector<VkBufferCopy, 8> vk_copies(copies.size());
        std::ranges::transform(copies, vk_copies.begin(), MakeBufferCopy);
        return scheduler.TryPassSlotCopy(from.buffer, buffer, std::span{vk_copies.data(), vk_copies.size()}, true) &&
               pending(Buffer::PendingUpload | Buffer::PendingInMain);
    }
    if (door.in_pass && pass_open) {
        return false;
    }
    (void)CopyBuffer(buffer, from.buffer, copies, true, Reason::Upload, false);
    PostCopyBarrier(Reason::Upload); // (as behind BindHostStageBuffers)
    return pending(Buffer::PendingUpload | Buffer::PendingInMain);
}

namespace {
void BeforeBufferCopy(vk::CommandBuffer cmdbuf) {
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, READ_BARRIER);
}

void AfterBufferCopy(vk::CommandBuffer cmdbuf) {
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                           0, WRITE_BARRIER);
}
} // Anonymous namespace

void BufferCacheRuntime::BeginSaveBatch() {
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
}

u64 BufferCacheRuntime::RecordSaveBatch(
    VkBuffer dst, std::span<const std::pair<VideoCommon::BufferCopy, VideoCommon::BufferId>> downloads,
    const Common::SlotVector<Buffer>& buffers) {
    // As in CopyBuffer, a readback consumes any permission for the next upload.
    upload_slot_ok = upload_in_slot = false;
    struct Group {
        VkBuffer src;
        size_t first, count;
    };
    boost::container::small_vector<Group, 2> groups;
    boost::container::small_vector<VkBufferCopy, 4> regions;
    regions.reserve(downloads.size());
    for (const auto& [copy, id] : downloads) {
        const VkBuffer src = buffers[id].Handle();
        if (src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE) continue; // as in CopyBuffer
        // The staging offsets increase. Require it here too: even with a bad list no two
        // regions of a command may overlap in the destination. Never fill gaps or reorder.
        if (groups.empty() || groups.back().src != src ||
            copy.dst_offset < regions.back().dstOffset ||
            copy.dst_offset - regions.back().dstOffset < regions.back().size) {
            groups.push_back({src, regions.size(), 0});
        }
        regions.push_back(MakeBufferCopy(copy));
        ++groups.back().count;
    }
    const u64 count = groups.size();
    scheduler.Record([dst, groups = std::move(groups), regions = std::move(regions)](vk::CommandBuffer cmdbuf) {
        BeforeBufferCopy(cmdbuf);
        for (const Group& group : groups) {
            cmdbuf.CopyBuffer(group.src, dst,
                              vk::Span<VkBufferCopy>(regions.data() + group.first, group.count));
        }
        AfterBufferCopy(cmdbuf);
    });
    return count;
}

void BufferCacheRuntime::PreCopyBarrier(VideoCommon::Nx2Perf::BreakReason reason) {
    scheduler.RequestOutsideRenderPassOperationContext(reason);
    scheduler.Record([](vk::CommandBuffer cmdbuf) { BeforeBufferCopy(cmdbuf); });
}

void BufferCacheRuntime::PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason reason) {
    scheduler.RequestOutsideRenderPassOperationContext(reason);
    scheduler.RecordNoAccess([](vk::CommandBuffer cmdbuf) { AfterBufferCopy(cmdbuf); });
}

void BufferCacheRuntime::ClearBuffer(VkBuffer dest_buffer, u32 offset, size_t size, u32 value,
                                     VideoCommon::Nx2Perf::BreakReason reason) {
    if (dest_buffer == VK_NULL_HANDLE) {
        return;
    }
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };

    scheduler.RequestOutsideRenderPassOperationContext(reason);
    scheduler.Record([dest_buffer, offset, size, value](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, READ_BARRIER);
        cmdbuf.FillBuffer(dest_buffer, offset, size, value);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                               0, WRITE_BARRIER);
    });
}

bool BufferCacheRuntime::BindMultiRangeStorageBuffer(u64 key, bool is_written) {
    if (multi_range_sources.empty() || multi_range_total == 0) {
        return false;
    }
    const MultiRangeRef ref = multi_range_buffers.Get(device, scheduler, memory_allocator, key,
                                                     multi_range_sources, multi_range_total);
    if (ref.handle == VK_NULL_HANDLE) {
        return false;
    }
    if (is_written && !ref.sparse) {
        return false;
    }
    if (ref.needs_gather) {
        VideoCommon::Nx2Perf::UploadSiteScope site{VideoCommon::Nx2Perf::UploadSite::MultiRange};
        PreCopyBarrier(VideoCommon::Nx2Perf::BreakReason::Upload);
        VkDeviceSize dst_offset = 0;
        for (const MultiRangeSource& source : multi_range_sources) {
            const std::array<VideoCommon::BufferCopy, 1> copy{VideoCommon::BufferCopy{
                .src_offset = u64(source.offset),
                .dst_offset = u64(dst_offset),
                .size = size_t(source.size),
            }};
            CopyBuffer(ref.handle, source.handle, copy, false, VideoCommon::Nx2Perf::BreakReason::Upload);
            dst_offset += source.size;
        }
        PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason::Upload);
        multi_range_buffers.MarkGathered(key);
    }
    // Its pages alias the cache buffers' memory: nothing exact to say about it
    scheduler.NoteDispatchUnknown();
    guest_descriptor_queue.AddBuffer(ref.handle, ref.address, 0, ref.size);
    return true;
}

void BufferCacheRuntime::BindIndexBuffer(PrimitiveTopology topology, IndexFormat index_format,
                                         u32 base_vertex, u32 num_indices, VkBuffer buffer,
                                         u32 offset, u32 size, bool restart) {
    VkIndexType vk_index_type = MaxwellToVK::IndexFormat(index_format);
    VkDeviceSize vk_offset = offset;
    VkBuffer vk_buffer = buffer;
    if (topology == PrimitiveTopology::Quads || topology == PrimitiveTopology::QuadStrip) {
        vk_index_type = VK_INDEX_TYPE_UINT32;
        std::tie(vk_buffer, vk_offset) =
            quad_index_pass.Assemble(index_format, num_indices, base_vertex, buffer, offset,
                                     topology == PrimitiveTopology::QuadStrip);
    } else if (vk_index_type == VK_INDEX_TYPE_UINT8_EXT && !device.IsExtIndexTypeUint8Supported()) {
        vk_index_type = VK_INDEX_TYPE_UINT16;
        if (uint8_pass) {
            // The draw reads from firstIndex, so convert the whole [0, first + count) range.
            std::tie(vk_buffer, vk_offset) = uint8_pass->Assemble(size, buffer, offset, restart);
        } else if (device.GetDriverID() == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
            ReserveNullBuffer();
            vk_buffer = *null_buffer;
            vk_offset = 0;
        }
    }
    if (vk_buffer == VK_NULL_HANDLE) {
        // Vulkan doesn't support null index buffers. Replace it with our own null buffer.
        ReserveNullBuffer();
        vk_buffer = *null_buffer;
    }
    scheduler.Record([vk_buffer, vk_offset, vk_index_type](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(vk_buffer, vk_offset, vk_index_type);
    });
}

std::pair<std::span<const u8>, u32> BufferCacheRuntime::BindWidenedU8IndexBuffer(PrimitiveTopology topology, bool restart,
                                                  std::span<const u8> indices) {
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::U8CpuWiden);
    // KosmicKrisp unrolls strips with restart disabled unless the indices are 32-bit
    // (requires_unroll_index_promotion), so those take 32-bit indices. Fans are always unrolled
    // there, so they stay 16-bit.
    const VkPrimitiveTopology vk_topology = MaxwellToVK::PrimitiveTopology(device, topology);
    const bool wide = !restart &&
                      (vk_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
                       vk_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    const VkIndexType index_type = wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
    const StagingBufferRef staging =
        staging_pool.Request(indices.size() * BytesPerIndex(index_type), MemoryUsage::Upload);
    if (wide) {
        WidenU8Indices<u32>(indices, staging.mapped_span.data(), restart);
    } else {
        WidenU8Indices<u16>(indices, staging.mapped_span.data(), restart);
    }
    scheduler.Record([buffer = staging.buffer, offset = staging.offset,
                      index_type](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(buffer, offset, index_type);
    });
    return {staging.mapped_span.first(indices.size() * BytesPerIndex(index_type)), static_cast<u32>(BytesPerIndex(index_type))};
}

u32 BufferCacheRuntime::BindFlatRotatedIndexBuffer(IndexFormat index_format, bool strip,
                                                   bool restart, std::span<const u8> indices) {
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FlatCpuRotate);
    const bool wide = index_format == IndexFormat::UnsignedInt;
    const VkIndexType index_type = wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
    const size_t in_size = index_format == IndexFormat::UnsignedByte ? 1 : (wide ? 4 : 2);
    const size_t max_indices = (indices.size() / in_size) * (strip ? 3 : 1);
    const StagingBufferRef staging =
        staging_pool.Request((std::max)(max_indices, size_t{3}) * BytesPerIndex(index_type),
                             MemoryUsage::Upload);
    u8* const dst = staging.mapped_span.data();
    u32 count = 0;
    switch (index_format) {
    case IndexFormat::UnsignedByte:
        count = RotateFlatIndices<u8, u16>(indices, dst, strip, restart);
        break;
    case IndexFormat::UnsignedShort:
        count = RotateFlatIndices<u16, u16>(indices, dst, strip, restart);
        break;
    case IndexFormat::UnsignedInt:
        count = RotateFlatIndices<u32, u32>(indices, dst, strip, restart);
        break;
    }
    scheduler.Record([buffer = staging.buffer, offset = staging.offset,
                      index_type](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(buffer, offset, index_type);
    });
    return count;
}

void BufferCacheRuntime::BindExpandedQuadIndexBuffer(IndexFormat index_format, bool strip,
                                                     std::span<const u8> indices) {
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QuadCpu);
    const size_t in_size = index_format == IndexFormat::UnsignedByte    ? 1
                           : index_format == IndexFormat::UnsignedShort ? 2
                                                                        : 4;
    const size_t count = indices.size() / in_size;
    const size_t primitives = strip ? (count >= 2 ? (count - 2) / 2 : 0) : count / 4;
    const StagingBufferRef staging = staging_pool.Request(
        (std::max)(primitives, size_t{1}) * 6 * sizeof(u32), MemoryUsage::Upload);
    u8* const dst = staging.mapped_span.data();
    switch (index_format) {
    case IndexFormat::UnsignedByte:
        ExpandQuadIndices<u8>(indices, dst, strip);
        break;
    case IndexFormat::UnsignedShort:
        ExpandQuadIndices<u16>(indices, dst, strip);
        break;
    case IndexFormat::UnsignedInt:
        ExpandQuadIndices<u32>(indices, dst, strip);
        break;
    }
    scheduler.Record([buffer = staging.buffer, offset = staging.offset](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(buffer, offset, VK_INDEX_TYPE_UINT32);
    });
}

void BufferCacheRuntime::BindQuadIndexBuffer(PrimitiveTopology topology, u32 first, u32 count) {
    if (count == 0) {
        ReserveNullBuffer();
        scheduler.Record([this](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindIndexBuffer(*null_buffer, 0, VK_INDEX_TYPE_UINT32);
        });
        return;
    }

    if (topology == PrimitiveTopology::Quads) {
        quad_array_index_buffer->UpdateBuffer(first + count);
        quad_array_index_buffer->BindBuffer(first);
    } else if (topology == PrimitiveTopology::QuadStrip) {
        quad_strip_index_buffer->UpdateBuffer(first + count);
        quad_strip_index_buffer->BindBuffer(first);
    }
}

void BufferCacheRuntime::BindVertexBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size, u32 stride) {
    if (index >= device.GetMaxVertexInputBindings()) {
        return;
    }
    if (device.IsExtExtendedDynamicStateSupported()) {
        scheduler.Record([index, buffer, offset, size, stride](vk::CommandBuffer cmdbuf) {
            const VkDeviceSize vk_offset = buffer != VK_NULL_HANDLE ? offset : 0;
            const VkDeviceSize vk_size = buffer != VK_NULL_HANDLE ? size : VK_WHOLE_SIZE;
            const VkDeviceSize vk_stride = stride;
            cmdbuf.BindVertexBuffers2EXT(index, 1, &buffer, &vk_offset, &vk_size, &vk_stride);
        });
    } else {
        if (!device.HasNullDescriptor() && buffer == VK_NULL_HANDLE) {
            ReserveNullBuffer();
            buffer = *null_buffer;
            offset = 0;
        }
        scheduler.Record([index, buffer, offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindVertexBuffer(index, buffer, offset);
        });
    }
}

void BufferCacheRuntime::BindVertexBuffers(VideoCommon::HostBindings<Buffer>& bindings) {
    boost::container::static_vector<VkBuffer, VideoCommon::NUM_VERTEX_BUFFERS> buffer_handles(bindings.buffers.size());
    for (u32 i = 0; i < bindings.buffers.size(); ++i) {
        auto handle = bindings.buffers[i]->Handle();
        if (handle == VK_NULL_HANDLE) {
            bindings.offsets[i] = 0;
            bindings.sizes[i] = VK_WHOLE_SIZE;
            if (!device.HasNullDescriptor()) {
                ReserveNullBuffer();
                handle = *null_buffer;
            }
        }
        buffer_handles[i] = handle;
    }
    const u32 device_max = device.GetMaxVertexInputBindings();
    const u32 min_binding = (std::min)(bindings.min_index, device_max);
    const u32 max_binding = (std::min)(bindings.max_index, device_max);
    const u32 binding_count = max_binding - min_binding;
    if (binding_count == 0) {
        return;
    }
    if (device.IsExtExtendedDynamicStateSupported()) {
        scheduler.Record([bindings_ = std::move(bindings), buffer_handles_ = std::move(buffer_handles), binding_count](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindVertexBuffers2EXT(bindings_.min_index, binding_count, buffer_handles_.data(), bindings_.offsets.data(), bindings_.sizes.data(), bindings_.strides.data());
        });
    } else {
        scheduler.Record([bindings_ = std::move(bindings), buffer_handles_ = std::move(buffer_handles), binding_count](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindVertexBuffers(bindings_.min_index, binding_count, buffer_handles_.data(), bindings_.offsets.data());
        });
    }
}

void BufferCacheRuntime::BindTransformFeedbackBuffer(u32 index, VkBuffer buffer, u32 offset,
                                                     u32 size) {
    if (!device.IsExtTransformFeedbackSupported()) {
        // Already logged in the rasterizer
        return;
    }
    if (buffer == VK_NULL_HANDLE) {
        // Vulkan doesn't support null transform feedback buffers.
        // Replace it with our own null buffer.
        ReserveNullBuffer();
        buffer = *null_buffer;
        offset = 0;
        size = 0;
    }
    scheduler.Record([index, buffer, offset, size](vk::CommandBuffer cmdbuf) {
        const VkDeviceSize vk_offset = offset;
        const VkDeviceSize vk_size = size;
        cmdbuf.BindTransformFeedbackBuffersEXT(index, 1, &buffer, &vk_offset, &vk_size);
    });
}

void BufferCacheRuntime::BindTransformFeedbackBuffers(VideoCommon::HostBindings<Buffer>& bindings) {
    if (!device.IsExtTransformFeedbackSupported()) {
        // Already logged in the rasterizer
        return;
    }
    boost::container::static_vector<VkBuffer, VideoCommon::NUM_VERTEX_BUFFERS> buffer_handles(bindings.buffers.size());
    for (u32 i = 0; i < bindings.buffers.size(); ++i) {
        auto handle = bindings.buffers[i]->Handle();
        if (handle == VK_NULL_HANDLE) {
            ReserveNullBuffer();
            handle = *null_buffer;
            bindings.offsets[i] = 0;
            bindings.sizes[i] = 0;
        }
        buffer_handles[i] = handle;
    }
    scheduler.Record([bindings_ = std::move(bindings), buffer_handles_ = std::move(buffer_handles)](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindTransformFeedbackBuffersEXT(0, u32(buffer_handles_.size()), buffer_handles_.data(), bindings_.offsets.data(), bindings_.sizes.data());
    });
}

void BufferCacheRuntime::ReserveNullBuffer() {
    if (!null_buffer) {
        null_buffer = CreateNullBuffer();
    }
}

vk::Buffer BufferCacheRuntime::CreateNullBuffer() {
    VkBufferCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = 4,
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        create_info.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        create_info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer ret = VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Tables, memory_allocator.CreateBuffer(create_info, MemoryUsage::DeviceLocal));
    if (device.HasDebuggingToolAttached()) {
        ret.SetObjectNameEXT("Null buffer");
    }

    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
    scheduler.Record([buffer = *ret](vk::CommandBuffer cmdbuf) {
        cmdbuf.FillBuffer(buffer, 0, VK_WHOLE_SIZE, 0);
    });

    return ret;
}

} // namespace Vulkan
