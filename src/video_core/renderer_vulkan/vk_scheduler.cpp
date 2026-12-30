// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include <dlfcn.h>
#include <execinfo.h>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "common/nx2_mem_census.h"
#include "core/core.h"
#include "common/nx2_frame_timeline.h"
#include "common/nx2_host_fault.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"

#include "common/assert.h"
#include "common/settings.h"
#include "common/nx2_sched_class.h"
#include "common/thread.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

namespace {
// Barriers of a copy batch: before its first copy, between conflicting copies, after its last.
constexpr VkMemoryBarrier COPY_PRE_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
};
constexpr VkMemoryBarrier COPY_TRANSFER_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
};
constexpr VkMemoryBarrier COPY_POST_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
};
// A pass slot's copies (EDEN_NX2_RP_KEEP_*) before the pass's commands (draws read uploads and
// native indirect snapshots) and the host (which reads the snapshots once their tick is done).
constexpr VkMemoryBarrier PASS_SLOT_POST_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
    .dstAccessMask =
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
};
// Guest dispatch writes (storage buffers and images, indirect parameters) before later draws,
// transfers and other passes.
constexpr VkMemoryBarrier COMPUTE_POST_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                     VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
};
// Shader writes of the draws of a render pass, at its end.
constexpr VkMemoryBarrier RENDERPASS_MEMORY_BARRIER{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
};

/// Hot wait: with no chunk queued, the Vulkan worker polls for the next push for up to EDEN_NX2_WORKER_HOTWAIT_US microseconds
/// (default 100, 0..1000) before it sleeps on event_cv. It is not marked waiting meanwhile, so
/// DispatchWork only pushes (no notify, no system call). The poll: LDAXR arms the exclusive
/// monitor on the push count, WFE sleeps until a store to its line or the event stream's next
/// tick, CLREX, then the clock and the stop request (as the back's hot wait, gpu_split.cpp
/// BackHotWait); ISB steps instead of WFE when the WFE probe found no usable event stream (a
/// bare WFE could then sleep past the deadline). The sleep after it is unchanged (its predicate
/// under queue_mutex: no wake is lost).
const auto worker_hot_wait_window = std::chrono::microseconds{[] {
    const char* const text = std::getenv("EDEN_NX2_WORKER_HOTWAIT_US");
    return text != nullptr ? std::clamp(std::strtoll(text, nullptr, 10), 0LL, 1000LL) : 100LL;
}()};

/// Polls while `word` holds `idle`, for the window at most or until a
/// stop request.
void WorkerHotWait(const std::atomic<u32>& word, u32 idle, const std::stop_token& stop_token) {
    using Clock = std::chrono::steady_clock;
    if (worker_hot_wait_window.count() == 0 || word.load(std::memory_order_acquire) != idle) {
        return;
    }
    const auto start = Clock::now();
    const auto deadline = start + worker_hot_wait_window;
#if defined(__aarch64__)
    const bool wfe = VideoCommon::Nx2Perf::WfeEventStreamUsable();
#endif
    while (true) {
#if defined(__aarch64__)
        // LDAXR reads the atomic's bytes: it must be exactly that wide, lock-free.
        static_assert(sizeof(std::atomic<u32>) == sizeof(u32) &&
                      std::atomic<u32>::is_always_lock_free);
        u32 value;
        __asm__ volatile("ldaxr %w0, %1"
                         : "=r"(value)
                         : "Q"(*reinterpret_cast<const volatile u32*>(&word))
                         : "memory");
        if (value != idle) {
            __asm__ volatile("clrex" ::: "memory");
            break;
        }
        if (wfe) {
            __asm__ volatile("wfe" ::: "memory");
        } else {
            __asm__ volatile("isb" ::: "memory");
        }
        __asm__ volatile("clrex" ::: "memory");
#else
        if (word.load(std::memory_order_acquire) != idle) {
            break;
        }
        std::this_thread::yield();
#endif
        if (stop_token.stop_requested()) {
            break;
        }
        if (Clock::now() >= deadline) {
            break;
        }
    }
}

/// EDEN_NX2_HAZARD_STATS=1 (with the perf trigger, implied by EDEN_NX2_GPU_CENSUS=1):
/// hz_dispatches.
const bool hazard_stats = [] {
    const char* const value = std::getenv("EDEN_NX2_HAZARD_STATS");
    return (VideoCommon::Nx2Perf::enabled && value != nullptr && std::string_view{value} == "1") ||
           VideoCommon::GpuCensus::On();
}();

constexpr u32 COPY_CELL_SLOT_BITS = 13;
constexpr size_t COPY_CELL_SLOTS = size_t{1} << COPY_CELL_SLOT_BITS; // At most half used
constexpr u32 COPY_MAX_CELLS = static_cast<u32>(COPY_CELL_SLOTS / 2);
constexpr u32 COPY_CELL_SHIFT = 8;
constexpr u32 COPY_CELL_SIZE = 1U << COPY_CELL_SHIFT;
/// Regions over this many cells (or past 32-bit cell indices) aren't tracked: they end the
/// batch's range tracking.
constexpr VkDeviceSize COPY_MAX_REGION_CELLS = 256;
constexpr VkDeviceSize COPY_MAX_TRACKED_END = VkDeviceSize{1} << (32 + COPY_CELL_SHIFT);

bool IsLargeRegion(VkDeviceSize offset, VkDeviceSize size) {
    const VkDeviceSize end = offset + size;
    return end > COPY_MAX_TRACKED_END ||
           ((end - 1) >> COPY_CELL_SHIFT) - (offset >> COPY_CELL_SHIFT) >= COPY_MAX_REGION_CELLS;
}

/// The cells of a region (not large), and its bytes [first, last] in one of them.
struct CellSpan {
    explicit CellSpan(VkDeviceSize offset, VkDeviceSize size)
        : begin{offset}, end{offset + size}, first_cell{static_cast<u32>(offset >> COPY_CELL_SHIFT)},
          last_cell{static_cast<u32>((offset + size - 1) >> COPY_CELL_SHIFT)} {}

    u32 First(u32 index) const {
        return index == first_cell ? static_cast<u32>(begin - (u64{index} << COPY_CELL_SHIFT)) : 0;
    }

    u32 Last(u32 index) const {
        return index == last_cell ? static_cast<u32>(end - 1 - (u64{index} << COPY_CELL_SHIFT))
                                  : COPY_CELL_SIZE - 1;
    }

    VkDeviceSize begin;
    VkDeviceSize end;
    u32 first_cell;
    u32 last_cell;
};
} // Anonymous namespace

Scheduler::CopyBatchRanges::Cell& Scheduler::CopyBatchRanges::Find(VkBuffer buffer, u32 index) {
    const u64 hash = (reinterpret_cast<uintptr_t>(buffer) * 0x9E3779B97F4A7C15ULL) ^
                     (u64{index} * 0xBF58476D1CE4E5B9ULL);
    size_t slot = static_cast<size_t>(hash >> (64 - COPY_CELL_SLOT_BITS));
    while (true) {
        Cell& cell = cells[slot];
        if (cell.generation != generation || (cell.buffer == buffer && cell.index == index)) {
            return cell;
        }
        slot = (slot + 1) & (COPY_CELL_SLOTS - 1);
    }
}

void Scheduler::CopyBatchRanges::MarkCell(Cell& cell, u32 first, u32 last, u8 flags) {
    // Merge with an overlapping or adjacent interval of the same access
    const u8 access = flags & (READ | WRITE);
    for (size_t i = 0; i < cell.num_intervals; ++i) {
        Interval& interval = cell.intervals[i];
        if ((interval.flags & (READ | WRITE)) != access || interval.first > last + 1 ||
            first > interval.last + 1U) {
            continue;
        }
        interval.first = static_cast<u8>(std::min<u32>(interval.first, first));
        interval.last = static_cast<u8>(std::max<u32>(interval.last, last));
        interval.flags |= flags;
        return;
    }
    if (cell.num_intervals < MAX_INTERVALS) {
        cell.intervals[cell.num_intervals++] =
            Interval{.first = static_cast<u8>(first), .last = static_cast<u8>(last), .flags = flags};
    } else {
        cell.coarse |= access;
    }
}

bool Scheduler::CopyBatchRanges::Mark(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                                      u8 access) {
    const CellSpan span(offset, size);
    for (u32 index = span.first_cell; index <= span.last_cell; ++index) {
        Cell& cell = Find(buffer, index);
        if (cell.generation != generation) {
            if (used >= COPY_MAX_CELLS) {
                return false;
            }
            cell.buffer = buffer;
            cell.index = index;
            cell.generation = generation;
            cell.num_intervals = 0;
            cell.coarse = 0;
            ++used;
        }
        MarkCell(cell, span.First(index), span.Last(index), access);
    }
    return true;
}

bool Scheduler::CopyBatchRanges::RangeConflicts(VkBuffer buffer, VkDeviceSize offset,
                                                VkDeviceSize size, u8 access) {
    // Writes conflict with earlier reads and writes, reads with earlier writes
    const u8 mask = access == WRITE ? READ | WRITE : WRITE;
    const CellSpan span(offset, size);
    for (u32 index = span.first_cell; index <= span.last_cell; ++index) {
        const Cell& cell = Find(buffer, index);
        if (cell.generation != generation) {
            continue;
        }
        if ((cell.coarse & mask) != 0) {
            return true;
        }
        const u32 first = span.First(index);
        const u32 last = span.Last(index);
        for (size_t i = 0; i < cell.num_intervals; ++i) {
            const Interval& interval = cell.intervals[i];
            if ((interval.flags & mask) != 0 && interval.first <= last && first <= interval.last) {
                return true;
            }
        }
    }
    return false;
}

bool Scheduler::CopyBatchRanges::ConflictsOrAdd(VkBuffer src, VkBuffer dst,
                                                std::span<const VkBufferCopy> copies) {
    if (saturated) {
        return true;
    }
    for (const VkBufferCopy& copy : copies) {
        if (copy.size == 0) {
            continue;
        }
        if (dst == untracked_src) {
            return true;
        }
        const bool track_src = src != untracked_src;
        if (IsLargeRegion(copy.dstOffset, copy.size) ||
            (track_src && IsLargeRegion(copy.srcOffset, copy.size))) {
            if (used != 0) {
                return true;
            }
            saturated = true;
            continue;
        }
        if (track_src && RangeConflicts(src, copy.srcOffset, copy.size, READ)) {
            return true;
        }
        // Check and mark the destination in one pass
        const CellSpan span(copy.dstOffset, copy.size);
        for (u32 index = span.first_cell; index <= span.last_cell; ++index) {
            Cell& cell = Find(dst, index);
            const u32 first = span.First(index);
            const u32 last = span.Last(index);
            if (cell.generation == generation) {
                if (cell.coarse != 0) {
                    return true;
                }
                for (size_t i = 0; i < cell.num_intervals; ++i) {
                    const Interval& interval = cell.intervals[i];
                    if (interval.first <= last && first <= interval.last) {
                        return true;
                    }
                }
            } else if (used < COPY_MAX_CELLS) {
                cell.buffer = dst;
                cell.index = index;
                cell.generation = generation;
                cell.num_intervals = 0;
                cell.coarse = 0;
                ++used;
            } else {
                saturated = true;
                continue;
            }
            MarkCell(cell, first, last, WRITE);
        }
        if (track_src && !Mark(src, copy.srcOffset, copy.size, READ)) {
            saturated = true;
        }
    }
    return false;
}


void Scheduler::CopyBatchRanges::Add(VkBuffer src, VkBuffer dst,
                                     std::span<const VkBufferCopy> copies) {
    for (const VkBufferCopy& copy : copies) {
        if (copy.size == 0) {
            continue;
        }
        const bool track_src = src != untracked_src;
        if (dst == untracked_src || IsLargeRegion(copy.dstOffset, copy.size) ||
            (track_src && IsLargeRegion(copy.srcOffset, copy.size)) ||
            !Mark(dst, copy.dstOffset, copy.size, WRITE) ||
            (track_src && !Mark(src, copy.srcOffset, copy.size, READ))) {
            saturated = true;
            return;
        }
    }
}

void Scheduler::CopyBatchRanges::Reset() {
    if (cells.empty()) {
        cells.resize(COPY_CELL_SLOTS);
    }
    used = 0;
    saturated = false;
    if (++generation == 0) {
        for (Cell& cell : cells) {
            cell.generation = 0;
        }
        generation = 1;
    }
}

void Scheduler::RecordBatchedBufferCopy(VkBuffer src, VkBuffer dst,
                                        std::span<const VkBufferCopy> copies) {
    using VideoCommon::Nx2Perf::Counter;
    const auto record_transfer_barrier = [this] {
        FlushBatchedCopies();
        RecordWithUploadBuffer([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, COPY_TRANSFER_BARRIER);
        });
        copy_batch_ranges.Reset();
    };
    if (!copy_batch_open) {
        RecordWithUploadBuffer([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, COPY_PRE_BARRIER);
        });
        copy_batch_ranges.Reset();
        copy_batch_open = true;
        copy_batch_ranges.Add(src, dst, copies);
    } else if (copy_batch_ranges.ConflictsOrAdd(src, dst, copies)) {
        record_transfer_barrier();
        copy_batch_ranges.Add(src, dst, copies);
    }
    ++copy_batch_copies;
    for (const VkBufferCopy& copy : copies) {
        batched_copies.push_back({src, dst, copy});
    }
}

std::vector<Scheduler::BatchedCopy>* Scheduler::FlushBatchedCopies() {
    if (batched_copies.empty()) {
        return nullptr;
    }
    // The command owns the copies: TryHoistBufferCopy may add more while it waits in the chunk.
    // The worker hands the vector back once recorded; batched_copies keeps a recycled one.
    std::vector<BatchedCopy>* const recorded = TakeCopyVector();
    recorded->swap(batched_copies);
    RecordWithUploadBuffer([this, recorded](vk::CommandBuffer cmdbuf) {
        RecordBatchedCopies(cmdbuf, *recorded);
        ReturnCopyVector(recorded);
    });
    return recorded;
}

std::vector<Scheduler::BatchedCopy>* Scheduler::TakeCopyVector() {
    {
        std::scoped_lock lock{copy_vector_mutex};
        if (!copy_vector_pool.empty()) {
            std::vector<BatchedCopy>* const copies = copy_vector_pool.back().release();
            copy_vector_pool.pop_back();
            return copies;
        }
    }
    auto* const copies = new std::vector<BatchedCopy>();
    copies->reserve(16);
    return copies;
}

void Scheduler::ReturnCopyVector(std::vector<BatchedCopy>* copies) {
    copies->clear();
    std::scoped_lock lock{copy_vector_mutex};
    copy_vector_pool.emplace_back(copies);
}

void Scheduler::RecordBatchedCopies(vk::CommandBuffer cmdbuf,
                                    std::vector<BatchedCopy>& batched_copies) {
    using VideoCommon::Nx2Perf::Counter;
#ifdef NX2_COH_DIAG
    for (const BatchedCopy& copy : batched_copies) {
        VideoCommon::EntryCheck::CarriesOut(reinterpret_cast<u64>(copy.src), reinterpret_cast<u64>(copy.dst), copy.region.srcOffset,
                                            copy.region.size, copy.asked);
    }
#endif
    // No copy since the last barrier conflicts with another, so they may run in any order and
    // share one vkCmdCopyBuffer per src/dst pair (whose regions then must not overlap: they don't,
    // as overlapping writes, or reads of written bytes, conflict).
    const auto order = [](const BatchedCopy& a, const BatchedCopy& b) {
        if (a.src != b.src) {
            return std::less<VkBuffer>{}(a.src, b.src);
        }
        if (a.dst != b.dst) {
            return std::less<VkBuffer>{}(a.dst, b.dst);
        }
        return a.region.dstOffset < b.region.dstOffset;
    };
    if (!std::ranges::is_sorted(batched_copies, order)) {
        std::ranges::sort(batched_copies, order);
    }
    struct Group {
        VkBuffer src;
        VkBuffer dst;
        u32 first;
        u32 count;
    };
    // Merged regions stay at most this big: drivers may copy small regions faster (KosmicKrisp
    // copies more than 8 of at most 4 KiB with one dispatch).
    static constexpr VkDeviceSize MAX_MERGED_SIZE = 4096;
    boost::container::small_vector<VkBufferCopy, 8> regions;
    regions.reserve(batched_copies.size());
    boost::container::small_vector<Group, 2> groups;
    for (const BatchedCopy& copy : batched_copies) {
        if (groups.empty() || groups.back().src != copy.src || groups.back().dst != copy.dst) {
            groups.push_back({copy.src, copy.dst, static_cast<u32>(regions.size()), 0});
        } else {
            VkBufferCopy& last = regions.back();
            // Sorted by destination offset, and no two copies of the batch write the same bytes
            ASSERT(last.dstOffset + last.size <= copy.region.dstOffset);
            if (last.srcOffset + last.size == copy.region.srcOffset &&
                last.dstOffset + last.size == copy.region.dstOffset &&
                last.size + copy.region.size <= MAX_MERGED_SIZE) {
                last.size += copy.region.size;
                continue;
            }
        }
        regions.push_back(copy.region);
        ++groups.back().count;
    }
    VideoCommon::Nx2Perf::Add(Counter::CopyCmds, groups.size());
    for (const Group& group : groups) {
        cmdbuf.CopyBuffer(group.src, group.dst,
                          vk::Span<VkBufferCopy>(regions.data() + group.first, group.count));
    }
}

void Scheduler::CloseCopyBatch() {
    using VideoCommon::Nx2Perf::Counter;
    // Its copies since the last transfer barrier: what copy_batch_ranges describes. (None means
    // that barrier came last; earlier segments aren't in the ranges, so no slot then.)
    std::vector<BatchedCopy>* const last_segment = FlushBatchedCopies();
    const u64 flushed_seq = record_seq;
    copy_batch_open = false;
    RecordWithUploadBuffer([](vk::CommandBuffer cmdbuf) {
        // Later unbarriered copies (e.g. query result copies) must also see the batch's writes.
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               vk::PIPELINE_STAGE_GRAPHICS_COMPUTE | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, COPY_POST_BARRIER);
    });
    copy_batch_copies = 0;
    // Only the post barrier since: no DispatchWork moved the copies' chunk to the worker
    slot_seq = last_segment != nullptr && record_seq == flushed_seq + 1 ? record_seq : 0;
    slot_copies = last_segment;
    slot_dispatches = 0;
    slot_window.clear();
    CensusMark(); // a site named while the batch was open
}

void Scheduler::CensusSite(VideoCommon::Nx2Perf::BreakReason reason,
                           VideoCommon::GpuCensus::Barrier barrier, std::source_location site) {
    if (!VideoCommon::GpuCensus::On()) {
        return;
    }
    census_want = VideoCommon::GpuCensus::Intern(reason, barrier, site);
    // An open batch's copies are recorded when it closes: they keep the site that opened it.
    if (!copy_batch_open) {
        CensusMark();
    }
}

void Scheduler::CensusMark() {
    if (census_want == census_marked) {
        return;
    }
    census_marked = census_want;
    // Neither memory access nor a batch end: the hazard windows stay as they are.
    auto command = [site = census_want](vk::CommandBuffer) {
        VideoCommon::GpuCensus::SetDriverSite(site);
    };
    RecordCommand(command);
}

bool Scheduler::TryPassSlotCopy(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies,
                                bool writes_guest) {
    using VideoCommon::Nx2Perf::Counter;
    if (!PassSlotOpen()) {
        return false;
    }
    // Unordered against the slot's other copies: neither may write what the other accesses.
    if (pass_slot_ranges.ConflictsOrAdd(src, dst, copies)) {
        return false;
    }
    for (const VkBufferCopy& copy : copies) {
        pass_slot->push_back({src, dst, copy});
    }
    if (writes_guest) {
        // It runs before work recorded since the begin: as one outside a pass for the pass window.
        // The window stays open for the slot's later copies if only the slot moved it.
        const bool window = pass_window_serial == pass_slot_window;
        BumpPassWindowSerial();
        if (window) {
            pass_slot_window = pass_window_serial;
        }
    }
    return true;
}

bool Scheduler::TryHoistBufferCopy(VkBuffer src, VkBuffer dst,
                                   std::span<const VkBufferCopy> copies) {
    using VideoCommon::Nx2Perf::Counter;
    if (copy_batch_open) {
        return false;
    }
    // Only binds, barriers and guest dispatches since the slot's batch closed; its command is
    // still in the current chunk (DispatchWork bumps record_seq).
    if (slot_seq != record_seq || IsRenderPassActive() || deferred_clear.framebuffer != nullptr) {
        return false;
    }
    // Moved before those dispatches: it must neither read what one writes nor write what one
    // reads or writes.
    if (CopyConflicts(src, dst, copies, slot_window)) {
        return false;
    }
    // Recorded with the slot's copies, unordered against them (a conflicting copy is partly
    // added: the slot closes, the new batch resets the ranges).
    if (copy_batch_ranges.ConflictsOrAdd(src, dst, copies)) {
        slot_seq = 0;
        return false;
    }
    for (const VkBufferCopy& copy : copies) {
        slot_copies->push_back({src, dst, copy});
    }
    // It runs before work recorded since: as one outside a pass for the pass window.
    BumpPassWindowSerial();
    // What RequestOutsideRenderPassOperationContext would note: memory written outside a pass
    indirect_read_barrier_needed = true;
    // The pre- and post-copy barrier a batch of its own would have needed
    return true;
}

namespace {
template <typename Access, typename List>
bool OverlapsAny(const Access& access, const List& list) {
    for (const auto& other : list) {
        if (access.Overlaps(other)) {
            return true;
        }
    }
    return false;
}
} // Anonymous namespace

bool Scheduler::BarrierWindow::Conflicts(const HazardSet& later) const {
    for (const HazardAccess& write : later.writes) {
        const HazardSet& set = sets[Of(write)];
        if (OverlapsAny(write, set.writes) || OverlapsAny(write, set.reads)) {
            return true;
        }
    }
    for (const HazardAccess& read : later.reads) {
        if (OverlapsAny(read, sets[Of(read)].writes)) {
            return true;
        }
    }
    return false;
}

VideoCommon::GpuCensus::Barrier Scheduler::ReachConflict(const HazardSet& later,
                                                        const HazardSet& earlier) {
    using VideoCommon::GpuCensus::Barrier;
    bool exact = false;
    bool unproven = false;
    bool image = false;
    const auto check = [&](const HazardAccess& access, std::span<const HazardAccess> list) {
        for (const HazardAccess& other : list) {
            if (!access.Overlaps(other)) {
                continue;
            }
            if (access.image) {
                image = true;
            } else if (access.begin < other.reach_end && other.begin < access.reach_end) {
                (access.unproven || other.unproven ? unproven : exact) = true;
            }
        }
    };
    for (const HazardAccess& write : later.writes) {
        check(write, earlier.writes);
        check(write, earlier.reads);
    }
    for (const HazardAccess& read : later.reads) {
        check(read, earlier.writes);
    }
    return exact ? Barrier::Exact : unproven ? Barrier::Unproven : image ? Barrier::Image
                                                                     : Barrier::Guess;
}

bool Scheduler::CopyConflicts(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies,
                              const HazardSet& earlier) {
    const u64 src_handle = reinterpret_cast<u64>(src);
    const u64 dst_handle = reinterpret_cast<u64>(dst);
    for (const VkBufferCopy& copy : copies) {
        if (copy.size == 0) {
            continue;
        }
        // Reading what a dispatch writes, or writing what one reads or writes
        const HazardAccess read{src_handle, copy.srcOffset, copy.srcOffset + copy.size, false};
        const HazardAccess write{dst_handle, copy.dstOffset, copy.dstOffset + copy.size, false};
        if (OverlapsAny(read, earlier.writes) ||
            OverlapsAny(write, earlier.writes) ||
            OverlapsAny(write, earlier.reads)) {
            return true;
        }
    }
    return false;
}

bool Scheduler::PrepareGuestDispatch(bool indirect) {
    using VideoCommon::Nx2Perf::Counter;
    BumpPassWindowSerial();
    // A batch still open here would get a fresh slot after this dispatch's accesses are read.
    if (copy_batch_open) {
        CloseCopyBatch();
    }
    // Unbarriered dispatches (and the copy slot's) are checked pairwise: keep the windows short. A full
    // one costs a barrier no dispatch asked for: Mario Kart records ~200 small ones in a row, few of
    // which touch another's bytes, and a window of 64 accesses held about five.
    static constexpr size_t MAX_SLOT_ACCESSES = 64;
    static constexpr size_t MAX_BARRIER_ACCESSES = 192;
    if (hazard_stats) {
        VideoCommon::Nx2Perf::Add(Counter::HzDispatches);
    }
    if (indirect) {
        // Indirect parameters keep their ordering: a barrier, and nothing moves past it.
        if (VideoCommon::GpuCensus::On()) [[unlikely]] {
            VideoCommon::GpuCensus::NotePreBarrier(VideoCommon::GpuCensus::Barrier::Indirect);
            CensusSite(VideoCommon::Nx2Perf::BreakReason::GuestCompute,
                       VideoCommon::GpuCensus::Barrier::Indirect);
        }
        barrier_window_seq = 0;
        slot_seq = 0;
        return true;
    }
    const bool known = dispatch_capture.complete;
    const HazardSet& accesses = dispatch_capture.accesses;
    // Only the copy batch closed since the last other work, if its slot is still open
    if (slot_seq == record_seq) {
        if (known && slot_window.size() + accesses.size() <= MAX_SLOT_ACCESSES) {
            slot_window.Append(accesses);
            ++slot_dispatches;
        } else {
            slot_seq = 0;
        }
    }
    // The barrier is needed anyway after other work, for unknown accesses or a full window;
    // otherwise only a conflict with the unbarriered dispatches since the last one needs it.
    const bool window_open = barrier_window_seq == record_seq && known &&
                             barrier_window.size() + accesses.size() <= MAX_BARRIER_ACCESSES;
    bool free = window_open && !barrier_window.Conflicts(accesses);
#ifdef NX2_COH_DIAG
    free = DiagPair(free);
#endif
    if (VideoCommon::GpuCensus::On()) [[unlikely]] {
        using VideoCommon::GpuCensus::Barrier;
        HazardSet earlier = barrier_window.sets[0];
        earlier.Append(barrier_window.sets[1]);
        const Barrier barrier = barrier_window_seq != record_seq ? Barrier::OtherWork
                                : !known                         ? Barrier::Unknown
                                : !window_open                   ? Barrier::Full
                                : free                           ? Barrier::None
                                       : ReachConflict(accesses, earlier);
        VideoCommon::GpuCensus::NotePreBarrier(barrier);
        // The pre-barrier and the dispatch belong to this site
        CensusSite(VideoCommon::Nx2Perf::BreakReason::GuestCompute, barrier);
    }
    if (free) {
        // Only dispatches since the last pre-barrier, none accessing what this one writes or
        // writing what it accesses: it may run alongside them.
        barrier_window.Append(accesses);
        return false;
    }
    // The dispatch's pre-barrier orders everything before it: the window restarts with it.
    if (known) {
        barrier_window.Assign(accesses);
        barrier_window_seq = record_seq;
    } else {
        barrier_window_seq = 0;
    }
    return true;
}

#ifdef NX2_COH_DIAG
/// The pair decision once more, over one flat list of all accesses since the last pre-barrier. Before it the window of 64
/// accesses is replayed exactly: a longer one moves the barriers, so it can also ADD one the old one did not have. EDEN_NX2_PAIR_PLANT=N: every Nth conflict is answered "none" (hz_missed must rise).
bool Scheduler::DiagPair(bool free) {
    using VideoCommon::Nx2Perf::Counter;
    static const u32 plant = [] {
        const char* const value = std::getenv("EDEN_NX2_PAIR_PLANT");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    const HazardSet& now = dispatch_capture.accesses;
    const bool open = barrier_window_seq == record_seq && dispatch_capture.complete;
    const auto meets = [&](const HazardAccess& access, bool write) {
        return std::ranges::any_of(diag_pairs, [&](const auto& earlier) {
            const HazardAccess& other = earlier.first;
            return (write || earlier.second) && access.handle == other.handle && access.image == other.image &&
                   (std::max)(access.begin, other.begin) < (std::min)(access.end, other.end);
        });
    };
    const bool conflict = open && (std::ranges::any_of(now.reads, [&](const auto& read) { return meets(read, false); }) ||
                                   std::ranges::any_of(now.writes, [&](const auto& write) { return meets(write, true); }));
    if (open) {
        const auto met = [&](const HazardAccess& access, bool write) {
            return OverlapsAny(access, barrier_window_64.writes) || (write && OverlapsAny(access, barrier_window_64.reads));
        };
        const bool full = barrier_window_64.size() + now.size() > 64;
        const bool was_free = !full && std::ranges::none_of(now.reads, [&](const auto& read) { return met(read, false); }) &&
                              std::ranges::none_of(now.writes, [&](const auto& write) { return met(write, true); });
        if (full) {
            VideoCommon::Nx2Perf::Add(Counter::HzWindowFull64);
        }
        if (was_free != free) { // (the product's answer, before a planted one)
            VideoCommon::Nx2Perf::Add(free ? Counter::HzWindowNewlyFree : Counter::HzWindowNewlyOrdered);
        }
        if (was_free) {
            barrier_window_64.Append(now);
        } else {
            barrier_window_64.Assign(now);
        }
    } else {
        barrier_window_64.Assign(now); // (a barrier in both)
    }
    if (conflict && !free && plant != 0 && ++diag_plants % plant == 0) {
        free = true;
    }
    VideoCommon::Nx2Perf::Add(Counter::HzChecked);
    if (free && (conflict || !open)) {
        VideoCommon::Nx2Perf::Add(Counter::HzMissed);
        if (diag_missed++ < 8) {
            LOG_ERROR(Render_Vulkan, "dispatch pair MISSED: {} accesses since the last barrier", diag_pairs.size());
        }
    }
    if (!free) {
        diag_pairs.clear();
    }
    for (const HazardAccess& read : now.reads) {
        diag_pairs.emplace_back(read, false);
    }
    for (const HazardAccess& write : now.writes) {
        diag_pairs.emplace_back(write, true);
    }
    return free;
}
#endif

void Scheduler::BeginDepFast() {
    dep_fast.active = true;
    dep_fast.unknown = false;
    dep_fast.complete = false;
    dep_fast.pending = true;
    dep_fast.notes = 0;
    dep_fast.delta.clear();
}

void Scheduler::DepFastBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                              bool write) {
    ++dep_fast.notes;
    if (buffer == VK_NULL_HANDLE || size == 0) {
        return;
    }
    using VideoCommon::DepCensus::Access;
    const u64 key = reinterpret_cast<u64>(buffer);
    // The bound range, also for a guessed size: the driver's bounds checks keep every access
    // inside it (a reach worked out for the census capture is not used here)
    const u64 end = size == VK_WHOLE_SIZE ? ~u64{0} : offset + size;
    Access access{key, offset, end, end, 0, 0, Access::Buffer, write, false};
    VideoCommon::DepCensus::KeyBuffer(access);
    dep_fast.delta.push_back(access);
}

void Scheduler::DepFastImage(VkImage image, bool write, u32 level, u32 levels, u32 layer,
                             u32 layers) {
    ++dep_fast.notes;
    if (image == VK_NULL_HANDLE) {
        return;
    }
    using VideoCommon::DepCensus::Access;
    const u64 level_end = levels == ~0U ? ~u64{0} : u64{level} + levels;
    const u32 layer_end = layers == ~0U ? ~0U : layer + layers;
    dep_fast.delta.push_back({reinterpret_cast<u64>(image), level, level_end, level_end, layer,
                              layer_end, Access::Image, write, false});
}

void Scheduler::BeginDepCapture() {
    if (!dep_recording) {
        return;
    }
    dep_capture.capture = std::make_shared<VideoCommon::DepCensus::Capture>();
    dep_capture.notes = 0;
    dep_capture.unknown = false;
    dep_capture.active = true;
    dispatch_reach_set = false;
}

void Scheduler::EndDepCapture(size_t descriptor_entries) {
    if (!dep_capture.active) {
        return;
    }
    dep_capture.active = false;
    dep_capture.capture->complete = !dep_capture.unknown && dep_capture.notes == descriptor_entries;
}

void Scheduler::DepAttach(bool compute, bool sticky) {
    if (compute && dep_fast.pending) {
        // EDEN_NX2_DEP_EDGES: the dispatch's accesses (an incomplete capture: unknown)
        dep_fast.pending = false;
        dep_fast.active = false;
        auto command = [list = std::move(dep_fast.delta), complete = dep_fast.complete,
                        sticky](vk::CommandBuffer) {
            VideoCommon::DepCensus::WorkerDispatchAccesses(list, complete, sticky);
        };
        dep_fast.delta = {};
        RecordCommand(command);
    }
    if (!dep_recording || dep_capture.capture == nullptr) {
        return;
    }
    dep_capture.active = false;
    auto command = [capture = std::move(dep_capture.capture), compute,
                    sticky](vk::CommandBuffer) {
        VideoCommon::DepCensus::WorkerAttach(capture, compute, sticky);
    };
    // Neither memory access nor a batch end: the hazard windows stay as they are (CensusMark).
    RecordCommand(command);
}

void Scheduler::DepAttachBuffers(std::initializer_list<DepBuffer> buffers) {
    if (dep_fast.on) {
        // EDEN_NX2_DEP_EDGES: a helper dispatch's buffers, exactly
        std::vector<VideoCommon::DepCensus::Access> list;
        list.reserve(buffers.size());
        for (const DepBuffer& b : buffers) {
            VideoCommon::DepCensus::Access access{reinterpret_cast<u64>(b.buffer), b.begin, b.end,
                                                  b.end, 0, 0,
                                                  VideoCommon::DepCensus::Access::Buffer, b.write,
                                                  false};
            VideoCommon::DepCensus::KeyBuffer(access);
            list.push_back(access);
        }
        auto command = [list = std::move(list)](vk::CommandBuffer) {
            VideoCommon::DepCensus::WorkerDispatchAccesses(list, true, false);
        };
        RecordCommand(command);
    }
    if (!dep_recording) {
        return;
    }
    auto capture = std::make_shared<VideoCommon::DepCensus::Capture>();
    capture->complete = true;
    for (const DepBuffer& b : buffers) {
        VideoCommon::DepCensus::Access access{reinterpret_cast<u64>(b.buffer), b.begin, b.end,
                                              b.end, 0, 0, VideoCommon::DepCensus::Access::Buffer,
                                              b.write, false};
        VideoCommon::DepCensus::KeyBuffer(access);
        capture->accesses.push_back(access);
    }
    auto command = [capture](vk::CommandBuffer) {
        VideoCommon::DepCensus::WorkerAttach(capture, true, false);
    };
    RecordCommand(command);
}

void Scheduler::DepNoteBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                              bool write) {
    ++dep_capture.notes;
    if (buffer == VK_NULL_HANDLE || size == 0) {
        return;
    }
    const u64 end = size == VK_WHOLE_SIZE ? ~u64{0} : offset + size;
    u64 reach_end = end;
    bool unproven = false;
    if (dispatch_reach_set) {
        unproven = dispatch_reach_unproven;
        if (!unproven) {
            reach_end = offset + (std::min)(dispatch_reach, end - offset);
        }
    }
    VideoCommon::DepCensus::Access access{reinterpret_cast<u64>(buffer), offset, end, reach_end,
                                          0, 0, VideoCommon::DepCensus::Access::Buffer, write,
                                          unproven};
    VideoCommon::DepCensus::KeyBuffer(access);
    dep_capture.capture->accesses.push_back(access);
    // EDEN_NX2_COH_CENSUS: which descriptor this was
    dep_capture.capture->ordinals.push_back(static_cast<u16>(dep_capture.notes));
}

void Scheduler::DepNoteImage(VkImage image, bool write, u32 level, u32 levels, u32 layer,
                             u32 layers) {
    ++dep_capture.notes;
    if (image == VK_NULL_HANDLE) {
        return;
    }
    const u64 level_end = levels == ~0U ? ~u64{0} : u64{level} + levels;
    const u32 layer_end = layers == ~0U ? ~0U : layer + layers;
    dep_capture.capture->accesses.push_back({reinterpret_cast<u64>(image), level, level_end,
                                             level_end, layer, layer_end,
                                             VideoCommon::DepCensus::Access::Image, write, false});
    // EDEN_NX2_COH_CENSUS: which descriptor this was
    dep_capture.capture->ordinals.push_back(static_cast<u16>(dep_capture.notes));
}

void Scheduler::DepSetSites(const VideoCommon::CohCensus::SiteTable* sites) noexcept {
    if (dep_capture.capture) {
        dep_capture.capture->sites = sites;
    }
}

void Scheduler::CohClearMasks(const DeferredClear& dc) noexcept {
    coh_clear_mask = 0;
    coh_clear_zero_mask = 0;
    if (!VideoCommon::CohCensus::on) {
        return;
    }
    coh_clear_ops = {};
    // By image index, as RealizeDeferredClear counts its clear values
    const RenderPassKey& base = dc.framebuffer->RenderPassKeyBase();
    u32 count = 0;
    for (u32 slot = 0; slot < 8; ++slot) {
        if (base.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        const auto& color = dc.color_values[slot].color.uint32;
        coh_clear_mask |= ((dc.color_clear_mask >> slot) & 1U) << count;
        coh_clear_zero_mask |= (color[0] | color[1] | color[2] | color[3]) == 0 ? 1U << count : 0U;
        coh_clear_ops[count] = dc.coh_op[slot];
        coh_clear_values[count] = {color[0], color[1], color[2], color[3]};
        ++count;
    }
    if (base.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        coh_clear_mask |= dc.depth_stencil ? 1U << count : 0U;
        coh_clear_ops[count] = dc.coh_op[8];
    }
}

void Scheduler::CohPassMeta(const Framebuffer& framebuffer) noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on) {
        return;
    }
    try {
        std::vector<Census::PassMeta> meta;
        // Each attachment's slot and what its load op does (the images are the valid colour
        // slots in order, then depth/stencil)
        const RenderPassKey& key = framebuffer.RenderPassKeyBase();
        meta.resize(framebuffer.NumImages());
        u32 index = 0;
        for (u32 slot = 0; slot < key.color_formats.size() && index < meta.size(); ++slot) {
            if (key.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
                continue;
            }
            meta[index].code = Census::MakeSite(Census::KindAttach, 0, slot);
            ++index;
        }
        if (key.depth_format != VideoCore::Surface::PixelFormat::Invalid && index < meta.size()) {
            meta[index].code = Census::MakeSite(Census::KindAttach, 0, 8);
            meta[index].coh |= Census::COH_DEPTH;
        }
        for (u32 i = 0; i < meta.size(); ++i) {
            if (((coh_clear_mask >> i) & 1) != 0) {
                meta[i].coh |= Census::COH_CLEARED | Census::COH_CLEAR_FULL;
                // (in the block of the store above: the function's shape is the profile's. A
                // depth attachment takes a colour's words here; the oracle does not read them)
                meta[i].value = coh_clear_values[i & 7];
                meta[i].op = i < coh_clear_ops.size() ? coh_clear_ops[i] : 0U;
                if (((coh_clear_zero_mask >> i) & 1) != 0) {
                    meta[i].coh |= Census::COH_CLEAR_ZERO;
                }
            }
        }
        auto command = [meta = std::move(meta),
                        area = framebuffer.RenderArea()](vk::CommandBuffer) {
            Census::WorkerPassMeta(meta, area.width, area.height);
        };
        RecordCommand(command);
    } catch (...) {
    }
}

void Scheduler::CohDrain() noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on || !Census::HasPending()) {
        return;
    }
    try {
        // The oracle orders the commands by these notes: a buffer copy batched before one
        // is recorded before it, and none recorded later is hoisted to before it (the
        // batch's slot closes). Only with the census on.
        FlushBatchedCopies();
        slot_seq = 0;
        // ... and none joins the active pass's slot either: those run before the pass's begin,
        // which is before this note (the begin command keeps the copies already in it)
        pass_slot = nullptr;
        auto command = [events = Census::TakePending()](vk::CommandBuffer) {
            Census::WorkerEvents(events);
        };
        // Neither memory access nor a batch end, as the census captures
        RecordCommand(command);
    } catch (...) {
    }
}

void Scheduler::DepCensusTick() {
    const int tick = VideoCommon::DepCensus::RecordTick();
    if (tick == 0) {
        return;
    }
    // EDEN_NX2_DEP_EDGES: the fast capture; the census capture beside it only to verify
    if (VideoCommon::DepCensus::EdgeLevel() != 0) {
        // Ranges of guessed size count to the end of their bound range: that needs the driver's
        // bounds checks (robustBufferAccess, which this renderer enables wherever it exists)
        if (tick > 0 && !device.IsRobustBufferAccessEnabled()) {
            LOG_ERROR(Render_Vulkan,
                      "dep edges: robustBufferAccess is off, a storage access could leave its "
                      "bound range: do not use EDEN_NX2_DEP_EDGES on this device");
        }
        dep_fast.on = tick > 0;
        dep_recording = tick > 0 && VideoCommon::DepCensus::EdgesVerify();
    } else {
        dep_recording = tick > 0;
    }
    dep_capture = {};
    auto command = [start = tick > 0](vk::CommandBuffer) {
        if (start) {
            VideoCommon::DepCensus::WorkerStart();
        } else {
            VideoCommon::DepCensus::WorkerStop();
        }
    };
    RecordCommand(command);
}

void Scheduler::DepPassAttach(const Framebuffer& framebuffer) {
    CohPassMeta(framebuffer); // EDEN_NX2_COH_CENSUS
    std::vector<VideoCommon::DepCensus::Access> attachments;
    const auto& images = framebuffer.Images();
    const auto& ranges = framebuffer.ImageRanges();
    for (u32 i = 0; i < framebuffer.NumImages() && i < images.size(); ++i) {
        const VkImageSubresourceRange& r = ranges[i];
        const u64 level_end = r.levelCount == VK_REMAINING_MIP_LEVELS
                                  ? ~u64{0}
                                  : u64{r.baseMipLevel} + r.levelCount;
        const u32 layer_end = r.layerCount == VK_REMAINING_ARRAY_LAYERS
                                  ? ~0U
                                  : r.baseArrayLayer + r.layerCount;
        // Loads read and stores write: a write conflicts with every earlier access.
        attachments.push_back({reinterpret_cast<u64>(images[i]), r.baseMipLevel, level_end,
                               level_end, r.baseArrayLayer, layer_end,
                               VideoCommon::DepCensus::Access::Image, true, false});
    }
    coh_clear_mask = 0;
    coh_clear_zero_mask = 0;
    // Resolve attachments (MSAA resolve shadows) are written too, all of them
    for (const VkImage shadow : framebuffer.ResolveShadowWrites()) {
        if (shadow != VK_NULL_HANDLE) {
            attachments.push_back({reinterpret_cast<u64>(shadow), 0, ~u64{0}, ~u64{0}, 0, ~0U,
                                   VideoCommon::DepCensus::Access::Image, true, false});
        }
    }
    auto command = [list = std::move(attachments)](vk::CommandBuffer) {
        VideoCommon::DepCensus::WorkerPassAttach(list);
    };
    RecordCommand(command);
}

void Scheduler::CommandChunk::DiscardAll() {
    for (Command* command = first; command != nullptr;) {
        Command* const next = command->GetNext();
        VideoCommon::EntryCheck::Executes();
        command->~Command();
        command = next;
    }
    executing = false;
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

void Scheduler::CommandChunk::operator delete(CommandChunk* chunk,
                                              std::destroying_delete_t) noexcept {
    if (chunk->executing) {
        chunk->DiscardAll();
    }
    ::operator delete(static_cast<void*>(chunk));
}

void Scheduler::CommandChunk::ExecuteAll(vk::CommandBuffer cmdbuf) {
    auto command = first;
    executing = true;
    while (command != nullptr) {
        auto next = command->GetNext();
        first = command; // (for the destructor, should Execute throw; stores only: profiled)
        VideoCommon::EntryCheck::Executes();
        command->Execute(cmdbuf);
        command->~Command();
        command = next;
    }
    executing = false;
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

// EDEN_NX2_BREAK_SITES=1: which call sites end render passes that restart on the same
// framebuffer and area, and which end passes for BreakReason::Other. Keys hold the ending call
// site (file:line of the scheduler entry point, then return addresses as unslid vmaddrs for
// `atos -o glantine-cli`), the pass's render area and attachments, the break requests between the
// end and the restart, and the restart's call site.
struct Scheduler::BreakSiteStats {
    struct Entry {
        u64 count = 0;
        u64 draws = 0;
    };
    std::mutex mutex;
    std::unordered_map<std::string, Entry> same_prev;
    std::unordered_map<std::string, Entry> other;
    std::uintptr_t image_base = 0;
    u32 frames = 0;
    /// The active pass (or the last one): area and attachments, draws counter at its begin.
    std::string pass_desc;
    u64 pass_draws_begin = 0;
    /// The pass that ended last, until the next begins.
    bool pending = false;
    std::string pending_key;
    u64 pending_draws = 0;
    std::string between;
    u32 between_count = 0;
#ifdef NX2_COH_DIAG
    /// The active pass: OR of the draws' DiagDsBit bits, its target images (all attachments).
    u32 pass_ds_bits = 0;
    std::vector<VkImage> pass_images;
    /// Feedback ends, by the pass's draws: one may write depth/stencil (WritesDepthStencil);
    /// only the coarse mark (depth_write_enabled || stencil_enable) is set, with its reasons;
    /// no draw set either (a clear load op or a helper pass marked it). Sampled aspect.
    u64 fb_ends = 0, fb_precise = 0, fb_coarse_only = 0, fb_depth_write_no_test = 0,
        fb_stencil_no_write = 0, fb_no_ds_draw = 0;
    std::array<u64, 4> fb_aspect{};
    /// Fragment barrier windows: from the barrier through the next pass (its restart). A draw
    /// reads a target of it, none does, or the next pass has other targets.
    /// A draw's reads (CheckFeedbackLoop) count once the draw is recorded into a pass
    /// (DiagNoteDraw): a draw whose own feedback barrier ends the pass lands in the next one.
    bool fragbar_open = false;
    bool fragbar_began = false;
    std::vector<VkImage> fragbar_images;
    u32 fragbar_draws = 0, fragbar_first = 0, fragbar_reads = 0;
    u32 pending_reads = 0;
    u64 fragbar_ends = 0, fragbar_reader = 0, fragbar_no_reader = 0, fragbar_target_change = 0,
        fragbar_reader_color = 0, fragbar_reader_ds = 0, fragbar_first_sum = 0;

    void CloseFragbar() {
        if (fragbar_reads != 0) {
            ++fragbar_reader;
            fragbar_reader_color += (fragbar_reads & 1) != 0;
            fragbar_reader_ds += (fragbar_reads & 2) != 0;
            fragbar_first_sum += fragbar_first;
        } else {
            ++fragbar_no_reader;
        }
        fragbar_open = false;
    }
#endif
};

namespace {
std::string BreakSiteName(const std::source_location& site) {
    const std::string_view file = site.file_name();
    const size_t slash = file.find_last_of('/');
    return fmt::format("{}:{}", slash == std::string_view::npos ? file : file.substr(slash + 1),
                       site.line());
}

[[gnu::noinline]] std::string BreakSiteBacktrace(std::uintptr_t image_base) {
    std::array<void*, 10> frames{};
    const int count = backtrace(frames.data(), static_cast<int>(frames.size()));
    std::string out;
    // Frame 0 is this function; frame 1 the scheduler function that called it (or its caller,
    // when inlined).
    for (int i = 1; i < count; ++i) {
        const auto address = reinterpret_cast<std::uintptr_t>(frames[i]);
        fmt::format_to(std::back_inserter(out), "{}{:#x}", i == 1 ? "" : ",",
                       address - image_base + 0x100000000ULL);
    }
    return out;
}

u64 DrawsSoFar() {
    return VideoCommon::Nx2Perf::counters
        .values[static_cast<size_t>(VideoCommon::Nx2Perf::Counter::Draws)]
        .load(std::memory_order_relaxed);
}
} // Anonymous namespace

// One optional run, not part of nx2perf. The recorder owns the sites, the
// fencing thread the release lag. Both have stopped before the final report.
struct Scheduler::RideCounts {
    std::unordered_map<std::string, u64> sites;
    std::chrono::steady_clock::time_point first{};
    u64 saves{}, windows{}, handed{}, max_submit_ns{}, released{}, max_ns{};
    u64 first_picture{};
};

bool Scheduler::CanRide(bool save) {
    if (!ride_enabled || !VideoCommon::GpuSplit::IsBackThread() || RecordWindowDepth() != 0) {
        return false;
    }
    if (ride_counts) ++(save ? ride_counts->saves : ride_counts->windows);
    return true;
}

void Scheduler::EndFenceEpoch() {
    // Keep the command boundary (render pass, Z-pass carry, indirect reads,
    // copy batch). The first debt's age survives every subsequent epoch.
    if (!EndEpoch()) {
        submit_owed = Debt::Fence;
        VideoCommon::GpuSplit::Get().NoteSubmitOwed();
    }
}

void Scheduler::FenceQueued(std::chrono::steady_clock::time_point queued) {
    // The first real fence on the tick has the longest delay to submission.
    if (ride_counts->first == std::chrono::steady_clock::time_point{}) {
        ride_counts->first = queued;
        ride_counts->first_picture = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    }
}

void Scheduler::FenceReleased(std::chrono::steady_clock::time_point queued) {
    const auto lag = std::chrono::steady_clock::now() - queued;
    ++ride_counts->released;
    ride_counts->max_ns = (std::max<u64>)(ride_counts->max_ns,
        std::chrono::duration_cast<std::chrono::nanoseconds>(lag).count());
}

Scheduler::Scheduler(const Device& device_, StateTracker& state_tracker_)
    : device{device_}, state_tracker{state_tracker_},
      master_semaphore{std::make_unique<MasterSemaphore>(device)},
      command_pool{std::make_unique<CommandPool>(*master_semaphore, device)} {
    if (const char* env = std::getenv("EDEN_NX2_BOOK_RIDE")) {
        ride_enabled = env[0] == '1' || env[0] == '2';
        if (env[0] == '2' || env[0] == '3') ride_counts = std::make_unique<RideCounts>();
    }
    if (const char* env = std::getenv("EDEN_NX2_BREAK_SITES"); env != nullptr && env[0] == '1') {
        break_site_stats = std::make_unique<BreakSiteStats>();
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&DrawsSoFar), &info) != 0) {
            break_site_stats->image_base = reinterpret_cast<std::uintptr_t>(info.dli_fbase);
        }
    }

    if (VideoCommon::GpuCensus::On()) {
        VideoCommon::GpuCensus::BindDriver();
    }

    AcquireNewChunk();
    AllocateWorkerCommandBuffer();
    // A host graphics fault cancels the GPU work and releases every wait for a tick.
    Common::HostFault::SetRelease([this] { return master_semaphore->ReleaseWaiters(); });
    worker_thread = std::jthread([this](std::stop_token token) {
        // An error that gets here (out of memory while recording, say) ends the session, not
        // the process: reported (which releases the waits for GPU work), then the chunks are
        // taken without running them until this thread is stopped.
        try {
            WorkerThread(token);
        } catch (const std::exception& error) {
            if (!Common::HostFault::ReportText(error.what())) {
                throw;
            }
            executed_chunks.fetch_add(1, std::memory_order_release); // the one that threw
            DiscardThread(token);
        }
    });
}

Scheduler::~Scheduler() {
    if (ride_counts) {
        u64 submits{};
        for (const auto& [site, count] : ride_counts->sites) {
            LOG_INFO(Render_Vulkan, "coh_book ride site={} submits={}", site, count);
            submits += count;
        }
        LOG_INFO(Render_Vulkan, "coh_book ride submits={} save_fences={} window_fences={} "
                 "handed_ticks={} max_queue_to_submit_ns={} released={} max_queue_to_signal_ns={}",
                 submits, ride_counts->saves, ride_counts->windows, ride_counts->handed,
                 ride_counts->max_submit_ns, ride_counts->released, ride_counts->max_ns);
    }
    Common::HostFault::SetRelease({});
}

void Scheduler::DiscardThread(std::stop_token stop_token) {
    while (!stop_token.stop_requested()) {
        std::unique_ptr<CommandChunk> work;
        {
            std::unique_lock lk{queue_mutex};
            event_cv.wait(lk, stop_token, [&] {
                worker_waiting = work_queue.empty();
                if (worker_waiting) {
                    return false;
                }
                work = std::move(work_queue.front());
                work_queue.pop();
                event_cv.notify_all();
                return true;
            });
            worker_waiting = false;
            if (!work) {
                return; // asked to stop
            }
            void(std::exchange(lk, std::unique_lock{execution_mutex}));
            work->DiscardAll();
            executed_chunks.fetch_add(1, std::memory_order_release);
        }
        std::scoped_lock rl{reserve_mutex};
        chunk_reserve.emplace_back(std::move(work));
    }
}

u64 Scheduler::Flush(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                     std::source_location site) {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Flush");
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Flushes);
    // When flushing, we only send data to the worker thread; no waiting is necessary.
    const u64 signal_value = SubmitExecution(signal_semaphore, wait_semaphore);
    if (ride_counts) {
        std::string_view file{site.file_name()};
        ++ride_counts->sites[fmt::format("{}:{}", file.substr(file.rfind('/') + 1), site.line())];
    }
    AllocateNewContext();
    return signal_value;
}

bool Scheduler::ZPassEpochOpen() const {
    return query_cache != nullptr &&
           query_cache->CounterActive(VideoCommon::QueryType::ZPassPixelCount64);
}

bool Scheduler::EndEpoch() {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::EndEpoch");
    }
    if (early_submit_requested && record_window_depth == 0) {
        // The submit the epoch end replaces would have taken the request: a CPU readback waits.
        Flush();
        return true;
    }
    EndPendingOperations();
    if (!SubmitOwed()) {
        submit_owed_since = std::chrono::steady_clock::now();
        submit_owed = Debt::Park;
    }
    return false;
}

bool Scheduler::Finish(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Finish");
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Finishes);
    VideoCommon::Nx2Perf::ScopedUs nx2_finish{VideoCommon::Nx2Perf::Counter::FinishUs};
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitExecution(signal_semaphore, wait_semaphore);
    if (ride_counts) ++ride_counts->sites["Finish"];
    const bool reached = Wait(presubmit_tick);
    AllocateNewContext();
    return reached;
}

void Scheduler::WaitWorker() {
    DispatchWork();

    // Ensure the queue is drained.
    {
        std::unique_lock ql{queue_mutex};
        event_cv.wait(ql, [this] { return work_queue.empty(); });
    }

    // Now wait for execution to finish.
    std::scoped_lock el{execution_mutex};
}

void Scheduler::DispatchWork() {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::DispatchWork");
    }
    // The hazard windows and the copy slot refer to commands of the current chunk.
    ++record_seq;
    if (chunk && !chunk->Empty()) {
        // Waking the worker is a system call (~2% of the GPU thread at one dispatch per 8
        // draws): skip it while the worker is still busy, it pops the queue before waiting.
        bool wake;
        {
            std::scoped_lock ql{queue_mutex};
            work_queue.push(std::move(chunk));
            // Only this thread stores it (under queue_mutex): no read-modify-write.
            auto& pushed = pushed_chunks.value;
            pushed.store(pushed.load(std::memory_order_relaxed) + 1, std::memory_order_release);
            wake = worker_waiting;
        }
        ++dispatched_chunks;
        if (wake) {
            if (VideoCommon::Nx2Perf::wake_stamps) [[unlikely]] {
                VideoCommon::Nx2Perf::HostWaitNotify(VideoCommon::Nx2Perf::HostWait::VkWorker);
            }
            event_cv.notify_all();
        }
        AcquireNewChunk();
    }
}

void Scheduler::BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                                    const VkClearValue* clear_values, u32 clear_value_count,
                                    std::source_location site, VkExtent2D area) {
    FlushComputeWrites();
    if (hoist_indirect_read_barrier && indirect_read_barrier_needed) {
        RecordIndirectReadBarrier();
    }
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = area.width != 0 ? area : framebuffer->RenderArea();
    ++renderpass_serial;
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpBegin);
    if (framebuffer->NumImages() == 0) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::NoattPasses);
    }
    if (render_area.width <= 256 && render_area.height <= 256) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpSmall);
    }
    // state.framebuffer and render_area still describe the pass that ended last.
    const bool same_targets = framebuffer_handle == state.framebuffer &&
                              render_area.width == state.render_area.width &&
                              render_area.height == state.render_area.height;
    if (std::exchange(census_pass_end.pending, false) && same_targets) [[unlikely]] {
        VideoCommon::GpuCensus::NotePassSame(census_pass_end.reason, census_pass_end.big,
                                             census_pass_end.site);
    }
    if (same_targets) {
        VideoCommon::Nx2Perf::SameAsPrevious(state.last_end_reason);
        if (break_site_stats && break_site_stats->pending) [[unlikely]] {
            BreakSiteStats& stats = *break_site_stats;
            std::scoped_lock lock{stats.mutex};
            auto& entry = stats.same_prev[fmt::format(
                "{} between=[{}]{} restart={}{}", stats.pending_key, stats.between,
                stats.between_count > 4 ? fmt::format("+{}", stats.between_count - 4) : "",
                BreakSiteName(site), clear_value_count != 0 ? " clear_load" : "")];
            ++entry.count;
            entry.draws += stats.pending_draws;
        }
    }
    if (break_site_stats) [[unlikely]] {
        BreakSiteStats& stats = *break_site_stats;
        std::scoped_lock lock{stats.mutex};
        const RenderPassKey& key = framebuffer->RenderPassKeyBase();
        std::string attachments;
        for (size_t slot = 0; slot < key.color_formats.size(); ++slot) {
            if (key.color_formats[slot] != VideoCore::Surface::PixelFormat::Invalid) {
                fmt::format_to(std::back_inserter(attachments), "c{}:{} ", slot,
                               key.color_formats[slot]);
            }
        }
        if (key.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
            fmt::format_to(std::back_inserter(attachments), "ds:{} ", key.depth_format);
        }
        stats.pass_desc = fmt::format("area={}x{} msaa={} att=[{}img0={:#x}]", render_area.width,
                                      render_area.height, static_cast<u32>(key.samples),
                                      attachments,
                                      reinterpret_cast<std::uintptr_t>(framebuffer->Images()[0]));
        stats.pass_draws_begin = DrawsSoFar();
        stats.pending = false;
#ifdef NX2_COH_DIAG
        stats.pass_ds_bits = 0;
        stats.pass_images.assign(framebuffer->Images().begin(),
                                 framebuffer->Images().begin() + framebuffer->NumImages());
        if (stats.fragbar_open) {
            if (stats.fragbar_began) {
                stats.CloseFragbar();
            } else if (stats.pass_images != stats.fragbar_images) {
                ++stats.fragbar_target_change;
                stats.fragbar_open = false;
            } else {
                stats.fragbar_began = true;
            }
        }
#endif
    }
    state.renderpass = renderpass;
    state.framebuffer_renderpass = framebuffer->RenderPass();
    state.framebuffer = framebuffer_handle;
    state.render_area = render_area;
    renderpass_written = clear_value_count != 0;
    renderpass_color_written = clear_value_count != 0;
    // A discarded MSAA depth/stencil reaches memory only through the resolve at the end.
    // (RealizeDeferredClear marks a cleared one.)
    renderpass_ds_written =
        framebuffer->DiscardsMsaaDepthStencil() ? DS_PART_DEPTH | DS_PART_STENCIL | DS_COARSE : 0u;
    if (clear_value_count != 0) {
        renderpass_ds_written |= DS_COARSE;
    }
#ifdef NX2_COH_DIAG
    diag_ds_read = 0;
#endif

    if (GPU::Logging::IsActive() && Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string render_pass_info =
            fmt::format("renderArea={}x{}, numImages={}", render_area.width, render_area.height,
                        framebuffer->NumImages());
        GPU::Logging::GPULogger::GetInstance().LogRenderPassBegin(render_pass_info);
    }

    std::array<VkClearValue, 9> values{};
    for (u32 i = 0; i < clear_value_count && i < values.size(); ++i) {
        values[i] = clear_values[i];
    }
    // EDEN_NX2_RP_KEEP_UPLOAD/CAPTURE: the pass's slot, copies recorded before it begins
    // (TryPassSlotCopy). Its command owns the vector and hands it back once recorded.
    if (dep_recording || dep_fast.on) [[unlikely]] {
        DepPassAttach(*framebuffer);
    }
    std::vector<BatchedCopy>* const slot =
        VideoCommon::Nx2Perf::AbOn(VideoCommon::Nx2Perf::rp_keep_upload) ||
                VideoCommon::Nx2Perf::AbOn(VideoCommon::Nx2Perf::rp_keep_capture)
            ? TakeCopyVector()
            : nullptr;
    Record([this, slot, renderpass, framebuffer_handle, render_area, values, clear_value_count](
               vk::CommandBuffer cmdbuf) {
        if (slot != nullptr) {
            if (!slot->empty()) {
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, COPY_PRE_BARRIER);
                RecordBatchedCopies(cmdbuf, *slot);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER |
                                           VK_PIPELINE_STAGE_HOST_BIT,
                                       0, PASS_SLOT_POST_BARRIER);
            }
            ReturnCopyVector(slot);
        }
        const VkRenderPassBeginInfo renderpass_bi{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = renderpass,
            .framebuffer = framebuffer_handle,
            .renderArea =
                {
                    .offset = {.x = 0, .y = 0},
                    .extent = render_area,
                },
            .clearValueCount = clear_value_count,
            .pClearValues = clear_value_count != 0 ? values.data() : nullptr,
        };
        cmdbuf.BeginRenderPass(renderpass_bi, VK_SUBPASS_CONTENTS_INLINE);
    });
    num_renderpass_images = framebuffer->NumImages();
    renderpass_images = framebuffer->Images();
    renderpass_image_ranges = framebuffer->ImageRanges();
    framebuffer->MarkResolveShadowsUpToDate();
    pass_slot = slot;
    if (slot != nullptr) {
        pass_slot_chunk = dispatched_chunks; // the begin is in the open chunk
        pass_slot_stamp = use_stamp;
        pass_slot_window = pass_window_serial;
        pass_slot_ranges.Reset();
    }
}

void Scheduler::RealizeDeferredClear(VideoCommon::Nx2Perf::BreakReason reason,
                                     std::source_location site) {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    const DeferredClear dc = deferred_clear;
    deferred_clear = {};

    std::array<VkClearValue, 9> clear_values{};
    u32 count = 0;
    const RenderPassKey& base = dc.framebuffer->RenderPassKeyBase();
    for (u32 slot = 0; slot < 8; ++slot) {
        if (base.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        clear_values[count++] = dc.color_values[slot];
    }
    if (base.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        clear_values[count++] = dc.depth_stencil_value;
    }
    CohClearMasks(dc); // EDEN_NX2_COH_CENSUS
    const u32 color_discard_mask =
        dc.framebuffer->DiscardsMsaaColor() ? dc.color_clear_mask : 0u;
    const bool depth_stencil_discard =
        dc.depth_stencil && dc.framebuffer->DiscardsMsaaDepthStencil();
    const VkRenderPass renderpass = dc.framebuffer->RenderPassVariant(
        dc.color_clear_mask, dc.depth_stencil, color_discard_mask, depth_stencil_discard);
    EndRenderPass(reason, site);
    BeginRenderPassImpl(dc.framebuffer, renderpass, clear_values.data(), count, site);
    MarkRenderPassWritten(dc.depth_stencil, dc.depth_stencil);
}

bool Scheduler::DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot,
                                const VkClearValue& value) {
    // EDEN_NX2_COH_CENSUS: whose clear it is (a guest clear's operation, or the cache's own)
    const u32 coh_op = VideoCommon::CohCensus::GuestClearOp(rt_slot);
    if (IsRenderPassActive()) {
        return false;
    }
#ifdef NX2_COH_DIAG
    diag_tiled_barrier = false;
#endif
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        VideoCommon::Nx2Perf::BreakRequest(VideoCommon::Nx2Perf::BreakReason::Clear);
        RealizeDeferredClear(VideoCommon::Nx2Perf::BreakReason::Clear);
        EndRenderPass(VideoCommon::Nx2Perf::BreakReason::Clear);
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ClearsDeferred);
    if (break_site_stats) [[unlikely]] {
        NoteBreakSiteBetween("defer_color_clear", std::source_location::current());
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.color_clear_mask |= 1u << rt_slot;
    deferred_clear.color_values[rt_slot] = value;
    deferred_clear.coh_op[rt_slot] = coh_op;
    return true;
}

bool Scheduler::DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value) {
    const u32 coh_op = VideoCommon::CohCensus::GuestClearOp(8); // EDEN_NX2_COH_CENSUS
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        VideoCommon::Nx2Perf::BreakRequest(VideoCommon::Nx2Perf::BreakReason::Clear);
        RealizeDeferredClear(VideoCommon::Nx2Perf::BreakReason::Clear);
        EndRenderPass(VideoCommon::Nx2Perf::BreakReason::Clear);
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ClearsDeferred);
    if (break_site_stats) [[unlikely]] {
        NoteBreakSiteBetween("defer_ds_clear", std::source_location::current());
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.depth_stencil = true;
    deferred_clear.depth_stencil_value = value;
    deferred_clear.coh_op[8] = coh_op;
    return true;
}

void Scheduler::FlushDeferredClear() {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    // The framebuffer is about to be created or freed (texture cache).
    VideoCommon::Nx2Perf::BreakRequest(VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
    RealizeDeferredClear(VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
    EndRenderPass(VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
}

void Scheduler::RequestRenderpass(const Framebuffer* framebuffer,
                                  VideoCommon::Nx2Perf::BreakReason reason,
                                  std::source_location site) {
    if (deferred_clear.framebuffer == framebuffer) {
        RealizeDeferredClear(reason, site);
    } else {
        const VkRenderPass renderpass = framebuffer->RenderPass();
        const VkFramebuffer framebuffer_handle = framebuffer->Handle();
        const VkExtent2D render_area = framebuffer->RenderArea();
        // A deferred clear began the active pass as a variant of the framebuffer's render pass:
        // it differs in load/store ops only, so draws continue in it (ending it would store the
        // attachments and load them right back, or load a discarded MSAA attachment).
        if (!IsRenderPassActive() || renderpass != state.framebuffer_renderpass ||
            framebuffer_handle != state.framebuffer ||
            render_area.width != state.render_area.width ||
            render_area.height != state.render_area.height) {
            // Ends any active pass and realizes a deferred clear
            VideoCommon::Nx2Perf::BreakRequest(reason);
            EndRenderPass(reason, site);
            BeginRenderPassImpl(framebuffer, renderpass, nullptr, 0, site);
        }
    }
    if (reason == VideoCommon::Nx2Perf::BreakReason::HelperBlit) {
        // Helper passes draw into the active pass.
        MarkRenderPassWritten(true, true);
    }
}

void Scheduler::RequestDrawRenderpass(const Framebuffer* framebuffer, VkExtent2D draw_area,
                                      VideoCommon::Nx2Perf::BreakReason reason,
                                      std::source_location site) {
    noatt_draw_area = draw_area;
    noatt_full_area = framebuffer->RenderArea();
    if (framebuffer->NumImages() != 0 || deferred_clear.framebuffer == framebuffer) {
        RequestRenderpass(framebuffer, reason, site);
        return;
    }
    const VkExtent2D full = noatt_full_area;
    // At least 1x1: a zero render area would size the Metal target 0.
    const VkExtent2D need{
        .width = std::clamp(draw_area.width, 1U, (std::max)(full.width, 1U)),
        .height = std::clamp(draw_area.height, 1U, (std::max)(full.height, 1U)),
    };
    const bool same_pass = IsRenderPassActive() &&
                           framebuffer->RenderPass() == state.framebuffer_renderpass &&
                           framebuffer->Handle() == state.framebuffer;
    if (same_pass && need.width <= state.render_area.width &&
        need.height <= state.render_area.height) {
        return;
    }
    // The first growth within a pass takes the full area: a pass restarts at most once.
    const VkExtent2D area = same_pass ? full : need;
    VideoCommon::Nx2Perf::BreakRequest(reason);
    EndRenderPass(reason, site);
    BeginRenderPassImpl(framebuffer, framebuffer->RenderPass(), nullptr, 0, site, area);
}

void Scheduler::CheckNoattDraw() {
    const VkExtent2D pass = state.render_area;
    const bool active = IsRenderPassActive();
    if (active &&
        (noatt_draw_area.width <= pass.width || pass.width >= noatt_full_area.width) &&
        (noatt_draw_area.height <= pass.height || pass.height >= noatt_full_area.height))
        [[likely]] {
        return;
    }
    static u32 logged = 0; // GPU thread only
    if (logged < 8) {
        ++logged;
        LOG_WARNING(Render_Vulkan,
                    "No-attachment pass: draw bound {}x{} outside the pass's render area {} "
                    "(framebuffer {}x{})",
                    noatt_draw_area.width, noatt_draw_area.height,
                    active ? fmt::format("{}x{}", pass.width, pass.height) : "(no pass)",
                    noatt_full_area.width, noatt_full_area.height);
    }
}

void Scheduler::RequestOutsideRenderPassOperationContext(
    VideoCommon::Nx2Perf::BreakReason reason, std::source_location site) {
    BumpPassWindowSerial();
    VideoCommon::Nx2Perf::BreakRequest(reason);
    CensusSite(reason, VideoCommon::GpuCensus::Barrier::None, site);
    if (break_site_stats && !IsRenderPassActive()) [[unlikely]] {
        NoteBreakSiteBetween(VideoCommon::Nx2Perf::break_reason_names[static_cast<size_t>(reason)],
                             site);
    }
    // A deferred clear is pending only while no pass is active: then the end only realizes it.
    EndRenderPass(reason, site);
    if (std::exchange(skip_next_compute_flush, false)) {
        compute_writes_pending = false;
    } else {
        FlushComputeWrites();
    }
    indirect_read_barrier_needed = true;
}

void Scheduler::RecordIndirectReadBarrier() {
    Record([](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier indirect_read{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_MEMORY_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                               0, indirect_read);
    });
    indirect_read_barrier_needed = false;
    hoist_indirect_read_barrier = true;
}

void Scheduler::FlushComputeWrites() {
    if (!std::exchange(compute_writes_pending, false)) {
        return;
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ComputePostBarriers);
    RecordNoAccess([](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                   VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               0, COMPUTE_POST_BARRIER);
    });
}

bool Scheduler::UpdateGraphicsPipeline(GraphicsPipeline* pipeline) {
    if (state.graphics_pipeline == pipeline) {
        if (pipeline && pipeline->UsesExtendedDynamicState() &&
            state.needs_state_enable_refresh) {
            state_tracker.InvalidateStateEnableFlag();
            state.needs_state_enable_refresh = false;
        }
        return false;
    }

    state.graphics_pipeline = pipeline;

    if (!pipeline) {
        return true;
    }

    if (!pipeline->UsesExtendedDynamicState()) {
        state.needs_state_enable_refresh = true;
    } else if (state.needs_state_enable_refresh) {
        state_tracker.InvalidateStateEnableFlag();
        state.needs_state_enable_refresh = false;
    }

    return true;
}

bool Scheduler::UpdateRescaling(bool is_rescaling) {
    if (state.rescaling_defined && is_rescaling == state.is_rescaling) {
        return false;
    }
    state.rescaling_defined = true;
    state.is_rescaling = is_rescaling;
    return true;
}

bool Scheduler::UpdateDescriptorBufferChunk(u32 descriptor_chunk) {
    if (state.descriptor_buffer_bound && descriptor_chunk == state.descriptor_buffer_chunk) {
        return false;
    }
    state.descriptor_buffer_bound = true;
    state.descriptor_buffer_chunk = descriptor_chunk;
    return true;
}

void Scheduler::WorkerThread(std::stop_token stop_token) {
    Common::SetCurrentThreadName("VulkanWorker");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::SetCurrentThreadToPerformanceCores();
    auto* const sched_slot =
        Common::SchedClass::Register(Common::SchedClass::Role::VkWorker, "VulkanWorker");

    // The hot wait's view: the chunks popped (the push count's value with none queued).
    u32 popped = 0;
    const auto TryPopQueue{[this, &popped](auto& work) -> bool {
        if (work_queue.empty()) {
            return false;
        }

        work = std::move(work_queue.front());
        work_queue.pop();
        ++popped;
        event_cv.notify_all();
        return true;
    }};

    while (!stop_token.stop_requested()) {
        Common::SchedClass::Tick(sched_slot);
        std::unique_ptr<CommandChunk> work;

        WorkerHotWait(pushed_chunks.value, popped, stop_token);
        {
            std::unique_lock lk{queue_mutex};

            // Wait for work. EDEN_NX2_WAKE_STAMPS: a wait from the first check that found none.
            u64 wait_begin = 0;
            bool slept = false;
            event_cv.wait(lk, stop_token, [&] {
                worker_waiting = !TryPopQueue(work);
                if (worker_waiting && !slept) {
                    slept = true;
                }
                if (VideoCommon::Nx2Perf::wake_stamps && worker_waiting && wait_begin == 0)
                    [[unlikely]] {
                    wait_begin = VideoCommon::Nx2Perf::HostWaitBegin(
                        VideoCommon::Nx2Perf::HostWait::VkWorker);
                }
                return !worker_waiting;
            });
            worker_waiting = false;
            if (wait_begin != 0) [[unlikely]] {
                VideoCommon::Nx2Perf::HostWaitEnd(VideoCommon::Nx2Perf::HostWait::VkWorker,
                                                  wait_begin);
            }

            // If we've been asked to stop, we're done.
            if (stop_token.stop_requested()) {
                return;
            }

            // Exchange lock ownership so that we take the execution lock before
            // the queue lock goes out of scope. This allows us to force execution
            // to complete in the next step.
            void(std::exchange(lk, std::unique_lock{execution_mutex}));

            // Perform the work, tracking whether the chunk was a submission
            // before executing.
            const bool has_submit = work->HasSubmit();
            work->ExecuteAll(current_cmdbuf);
            executed_chunks.fetch_add(1, std::memory_order_release);

            // If the chunk was a submission, reallocate the command buffer.
            if (has_submit) {
                AllocateWorkerCommandBuffer();
            }
        }

        {
            std::scoped_lock rl{reserve_mutex};

            // Recycle the chunk back to the reserve.
            chunk_reserve.emplace_back(std::move(work));
        }
    }
}

void Scheduler::AllocateWorkerCommandBuffer() {
    current_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    // The first scope of a barrier is every command before it in submission order on the
    // queue, earlier submissions included. Recorded first in the main command buffer, which is
    // submitted after this submission's upload buffer (if one was begun), it makes the upload
    // buffer's copies and every earlier submission's transfer writes visible to all later
    // work. Producers rely on the latter: image uploads whose post-copy barrier leaves out the
    // vertex and fragment shaders (TextureCacheRuntime), the null buffer's fill without a
    // barrier of its own (BufferCacheRuntime), and other copies, fills, clears and blits. The
    // upload buffer ended with it while it was begun for every submission; it is begun only
    // on first use now (EnsureUploadCmdbuf), so it moved here, to the same place in
    // submission order.
    static constexpr VkMemoryBarrier TRANSFER_WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    current_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, TRANSFER_WRITE_BARRIER);
    current_upload_cmdbuf = vk::CommandBuffer{};
}

vk::CommandBuffer Scheduler::EnsureUploadCmdbuf() {
    DEBUG_ASSERT(std::this_thread::get_id() == worker_thread.get_id());
    if (*current_upload_cmdbuf == VK_NULL_HANDLE) {
        // Committed at the pool's current tick, which is never below the tick this submission
        // signals: the buffer is reused only after it completes, as one committed up front.
        current_upload_cmdbuf =
            vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
        current_upload_cmdbuf.Begin({
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = nullptr,
        });
    }
    return current_upload_cmdbuf;
}

void Scheduler::SubmitIfRequested() {
    if (OcclCheckStress() && record_window_depth == 0 && ZPassEpochOpen() &&
        OcclCheckStressSubmit()) {
        Flush(); // takes any request too
        return;
    }
    if (!early_submit_requested || record_window_depth != 0) {
        return;
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::EarlySubmits);
    Flush(); // takes the request (SubmitExecution)
}

void Scheduler::OpenRecordWindow() {
    if (record_window_depth++ == 0) {
        record_window_submitted = false;
        ++record_window_serial;
        record_window_begin.store(CurrentTick(), std::memory_order_release);
    }
}

void Scheduler::NoteIndexWindowRead(u64 begin, u64 end) {
    index_reads.push_back({begin, end, RecordWindowSerial()});
    index_reads_begin = (std::min)(index_reads_begin, begin);
    index_reads_end = (std::max)(index_reads_end, end);
}

bool Scheduler::PassReadsIndices(u64 begin, u64 end, u64 draw) const {
    if (begin >= index_reads_end || index_reads_begin >= end) [[likely]] {
        return false;
    }
    const bool meets = std::ranges::any_of(index_reads, [&](const IndexRead& read) {
        return read.draw != draw && read.begin < end && begin < read.end;
    });
#ifdef NX2_COH_DIAG
    VideoCommon::Nx2Perf::Add(meets ? VideoCommon::Nx2Perf::Counter::IndexWindowEndsPass : VideoCommon::Nx2Perf::Counter::IndexWindowGap);
#endif
    return meets;
}

void Scheduler::NoteWindowRead(u64 begin, u64 end) {
    const u64 draw = RecordWindowSerial();
    for (WindowRead& read : window_reads) {
        if (read.begin == begin && read.end == end) {
            read.last = draw;
            return;
        }
    }
    window_reads.push_back({begin, end, draw, draw});
}

bool Scheduler::PassReadsWindow(u64 begin, u64 end) const {
    if ((window_reads.empty() && index_reads.empty()) || !IsRenderPassActive()) [[likely]] {
        return false;
    }
    const u64 draw = RecordWindowSerial();
    if (PassReadsIndices(begin, end, draw)) {
        return true;
    }
    return std::ranges::any_of(window_reads, [&](const WindowRead& read) {
        return read.first != draw && read.begin < end && begin < read.end;
    });
}

void Scheduler::CloseRecordWindow() {
    if (record_window_depth != 0) {
        CloseRecordWindowsTo(record_window_depth - 1);
    }
}

void Scheduler::CloseRecordWindowsTo(u32 depth) {
    if (record_window_depth <= depth) {
        return;
    }
    if (depth == 0 && record_window_submitted && on_window_lifted) {
        on_window_lifted(); // the window still open: another thread's checks lift its ticks
    }
    record_window_depth = depth;
    if (depth != 0) {
        return; // an outer window is still open: it spans this one
    }
    const u64 begin = record_window_begin.load(std::memory_order_relaxed);
    if (record_window_submitted) {
        const u64 recorded = CurrentTick();
        std::scoped_lock lock{late_ticks_mutex};
        // Spans whose recording tick has completed lift nothing: their ticks are older still.
        std::erase_if(late_ticks, [this](const LateTicks& late) { return IsFree(late.recorded); });
        if (late_ticks.size() >= 64) {
            LateTicks hull{begin, recorded, recorded};
            for (const LateTicks& late : late_ticks) {
                hull.begin = (std::min)(hull.begin, late.begin);
            }
            late_ticks.assign(1, hull);
        } else {
            late_ticks.push_back({begin, recorded, recorded});
        }
        late_max_recorded.store(recorded, std::memory_order_release);
        late_tick_count.store(late_ticks.size(), std::memory_order_release);
    }
    record_window_begin.store(0, std::memory_order_release);
}

u64 Scheduler::RecordedTick(u64 tick) {
    u64 result = tick;
    // Inside the window the work may not be recorded yet: it lands in the current command buffer
    // at the earliest.
    if (const u64 begin = record_window_begin.load(std::memory_order_acquire);
        begin != 0 && tick >= begin) {
        result = (std::max)(result, CurrentTick());
    }
    // Spans end at their recording tick, at most late_max_recorded: a tick at or past it is in
    // none, and once it has completed every tick a span holds has too (lifting changes nothing).
    if (late_tick_count.load(std::memory_order_acquire) == 0) {
        return result;
    }
    const u64 late_max = late_max_recorded.load(std::memory_order_acquire);
    if (tick >= late_max || IsFree(late_max)) {
        return result;
    }
    std::scoped_lock lock{late_ticks_mutex};
    if (IsFree(late_max_recorded.load(std::memory_order_relaxed))) {
        late_ticks.clear();
        late_tick_count.store(0, std::memory_order_release);
        return result;
    }
    for (const LateTicks& late : late_ticks) {
        if (late.begin <= tick && tick < late.end) {
            result = (std::max)(result, late.recorded);
        }
    }
    return result;
}

u64 Scheduler::SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    // A submit outside a record window carries the work an early submit was asked for (its
    // write is recorded); inside one the work may not be recorded yet, so the request stays.
    if (record_window_depth == 0) {
        early_submit_requested = false;
    }
    if (record_window_depth != 0) {
        // A submit between noting work and recording it (descriptor ring exhaustion, ASTC
        // decode flushes, texture cache staging, ...): CloseRecordWindow lifts the notes.
        record_window_submitted = true;
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RecordWindowSubmits);
    }
    EndPendingOperations();
    InvalidateState();
    submit_owed = Debt::None;
    told_open = false;
    BumpPassWindowSerial();

    const u64 signal_value = master_semaphore->NextTick();
    if (ride_counts && ride_counts->first != std::chrono::steady_clock::time_point{}) {
        const auto lag = std::chrono::steady_clock::now() - ride_counts->first;
        ++ride_counts->handed;
        const u64 ns = std::chrono::duration_cast<std::chrono::nanoseconds>(lag).count();
        if (ns > ride_counts->max_submit_ns && ns > 4'000'000) {
            LOG_INFO(Render_Vulkan, "coh_book ride slow tick={} first_picture={} now_picture={} lag_ns={} via={}",
                     signal_value, ride_counts->first_picture, Core::g_nx2_present_count.load(std::memory_order_relaxed),
                     ns, Common::MemCensus::Backtrace(1, 10));
        }
        ride_counts->max_submit_ns = (std::max)(ride_counts->max_submit_ns, ns);
        ride_counts->first = {};
    }
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::VkFlush, signal_value);
    RecordWithUploadBuffer([signal_semaphore, wait_semaphore, signal_value,
                            this](vk::CommandBuffer cmdbuf) {
        // Begun only if an upload of this submission used it (EnsureUploadCmdbuf); a null one is
        // left out of the submission. The barrier that makes its writes visible leads the main
        // command buffer (AllocateWorkerCommandBuffer).
        vk::CommandBuffer& upload_cmdbuf = current_upload_cmdbuf;
        if (*upload_cmdbuf != VK_NULL_HANDLE) {
            upload_cmdbuf.End();
        }
        // Makes every device write of this submission (both command buffers: the barrier's first
        // scope is all earlier commands in submission order) available and visible to the host,
        // so the signal of this tick guarantees host visibility. CPU readbacks of work that is
        // done or already submitted then need no barrier of their own (ReadBufferMapped).
        static constexpr VkMemoryBarrier HOST_READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               HOST_READ_BARRIER);
        cmdbuf.End();

        if (before_submit) {
            before_submit();
        }
        if (on_submit) {
            on_submit();
        }

        std::scoped_lock lock{submit_mutex};
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Submits);
        VideoCommon::Nx2Perf::ScopedUs nx2_submit{VideoCommon::Nx2Perf::Counter::SubmitUs};
        const auto timeline_start = Common::FrameTimeline::enabled
                                        ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
        const VkResult submit_result = master_semaphore->SubmitQueue(
            cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, signal_value);
        if (Common::FrameTimeline::enabled) {
            Common::FrameTimeline::Record(
                Common::FrameTimeline::Ev::VkSubmit, signal_value,
                static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - timeline_start)
                                     .count()));
        }
        // (A lost device is reported in SubmitResult and comes back as success: the frontend
        // ends the session, and until then this thread keeps taking chunks. The switch is as
        // it was profiled.)
        switch (const VkResult result = device.SubmitResult(submit_result)) {
        case VK_SUCCESS:
            // Log successful queue submission
            if (GPU::Logging::IsActive() &&
                Settings::values.gpu_log_vulkan_calls.GetValue()) {
                GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                    "vkQueueSubmit", "", VK_SUCCESS);
            }
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
    });
    if (VideoCommon::DepCensus::Enabled()) [[unlikely]] {
        DepCensusTick(); // after the submit: the window holds whole command buffers
        CohDrain();      // EDEN_NX2_COH_CENSUS: no event waits longer than a submit
    }
    chunk->MarkSubmit();
    DispatchWork();
    return signal_value;
}

void Scheduler::AllocateNewContext() {
    // Enable counters once again. These are disabled when a command buffer is finished.
}

void Scheduler::InvalidateState() {
    state.graphics_pipeline = nullptr;
    state.rescaling_defined = false;
    state.descriptor_buffer_bound = false;
    state_tracker.InvalidateCommandBufferState();
}

void Scheduler::EndPendingOperations() {
    // A submit pauses the Z-pass sample counter instead of resetting it, so a guest's reset ->
    // draws -> report window keeps every sample whatever submits land inside it (the running
    // query's bound: SamplesStreamer::CloseCounter). A reset here dropped the samples before the
    // submit (OoT's one-frame white canopy).
    query_cache->CounterClose(VideoCommon::QueryType::ZPassPixelCount64);
    VideoCommon::Nx2Perf::BreakRequest(VideoCommon::Nx2Perf::BreakReason::Submit);
    EndRenderPass(VideoCommon::Nx2Perf::BreakReason::Submit);
    indirect_read_barrier_needed = true;
    if (copy_batch_open) {
        CloseCopyBatch();
    }
}

void Scheduler::NoteBreakSiteBetween(const char* what, std::source_location site) {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    if (!stats.pending) {
        return;
    }
    if (stats.between_count++ < 4) {
        fmt::format_to(std::back_inserter(stats.between), "{}{}@{}",
                       stats.between.empty() ? "" : " ", what, BreakSiteName(site));
    }
}

void Scheduler::ReportBreakSites() {
    if (!break_site_stats) {
        return;
    }
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    constexpr u32 FRAMES = 600;
    if (++stats.frames < FRAMES) {
        return;
    }
    const auto print = [&](const char* kind, std::unordered_map<std::string, BreakSiteStats::Entry>& table) {
        std::vector<std::pair<const std::string*, BreakSiteStats::Entry>> sorted;
        u64 total = 0;
        for (const auto& [key, entry] : table) {
            sorted.emplace_back(&key, entry);
            total += entry.count;
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
        std::fprintf(stderr, "nx2perf break_sites kind=%s frames=%u total=%llu per_frame=%.2f\n",
                     kind, FRAMES, static_cast<unsigned long long>(total),
                     static_cast<double>(total) / FRAMES);
        for (size_t i = 0; i < sorted.size() && i < 40; ++i) {
            const auto& [key, entry] = sorted[i];
            std::fprintf(stderr,
                         "nx2perf break_site kind=%s per_frame=%.2f count=%llu draws_avg=%.1f %s\n",
                         kind, static_cast<double>(entry.count) / FRAMES,
                         static_cast<unsigned long long>(entry.count),
                         static_cast<double>(entry.draws) / static_cast<double>(entry.count),
                         key->c_str());
        }
        table.clear();
    };
    print("same_prev", stats.same_prev);
    print("other", stats.other);
#ifdef NX2_COH_DIAG
    const auto ull = [](u64 v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "nx2perf fb_attr frames=%u ends=%llu precise=%llu coarse_only=%llu "
                 "depth_write_no_test=%llu stencil_no_write=%llu no_ds_draw=%llu "
                 "aspect_unknown=%llu aspect_depth=%llu aspect_stencil=%llu aspect_both=%llu\n",
                 FRAMES, ull(stats.fb_ends), ull(stats.fb_precise), ull(stats.fb_coarse_only),
                 ull(stats.fb_depth_write_no_test), ull(stats.fb_stencil_no_write),
                 ull(stats.fb_no_ds_draw), ull(stats.fb_aspect[0]), ull(stats.fb_aspect[1]),
                 ull(stats.fb_aspect[2]), ull(stats.fb_aspect[3]));
    std::fprintf(stderr,
                 "nx2perf fragbar frames=%u ends=%llu reader=%llu no_reader=%llu "
                 "target_change=%llu reader_color=%llu reader_ds=%llu first_reader_draw_avg=%.2f\n",
                 FRAMES, ull(stats.fragbar_ends), ull(stats.fragbar_reader),
                 ull(stats.fragbar_no_reader), ull(stats.fragbar_target_change),
                 ull(stats.fragbar_reader_color), ull(stats.fragbar_reader_ds),
                 stats.fragbar_reader != 0
                     ? static_cast<double>(stats.fragbar_first_sum) / stats.fragbar_reader
                     : 0.0);
    stats.fb_ends = stats.fb_precise = stats.fb_coarse_only = stats.fb_depth_write_no_test =
        stats.fb_stencil_no_write = stats.fb_no_ds_draw = 0;
    stats.fb_aspect = {};
    stats.fragbar_ends = stats.fragbar_reader = stats.fragbar_no_reader =
        stats.fragbar_target_change = stats.fragbar_reader_color = stats.fragbar_reader_ds =
            stats.fragbar_first_sum = 0;
#endif
    stats.frames = 0;
}

#ifdef NX2_COH_DIAG
void Scheduler::DiagFeedbackRead(u32 parts) {
    if (!IsRenderPassActive()) {
        return; // a write-back flush of the draw ended its pass
    }
    diag_ds_read |= parts;
    if (std::has_single_bit(++diag_feedback_reads)) {
        LOG_INFO(Render_Vulkan, "nx2feedback reads={} read_then_written={}", diag_feedback_reads,
                 diag_read_then_written);
    }
}

void Scheduler::DiagReadThenWritten(u32 parts) {
    if (std::has_single_bit(++diag_read_then_written)) {
        LOG_INFO(Render_Vulkan, "nx2feedback read_then_written={} parts={} reads={} area={}x{}",
                 diag_read_then_written, parts, diag_feedback_reads, state.render_area.width,
                 state.render_area.height);
    }
}

void Scheduler::DiagNoteDraw(u32 ds_bits) {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    stats.pass_ds_bits |= ds_bits;
}

void Scheduler::DiagDrawRecorded() {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    const u32 reads = std::exchange(stats.pending_reads, 0u);
    if (!stats.fragbar_open || !stats.fragbar_began) {
        return;
    }
    ++stats.fragbar_draws;
    if (reads != 0 && stats.fragbar_reads == 0) {
        stats.fragbar_first = stats.fragbar_draws;
    }
    stats.fragbar_reads |= reads;
}

void Scheduler::DiagFeedbackEnd(u32 aspect) {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    const u32 bits = stats.pass_ds_bits;
    ++stats.fb_ends;
    ++stats.fb_aspect[aspect & 3];
    if ((bits & DiagDsPrecise) != 0) {
        ++stats.fb_precise;
    } else if ((bits & DiagDsCoarse) != 0) {
        ++stats.fb_coarse_only;
        stats.fb_depth_write_no_test += (bits & DiagDsDepthWriteNoTest) != 0;
        stats.fb_stencil_no_write += (bits & DiagDsStencilNoWrite) != 0;
    } else {
        ++stats.fb_no_ds_draw;
    }
}

void Scheduler::DiagFragmentBarrierEnd() {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    if (stats.fragbar_open) {
        stats.CloseFragbar();
    }
    ++stats.fragbar_ends;
    stats.fragbar_open = true;
    stats.fragbar_began = false;
    stats.fragbar_images = stats.pass_images;
    stats.fragbar_draws = stats.fragbar_first = stats.fragbar_reads = 0;
}

void Scheduler::DiagDrawReads(u32 reads) {
    BreakSiteStats& stats = *break_site_stats;
    std::scoped_lock lock{stats.mutex};
    stats.pending_reads = reads;
}
#endif

void Scheduler::EndRenderPass(VideoCommon::Nx2Perf::BreakReason reason, std::source_location site)
    {
        RealizeDeferredClear(reason, site);
        if (!state.renderpass) {
            return;
        }
        BumpPassWindowSerial();
        if (!index_reads.empty()) [[unlikely]] {
            const u64 draw = RecordWindowSerial();
            // (those of the draw being set up stand last)
            const auto kept = std::ranges::find_if(index_reads, [draw](const IndexRead& read) { return draw != 0 && read.draw == draw; });
            index_reads.erase(index_reads.begin(), kept);
            index_reads_begin = ~u64{0};
            index_reads_end = 0;
            for (const IndexRead& read : index_reads) {
                index_reads_begin = (std::min)(index_reads_begin, read.begin);
                index_reads_end = (std::max)(index_reads_end, read.end);
            }
        }
        if (!window_reads.empty()) [[unlikely]] {
            const u64 draw = RecordWindowSerial();
            std::erase_if(window_reads, [draw](const WindowRead& read) {
                return draw == 0 || read.last != draw;
            });
            for (WindowRead& read : window_reads) {
                read.first = draw;
            }
        }
        if (break_site_stats) [[unlikely]] {
            BreakSiteStats& stats = *break_site_stats;
            std::scoped_lock lock{stats.mutex};
            const u64 draws = DrawsSoFar() - stats.pass_draws_begin;
            std::string key = fmt::format(
                "end={}@{} {} bt={}",
                VideoCommon::Nx2Perf::break_reason_names[static_cast<size_t>(reason)],
                BreakSiteName(site), stats.pass_desc, BreakSiteBacktrace(stats.image_base));
            if (reason == VideoCommon::Nx2Perf::BreakReason::Other) {
                auto& entry = stats.other[key];
                ++entry.count;
                entry.draws += draws;
            }
            stats.pending = true;
            stats.pending_key = std::move(key);
            stats.pending_draws = draws;
            stats.between.clear();
            stats.between_count = 0;
#ifdef NX2_COH_DIAG
            if (stats.fragbar_open && stats.fragbar_began) {
                stats.CloseFragbar();
            }
#endif
        }
        VideoCommon::Nx2Perf::BreakEnd(reason);
        state.last_end_reason = reason;
        if (VideoCommon::GpuCensus::On()) [[unlikely]] {
            // KK's render encoder size classes (MESA_KK_STATS): big from 1280x720 pixels.
            census_pass_end = {
                .reason = reason,
                .site = VideoCommon::GpuCensus::Intern(reason, VideoCommon::GpuCensus::Barrier::None,
                                                       site),
                .big = u64{state.render_area.width} * state.render_area.height >= 1280 * 720,
                .pending = true,
            };
            VideoCommon::GpuCensus::NotePassEnd(reason, census_pass_end.big, census_pass_end.site);
        }
        if (std::exchange(renderpass_query, false)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpWithQuery);
        }

        query_cache->CounterClose(VideoCommon::QueryType::StreamingByteCount);

        // Log render pass end
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            GPU::Logging::GPULogger::GetInstance().LogRenderPassEnd();
        }

        query_cache->CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, false);
        query_cache->NotifySegment(false);

        Record([num_images = num_renderpass_images,
                       images = renderpass_images,
                       ranges = renderpass_image_ranges,
                       has_transform_feedback = device.IsExtTransformFeedbackSupported(),
                       memory_written = std::exchange(renderpass_memory_written, false)](
                          vk::CommandBuffer cmdbuf) {
            std::array<VkImageMemoryBarrier, 9> barriers;
            for (size_t i = 0; i < num_images; ++i) {
                const VkImageSubresourceRange& range = ranges[i];
                const bool is_color = (range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
                const bool is_depth_stencil = (range.aspectMask
                                              & (VK_IMAGE_ASPECT_DEPTH_BIT
                                                 | VK_IMAGE_ASPECT_STENCIL_BIT)) !=0;

                VkAccessFlags src_access = 0;

                if (is_color)
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                else if (is_depth_stencil)
                    src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                else
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                  | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

                barriers[i] = VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = src_access,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = images[i],
                        .subresourceRange = range,
                };
            }
            cmdbuf.EndRenderPass();
            VkPipelineStageFlags src_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkPipelineStageFlags dst_stages = vk::PIPELINE_STAGE_GRAPHICS_COMPUTE;
            if (memory_written) {
                src_stages |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
                dst_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            }
            cmdbuf.PipelineBarrier(src_stages, dst_stages, 0,
                                   vk::Span(&RENDERPASS_MEMORY_BARRIER, memory_written ? 1 : 0),
                                   nullptr, vk::Span(barriers.data(), num_images));
            if (has_transform_feedback) {
                static constexpr VkMemoryBarrier XFB_OUTPUT_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                                     VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
                    // Any later read: vertex input, storage reads in shaders, byte-count draws.
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                           VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                           vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       0, XFB_OUTPUT_BARRIER);
            }
        });

        state.renderpass = VkRenderPass{};
        num_renderpass_images = 0;
        pass_slot = nullptr; // its begin command owns the vector
        if (on_render_pass_end) {
            on_render_pass_end();
        }
    }


void Scheduler::AcquireNewChunk() {
    std::scoped_lock rl{reserve_mutex};

    if (chunk_reserve.empty()) {
        // If we don't have anything reserved, we need to make a new chunk.
        chunk = std::make_unique<CommandChunk>();
    } else {
        // Otherwise, we can just take from the reserve.
        chunk = std::move(chunk_reserve.back());
        chunk_reserve.pop_back();
    }
}

} // namespace Vulkan
