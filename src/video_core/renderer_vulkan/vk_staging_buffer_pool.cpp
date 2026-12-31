// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <utility>
#include <vector>

#include <fmt/ranges.h>

#include "common/nx2_host_fault.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/nx2_mem_census.h"
#include "common/nx2_mem_profile.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
namespace {

using namespace Common::Literals;

// Maximum potential alignment of a Vulkan buffer
constexpr VkDeviceSize MAX_ALIGNMENT = 256;

// Stream buffer size in bytes
// *NIX drivers are more sensitive to increased buffers for streaming.
// Windows ones however, can intake bigger buffers and generally do not OOM.
// - GTX 960 on Windows will not OOM with 256mib
// - GT 1030 on ^NIX will OOM with 256mib
#if defined(__FreeBSD__)
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 128_MiB;
#else
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 256_MiB;
#endif

// Unused space after the end of the stream buffer. Constant buffers are bound from it and the
// shaders declare each one at its full 64 KiB, so Metal checks 64 KiB from the binding offset
// against the end of the buffer ("argument c3[0] ... has space for 26624 bytes, but argument has a
// length(65536)"). The tail is never handed out, so every binding has the full 64 KiB behind it.
constexpr VkDeviceSize STREAM_BUFFER_TAIL = 64_KiB;

// Requests over LargeMin get a buffer of their size rounded up to LargeAlign, not to a power of
// two (341 MiB of data took 512 MiB), and any free buffer of the large classes that holds them
// serves them. The large classes are swept every frame.
constexpr size_t LargeMin = 64_MiB;
constexpr size_t LargeAlign = 16_MiB;
constexpr size_t LargeFirstLevel = 27; // sizes over 64 MiB
constexpr size_t LargeLevelEnd = 40;
// Frames a free large buffer is kept for the next request (a stream of layer uploads takes the
// same buffer again instead of a new one whose pages must be faulted in).
constexpr u64 LargeGraceFrames = 4;

[[nodiscard]] constexpr u64 BufferSize(size_t size) noexcept {
    return size > LargeMin ? Common::AlignUp(u64{size}, u64{LargeAlign})
                           : u64{1} << Common::Log2Ceil<u64>(u64{size});
}

size_t GetStreamBufferSize(const Device& device) {
    if (!device.HasDebuggingToolAttached()) {
        // (Common::MemProfile stream_buffer: 64 MiB in the Low profile.)
        return (std::min<size_t>)(MAX_STREAM_BUFFER_SIZE, Common::MemProfile::Get().stream_buffer);
    }

    VkDeviceSize size{0};
    bool has_device_local_host_visible_heap{};
    ForEachDeviceLocalHostVisibleHeap(device, [&size, &has_device_local_host_visible_heap](
                                                  size_t index, VkMemoryHeap& heap) {
        has_device_local_host_visible_heap = true;
        size = (std::max)(size, heap.size);
    });
    if (has_device_local_host_visible_heap) {
        // If rebar is not supported, cut the max heap size to 40%. This will allow 2 captures to be
        // loaded at the same time in RenderDoc. If rebar is supported, this shouldn't be an issue
        // as the heap will be much larger.
        if (size <= MAX_STREAM_BUFFER_SIZE) {
            size = size * 40 / 100;
        }
    } else {
        size = MAX_STREAM_BUFFER_SIZE;
    }
    return (std::min)(Common::AlignUp(size, MAX_ALIGNMENT), MAX_STREAM_BUFFER_SIZE);
}
} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Device& device_, MemoryAllocator& memory_allocator_,
                                     Scheduler& scheduler_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      stream_buffer_size{GetStreamBufferSize(device)},
      region_size{stream_buffer_size / StagingBufferPool::NUM_SYNCS},
      budget{Common::MemProfile::Get().staging_budget} {
    VkBufferCreateInfo stream_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = stream_buffer_size + STREAM_BUFFER_TAIL,
        // TRANSFER_DST: direct memory copies pending GPU writes into uniform snapshots.
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, // shadow-bound vertex buffers
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    stream_buffer = VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Staging, memory_allocator.CreateBuffer(stream_ci, MemoryUsage::Stream));
    if (device.HasDebuggingToolAttached()) {
        stream_buffer.SetObjectNameEXT("Stream Buffer");
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_buffer_address = device.GetLogical().GetBufferDeviceAddress(*stream_buffer);
    }
    stream_pointer = stream_buffer.Mapped();
    ASSERT_MSG(!stream_pointer.empty(), "Stream buffer must be host visible!");
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(size_t size, MemoryUsage usage, bool deferred) {
    if (!deferred && usage == MemoryUsage::Upload && size <= region_size) {
        return GetStreamBuffer(size);
    }
    return GetStagingBuffer(size, usage, deferred);
}

StagingBufferRef StagingBufferPool::RequestForOperation(size_t size) {
    return size <= region_size ? GetStreamBuffer(size, 0, false)
                               : GetStagingBuffer(size, MemoryUsage::Upload, false, false);
}

StagingBufferRef StagingBufferPool::RequestUniform(size_t size) {
    StagingBufferRef ref =
        size <= region_size
            ? GetStreamBuffer(size, STREAM_BUFFER_TAIL)
            : GetStagingBuffer((std::max)(size, size_t{STREAM_BUFFER_TAIL}), MemoryUsage::Upload);
    // The requested bytes only (the padding stays behind them in the buffer): callers compare the
    // span's size with what they asked for (ShadowUpload's reuse check).
    ref.mapped_span = ref.mapped_span.first(size);
    return ref;
}

void StagingBufferPool::FreeDeferred(StagingBufferRef& ref) {
    auto& entries = GetCache(ref.usage)[ref.log2_level].entries;
    const auto is_this_one = [&ref](const StagingBuffer& entry) {
        return entry.index == ref.index;
    };
    auto it = std::find_if(entries.begin(), entries.end(), is_this_one);
    ASSERT(it != entries.end());
    ASSERT(it->deferred);
    it->tick = scheduler.CurrentTick();
    it->deferred = false;
}

void StagingBufferPool::TickFrame() {
    current_delete_level = (current_delete_level + 1) % NUM_LEVELS;

    ReleaseCache(MemoryUsage::DeviceLocal);
    ReleaseCache(MemoryUsage::Upload);
    ReleaseCache(MemoryUsage::Download);
    ++frame_index;
    grown_bytes = 0;
    SweepLarge(LargeGraceFrames);
}

void StagingBufferPool::SweepLarge(u64 grace) {
    for (StagingBuffersCache* const cache : {&device_local_cache, &upload_cache, &download_cache}) {
        for (size_t level = LargeFirstLevel; level < LargeLevelEnd; ++level) {
            StagingBuffers& staging = (*cache)[level];
            const size_t erased = std::erase_if(staging.entries, [&](const StagingBuffer& entry) {
                if (entry.deferred || frame_index - entry.frame < grace ||
                    !scheduler.IsFreeRecorded(entry.tick) ||
                    Common::HostFault::GpuUnfinished()) {
                    return false;
                }
                NoteCensus(entry.size, -1);
                if (entry.size >= Common::MemCensus::LogBytes()) {
                    LogBigStaging(entry, false);
                }
                return true;
            });
            if (erased != 0) {
                staging.delete_index = 0;
                staging.iterate_index = 0;
            }
        }
    }
    ReleaseDone();
}

void StagingBufferPool::NoteInFlight(u64 bytes, bool deferred) noexcept {
    if (deferred) {
        return; // held until FreeDeferred: no tick to wait for
    }
    namespace MC = Common::MemCensus;
    const u64 tick = scheduler.CurrentTick();
    try {
        if (!in_flight.empty() && in_flight.back().first == tick) {
            in_flight.back().second += bytes;
        } else {
            in_flight.emplace_back(tick, bytes);
        }
    } catch (...) {
        return; // out of memory for the note: uncounted
    }
    in_flight_bytes += bytes;
    if (in_flight_bytes > budget) {
        MC::Add(MC::Gauge::StagingOverBudget, 1);
    }
    MC::Set(MC::Gauge::StagingInFlight, in_flight_bytes);
    if (in_flight_bytes > MC::Get(MC::Gauge::StagingInFlightPeak)) {
        MC::Set(MC::Gauge::StagingInFlightPeak, in_flight_bytes);
    }
}

void StagingBufferPool::ReleaseDone(u64 done_tick) {
    while (!in_flight.empty() && (scheduler.RecordedTick(in_flight.front().first) <= done_tick ||
                                  scheduler.IsFreeRecorded(in_flight.front().first))) {
        in_flight_bytes -= in_flight.front().second;
        in_flight.pop_front();
    }
    Common::MemCensus::Set(Common::MemCensus::Gauge::StagingInFlight, in_flight_bytes);
}

void StagingBufferPool::Quarantine() noexcept {
    // A cancelled budget wait cannot retire its entry. Exclude all existing buffers
    // until teardown; new allocations will never reach the closed submission queue.
    quarantined = true;
    for (StagingBuffersCache* const cache : {&device_local_cache, &upload_cache, &download_cache}) {
        for (StagingBuffers& staging : *cache) {
            for (StagingBuffer& entry : staging.entries) {
                entry.size = 0;
            }
        }
    }
}

bool StagingBufferPool::Reserve(size_t size, bool may_flush, bool may_wait) {
    if (Common::HostFault::GpuUnfinished() && !quarantined) [[unlikely]] {
        Quarantine();
    }
    size = BufferSize(size); // what a buffer for it takes
    if (in_flight_bytes + size <= budget) {
        return true;
    }
    ReleaseDone();
    if (in_flight_bytes + size <= budget || in_flight.empty()) {
        return true;
    }
    if (!may_wait) {
        return false; // NoteInFlight counts the excess; never reuse an active buffer.
    }
    namespace MC = Common::MemCensus;
    u64 current_tick = scheduler.CurrentTick();
    if (may_flush && scheduler.RecordWindowDepth() == 0 &&
        scheduler.RecordedTick(in_flight.front().first) >= current_tick) {
        // Only the tick being recorded holds staging: submitted (no wait here), so that it can
        // be waited for below like any older one. (Not inside a record window: what was noted
        // in it counts as recorded in the current tick whatever is submitted.)
        scheduler.Flush();
        MC::Add(MC::Gauge::StagingFlushes, 1);
        current_tick = scheduler.CurrentTick();
    }
    while (in_flight_bytes + size > budget && !in_flight.empty()) {
        const u64 tick = scheduler.RecordedTick(in_flight.front().first);
        if (tick >= current_tick) {
            break; // not submitted (a draw is being set up): this request goes over the budget
        }
        if (!scheduler.Wait(tick)) [[unlikely]] {
            Quarantine();
            return false;
        }
        MC::Add(MC::Gauge::StagingWaits, 1);
        ReleaseDone(tick);
    }
    return in_flight_bytes + size <= budget || in_flight.empty();
}

bool StagingBufferPool::HasRoom(size_t size) {
    size = BufferSize(size);
    if (in_flight_bytes + size > budget) {
        ReleaseDone();
    }
    return in_flight_bytes + size <= budget || in_flight.empty();
}

void StagingBufferPool::WaitSubmitted() {
    const u64 current_tick = scheduler.CurrentTick();
    while (!in_flight.empty()) {
        const u64 tick = scheduler.RecordedTick(in_flight.front().first);
        if (tick >= current_tick) {
            break;
        }
        if (!scheduler.Wait(tick)) [[unlikely]] {
            Quarantine();
            return;
        }
        ReleaseDone(tick);
    }
}

StagingBufferRef StagingBufferPool::GetStreamBuffer(size_t size, size_t spill_min, bool may_wait) {
    const u64 current_tick = scheduler.CurrentTick();
    // The regions the cursor has left since the last mark were written in this tick or before:
    // marked now, as a request handed out would, before the wrap check reads region 0's tick.
    std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + Region(iterator),
              current_tick);
    used_iterator = iterator;
    const bool wraps = iterator + size >= stream_buffer_size;
    // Asked before the cursor moves: once it is back at the start, the region it is in counts as
    // checked (free_iterator), and later requests would be handed space in it unchecked, over
    // data whose copies have not run yet. A busy start leaves the cursor at the end, so the next
    // request that wraps asks again.
    if ((wraps && AreRegionsActive(0, Region(size) + 1)) ||
        AreRegionsActive(Region(free_iterator) + 1,
                         (std::min)(Region(iterator + size) + 1, NUM_SYNCS))) {
        // Avoid waiting for the previous usages to be free
        return GetStagingBuffer((std::max)(size, spill_min), MemoryUsage::Upload, false, may_wait);
    }
    free_iterator = (std::max)(free_iterator, iterator + size);

    if (wraps) {
        std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + NUM_SYNCS,
                  current_tick);
        used_iterator = 0;
        iterator = 0;
        free_iterator = size;
    }
    const size_t offset = iterator;
    iterator = Common::AlignUp(iterator + size, MAX_ALIGNMENT);
    return StagingBufferRef{
        .buffer = *stream_buffer,
        .device_address = stream_buffer_address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = stream_pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
    };
}

bool StagingBufferPool::AreRegionsActive(size_t region_begin, size_t region_end) const {
    // Slices are handed out (and their ticks noted) before the work reading them is recorded:
    // lifted past a submit in between (Scheduler::RecordedTick).
    return std::any_of(sync_ticks.begin() + region_begin, sync_ticks.begin() + region_end,
                       [this](u64 sync_tick) { return !scheduler.IsFreeRecorded(sync_tick); });
};

StagingBufferRef StagingBufferPool::GetStagingBuffer(size_t size, MemoryUsage usage,
                                                     bool deferred, bool may_wait) {
    Reserve(size, false, may_wait);
    if (const std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, deferred)) {
        return *ref;
    }
    return CreateStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StagingBufferPool::TryGetReservedBuffer(size_t size,
                                                                        MemoryUsage usage,
                                                                        bool deferred) {
    StagingBuffers& cache_level = GetCache(usage)[Common::Log2Ceil(size)];

    // (A large class holds buffers of several sizes: one that holds the request. One bitwise
    // condition: the control flow stays as it was profiled.)
    const auto is_free = [this, size](const StagingBuffer& entry) {
        return (!entry.deferred & (entry.size >= size)) &&
               scheduler.IsFreeRecorded(entry.tick);
    };
    auto& entries = cache_level.entries;
    const auto hint_it = entries.begin() + cache_level.iterate_index;
    auto it = std::find_if(entries.begin() + cache_level.iterate_index, entries.end(), is_free);
    if (it == entries.end()) {
        it = std::find_if(entries.begin(), hint_it, is_free);
        if (it == hint_it) {
            return std::nullopt;
        }
    }
    cache_level.iterate_index = std::distance(entries.begin(), it) + 1;
    ++it->census_reuses;
    it->tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick();
    it->frame = frame_index;
    ASSERT(!it->deferred);
    it->deferred = deferred;
    NoteInFlight(it->size, deferred);
    return it->Ref();
}

std::optional<StagingBufferRef> StagingBufferPool::TryGetLargerBuffer(size_t size,
                                                                      MemoryUsage usage,
                                                                      bool deferred) {
    StagingBuffersCache& cache = GetCache(usage);
    for (size_t level = Common::Log2Ceil<u64>(u64{size}) + 1; level < LargeLevelEnd; ++level) {
        for (StagingBuffer& entry : cache[level].entries) {
            if (entry.deferred || !scheduler.IsFreeRecorded(entry.tick) || entry.size < size) {
                continue; // (size: a quarantined buffer, see Quarantine)
            }
            entry.tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick();
            entry.frame = frame_index;
            entry.deferred = deferred;
            NoteInFlight(entry.size, deferred);
            return entry.Ref();
        }
    }
    return std::nullopt;
}

vk::Buffer StagingBufferPool::CreateBufferRetrying(const VkBufferCreateInfo& buffer_ci,
                                                   MemoryUsage usage) {
    try {
        return VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Staging, memory_allocator.CreateBuffer(buffer_ci, usage), usage == MemoryUsage::Download);
    } catch (const vk::Exception& exception) {
        if (exception.GetResult() != VK_ERROR_OUT_OF_DEVICE_MEMORY &&
            exception.GetResult() != VK_ERROR_OUT_OF_HOST_MEMORY) {
            throw;
        }
        LOG_WARNING(Render_Vulkan, "Staging buffer of {} MiB: {}; waiting for {} MiB in flight "
                                   "and trying once more",
                    buffer_ci.size >> 20, exception.what(), in_flight_bytes >> 20);
    }
    Common::MemCensus::Add(Common::MemCensus::Gauge::StagingRetries, 1);
    WaitSubmitted();
    SweepLarge(0);
    return VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Staging, memory_allocator.CreateBuffer(buffer_ci, usage), usage == MemoryUsage::Download);
}

StagingBufferRef StagingBufferPool::CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred) {
    if (size > LargeMin) {
        if (const std::optional<StagingBufferRef> ref = TryGetLargerBuffer(size, usage, deferred)) {
            return *ref;
        }
    }
    // (The size class of a large buffer is that of the request: LargeAlign divides the classes'
    // bounds.)
    const u32 log2_size = static_cast<u32>(Common::Log2Ceil<u64>(u64{size}));
    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = BufferSize(size),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer buffer = CreateBufferRetrying(buffer_ci, usage);
    if (device.HasDebuggingToolAttached()) {
        ++buffer_index;
        buffer.SetObjectNameEXT(fmt::format("Staging Buffer {}", buffer_index).c_str());
    }
    const std::span<u8> mapped_span = buffer.Mapped();
    const VkDeviceAddress buffer_address =
        device.IsBufferDeviceAddressSupported()
            ? device.GetLogical().GetBufferDeviceAddress(*buffer)
            : VkDeviceAddress{};
    StagingBuffer& entry = GetCache(usage)[log2_size].entries.emplace_back(StagingBuffer{
        .buffer = std::move(buffer),
        .device_address = buffer_address,
        .mapped_span = mapped_span,
        .usage = usage,
        .log2_level = log2_size,
        .index = unique_ids++,
        .size = buffer_ci.size,
        .tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick(),
        .frame = frame_index,
        .deferred = deferred,
        .census_request = size,
        .census_frame = Common::MemCensus::Get(Common::MemCensus::Gauge::CensusFrame),
    });
    NoteCensus(buffer_ci.size, 1);
    NoteInFlight(buffer_ci.size, deferred);
    if (buffer_ci.size >= Common::MemCensus::LogBytes()) {
        LogBigStaging(entry, true);
    }
    // A memory census line for a frame in which the pool grows by 256 MiB or more.
    const u64 grown_before = std::exchange(grown_bytes, grown_bytes + buffer_ci.size);
    if (grown_before < 256_MiB && grown_bytes >= 256_MiB) {
        Common::MemCensus::NoteEvent(grown_bytes, false);
    }
    return entry.Ref();
}

void StagingBufferPool::LogBigStaging(const StagingBuffer& entry, bool created) noexcept {
    namespace MC = Common::MemCensus;
    if (MC::Level() <= 0) {
        return;
    }
    try {
        const char* const usage = entry.usage == MemoryUsage::Upload     ? "upload"
                                  : entry.usage == MemoryUsage::Download ? "download"
                                                                         : "device";
        const u64 frame = MC::Get(MC::Gauge::CensusFrame);
        if (created) {
            LOG_INFO(Render_Vulkan,
                     "memcensus_staging {{\"event\":\"create\",\"index\":{},\"usage\":\"{}\","
                     "\"request_mib\":{:.1f},\"size_mib\":{},\"deferred\":{},\"frame\":{},"
                     "\"tick\":{},\"big_n\":{},\"big_mib\":{},\"pool_mib\":{},\"caller\":\"{}\"}}",
                     entry.index, usage, double(entry.census_request) / double(1 << 20),
                     entry.size >> 20, entry.deferred ? 1 : 0, frame,
                     scheduler.CurrentTick(), census_big, census_big_bytes >> 20,
                     census_bytes >> 20,
                     // (Symbolising costs milliseconds on this, the frame's, thread.)
                     MC::Level() >= 2 ? MC::Backtrace(2, 5) : std::string{});
        } else {
            LOG_INFO(Render_Vulkan,
                     "memcensus_staging {{\"event\":\"free\",\"index\":{},\"usage\":\"{}\","
                     "\"request_mib\":{:.1f},\"size_mib\":{},\"created_frame\":{},\"frame\":{},"
                     "\"life_frames\":{},\"reuses\":{},\"big_n\":{},\"big_mib\":{}}}",
                     entry.index, usage, double(entry.census_request) / double(1 << 20),
                     entry.size >> 20, entry.census_frame, frame,
                     frame - entry.census_frame, entry.census_reuses, census_big,
                     census_big_bytes >> 20);
        }
    } catch (...) {
    }
}

void StagingBufferPool::NoteCensus(u64 bytes, s64 count) noexcept {
    namespace MC = Common::MemCensus;
    census_bytes += count * static_cast<s64>(bytes);
    if (bytes >= 64_MiB) {
        census_big += count;
        census_big_bytes += count * static_cast<s64>(bytes);
        MC::Set(MC::Gauge::StagingBigCount, static_cast<u64>(census_big));
        MC::Set(MC::Gauge::StagingBigBytes, static_cast<u64>(census_big_bytes));
        if (static_cast<u64>(census_big) > MC::Get(MC::Gauge::StagingBigPeak)) {
            MC::Set(MC::Gauge::StagingBigPeak, static_cast<u64>(census_big));
        }
    }
    MC::Set(MC::Gauge::StagingBytes, static_cast<u64>(census_bytes));
}

StagingBufferPool::StagingBuffersCache& StagingBufferPool::GetCache(MemoryUsage usage) {
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        return device_local_cache;
    case MemoryUsage::Upload:
        return upload_cache;
    case MemoryUsage::Download:
        return download_cache;
    default:
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return upload_cache;
    }
}

void StagingBufferPool::ReleaseCache(MemoryUsage usage) {
    ReleaseLevel(GetCache(usage), current_delete_level);
}

void StagingBufferPool::ReleaseLevel(StagingBuffersCache& cache, size_t log2) {
    constexpr size_t deletions_per_tick = 16;
    auto& staging = cache[log2];
    auto& entries = staging.entries;
    const size_t old_size = entries.size();

    // (Not after a fault the GPU did not finish its work after: Common::HostFault.)
    const auto is_deletable = [this](const StagingBuffer& entry) {
        return (u32{!Common::HostFault::GpuUnfinished()} & u32{scheduler.IsFreeRecorded(entry.tick)}) != 0;
    };
    const size_t begin_offset = staging.delete_index;
    const size_t end_offset = (std::min)(begin_offset + deletions_per_tick, old_size);
    const auto begin = entries.begin() + begin_offset;
    const auto end = entries.begin() + end_offset;
    for (auto it = begin; it != end; ++it) {
        if (is_deletable(*it)) {
            NoteCensus(it->size, -1);
            if (it->size >= Common::MemCensus::LogBytes()) {
                LogBigStaging(*it, false);
            }
        }
    }
    entries.erase(std::remove_if(begin, end, is_deletable), end);

    const size_t new_size = entries.size();
    staging.delete_index += deletions_per_tick;
    if (staging.delete_index >= new_size) {
        staging.delete_index = 0;
    }
    if (staging.iterate_index > new_size) {
        staging.iterate_index = 0;
    }
}

} // namespace Vulkan
