// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <climits>
#include <deque>
#include <vector>

#include "common/common_types.h"

#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct StagingBufferRef {
    VkBuffer buffer;
    VkDeviceAddress device_address;
    VkDeviceSize offset;
    std::span<u8> mapped_span;
    MemoryUsage usage;
    u32 log2_level;
    u64 index;
};

class StagingBufferPool {
public:
    static constexpr size_t NUM_SYNCS = 16;

    explicit StagingBufferPool(const Device& device, MemoryAllocator& memory_allocator,
                               Scheduler& scheduler);
    ~StagingBufferPool();

    StagingBufferRef Request(size_t size, MemoryUsage usage, bool deferred = false);
    /// A copy needed by the operation being recorded. It cannot be put off, and this is not
    /// a point at which to submit or wait. Stream first, otherwise charge even over budget.
    StagingBufferRef RequestForOperation(size_t size);
    /// An upload slice that may be bound as a uniform buffer: Metal checks the shader's declared
    /// 64 KiB from the binding offset against the end of the buffer. The stream buffer has that
    /// tail; a staging buffer taken instead (ring busy, or too large) holds at least 64 KiB.
    StagingBufferRef RequestUniform(size_t size);
    void FreeDeferred(StagingBufferRef& ref);

    /// The staging budget (Common::MemProfile staging_budget): the bytes of staging buffers,
    /// other than the stream buffer, that the GPU may still read at one time.
    [[nodiscard]] u64 Budget() const noexcept {
        return budget;
    }
    /// Before `size` bytes of staging are taken: while they would go over the budget, waits for
    /// the oldest staging whose work is already submitted. With `may_flush` and only the tick
    /// being recorded holding staging, that tick is submitted first (the caller is at a point
    /// where a submit loses nothing: no draw or dispatch is being set up). Every request the
    /// stream buffer does not serve does this with `may_flush` false. Unless `may_wait` is false,
    /// a request larger than the
    /// budget is served once nothing else is in flight. False when the request would still go
    /// over the budget (only staging of the tick being recorded is left, and it could not be
    /// submitted): a caller that can put the work off does.
    [[gnu::noinline]] bool Reserve(size_t size, bool may_flush, bool may_wait = true);
    /// Whether a request for `size` bytes would stay in the budget now. It waits for nothing.
    [[nodiscard]] bool HasRoom(size_t size);

    [[nodiscard]] VkBuffer StreamBuf() const noexcept {
        return *stream_buffer;
    }

    /// The stream slice named by a buffer descriptor or its absolute device address.
    /// A spill is a different buffer. Never read beyond the descriptor or into the tail.
    [[nodiscard]] std::span<const u8> StreamUpload(VkBuffer buffer, VkDeviceAddress address,
                                                    VkDeviceSize offset, VkDeviceSize size) const {
        if (address) {
            if (!stream_buffer_address || address < stream_buffer_address) return {};
            offset = address - stream_buffer_address;
        } else if (!buffer || buffer != *stream_buffer) {
            return {};
        }
        if (offset >= stream_buffer_size || size > stream_buffer_size - offset) return {};
        return stream_pointer.subspan(offset, size);
    }

    void TickFrame();

private:
    struct StreamBufferCommit {
        size_t upper_bound;
        u64 tick;
    };

    struct StagingBuffer {
        vk::Buffer buffer;
        VkDeviceAddress device_address;
        std::span<u8> mapped_span;
        MemoryUsage usage;
        u32 log2_level;
        u64 index;
        u64 size = 0;  ///< The buffer's bytes (mapped_span is empty for memory that is not mapped)
        u64 tick = 0;
        u64 frame = 0; ///< TickFrame count when it was last handed out (large classes' sweep)
        bool deferred{};
        // Memory census (buffers of 64 MiB and more): request size, census frame at creation,
        // times handed out again.
        u64 census_request{};
        u64 census_frame{};
        u32 census_reuses{};

        StagingBufferRef Ref() const noexcept {
            return {
                .buffer = *buffer,
                .device_address = device_address,
                .offset = 0,
                .mapped_span = mapped_span,
                .usage = usage,
                .log2_level = log2_level,
                .index = index,
            };
        }
    };

    struct StagingBuffers {
        std::vector<StagingBuffer> entries;
        size_t delete_index = 0;
        size_t iterate_index = 0;
    };

    static constexpr size_t NUM_LEVELS = sizeof(size_t) * CHAR_BIT;
    using StagingBuffersCache = std::array<StagingBuffers, NUM_LEVELS>;

    /// `spill_min`: the least size of the staging buffer taken when the ring can't serve it.
    StagingBufferRef GetStreamBuffer(size_t size, size_t spill_min = 0, bool may_wait = true);

    bool AreRegionsActive(size_t region_begin, size_t region_end) const;

    StagingBufferRef GetStagingBuffer(size_t size, MemoryUsage usage, bool deferred = false,
                                      bool may_wait = true);

    std::optional<StagingBufferRef> TryGetReservedBuffer(size_t size, MemoryUsage usage,
                                                         bool deferred);

    StagingBufferRef CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred);

    StagingBuffersCache& GetCache(MemoryUsage usage);

    void ReleaseCache(MemoryUsage usage);

    void ReleaseLevel(StagingBuffersCache& cache, size_t log2);

    /// A free buffer of a larger size class for a request over LargeMin, or none.
    std::optional<StagingBufferRef> TryGetLargerBuffer(size_t size, MemoryUsage usage,
                                                       bool deferred);

    /// memory_allocator.CreateBuffer; out of memory, everything submitted is waited for, the
    /// free large buffers go and it is tried once more (which throws if it fails again).
    vk::Buffer CreateBufferRetrying(const VkBufferCreateInfo& buffer_ci, MemoryUsage usage);

    /// Frees the large classes' buffers that are done and were not handed out for `grace`
    /// frames. Every frame (TickFrame): the other classes go one level a frame.
    [[gnu::noinline]] void SweepLarge(u64 grace);

    /// Budget: `bytes` handed out for the tick being recorded (not for a deferred request).
    /// Out of line and noexcept: its callers' control flow is profiled.
    [[gnu::noinline]] void NoteInFlight(u64 bytes, bool deferred) noexcept;
    /// Budget: forgets the staging whose work is done (and all noted up to `done_tick`).
    void ReleaseDone(u64 done_tick = 0);
    /// Waits for every tick in flight that is submitted.
    void WaitSubmitted();
    /// See the definition: after a fault the GPU did not finish its work after.
    void Quarantine() noexcept;
    bool quarantined{};

    /// Memory census: `count` buffers of `bytes` each made (+) or freed (-).
    void NoteCensus(u64 bytes, s64 count) noexcept;
    /// `memcensus_staging` line for a buffer of the census log size or more: created (with the
    /// caller's stack) or freed (with its life in census frames and its reuses).
    void LogBigStaging(const StagingBuffer& entry, bool created) noexcept;
    s64 census_bytes{};
    s64 census_big{};
    s64 census_big_bytes{};
    size_t Region(size_t iter) const noexcept {
        return iter / region_size;
    }

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    vk::Buffer stream_buffer;
    VkDeviceAddress stream_buffer_address{};
    std::span<u8> stream_pointer;
    VkDeviceSize stream_buffer_size;
    VkDeviceSize region_size;

    size_t iterator = 0;
    size_t used_iterator = 0;
    size_t free_iterator = 0;
    std::array<u64, NUM_SYNCS> sync_ticks{};

    StagingBuffersCache device_local_cache;
    StagingBuffersCache upload_cache;
    StagingBuffersCache download_cache;

    size_t current_delete_level = 0;
    u64 buffer_index = 0;
    u64 unique_ids{};

    /// (tick noted, bytes) of the staging handed out, oldest first, until its work is done.
    std::deque<std::pair<u64, u64>> in_flight;
    u64 in_flight_bytes{};
    const u64 budget;
    u64 frame_index{};
    u64 grown_bytes{}; ///< Created since the last TickFrame (census line at 256 MiB)
};

} // namespace Vulkan
