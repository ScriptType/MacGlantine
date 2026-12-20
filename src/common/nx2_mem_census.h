// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"

/// Memory census (`memcensus {json}` log line, texture cache TickFrame): one line per 600 frames
/// and when the process footprint or the driver's device memory reaches a new peak.
/// EDEN_NX2_MEMCENSUS: 0 off, 1 (default) cheap fields, 2 also guest RAM resident (mincore).
/// Subsystems publish their sizes here with plain relaxed stores (safe in profiled hot code).
namespace Common::MemCensus {

enum class Gauge : u32 {
    BufferCacheBytes, ///< Buffer cache total (its 600-frame count)
    BufferCacheCount,
    DirectLiveBytes,   ///< nx2direct live window bytes
    DirectStickyBytes, ///< nx2direct bytes against the sticky cap
    TileBytes,         ///< Sparse tiles the game maps (nx2:gpu 216)
    GpuOnlyTileBytes,  ///< GPU-only region memory the game maps
    SpillRequests,     ///< Compute shared-memory spill buffers requested (staging pool)
    SpillFullRequests, ///< Of them, with all slots (an indirect dispatch)
    SpillBytes,        ///< Bytes those requests asked for
    StagingBytes,      ///< Staging pool buffers alive (all sizes)
    StagingBigCount,   ///< Of them, buffers of 64 MiB and more
    StagingBigBytes,
    StagingBigPeak,    ///< Most big staging buffers alive at once (this run)
    GraphicsPipelines, ///< Live graphics pipelines
    ComputePipelines,
    PipelineInfoBytes, ///< Their own Shader::Info copies (1 per compute pipeline; graphics pipelines share the shader reuse cache's, which this does not count)
    ClearGranules,     ///< Dirty 64 KiB guest granules HostMemory::ClearBackingRegion zeroed
    ClearBytes,        ///< Bytes it zeroed (memset)
    VectorDecommits,   ///< SparseLargeVector pages decommitted (MADV_FREE + memset)
    VectorDecommitBytes,
    PageTableCommittedBytes, ///< The application page table's committed entry storage (set at
                             ///< each guest map/unmap; unmaps no longer decommit it)
    SparseBinds,       ///< vkQueueBindSparse calls (texture cache SparseLayers)
    StagingInFlight,     ///< Staging pool bytes the GPU may still read (its budget's measure)
    StagingInFlightPeak, ///< The most since the last 600-frame log
    StagingWaits,        ///< Waits for submitted work over the staging budget (this run)
    StagingFlushes,      ///< Submits made to be able to wait (this run)
    StagingRetries,      ///< Staging buffer allocations that failed and were tried again
    SparseBindOps,       ///< Tile runs and mip tails in the sparse binds of images by tile
    SparseBindMaxOps,    ///< The most in one vkQueueBindSparse
    SparseBindNs,        ///< Time the submit thread spent in those vkQueueBindSparse calls
    SparseBindMaxNs,     ///< The longest of them
    StagingOverBudget,   ///< Staging hand-outs that left more in flight than the budget (an
                         ///< upload forced while a dispatch is set up, a request over the budget)
    TileMaps,          ///< nx2:gpu 216 map requests (this run)
    TileUnmaps,        ///< nx2:gpu 216 unmap requests (this run)
    TileUnmapWhole,    ///< Of the unmaps in sparse regions: covering whole 16 KiB host tiles
    TileUnmapPartial,  ///< ... or not (start or size not a multiple of 16 KiB)
    TileUnmapBytes,
    TileMapWhole,      ///< Maps in sparse regions, likewise
    TileMapPartial,
    GpuOnlyMaps,       ///< nx2:gpu 216 maps / unmaps in GPU-only regions (not the arrays' sparse regions)
    GpuOnlyUnmaps,
    TileHeldMoves,     ///< Held tiles a whole-layer bind moved to a slot of their own (this run)
    AliasSyncsHeld,    ///< Uses of an array with shared tiles that put its alias copies off
    GpuWritesHeldLayers, ///< Layers with memory a direct GPU write went into while the array's
                         ///< refresh was incomplete (tiles there may wait for other memory)
    GcFramesNormal,      ///< Frames the texture collector ran with room left (this run) ...
    GcFramesHigh,        ///< ... at or over "expected" (GPU-written images are written back) ...
    GcFramesAggressive,  ///< ... at or over "critical" (three in a row: indexed from the first)
    GcWritebacks,        ///< GPU-written images the collector copied into guest memory (this run)
    GcWritebackBytes,    ///< Their bytes
    CensusFrame,       ///< Texture cache ticks (the census's frame count)
    Count,
};

inline std::array<std::atomic<u64>, static_cast<size_t>(Gauge::Count)> g_gauges{};

inline void Set(Gauge gauge, u64 value) noexcept {
    g_gauges[static_cast<size_t>(gauge)].store(value, std::memory_order_relaxed);
}

inline void Add(Gauge gauge, u64 value) noexcept {
    g_gauges[static_cast<size_t>(gauge)].fetch_add(value, std::memory_order_relaxed);
}

[[nodiscard]] inline u64 Get(Gauge gauge) noexcept {
    return g_gauges[static_cast<size_t>(gauge)].load(std::memory_order_relaxed);
}

/// An allocation worth an early census line: an image of 64 MiB or more (`sparse_bind` false) or a
/// sparse bind (any size). The next texture cache tick logs a line (at most one per 100 ms).
[[gnu::noinline]] void NoteEvent(u64 bytes, bool sparse_bind) noexcept;
/// The pending event (largest bytes, 0: none) and whether it was a sparse bind; clears it.
[[nodiscard]] u64 TakeEvent(bool& sparse_bind) noexcept;

/// The parts of [gpu_address, +size) the game's mapped sparse tiles cover, in address order
/// (page-exact tile map of nx2:gpu 216, Nx2GpuMemoryRegistry); empty without a registered query.
/// Tiles: {GPU address, CPU address of the game memory behind it, size}.
using Ranges = std::vector<std::pair<u64, u64>>;
using Tiles = std::vector<std::array<u64, 3>>;
void SetTileQuery(std::function<Tiles(u64 gpu_address, u64 size)> query) noexcept;
[[nodiscard]] Tiles MappedTiles(u64 gpu_address, u64 size) noexcept;
[[nodiscard]] Ranges MappedTileRanges(u64 gpu_address, u64 size) noexcept;

/// Queues `job` for the census worker thread (all census work outside the frame), in order.
/// False (job dropped) when 8 jobs are already waiting.
bool PostDetail(std::function<void()> job) noexcept;
/// Waits for a running job (owners of what jobs reference call it before they go).
void DrainDetail() noexcept;

/// "fn+off <- fn+off ..." of the caller's stack (`frames` frames after `skip`), demangled.
[[nodiscard]] std::string Backtrace(int skip, int frames) noexcept;

/// Size from which staging buffers and upload requests get a memcensus_staging / memcensus_upload
/// line: EDEN_NX2_MEMCENSUS_LOG_MIB (default 64), read once.
[[nodiscard]] u64 LogBytes() noexcept;

/// EDEN_NX2_MEMCENSUS, read once.
[[nodiscard]] int Level() noexcept;

/// The guest DRAM backing (Core::DeviceMemory), for the resident count at level 2.
void SetGuestBacking(const void* base, size_t size) noexcept;

/// Guest kernel memory pools (Kernel::KMemoryManager::Pool order).
constexpr size_t NumPools = 4; ///< Application, Applet, System, SystemNonSecure (graphics server)
void ClearPools() noexcept;
/// A pool's range as an offset into the DRAM backing (KMemoryManager::Initialize).
void AddPoolRange(u32 pool, u64 offset, u64 size) noexcept;

using BlockFn = std::function<void(u64 offset, u64 size)>;
/// The kernel's walk over its free page blocks (backing offsets); nullptr: none.
void SetFreeWalker(std::function<void(const BlockFn&)> walker) noexcept;

/// HostMemory's granule states (dirty = may hold non-zero data).
void SetGranules(const std::atomic<u8>* states, size_t count, u32 shift, u8 dirty_bit) noexcept;

/// mincore of the whole guest backing (level 2): one status byte per host page.
struct GuestMap {
    const u8* base{};
    size_t size{};
    size_t page{};
    std::vector<char> incore;
    struct Pool {
        u32 pool;
        u64 offset;
        u64 size;
    };
    std::vector<Pool> pools; ///< Snapshot of the pool ranges
    /// Pool of a backing offset, NumPools when in none.
    [[nodiscard]] u32 PoolOf(size_t offset) const noexcept {
        for (const Pool& range : pools) {
            if (offset >= range.offset && offset - range.offset < range.size) {
                return range.pool;
            }
        }
        return static_cast<u32>(NumPools);
    }
    /// The backing offset of a host pointer, or `size` when outside.
    [[nodiscard]] size_t OffsetOf(const void* pointer) const noexcept {
        const auto* const p = static_cast<const u8*>(pointer);
        return base != nullptr && p >= base && p < base + size ? static_cast<size_t>(p - base) : size;
    }
    [[nodiscard]] bool Resident(size_t offset) const noexcept {
        return offset < size && (incore[offset / page] & 1) != 0;
    }
};

struct HostStats {
    u64 phys_footprint{};
    u64 phys_footprint_peak{};
    u64 internal{};           ///< task_vm_info internal (anonymous, resident)
    u64 compressed{};         ///< task_vm_info compressed
    u64 graphics_footprint{}; ///< ledger_tag_graphics_footprint (+ its compressed part separately)
    u64 graphics_footprint_compressed{};
    u64 host_ram{};
    u64 malloc_in_use{};
    // Level 2 only (mincore over the backing, granule states, kernel free blocks):
    u64 guest_resident{};
    u64 guest_dirty{}; ///< resident and modified
    std::array<u64, NumPools> pool_size{};
    std::array<u64, NumPools> pool_resident{};
    std::array<u64, NumPools> pool_dirty{};
    u64 free_bytes{};          ///< kernel free blocks
    u64 free_dirty_granules{}; ///< of them, in granules marked dirty (may hold data)
    u64 free_resident{};       ///< of them, resident on the host
};

/// The process's physical footprint (task_info), 0 where unknown. Cheap.
[[nodiscard]] u64 PhysFootprint() noexcept;

/// Footprint and its peak, host RAM, malloc in use; with `guest` the level-2 guest figures, and
/// the backing's mincore map in `map` when given.
[[nodiscard]] HostStats ReadHost(bool guest, GuestMap* map = nullptr) noexcept;

} // namespace Common::MemCensus
