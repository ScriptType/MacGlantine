// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include <span>
#include <utility>
#include <vector>

#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "video_core/nx2_env.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_upcensus.h"

namespace Tegra {

/// EDEN_NX2_ROOT_TABLES (on; 0: off): the 3D engine's root tables are streamed as constant bank
/// 17 while the game binds no buffer there (BufferCache::BindRootTableUniform), and graphics
/// programs that read tables 1-7 are lowered to it (LoweringOptions::root_tables). Off: the bank
/// reads zeros and such programs are rejected.
namespace Nx2RootTables {
inline const bool on = [] {
    const char* const value = std::getenv("EDEN_NX2_ROOT_TABLES");
    return value == nullptr || !Common::Nx2EnvOff(value);
}();
} // namespace Nx2RootTables

// Set once a Switch 2 (Ampere, NVN2) driver is talking to the GPU. Its command streams use
// Ampere classes and the Turing+ macro ISA, which Eden's Maxwell engines don't implement.
inline std::atomic<bool> g_nx2_ampere{false};

// GPU VA nx2:gpu GetVaRange and GetUserPartition report to NVN: its in-process allocator hands
// out addresses in [Nx2GpuVaStart, Nx2GpuVaEnd), past NvRm's AllocAsEx range; the GMMU page
// tables have to cover it.
inline constexpr u64 Nx2GpuVaStart = 0x8000000ULL;
inline constexpr u64 Nx2GpuVaEnd = 0xC000000000ULL;

/// Bytes a Switch 2 GMMU sized from Nx2GpuVaEnd covers (rounded up to a power of two, as
/// AllocAsEx's Log2Ceil does; NvRm's va_range_end can only make it larger). A range past it is
/// left mapped by the page tables, so its backing must stay.
inline constexpr u64 Nx2GpuAddressSpaceSize = 1ULL << Common::Log2Ceil(Nx2GpuVaEnd);
static_assert(Nx2GpuAddressSpaceSize == (1ULL << 40));

// Device pages the GPU has written through the buffer cache (shader stores, copies), ever. Title 1
// runs command lists the GPU writes each frame (20-byte entries its culling fills in); read
// without a flush they are stale and the draws behind them (trees) go missing. The bits never
// clear: the dispatch that rewrites a page may still be queued on the split's back when its front
// reads the command list. One bit per 4 KiB of the 36-bit device address space (2 MiB).
inline constexpr u64 Nx2WrittenPageBits = 12;
inline std::array<std::atomic<u64>, (u64{1} << (36 - Nx2WrittenPageBits)) / 64> g_nx2_gpu_written_pages{};

/// EDEN_NX2_PB_CHECK: how often each device page was marked GPU-written (wrapping), so a command
/// list whose words changed after its submit can be told a GPU write in between from a guest
/// rewrite: the bitmap above only says the GPU wrote the page at some time. Null without the check.
inline std::atomic<std::atomic<u8>*> g_nx2_gpu_write_counts{nullptr};

/// Allocates the counts (once; 16 MiB of zero pages, touched where the GPU writes).
inline void Nx2EnableGpuWriteCounts() {
    if (g_nx2_gpu_write_counts.load(std::memory_order_acquire) != nullptr) {
        return;
    }
    auto* const counts = new std::atomic<u8>[g_nx2_gpu_written_pages.size() * 64]();
    std::atomic<u8>* expected = nullptr;
    if (!g_nx2_gpu_write_counts.compare_exchange_strong(expected, counts)) {
        delete[] counts;
    }
}

/// The sum of the marks of the pages of [device_address, +size); 0 with the counts off.
[[nodiscard]] inline u32 Nx2GpuWriteCount(u64 device_address, u64 size) {
    const auto* const counts = g_nx2_gpu_write_counts.load(std::memory_order_acquire);
    if (counts == nullptr || size == 0) {
        return 0;
    }
    const u64 pages = g_nx2_gpu_written_pages.size() * 64;
    u32 sum = 0;
    for (u64 page = device_address >> Nx2WrittenPageBits;
         page <= (device_address + size - 1) >> Nx2WrittenPageBits && page < pages; ++page) {
        sum += counts[page].load(std::memory_order_relaxed);
    }
    return sum;
}

/// EDEN_NX2_PB_CHECK: counts a GPU write mark of pages [first, last] (out of line: with the
/// check off Nx2MarkGpuWritten only calls it).
[[gnu::noinline]] inline void Nx2CountGpuWrites(u64 first, u64 last) noexcept {
    if (auto* const counts = g_nx2_gpu_write_counts.load(std::memory_order_relaxed)) {
        for (u64 page = first; page <= last; ++page) {
            counts[page].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

inline void Nx2MarkGpuWritten(u64 device_address, u64 size) {
    if (size == 0) {
        return;
    }
    const u64 last = std::min<u64>((device_address + size - 1) >> Nx2WrittenPageBits,
                                   g_nx2_gpu_written_pages.size() * 64 - 1);
    const u64 first = device_address >> Nx2WrittenPageBits;
    Nx2CountGpuWrites(first, last);
    for (u64 index = first / 64; first <= last && index <= last / 64; ++index) {
        const u64 low = index == first / 64 ? first % 64 : 0;
        const u64 high = index == last / 64 ? last % 64 : 63;
        const u64 bits = (~u64{0} >> (63 - high)) & (~u64{0} << low);
        auto& word = g_nx2_gpu_written_pages[index];
        if ((word.load(std::memory_order_relaxed) & bits) != bits) {
            word.fetch_or(bits, std::memory_order_relaxed);
        }
    }
}

/// A new emulation session starts: no page has been written by its GPU yet.
inline void Nx2ClearGpuWrittenPages() {
    for (auto& word : g_nx2_gpu_written_pages) {
        word.store(0, std::memory_order_relaxed);
    }
}

[[nodiscard]] inline bool Nx2IsGpuWritten(u64 device_address) {
    const u64 page = device_address >> Nx2WrittenPageBits;
    if (page >= g_nx2_gpu_written_pages.size() * 64) {
        return false;
    }
    return (g_nx2_gpu_written_pages[page / 64].load(std::memory_order_relaxed) >> (page % 64)) & 1;
}

template <typename Translate>
[[nodiscard]] bool Nx2HasGpuWrittenPage(GPUVAddr address, size_t size, Translate&& translate) {
    if (size == 0) {
        return false;
    }
    const GPUVAddr last = address + size - 1;
    if (last < address) {
        return true;
    }
    constexpr GPUVAddr mask = (GPUVAddr{1} << Nx2WrittenPageBits) - 1;
    for (GPUVAddr page = address & ~mask;; page += mask + 1) {
        if (const auto device = translate(page); device && Nx2IsGpuWritten(*device)) {
            return true;
        }
        if (page == (last & ~mask)) {
            return false;
        }
    }
}

// NVN2 queues release their progress values into the second page of a two-page GPU-accessible
// region and GPU acquires read the same offsets in the first page (the CPU polls the second).
// Every queue has such a region and titles make hundreds (Mario Kart World and Ocarina of Time
// filled a 32-slot table and lost 256-511 more), so the table is a 16384-slot open-addressed hash of the
// region starts: readers probe it without a lock; nx2:gpu's adds and removes (one per region made
// or destroyed) take a mutex. A slot holds 0 (empty), 1 (removed) or a start; starts are page
// aligned. No live start's probe run crosses an empty slot.
inline constexpr size_t Nx2MaxSemaphoreRegions = 16384;
inline constexpr u64 Nx2SemaphoreRegionRemoved = 1;
inline std::array<std::atomic<u64>, Nx2MaxSemaphoreRegions> g_nx2_semaphore_regions{}; // starts
inline std::mutex g_nx2_semaphore_region_mutex;
/// Regions the table had no room for (it never dropped one so far; a title that makes this
/// count needs a larger table).
inline std::atomic<u64> g_nx2_semaphore_region_drops{};

[[nodiscard]] constexpr size_t Nx2SemaphoreRegionSlot(u64 start) {
    return static_cast<size_t>(((start >> 12) * 0x9E3779B97F4A7C15ULL) >> 50) %
           Nx2MaxSemaphoreRegions;
}

/// The slot holding the region that starts at `start`, or -1. Any thread.
[[nodiscard]] inline int Nx2FindSemaphoreRegion(u64 start) {
    size_t slot = Nx2SemaphoreRegionSlot(start);
    for (size_t i = 0; i < Nx2MaxSemaphoreRegions; ++i) {
        const u64 value = g_nx2_semaphore_regions[slot].load(std::memory_order_acquire);
        if (value == start) {
            return static_cast<int>(slot);
        }
        if (value == 0) {
            return -1;
        }
        slot = (slot + 1) % Nx2MaxSemaphoreRegions;
    }
    return -1;
}

[[nodiscard]] inline bool Nx2IsSemaphoreRegion(u64 start) {
    return start > Nx2SemaphoreRegionRemoved && Nx2FindSemaphoreRegion(start) >= 0;
}

/// Whether `address` lies in the first page of a semaphore region (the page GPU acquires read).
[[nodiscard]] inline bool Nx2InSemaphoreFirstPage(u64 address) {
    return Nx2IsSemaphoreRegion(address & ~u64{0xfff});
}

/// For a release into the second page of a semaphore region: the same word of the first page
/// (where GPU acquires read it); 0 for any other address.
[[nodiscard]] inline u64 Nx2SemaphoreMirror(u64 address) {
    const u64 page = address & ~u64{0xfff};
    return page >= 0x1000 && Nx2IsSemaphoreRegion(page - 0x1000) ? address - 0x1000 : 0;
}

/// EDEN_NX2_HELD_DONE (default on, 0 = off): while a result is owed to guest memory, sync point
/// completions and releases into a semaphore region's first page are told behind it, on the
/// fencing thread (FenceManager::NextDone). Off, copy
/// targets land only once read, as before (BufferCache::DMACopy): landing them early needs this.
[[nodiscard]] inline bool Nx2HeldDoneOn() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_HELD_DONE");
        return !value || value[0] != '0';
    }();
    return on;
}

/// True when the table took the region (or had it); false when it was full and dropped it.
inline bool Nx2AddSemaphoreRegion(u64 start) {
    if (start <= Nx2SemaphoreRegionRemoved) {
        return false;
    }
    std::scoped_lock lock{g_nx2_semaphore_region_mutex};
    if (Nx2FindSemaphoreRegion(start) >= 0) {
        return true;
    }
    size_t slot = Nx2SemaphoreRegionSlot(start);
    for (size_t i = 0; i < Nx2MaxSemaphoreRegions; ++i) {
        if (g_nx2_semaphore_regions[slot].load(std::memory_order_relaxed) <=
            Nx2SemaphoreRegionRemoved) {
            g_nx2_semaphore_regions[slot].store(start, std::memory_order_release);
            UpCensus::Add(UpCensus::C::SemRegions);
            return true;
        }
        slot = (slot + 1) % Nx2MaxSemaphoreRegions;
    }
    const u64 drops = g_nx2_semaphore_region_drops.fetch_add(1, std::memory_order_relaxed) + 1;
    UpCensus::Add(UpCensus::C::SemRegionDrops);
    if (std::has_single_bit(drops)) {
        LOG_WARNING(HW_GPU, "Semaphore region table full: {} dropped (start {:#x})", drops, start);
    }
    return false;
}

/// The region's memory was destroyed: stop mirroring into it.
inline void Nx2RemoveSemaphoreRegion(u64 start) {
    if (start <= Nx2SemaphoreRegionRemoved) {
        return;
    }
    std::scoped_lock lock{g_nx2_semaphore_region_mutex};
    const int found = Nx2FindSemaphoreRegion(start);
    if (found < 0) {
        return;
    }
    size_t slot = static_cast<size_t>(found);
    const auto next = [](size_t index) { return (index + 1) % Nx2MaxSemaphoreRegions; };
    const auto prev = [](size_t index) {
        return (index + Nx2MaxSemaphoreRegions - 1) % Nx2MaxSemaphoreRegions;
    };
    if (g_nx2_semaphore_regions[next(slot)].load(std::memory_order_relaxed) != 0) {
        g_nx2_semaphore_regions[slot].store(Nx2SemaphoreRegionRemoved, std::memory_order_release);
        return;
    }
    // The run ends here: this slot and the removed ones before it become empty again, so runs
    // do not grow without end while a title makes and destroys regions.
    for (size_t i = 0; i < Nx2MaxSemaphoreRegions; ++i) {
        g_nx2_semaphore_regions[slot].store(0, std::memory_order_release);
        slot = prev(slot);
        if (g_nx2_semaphore_regions[slot].load(std::memory_order_relaxed) !=
            Nx2SemaphoreRegionRemoved) {
            break;
        }
    }
}

/// A new emulation session starts: no queue has a region yet.
inline void Nx2ClearSemaphoreRegions() {
    std::scoped_lock lock{g_nx2_semaphore_region_mutex};
    for (auto& region : g_nx2_semaphore_regions) {
        region.store(0, std::memory_order_release);
    }
    g_nx2_semaphore_region_drops.store(0, std::memory_order_relaxed);
}

// Switch 2 sparse regions (nx2:gpu 214, word 7 bit 0x200: title 1's terrain texture arrays and
// layer pools, 170 MB-5.8 GB each, of which the game fills a little) get memory per block when the
// GPU first writes there, not in full. nx2:gpu installs the handler and the span its regions cover;
// the GPU memory manager calls Nx2BackSparseWrite before each write.
using Nx2SparseBackingHandler =
    std::function<void(u64 gpu_address, u64 size, const u8* data)>;
/// Guards the handler only while a caller copies it: the handler runs outside it, so a writer
/// waiting in it (for the guest page table lock) never holds up other writers (a GPU thread
/// with a bounded wait must reach its bound).
inline std::mutex g_nx2_sparse_backing_mutex;
inline Nx2SparseBackingHandler g_nx2_sparse_backing;
/// Handler calls running; Nx2SetSparseBacking waits for 0 after the swap, so the old handler's
/// owner (an nx2:gpu session) outlives every call into it.
inline std::atomic<u32> g_nx2_sparse_backing_calls{0};
inline std::atomic<u64> g_nx2_sparse_low{~u64{0}};
inline std::atomic<u64> g_nx2_sparse_high{0};

inline void Nx2SetSparseBacking(Nx2SparseBackingHandler handler) {
    {
        std::scoped_lock lk{g_nx2_sparse_backing_mutex};
        g_nx2_sparse_backing = std::move(handler);
        g_nx2_sparse_low.store(~u64{0});
        g_nx2_sparse_high.store(0);
    }
    // A call that copied the old handler is counted before the lock was released.
    for (u32 calls = g_nx2_sparse_backing_calls.load(std::memory_order_acquire); calls != 0;
         calls = g_nx2_sparse_backing_calls.load(std::memory_order_acquire)) {
        g_nx2_sparse_backing_calls.wait(calls, std::memory_order_acquire);
    }
}

/// Widens the span that writes are checked against (a new lazily backed region).
inline void Nx2AddSparseSpan(u64 gpu_address, u64 size) {
    u64 low = g_nx2_sparse_low.load();
    while (gpu_address < low && !g_nx2_sparse_low.compare_exchange_weak(low, gpu_address)) {
    }
    u64 high = g_nx2_sparse_high.load();
    while (gpu_address + size > high &&
           !g_nx2_sparse_high.compare_exchange_weak(high, gpu_address + size)) {
    }
}

/// Set (never cleared) on this thread when a sparse write found a block it needs unbacked and gave
/// up after the bounded wait for the guest page table lock (sparse_lock_drops / sparse_wait_drops):
/// the part of the write on that block was dropped. A caller that can redo the write later (the
/// texture cache's collector) clears it before writing and keeps its copy when it is set after.
inline thread_local bool t_nx2_sparse_write_dropped = false;
/// Set (never cleared) on this thread when a sparse write left a block it needs unbacked for any
/// reason: a drop as above, or a block that failed for good (pool exhausted). A single-value
/// write checks it instead of asserting.
inline thread_local bool t_nx2_sparse_write_unbacked = false;

/// `data` (optional): the write's bytes. Zeros over a block nobody wrote leave it without memory
/// (it reads zero already).
inline void Nx2BackSparseWrite(u64 gpu_address, u64 size, const void* data = nullptr) {
    if (gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return;
    }
    Nx2SparseBackingHandler handler;
    {
        std::scoped_lock lk{g_nx2_sparse_backing_mutex};
        if (!g_nx2_sparse_backing) {
            return;
        }
        handler = g_nx2_sparse_backing;
        g_nx2_sparse_backing_calls.fetch_add(1, std::memory_order_relaxed);
    }
    // Counted out even if the handler throws (Nx2SetSparseBacking would wait forever).
    struct CallDone {
        ~CallDone() {
            if (g_nx2_sparse_backing_calls.fetch_sub(1, std::memory_order_release) == 1) {
                g_nx2_sparse_backing_calls.notify_all();
            }
        }
    } const call_done;
    handler(gpu_address, size, static_cast<const u8*>(data));
}

// Which blocks of each sparse region have been written (got memory), for the texture cache: an
// image over blocks nobody wrote is all zeros and needs no device memory. Its own lock, taken last:
// the texture cache asks with its lock held, and nx2:gpu updates it holding only its region mutex.
struct Nx2SparseRegionState {
    u64 size;
    u64 block_size;
    std::vector<bool> written;
};
inline std::mutex g_nx2_sparse_state_mutex;
inline std::map<u64, Nx2SparseRegionState> g_nx2_sparse_state;
/// Changes whenever a block of a sparse region becomes written. Some writes reach guest memory
/// without telling the texture cache (buffer and image flushes, WriteBlockUnsafe), so images
/// without memory for some blocks check again when it changed.
inline std::atomic<u64> g_nx2_sparse_write_generation{0};

inline u64 Nx2SparseWriteGeneration() {
    return g_nx2_sparse_write_generation.load(std::memory_order_acquire);
}

/// A new sparse region. Its blocks that intersect `written` (gpu address, size) start as written:
/// the bitmap is complete before the region can be found.
inline void Nx2SparseRegionCreated(u64 gpu_address, u64 size, u64 block_size,
                                   std::span<const std::pair<u64, u64>> written = {}) {
    Nx2SparseRegionState state{size, block_size,
                               std::vector<bool>((size + block_size - 1) / block_size)};
    for (const auto& [address, length] : written) {
        const u64 first = (std::max)(address, gpu_address);
        const u64 last = (std::min)(address + length, gpu_address + size);
        if (first >= last) {
            continue;
        }
        for (u64 block = (first - gpu_address) / block_size;
             block <= (last - 1 - gpu_address) / block_size; ++block) {
            state.written[block] = true;
        }
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    g_nx2_sparse_state[gpu_address] = std::move(state);
}

inline void Nx2SparseRegionDestroyed(u64 gpu_address) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    g_nx2_sparse_state.erase(gpu_address);
}

/// GPU-only regions (nx2:gpu 214 without the sparse flag) the game maps its own memory into by
/// tile (216), listed with their first such tile, and the ranges of them that hold game memory
/// now. The rest of such a region is the
/// memory 214 gave it, which only the GPU writes. nx2:gpu keeps both in GPU order
/// (GPU::RunInOrder: a change is seen at its place in the command stream, with the page table
/// change it belongs to); the texture cache reads them for textures it gives memory by tile.
/// A region that shares its memory with another keeps its own and is not listed.
inline std::mutex g_nx2_gpu_only_mutex;
inline std::map<u64, u64> g_nx2_gpu_only_regions; ///< start -> size
inline std::map<u64, u64> g_nx2_gpu_only_tiles;   ///< start -> size, disjoint
inline std::atomic<u64> g_nx2_gpu_only_low{~u64{0}};
inline std::atomic<u64> g_nx2_gpu_only_high{0};

inline void Nx2GpuOnlyRegionCreated(u64 gpu_address, u64 size) {
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    g_nx2_gpu_only_regions[gpu_address] = size;
    g_nx2_gpu_only_low.store((std::min)(g_nx2_gpu_only_low.load(), gpu_address));
    g_nx2_gpu_only_high.store((std::max)(g_nx2_gpu_only_high.load(), gpu_address + size));
}

/// [gpu_address, +size) holds no game memory any more. Needs g_nx2_gpu_only_mutex.
inline void Nx2GpuOnlyTilesDroppedLocked(u64 gpu_address, u64 size) {
    const u64 end = gpu_address + size;
    auto it = g_nx2_gpu_only_tiles.upper_bound(gpu_address);
    if (it != g_nx2_gpu_only_tiles.begin() &&
        std::prev(it)->first + std::prev(it)->second > gpu_address) {
        --it;
    }
    while (it != g_nx2_gpu_only_tiles.end() && it->first < end) {
        const u64 tile_begin = it->first;
        const u64 tile_end = tile_begin + it->second;
        it = g_nx2_gpu_only_tiles.erase(it);
        if (tile_begin < gpu_address) {
            g_nx2_gpu_only_tiles[tile_begin] = gpu_address - tile_begin;
        }
        if (end < tile_end) {
            it = g_nx2_gpu_only_tiles.emplace(end, tile_end - end).first;
        }
    }
}

inline void Nx2GpuOnlyTilesDropped(u64 gpu_address, u64 size) {
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    Nx2GpuOnlyTilesDroppedLocked(gpu_address, size);
}

inline void Nx2GpuOnlyTilesMapped(u64 gpu_address, u64 size) {
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    Nx2GpuOnlyTilesDroppedLocked(gpu_address, size);
    g_nx2_gpu_only_tiles[gpu_address] = size;
}

/// The region is gone, or keeps its own memory from now on.
inline void Nx2GpuOnlyRegionDestroyed(u64 gpu_address) {
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    if (const auto region = g_nx2_gpu_only_regions.find(gpu_address);
        region != g_nx2_gpu_only_regions.end()) {
        Nx2GpuOnlyTilesDroppedLocked(region->first, region->second);
        g_nx2_gpu_only_regions.erase(region);
    }
}

/// True when [gpu_address, +size) lies in one listed GPU-only region.
inline bool Nx2InGpuOnlyRegion(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_gpu_only_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_gpu_only_high.load(std::memory_order_relaxed)) [[likely]] {
        return false;
    }
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    auto it = g_nx2_gpu_only_regions.upper_bound(gpu_address);
    if (it == g_nx2_gpu_only_regions.begin()) {
        return false;
    }
    --it;
    return gpu_address + size <= it->first + it->second;
}

/// The parts of [gpu_address, +size) that hold game memory, as sorted [begin, end) addresses.
inline void Nx2GpuOnlyTilesIn(u64 gpu_address, u64 size, std::vector<std::pair<u64, u64>>& out) {
    const u64 end = gpu_address + size;
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    auto it = g_nx2_gpu_only_tiles.upper_bound(gpu_address);
    if (it != g_nx2_gpu_only_tiles.begin() &&
        std::prev(it)->first + std::prev(it)->second > gpu_address) {
        --it;
    }
    for (; it != g_nx2_gpu_only_tiles.end() && it->first < end; ++it) {
        out.emplace_back((std::max)(it->first, gpu_address),
                         (std::min)(it->first + it->second, end));
    }
}

/// A new emulation session: the previous game's regions are gone (nvdrv's Module clears them).
inline void Nx2ClearSparseRegions() {
    {
        std::scoped_lock lk{g_nx2_sparse_state_mutex};
        g_nx2_sparse_state.clear();
    }
    std::scoped_lock lk{g_nx2_gpu_only_mutex};
    g_nx2_gpu_only_regions.clear();
    g_nx2_gpu_only_tiles.clear();
    g_nx2_gpu_only_low.store(~u64{0});
    g_nx2_gpu_only_high.store(0);
}

inline void Nx2SparseBlockWritten(u64 region_address, u64 block) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    if (const auto it = g_nx2_sparse_state.find(region_address);
        it != g_nx2_sparse_state.end() && !it->second.written[block]) {
        it->second.written[block] = true;
        g_nx2_sparse_write_generation.fetch_add(1, std::memory_order_release);
    }
}

/// Whether the block counts as written (true for a region or block that is not known).
[[nodiscard]] inline bool Nx2SparseBlockIsWritten(u64 region_address, u64 block) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    const auto it = g_nx2_sparse_state.find(region_address);
    return it == g_nx2_sparse_state.end() || block >= it->second.written.size() ||
           it->second.written[block];
}

/// Images at least this large over unwritten sparse blocks are made without memory
/// (UnwrittenSparse) or, without sparse residency, cleared instead of uploaded.
inline constexpr u32 Nx2UnwrittenSparseMinSize = 32U << 20;

/// True when [gpu_address, +size) lies in one sparse region.
inline bool Nx2InSparseRegion(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return false;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (it == g_nx2_sparse_state.begin()) {
        return false;
    }
    --it;
    return gpu_address + size <= it->first + it->second.size;
}

/// The GPU renders into [gpu_address, +size): count its blocks as written, so images made there
/// later get memory (their contents live in the host image, not in guest memory).
inline void Nx2SparseMarkWritten(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    for (auto& [start, region] : g_nx2_sparse_state) {
        const u64 end = start + region.size;
        if (gpu_address >= end || gpu_address + size <= start) {
            continue;
        }
        const u64 first = ((std::max)(gpu_address, start) - start) / region.block_size;
        const u64 last = ((std::min)(gpu_address + size, end) - 1 - start) / region.block_size;
        for (u64 block = first; block <= last; ++block) {
            if (!region.written[block]) {
                region.written[block] = true;
                g_nx2_sparse_write_generation.fetch_add(1, std::memory_order_release);
            }
        }
    }
}

/// True when [gpu_address, +size) lies in one sparse region and none of it has been written.
inline bool Nx2SparseUnwritten(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return false;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (it == g_nx2_sparse_state.begin()) {
        return false;
    }
    --it;
    const auto& [start, region] = *it;
    if (gpu_address + size > start + region.size) {
        return false;
    }
    const u64 last = (gpu_address + size - 1 - start) / region.block_size;
    for (u64 block = (gpu_address - start) / region.block_size; block <= last; ++block) {
        if (region.written[block]) {
            return false;
        }
    }
    return true;
}

/// The parts of [gpu_address, +size) in sparse blocks that have been written, as sorted, merged
/// [begin, end) offsets from gpu_address; nullopt when the range is not in one sparse region.
inline std::optional<std::vector<std::pair<u64, u64>>> Nx2SparseWrittenRanges(u64 gpu_address,
                                                                               u64 size) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (size == 0 || it == g_nx2_sparse_state.begin()) {
        return std::nullopt;
    }
    --it;
    const auto& [start, region] = *it;
    if (gpu_address < start || gpu_address + size > start + region.size) {
        return std::nullopt;
    }
    std::vector<std::pair<u64, u64>> ranges;
    const u64 end = gpu_address + size;
    for (u64 block = (gpu_address - start) / region.block_size;
         start + block * region.block_size < end; ++block) {
        if (!region.written[block]) {
            continue;
        }
        const u64 low = (std::max)(start + block * region.block_size, gpu_address) - gpu_address;
        const u64 high = (std::min)(start + (block + 1) * region.block_size, end) - gpu_address;
        if (!ranges.empty() && ranges.back().second == low) {
            ranges.back().second = high;
        } else {
            ranges.emplace_back(low, high);
        }
    }
    return ranges;
}

/// Bytes of [gpu_address, +size) in sparse blocks that have been written, or size when the range
/// is not in one sparse region.
inline u64 Nx2SparseWrittenBytes(u64 gpu_address, u64 size) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (size == 0 || it == g_nx2_sparse_state.begin()) {
        return size;
    }
    --it;
    const auto& [start, region] = *it;
    if (gpu_address < start || gpu_address + size > start + region.size) {
        return size;
    }
    u64 written = 0;
    const u64 end = gpu_address + size;
    for (u64 block = (gpu_address - start) / region.block_size;
         start + block * region.block_size < end; ++block) {
        const u64 block_begin = (std::max)(start + block * region.block_size, gpu_address);
        const u64 block_end = (std::min)(start + (block + 1) * region.block_size, end);
        written += region.written[block] ? block_end - block_begin : 0;
    }
    return written;
}

/// Channels suspended on a semaphore acquire. A console channel polls and sees every release;
/// Eden writes releases in bursts when fences signal and resumes waiters only between command
/// lists, so an acquire-equal could miss its value. Writes latch the waiters they satisfy.
class Nx2SemaphoreWaiters {
public:
    // Puller GpuSemaphoreOperation values.
    static constexpr u32 AcquireEqual = 0x1;
    static constexpr u32 AcquireGequal = 0x4;
    static constexpr u32 AcquireMask = 0x8;

    static Nx2SemaphoreWaiters& Get() {
        static Nx2SemaphoreWaiters waiters;
        return waiters;
    }

    void Add(const void* owner, u64 device_address, u32 value, u32 operation) {
        std::scoped_lock lk{mutex};
        std::erase_if(waiters, [owner](const Waiter& w) { return w.owner == owner; });
        waiters.push_back({owner, device_address, value, operation, false});
        count.store(waiters.size(), std::memory_order_release);
    }

    void Remove(const void* owner) {
        if (count.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::scoped_lock lk{mutex};
        std::erase_if(waiters, [owner](const Waiter& w) { return w.owner == owner; });
        count.store(waiters.size(), std::memory_order_release);
    }

    [[nodiscard]] bool Latched(const void* owner) {
        if (count.load(std::memory_order_acquire) == 0) {
            return false;
        }
        std::scoped_lock lk{mutex};
        return std::ranges::any_of(waiters,
                                   [owner](const Waiter& w) { return w.owner == owner && w.latched; });
    }

    /// A GPU write of `value` to the u32 at `device_address`.
    void OnWrite(u64 device_address, u32 value) {
        if (count.load(std::memory_order_acquire) == 0) {
            return;
        }
        bool latched = false;
        {
            std::scoped_lock lk{mutex};
            for (auto& w : waiters) {
                if (w.address == device_address && !w.latched && Matches(w, value)) {
                    w.latched = true;
                    latched = true;
                }
            }
        }
        if (latched) {
            Wake();
        }
    }

    /// While channels are suspended, the GPU thread checks them, then waits here
    /// (gpu_thread.cpp). Whatever can meet an acquire wakes it after its write: a GPU release
    /// (OnWrite), a fence batch, a guest syncpoint increment (the syncpoint shim), a command
    /// pushed to the GPU thread. A guest CPU store has no event: the wait's timeout covers it.
    /// The mutex is a leaf (nothing else is taken under it), so any thread may wake.
    void Wake() {
        // Pairs with the fence in ArmWake (store/load on both sides): either the GPU thread's
        // check after arming sees this write, or this sees it armed and leaves the flag set
        // that its wait returns on.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!wake_armed.load(std::memory_order_relaxed)) {
            return;
        }
        {
            std::scoped_lock lk{wake_mutex};
            wake_signaled.store(true, std::memory_order_release); // (ArmWake)
        }
        if (VideoCommon::Nx2Perf::wake_stamps) [[unlikely]] {
            VideoCommon::Nx2Perf::HostWaitNotify(VideoCommon::Nx2Perf::HostWait::GpuPark);
        }
        wake_cv.notify_one();
    }

    /// GPU thread, before it checks its pending channels. A sign from before is taken here: the checks that follow see what that Wake was for, and a look at
    /// the sign after them must not end at once for it. Never after the checks: a Wake in between would be lost.
    void ArmWake() {
        wake_armed.store(true, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (wake_signaled.load(std::memory_order_relaxed)) {
            (void)wake_signaled.exchange(false, std::memory_order_acquire); // (this thread alone waits on it)
        }
    }

    /// GPU thread, no channel pending (only the GPU thread suspends channels).
    void DisarmWake() {
        wake_armed.store(false, std::memory_order_relaxed);
    }

    /// GPU thread: until a Wake since the last return, or the timeout.
    void WaitForWake(std::chrono::microseconds timeout) {
        std::unique_lock lk{wake_mutex};
        wake_cv.wait_for(lk, timeout,
                         [this] { return wake_signaled.load(std::memory_order_relaxed); });
        wake_signaled.store(false, std::memory_order_relaxed);
    }

    /// The flag a Wake sets (under wake_mutex) and WaitForWake returns on, for a look or a poll
    /// before the wait (EDEN_NX2_WAKE_STAMPS, EDEN_NX2_GPU_HOT_WAIT).
    [[nodiscard]] const std::atomic<bool>& WakeSignaled() const {
        return wake_signaled;
    }

private:
    struct Waiter {
        const void* owner;
        u64 address;
        u32 value;
        u32 operation;
        bool latched;
    };

    static bool Matches(const Waiter& w, u32 current) {
        switch (w.operation) {
        case AcquireEqual:
            return current == w.value;
        case AcquireGequal:
            return current >= w.value;
        case AcquireMask:
            return (current & w.value) != 0;
        default:
            return false;
        }
    }

    std::mutex mutex;
    std::vector<Waiter> waiters;
    std::atomic<size_t> count{};

    std::atomic<bool> wake_armed{};
    std::mutex wake_mutex;
    std::condition_variable wake_cv;
    std::atomic<bool> wake_signaled{}; ///< Set and waited on under wake_mutex, taken by the GPU thread alone
};

} // namespace Tegra
