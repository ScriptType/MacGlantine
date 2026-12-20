// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// MemoryManager::FlushCaching drops the
// invalidation of a guest-write range (the back's own stores: WriteBlockCached's accumulated
// ranges) that is provably a no-op, before any cache lock but the buffer cache's. A range is
// dropped only if every 4 KiB device page it touches has
//   - no image (TextureCache publishes its map views' pages),
//   - no cached query and never a report write (QueryCacheBase),
//   - no shader entry, rejected or prep-failed program address (ShaderCache),
//   - no direct page (Nx2Direct::Pages),
//   - no GPU-modified buffer data (Tegra::g_nx2_gpu_modified_pages),
//   - a buffer tracker page that is already CPU modified, untracked and not cached-CPU, and no
//     armed read trap (the tracker read under the buffer cache's lock, BufferCache::InvalSkipBlocked):
// then the caches' WriteMemory / InvalidateRegion would change nothing there. Each cache sets
// its bit of one byte per page (g_page_flags) where its own structure changes; the decision
// never recomputes them, and reads one byte per page for all of them. The ranges
// are decided one by one as accumulated (device pieces of each), then the survivors are sorted
// and joined as before (RasterizerVulkan::DropNoOpInvalidations).
// EDEN_NX2_INVAL_SKIP=verify (diagnostic): nothing is dropped; every range that would be runs
// the old path with change detection (inval_skip_fail_*). Without it one in 4096 dropped ranges
// is re-checked that way. The first failure is logged and latched (inval_skip_failed=1 on every
// frame line from then on). Off while a diagnostic hooking WriteMemory is on.
// With the perf trigger: the inval_skip_* frame-line counters; with EDEN_NX2_INVAL_SKIP set,
// also inval_skip_flush_ns / inval_skip_inner_ns, FlushCaching's invalidation and
// InnerInvalidation time (one flush in 16 timed).

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <string_view>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_perf_counters.h"

namespace VideoCommon::InvalSkip {

/// EDEN_NX2_INVAL_SKIP=verify: every candidate is checked instead of dropped.
inline const bool verify_mode = [] {
    const char* const value = std::getenv("EDEN_NX2_INVAL_SKIP");
    if (value == nullptr) {
        return false;
    }
    const std::string_view text{value};
    if (text != "verify" && text != "1") {
        LOG_WARNING(HW_GPU,
                    "EDEN_NX2_INVAL_SKIP={}: only verify is a mode (the skip runs; set at all, the "
                    "flush is timed)",
                    text);
    }
    return text == "verify";
}();

/// The variable is set (any value): the invalidation time is counted.
inline const bool timed = std::getenv("EDEN_NX2_INVAL_SKIP") != nullptr;

/// The inval_skip_* counters of this thread, added to the shared ones every 64 flushes (two
/// RMWs per range group instead of a dozen per flush: FlushCaching runs per draw).
struct LocalCounters {
    static constexpr u32 First = static_cast<u32>(Nx2Perf::Counter::InvalSkipRanges);
    static constexpr u32 Last = static_cast<u32>(Nx2Perf::Counter::InvalSkipInnerNs);
    std::array<u64, Last - First + 1> values{};
    u32 flushes = 0;
    u32 time_tick = 0; ///< FlushCaching times one flush in 16


    void Add(Nx2Perf::Counter counter, u64 amount) noexcept {
        values[static_cast<u32>(counter) - First] += amount;
    }
    /// After each flush: publishes every 64th time.
    void EndFlush() noexcept {
        if ((++flushes & 63) != 0) {
            return;
        }
        for (u32 i = 0; i < values.size(); ++i) {
            if (values[i] != 0) {
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(First + i), values[i]);
                values[i] = 0;
            }
        }
    }
};
inline thread_local LocalCounters t_counters;

/// Buffer tracker notifications (WordManager::ApplyCollectedRanges, NotifyRasterizer) made by
/// this thread: verify mode's change detection.
inline thread_local u64 t_tracker_notifications = 0;

/// One byte per 4 KiB page of the 2^36-byte device address space (16 MiB, touched only where
/// flagged), one bit per publisher: a cache's PageFlags owns its bit. Writers hold their cache's
/// lock (atomic byte RMWs: publishers under different locks share a byte); readers take no
/// lock. AnyFlagged: one load per page for the common "nothing here" answer.
inline constexpr u64 PAGE_BITS = 12;
inline constexpr u64 NUM_PAGES = u64{1} << (36 - PAGE_BITS);
inline std::atomic<u8> g_page_flags[NUM_PAGES]{};

enum Bit : u8 {
    ImageBit = 1,    ///< TextureCache: a registered image's map view
    QueryBit = 2,    ///< QueryCacheBase: a cached query
    ReportBit = 4,   ///< QueryCacheBase: a report write was registered (never cleared)
    ShaderBit = 8,   ///< ShaderCache: a program entry
    RejectedBit = 16, ///< ShaderCache: a rejected or prep-failed program address
    TrapBit = 32,    ///< BufferCache: an armed read trap (read_trapped_ranges)
    CohBit = 128, ///< directory interest, independent of physical invalidation
    TrackerBit = 64, ///< WordManager: the tracker page is not CPU modified + untracked + uncached
};

/// WordManager::PublishNoOp: TrackerBit of the pages `mask` (from page `first_page`), set where
/// `noop` has no bit. Under the buffer cache's lock.
inline void PublishTracker(u64 first_page, u64 mask, u64 noop) noexcept {
    for (; mask != 0; mask &= mask - 1) {
        const u32 bit = static_cast<u32>(std::countr_zero(mask));
        const u64 page = first_page + bit;
        if (page >= NUM_PAGES) {
            return;
        }
        const bool flagged = (g_page_flags[page].load(std::memory_order_relaxed) & TrackerBit) != 0;
        const bool want = ((noop >> bit) & 1) == 0;
        if (flagged != want) {
            if (want) {
                g_page_flags[page].fetch_or(TrackerBit, std::memory_order_release);
            } else {
                g_page_flags[page].fetch_and(static_cast<u8>(~TrackerBit),
                                             std::memory_order_release);
            }
        }
    }
}

/// Whether a page of the range has any publisher's bit (true past the space).
[[nodiscard]] inline u8 FlagsIn(u64 addr, u64 size) noexcept {
    if (size == 0) {
        return 0;
    }
    const u64 first = addr >> PAGE_BITS;
    const u64 last = (addr + size - 1) >> PAGE_BITS;
    if (last >= NUM_PAGES || last < first) {
        return 0xff;
    }
    u8 flags = g_page_flags[first].load(std::memory_order_seq_cst);
    for (u64 page = first + 1; page <= last; ++page) {
        flags |= g_page_flags[page].load(std::memory_order_seq_cst);
    }
    return flags;
}

/// A publisher's bit in g_page_flags.
class PageFlags {
public:
    static constexpr u64 PAGE_SIZE = u64{1} << PAGE_BITS;

    explicit PageFlags(Bit bit_) : bit{bit_} {}

    void Mark(u64 addr, u64 size) noexcept {
        ForEachPage(addr, size, [this](u64 page) {
            if ((g_page_flags[page].load(std::memory_order_relaxed) & bit) == 0) {
                g_page_flags[page].fetch_or(bit, std::memory_order_release);
            }
        });
    }

    /// Clears the bit on the range's pages `still(page_address)` says hold nothing now.
    template <typename Still>
    void Unmark(u64 addr, u64 size, Still&& still) noexcept {
        ForEachPage(addr, size, [&](u64 page) {
            if ((g_page_flags[page].load(std::memory_order_relaxed) & bit) != 0 &&
                !still(page << PAGE_BITS)) {
                g_page_flags[page].fetch_and(static_cast<u8>(~bit), std::memory_order_release);
            }
        });
    }

    /// Whether a page of the range has this bit.
    [[nodiscard]] bool AnyIn(u64 addr, u64 size) const noexcept {
        return (FlagsIn(addr, size) & bit) != 0;
    }

private:
    template <typename Func>
    static void ForEachPage(u64 addr, u64 size, Func&& func) {
        if (size == 0) {
            return;
        }
        const u64 first = addr >> PAGE_BITS;
        const u64 last = std::min<u64>((addr + size - 1) >> PAGE_BITS, NUM_PAGES - 1);
        for (u64 page = first; page <= last; ++page) {
            func(page);
        }
    }

    Bit bit;
};

/// Set once a thread other than the GPU back cleared a tracker page's CPU-modified (or
/// cached-CPU) state: from then on the decision reads the tracker under the buffer cache's lock
/// (the lock-free TrackerBit read is only sound while the back alone clears them).
inline std::atomic<bool> g_other_tracker_clear{};

/// Build 2's question: tracker pages whose CPU-modified (or cached-CPU) state a thread other than
/// the GPU back cleared (inval_skip_tracker_clears_other).
/// Before the clear (and the copy of guest memory that follows it): the first one publishes the
/// flag and fences, pairing with the back's fence after its lock-free scan (Dekker): either the
/// back sees the flag and re-reads its candidates under the lock, or this thread's copy sees the
/// back's stores.
inline void NoteTrackerClear(u64 pages) noexcept {
    if (pages != 0 && !GpuSplit::IsBackThread()) {
        if (!g_other_tracker_clear.load(std::memory_order_relaxed)) {
            g_other_tracker_clear.store(true, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        Nx2Perf::Add(Nx2Perf::Counter::InvalSkipTrackerClearsOther, pages);
    }
}

/// A new emulation session (nvdrv's Module): no page holds anything of a cache yet, and no other
/// thread cleared a tracker page. Only flagged pages are written (untouched ones stay unbacked).
inline void ResetSession() noexcept {
    for (u64 page = 0; page < NUM_PAGES; ++page) {
        if (g_page_flags[page].load(std::memory_order_relaxed) != 0) {
            g_page_flags[page].fetch_and(CohBit, std::memory_order_relaxed);
        }
    }
    g_other_tracker_clear.store(false, std::memory_order_relaxed);
}

} // namespace VideoCommon::InvalSkip
