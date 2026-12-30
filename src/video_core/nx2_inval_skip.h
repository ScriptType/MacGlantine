// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// One byte of flags for each device page: what besides the book acts on a store there. Each cache sets its bit where its own structure changes.
// Asked by StoreShort::WhoActs, without a lock: a store on a page without a bit needs nobody but the book.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>

#include "common/common_types.h"

namespace VideoCommon::InvalSkip {

/// One byte per 4 KiB page of the 2^36-byte device address space (16 MiB, touched only where
/// flagged), one bit per publisher: a cache's PageFlags owns its bit. Writers hold their cache's
/// lock (atomic byte RMWs: publishers under different locks share a byte); readers take no
/// lock. AnyFlagged: one load per page for the common "nothing here" answer.
inline constexpr u64 PAGE_BITS = 12;
inline constexpr u64 NUM_PAGES = u64{1} << (36 - PAGE_BITS);
inline std::atomic<u8> g_page_flags[NUM_PAGES]{};

enum Bit : u8 {
    ImageBit = 1,    ///< TextureCache: a registered image's map view, or a download under way (DownloadPages)
    QueryBit = 2,    ///< QueryCacheBase: a cached query
    ReportBit = 4,   ///< QueryCacheBase: a report write was registered; or the page's memory has, or had, several device
                     ///< addresses (DeviceMemoryManager::AddDevicePage). Never cleared
    ShaderBit = 8,   ///< ShaderCache: a program entry
    RejectedBit = 16, ///< ShaderCache: a rejected or prep-failed program address
    TrapBit = 32,    ///< BufferCache: an armed read trap (read_trapped_ranges)
    ReservedBit = 128, ///< Preserved on reset, ignored by the invalidation filter
};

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

private:
    Bit bit;
};

/// A new emulation session (nvdrv's Module): no page holds anything of a cache yet. Only flagged pages are written (untouched ones stay unbacked).
inline void ResetSession() noexcept {
    for (u64 page = 0; page < NUM_PAGES; ++page) {
        if (g_page_flags[page].load(std::memory_order_relaxed) != 0) {
            g_page_flags[page].fetch_and(ReservedBit, std::memory_order_relaxed);
        }
    }
}

} // namespace VideoCommon::InvalSkip
