// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

#ifdef NX2_COH_DIAG
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <string>

#include <fmt/format.h>
#endif

/// Which way a DMA copy between buffers went (BufferCache::DirectDmaCopy): by the chip into the target's window, or as ever, and why. Counted in diagnosis builds only.
namespace VideoCommon::DmaWay {

enum class Why : u8 {
    Idle,       ///< Nothing under way there: the CPU copies without waiting
    NoWindows,  ///< No direct memory for this channel, or the pages were given up
    SecondName, ///< The target has another device address
    Pieces,     ///< Source or target is not one range of memory
    Overlap,
    Hot,        ///< The game's cores keep storing on the target's pages: a lease would hold them up, and what draws there is read by the CPU
    Book,       ///< Memory has not every byte of the target, or awaits one
    Source,     ///< The source's window or buffer copy cannot be had
    Lease,      ///< The target's window or its lease is refused
    Moved,      ///< The mapping changed meanwhile
    Count,
};

#ifdef NX2_COH_DIAG
struct Counts {
    std::atomic<u64> copies{}, bytes{}, staged{}, windows{}, buffers{};
    std::array<std::atomic<u64>, static_cast<size_t>(Why::Count)> refused{};
    /// One copy in 64 against the bytes the CPU's way would have written; every copy: is the target leased, does no other view hold it. 0 expected.
    std::atomic<u64> compared{}, wrong{}, raced{}, not_leased{}, not_told{}, planted_lease{}, planted_tell{};
    std::atomic<u64> for_target{}, for_source{}, for_page{}, for_memory{}; ///< What the CPU's way would have waited for (the first that applies)
    std::atomic<u64> blits{}, blits_by_chip{};       ///< 2D blits that would go through memory and move one piece of bytes as it is
    std::atomic<u64> waits{}, wait_us{};             ///< The recorder's for the chip, at ALL places
    std::atomic<u64> read_waits{}, read_wait_us{};   ///< ... of these to read bytes such a copy still has to write: the wait has only moved
};
inline Counts counts{};
/// The last targets, by device address (the recorder's).
struct Target {
    u64 begin{}, end{}, tick{};
};
inline std::array<Target, 64> targets{};
/// The recorder waits for tick `tick` to read [begin, end): for such a copy?
[[nodiscard]] inline bool ReadsTarget(u64 begin, u64 end, u64 tick) noexcept {
    return std::ranges::any_of(targets, [&](const Target& t) { return t.begin < end && begin < t.end && t.tick == tick; });
}
struct WaitTimer {
    std::atomic<u64>*count, *us;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~WaitTimer() {
        if (!count) return;
        ++*count;
        *us += static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
    }
};
/// Running sums. WRONG: a byte differs, a target was written without a lease, or another view was not told.
[[nodiscard]] inline std::string Text() {
    const Counts& c = counts;
    const auto no = [&](Why why) { return c.refused[static_cast<size_t>(why)].load(); };
    return fmt::format("nx2dma copies by the chip {}: n={} bytes={} source staged={} window={} buffer={} | instead of a wait for: target={} source={} direct page={} what memory lacks={} | as ever: idle={} no_windows={} second_name={} pieces={} overlap={} hot={} book={} source={} lease={} moved={} | "
                       "compared={} wrong={} raced={} not_leased={} not_told={} (planted {} {}) | 2D blits of one piece: asked={} by the chip={} | recorder waits for the chip, all places: n={} us={}; to read such a target n={} us={}",
                       c.wrong || c.not_leased || c.not_told ? "WRONG" : c.compared ? "RIGHT" : "NOT_EXERCISED", c.copies.load(), c.bytes.load(), c.staged.load(), c.windows.load(), c.buffers.load(), c.for_target.load(), c.for_source.load(), c.for_page.load(), c.for_memory.load(),
                       no(Why::Idle), no(Why::NoWindows), no(Why::SecondName), no(Why::Pieces), no(Why::Overlap), no(Why::Hot), no(Why::Book), no(Why::Source), no(Why::Lease), no(Why::Moved),
                       c.compared.load(), c.wrong.load(), c.raced.load(), c.not_leased.load(), c.not_told.load(), c.planted_lease.load(), c.planted_tell.load(), c.blits.load(), c.blits_by_chip.load(),
                       c.waits.load(), c.wait_us.load(), c.read_waits.load(), c.read_wait_us.load());
}
#endif

inline bool Refused([[maybe_unused]] Why why) noexcept {
#ifdef NX2_COH_DIAG
    counts.refused[static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
#endif
    return false;
}

} // namespace VideoCommon::DmaWay
