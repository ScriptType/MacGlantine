// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_gate_diag.h"

/// Why the game's stores to pages the GPU writes too are served one by one, the more the longer one plays: two suspects,
/// and the honest reasons beside them, DIAG builds only. They change no decision.
/// mark_spans: times the list of GPU writes under way, 256 long before MarkTicks, became one range over all.
/// mark_span_refused, mark_refused, used_refused: page transfers asked for by a store and refused, one per attempt: only by
/// that range; because a GPU write noted on the page itself has not run; because a buffer's use there has not. (The first
/// reason met: without MarkTicks a transfer only the range refuses is not asked about uses.) Both rules for the marks are
/// kept here, whichever the cache uses. hv_store_ref_mark is another unit: each store in the pause after a refusal too.
/// pages_out, pages_out_free: pages outside the direct windows at the line; and of those the ones without a real
/// conflict, that is without both a GPU write and a store of the game in the last 8 frames.
namespace VideoCommon::P40 {

#ifdef NX2_COH_DIAG

inline thread_local bool t_store = false; ///< The page transfer under way was asked for by a store, not a read

/// Under the buffer cache's mutex.
class Marks {
public:
    explicit Marks(size_t limit_ = 256) : limit{limit_} {}

    template <typename IsFree>
    void Note(u64 begin, u64 end, u64 tick, IsFree&& is_free) {
        exact[{begin, end}] = tick;
        if (exact.size() >= look_at) {
            std::erase_if(exact, [&](const auto& mark) { return is_free(mark.second); });
            look_at = (std::max<size_t>)(64, 2 * exact.size());
        }
        if (old_rule.size() >= 32) {
            std::erase_if(old_rule, [&](const Mark& mark) { return is_free(mark.tick); });
        }
        for (Mark& mark : old_rule) {
            if (mark.begin == begin && mark.end == end) {
                mark.tick = tick;
                return;
            }
        }
        if (old_rule.size() >= limit) {
            Mark span{begin, end, tick};
            for (const Mark& mark : old_rule) {
                span = {(std::min)(span.begin, mark.begin), (std::max)(span.end, mark.end),
                        (std::max)(span.tick, mark.tick)};
            }
            old_rule.assign(1, span);
            GateDiag::Add(GateDiag::Key::MarkSpans);
            return;
        }
        old_rule.push_back({begin, end, tick});
    }

    /// A page transfer asks for [begin, end).
    template <typename IsFree>
    void Ask(u64 begin, u64 end, IsFree&& is_free) {
        if (!t_store) {
            return;
        }
        if (std::ranges::any_of(exact, [&](const auto& mark) {
                return mark.first.first < end && begin < mark.first.second && !is_free(mark.second);
            })) {
            GateDiag::Add(GateDiag::Key::MarkRefused);
        } else if (std::ranges::any_of(old_rule, [&](const Mark& mark) {
                       return mark.begin < end && begin < mark.end && !is_free(mark.tick);
                   })) {
            GateDiag::Add(GateDiag::Key::MarkSpanRefused);
        }
    }

private:
    struct Mark {
        u64 begin;
        u64 end;
        u64 tick;
    };
    size_t limit;
    std::vector<Mark> old_rule;
    std::map<std::pair<u64, u64>, u64> exact; ///< [begin, end) -> tick, without a limit
    size_t look_at = 64;
};
inline Marks marks;

/// GPU writes and trapped stores of the last 8 frames. (A store to an open page is not heard; the next GPU write closes
/// it again. A GPU write of guessed length counts whole, so pages_out_free is a lower limit.)
class Conflicts {
public:
    static constexpr u64 Frames = 8;

    void Written(u64 addr, u64 size) {
        std::scoped_lock lock{mutex};
        written[frame % Frames].emplace_back(addr, addr + size);
    }
    void Stored(u64 addr, u64 size) {
        std::scoped_lock lock{mutex};
        for (u64 page = addr >> 12; page <= (addr + size - 1) >> 12; ++page) {
            stored[page] = frame;
        }
    }
    void NextFrame() {
        std::scoped_lock lock{mutex};
        written[++frame % Frames].clear();
    }
    /// Pages for which `outside(page)` holds, with a GPU write and a store of the game in the last 8 frames.
    template <typename Outside>
    u64 Count(Outside&& outside) {
        std::scoped_lock lock{mutex};
        std::erase_if(stored, [&](const auto& page) { return page.second + Frames <= frame; });
        return static_cast<u64>(std::ranges::count_if(stored, [&](const auto& entry) {
            const u64 page = entry.first;
            return outside(page) && std::ranges::any_of(written, [page](const auto& ranges) {
                return std::ranges::any_of(ranges, [page](const auto& range) {
                    return range.first < (page + 1) << 12 && page << 12 < range.second;
                });
            });
        }));
    }

private:
    std::mutex mutex; ///< Innermost
    u64 frame = 0;
    std::array<std::vector<std::pair<u64, u64>>, Frames> written;
    std::unordered_map<u64, u64> stored; ///< Page -> frame
};
inline Conflicts conflicts;

/// A page transfer is refused because a buffer's use of the page has not run.
inline void Used() noexcept {
    GateDiag::Add(GateDiag::Key::UsedRefused, t_store ? 1 : 0);
}
inline void Written(u64 addr, u64 size) { conflicts.Written(addr, size); }
inline void Stored(u64 addr, u64 size) { conflicts.Stored(addr, size); }
/// Before GateDiag::Frame, which prints the line.
inline void Frame() {
    using Pages = Nx2Direct::Pages;
    if ((GateDiag::frames.load(std::memory_order_relaxed) + 1) % 300 == 0) {
        const u64 out = Pages::DemotedBytes(0, u64{1} << Pages::ADDRESS_BITS) >> Pages::PAGE_BITS;
        const auto outside = [](u64 page) { return Pages::DemotedBytes(page << Pages::PAGE_BITS, 1) != 0; };
        GateDiag::Set(GateDiag::Key::PagesOut, out);
        GateDiag::Set(GateDiag::Key::PagesOutFree, out - conflicts.Count(outside));
    }
    conflicts.NextFrame();
}

#else
inline void Used() noexcept {}
inline void Written(u64, u64) noexcept {}
inline void Stored(u64, u64) noexcept {}
inline void Frame() noexcept {}
#endif

} // namespace VideoCommon::P40
