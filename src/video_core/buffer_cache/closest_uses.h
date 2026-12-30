// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>

#include "common/common_types.h"

namespace VideoCommon {

/// Buffer::MarkUsage's full list, down to `low` uses: merge(first, second) puts the second use into the first and erases it. Each time the closest two
/// of one command buffer, else the first two of different ones that touch. Of equally close ones the first in the list's order (by the first index, then
/// the second). In the order of their begins only neighbours can be the closest, and only what begins before a use ends can touch it: so not every
/// pair is looked at.
template <size_t Most, class Uses, class Merge>
void MergeClosestUses(Uses& uses, size_t low, Merge&& merge) noexcept {
    static_assert(Most <= 16);
    std::array<u64, Most> order; ///< A use in one number: its command buffer (from the oldest on), its begin (an offset in a buffer, below 2^40), its index
    size_t count = 0;            ///< 0: to be sorted
    while (uses.size() > low) {
        if (count == 0) {
            u64 oldest = ~u64{0};
            for (const auto& use : uses) oldest = (std::min)(oldest, use.tick);
            for (; count < uses.size(); ++count) order[count] = (uses[count].tick - oldest) << 44 | uses[count].begin << 4 | count;
            std::sort(order.begin(), order.begin() + count);
        }
        u64 closest = ~u64{0};
        size_t pair = 0, from = 0, to = 0; ///< Their indices as one number; where they stand in the order
        const auto look = [&](u64 gap, size_t i, size_t j, size_t at, size_t next) {
            const size_t both = i < j ? i << 4 | j : j << 4 | i;
            if (gap < closest || (gap == closest && both < pair)) closest = gap, pair = both, from = at, to = next;
        };
        for (size_t at = 0; at + 1 < count; ++at) {
            const size_t i = order[at] & 15;
            const auto& a = uses[i];
            for (size_t next = at + 1; next < count; ++next) {
                const size_t j = order[next] & 15;
                const auto& b = uses[j];
                if (b.tick != a.tick) break;
                look(b.begin > a.end ? b.begin - a.end : 0, i, j, at, next);
                if (b.begin > a.end) break;
            }
        }
        const bool same_tick = closest != ~u64{0};
        for (size_t i = 0; !same_tick && closest != 0 && i < count; ++i) {
            for (size_t j = i + 1; closest != 0 && j < count; ++j) {
                if (uses[i].begin <= uses[j].end && uses[j].begin <= uses[i].end) look(0, i, j, 0, 0);
            }
        }
        if (closest == ~u64{0}) return;
        merge(pair >> 4, pair & 15);
        if (!same_tick) {
            count = 0; // (it has another command buffer now)
            continue;
        }
        // The merged use begins where the earlier one of the two did, so it takes that one's place in the order.
        order[from] = pair >> 4;
        --count;
        for (size_t at = to; at < count; ++at) order[at] = order[at + 1];
        for (size_t at = 0; at < count; ++at) order[at] = (order[at] & 15) - ((order[at] & 15) > (pair & 15));
    }
}

} // namespace VideoCommon
