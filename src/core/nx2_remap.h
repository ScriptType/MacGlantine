// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"

namespace Core::Memory {

inline constexpr u64 NoBacking = ~u64{0};

/// A guest range of `pages` pages is mapped again, from now on onto the backing from `target` on. Address by address: `old_at(i)` is what page i showed
/// before (a backing offset, or NoBacking). The same page as before is left out; else fresh(offset, i, moved) for what it shows now, and gone(offset, i)
/// for what it showed. A page that only `moved` within the range is both: its lease lay on the old address, the new one was never protected.
/// Two walks, however many pages have a second address.
template <class OldAt, class Fresh, class Gone>
void SplitRemap(u64 pages, u64 target, u64 page_size, OldAt&& old_at, Fresh&& fresh, Gone&& gone) {
    std::vector<bool> shown; // by page of the new backing: another address of the range showed it. Empty: none
    for (u64 i = 0; i < pages; ++i) {
        const u64 before = old_at(i);
        if (before == NoBacking || before < target || before == target + i * page_size) continue;
        if (const u64 page = (before - target) / page_size; page < pages) {
            if (shown.empty()) shown.resize(pages);
            shown[page] = true;
        }
    }
    for (u64 i = 0; i < pages; ++i) {
        const u64 before = old_at(i), now = target + i * page_size;
        if (before == now) continue;
        fresh(now, i, !shown.empty() && shown[i]);
        if (before != NoBacking) gone(before, i);
    }
}

} // namespace Core::Memory
