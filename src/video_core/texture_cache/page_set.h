// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// Pages of an image, one bit each: adding costs the pages added, whatever is in the set already.
/// Numbered from the page of the image's first byte.
class PageSet {
public:
    [[nodiscard]] bool Empty() const noexcept {
        return count == 0;
    }
    [[nodiscard]] bool Has(u64 page) const noexcept {
        return page / 64 < words.size() && ((words[page / 64] >> (page % 64)) & 1) != 0;
    }
    /// Goes up with each page added.
    [[nodiscard]] u64 Added() const noexcept {
        return added;
    }

    /// Adds [first, end) of an image of `num_pages`; func(first, end) for each run that was not in the set.
    template <typename Func>
    void Add(u64 first, u64 end, u64 num_pages, Func&& func) {
        if (words.size() * 64 < num_pages) {
            words.resize((num_pages + 63) / 64);
        }
        end = (std::min)(end, num_pages);
        for (u64 page = first; page < end;) {
            if (Has(page)) {
                ++page;
                continue;
            }
            const u64 run = page;
            for (; page < end && !Has(page); ++page) {
                words[page / 64] |= u64{1} << (page % 64);
            }
            count += page - run;
            added += page - run;
            func(run, page);
        }
    }

    void Remove(u64 first, u64 end) noexcept {
        for (u64 page = first; page < end && count != 0; ++page) {
            if (Has(page)) {
                words[page / 64] &= ~(u64{1} << (page % 64));
                --count;
            }
        }
    }

    /// Empties the set; func(first, end) for each run that was in it, by page.
    template <typename Func>
    void Take(Func&& func) {
        u64 run = 0;
        u64 stop = 0; // [run, stop): found, not handed over yet
        for (u64 index = 0; index < words.size() && count != 0; ++index) {
            for (u64 word = std::exchange(words[index], 0); word != 0;) {
                const u64 low = static_cast<u64>(std::countr_zero(word));
                const u64 length = static_cast<u64>(std::countr_one(word >> low));
                const u64 first = index * 64 + low;
                if (first != stop) {
                    if (run != stop) {
                        func(run, stop);
                    }
                    run = first;
                }
                stop = first + length;
                count -= length;
                word = low + length == 64 ? 0 : word >> (low + length) << (low + length);
            }
        }
        if (run != stop) {
            func(run, stop);
        }
    }

    void Clear() noexcept {
        std::ranges::fill(words, 0);
        count = 0;
    }

private:
    std::vector<u64> words;
    u64 count{};
    u64 added{};
};

} // namespace VideoCommon
