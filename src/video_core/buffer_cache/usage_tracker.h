// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"

namespace VideoCommon {

class UsageTracker {
    // PAGE_SHIFT is a macro on FreeBSD
    static constexpr size_t BUFFER_BYTES_PER_BITSHIFT = 6;
    static constexpr size_t BUFFER_PAGE_SHIFT = 6 + BUFFER_BYTES_PER_BITSHIFT;
    static constexpr size_t BUFFER_PAGE_BYTES = 1 << BUFFER_PAGE_SHIFT;
    static constexpr u64 GRANULE_BYTES = u64{1} << BUFFER_BYTES_PER_BITSHIFT;
    /// Ranges spanning at least this many pages (256 KiB) are kept as intervals: native storage
    /// windows run up to 64 MiB, and marking one wrote 16384 words per bind.
    static constexpr size_t LARGE_PAGES = 64;
    /// Intervals kept at most; further large ranges are marked page by page.
    static constexpr size_t MAX_LARGE = 16;

public:
    explicit UsageTracker(size_t size) {
        const size_t num_pages = (size >> BUFFER_PAGE_SHIFT) + 1;
        pages.resize(num_pages, 0ULL);
        marked_begin = pages.size();
    }

    void Reset() noexcept {
        if (marked_begin < marked_end) {
            std::fill(pages.begin() + marked_begin, pages.begin() + marked_end, 0ULL);
        }
        marked_begin = pages.size();
        marked_end = 0;
        num_large = 0;
        recent.fill({~u64{0}, 0});
    }

    void Track(u64 offset, u64 size) noexcept {
        // Tracking is idempotent until Reset: skip ranges tracked just before. Draws bind the
        // same (often multi-megabyte) storage buffers again and again.
        for (const auto& [recent_offset, recent_size] : recent) {
            if (recent_offset == offset && recent_size == size) {
                return;
            }
        }
        recent[recent_cursor++ % recent.size()] = {offset, size};
        const size_t page = offset >> BUFFER_PAGE_SHIFT;
        const size_t page_end = (offset + size) >> BUFFER_PAGE_SHIFT;
        if (page_end < page || page_end >= pages.size()) {
            return;
        }
        // The granules [offset, offset + size) touches, as one interval: the same bytes the page
        // bits below would mark.
        if (size != 0 && page_end - page >= LARGE_PAGES &&
            TrackLarge(Common::AlignDown(offset, GRANULE_BYTES),
                       Common::AlignUp(offset + size, GRANULE_BYTES))) {
            return;
        }
        marked_begin = (std::min)(marked_begin, page);
        marked_end = (std::max)(marked_end, page_end + 1);
        TrackPage(page, offset, size);
        if (page == page_end) {
            return;
        }
        for (size_t i = page + 1; i < page_end; i++) {
            pages[i] = ~u64{0};
        }
        const size_t offset_end = offset + size;
        const size_t offset_end_page_aligned = Common::AlignDown(offset_end, BUFFER_PAGE_BYTES);
        TrackPage(page_end, offset_end_page_aligned, offset_end - offset_end_page_aligned);
    }

    [[nodiscard]] bool IsUsed(u64 offset, u64 size) const noexcept {
        const size_t page = offset >> BUFFER_PAGE_SHIFT;
        const size_t page_end = (offset + size) >> BUFFER_PAGE_SHIFT;
        if (page_end < page || page_end >= pages.size() || size == 0) {
            return false;
        }
        for (size_t i = 0; i < num_large; ++i) {
            if (large[i].first < offset + size && offset < large[i].second) {
                return true;
            }
        }
        // Pages outside [marked_begin, marked_end) hold no bits.
        if (page_end < marked_begin || page >= marked_end) {
            return false;
        }
        if (IsPageUsed(page, offset, size)) {
            return true;
        }
        if (page == page_end) {
            return false;
        }
        const size_t scan_end = (std::min)(page_end, marked_end);
        for (size_t i = (std::max)(page + 1, marked_begin); i < scan_end; i++) {
            if (pages[i] != 0) {
                return true;
            }
        }
        const size_t offset_end = offset + size;
        const size_t offset_end_page_aligned = Common::AlignDown(offset_end, BUFFER_PAGE_BYTES);
        return IsPageUsed(page_end, offset_end_page_aligned, offset_end - offset_end_page_aligned);
    }

private:
    void TrackPage(u64 page, u64 offset, u64 size) noexcept {
        pages[page] |= PageMask(offset, size);
    }

    bool IsPageUsed(u64 page, u64 offset, u64 size) const noexcept {
        return (pages[page] & PageMask(offset, size)) != 0;
    }

    /// Adds [begin, end) to the intervals, joining those it overlaps or touches. False when it
    /// would need a new interval and all are taken (the caller marks pages instead).
    bool TrackLarge(u64 begin, u64 end) noexcept {
        size_t i = 0;
        bool joined = false;
        while (i < num_large) {
            auto& [other_begin, other_end] = large[i];
            if (other_begin <= end && begin <= other_end) {
                begin = (std::min)(begin, other_begin);
                end = (std::max)(end, other_end);
                large[i] = large[--num_large];
                joined = true;
                continue;
            }
            ++i;
        }
        if (!joined && num_large == MAX_LARGE) {
            return false;
        }
        large[num_large++] = {begin, end};
        return true;
    }

    /// Bits of every 64-byte granule [offset, offset + size) touches in offset's page. Rounding
    /// the size down (as this did) missed the granules of unaligned or sub-64-byte ranges, and
    /// CPU writes into mapped buffers rely on IsUsed never missing a GPU use.
    static u64 PageMask(u64 offset, u64 size) noexcept {
        if (size == 0) {
            return 0;
        }
        const u64 offset_in_page = offset % BUFFER_PAGE_BYTES;
        const u64 end = std::min<u64>(offset_in_page + size, BUFFER_PAGE_BYTES);
        const u64 first_bit = offset_in_page >> BUFFER_BYTES_PER_BITSHIFT;
        const u64 num_bits = ((end - 1) >> BUFFER_BYTES_PER_BITSHIFT) - first_bit + 1;
        const u64 mask = num_bits >= 64 ? ~u64{0} : (u64{1} << num_bits) - 1;
        return mask << first_bit;
    }

    std::vector<u64> pages;
    /// Pages that may hold bits: [marked_begin, marked_end), empty when begin >= end.
    size_t marked_begin{};
    size_t marked_end{};
    /// Large tracked ranges, [begin, end) in bytes, 64-byte aligned, disjoint and not touching.
    std::array<std::pair<u64, u64>, MAX_LARGE> large{};
    size_t num_large{};
    /// Ranges tracked last, (offset, size).
    std::array<std::pair<u64, u64>, 4> recent{{{~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}}};
    size_t recent_cursor{};
};

} // namespace VideoCommon
