// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

namespace VideoCommon {

/// Sorts (address, size) ranges and joins the overlapping and adjacent ones, in place: the
/// caches' invalidations only depend on the union of the bytes.
template <typename Ranges>
void SortAndMergeRanges(Ranges& ranges) {
    if (ranges.size() < 2) {
        return;
    }
    std::sort(ranges.begin(), ranges.end());
    size_t out = 0;
    for (size_t i = 1; i < ranges.size(); ++i) {
        auto& last = ranges[out];
        const auto& [address, size] = ranges[i];
        if (address <= last.first + last.second) {
            using Size = std::remove_cvref_t<decltype(last.second)>;
            last.second = (std::max)(last.second, static_cast<Size>(address + size - last.first));
        } else {
            ranges[++out] = ranges[i];
        }
    }
    ranges.resize(out + 1);
}

} // namespace VideoCommon
