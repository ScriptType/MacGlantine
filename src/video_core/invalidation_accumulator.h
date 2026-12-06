// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"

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

class InvalidationAccumulator {
public:
    InvalidationAccumulator() = default;
    ~InvalidationAccumulator() = default;

    /// The exact bytes of each write, overlapping and adjacent writes joined. The buffer cache
    /// takes these ranges as the bytes the CPU wrote: it subtracts them from the GPU-written
    /// ranges byte-exactly (WriteMemory), and its uploads skip GPU-written bytes. Its pass gets
    /// them in 32-byte blocks where no GPU-modified buffer data is under the added bytes
    /// (RasterizerVulkan::InnerInvalidation).
    void Add(GPUVAddr address, size_t size) noexcept {
        if (size == 0) {
            return;
        }
        if (accumulated_size != 0) {
            const GPUVAddr end_address = start_address + accumulated_size;
            const GPUVAddr write_end = address + size;
            // A gap between two writes can hold GPU-written bytes: only touching or overlapping
            // writes join.
            if (address <= end_address && start_address <= write_end) {
                start_address = (std::min)(start_address, address);
                accumulated_size = (std::max)(end_address, write_end) - start_address;
                return;
            }
            buffer.emplace_back(start_address, accumulated_size);
        }
        start_address = address;
        accumulated_size = size;
    }

    /// Calls f for each accumulated range once, sorted, with overlapping and adjacent ranges
    /// joined, and empties the accumulator.
    template <typename F>
    [[nodiscard]] bool InvalidateAll(F&& f) noexcept {
        if (NonEmpty()) {
            if (!buffer.empty()) {
                buffer.emplace_back(start_address, accumulated_size);
                SortAndMergeRanges(buffer);
                for (auto [address, size] : buffer)
                    f(address, size);
                buffer.clear();
            } else {
                f(start_address, accumulated_size);
            }
            start_address = 0;
            accumulated_size = 0;
            return true;
        }
        return false;
    }

    /// InvalidateAll without the joins: f for each range as added (the invalidation skip decides
    /// per range; the caller sorts and joins the survivors).
    template <typename F>
    [[nodiscard]] bool TakeAll(F&& f) noexcept {
        if (!NonEmpty()) {
            return false;
        }
        for (auto [address, size] : buffer)
            f(address, size);
        f(start_address, accumulated_size);
        buffer.clear();
        start_address = 0;
        accumulated_size = 0;
        return true;
    }

    /// Calls f for each range as added (verification of InvalidateAll's joins).
    template <typename F>
    void ForEachPending(F&& f) const {
        if (NonEmpty()) {
            for (auto [address, size] : buffer)
                f(address, size);
            f(start_address, accumulated_size);
        }
    }

private:
    /// Ranges can start at GPU address 0.
    bool NonEmpty() const noexcept {
        return accumulated_size != 0;
    }

    std::vector<std::pair<VAddr, size_t>> buffer;
    GPUVAddr start_address = 0;
    size_t accumulated_size = 0;
};

} // namespace VideoCommon
