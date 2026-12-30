// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <algorithm>
#include <vector>

#include "common/alignment.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon {

/// The GOBs with a texel of each level (from `first` on) and layer of an image of `size` guest bytes (CohBook::Feed::ImageShows).
/// `slice`: a 2D image in blocks of more than one GOB in depth: one slice of a volume, the others lie between its GOBs.
[[nodiscard]] inline std::vector<CohBook::Feed::Texels> ShownGobs(const ImageInfo& info, u64 size, s32 first, bool& slice,
                                                                      std::vector<CohBook::Feed::Bare>* bare = nullptr) {
    constexpr u64 Gob = 0x200;
    const bool linear = info.type == ImageType::Linear;
    const u64 stride = info.resources.layers == 1 ? 0 : info.layer_stride ? info.layer_stride : CalculateLayerStride(info);
    std::vector<CohBook::Feed::Texels> gobs;
    const bool volume = info.type == ImageType::e3D;
    for (s32 level = first; level < info.resources.levels; ++level) {
        const s32 slices = volume ? static_cast<s32>((std::max)(1U, info.size.depth >> level)) : 1;
        for (s32 z = 0; z < slices; ++z) {
            const ImageCopy piece{.src_subresource = {level, 0, 1}, .src_offset = {0, 0, z},
                                  .extent = {info.size.width, info.size.height, 1}};
            const auto spans = CohCopySpans(info, 0, 0, size, {&piece, 1}, false);
            if (spans.empty()) return {};
            // Within one slice the runs are sorted and disjoint. A partial GOB can be reached
            // by several spans. Count its texels once, without filling a gap between GOBs.
            std::vector<CohBook::Feed::Texels> one;
            std::vector<CohBook::Feed::Bare> one_bare;
            CohBook::Feed::Bare now;
            const auto append = [&](u64 lo, u64 hi, bool rest) {
                if (!one.empty() && one.back().hi == lo && one.back().rest == rest) one.back().hi = hi;
                else one.push_back({lo, hi, level, z, rest});
            };
            u64 partial = 0, bytes = 0;
            const auto flush = [&] {
                if (bytes) append(partial, partial + Gob, bytes != Gob);
                if (bytes && bytes != Gob) now.at = partial, one_bare.push_back(now);
                bytes = 0;
                now = {};
            };
            for (const auto& [lo, hi] : spans) {
                if (linear) {
                    append(lo, hi, false);
                    continue;
                }
                for (u64 at = lo; at < hi;) {
                    const u64 start = Common::AlignDown(at, Gob);
                    if (bytes && partial != start) flush();
                    const u64 full = Common::AlignDown(hi, Gob);
                    if (at == start && at < full) {
                        append(at, full, false);
                        at = full;
                    } else {
                        partial = start;
                        const u64 stop = (std::min)(start + Gob, hi);
                        bytes += stop - at;
                        for (u64 k = at - start; k < stop - start; ++k) now.texels[k / 64] |= u64{1} << k % 64;
                        at = stop;
                    }
                }
            }
            flush();
            for (s32 layer = 0; layer < info.resources.layers; ++layer) {
                for (auto part : one) {
                    part.lo += layer * stride;
                    part.hi = (std::min)(part.hi + layer * stride, size);
                    if (!volume) part.layer = layer;
                    if (part.lo >= part.hi) return {};
                    gobs.push_back(part);
                }
                for (auto part : one_bare) {
                    part.at += layer * stride;
                    if (bare) bare->push_back(part);
                }
            }
        }
    }
    slice = info.type != ImageType::e3D && !linear && info.block.depth > 0 && info.resources.levels == 1;
    return gobs;
}

} // namespace VideoCommon

