// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>
#include <vector>

#include "common/settings.h"
#include "video_core/texture_cache/nx2_move.h"

/// Diagnosis: what a batch of moves (nx2_move.h) should have done, from the processor's own layout
/// code (SwizzleImageToSpan) and nothing of the planner's.
namespace VideoCommon::Move {

/// A view as its texels lie in a dump: level by level, layer by layer, rows without a gap; scaled
/// texels for a scaled image. Depth with stencil: all floats, then all stencils. A buffer: its bytes.
struct Dumped {
    const ImageInfo* info; ///< null: guest bytes
    u64 guest_size;
    bool scaled;
};
[[nodiscard]] u64 DumpBytes(const Dumped& view, const Settings::ResolutionScalingInfo& resolution);

struct Verdict {
    u64 wrong{};      ///< bytes of the target that are not what they should be
    u64 first{};      ///< the first of them, in the dump
    u64 neighbours{}; ///< ... of them: bytes nobody asked for
    u64 carried{};    ///< guest bytes that had to arrive
    u64 differed{};   ///< of them: the target held another value before
    u64 accounts{};   ///< runs whose result does not say what became of them
    u64 same_numbers{}; ///< ... of `wrong`: in words that say the same in B10G11R11 (SameNumbers)
    u64 same_before{};  ///< ... of `differed`
    u64 other_form{};   ///< What ByValue took out of `wrong` and `differed`
    u64 first_at{~u64{0}}; ///< The first wrong one that was asked for: in the target's guest bytes, in which run it came, and both words
    u32 first_run{}, wanted{}, got{};
};
/// Two words that a sampler or a blend cannot tell apart in B10G11R11: where a channel is no number (exponent all ones, and a fraction), any
/// fraction will do. The chip writes one form of it for every texel of a tile that a pass has touched, drawn or not.
[[nodiscard]] inline bool SameNumbers(u32 a, u32 b) noexcept {
    const auto channel = [&](u32 shift, u32 fraction) {
        const u32 mask = (1U << (fraction + 5)) - 1, x = a >> shift & mask, y = b >> shift & mask, ones = 31U << fraction;
        return x == y || (x > ones && y > ones);
    };
    return channel(0, 6) && channel(11, 6) && channel(22, 5);
}
/// Takes out what differs only so, if one of the views has that format: what stands there is what the chip made of the same number, and nobody was
/// told of a write, for there was none. Not for MOVE's own tests: a copy keeps every bit.
void ByValue(Verdict& verdict, std::span<const Dumped> views) noexcept;
/// `before`: the dump of each view before the batch; `after`: of view `target` after it.
[[nodiscard]] Verdict Judge(std::span<const Dumped> views, std::span<const Run> runs,
                            std::span<const Result> results,
                            std::span<const std::span<const u8>> before, u32 target,
                            std::span<const u8> after,
                            const Settings::ResolutionScalingInfo& resolution);

} // namespace VideoCommon::Move
