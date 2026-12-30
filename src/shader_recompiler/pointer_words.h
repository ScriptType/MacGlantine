// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include "common/common_types.h"

namespace Shader {

/// Certificate for runtime-routed u32 stores. A bit in words names an 8-byte load in
/// one uniform buffer. Each store is either in the second half of a 16-byte record,
/// or within `extent` bytes of a base in bounded. The shader may choose ANY binding.
/// No answer for fixed writes through that binding, nor for a different route.
struct PointerWords {
    static constexpr u32 Limit = 1U << 20;
    u64 routed{}, holders{}, words{}, bounded{};
    u32 bank{}, extent{}, alignment{16};
    enum class Result : u8 { Stood, Driver, Overlap, Input, Alignment, Wrap, NoHolder, NoRange, NoStamp, Count };

    struct Checked {
        std::array<u64, 64> heads;
        u32 count{};
        u64 safe{}; // bit i: second-half stores only at or past first[i]
        std::array<u32, 64> first;

        /// Absolute device intervals. Slice only this writer's pending stamp: no
        /// erase, so another writer (also one from this dispatch) still counts.
        void Stamp(u32 index, u64 begin, u64 size, auto&& stamp, auto&& skipped) const {
            const u64 end = begin + size;
            if (index < 64 && (safe & (u64{1} << index))) {
                const u64 start = begin + first[index];
                for (u32 j = 0; j < count; ++j) {
                    const u64 at = heads[j];
                    if (at < start || at < begin || at + 8 > end) continue;
                    if (at > begin) stamp(begin, at - begin);
                    skipped(at);
                    begin = at + 8;
                }
            }
            if (begin < end) stamp(begin, end - begin);
        }
    };

    /// Check the final uniform binding, not the guest descriptor. `word` is the
    /// buffer cache's ComputeUniformWord: both halves must still be known.
    /// `alone`: the memory there has no second device address. Else a store through
    /// that one stamps only itself, and a reader here needs this binding's full stamp.
    Result Check(Checked& out, const auto& descs, bool pushed, const auto& bases,
                 const auto& bindings, auto&& word, auto&& alone) const {
        out.safe = out.count = 0;
        if (!words) return Result::Input;
        const auto read = [&](u32 off) -> std::optional<u64> {
            const auto lo = word(off), hi = word(off + 4);
            if (!lo || !hi) return {};
            return u64{*hi} << 32 | *lo;
        };
        std::array<u32, 64> starts;
        u32 count = 0, farthest = 0;
        for (u64 m = words; m; m &= m - 1) {
            const u32 j = std::countr_zero(m);
            const auto value = read(j * 8);
            if (!value) return Result::Input;
            if (*value & 15) return Result::Alignment;
            if (bounded >> j & 1) {
                const u32 low = static_cast<u32>(*value);
                if (low > ~0U - Limit) return Result::Wrap;
                starts[count++] = low;
                farthest = (std::max)(farthest, (low & (alignment - 1)) + extent);
            }
        }
        bool shared = false;
        for (u64 m = holders; m; m &= m - 1) {
            const auto& b = bindings[std::countr_zero(m)];
            if (!b.direct || b.size < 8 || (b.device_addr & 15)) continue;
            if (alone(b.device_addr)) out.heads[out.count++] = b.device_addr;
            else shared = true;
        }
        if (!out.count) return shared ? Result::Overlap : Result::NoHolder;
        std::sort(out.heads.begin(), out.heads.begin() + out.count);
        for (u64 m = routed; m; m &= m - 1) {
            const u32 i = std::countr_zero(m);
            const auto& b = bindings[i];
            if (!b.direct || (b.device_addr & 15) || b.device_addr > out.heads[out.count - 1] ||
                b.device_addr + b.size <= out.heads[0]) continue;
            const auto& desc = descs[i];
            u32 first = 0;
            if (!pushed && desc.indirect_offset != ~0U) {
                // The live loaded base is unknown. A bounded store has its own
                // candidate at distance < farthest (including alignment padding).
                first = farthest;
            } else {
                u32 base;
                if (pushed) {
                    base = bases[i];
                    if ((base & 15) || base != static_cast<u32>(b.gpu_addr)) continue;
                } else {
                    if (desc.cbuf_index != bank || desc.cbuf_offset % 8) continue;
                    const auto value = read(desc.cbuf_offset);
                    if (!value) continue;
                    base = static_cast<u32>(*value) & ~(alignment - 1);
                }
                bool apart = true;
                for (u32 j = 0; j < count && apart; ++j) {
                    // Subtraction is truncated to 32 bits by the emitter. Check
                    // modulo 2^32, including the wrap at the end of the range.
                    const u32 delta = starts[j] - base;
                    apart = delta >= b.size && u64{delta} + extent <= (u64{1} << 32);
                }
                if (!apart) continue;
            }
            out.first[i] = first;
            out.safe |= u64{1} << i;
        }
        return out.safe ? Result::Stood : Result::NoRange;
    }
};
} // namespace Shader
