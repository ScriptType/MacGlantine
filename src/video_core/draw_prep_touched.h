// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <bit>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

class PrepChannel;

/// The registers of a front engine written since its last draw-prep packet (draw_prep.h): a bit
/// each, plus a bit per word that has one (no branch per write; the packet visits them in
/// register order). `full`: send the whole register file instead (first packet, writes made
/// where none is noted); `hold` keeps it so (while a legacy HLE macro runs: it writes registers
/// directly, between its draws).
template <size_t NumRegs>
struct PrepTouched {
    static constexpr size_t Words = 64;
    static_assert(NumRegs <= Words * 64);

    std::array<u64, Words> bits{};
    u64 summary{};
    bool full{true};
    bool hold{};

    void Note(u32 method) {
        // Out of range methods land on a bit past NumRegs (never sent) or alias a register,
        // which then sends its current value: harmless either way.
        const u32 index = method & (Words * 64 - 1);
        bits[index / 64] |= u64{1} << (index % 64);
        summary |= u64{1} << (index / 64);
    }
    [[nodiscard]] bool Any() const {
        return summary != 0;
    }
    /// Calls func(method) for each register noted, in order, and clears them.
    template <typename Func>
    void Take(Func&& func) {
        for (u64 words = std::exchange(summary, 0); words != 0; words &= words - 1) {
            const u32 word = static_cast<u32>(std::countr_zero(words));
            for (u64 set = std::exchange(bits[word], 0); set != 0; set &= set - 1) {
                const u32 method = word * 64 + static_cast<u32>(std::countr_zero(set));
                if (method < NumRegs) {
                    func(method);
                }
            }
        }
    }
    void Clear() {
        for (u64 words = std::exchange(summary, 0); words != 0; words &= words - 1) {
            bits[std::countr_zero(words)] = 0;
        }
        full = hold;
    }
};

} // namespace VideoCommon
