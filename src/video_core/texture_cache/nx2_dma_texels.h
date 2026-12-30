// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace VideoCommon {

/// A DMA copy between a buffer and an image says its offset, length and pitch in units of its own (`unit` bytes, mostly one). The chip copies whole texels: what lies between
/// two of them would be left out without a word. Rows that lie over each other it cannot read at all. Such a copy goes through memory.
struct DmaRow {
    u32 unit{}, x{}, length{}, pitch{};
    u64 address{}; ///< Of the buffer
};
[[nodiscard]] constexpr bool WholeTexels(u32 texel, const DmaRow& row) noexcept {
    return texel != 0 && u64{row.unit} * row.x % texel == 0 && u64{row.unit} * row.length % texel == 0 && u64{row.unit} * row.pitch % texel == 0 && row.address % texel == 0 && row.pitch >= row.length;
}
static_assert(WholeTexels(4, {1, 0, 8, 64, 0x1000}) && WholeTexels(4, {1, 0, 64, 64, 0x1000}) && !WholeTexels(4, {1, 0, 8, 4, 0x1ffc}));
static_assert(!WholeTexels(4, {1, 0, 6, 64, 0x1000}) && !WholeTexels(4, {1, 2, 8, 64, 0x1000}) && !WholeTexels(4, {1, 0, 8, 66, 0x1000}) && !WholeTexels(4, {1, 0, 8, 64, 0x1002}));

} // namespace VideoCommon
