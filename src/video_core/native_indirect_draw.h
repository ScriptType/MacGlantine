// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Tegra {

inline constexpr std::array<std::uint32_t, 84> NativeMultiDrawInstructions{
    0x00000003, 0x1d000000, 0x31c28300, 0x00000003, 0x1d200000, 0x31c40300, 0x00000003, 0x1c302000,
    0x81cc6f00, 0x00000003, 0x18c00000, 0x30030300, 0x00000003, 0x18c00005, 0x0c5c6700, 0x00000007,
    0x18c01a10, 0x3483c300, 0x00000003, 0x18c02004, 0x8c5c7700, 0x00140003, 0x1d10017d, 0xf1c18300,
    0x4a600003, 0x18c00111, 0xb1d08300, 0x30340003, 0x1c000543, 0x701c0300, 0x10d41903, 0x18c00638,
    0xf01c0300, 0x20200003, 0x05c00000, 0x300c0300, 0x00000003, 0x18c02001, 0xf02c7700, 0x2c3417e3,
    0x03c00161, 0xb08c0300, 0x01140007, 0x18c00161, 0x74210b00, 0x00000003, 0x18c02001, 0x302c7700,
    0x2c3417e3, 0x03c00161, 0xb07c0300, 0x01140007, 0x18c00161, 0x74210b00, 0x00000003, 0x18c007ff,
    0xb02c7700, 0x00000007, 0x25282001, 0x304c7700, 0x00000003, 0x18c02000, 0xcc5c7700, 0x00000003,
    0x18c00000, 0xb04c5f00, 0x00000003, 0x18c00000, 0x31cc0300, 0x00000003, 0x18c007fc, 0x0c5c7700,
    0x9d141437, 0x18c00111, 0xb18c0300, 0x0d14638f, 0x18c00143, 0xb18c0300, 0x60a00003, 0x18c00190,
    0x318c0301, 0x50a00003, 0x18c00000, 0x318c0300,
};

inline bool IsNativeMultiDraw(std::span<const std::uint32_t> code, std::uint32_t start) {
    const std::size_t offset = std::size_t{start} * 3;
    return offset <= code.size() && code.size() - offset >= NativeMultiDrawInstructions.size() &&
           std::equal(NativeMultiDrawInstructions.begin(), NativeMultiDrawInstructions.end(),
                      code.begin() + offset);
}

inline constexpr std::array<std::uint32_t, 42> NativeIndexedDrawInstructions{
    0x00000003, 0x1d180000, 0x31c20300, 0x00940003, 0x18c0017d, 0xf1c10300, 0x3c745437,
    0x1d000111, 0xb1c08300, 0x6a201903, 0x18c00638, 0xf00c0300, 0x20200003, 0x00c00000,
    0x301c0300, 0x00000003, 0x18c02001, 0x702c7700, 0x2c3417e3, 0x03c00161, 0xb04c0300,
    0x01140003, 0x18c00161, 0x718c0300, 0x00000007, 0x22109a10, 0x34424300, 0x00000003,
    0x18c007ff, 0x702c7700, 0x9d141437, 0x18c00111, 0xb18c0300, 0x0d14638f, 0x18c00143,
    0xb18c0300, 0x60a00003, 0x18c00190, 0x318c0301, 0x00a00003, 0x18c00000, 0x318c0300,
};

inline bool IsNativeIndexedDraw(std::span<const std::uint32_t> code, std::uint32_t start) {
    const std::size_t offset = std::size_t{start} * 3;
    return offset <= code.size() && code.size() - offset >= NativeIndexedDrawInstructions.size() &&
           std::equal(NativeIndexedDrawInstructions.begin(), NativeIndexedDrawInstructions.end(),
                      code.begin() + offset);
}

// NVN's DrawArrays macro (two parameters, count and first): writes 0x586 = 0 (BEGIN), 0x35d =
// first, 0x35e = count and 0x585 = 0 (END), reading no register.
inline constexpr std::array<std::uint32_t, 6> NativeArrayDrawInstructions{
    0x4d144d77, 0x18c00161, 0xb1c00301, 0x8a200003, 0x18c00161, 0x700c0300,
};

inline bool IsNativeArrayDraw(std::span<const std::uint32_t> code, std::uint32_t start) {
    const std::size_t offset = std::size_t{start} * 3;
    return offset <= code.size() && code.size() - offset >= NativeArrayDrawInstructions.size() &&
           std::equal(NativeArrayDrawInstructions.begin(), NativeArrayDrawInstructions.end(),
                      code.begin() + offset);
}

inline std::optional<std::uint32_t> NativeMultiDrawCount(std::span<const std::uint32_t> prefix,
                                                         std::uint32_t remaining_words) {
    if (prefix.size() != 5 || prefix[0] != 0 || prefix[3] != 0 || std::int32_t(prefix[1]) <= 0 ||
        std::int32_t(prefix[4]) <= 0)
        return {};
    const auto count = std::min(prefix[1], prefix[4]);
    if (std::uint64_t{count} * 5 != remaining_words)
        return {};
    return count;
}

struct NativeMultiDrawFinalState {
    std::uint32_t first_index{};
    std::optional<std::array<std::uint32_t, 5>> last_draw;
};

inline NativeMultiDrawFinalState SummarizeNativeMultiDraw(std::span<const std::uint32_t> records) {
    NativeMultiDrawFinalState state;
    for (std::size_t offset = 0; offset + 5 <= records.size(); offset += 5) {
        state.first_index = records[offset + 2];
        if (records[offset + 1] == 0)
            continue;
        std::array<std::uint32_t, 5> draw;
        std::copy_n(records.begin() + offset, 5, draw.begin());
        state.last_draw = draw;
    }
    return state;
}

// Retire only an ordered, host-visible prefix. A later ready batch cannot bypass an
// unfinished one: zero-instance draws retain state from preceding batches.
template <typename Pending, typename Read, typename Apply>
std::size_t RetireNativeIndirectPrefix(std::vector<Pending>& pending, Read&& read, Apply&& apply) {
    std::size_t retired{};
    std::vector<std::uint32_t> words;
    for (const auto& entry : pending) {
        words.resize(entry.words);
        if (!read(entry, std::span{words}))
            break;
        apply(entry, SummarizeNativeMultiDraw(words));
        ++retired;
    }
    pending.erase(pending.begin(), pending.begin() + retired);
    return retired;
}

// These registers survive the macro's constant-buffer/base-register reset.
inline constexpr std::uint32_t NativeDrawRegisterBit(std::uint32_t method) {
    switch (method) {
    case 0x5f7:
        return 1;
    case 0x5f8:
        return 2;
    case 0x586:
        return 4;
    case 0x585:
        return 8;
    case 0x35d:
        return 16;
    case 0x35e:
        return 32;
    default:
        return 0;
    }
}

/// The vertex first and count a native array draw leaves pending (0x35d, 0x35e).
inline constexpr std::uint32_t NativeArrayDrawRegisterMask = 16 | 32;

} // namespace Tegra
