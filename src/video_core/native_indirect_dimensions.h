// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "video_core/macro_turing.h"

namespace Tegra {

inline bool IsNativeDimensionsSetter(std::span<const std::uint32_t> code, std::uint32_t start) {
    constexpr std::array<std::uint32_t, 6> instructions{0x00000087, 0xb9c7c008, 0x399c7f01,
                                                        0x00000003, 0x18c00008, 0xb99c7f00};
    const std::size_t offset = std::size_t{start} * 3;
    return offset <= code.size() && code.size() - offset >= instructions.size() &&
           std::equal(instructions.begin(), instructions.end(), code.begin() + offset);
}

/// Where NativeMacroMayAccessDimensions found a possible access (diagnostics).
struct NativeDimensionsAccess {
    enum class Kind { OutOfCode, UnknownAddress, Dimensions } kind{};
    std::uint32_t pc{};
    std::uint32_t lane{};
    std::uint32_t address{}; ///< For Dimensions: the data RAM word
};

// Unknown addresses are conservative: a deferred word must be materialized before any
// instruction could observe or partially overwrite it, including a branch's other path.
inline bool NativeMacroMayAccessDimensions(std::span<const std::uint32_t> code,
                                           std::uint32_t start,
                                           NativeDimensionsAccess* why = nullptr) {
    using Word = std::uint32_t;
    struct Cursor {
        Word pc;
        bool ending;
    };
    const std::size_t count = code.size() / 3;
    std::vector<bool> visited(count * 2);
    std::vector<Cursor> pending{{start, false}};
    while (!pending.empty()) {
        const auto [pc, ending] = pending.back();
        pending.pop_back();
        if (pc >= count) {
            if (why)
                *why = {NativeDimensionsAccess::Kind::OutOfCode, pc, 0, 0};
            return true;
        }
        const std::size_t key = std::size_t{pc} * 2 + ending;
        if (visited[key])
            continue;
        visited[key] = true;
        const auto d =
            TuringMacroInterpreter::Decode({code[pc * 3 + 2], code[pc * 3 + 1], code[pc * 3]});
        for (Word lane = 0; lane < 2; ++lane) {
            if (d.op[lane] != 30 && d.op[lane] != 31)
                continue;
            std::optional<Word> address;
            switch (d.src_a[lane]) {
            case 24:
                address = 0;
                break;
            case 25:
                address = Word(std::int32_t(std::int16_t(d.imm[lane])));
                break;
            case 26:
                address = Word(std::int32_t(std::int16_t(d.imm[1 - lane])));
                break;
            case 27:
                address = (d.imm[0] << 16) | d.imm[1];
                break;
            default:
                break;
            }
            if (!address || (*address >= 0x20 && *address <= 0x22)) {
                if (why)
                    *why = {address ? NativeDimensionsAccess::Kind::Dimensions
                                    : NativeDimensionsAccess::Kind::UnknownAddress,
                            pc, lane, address.value_or(0)};
                return true;
            }
        }
        if (ending)
            continue;
        pending.push_back({pc + 1, d.end});
        for (Word lane = 0; lane < 2; ++lane) {
            if (d.op[lane] == 23 || d.op[lane] == 24) {
                pending.push_back({pc + (d.imm[lane] & 0x7fff), d.end});
            } else if (d.op[lane] >= 25 && d.op[lane] <= 29) {
                const auto offset = std::int32_t(d.imm[lane] << 19) >> 19;
                if (offset != -4096) {
                    pending.push_back(
                        {Word(std::int32_t(pc) + offset), d.end && !(d.imm[lane] & 0x4000)});
                }
            }
        }
    }
    return false;
}

class NativeDimensionsAccessCache {
public:
    bool MayAccess(std::span<const std::uint32_t> code, std::uint32_t start,
                   std::uint64_t generation) {
        if (code.data() != last_code || generation != last_generation) {
            entries.clear();
            last_code = code.data();
            last_generation = generation;
        }
        const auto found = entries.find(start);
        if (found != entries.end())
            return found->second;
        const bool result = NativeMacroMayAccessDimensions(code, start);
        entries.emplace(start, result);
        return result;
    }

private:
    const std::uint32_t* last_code{};
    std::uint64_t last_generation{};
    std::unordered_map<std::uint32_t, bool> entries;
};

inline bool IsNativeDimensionsConsumer(std::uint32_t start) {
    return start == 0x42 || start == 0x7c || start == 0x8b || start == 0x16f || start == 0x1ec ||
           start == 0x23a;
}

// Used only after the complete uploaded compute program has matched its known hash.
inline std::optional<std::uint32_t> NativeDimensionOutput(std::uint32_t start, std::uint32_t pc,
                                                          std::uint32_t lane) {
    switch (start) {
    case 0x42:
        if (pc == 0x4b && lane == 1)
            return 0;
        if (pc == 0x4c)
            return lane + 1;
        break;
    case 0x7c:
        if (pc == 0x85)
            return lane;
        if (pc == 0x86 && lane == 0)
            return 2;
        break;
    case 0x8b:
        if (pc == 0x91)
            return lane;
        if (pc == 0x92 && lane == 0)
            return 2;
        break;
    case 0x16f:
        if (pc == 0x187)
            return lane;
        if (pc == 0x188 && lane == 0)
            return 2;
        break;
    case 0x1ec:
        if (pc == 0x1f3)
            return lane;
        if (pc == 0x1f4 && lane == 0)
            return 2;
        break;
    case 0x23a:
        if (pc == 0x23e && lane == 0)
            return 0;
        if (pc == 0x23f)
            return lane + 1;
        break;
    }
    return std::nullopt;
}

} // namespace Tegra
