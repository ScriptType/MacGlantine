// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>

namespace Common {

/// The off tokens of the NX2 switches: 0, off, false, no, n, f (any case).
[[nodiscard]] inline bool Nx2EnvOff(std::string_view value) {
    constexpr std::array<std::string_view, 6> off{"0", "off", "false", "no", "n", "f"};
    return std::ranges::any_of(off, [value](std::string_view token) {
        return std::ranges::equal(value, token, [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) == b;
        });
    });
}

} // namespace Common
