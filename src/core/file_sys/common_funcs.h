// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/common_types.h"

namespace FileSys {

constexpr u64 AOC_TITLE_ID_MASK = 0x7FF;
constexpr u64 AOC_TITLE_ID_OFFSET = 0x1000;
constexpr u64 BASE_TITLE_ID_MASK = 0xFFFFFFFFFFFFE000;

/**
 * Gets the base title ID from a given title ID.
 *
 * @param title_id The title ID.
 * @returns The base title ID.
 */
[[nodiscard]] constexpr u64 GetBaseTitleID(u64 title_id) {
    return title_id & BASE_TITLE_ID_MASK;
}

/**
 * Gets the base title ID with a program index offset from a given title ID.
 *
 * @param title_id The title ID.
 * @param program_index The program index.
 * @returns The base title ID with a program index offset.
 */
[[nodiscard]] constexpr u64 GetBaseTitleIDWithProgramIndex(u64 title_id, u64 program_index) {
    return GetBaseTitleID(title_id) + program_index;
}

/// Patch archives may record the title with the update bit set. Mod roots and program
/// membership use the program ID, while the existing library and save IDs are untouched.
[[nodiscard]] constexpr u64 GetProgramFromPatchId(u64 id) {
    return id & ~0x800ULL;
}

/// Switch 2 Editions may keep data under the original application's ID. Only use this
/// relation with a verified native NPDM; the prefix alone is not a platform test.
[[nodiscard]] constexpr u64 GetSwitch1ApplicationID(u64 id) {
    return (id >> 56) == 4 ? (id & 0x00FFFFFFFFFFFFFFULL) | 0x0100000000000000ULL : id;
}

[[nodiscard]] constexpr bool IsEditionPair(u64 legacy, u64 native) {
    return (legacy >> 56) == 1 && (native >> 56) == 4 && legacy == GetBaseTitleID(legacy) &&
           (GetSwitch1ApplicationID(native) == legacy || GetSwitch1ApplicationID(native) == legacy + 1);
}

/// A session-scoped alias, never a global conversion of a native title ID. Prefer the
/// previous host namespace, unless records exist only under the executable's own ID.
struct EditionIdentity {
    u64 host{};
    u64 executable{};

    constexpr u64 HostId(u64 id) const {
        return host && id == executable ? host : id;
    }
    constexpr u64 GuestId(u64 id) const {
        return host && id == host ? executable : id;
    }

    template <typename Exists>
    u64 Resolve(u64 requested, Exists exists) const {
        if (!host || (requested != executable && requested != host)) {
            return requested;
        }
        return !exists(host) && exists(executable) ? executable : host;
    }
};

/**
 * Gets the AOC (Add-On Content) base title ID from a given title ID.
 *
 * @param title_id The title ID.
 * @returns The AOC base title ID.
 */
[[nodiscard]] constexpr u64 GetAOCBaseTitleID(u64 title_id) {
    return GetBaseTitleID(title_id) + AOC_TITLE_ID_OFFSET;
}

/**
 * Gets the AOC (Add-On Content) ID from a given AOC title ID.
 *
 * @param aoc_title_id The AOC title ID.
 * @returns The AOC ID.
 */
[[nodiscard]] constexpr u64 GetAOCID(u64 aoc_title_id) {
    return aoc_title_id & AOC_TITLE_ID_MASK;
}

} // namespace FileSys
