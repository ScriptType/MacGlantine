// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "shader_recompiler/storage_table.h"

namespace VideoCommon {

/// Address of the final pointer word, not its value. The front reads with its store overlay;
/// the back uses the same memory reader as for a one-level table. Zero means no binding.
template <bool CheckRoot = false, class Memory, class Read>
u64 StorageTableEntry(const Memory& memory, u64 root, u32 path, Read read) {
    const auto entry = [&](u64 table, u32 offset) -> u64 {
        const u64 address = table + offset;
        return table && address >= table && memory.IsFullyMappedRange(address, sizeof(u64))
                   ? address
                   : 0;
    };
    if (!Shader::StorageTable::Nested(path)) [[likely]] {
        if constexpr (CheckRoot)
            return entry(root, path);
        return root ? root + path : 0;
    }
    const u64 first = entry(root, Shader::StorageTable::First(path));
    return first ? entry(read(first), Shader::StorageTable::Second(path)) : 0;
}

template <bool CheckRoot = false, class Memory>
u64 StorageTableEntry(const Memory& memory, u64 root, u32 path) {
    return StorageTableEntry<CheckRoot>(memory, root, path,
                                        [&](u64 at) { return memory.template Read<u64>(at); });
}

} // namespace VideoCommon
