// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace Shader::StorageTable {

// StorageBufferDescriptor::indirect_offset: ordinary offsets use 22 bits, ~0U and ~1U
// are reserved. Tag 01 holds two 8-byte aligned offsets in bytes, each below 256 KiB.
// The binding and every consumer of its address use the same path; never store guest values.
constexpr u32 Limit = 1U << 18;
constexpr u32 Tag = 1U << 30;
constexpr bool Nested(u32 path) {
    return path >> 30 == 1;
}
constexpr bool Fits(u32 offset) {
    return offset < Limit && (offset & 7) == 0;
}
constexpr u32 Pack(u32 first, u32 second) {
    return Tag | (first << 12) | (second >> 3);
}
constexpr u32 First(u32 path) {
    return (path >> 12) & (Limit - 8);
}
constexpr u32 Second(u32 path) {
    return (path << 3) & (Limit - 8);
}

} // namespace Shader::StorageTable
