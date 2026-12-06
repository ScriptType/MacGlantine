// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>

#include "common/common_types.h"

namespace VideoCommon {

/// The store-driven uniform stream (EDEN_NX2_UBO_TAGS, nx2_perf_counters.h): what the back knows
/// of the graphics uniform slots (stage, constant buffer index) from the front's tags.
/// Vulkan::BufferCacheRuntime keeps each slot's last ring slice; a slot's tag says that guest
/// memory under it may differ from that slice. A tag is set by the front's packets
/// (PrepChannel::ApplySync) and cleared only where the back compared or copied the slot's bytes
/// (BindSmallUniformReusing). Back thread only (inline draw prep: the front, which is the back).
namespace UboTags {
inline constexpr size_t NumStages = 5;
inline constexpr u32 NumSlots = 18;
/// Bit set: the slot's bytes are compared (or copied) at its next use.
inline std::array<u32, NumStages> back_tags{~0U, ~0U, ~0U, ~0U, ~0U};
/// Copies of GPU contents into guest memory that no packet of the front announces at the time
/// they land (texture downloads, on any thread): counted after each one. The back tags every
/// slot when the count moved (BindCleanUniform).
inline std::atomic<u64> guest_writebacks{};
inline u64 back_writebacks_seen{};
} // namespace UboTags

} // namespace VideoCommon
