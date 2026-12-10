// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

/// Memory profile (Settings memory_profile: Standard, or Low for 16 GB Macs) resolved into its
/// levers once per game start. Levers are read at boot, at image creation or in slow periodic
/// blocks, never per draw: profiled hot code stays as it is in Standard.
namespace Common::MemProfile {

struct Levers {
    bool low{}; ///< The Low profile is in effect
    /// Top guest mip levels the host image of a sparse texture array does not keep (0..2).
    /// EDEN_NX2_LOWMEM_ARRAY_TRIM sets it in either profile.
    u32 sparse_array_trim{};
    /// Top guest mip levels the host image of another large sampled texture does not keep (Low:
    /// 1; never below sampled_trim_min_side texels on the longer side).
    /// EDEN_NX2_LOWMEM_TEXTURE_TRIM sets it in either profile.
    u32 sampled_trim{};
    /// The sampled trim's floor: no trimmed level below this many texels on the longer side
    /// (2048, Low 512). EDEN_NX2_LOWMEM_TRIM_MIN_SIDE sets it.
    u32 sampled_trim_min_side{2048};
    /// Staging memory the GPU may still read at one time, in bytes (512 MiB, Low 128 MiB): over
    /// it the staging pool waits for submitted work. EDEN_NX2_STAGING_BUDGET_MIB sets it.
    u64 staging_budget{u64{512} << 20};
    /// The stream buffer small uploads and uniforms go through, in bytes (256 MiB, Low 64 MiB).
    u64 stream_buffer{u64{256} << 20};
    /// Switch 2 titles: the size of all buffers from which the buffer cache collects each frame;
    /// from twice that it collects aggressively (512 MiB, Low 384 MiB; it was 1 GiB, which
    /// the cache reached and stayed at in long sessions). EDEN_NX2_BUFFER_CACHE_MIB sets it.
    u64 buffer_cache_bound{u64{512} << 20};
    /// Images with memory by tile: the bytes of tiles the game unmapped that they may keep
    /// bound, all together, before those are unbound in one go (64 MiB).
    /// EDEN_NX2_TILE_SLACK_MIB sets it.
    u64 sparse_tile_slack{u64{64} << 20};
};

/// Reads the setting and the developer overrides (EDEN_NX2_MEM_PROFILE=standard|low, then one
/// switch per lever) and logs the result. Core::System::Load calls it before the renderer of the
/// session exists; nothing else writes the levers.
void Resolve();

[[nodiscard]] const Levers& Get() noexcept;

/// "standard" or "low" (memcensus).
[[nodiscard]] const char* Name() noexcept;

} // namespace Common::MemProfile
