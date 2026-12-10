// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <string_view>

#include "common/logging.h"
#include "common/nx2_mem_profile.h"
#include "common/settings.h"

namespace Common::MemProfile {

namespace {
Levers levers;
} // namespace

void Resolve() {
    Levers next{};
    const char* const forced = std::getenv("EDEN_NX2_MEM_PROFILE");
    next.low = forced != nullptr
                   ? std::string_view{forced} == "low"
                   : Settings::values.memory_profile.GetValue() == Settings::MemoryProfile::Low;
    next.sparse_array_trim = next.low ? 2 : 0;
    if (const char* const trim = std::getenv("EDEN_NX2_LOWMEM_ARRAY_TRIM")) {
        next.sparse_array_trim = static_cast<u32>(std::clamp(std::atoi(trim), 0, 2));
    }
    next.sampled_trim = next.low ? 1 : 0;
    if (const char* const trim = std::getenv("EDEN_NX2_LOWMEM_TEXTURE_TRIM")) {
        next.sampled_trim = static_cast<u32>(std::clamp(std::atoi(trim), 0, 2));
    }
    // (Low: textures from 1024 texels a side lose their top level, not only those from 4096.)
    next.sampled_trim_min_side = next.low ? 512U : 2048U;
    if (const char* const side = std::getenv("EDEN_NX2_LOWMEM_TRIM_MIN_SIDE")) {
        next.sampled_trim_min_side = static_cast<u32>(std::clamp(std::atoi(side), 256, 8192));
    }
    next.staging_budget = u64{next.low ? 128U : 512U} << 20;
    // (64 MiB in both profiles: at 256 MiB in Standard, title 1's pool textures kept 250 MiB
    // of tiles the game had unmapped through a 25-minute session and never reached the bound.)
    next.sparse_tile_slack = u64{64} << 20;
    if (const char* const slack = std::getenv("EDEN_NX2_TILE_SLACK_MIB")) {
        next.sparse_tile_slack = u64{static_cast<u32>(std::clamp(std::atoi(slack), 0, 65536))}
                                 << 20;
    }
    next.stream_buffer = u64{next.low ? 64U : 256U} << 20;
    next.buffer_cache_bound = u64{next.low ? 384U : 512U} << 20;
    if (const char* const bound = std::getenv("EDEN_NX2_BUFFER_CACHE_MIB")) {
        if (const int mib = std::atoi(bound); mib >= 64 && mib <= 65536) {
            next.buffer_cache_bound = u64{static_cast<u32>(mib)} << 20;
        }
    }
    if (const char* const budget = std::getenv("EDEN_NX2_STAGING_BUDGET_MIB")) {
        next.staging_budget = u64{static_cast<u32>(std::clamp(std::atoi(budget), 16, 65536))} << 20;
    }
    levers = next;
    LOG_INFO(Common, "Memory profile: {} (sparse array trim {}, texture trim {} down to {}, "
                     "staging budget {} MiB, stream buffer {} MiB, tile slack {} MiB, buffer cache "
                     "bound {} MiB)",
             Name(), levers.sparse_array_trim, levers.sampled_trim, levers.sampled_trim_min_side,
             levers.staging_budget >> 20,
             levers.stream_buffer >> 20, levers.sparse_tile_slack >> 20,
             levers.buffer_cache_bound >> 20);
}

const Levers& Get() noexcept {
    return levers;
}

const char* Name() noexcept {
    return levers.low ? "low" : "standard";
}

} // namespace Common::MemProfile
