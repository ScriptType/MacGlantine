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
    next.staging_budget = u64{next.low ? 128U : 512U} << 20;
    next.sparse_tile_slack = u64{next.low ? 64U : 256U} << 20;
    next.stream_buffer = u64{next.low ? 64U : 256U} << 20;
    next.pressure_collect = next.low;
    if (const char* const budget = std::getenv("EDEN_NX2_STAGING_BUDGET_MIB")) {
        next.staging_budget = u64{static_cast<u32>(std::clamp(std::atoi(budget), 16, 65536))} << 20;
    }
    levers = next;
    LOG_INFO(Common, "Memory profile: {} (sparse array trim {}, texture trim {}, staging budget "
                     "{} MiB, stream buffer {} MiB)",
             Name(), levers.sparse_array_trim, levers.sampled_trim, levers.staging_budget >> 20,
             levers.stream_buffer >> 20);
}

const Levers& Get() noexcept {
    return levers;
}

const char* Name() noexcept {
    return levers.low ? "low" : "standard";
}

} // namespace Common::MemProfile
