// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Page checks of long ranges (a native indirect draw without an index limit binds everything
// mapped after its start: Donkey Kong 466 MB per draw) skip whole blocks by one summary bit each.
// The page marks stay the truth. A summary bit is derived from them, and a block whose bit does
// not answer is walked as before.
#pragma once

#include <cstdlib>
#ifdef NX2_COH_DIAG
#include <array>
#include <atomic>
#endif

#include "common/common_types.h"
#include "common/logging.h"
#ifdef NX2_COH_DIAG
#include "common/spin_recursive_mutex.h"
#endif

namespace VideoCommon::RangeSummary {

/// EDEN_NX2_RANGE_SUMMARY: on, 0 = off. The bits are kept in either case.
inline bool On() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_RANGE_SUMMARY");
        bool set = value == nullptr || value[0] != '0';
#ifndef NX2_COH_DIAG
        if (value != nullptr && value[0] == 'v') {
            LOG_ERROR(HW_GPU, "EDEN_NX2_RANGE_SUMMARY=verify needs a diagnosis build: stays off");
            set = false;
        }
#endif
        const char* const text = value != nullptr ? value : "1";
        LOG_INFO(HW_GPU, "EDEN_NX2_RANGE_SUMMARY: {}", set ? text : "0");
        return set;
    }();
    return on;
}

/// The places that must clear a tracker block's clean bit, and Direct: that must set a direct one.
enum class Place : u32 { None, ChangeRegion, Coh, FlushCached, ReleaseKept, Direct };

#ifdef NX2_COH_DIAG
/// EDEN_NX2_RANGE_SUMMARY=verify: every answer is compared with the full walk, which is used.
inline bool Verify() {
    static const bool verify = [] {
        const char* const value = std::getenv("EDEN_NX2_RANGE_SUMMARY");
        return value != nullptr && value[0] == 'v';
    }();
    return verify;
}
/// EDEN_NX2_RANGE_SUMMARY_PLANT=1 to 5 leaves out this Place: verify must report it.
inline bool Planted(Place place) {
    static const u32 plant = [] {
        const char* const value = std::getenv("EDEN_NX2_RANGE_SUMMARY_PLANT");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    return plant == static_cast<u32>(place) && place != Place::None;
}
struct Counts {
    std::atomic<u64> checks, differ, skipped, walked;
    std::array<std::atomic<u64>, 6> places; ///< by Place: how often it had a bit to change
};
inline Counts counts{};
inline void NotePlace(Place place) {
    counts.places[static_cast<size_t>(place)].fetch_add(1, std::memory_order_relaxed);
}
inline void NoteBlocks(u64 skipped, u64 walked) {
    counts.skipped.fetch_add(skipped, std::memory_order_relaxed);
    counts.walked.fetch_add(walked, std::memory_order_relaxed);
}
/// The full walk's answer, compared.
inline bool Compare(const char* what, u64 addr, u64 size, bool summary, bool walk) {
    const u64 n = counts.checks.fetch_add(1, std::memory_order_relaxed) + 1;
    if (summary != walk && counts.differ.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "range summary DIFFERS: {} addr={:#x} size={:#x} summary={} walk={}", what,
                  addr, size, summary, walk);
    }
    if ((n & 0xffff) == 0) {
        const auto place = [](Place p) {
            return counts.places[static_cast<size_t>(p)].load(std::memory_order_relaxed);
        };
        LOG_INFO(HW_GPU,
                 "range summary: checks={} differ={} blocks_skipped={} blocks_walked={} cleared: "
                 "change_region={} coh={} flush_cached={} release_kept={} direct_set={}",
                 n, counts.differ.load(std::memory_order_relaxed),
                 counts.skipped.load(std::memory_order_relaxed),
                 counts.walked.load(std::memory_order_relaxed), place(Place::ChangeRegion),
                 place(Place::Coh), place(Place::FlushCached), place(Place::ReleaseKept),
                 place(Place::Direct));
    }
    return walk;
}
#else
constexpr bool Verify() {
    return false;
}
constexpr bool Planted(Place) {
    return false;
}
constexpr void NotePlace(Place) {}
constexpr void NoteBlocks(u64, u64) {}
constexpr bool Compare(const char*, u64, u64, bool, bool walk) {
    return walk;
}
#endif

} // namespace VideoCommon::RangeSummary
