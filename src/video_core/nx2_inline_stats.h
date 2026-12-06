// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <iterator>
#include <mutex>
#include <unordered_set>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "core/core.h"
#include "video_core/nx2_perf_counters.h"

// Small inline writes (RasterizerVulkan::AccelerateInlineToMemory) by the code that made them and
// by the path they took in BufferCache::InlineMemory, summed over 600 presents and logged as
// `nx2inline` lines. Only while EDEN_NX2_PERF_TRIGGER is set, like Nx2Perf.
namespace VideoCommon::Nx2Inline {

enum class Source : u32 {
    Qmd,          ///< Compute method 0x107: the inline QMD (256 bytes)
    DimsFallback, ///< KeplerCompute::CopyNativeDimensions without the GPU copy
    Reset,        ///< The indirect draw record reset program, done on the CPU
    I2mCompute,   ///< The compute engine's inline-to-memory (its macros' upload words)
    I2m,          ///< Other inline-to-memory engines and anything else
    Count,
};

enum class Stat : u32 {
    Writes,
    Bytes,
    Unregistered, ///< Deferred CPU write: no cache buffer holds the range
    CleanPage,    ///< Deferred CPU write: no GPU-written byte in its pages
    GpuPage,      ///< Uploaded in place: a GPU-written byte in its pages
    GpuExact,     ///< Of those, a GPU-written byte inside the written range itself
    DimsOnlyPage, ///< Of GpuPage, every GPU-written range of the pages is a dimensions copy
    Direct,       ///< Of GpuPage, written by the CPU into the mapped cache buffer
    RejInUse,     ///< Direct write rejected: recorded or in-flight GPU work uses the range
    RejPending,   ///< Direct write rejected: a recorded transfer still writes the range
    RejNotMapped, ///< Direct write rejected: the cache buffer is not host-mapped
    RejOff,       ///< Direct write rejected: direct writes are off
    Reorder,      ///< Staged copy in the upload command buffer
    Inpass,       ///< Staged copy in the main command buffer (render pass break)
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Source::Count)> source_names{
    "qmd", "dims_fallback", "reset", "i2m_compute", "i2m"};
inline constexpr std::array<const char*, static_cast<size_t>(Stat::Count)> stat_names{
    "writes",    "bytes",  "unregistered", "clean_page", "gpu_page",   "gpu_exact",     "dims_only_page",
    "direct",    "rej_in_use", "rej_pending", "rej_not_mapped", "rej_off", "reorder", "inpass"};

inline std::array<std::array<std::atomic<u64>, static_cast<size_t>(Stat::Count)>,
                  static_cast<size_t>(Source::Count)>
    stats{};
inline std::atomic<u64> dims_gpu_copies_qmd{};   ///< Dimensions copied by the GPU into a QMD
inline std::atomic<u64> dims_gpu_copies_other{}; ///< Into an inline-to-memory destination
/// Full pending-transfer lists that merged ranges of different command buffers, raising the
/// older one's tick (Vulkan Buffer::MarkPendingTransfer). Always counted: rare by design.
inline std::atomic<u64> pending_tick_raises{};
// QMD reads at launch (KeplerCompute, native indirect on): grid taken from GPU-written words that
// a dimensions copy of the emulator wrote, or something else wrote; whole QMD GPU-written.
inline std::atomic<u64> qmd_grid_emulator{};
inline std::atomic<u64> qmd_grid_guest{};
inline std::atomic<u64> qmd_gpu_flush{};

/// Device addresses of 12-byte dimension copies the GPU made. Written by GPUBack (worker prep)
/// and read by the GPU thread: every access holds dims_slots_mutex.
inline std::unordered_set<u64> dims_slots;
inline std::mutex dims_slots_mutex;

inline thread_local Source source = Source::I2m;
/// Set by BufferCache::InlineMemory around its upload, so other callers of the upload don't count.
inline thread_local bool counting = false;

/// Sets the source while perf counting is on; without it, touches no thread-local state.
struct SourceScope {
    explicit SourceScope(Source next) {
        if (Nx2Perf::enabled) {
            previous = source;
            source = next;
        }
    }
    ~SourceScope() {
        if (Nx2Perf::enabled) {
            source = previous;
        }
    }
    SourceScope(const SourceScope&) = delete;
    SourceScope& operator=(const SourceScope&) = delete;
    Source previous{};
};

inline void Add(Stat stat, u64 amount = 1) {
    stats[static_cast<size_t>(source)][static_cast<size_t>(stat)].fetch_add(
        amount, std::memory_order_relaxed);
}

inline void NoteDimsCopy(u64 device_addr, bool qmd) {
    (qmd ? dims_gpu_copies_qmd : dims_gpu_copies_other).fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lock{dims_slots_mutex};
    if (dims_slots.size() > 65536) {
        dims_slots.clear();
    }
    dims_slots.insert(device_addr);
}

inline bool IsDimsSlot(u64 device_addr) {
    std::scoped_lock lock{dims_slots_mutex};
    return dims_slots.contains(device_addr);
}

/// Logs the sums of the last 600 presents (GPU thread, after an inline write).
inline void MaybeLog() {
    static u64 last_bucket{};
    static u64 last_present{};
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    const u64 bucket = present / 600;
    if (bucket == last_bucket) {
        return;
    }
    const u64 frames = present > last_present ? present - last_present : 1;
    last_bucket = bucket;
    last_present = present;
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line),
                   "nx2inline present={} frames={} dims_gpu_qmd={} dims_gpu_other={} "
                   "qmd_grid_emulator={} qmd_grid_guest={} qmd_gpu_flush={} pending_tick_raises={}",
                   present, frames, dims_gpu_copies_qmd.exchange(0), dims_gpu_copies_other.exchange(0),
                   qmd_grid_emulator.exchange(0), qmd_grid_guest.exchange(0), qmd_gpu_flush.exchange(0),
                   pending_tick_raises.exchange(0));
    for (size_t s = 0; s < stats.size(); ++s) {
        fmt::format_to(std::back_inserter(line), " |{}", source_names[s]);
        for (size_t i = 0; i < stats[s].size(); ++i) {
            fmt::format_to(std::back_inserter(line), " {}={}", stat_names[i], stats[s][i].exchange(0));
        }
    }
    LOG_INFO(HW_GPU, "{}", fmt::to_string(line));
}

} // namespace VideoCommon::Nx2Inline
