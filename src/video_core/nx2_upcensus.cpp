// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <bit>
#include <mutex>
#include <string>
#include <unordered_set>

#include <fmt/format.h>

#include "common/literals.h"
#include "common/logging.h"
#include "video_core/nx2_upcensus.h"

namespace Tegra::UpCensus {
namespace {
using namespace Common::Literals;

constexpr std::array<const char*, static_cast<size_t>(C::Count)> names{
    "draw_skipped_garbage",
    "draw_unaligned_stride",
    "draw_stride69",
    "ts_reads",
    "alpha_ref_raw",
    "alpha_ref_rounded",
    "buf_join_big",
    "buf_join_big_page",
    "buf_join_max_mib",
    "dma_copy",
    "dma_copy_over_image",
    "tic_load_store_hint",
    "tic_load_store_hint_bc7",
    "split_entry",
    "split_mismatch",
    "split_park_call",
    "forced_wait",
    "forced_wait_inline",
    "forced_wait_inline_real",
    "pb_checked",
    "pb_changed_gpu",
    "pb_changed_gpu_late",
    "pb_changed_cpu_on_gpu_page",
    "pb_changed_cpu_waited",
    "pb_changed_cpu",
    "sem_regions",
    "sem_region_drops",
    "sem_release_second_page",
    "sem_release_first_page",
    "sem_acquire_first_page",
    "sem_acquire_second_page",
    "sparse_map_requests",
    "shared_range_reuses",
    "backing_check_pages",
    "backing_refreshes",
    "destroy_other_ranges",
    "sem_mirrored",
    "sem_shadowed",
    "tex_header_offset_remaps",
    "writeback_other_space",
    "writeback_fallback",
    "writeback_dropped",
    "unregister_other_space",
    "root_table_selects",
    "root_table_loads",
    "root_table_binds",
    "root_table_streams",
    "sparse_host_waits",
    "sparse_host_wait_ns",
    "sparse_host_wait_max_ns",
    "sparse_host_drops",
    "texel_views",
    "texel_views_max",
    "mid_draw_geometry_rebinds",
    "empty_texture_descriptors",
};

/// Logs the first few of an event and then each power of two.
bool Report(std::atomic<u64>& seen) {
    const u64 n = seen.fetch_add(1, std::memory_order_relaxed) + 1;
    return n <= 8 || std::has_single_bit(n);
}
} // Anonymous namespace

void Add(C counter, u64 amount) noexcept {
    if (!on) {
        return;
    }
    counts[static_cast<size_t>(counter)].fetch_add(amount, std::memory_order_relaxed);
}

void Max(C counter, u64 value) noexcept {
    if (!on) {
        return;
    }
    auto& slot = counts[static_cast<size_t>(counter)];
    u64 seen = slot.load(std::memory_order_relaxed);
    while (value > seen && !slot.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

void Dump(const char* why) noexcept try {
    std::string line;
    for (size_t i = 0; i < names.size(); ++i) {
        line += fmt::format(" {}={}", names[i], counts[i].load(std::memory_order_relaxed));
    }
    LOG_INFO(HW_GPU, "upcensus totals ({}):{}", why, line);
} catch (...) {
}

void OnPresent() noexcept {
    if (!on) {
        return;
    }
    static std::atomic<u64> presents{};
    if (presents.fetch_add(1, std::memory_order_relaxed) % 600 == 599) {
        Dump("present");
    }
}

void Draw(u64 first, u64 count, std::span<const u32> strides) noexcept {
    if (!on) {
        return;
    }
    static std::atomic<u64> garbage_logs{};
    static std::atomic<u64> stride_logs{};
    if (first + count > (u64{1} << 24)) {
        Add(C::DrawGarbage);
        if (Report(garbage_logs)) {
            LOG_WARNING(HW_GPU, "upcensus draw with garbage range: first {} count {}", first, count);
        }
    }
    bool unaligned = false;
    bool stride69 = false;
    for (const u32 stride : strides) {
        unaligned |= (stride & 3) != 0;
        stride69 |= stride == 69;
    }
    if (unaligned) {
        Add(C::DrawUnalignedStride);
        Add(C::DrawStride69, stride69 ? 1 : 0);
        if (Report(stride_logs)) {
            std::string list;
            for (const u32 stride : strides) {
                list += fmt::format(" {}", stride);
            }
            LOG_INFO(HW_GPU, "upcensus draw with an unaligned vertex stride:{}", list);
        }
    }
}

void AlphaRef(u32 packed_reference) noexcept try {
    if (!on || packed_reference == 0) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_set<u32> raw;
    static std::unordered_set<u32> rounded;
    const float reference = std::bit_cast<float>(packed_reference);
    const u32 step = reference >= 0.0f && reference <= 1.0f
                         ? static_cast<u32>(reference * 255.0f + 0.5f)
                         : packed_reference;
    std::scoped_lock lock{mutex};
    if (raw.insert(packed_reference).second) {
        Add(C::AlphaRefRaw);
    }
    if (rounded.insert(step).second) {
        Add(C::AlphaRefRounded);
    }
} catch (...) {
}

void BufferJoin(u64 overlap_begin, u64 overlap_size, u64 wanted_begin, u64 wanted_end,
                u64 page_size) noexcept {
    if (!on) {
        return;
    }
    Max(C::BufJoinMaxMib, overlap_size >> 20);
    if (overlap_size < 128_MiB) {
        return;
    }
    Add(C::BufJoinBig);
    const u64 shared_begin = (std::max)(overlap_begin, wanted_begin);
    const u64 shared_end = (std::min)(overlap_begin + overlap_size, wanted_end);
    const bool page_only = shared_end <= shared_begin + page_size;
    Add(C::BufJoinBigPage, page_only ? 1 : 0);
    static std::atomic<u64> logs{};
    if (Report(logs)) {
        LOG_INFO(HW_GPU, "upcensus join of a {} MiB buffer at {:#x} for [{:#x}, {:#x}){}",
                 overlap_size >> 20, overlap_begin, wanted_begin, wanted_end,
                 page_only ? ": shares one page" : "");
    }
}

void TicLoadStoreHint(u32 hint, u32 format, bool bc7) noexcept {
    if (!on || hint == 0) {
        return;
    }
    Add(C::TicLoadStoreHint);
    Add(C::TicLoadStoreHintBc7, bc7 ? 1 : 0);
    static std::atomic<u64> logs{};
    if (Report(logs)) {
        LOG_INFO(HW_GPU, "upcensus texture descriptor with load_store_hint: format {:#x}{}", format,
                 bc7 ? " (BC7)" : "");
    }
}

void SplitEntry(u32 method, u32 method_count, u64 entry_address, u64 entry_words, u64 split_end,
                bool resumes_later, u32 macro_start) noexcept {
    if (!on || method_count == 0) {
        return;
    }
    Add(C::SplitEntry);
    if (entry_address == split_end) {
        return;
    }
    Add(C::SplitMismatch);
    const bool park_call = method < macro_start && entry_words != method_count && resumes_later;
    Add(C::SplitParkCall, park_call ? 1 : 0);
    static std::atomic<u64> logs{};
    if (Report(logs)) {
        LOG_INFO(HW_GPU,
                 "upcensus split method {:#x} ({} left): entry {:#x}+{} does not continue {:#x}, "
                 "resumes later {}{}",
                 method, method_count, entry_address, entry_words, split_end, resumes_later,
                 park_call ? " (upstream parks it as a call)" : "");
    }
}

void FenceReleased(bool real, std::atomic<u32>& released) noexcept {
    if (on && real) {
        released.fetch_add(1, std::memory_order_relaxed);
    }
}

void ForcedWait(bool ran_inline, bool real_fence) noexcept {
    if (!on) {
        return;
    }
    Add(C::ForcedWait);
    Add(C::ForcedWaitInline, ran_inline ? 1 : 0);
    Add(C::ForcedWaitInlineReal, ran_inline && real_fence ? 1 : 0);
}

} // namespace Tegra::UpCensus
