#include <array>
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "core/guest_memory.h"
#include "core/core.h"
#include "core/memory.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "common/nx2_mem_profile.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_direct.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#include <fmt/ranges.h>

#include "common/range_sets.inc"
#include "common/scope_exit.h"
#include "shader_recompiler/write_bound.h"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/shader_environment.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_page_census.h"
#include "video_core/nx2_param_watch.h"
#include "video_core/nx2_prov.h"
#include "video_core/nx2_sgate_log.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/cache_tracking_diagnostics.h"
#include "video_core/texture_cache/util.h"


namespace Nx2Alias {
// See BufferCache::GuestAliasStats.
inline bool StatsEnabled() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_ALIAS_STATS");
        return value && value[0] == '1';
    }();
    return on;
}
inline bool ShadowEnabled() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_ALIAS_SHADOW");
        return value && value[0] == '1';
    }();
    return on;
}
inline u64 KeyHash(std::initializer_list<u64> values) {
    u64 hash = 0x9e3779b97f4a7c15ULL;
    for (u64 value : values) {
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
        hash ^= hash >> 31;
    }
    return hash;
}
} // namespace Nx2Alias

namespace Nx2RootTables = Tegra::Nx2RootTables; // EDEN_NX2_ROOT_TABLES (video_core/nx2.h)

namespace Nx2TablePtr {
/// EDEN_NX2_TABLE_PTR_REACH_MIB=<compute>[,<graphics>] (MiB, 1..1024 each; one value sets both;
/// unset or invalid: 1024, as upstream b72195422b; it was 64 until 2026-12-05): how far a read-only native pointer read from a table in memory (a
/// storage descriptor with an indirect offset: the base of an object pool, read anywhere in it)
/// is bound past itself, to its mapping's end at most and within the device's storage buffer
/// range. Upstream b72195422b binds these to 1 GiB, fork a5b68a3956 compute ones to 256 MiB
/// (OoT's light probes lie 104-122 MiB past their pointer: the Hyrule Field white haze).
inline const std::array<u64, 2> reach = [] {
    using namespace Common::Literals;
    std::array<u64, 2> result{1024_MiB, 1024_MiB}; // compute, graphics
    const char* const text = std::getenv("EDEN_NX2_TABLE_PTR_REACH_MIB");
    if (text == nullptr) {
        return result;
    }
    // "<digits>" or "<digits>,<digits>", each 1..1024; anything else (signs, spaces, an empty
    // or extra field, "256oops", "256,") rejects the whole setting: both stay 1 GiB.
    const std::string_view setting{text};
    const size_t comma = setting.find(',');
    const auto parse = [](std::string_view field) -> u64 {
        if (field.empty() || field.size() > 4) {
            return 0;
        }
        u64 mib = 0;
        for (const char digit : field) {
            if (digit < '0' || digit > '9') {
                return 0;
            }
            mib = mib * 10 + static_cast<u64>(digit - '0');
        }
        return mib >= 1 && mib <= 1024 ? mib : 0;
    };
    const u64 compute = parse(setting.substr(0, comma));
    const u64 graphics =
        comma == std::string_view::npos ? compute : parse(setting.substr(comma + 1));
    if (compute == 0 || graphics == 0) {
        return result;
    }
    result[0] = compute << 20;
    result[1] = graphics << 20;
    return result;
}();
} // namespace Nx2TablePtr

namespace Nx2Watch {
// EDEN_NX2_WATCH=auto: while the draw trace window runs, remember every storage buffer bound by
// traced draws (EDEN_NX2_TRACE_VSHASH) and log buffer cache events that touch them.
struct Range { u64 va; u64 size; u64 daddr; };
inline std::array<Range, 8>& Ranges() { static std::array<Range, 8> r{}; return r; }
inline size_t& Count() { static size_t c = 0; return c; }
inline bool Enabled() {
    static const bool on = std::getenv("EDEN_NX2_WATCH") != nullptr;
    return on && Core::g_nx2_trace_active.load(std::memory_order_relaxed);
}
inline void Add(u64 va, u64 size, u64 daddr) {
    for (size_t i = 0; i < Count(); ++i) if (Ranges()[i].va == va) return;
    if (Count() < Ranges().size()) Ranges()[Count()++] = {va, size, daddr};
}
inline int FindVa(u64 va, u64 size) {
    for (size_t i = 0; i < Count(); ++i)
        if (va < Ranges()[i].va + Ranges()[i].size && Ranges()[i].va < va + size) return int(i);
    return -1;
}
inline int FindDa(u64 da, u64 size) {
    for (size_t i = 0; i < Count(); ++i)
        if (da < Ranges()[i].daddr + Ranges()[i].size && Ranges()[i].daddr < da + size) return int(i);
    return -1;
}
} // namespace Nx2Watch

namespace VideoCommon {

using Core::DEVICE_PAGESIZE;

template <class P>
BufferCache<P>::BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_)
    : runtime{runtime_}, device_memory{device_memory_}, memory_tracker{device_memory} {
    if constexpr (requires { runtime.InitDirect(device_memory); }) {
        runtime.InitDirect(device_memory);
    }
    // EDEN_NX2_COH_R1: one buffer cache at a time (the records' extents snapshot, R1MayHold)
    [[maybe_unused]] const u32 other_caches =
        Coh::r1_buffer_caches.fetch_add(1, std::memory_order_relaxed);
    ASSERT_MSG(!Coh::r1_on || other_caches == 0, "EDEN_NX2_COH_R1: a second buffer cache alive");
    // Ensure the first slot is used for the null buffer
    void(slot_buffers.insert(runtime, NullBufferParams{}));
    gpu_modified_ranges.Clear();
    inline_buffer_id = NULL_BUFFER_ID;
    if (Nx2Perf::HandoffStats()) {
        // EDEN_NX2_HANDOFF_STATS: every contended wait, by holder (the census's tagged ones too).
        GpuCensus::FenceWaitStats().holder_hook = &Nx2Perf::HandoffLockWait;
    }
    if (GpuCensus::On() || Nx2Perf::HandoffStats()) {
        mutex.EnableWaitStats(&GpuCensus::FenceWaitStats());
    }
    Nx2Perf::InitCacheLockSpin(); // GPU threads' cache-lock spin
    LcMaps::Install(); // EDEN_NX2_LC_MAPS
#ifdef YUZU_LEGACY
    immediately_free = (Settings::values.vram_usage_mode.GetValue() == Settings::VramUsageMode::Aggressive);
#endif
    if (!runtime.CanReportMemoryUsage()) {
        minimum_memory = DEFAULT_EXPECTED_MEMORY;
        critical_memory = DEFAULT_CRITICAL_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
    const s64 min_spacing_expected = device_local_memory - 1_GiB;
    const s64 min_spacing_critical = device_local_memory - 512_MiB;
    const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    minimum_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                 DEFAULT_EXPECTED_MEMORY));
    critical_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                 DEFAULT_CRITICAL_MEMORY));
}

template <class P>
BufferCache<P>::~BufferCache() {
    Coh::r1_buffer_caches.fetch_sub(1, std::memory_order_relaxed);
}

template <class P>
void BufferCache<P>::RunGarbageCollector(bool aggressive_gc) {
    const u64 ticks_to_destroy = aggressive_gc ? 60 : 120;
    int num_iterations = aggressive_gc ? 64 : 32;
    // Their GPU-written data is downloaded first, all with one wait for the GPU: one wait per
    // buffer stalled the GPU thread every frame on title 1 (an 8 GB GPU near its budget, no
    // per-fence downloads keeping the buffers clean), ~2.5% of its time.
    boost::container::small_vector<BufferId, 64> evicted;
    lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, [&](BufferId buffer_id) {
        if (num_iterations == 0) {
            return true;
        }
        if constexpr (!IS_OPENGL) {
            // Queued query values (PendingGpuData) live only in this copy until their fence;
            // its deletion would drop the mark that keeps them from being read past. Skipped
            // without spending the scan budget (a few buffers; the mark clears with the GPU).
            if (slot_buffers[buffer_id].HasPendingTransfer(0, slot_buffers[buffer_id].SizeBytes(),
                                                           Buffer::PendingGpuData)) {
                return false;
            }
        }
        --num_iterations;
        // Below the critical threshold, buffers holding GPU-written data stay: evicting one
        // means downloading it first. The thresholds compare the whole device's use (mostly
        // textures) with fixed headroom, so on an 8 GB GPU the collector ran every frame once a
        // title 1 course was loaded, and the downloads were ~2.7% of the GPU thread.
        const Buffer& buffer = slot_buffers[buffer_id];
        if (!aggressive_gc && !buffer.IsHostOnly() &&
            gpu_modified_ranges.Intersects(buffer.CpuAddr(), buffer.SizeBytes())) {
            return false;
        }
        evicted.push_back(buffer_id);
        return false;
    });
    if constexpr (USE_MEMORY_MAPS) {
        DownloadBuffersMemory(evicted);
    } else {
        for (const BufferId buffer_id : evicted) {
            DownloadBufferMemory(slot_buffers[buffer_id]);
        }
    }
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        for (const BufferId buffer_id : evicted) { // landed by the downloads above
            const Buffer& buffer = slot_buffers[buffer_id];
            if (!buffer.IsHostOnly()) {
                GpuCensus::GapPagesClear(buffer.CpuAddr(), buffer.SizeBytes(), true);
            }
        }
    }
    for (const BufferId buffer_id : evicted) {
        DeleteBuffer(buffer_id);
    }
}

template <class P>
void BufferCache<P>::TickFrame() {
    // Homebrew console apps don't create or bind any channels, so this will be nullptr.
    if (!channel_state) {
        return;
    }
    runtime.TickFrame(slot_buffers);
    R1DrainSyncCounts(); // (under the buffer cache's lock, as the counts)
    ++readback_frame;
    early_submit_requests = 0;
    ro_shadow_frame_bytes = 0;
    ro_shadow_frame_count = 0;
    ro_shadow_frame_cmp_bytes = 0;
    ro_shadow_frame_ranges.clear();
    for (size_t i = 0; i < readback_hot_count;) {
        if (readback_frame - readback_hot[i].frame > READBACK_HOT_FRAMES) {
            readback_hot[i] = readback_hot[--readback_hot_count];
        } else {
            ++i;
        }
    }
    if (static u64 frames{}; ++frames % 600 == 0) {
        u64 total{};
        size_t count{};
        std::vector<std::pair<u64, VAddr>> largest;
        for (const auto [buffer_id, buffer] : slot_buffers) {
            total += buffer->SizeBytes();
            ++count;
            largest.emplace_back(buffer->SizeBytes(), buffer->CpuAddr());
        }
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()),
                          largest.end(), std::greater<>{});
        Common::MemCensus::Set(Common::MemCensus::Gauge::BufferCacheBytes, total);
        Common::MemCensus::Set(Common::MemCensus::Gauge::BufferCacheCount, count);
        LOG_INFO(HW_GPU, "Buffer cache: {} buffers {} MiB; largest {}", count, total >> 20,
                 fmt::join(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()), ", "));
        if (Nx2Alias::StatsEnabled() || Nx2Alias::ShadowEnabled()) {
            LogGuestAliasStats(600);
        }
    }

    // Calculate hits and shots and move hit bits to the right
    const u32 hits = std::reduce(channel_state->uniform_cache_hits.begin(),
                                 channel_state->uniform_cache_hits.end());
    const u32 shots = std::reduce(channel_state->uniform_cache_shots.begin(),
                                  channel_state->uniform_cache_shots.end());
    std::copy_n(channel_state->uniform_cache_hits.begin(),
                channel_state->uniform_cache_hits.size() - 1,
                channel_state->uniform_cache_hits.begin() + 1);
    std::copy_n(channel_state->uniform_cache_shots.begin(),
                channel_state->uniform_cache_shots.size() - 1,
                channel_state->uniform_cache_shots.begin() + 1);
    channel_state->uniform_cache_hits[0] = 0;
    channel_state->uniform_cache_shots[0] = 0;

    const bool skip_preferred = hits * 256 < shots * 251;
    channel_state->uniform_buffer_skip_cache_size = skip_preferred ? DEFAULT_SKIP_CACHE_SIZE : 0;

    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    if (gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
        // Switch 2 titles fill the device with textures (their collector watches the budget);
        // title 1's buffers were ~200 MiB of an 8 GB GPU's ~6.8 GB in use, yet this collector
        // ran aggressively every frame on the device-wide figure, evicting up to 64 buffers (and
        // downloading the GPU-written ones, ~5% of the GPU thread) that were recreated later.
        // Collect when the buffers themselves are large.
        // (The bound is the memory profile's: Common::MemProfile buffer_cache_bound.)
        const u64 bound = Common::MemProfile::Get().buffer_cache_bound;
        if (buffer_bytes >= bound) {
            RunGarbageCollector(buffer_bytes >= 2 * bound);
        }
    } else if (total_used_memory >= minimum_memory) {
        RunGarbageCollector(total_used_memory >= critical_memory);
    }
    ++frame_tick;
    delayed_destruction_ring.Tick();

#ifdef NX2_COH_DIAG
    if constexpr (!IS_OPENGL) {
        std::erase_if(refresh_reads, [&](auto& read) {
            if (!runtime.IsFree(read.tick)) return false;
            const u8* data = read.staging.mapped_span.data();
            CohDir::ResolveDiscard(read.sample, std::vector<u8>(data, data + read.size), {});
            runtime.FreeDeferredStagingBuffer(read.staging);
            return true;
        });
    }
#endif
    for (auto& buffer : async_buffers_death_ring) {
        runtime.FreeDeferredStagingBuffer(buffer);
    }
    async_buffers_death_ring.clear();
}

template <class P>
void BufferCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        virtual_ranges.Unmap(as_id, gpu_addr, size);
    }
}

template <class P>
void BufferCache<P>::Nx2WatchLog(const char* kind, DAddr addr, u64 size) {
    if (!Nx2Watch::Enabled()) return;
    if (const int i = Nx2Watch::FindDa(addr, size); i >= 0) {
        LOG_INFO(HW_GPU, "DT p={} WATCH{} {} daddr={:#x} off={:#x} size={:#x} gpu_mod={}",
                 Core::g_nx2_present_count.load(), i, kind, addr,
                 addr - Nx2Watch::Ranges()[i].daddr, size, IsRegionGpuModified(addr, size));
    }
}

template <class P>
void BufferCache<P>::WriteMemory(DAddr device_addr, u64 size) {
    // EDEN_NX2_COH_R1: a CPU write cuts its pages
    Coh::R1CpuTouch(device_addr, size, Coh::R1FunnelWriteMemory);
    R1ApplyPending();
    // EDEN_NX2_COH: a hand-over funnel. Pages that leave protection below do so for a guest
    // write (plain stores here and at the end; Coh::EdgeOpen reads them).
    ++Coh::t_edge_reason;
    Nx2WatchLog("cpu-write", device_addr, size);
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        // A CPU store (or a transfer's, which landed the GPU bytes first) over whole pages. A
        // partial page keeps its other gap bytes unlanded (counted).
        GpuCensus::GapPagesWrite(device_addr, size, __builtin_return_address(0));
    }
    if (DownloadPagesOn() && !AsyncBufferDownloads()) [[unlikely]] {
        PromotePartialWrite(device_addr, size);
    }
    CacheTrackingDiagnostics::Record(CacheTrackingDiagnostics::Event::BufferCpuMark,
                                      device_addr, size);
    // Sync fast bit 4: clear published page bits (kept with draw prep on) mean no GPU-modified
    // range meets the write: the set's lookup is skipped. EDEN_NX2_SYNC_FAST=verify: both,
    // compared.
    bool gpu_modified;
    if (Tegra::Nx2PublishGpuModified()) {
        const bool pages = Tegra::Nx2IsRangeGpuModified(device_addr, size);
        if (Nx2Perf::sync_fast_verify) [[unlikely]] {
            gpu_modified = IsRegionGpuModified(device_addr, size);
            if (!pages) {
                Nx2Perf::Add(Nx2Perf::Counter::SyncFastCheckPages);
            }
            if (!pages && gpu_modified) {
                Nx2Perf::SyncFastVerifyFail(Nx2Perf::Counter::SyncFastVerifyPages,
                                            "GPU-modified range under clear page bits",
                                            device_addr, size);
            }
        } else {
            gpu_modified = pages && IsRegionGpuModified(device_addr, size);
        }
    } else {
        gpu_modified = IsRegionGpuModified(device_addr, size);
    }
    if (gpu_modified) {
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Unmark(PageCensus::Kind::CpuInvalidate, device_addr, size);
        }
        ClearDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
    }
#ifdef NX2_COH_MEASURE
    CohDir::SignalBufferMark(gpu_modified);
#endif
    memory_tracker.MarkRegionAsCpuModified(device_addr, size);
    ForgetReadTraps(device_addr, size);
    --Coh::t_edge_reason;
}

template <class P>
void BufferCache<P>::PromotePartialWrite(DAddr device_addr, u64 size) {
    // A write over part of a page marks the whole page CPU-modified: untracked (reads no longer
    // fault, downloads skip it) until the next sync uploads it, while its other GPU-written
    // bytes stay unlanded. Under the page rule a gap page's may never have landed: the page is
    // noted as CPU-read, so from its next GPU write on it lands at fences as with the old rule
    // (this write's bytes still land only when something flushes the page after its sync).
    if (size == 0) {
        return;
    }
    const DAddr end = device_addr + size;
    const auto promote = [&](DAddr page) {
        const DAddr page_end = page + Core::DEVICE_PAGESIZE;
        const DAddr before = (std::max)(page, (std::min)(device_addr, page_end));
        const DAddr after = (std::min)(page_end, (std::max)(end, page));
        const bool other_gpu =
            (before > page && gpu_modified_ranges.Intersects(page, before - page)) ||
            (after < page_end && gpu_modified_ranges.Intersects(after, page_end - after));
        if (!other_gpu || memory_tracker.IsRegionAllPreflushable(page, Core::DEVICE_PAGESIZE)) {
            return;
        }
        u64 covered = 0;
        cpu_read_ranges.ForEachInRange(page, Core::DEVICE_PAGESIZE,
                                       [&](DAddr start, DAddr stop) { covered += stop - start; });
        if (covered >= Core::DEVICE_PAGESIZE) {
            return;
        }
        NoteCpuRead(page, Core::DEVICE_PAGESIZE);
        if (GpuCensus::gap_probe_on) [[unlikely]] {
            // The gap bit stays until its bytes land (or the next mark queues the page).
            GpuCensus::Add(GpuCensus::Key::DlpPromotedPages, 1);
        }
    };
    const DAddr first = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
    const DAddr last = Common::AlignDown(end - 1, Core::DEVICE_PAGESIZE);
    if (device_addr != first || (first == last && end != first + Core::DEVICE_PAGESIZE)) {
        promote(first);
    }
    if (last != first && end != last + Core::DEVICE_PAGESIZE) {
        promote(last);
    }
}

#ifndef NX2_COH_LEGACY_BATCH
// Buffer aliases share the device page's CPU-dirty tracker. TrackerBit can
// request physical work; its absence alone never proves a no-op. The classifier
// still checks the other flags and covers a racing clear with its post-scan
// fence and locked recheck.
// The directory has separate exact byte consumers; deliver them in place, never
// via the sorted physical survivors. No pointer to a buffer escapes this call.
template <class P>
[[gnu::always_inline]] inline u8 BufferCache<P>::ReceiveBatchStore(
    std::span<const std::pair<DAddr, size_t>> ranges, size_t ordinal, u64 seq, u8 flags) const noexcept {
    [[maybe_unused]] const auto [addr, size] = ranges[ordinal];
    if (flags & InvalSkip::CohBit) [[unlikely]] {
        CohDir::ProdStores(ranges.subspan(ordinal, 1), true, seq);
    } else {
#ifdef NX2_COH_DIAG
        CohDir::VerifySkipped(addr, size);
#endif
#ifdef NX2_COH_MEASURE
        CohDir::SignalSkipped(addr, size);
#endif
    }
    return flags & ~InvalSkip::CohBit;
}
#endif

template <class P>
u8 BufferCache<P>::InvalSkipBlocked(DAddr device_addr, u64 size) {
    if (!memory_tracker.IsRegionCpuModifiedUntrackedNoCreate(device_addr, size)) {
        return 1;
    }
    // The memo's pages (ForgetReadTraps subtracts whole pages): no tree lookup per range.
    return inval_trap_pages.AnyIn(device_addr, size) ? 2 : 0;
}

template <class P>
const char* BufferCache<P>::InvalSkipCheckedWrite(DAddr device_addr, u64 size) {
    const char* what = nullptr;
    if (IsRegionGpuModified(device_addr, size)) {
        what = "GPU-modified buffer data";
    } else if (ReadTrapMemoUsed() &&
               read_trapped_ranges.Intersects(
                   Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE),
                   Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE) -
                       Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE))) {
        what = "armed read trap";
    }
    static thread_local std::vector<u8> before;
    static thread_local std::vector<u8> after;
    memory_tracker.CpuStateSnapshot(device_addr, size, before);
    const u64 notifications = InvalSkip::t_tracker_notifications;
    WriteMemory(device_addr, size);
    memory_tracker.CpuStateSnapshot(device_addr, size, after);
    if (what == nullptr && before != after) {
        what = "tracker page bits changed";
    }
    if (what == nullptr && notifications != InvalSkip::t_tracker_notifications) {
        what = "tracker notified";
    }
    return what;
}

template <class P>
void BufferCache<P>::CachedWriteMemory(DAddr device_addr, u64 size) {
    Nx2WatchLog("cached-write", device_addr, size);
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::CachedWrite};
    const bool is_dirty = IsRegionRegistered(device_addr, size);
    if (!is_dirty) {
        return;
    }
    DAddr aligned_start = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    DAddr aligned_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        WriteMemory(device_addr, size);
        return;
    }

    tmp_buffer.resize_destructive(size);
    device_memory.ReadBlockUnsafe(device_addr, tmp_buffer.data(), size);

    CacheTrackingDiagnostics::Record(CacheTrackingDiagnostics::Event::BufferInlineRetain,
                                      device_addr, size, aligned_start, aligned_end - aligned_start);
    CachedWriteInline(device_addr, size); // (EDEN_NX2_EXACT_STORES: a call in place of the inline)
}

template <class P>
void BufferCache<P>::CachedWriteInline(DAddr device_addr, u64 size) {
    if (Coh::exact_mode == Coh::ExactMode::Off) {
        InlineMemoryImplementation(device_addr, size, tmp_buffer);
        return;
    }
    CachedWriteExact(device_addr, size); // (reads guest memory under the page's store lock)
}

template <class P>
void BufferCache<P>::LandExact(DAddr page, DAddr begin, DAddr stop, const u8* data,
                               DAddr device_addr, u64 mask, const CohDir::Ticket& ticket) noexcept {
    // In the page's collected chunks (`mask`) with an entry, the download's bytes outside the
    // pending fragment go to guest memory (LandBytes; with nothing pending, all of them): bytes a
    // gather applied were taken out of every outstanding download by its inline (ClearDownload),
    // so they are not among them. The main loop skips these chunks, as before. No entry:
    // unknown, the chunk keeps the CPU's bytes as before.
    if (Coh::exact_mode == Coh::ExactMode::Off || mask == 0) {
        return;
    }
    std::array<u64, 64> frags;
    const u64 present = Coh::ExactPeekPage(page, frags.data(), mask);
    if ((present & mask) == 0) {
        return;
    }
    const bool verify = Coh::exact_mode == Coh::ExactMode::Verify;
    u64 chunks = 0;
    u64 saved = 0;
    u64 checked = 0;
    u64 fails = 0;
    for (u64 bits = mask & present; bits != 0; bits &= bits - 1) {
        const u64 index = static_cast<u64>(std::countr_zero(bits));
        const DAddr chunk = page + index * 64;
        if (chunk + 64 <= begin || stop <= chunk) {
            continue;
        }
        // The bytes of this landing in the chunk, minus the CPU's fragment
        const DAddr lo = (std::max)(chunk, begin);
        const DAddr hi = (std::min)(chunk + 64, stop);
        const u64 range = hi - lo >= 64 ? ~u64{0} : ((u64{1} << (hi - lo)) - 1) << (lo - chunk);
        const u64 write = Coh::LandBytes(true, frags[index], range);
        if (write == 0) {
            continue;
        }
        ++chunks;
        u8* const guest = device_memory.template GetPointer<u8>(chunk);
        std::array<u8, 64> before{};
        if (verify && guest != nullptr) {
            std::memcpy(before.data(), guest, 64);
            Coh::ForEachByteRun(write, [&](u32 first, u32 count) {
                for (u32 i = first; i < first + count; ++i) {
                    saved += before[i] != data[chunk + i - device_addr] ? 1 : 0;
                }
            });
        }
        Coh::ForEachByteRun(write, [&](u32 first, u32 count) {
            CohDir::LandGuest(ticket, chunk + first, chunk + first + count, true);
            CohDir::ProdBufferLanding(chunk + first, count);
            CohCensus::NoteLanding(chunk + first, count); // EDEN_NX2_COH_CENSUS
            device_memory.WriteBlockUnsafe(chunk + first, data + (chunk + first - device_addr),
                                           count);
        });
        if (verify && guest != nullptr) {
            // Result: the landed bytes hold the download, the fragment's kept guest memory's
            for (u32 i = 0; i < 64; ++i) {
                const bool written = ((write >> i) & 1) != 0;
                const bool kept = ((frags[index] >> i) & 1) != 0;
                if (!written && !kept) {
                    continue;
                }
                ++checked;
                const u8 want = written ? data[chunk + i - device_addr] : before[i];
                fails += guest[i] != want ? 1 : 0;
            }
        }
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohExactLandChunks, chunks);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSavedLand, saved);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactCheckedLand, checked);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactFailLand, fails);
    Coh::ExactCount(0, 0, 0, fails);
}

template <class P>
u64 BufferCache<P>::TransferExact(DAddr device_addr, u64 pending, u64* differ) noexcept {
    // A pending chunk with an entry keeps only its pending fragment's bytes (none when nothing is
    // pending: its stores were applied to the buffer copy, which the transfer just compared, so
    // every differing byte is the GPU's); the GPU's other differing bytes are copied back. No
    // entry: unknown, the whole chunk keeps the CPU's bytes as before.
    const bool verify = Coh::exact_mode == Coh::ExactMode::Verify;
    if (Coh::exact_mode == Coh::ExactMode::Off || (pending == 0 && !verify)) {
        return pending;
    }
    std::array<u64, 64> frags;
    const u64 present =
        Coh::ExactPeekPage(Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE), frags.data(),
                           pending << ((device_addr & (Core::DEVICE_PAGESIZE - 1)) / 64));
    const u64 first = (device_addr & (Core::DEVICE_PAGESIZE - 1)) / 64;
    if (verify) {
        // verify: what the transfer was given, and guest memory before its copy-back
        // (TransferExactCheck derives the expected bytes from these alone)
        XferVerify& v = xfer_verify;
        v.valid = first == 0;
        std::memcpy(v.differ.data(), differ, sizeof(v.differ));
        v.pending = pending;
        v.present = present;
        v.frags = frags;
        if (const u8* const guest = device_memory.template GetPointer<u8>(device_addr)) {
            std::memcpy(v.guest.data(), guest, v.guest.size());
        } else {
            v.valid = false;
        }
    }
    u64 chunks = 0;
    u64 saved = 0;
    for (u64 bits = pending; bits != 0; bits &= bits - 1) {
        const u64 chunk = static_cast<u64>(std::countr_zero(bits));
        if (first + chunk >= 64 || ((present >> (first + chunk)) & 1) == 0) {
            continue;
        }
        saved += static_cast<u64>(std::popcount(differ[chunk] & ~frags[first + chunk]));
        differ[chunk] &= ~frags[first + chunk];
        pending &= ~(u64{1} << chunk);
        ++chunks;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohExactXferChunks, chunks);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSavedXfer, verify ? saved : 0);
    return pending;
}

template <class P>
void BufferCache<P>::TransferExactCheck(const u64* differ, const u8* gpu_bytes, const u8* guest,
                                        const u8* predicted) noexcept {
    // verify: after the copy-back, from what the transfer was given alone (TransferExact's
    // snapshot): each byte the GPU owed (differing, not in a pending fragment, not in an unknown
    // pending chunk) holds the GPU's value, every other byte guest memory's value from before.
    // The transfer's own owed set must match. A predicting transfer writes no guest memory.
    XferVerify& v = xfer_verify;
    if (Coh::exact_mode != Coh::ExactMode::Verify || guest == nullptr || predicted != nullptr ||
        !std::exchange(v.valid, false)) {
        return;
    }
    u64 checked = 0;
    u64 fails = 0;
    for (u64 chunk = 0; chunk < 64; ++chunk) {
        u64 owed = v.differ[chunk];
        if (((v.pending >> chunk) & 1) != 0) {
            owed = ((v.present >> chunk) & 1) != 0 ? owed & ~v.frags[chunk] : 0;
        }
        fails += static_cast<u64>(std::popcount(owed ^ differ[chunk]));
        for (u64 b = 0; b < 64; ++b) {
            const u64 at = chunk * 64 + b;
            const u8 want = ((owed >> b) & 1) != 0 ? gpu_bytes[at] : v.guest[at];
            ++checked;
            fails += guest[at] != want ? 1 : 0;
        }
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohExactCheckedXfer, checked);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactFailXfer, fails);
    Coh::ExactCount(0, 0, 0, fails);
}

template <class P>
std::unique_lock<std::mutex> BufferCache<P>::LockGuestPage(DAddr page) noexcept {
    // The page's store lock, with WriteBackDownload's protocol: a store's section holds it only
    // for its store, collects and section end; an ownership transfer holding it only try-locks
    // the caches and gives up at once while this thread waits (CachedWriteLockWaiters). With
    // the debug ownership check (EDEN_NX2_HV_OWNERSHIP_CHECK=1), which holds it while it waits
    // for this thread, a bounded wait, then nothing is taken (counted, coh_exact_lock_busy).
    static const bool ownership_check = [] {
        const char* value = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
        return value != nullptr && value[0] == '1';
    }();
    std::unique_lock<std::mutex> page_lock;
    u8* const host = device_memory.template GetPointer<u8>(page);
    if (host == nullptr) {
        return page_lock;
    }
    std::mutex& lock = Core::Memory::CachedWriteLock(host);
    page_lock = std::unique_lock{lock, std::try_to_lock};
    if (page_lock.owns_lock()) {
        return page_lock;
    }
    const auto start = std::chrono::steady_clock::now();
    if (!ownership_check) {
        std::atomic<u32>& waiters = Core::Memory::CachedWriteLockWaiters();
        waiters.fetch_add(1, std::memory_order_relaxed);
        page_lock.lock();
        waiters.fetch_sub(1, std::memory_order_relaxed);
    } else {
        for (int attempt = 0; !page_lock.owns_lock() && attempt < 1000; ++attempt) {
            std::this_thread::yield();
            page_lock.try_lock();
        }
        if (!page_lock.owns_lock()) {
            Nx2Perf::Add(Nx2Perf::Counter::CohExactLockBusy);
            return page_lock;
        }
    }
    const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count());
    using C = Nx2Perf::Counter;
    Nx2Perf::Add(C::CohExactLockWaits);
    Nx2Perf::Add(C::CohExactLockNs, ns);
    Nx2Perf::Add(ns < 10'000      ? C::CohExactLockLt10us
                 : ns < 100'000   ? C::CohExactLockLt100us
                 : ns < 1'000'000 ? C::CohExactLockLt1ms
                                  : C::CohExactLockGe1ms);
    return page_lock;
}

template <class P>
void BufferCache<P>::CachedWriteConsumeRest(DAddr device_addr, u64 size) noexcept {
    // RasterizerVulkan::OnCachedWrite, after the caches: when CachedWriteMemory applied the range
    // without the exact inline (the cache holds no copy, or no GPU bytes: it was marked
    // CPU-modified), the gathering collector's entries there are applied. Under the page's store
    // lock, so a store collected before this gather has its entry in.
    if (Coh::exact_mode == Coh::ExactMode::Off || std::exchange(Coh::t_gather_inlined, false)) {
        return;
    }
    const auto page_lock = LockGuestPage(Common::AlignDown(device_addr, DEVICE_PAGESIZE));
    if (Coh::exact_entries.load(std::memory_order_acquire) == 0) {
        return; // (read under the page lock: every insert of this page is seen)
    }
    std::array<u64, 64> masks;
    if ((device_addr + size - Common::AlignDown(device_addr, 64) + 63) / 64 <= masks.size()) {
        (void)Coh::ExactTake(device_addr, size, masks.data());
    }
}

// Split only where a gather switches between cache repair and actual store bytes. The
// common all-stored run needs one check per chunk, not another per-byte walk.
template <class P>
void BufferCache<P>::InlineGather(DAddr at, DAddr end, DAddr base, const u64* stored) {
    const DAddr first_chunk = Common::AlignDown(base, 64);
    while (at < end) {
        const bool cancel = (stored[(at - first_chunk) >> 6] >> (at & 63)) & 1;
        DAddr stop = at;
        while (stop < end) {
            const u64 bits = stored[(stop - first_chunk) >> 6];
            const u64 different = (cancel ? ~bits : bits) >> (stop & 63);
            if (different) {
                stop = (std::min)(end, stop + std::countr_zero(different));
                break;
            }
            stop = (std::min)(end, (stop | 63) + 1);
        }
        InlineMemoryImplementation(at, stop - at,
            std::span<const u8>{tmp_buffer.data() + (at - base), stop - at}, cancel);
        at = stop;
    }
}

template <class P>
void BufferCache<P>::CachedWriteExact(DAddr device_addr, u64 size) {
    // EDEN_NX2_EXACT_STORES: inline only the bytes the collected stores wrote; the others keep
    // the buffer copy's GPU bytes. The gather's ranges are runs of whole chunks inside one 2 KiB
    // collect page. A store collects before its section's end records its fragment, so the
    // page's store lock (held by the section) is taken first: every store collected before the
    // gather then has its entry, and its bytes are read under the lock. A chunk every collector
    // that holds it gathers: the first takes the pending bytes, the others find nothing pending
    // and inline nothing. A chunk with no entry (an entry the table
    // had to drop) is inlined whole, as before.
    const DAddr base = Common::AlignDown(device_addr, 64);
    const u64 chunks = (device_addr + size - base + 63) / 64;
    std::array<u64, 64> masks;
    if (chunks > masks.size()) {
        InlineMemoryImplementation(device_addr, size, tmp_buffer); // (read by CachedWriteMemory)
        return;
    }
    u64 present = 0;
    std::array<u64, 64> stored{};
    tmp_buffer.resize_destructive(size);
    {
        const auto page_lock = LockGuestPage(Common::AlignDown(device_addr, DEVICE_PAGESIZE));
        present = Coh::ExactTake(device_addr, size, masks.data(), stored.data());
        device_memory.ReadBlockUnsafe(device_addr, tmp_buffer.data(), size); // (final under it)
    }
    Coh::t_gather_inlined = true; // (OnCachedWrite: nothing left to consume)
    const bool verify = Coh::exact_mode == Coh::ExactMode::Verify;
    std::array<std::array<u8, 64>, 64> gpu_before;
    u64 checkable = 0;
    u64 fallback = 0;
    u64 markers = 0;
    u64 spared = 0;
    u64 saved = 0;
    for (u64 i = 0; i < chunks; ++i) {
        if (((present >> i) & 1) == 0) {
            stored[i] = masks[i] = ~u64{0}; // no fragment known: the whole chunk, as before
            ++fallback;
            continue;
        }
        if (masks[i] == 0) {
            ++markers; // nothing pending: failed stores, or bytes a gather took already
            continue;
        }
        spared += 64 - static_cast<u64>(std::popcount(masks[i]));
        if (verify) {
            // The GPU bytes kept: where the buffer copy (its host-coherent mapping, when no GPU
            // work uses it) differs from guest memory's snapshot taken under the lock, outside
            // the fragment, on a GPU-modified chunk
            const DAddr chunk = base + i * 64;
            if (!IsRegionGpuModified(chunk, 64)) {
                continue;
            }
            const BufferId buffer_id = FindBuffer(chunk, 64, false);
            Buffer& buffer = slot_buffers[buffer_id];
            std::span<const u8> mapped;
            if constexpr (requires { buffer.HostReadbackMemory(); }) {
                mapped = buffer.HostReadbackMemory();
            }
            const u64 offset = buffer.Offset(chunk);
            bool pending_transfer = false;
            if constexpr (requires { buffer.HasPendingTransfer(offset, u64{64}); }) {
                pending_transfer = buffer.HasPendingTransfer(offset, 64);
            }
            if (mapped.size() >= offset + 64 && !buffer.IsRangeBusy(offset, 64) &&
                !pending_transfer) {
                Coh::ForEachByteRun(~masks[i], [&](u32 first, u32 count) {
                    for (u32 b = first; b < first + count; ++b) {
                        const DAddr at = chunk + b;
                        if (at >= device_addr && at < device_addr + size) {
                            saved += mapped[offset + b] != tmp_buffer[at - device_addr] ? 1 : 0;
                        }
                    }
                });
                std::memcpy(gpu_before[i].data(), mapped.data() + offset, 64);
                checkable |= u64{1} << i;
            }
        }
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohExactChunks, chunks - fallback - markers);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactAgain, markers);
    // Runs of bytes to inline, within [device_addr, device_addr + size)
    const DAddr end = device_addr + size;
    const auto wanted = [&](DAddr a) {
        return ((masks[(a - base) >> 6] >> ((a - base) & 63)) & 1) != 0;
    };
    for (DAddr at = device_addr; at < end;) {
        while (at < end && !wanted(at)) {
            ++at;
        }
        DAddr run = at;
        while (run < end && wanted(run)) {
            ++run;
        }
        if (run > at) {
            InlineGather(at, run, device_addr, stored.data());
        }
        at = run;
    }
    u64 checked = 0;
    u64 fails = 0;
    for (u64 bits = checkable; bits != 0; bits &= bits - 1) {
        // Result (verify): where the inline went straight into the mapping (no GPU copy in
        // flight now), the fragment holds guest memory's snapshot and the rest kept its GPU bytes
        const u64 i = static_cast<u64>(std::countr_zero(bits));
        const DAddr chunk = base + i * 64;
        Buffer& buffer = slot_buffers[FindBuffer(chunk, 64, false)];
        std::span<const u8> mapped;
        if constexpr (requires { buffer.HostReadbackMemory(); }) {
            mapped = buffer.HostReadbackMemory();
        }
        const u64 offset = buffer.Offset(chunk);
        if (mapped.size() < offset + 64 || buffer.IsRangeBusy(offset, 64)) {
            continue; // (inlined by a GPU copy: not readable here)
        }
        // An inline by a staging copy (DirectWritePointer refused: it marks a pending
        // transfer, which the chunk had none of before) lands later: then only the bytes outside
        // the fragment are checkable now, each must have kept its GPU value.
        bool staged = false;
        if constexpr (requires { buffer.HasPendingTransfer(offset, u64{64}); }) {
            staged = buffer.HasPendingTransfer(offset, 64);
        }
        const u64 check = staged ? ~masks[i] : ~u64{0};
        for (u32 b = 0; b < 64; ++b) {
            const DAddr at = chunk + b;
            if (at < device_addr || at >= device_addr + size || ((check >> b) & 1) == 0) {
                continue;
            }
            ++checked;
            const bool in_fragment = ((masks[i] >> b) & 1) != 0;
            const u8 want = in_fragment ? tmp_buffer[at - device_addr] : gpu_before[i][b];
            if (mapped[offset + b] != want) {
                ++fails;
                if (static int logged = 0; logged < 24) {
                    ++logged;
                    LOG_WARNING(HW_GPU,
                                "exact gather check: {:#x} byte {} {} want {:#x} got {:#x} (guest "
                                "{:#x}, gpu before {:#x}) mask {:#x}",
                                chunk, b, in_fragment ? "fragment" : "gpu", want,
                                mapped[offset + b], tmp_buffer[at - device_addr],
                                gpu_before[i][b], masks[i]);
                }
            }
        }
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohExactCheckedGather, checked);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactFailGather, fails);
    Coh::ExactCount(fallback, verify ? spared : 0, saved, fails);
}

template <class P>
bool BufferCache<P>::OnCPUWrite(DAddr device_addr, u64 size) {
    R1ApplyPending(); // EDEN_NX2_COH_R1: pages its announce cut
    const bool is_dirty = IsRegionRegistered(device_addr, size);
    if (!is_dirty) {
        return false;
    }
    if (memory_tracker.IsRegionGpuModified(device_addr, size)) {
        return true;
    }
    WriteMemory(device_addr, size);
    return false;
}

template <class P>
void BufferCache<P>::NoteGpuMark(DAddr device_addr, u64 size) {
    // Notes CurrentTick() for work that may be recorded only later (bound now, drawn after). A
    // submit in between is caught by the scheduler's record window around binding and
    // recording; tick checks then lift the noted tick to the one the work was recorded in
    // (Scheduler::RecordedTick, through BufferCacheRuntime::IsFree and Wait).
    if constexpr (!IS_OPENGL) {
        const u64 tick = runtime.CurrentTick();
        const DAddr end = device_addr + size;
        if (readback_hot_count != 0 && early_submit_requests < EARLY_SUBMITS_PER_FRAME) {
            for (size_t i = 0; i < readback_hot_count; ++i) {
                if (readback_hot[i].begin < end && device_addr < readback_hot[i].end) {
                    Nx2Perf::Add(Nx2Perf::Counter::EarlySubmitHits);
                    ++early_submit_requests;
                    runtime.RequestEarlySubmit();
                    break;
                }
            }
        }
        if (gpu_marks.size() >= 32) {
            // The GPU runs about a frame behind, so this runs for most marks: one completion
            // state for all of them.
            const auto state = runtime.LoadFreeRecorded();
            std::erase_if(gpu_marks,
                          [&](const GpuMark& mark) { return runtime.IsFree(state, mark.tick); });
        }
        for (GpuMark& mark : gpu_marks) {
            if (mark.begin == device_addr && mark.end == end) {
                mark.tick = tick;
                return;
            }
        }
        if (gpu_marks.size() >= 256) {
            // Keep it bounded: one mark over all of them, as late as the latest.
            GpuMark hull{device_addr, end, tick};
            for (const GpuMark& mark : gpu_marks) {
                hull.begin = (std::min)(hull.begin, mark.begin);
                hull.end = (std::max)(hull.end, mark.end);
                hull.tick = (std::max)(hull.tick, mark.tick);
            }
            gpu_marks.assign(1, hull);
            return;
        }
        gpu_marks.push_back({device_addr, end, tick});
    }
}

template <class P>
bool BufferCache<P>::TransferGpuOwnership(DAddr device_addr, u64 size,
                                          const std::function<bool(u64&)>& cpu_chunks,
                                          u8* predicted, const std::function<void()>& commit) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        Nx2Perf::CountCohSite<Nx2Perf::CohSite::Transfer>();
        u8* const guest = device_memory.template GetPointer<u8>(device_addr);
        if (guest == nullptr || size > 64 * 64 || !IsRegionRegistered(device_addr, size)) {
            Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Unregistered;
            return false; // not a page this cache holds
        }
        if (predicted != nullptr) {
            std::memcpy(predicted, guest, size);
        }
        if (IsRegionGpuModified(device_addr, size)) {
            Nx2Perf::CountCohSite<Nx2Perf::CohSite::Dirty>();
            const DAddr end = device_addr + size;
            for (const GpuMark& mark : gpu_marks) {
                if (mark.begin < end && device_addr < mark.end && !runtime.IsFree(mark.tick)) {
                    Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Mark;
                    return false;
                }
            }
            // No GPU work recorded or in flight may touch the page (as for DirectWritePointer):
            // only then are the mapped bytes final.
            bool usable = true;
            ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
                const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
                const DAddr finish = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
                if (!usable || begin >= finish) {
                    return;
                }
                if constexpr (requires { buffer.IsRegionUsed(0, 0); }) {
                    if (runtime.IsFree(buffer.LastUsageTick())) {
                        buffer.ResetUsageTracking();
                    }
                    // Only uses of the page's own range that may not have run yet: a busy
                    // pool's other ranges don't hold it.
                    const u64 offset = begin - buffer.CpuAddr();
                    const u64 use_tick = buffer.RangeUseTick(offset, finish - begin, true);
                    if (use_tick != 0 && !runtime.IsFree(use_tick)) {
                        usable = false;
                        Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Used;
                        Nx2Perf::t_xfer_used_big = buffer.SizeBytes() >= (u64{16} << 20);
                        Nx2Perf::t_xfer_used_range_free = false;
                    } else if (buffer.HasPendingTransfer(offset, finish - begin)) {
                        usable = false;
                        Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Pending;
                    }
                }
            });
            if (!usable) {
                return false;
            }
            // The GPU bytes that differ from guest memory, and the guest bytes compared.
            std::array<u8, 64 * 64> gpu_bytes;
            std::array<u8, 64 * 64> seen_bytes;
            std::array<u64, 64> differ{};
            const auto compare = [&] {
                differ.fill(0);
                gpu_modified_ranges.ForEachInRange(device_addr, size, [&](DAddr start, DAddr stop) {
                    ForEachBufferInRange(start, stop - start, [&](BufferId, Buffer& buffer) {
                        const DAddr begin = (std::max)(start, buffer.CpuAddr());
                        const DAddr finish =
                            (std::min)(stop, buffer.CpuAddr() + buffer.SizeBytes());
                        if (!usable || begin >= finish) {
                            return;
                        }
                        const u64 offset = begin - buffer.CpuAddr();
                        if constexpr (requires { buffer.HasPendingTransfer(offset, size); }) {
                            if (buffer.HasPendingTransfer(offset, finish - begin)) {
                                usable = false;
                                Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Pending;
                                return;
                            }
                        }
                        std::span<const u8> mapped;
                        if constexpr (requires { buffer.HostReadbackMemory(); }) {
                            mapped = buffer.HostReadbackMemory();
                        }
                        if (mapped.size() < offset + (finish - begin)) {
                            usable = false;
                            Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Compare;
                            return;
                        }
                        for (u64 i = 0; i < finish - begin; ++i) {
                            const u64 at = begin - device_addr + i;
                            const u8 value = mapped[offset + i];
                            if (const u8 seen = guest[at]; seen != value) {
                                gpu_bytes[at] = value;
                                seen_bytes[at] = seen;
                                differ[at >> 6] |= u64{1} << (at & 63);
                            }
                        }
                    });
                });
                return usable && std::ranges::any_of(differ, [](u64 bits) { return bits != 0; });
            };
            if (compare()) {
                Nx2Perf::CountCohSite<Nx2Perf::CohSite::Changed>();
                // GPU bytes to copy back: no writer that bypasses the page lock may run, and none
                // may have written with the caches not told yet. Compare again once they are out.
                struct Exclusion {
                    bool held = Core::Memory::TryExcludeBackingWrites();
                    void Release() {
                        if (std::exchange(held, false)) {
                            Core::Memory::EndBackingWriteExclusion();
                        }
                    }
                    ~Exclusion() {
                        Release();
                    }
                } exclusion;
                u64 pending = 0;
                if (!exclusion.held ||
                    Core::Memory::DeferredBackingWrites().load(std::memory_order_acquire) != 0 ||
                    !cpu_chunks(pending)) {
                    Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Exclusion;
                    return false;
                }
                if (predicted != nullptr) {
                    std::memcpy(predicted, guest, size);
                }
                compare();
                if (!usable) {
                    return false;
                }
                if (predicted == nullptr) {
                    commit();
                }
                // No scratch writes in default mode; only changed words are inspected.
                static thread_local std::array<u64, 512> changed;
                pending = TransferExact(device_addr, pending, differ.data()); // EXACT_STORES
                for (u64 chunk = 0; chunk < differ.size(); ++chunk) {
                    if (((pending >> chunk) & 1) != 0) {
                        differ[chunk] = 0; // CPU writes not applied yet keep the CPU's bytes
                    }
                }
                if (CohDir::settle) {
                    if (!CohDir::TransferLive(device_addr, size, differ.data(), seen_bytes.data(),
                                              gpu_bytes.data(), guest, predicted)) {
                        Nx2Perf::t_xfer_refusal = Nx2Perf::XferRefusal::Compare;
                        return false;
                    }
                } else if (predicted != nullptr) {
                    for (u64 chunk = 0; chunk < differ.size(); ++chunk) {
                        for (u64 bits = differ[chunk]; bits != 0; bits &= bits - 1) {
                            const u64 at = chunk * 64 + static_cast<u64>(std::countr_zero(bits));
                            predicted[at] = gpu_bytes[at];
                        }
                    }
                } else {
                    // Word by word, each byte only over the value it was compared with: a store
                    // that still got in (a stale TLB entry) wins.
                    for (u64 word = 0; word < size / 8; ++word) {
                        const u64 bytes = (differ[word / 8] >> ((word % 8) * 8)) & 0xFF;
                        if (bytes == 0) {
                            continue;
                        }
                        auto* const target = reinterpret_cast<u64*>(guest + word * 8);
                        u64 current = __atomic_load_n(target, __ATOMIC_RELAXED);
                        u64 desired;
                        do {
                            desired = current;
                            for (u64 byte = 0; byte < 8; ++byte) {
                                const u64 at = word * 8 + byte;
                                const u64 shift = byte * 8;
                                if (((bytes >> byte) & 1) != 0 &&
                                    static_cast<u8>(current >> shift) == seen_bytes[at]) {
                                    desired = (desired & ~(u64{0xFF} << shift)) |
                                              (u64{gpu_bytes[at]} << shift);
                                }
                            }
                            if (CohDir::on) [[unlikely]] {
                                changed[word] = current ^ desired;
                            }
                        } while (desired != current &&
                                 !__atomic_compare_exchange_n(target, &current, desired, true,
                                                              __ATOMIC_RELAXED, __ATOMIC_RELAXED));
                    }
                }
                CohDir::LandTransfer(device_addr, size, differ.data(), changed.data(), predicted);
                CohDir::NoteTransfer(device_addr, size, predicted);
                TransferExactCheck(differ.data(), gpu_bytes.data(), guest,
                                   predicted); // EDEN_NX2_EXACT_STORES verify
                exclusion.Release(); // copied: the rest needs no exclusion
            } else if (!usable) {
                return false;
            } else if (predicted == nullptr) {
                commit();
            }
            if (predicted == nullptr) {
                memory_tracker.UnmarkRegionAsGpuModified(device_addr, size);
            }
        } else if (predicted == nullptr) {
            commit();
        }
        if (predicted == nullptr) {
            WriteMemory(device_addr, size);
        }
        Nx2Perf::CountCohSite<Nx2Perf::CohSite::Accepted>();
        return true;
    }
}

template <class P>
std::string BufferCache<P>::DescribeGpuOwnership(DAddr device_addr, u64 size) {
    std::string text;
    if constexpr (!IS_OPENGL) {
        if (!IsRegionGpuModified(device_addr, size)) {
            return text;
        }
        const DAddr end = device_addr + size;
        text += fmt::format("tick {}", runtime.CurrentTick());
        gpu_modified_ranges.ForEachInRange(device_addr, size, [&](DAddr start, DAddr stop) {
            text += fmt::format(" gpu[{:#x},{:#x})", start, stop);
        });
        for (const GpuMark& mark : gpu_marks) {
            if (mark.begin < end && device_addr < mark.end) {
                text += fmt::format(" mark[{:#x},{:#x})@{}{}", mark.begin, mark.end, mark.tick,
                                    runtime.IsFree(mark.tick) ? "" : "!");
            }
        }
        ForEachBufferInRange(device_addr, size, [&](BufferId id, Buffer& buffer) {
            const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
            const DAddr finish = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
            const u64 offset = begin - buffer.CpuAddr();
            text += fmt::format(" buf{}[{:#x}+{:#x}] write@{}{} use@{}{} used={} pending={} "
                                "mapped={}",
                                id.index, buffer.CpuAddr(), buffer.SizeBytes(),
                                buffer.getWriteTick(),
                                runtime.IsFree(buffer.getWriteTick()) ? "" : "!",
                                buffer.LastUsageTick(),
                                runtime.IsFree(buffer.LastUsageTick()) ? "" : "!",
                                begin < finish && buffer.IsRegionUsed(offset, finish - begin) ? 1 : 0,
                                begin < finish && buffer.HasPendingTransfer(offset, finish - begin) ? 1 : 0,
                                buffer.HostReadbackMemory().empty() ? 0 : 1);
        });
    }
    return text;
}

template <class P>
void BufferCache<P>::NoteReadbackRange(DAddr begin, DAddr end, bool waited) {
    bool found = false;
    for (size_t i = 0; i < readback_hot_count; ++i) {
        ReadbackHotRange& hot = readback_hot[i];
        if (hot.begin < end && begin < hot.end) {
            hot.frame = readback_frame;
            if (waited) {
                hot.begin = (std::min)(hot.begin, begin);
                hot.end = (std::max)(hot.end, end);
            }
            found = true;
        }
    }
    if (found || !waited) {
        return;
    }
    size_t slot = readback_hot_count;
    if (slot == READBACK_HOT_RANGES) {
        slot = 0; // the one read back longest ago
        for (size_t i = 1; i < readback_hot_count; ++i) {
            if (readback_hot[i].frame < readback_hot[slot].frame) {
                slot = i;
            }
        }
    } else {
        ++readback_hot_count;
    }
    readback_hot[slot] = {.begin = begin, .end = end, .frame = readback_frame};
}

template <class P>
u64 BufferCache<P>::ReadbackTick(Buffer& buffer, DAddr device_addr, u64 size) {
    u64 tick = 0;
    if constexpr (!IS_OPENGL) {
        const DAddr end = device_addr + size;
        for (const GpuMark& mark : gpu_marks) {
            if (mark.begin < end && device_addr < mark.end) {
                tick = (std::max)(tick, mark.tick);
            }
        }
        // As TransferGpuOwnership: a use may write the range without a mark of its own (the
        // copies into a buffer that replaces overlapping ones), and so may a pending transfer.
        const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
        const DAddr finish = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
        if constexpr (requires { buffer.PendingTransferTick(0, 0); }) {
            if (begin < finish) {
                if (runtime.IsFree(buffer.LastUsageTick())) {
                    buffer.ResetUsageTracking();
                }
                const u64 offset = begin - buffer.CpuAddr();
                tick = (std::max)(tick, buffer.RangeUseTick(offset, finish - begin, true));
                tick = (std::max)(tick, buffer.PendingTransferTick(offset, finish - begin));
            }
        }
    }
    return tick;
}

template <class P>
u64 BufferCache<P>::PendingReadbackTick(DAddr device_addr, u64 size) {
    u64 pending = 0;
    if constexpr (!IS_OPENGL) {
        if (!IsRegionGpuModified(device_addr, size)) {
            return 0;
        }
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        // As ReadBufferMapped: the GPU's progress read now, not a stale known tick.
        runtime.RefreshGpuTick();
        ForEachBufferInRange(begin, end - begin, [&](BufferId, Buffer& buffer) {
            // Only mapped readback waits for a tick that can be handed out: a buffer without host
            // readback memory takes a staging copy and a Finish whatever its tick.
            if (buffer.IsHostOnly()) {
                return;
            }
            if constexpr (requires { buffer.HostReadbackMemory(); }) {
                if (buffer.HostReadbackMemory().empty()) {
                    return;
                }
            }
            const DAddr demand_begin = (std::max)(begin, buffer.CpuAddr());
            const DAddr demand_end = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
            if (demand_begin >= demand_end ||
                !memory_tracker.IsRegionGpuModified(demand_begin, demand_end - demand_begin)) {
                return;
            }
            const u64 tick = ReadbackTick(buffer, demand_begin, demand_end - demand_begin);
            if (tick != 0 && !runtime.IsFree(tick)) {
                pending = (std::max)(pending, tick);
            }
        });
    }
    return pending;
}

template <class P>
void BufferCache<P>::WriteBackDownload(DAddr device_addr, const u8* data, u64 size,
                                       const CohDir::Ticket& ticket, bool pop) {
    const bool pop_stats = pop && Nx2Perf::DrawPrepStats();
    if (LcMaps::On()) [[unlikely]] {
        LcMaps::Note(device_addr, LcMaps::Field::DlN);
        LcMaps::NoteBytes(device_addr, size, LcMaps::Field::DlBytes);
    }
    if (CohDir::settle) {
        // The shared landing reads the exact stored masks under each stripe. Do not
        // pre-filter through the legacy union of stores and repair requests.
        CohDir::LandGuest(ticket, device_addr, device_addr + size, false, data);
        return;
    }
    if (!pending_cpu_chunks) {
        CohDir::LandGuest(ticket, device_addr, device_addr + size);
        CohDir::ProdBufferLanding(device_addr, size);
        CohCensus::NoteLanding(device_addr, size); // EDEN_NX2_COH_CENSUS (before: shape)
        device_memory.WriteBlockUnsafe(device_addr, data, size);
        return;
    }
    const DAddr end = device_addr + size;
    for (DAddr page = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE); page < end;
         page += Core::DEVICE_PAGESIZE) {
        const DAddr begin = (std::max)(device_addr, page);
        const DAddr stop = (std::min)(end, page + Core::DEVICE_PAGESIZE);
        // A guest CPU store to the page and its collect run under the page's CachedWriteLock
        // (Memory::HandleRasterizerWrite): holding it, a store is either collected already (its
        // chunk is masked) or lands after the GPU bytes (and is collected, so it wins).
        // Waiting for it under the buffer cache's lock is deadlock-free: a store holds it only
        // for the store and its collect (the caches were told before, outside it), and an
        // ownership transfer holding it only try-locks the caches. It retries them for a while,
        // but gives up at once while this thread waits (CachedWriteLockWaiters), and lets go.
        // The one exception is the debug ownership check (EDEN_NX2_HV_OWNERSHIP_CHECK=1), which
        // holds it while it waits for this thread: there a bounded wait, then the write goes
        // ahead unserialized (counted). The vCPU it waits for keeps every store under that lock
        // out meanwhile.
        static const bool ownership_check = [] {
            const char* value = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
            return value != nullptr && value[0] == '1';
        }();
        std::unique_lock<std::mutex> page_lock;
        if (u8* const host = device_memory.template GetPointer<u8>(page)) {
            std::mutex& lock = Core::Memory::CachedWriteLock(host);
            if (!ownership_check) {
                page_lock = std::unique_lock{lock, std::try_to_lock};
                if (!page_lock.owns_lock()) {
                    std::atomic<u32>& waiters = Core::Memory::CachedWriteLockWaiters();
                    waiters.fetch_add(1, std::memory_order_relaxed);
                    SCOPE_EXIT {
                        waiters.fetch_sub(1, std::memory_order_relaxed);
                    };
                    page_lock.lock();
                }
            } else {
                page_lock = std::unique_lock{lock, std::try_to_lock};
                for (int attempt = 0; !page_lock.owns_lock() && attempt < 1000; ++attempt) {
                    std::this_thread::yield();
                    page_lock.try_lock();
                }
                if (!page_lock.owns_lock()) {
                    Nx2Perf::Add(Nx2Perf::Counter::RbMaskBusy);
                }
            }
        }
        // Never unknown (an unknown mask is not an empty one): the managers' lock is only held
        // for a collect or a gather's buffer swap, never across a wait. With the page lock held,
        // a manager with nothing collected is skipped (GPU::CollectedCpuChunks): no store and
        // collect of the page can land before the write then. Without it (no host page, the
        // debug check's bounded wait failed) every manager is asked.
        u64 mask = 0;
        pending_cpu_chunks(page, mask, page_lock.owns_lock());
        LandExact(page, begin, stop, data, device_addr, mask, ticket); // EDEN_NX2_EXACT_STORES
        if (pop_stats) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::PopPages);
        }
        // A masked chunk keeps all 64 of its guest bytes, also those the CPU did not write: the
        // GPU bytes among them are lost, as their GPU-modified range is gone. That is the result
        // of applying the collected writes first (the gather inlines the whole guest chunk over
        // the cached copy, CPU wins), so keeping the range would not save them: collection is
        // 64-byte granular. Accepted until dirty tracking is byte-exact.
        const auto masked = [&](DAddr at) { return ((mask >> ((at - page) >> 6)) & 1) != 0; };
        for (DAddr at = begin; at < stop;) {
            DAddr run_end = (std::min)(stop, Common::AlignDown(at, 64) + 64);
            if (masked(at)) {
                if (!pop) {
                    Nx2Perf::Add(Nx2Perf::Counter::RbMaskedChunks);
                } else if (pop_stats) [[unlikely]] {
                    Nx2Perf::Add(Nx2Perf::Counter::PopMaskedChunks);
                }
                at = run_end;
                continue;
            }
            while (run_end < stop && !masked(run_end)) {
                run_end = (std::min)(stop, run_end + 64);
            }
            CohDir::LandGuest(ticket, at, run_end, page_lock.owns_lock());
            CohDir::ProdBufferLanding(at, run_end - at);
            CohCensus::NoteLanding(at, run_end - at); // EDEN_NX2_COH_CENSUS (before: shape)
            device_memory.WriteBlockUnsafe(at, data + (at - device_addr), run_end - at);
            at = run_end;
        }
    }
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> BufferCache<P>::GetFlushArea(DAddr device_addr,
                                                                              u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    area.emplace();
    DAddr device_addr_start_aligned = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
    DAddr device_addr_end_aligned = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
    area->start_address = device_addr_start_aligned;
    area->end_address = device_addr_end_aligned;
    if (memory_tracker.IsRegionPreflushable(device_addr, size)) {
        // Preemptive (the guest bytes are current without a flush, or will be at the fences
        // they are queued for) only when every page is Preflushable and every GPU-written byte
        // is queued for a fence, or no page holds GPU-written data. One Preflushable page used
        // to answer for the whole area, also for GPU-modified pages that do not land at fences
        // (download-pages gap pages, unread marks, and a gap page another read just
        // marked Preflushable before its flush landed it).
        const u64 aligned_size = device_addr_end_aligned - device_addr_start_aligned;
        area->preemtive = !IsRegionGpuModified(device_addr_start_aligned, aligned_size) ||
                          (memory_tracker.IsRegionAllPreflushable(device_addr, size) &&
                           GpuModifiedAllQueued(device_addr_start_aligned, aligned_size));
        return area;
    }
    area->preemtive = !IsRegionGpuModified(device_addr_start_aligned,
                                           device_addr_end_aligned - device_addr_start_aligned);
    memory_tracker.MarkRegionAsPreflushable(device_addr_start_aligned,
                                            device_addr_end_aligned - device_addr_start_aligned);
    return area;
}

template <class P>
bool BufferCache<P>::GpuModifiedAllQueued(DAddr device_addr, u64 size) const {
    bool all = true;
    gpu_modified_ranges.ForEachInRange(device_addr, size, [&](DAddr start, DAddr stop) {
        if (!all) {
            return;
        }
        Common::RangeSet<DAddr> queued;
        const auto add = [&](DAddr begin, DAddr end) { queued.Add(begin, end - begin); };
        uncommitted_gpu_modified_ranges.ForEachInRange(start, stop - start, add);
        for (const Common::RangeSet<DAddr>& ranges : committed_gpu_modified_ranges) {
            ranges.ForEachInRange(start, stop - start, add);
        }
        async_downloads.ForEachInRange(start, stop - start,
                                       [&](DAddr begin, DAddr end, s32) { add(begin, end); });
        // An older fence's copy of a newer unqueued write (GuardOwedGap) does not count.
        owed_gap_ranges.ForEachInRange(start, stop - start, [&](DAddr begin, DAddr end) {
            queued.Subtract(begin, end - begin);
        });
        u64 covered = 0;
        queued.ForEachInRange(start, stop - start,
                              [&](DAddr begin, DAddr end) { covered += end - begin; });
        all = covered >= stop - start;
    });
    return all;
}

template <class P>
void BufferCache<P>::DownloadMemory(DAddr device_addr, u64 size) {
    // EDEN_NX2_COH_R1: a recorded constant over the range is filled into the buffer copy first:
    // the download below then lands it as the GPU-written bytes it is (flushes for a CPU read,
    // DMA sources, direct conversions)
    R1RepairRange(device_addr, size);
    ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
        RepairImageBytes(&buffer, device_addr, size);
        DownloadBufferMemory(buffer, device_addr, size);
    });
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        GpuCensus::GapPagesClear(device_addr, size, false); // landed: a flush lands whole pages
    }
}

template <class P>
void BufferCache<P>::ClearDownload(DAddr device_addr, u64 size) {
    CohDir::CancelBufferTickets(device_addr, device_addr + size);
    async_downloads.DeleteAll(device_addr, size);
    if (!owed_gap_ranges.Empty()) [[unlikely]] {
        owed_gap_ranges.Subtract(device_addr, size);
    }
    for (Common::RangeSet<DAddr>& owed : pending_download_owed) {
        owed.Subtract(device_addr, size);
    }
    uncommitted_gpu_modified_ranges.Subtract(device_addr, size);
    for (auto& interval_set : committed_gpu_modified_ranges) {
        interval_set.Subtract(device_addr, size);
    }
}

template <class P>
bool BufferCache<P>::DMAClearDirect(GPUVAddr dst_address, u64 amount, u32 value,
                                    DAddr& device_addr) {
    const std::optional<DAddr> cpu_dst_address = gpu_memory->GpuToCpuAddress(dst_address);
    const u64 size = amount * sizeof(u32);
    // (EDEN_NX2_COH_R1: no cut before the clear is taken; the accepted one cuts in EmitRange)
    // One device range only if the GPU range maps contiguously.
    if (!cpu_dst_address || gpu_memory->MaxContinuousRange(dst_address, size) < size ||
        !DirectDmaClear(*cpu_dst_address, size, value)) {
        return false;
    }
    Coh::EmitRange(Coh::ViewDirect, Coh::KindDma, true, *cpu_dst_address, size); // EDEN_NX2_COH
    // Copies of the bytes outside direct pages are stale once the fill ran.
    WriteMemory(*cpu_dst_address, size);
    device_addr = *cpu_dst_address;
    return true;
}

template <class P>
Tegra::DMA::CopyResult BufferCache<P>::DMACopy(GPUVAddr src_address, GPUVAddr dest_address,
                                               u64 amount, DAddr* dest_device) {
    const std::optional<DAddr> cpu_src_address = gpu_memory->GpuToCpuAddress(src_address);
    const std::optional<DAddr> cpu_dest_address = gpu_memory->GpuToCpuAddress(dest_address);
    const auto fallback = [&] {
        if constexpr (!IS_OPENGL) {
            // The caller copies mapped pieces even when the first GPU page is absent.
            // Never hand its scoped store a pending direct source on cancellation.
            if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) {
                for (const auto& [gpu, bytes] : gpu_memory->GetSubmappedRange(src_address, amount)) {
                    const auto device = gpu_memory->GpuToCpuAddress(gpu);
                    if (!device || !runtime.Direct().WaitWrites(*device, bytes)) [[unlikely]] {
                        return Tegra::DMA::CopyResult::Cancelled;
                    }
                }
            }
        }
        return Tegra::DMA::CopyResult::Fallback;
    };
    if (!cpu_src_address || !cpu_dest_address) {
        return fallback();
    }
    // Every route below (direct window copy, buffer copy, mirror) copies raw bytes: the
    // destination inherits the source's order evidence, from boot (Coh::Ingress, mxw-prov).
    if (Coh::Ingress::active) [[unlikely]] {
        Coh::Ingress::CopyDevice(*cpu_dest_address, *cpu_src_address, amount);
    }
    if (dest_device != nullptr) {
        *dest_device = *cpu_dest_address;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopy); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopyBytes, amount);
    if (Nx2Direct::Pages::AnyIn(*cpu_dest_address, amount)) [[unlikely]] {
        // Into direct pages: a copy on the GPU timeline into their window, nothing written now
        // (each GPU range must map to one device range).
        if (gpu_memory->MaxContinuousRange(src_address, amount) >= amount &&
            gpu_memory->MaxContinuousRange(dest_address, amount) >= amount &&
            DirectDmaCopy(*cpu_src_address, *cpu_dest_address, amount)) {
            Coh::EmitRange(Coh::ViewDirect, Coh::KindDma, true, *cpu_dest_address, amount);
            WriteMemory(*cpu_dest_address, amount);
            return Tegra::DMA::CopyResult::Copied;
        }
        // Not one host range each, or overlapping: the CPU copies it now (the caller, or below),
        // after every GPU access recorded so far has run.
        if constexpr (!IS_OPENGL) {
            if (!runtime.Finish()) [[unlikely]] {
                return Tegra::DMA::CopyResult::Cancelled;
            }
        }
    }
    const bool source_dirty = IsRegionRegistered(*cpu_src_address, amount);
    const bool dest_dirty = IsRegionRegistered(*cpu_dest_address, amount);
    if (!source_dirty && !dest_dirty) {
        return fallback();
    }

    ClearDownload(*cpu_dest_address, amount);
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Dma};
    if (PageCensus::On()) [[unlikely]] {
        PageCensus::Use(PageCensus::Kind::DmaCopy, 0, 0, *cpu_src_address, amount, false);
        PageCensus::Use(PageCensus::Kind::DmaCopy, 0, 1, *cpu_dest_address, amount, true);
        PageCensus::Unmark(PageCensus::Kind::DmaCopyDst, *cpu_dest_address, amount);
    }
    if (Prov::On()) {
        const auto writer = Prov::LastWriter(*cpu_src_address, amount);
        const auto& origin = Prov::CurrentOrigin();
        const u64 seq = Prov::Write(
            "cpy", fmt::format(R"("t":"buffer","src":"{:x}","dst":"{:x}","srcd":"{:x}",)"
                               R"("dstd":"{:x}","n":{},"src_gpu":{},"lw":{},"sub":{},"pbe":{},)"
                               R"("mac":{})",
                               src_address, dest_address, *cpu_src_address, *cpu_dest_address,
                               amount, gpu_modified_ranges.Intersects(*cpu_src_address, amount) ? 1 : 0,
                               writer ? writer->seq : 0, origin.sub, origin.pbe, origin.mac));
        Prov::NoteWrite(*cpu_dest_address, amount, 1, seq);
    }

    BufferId buffer_a;
    BufferId buffer_b;
    do {
        channel_state->has_deleted_buffers = false;
        buffer_a = FindBuffer(*cpu_src_address, static_cast<u32>(amount), false);
        buffer_b = FindBuffer(*cpu_dest_address, static_cast<u32>(amount), false);
    } while (channel_state->has_deleted_buffers);
    auto& src_buffer = slot_buffers[buffer_a];
    auto& dest_buffer = slot_buffers[buffer_b];
    {
        const ReadOnlySync read_only_sync{sync_read_only, true};
        SynchronizeBuffer(src_buffer, *cpu_src_address, static_cast<u32>(amount));
    }
    SynchronizeBuffer(dest_buffer, *cpu_dest_address, static_cast<u32>(amount));
    std::array copies{BufferCopy{
        .src_offset = src_buffer.Offset(*cpu_src_address),
        .dst_offset = dest_buffer.Offset(*cpu_dest_address),
        .size = amount,
    }};

    boost::container::small_vector<std::pair<DAddr, size_t>, 4> tmp_intervals;
    auto mirror = [&](DAddr base_address, DAddr base_address_end) {
        const u64 size = base_address_end - base_address;
        const DAddr diff = base_address - *cpu_src_address;
        const DAddr new_base_address = *cpu_dest_address + diff;
        tmp_intervals.push_back({new_base_address, size});
        QueueDownload(new_base_address, size);
    };
    gpu_modified_ranges.ForEachInRange(*cpu_src_address, amount, mirror);
    // This subtraction in this order is important for overlapping copies.
    gpu_modified_ranges.Subtract(*cpu_dest_address, amount);
    const bool has_new_downloads = tmp_intervals.size() != 0;
    for (const auto& pair : tmp_intervals) {
        NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteDma, pair.second);
        gpu_modified_ranges.Add(pair.first, pair.second);
        if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
            Tegra::Nx2MarkGpuWritten(pair.first, pair.second);
        }
    }
    const auto& copy = copies[0];
    // EDEN_NX2_COH: a guest copy into the destination's buffer copy
    Coh::EmitRange(Coh::ViewBuffer, Coh::KindDma, true, *cpu_dest_address, amount);
    src_buffer.MarkUsage(copy.src_offset, copy.size, false);
    dest_buffer.MarkUsage(copy.dst_offset, copy.size);
    runtime.CopyBuffer(dest_buffer, src_buffer, copies, true, Nx2Perf::BreakReason::Upload);
    if (has_new_downloads) {
        if (PageCensus::On()) [[unlikely]] {
            for (const auto& pair : tmp_intervals) {
                PageCensus::Mark(pair.first, pair.second);
            }
        }
        memory_tracker.MarkRegionAsGpuModified(*cpu_dest_address, amount);
        NoteGpuMark(*cpu_dest_address, amount);
        const bool should_sync = Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
        if (should_sync && !runtime.Finish()) [[unlikely]] {
            return Tegra::DMA::CopyResult::Cancelled;
        }
        if constexpr (!IS_OPENGL) {
            runtime.SubmitIfRequested(); // the copy is recorded
        }
    }

    if constexpr (!IS_OPENGL) {
        // The mirror reads a single device interval, not the caller's GPU page walk.
        if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) &&
            !runtime.Direct().WaitWrites(*cpu_src_address, amount)) [[unlikely]] {
            return Tegra::DMA::CopyResult::Cancelled;
        }
    }
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        // The guest mirror below reads the source without a flush (the dlpages tripwire).
        GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Dma, *cpu_src_address, amount,
                                  __builtin_return_address(0));
    }
    if (CohDir::settle) {
        // Keep a private source for overlapping copies, and no scoped whole-range writeback.
        tmp_buffer.resize(amount);
        device_memory.ReadBlockUnsafe(*cpu_src_address, tmp_buffer.data(), amount);
        const auto ticket = CohDir::CaptureTicket(CohDir::Path::Mirror, 0, *cpu_dest_address,
                                                   *cpu_dest_address + amount);
        CohDir::LandGuest(ticket, *cpu_dest_address, *cpu_dest_address + amount, false,
                          tmp_buffer.data());
    } else {
        Tegra::Memory::DeviceGuestMemoryScoped<u8, Tegra::Memory::GuestMemoryFlags::UnsafeReadWrite>
            tmp(device_memory, *cpu_src_address, amount, &tmp_buffer);
        CohDir::LandMirror(*cpu_dest_address, amount);
        tmp.SetAddressAndSize(*cpu_dest_address, amount);
    }
    // EDEN_NX2_COH_CENSUS: guest memory took the source's guest memory bytes (what the
    // destination copy holds, unless the source copy held newer bytes than its guest memory)
    CohCensus::NoteMirror(*cpu_dest_address, amount, *cpu_src_address);
    // The unsafe write tells no cache: programs copied in this way (or over a rejected one) are
    // captured again (upstream 4b70c0c0a2).
    gpu_memory->InvalidateRegion(dest_address, amount, CacheType::ShaderCache);
    return Tegra::DMA::CopyResult::Copied;
}

template <class P>
bool BufferCache<P>::DMAClear(GPUVAddr dst_address, u64 amount, u32 value) {
    const std::optional<DAddr> cpu_dst_address = gpu_memory->GpuToCpuAddress(dst_address);
    if (!cpu_dst_address) {
        return false;
    }
    return DMAClearAt(*cpu_dst_address, amount * sizeof(u32), value);
}

template <class P>
bool BufferCache<P>::DMAClearAt(DAddr device_addr, u64 size, u32 value) {
    // EDEN_NX2_COH_R1 (plan amendment 6): nothing is cut before the clear is taken. A refused
    // one is filled through guest memory by the caller, a CPU write that cuts by its own
    // funnel (WriteMemory); the accepted one cuts in EmitRange below.
    const bool dest_dirty = IsRegionRegistered(device_addr, size);
    if (!dest_dirty) {
        return false;
    }

    if (PageCensus::On()) [[unlikely]] {
        PageCensus::Unmark(PageCensus::Kind::DmaClear, device_addr, size);
    }
    ClearDownload(device_addr, size);
    gpu_modified_ranges.Subtract(device_addr, size);

    const BufferId buffer = FindBuffer(device_addr, static_cast<u32>(size), false);
    Buffer& dest_buffer = slot_buffers[buffer];
    const u32 offset = dest_buffer.Offset(device_addr);
    // EDEN_NX2_COH: a guest fill of the buffer copy
    Coh::EmitRange(Coh::ViewBuffer, Coh::KindDma, true, device_addr, size);
    runtime.ClearBuffer(dest_buffer, offset, size, value, Nx2Perf::BreakReason::Clear);
    dest_buffer.MarkUsage(offset, size);
    return true;
}

template <class P>
void BufferCache<P>::CohMarkWritten(BufferId buffer_id, DAddr device_addr, u64 size) noexcept {
    // The caller's note is taken back first: the inherit below can fill, and a fill marks its
    // own bytes written (it must find the defaults: a write of its own)
    const u8 source = std::exchange(coh_bind_source, u8{0});
    const bool bounded = std::exchange(coh_bind_bounded, false);
    const bool in_op = std::exchange(coh_bind_op, false);
    CohBindWritten(buffer_id, Coh::ViewBuffer, device_addr, size, source, bounded, in_op);
}

template <class P>
void BufferCache<P>::CohBindDirect(const Binding& binding, u64 written_bytes,
                                   const DirectAdmission& admission, u32 stage) noexcept {
    // Bounded: the shader's own bound or a proven written size; and a compute binding whose
    // write bound was evaluated, even when the bound gave the whole binding. (Out of line:
    // BindDirectStorage keeps its shape.)
    const bool bounded =
        admission.shader_bound || binding.written_size != 0 ||
        (admission.bound_proven && stage == StorageBindingSite::Compute);
    CohBindWritten(NULL_BUFFER_ID, Coh::ViewDirect, binding.device_addr, written_bytes,
                   binding.size_source, bounded, true);
}

template <class P>
void BufferCache<P>::CohBindWritten(BufferId buffer_id, u8 view, DAddr device_addr, u64 size,
                                    u8 source, bool bounded, bool in_op) noexcept {
    const bool guessed = source >= static_cast<u8>(SizeSource::Guess8M) && !bounded;
    // The reach, before anything acts on it. A guessed size reaches nothing unless an image
    // holds the base (Coh::GuessedLimit: a recorded image, or one the texture cache has there).
    // It is looked up only where it can matter: while R1 has records (the inherit and the cut
    // act on them) or with the fabric on (the mint). Without either, nothing is done with a
    // reach, so every mode acts the same. Both cache locks are held: `in_op` is a bind of a
    // draw or dispatch being set up.
    u64 limit = guessed ? device_addr : device_addr + size;
    if (in_op && (r1_coh_pages != 0 || Coh::mode != Coh::Mode::Off || CohDir::on)) [[unlikely]] {
        if (Coh::t_materialising == 0) {
            if (guessed) {
                // The reach R1Take fixed for this binding before its sync's repair took the
                // first piece (that repair can consume the record whose image holds the
                // base); without such a repair nothing was taken yet: found now
                // It is this bind's only if it was fixed in this operation, at this address,
                // for a buffer copy (a direct window has no sync of its own; a multi-range
                // binding does not assign t_sync_reach, so an older reach can still stand
                // there). A fixed reach serves one bind.
                const Coh::R1Reach reach = Coh::t_sync_reach;
                Coh::t_sync_reach.limit_valid = false;
                limit = reach.limit_valid && reach.device_addr == device_addr &&
                                reach.op_gen == Coh::g_op.gen && view == Coh::ViewBuffer
                            ? (std::min)(reach.limit, device_addr + size)
                            : Coh::GuessedLimit(device_addr, size);
            }
            if (r1_coh_pages != 0 && limit > device_addr && view == Coh::ViewBuffer &&
                buffer_id != NULL_BUFFER_ID) {
                // The inherit: every record's bytes in the reach go into the buffer copy
                // before the write may run (exact: not the binding's sync, whose guess takes
                // the holding image's only)
                Coh::t_sync_reach = {};
                R1Repair(buffer_id, device_addr, limit - device_addr);
            }
        }
    }
    (void)Coh::EmitBindReach(view, device_addr, size, limit, guessed, in_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                                 ObtainBufferSynchronize sync_info,
                                                                 ObtainBufferOperation post_op) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return {&slot_buffers[NULL_BUFFER_ID], 0};
    }
    return ObtainCPUBuffer(*device_addr, size, sync_info, post_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainCPUBuffer(
    DAddr device_addr, u32 size, ObtainBufferSynchronize sync_info, ObtainBufferOperation post_op,
    bool may_write) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Dma};
    const BufferId buffer_id = FindBuffer(device_addr, size, false);
    Buffer& buffer = slot_buffers[buffer_id];
    if (PageCensus::On()) [[unlikely]] {
        PageCensus::Use(PageCensus::Kind::Obtain, 0, static_cast<u32>(post_op), device_addr, size,
                        post_op == ObtainBufferOperation::MarkAsWritten);
    }

    // synchronize op
    switch (sync_info) {
    case ObtainBufferSynchronize::FullSynchronize:
        SynchronizeBuffer(buffer, device_addr, size);
        break;
    default:
        break;
    }

    // The callers record GPU reads or writes of the range (native indirect snapshots, query
    // values, image/buffer DMA): CPU writes into the mapped buffer must wait for them.
    buffer.MarkUsage(buffer.Offset(device_addr), size, may_write);

    switch (post_op) {
    case ObtainBufferOperation::MarkAsWritten:
        NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteObtain, size);
        MarkWrittenBuffer(buffer_id, device_addr, size);
        break;
    case ObtainBufferOperation::DiscardWrite: {
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Unmark(PageCensus::Kind::Discard, device_addr, size);
        }
        ClearDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
        break;
    }
    default:
        break;
    }

    return {&buffer, buffer.Offset(device_addr)};
}

template <class P>
void BufferCache<P>::AcceptObtainedWrite(GPUVAddr gpu_addr, u32 size) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return;
    }
    const u64 page = *device_addr >> CACHING_PAGEBITS;
    const BufferId buffer_id = page < page_table.size() ? page_table[page] : BufferId{};
    if (!buffer_id) {
        return;
    }
    NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteObtain, size);
    MarkWrittenBuffer(buffer_id, *device_addr, size);
}

template <class P>
void BufferCache<P>::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                               u32 size) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        // An unmapped address: bind nothing rather than read an empty optional.
        channel_state->uniform_buffers[stage][index] = NULL_BINDING;
        Nx2Diag::Note(Nx2Diag::Counter::NullUboGraphics, [&] {
            return fmt::format("stage {} cbuf {}: unmapped address {:#x} size {:#x}", stage, index,
                               gpu_addr, size);
        });
        return;
    }
    const Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = BufferId{},
    };
    channel_state->uniform_buffers[stage][index] = binding;
}

template <class P>
void BufferCache<P>::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    channel_state->uniform_buffers[stage][index] = NULL_BINDING;
}

template <class P>
void BufferCache<P>::UpdateGraphicsBuffers(bool is_indexed) {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateGraphicsBuffers(is_indexed);
    } while (channel_state->has_deleted_buffers);
    if (GpuCensus::On()) [[unlikely]] {
        CensusQueryUses(true, is_indexed);
    }
}

template <class P>
void BufferCache<P>::UpdateComputeBuffers(bool retry) {
    if (!retry) {
        compute_reroute_slots = 0; // a fresh dispatch: every slot may be direct again
    } else {
        Nx2Perf::Add(Nx2Perf::Counter::DirectReroutePasses);
    }
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateComputeBuffers();
    } while (channel_state->has_deleted_buffers);
    if (GpuCensus::On()) [[unlikely]] {
        CensusQueryUses(false, false);
    }
}

template <class P>
void BufferCache<P>::CensusQueryUses(bool graphics, bool is_indexed) {
    if constexpr (!IS_OPENGL) {
        const u64 tick = runtime.CurrentTick();
        if (!GpuCensus::QueryDestsLive(tick)) [[likely]] {
            return;
        }
        using GpuCensus::QueryUse;
        const auto note = [tick](QueryUse use, const Binding& binding) {
            if (binding.device_addr != 0) {
                GpuCensus::NoteQueryUse(use, binding.device_addr, binding.size, tick);
            }
        };
        if (!graphics) {
            ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
                note(QueryUse::Uniform, channel_state->compute_uniform_buffers[index]);
            });
            ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
                note(QueryUse::Storage, channel_state->compute_storage_buffers[index]);
            });
            return;
        }
        if (is_indexed) {
            note(QueryUse::Index, channel_state->index_buffer);
        }
        for (const Binding& binding : channel_state->vertex_buffers) {
            note(QueryUse::Vertex, binding);
        }
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
                note(QueryUse::Uniform, channel_state->uniform_buffers[stage][index]);
            });
            ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                note(QueryUse::Storage, channel_state->storage_buffers[stage][index]);
            });
        }
    }
}

template <class P>
void BufferCache<P>::BindHostGeometryBuffers(bool is_indexed) {
    if (is_indexed) {
        BindHostIndexBuffer();
    } else if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            runtime.BindQuadIndexBuffer(draw_state.topology, draw_state.vertex_buffer.first,
                                        draw_state.vertex_buffer.count);
        }
    }
    BindHostVertexBuffers();
    BindHostTransformFeedbackBuffers();
    if (current_draw_indirect) {
        BindHostDrawIndirectBuffers();
    }
}

template <class P>
void BufferCache<P>::BindHostStageBuffers(size_t stage) {
    BindHostGraphicsUniformBuffers(stage);
    BindHostGraphicsStorageBuffers(stage);
    BindHostGraphicsTextureBuffers(stage);
}

template <class P>
void BufferCache<P>::BindHostComputeBuffers() {
    if constexpr (IS_OPENGL) {
        BindHostComputeUniformBuffers();
    } else {
        // Compute storage is admitted after the uniform buffers are bound (the write bounds read
        // them) and before the first storage descriptor. A refusal rewinds the descriptors and
        // the dispatch capture and re-runs the update with the refused slots legacy; each pass
        // forces a new slot legacy, so it ends.
        for (u32 pass = 0;; ++pass) {
            const auto mark = runtime.DescriptorMark();
            BindHostComputeUniformBuffers();
            if (AdmitComputeStorage()) [[likely]] {
                break;
            }
            if (pass > NUM_COMPUTE_STORAGE_BUFFERS) [[unlikely]] {
                // Cannot happen (a refused slot routes legacy): a tripwire. The slots left
                // unadmitted are admitted again at their bind (direct_admission_stale), bound
                // as none only if that is refused (direct_bind_none).
                LOG_CRITICAL(HW_GPU, "nx2direct: compute storage admission did not settle");
                break;
            }
            runtime.RewindDescriptors(mark);
            runtime.RestartDispatchCapture();
            UpdateComputeBuffers(true);
        }
    }
    BindHostComputeStorageBuffers();
    BindHostComputeTextureBuffers();
    if (any_buffer_uploaded) {
        Nx2Perf::CsPhaseScope cs_phase{Nx2Perf::CsPhase::Barrier}; // cs_barrier_ns
        runtime.PostCopyBarrier(Nx2Perf::BreakReason::Upload);
        any_buffer_uploaded = false;
    }
}

template <class P>
void BufferCache<P>::SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                            const UniformBufferSizes* sizes) {
    if (channel_state->enabled_uniform_buffer_masks != mask) {
        channel_state->fast_bound_uniform_buffers.fill(0);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers.fill(~u32{0});
            channel_state->uniform_buffer_binding_sizes.fill({});
        }
    }
    channel_state->enabled_uniform_buffer_masks = mask;
    channel_state->uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::SetComputeUniformBufferState(u32 mask,
                                                  const ComputeUniformBufferSizes* sizes) {
    channel_state->enabled_compute_uniform_buffer_mask = mask;
    channel_state->compute_uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::FlushSsboMemoCounts() const {
    static_assert(SsboMemoCount(Nx2Perf::Counter::SsboBindMemoBackoffLost) + 1 ==
                  std::tuple_size_v<decltype(ssbo_bind_memo_counts)>);
    for (u32 i = 0; i < ssbo_bind_memo_counts.size(); ++i) {
        if (ssbo_bind_memo_counts[i] != 0) {
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                             static_cast<u32>(Nx2Perf::Counter::SsboBindMemoHits) + i),
                         ssbo_bind_memo_counts[i]);
            ssbo_bind_memo_counts[i] = 0;
        }
    }
}

template <class P>
void BufferCache<P>::NoteSsboBindMemoMismatch(const char* what, u32 stage, u32 index,
                                              const Binding& memo, const Binding& fresh,
                                              bool memo_direct, bool fresh_direct) const {
    ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoMismatch)];
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        const auto text = [](const Binding& b) {
            return fmt::format("device {:#x} gpu {:#x} size {:#x} written {:#x} buffer {} "
                               "segments {}+{} direct {} writeback {} native {} deferred {} "
                               "class {}",
                               b.device_addr, b.gpu_addr, b.size, b.written_size,
                               b.buffer_id.index, b.segment_first, b.segment_count, b.direct,
                               b.writeback, b.native, b.deferred, b.read_class);
        };
        LOG_ERROR(HW_GPU,
                  "ssbo_bind_memo mismatch ({}, stage {} slot {}): memo {} (direct {}), fresh {} "
                  "(direct {})",
                  what, stage, index, text(memo), memo_direct, text(fresh), fresh_direct);
    }
}

template <class P>
void BufferCache<P>::UnbindGraphicsStorageBuffers(size_t stage) {
    FlushSsboMemoCounts();
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_graphics_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_storage_buffers[stage]));
        }
    }
    channel_state->enabled_storage_buffers[stage] = 0;
    channel_state->written_storage_buffers[stage] = 0;
}

template <class P>
inline bool BufferCache<P>::EnableGraphicsStorage(size_t stage, size_t ssbo_index, bool is_written) {
    const bool already_enabled =
        ((channel_state->enabled_storage_buffers[stage] >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_graphics_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping graphics storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return false;
            }
        }
    }
    channel_state->enabled_storage_buffers[stage] |= u64{1} << ssbo_index;
    channel_state->written_storage_buffers[stage] |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_graphics_storage_buffers;
        }
    }
    return true;
}

template <class P>
bool BufferCache<P>::BindGraphicsRootStorageBuffer(size_t stage, size_t index,
                                                  const Shader::StorageBufferDescriptor& desc,
                                                  u64 shader_hash, std::atomic<u64>* small_reported,
                                                  bool host_base) {
    if (!EnableGraphicsStorage(stage, index, desc.is_written)) {
        return false;
    }
    Binding& binding = channel_state->storage_buffers[stage][index];
    binding = NULL_BINDING;
    read_bound_sites[stage][index] = {};
    sgate_hashes[stage][index] = shader_hash;
    Common::Nx2Direct::t_pointer_waited = false;
    Common::Nx2Direct::t_read_deferred = false;
    const auto& tables = maxwell3d->root_tables;
    const auto root = ReadRootTable<u64>(tables, desc.cbuf_offset);
    if (!Nx2RootTables::on || !root || !*root) {
        return false;
    }
    const bool indirect = desc.indirect_offset != ~0U;
    const auto size = !indirect && !desc.is_written
                          ? ReadRootTable<u64>(tables, desc.cbuf_offset + sizeof(u64))
                          : std::nullopt;
    const StorageBindingSite site{
        .shader_hash = shader_hash, .stage = static_cast<u32>(stage),
        .index = static_cast<u32>(index), .static_size = desc.static_size,
        .small_reported = small_reported, .written_size = desc.written_size,
        .access_size = indirect ? 0 : desc.access_size,
        .defer = indirect && host_base && !desc.is_written && DeferPointers(),
        .read_class = static_cast<u8>(Shader::ClassifyReadBound(desc)),
        .table_pointer = indirect, .sized = size.has_value()};
    GPUVAddr pointer{};
    u64 size_word{};
    if (indirect) {
        // The root contains the holder, not the descriptor. Only the guest entry may defer.
        const GPUVAddr entry = *root + desc.indirect_offset;
        if (entry < *root || !gpu_memory->IsFullyMappedRange(entry, sizeof(u64))) {
            return false;
        }
        auto& deferred = deferred_pointers[stage][index];
        binding = StorageBufferBinding(entry, desc.cbuf_index,
                                       desc.is_written, true, site, &pointer, &deferred, &size_word);
        SettleDeferredPointer(binding, deferred, host_base, true, &pointer, &size_word);
    } else {
        binding = StorageBufferBinding(RootDescriptor{*root, size.value_or(0)}, desc.cbuf_index,
                                       desc.is_written, true, site, &pointer, nullptr, &size_word);
    }
    if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
        NoteSsboBind(static_cast<u32>(stage), static_cast<u32>(index), pointer, size_word,
                     desc.is_written);
    }
    if (Prov::On()) {
        Prov::NoteSsbo(static_cast<u32>(stage), binding.gpu_addr, binding.device_addr, binding.size,
                       desc.is_written);
    }
    return binding.buffer_id != NULL_BUFFER_ID;
}

template <class P>
bool BufferCache<P>::BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index,
                                               u32 cbuf_offset, bool is_written, u64 shader_hash,
                                               u32 static_size, std::atomic<u64>* small_reported,
                                               u32 written_size, u32 indirect_offset,
                                               u32 access_size, bool host_base, u8 read_class,
                                               const std::vector<u32>* read_bound) {
    if (!EnableGraphicsStorage(stage, ssbo_index, is_written)) {
        return false;
    }
    const auto& cbuf = maxwell3d->state.shader_stages[stage].const_buffers[cbuf_index];
    GPUVAddr ssbo_addr = cbuf.address + cbuf_offset;
    if (indirect_offset != ~0U) {
        // The pointer is an entry of a table the constant buffer points to.
        const GPUVAddr holder = gpu_memory->Read<u64>(ssbo_addr);
        if (holder == 0) {
            channel_state->storage_buffers[stage][ssbo_index] = NULL_BINDING;
            return false;
        }
        ssbo_addr = holder + indirect_offset;
    }
    // A native (Switch 2) program's storage pointer is bare in graphics stages too: the word
    // after it is another parameter, not a size (see StorageBufferBinding). The exception is an
    // NVN storage descriptor slot, which holds an address and a size (upstream df46b37751).
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool sized =
        native && IsNvnStorageSlot(stage, cbuf_index, cbuf_offset, indirect_offset != ~0U,
                                   is_written, cbuf.enabled, cbuf.size);
    Binding& binding = channel_state->storage_buffers[stage][ssbo_index];
    DeferredPointer& deferred = deferred_pointers[stage][ssbo_index];
    Common::Nx2Direct::t_pointer_waited = false;
    GPUVAddr pointer = 0;
    u64 size_word = 0; // EDEN_NX2_DRAWPREP_STATS (NoteSsboBind)
    u64* const stats_size_word = Nx2Perf::DrawPrepStats() ? &size_word : nullptr;
    sgate_hashes[stage][ssbo_index] = shader_hash;
    binding = StorageBufferBinding(
        ssbo_addr, cbuf_index, is_written, native,
        {.shader_hash = shader_hash, .stage = static_cast<u32>(stage),
         .index = static_cast<u32>(ssbo_index), .static_size = static_size,
         .small_reported = small_reported, .written_size = written_size,
         .access_size = indirect_offset == ~0U ? access_size : 0,
         .defer = host_base && !is_written && DeferPointers(),
         .read_class = read_class,
         .table_pointer = indirect_offset != ~0U,
         .sized = sized},
        &pointer, &deferred, stats_size_word,
        SsboBindMemoActive(static_cast<u32>(stage), static_cast<u32>(ssbo_index))
            ? &ssbo_decode_memos[stage][ssbo_index]
            : nullptr);
    SettleDeferredPointer(binding, deferred, host_base, indirect_offset != ~0U, &pointer,
                          stats_size_word);
    if (stats_size_word != nullptr) [[unlikely]] {
        NoteSsboBind(static_cast<u32>(stage), static_cast<u32>(ssbo_index), pointer, size_word,
                     is_written);
    }
    read_bound_sites[stage][ssbo_index] =
        read_bound != nullptr && !read_bound->empty() && indirect_offset == ~0U
            ? ReadBoundSite{.program = read_bound,
                            .pointer = pointer,
                            .cbuf_index = cbuf_index,
                            .cbuf_offset = cbuf_offset,
                            .static_size = static_size}
            : ReadBoundSite{};
    if (Prov::On()) {
        Prov::NoteSsbo(static_cast<u32>(stage), binding.gpu_addr, binding.device_addr, binding.size,
                       is_written);
    }
    return (channel_state->storage_buffers[stage][ssbo_index].buffer_id != NULL_BUFFER_ID);
}

template <class P>
void BufferCache<P>::UnbindGraphicsTextureBuffers(size_t stage) {
    channel_state->enabled_texture_buffers[stage] = 0;
    channel_state->written_texture_buffers[stage] = 0;
    channel_state->image_texture_buffers[stage] = 0;
}

template <class P>
void BufferCache<P>::BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr,
                                               u32 size, PixelFormat format, bool is_written,
                                               bool is_image) {
    channel_state->enabled_texture_buffers[stage] |= 1U << tbo_index;
    channel_state->written_texture_buffers[stage] |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_texture_buffers[stage] |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->texture_buffers[stage][tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::UnbindComputeStorageBuffers() {
    FlushSsboMemoCounts();
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_compute_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_compute_storage_buffers));
        }
    }
    channel_state->enabled_compute_storage_buffers = 0;
    channel_state->written_compute_storage_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
    compute_write_bound_any = false;
}

template <class P>
void BufferCache<P>::BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                              bool is_written, u64 shader_hash, u32 static_size,
                                              std::atomic<u64>* small_reported,
                                              u32 indirect_offset, u32 written_size,
                                              const std::vector<u32>* written_bound,
                                              u32 access_size, bool host_base, u8 read_class,
                                              const std::vector<u32>* read_bound) {
    if (ssbo_index >= channel_state->compute_storage_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Storage buffer index {} exceeds maximum storage buffer count",
                  ssbo_index);
        return;
    }
    const bool already_enabled =
        ((channel_state->enabled_compute_storage_buffers >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_compute_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping compute storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return;
            }
        }
    }
    channel_state->enabled_compute_storage_buffers |= u64{1} << ssbo_index;
    channel_state->written_compute_storage_buffers |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_compute_storage_buffers;
        }
    }

    // Evaluated by BindHostComputeStorageBuffers, after the uniform buffers are bound.
    compute_write_bounds[ssbo_index] = {};
    const auto& launch_desc = kepler_compute->launch_description;
    if (((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) == 0) {
        LOG_WARNING(HW_GPU, "Skipped binding SSBO: cbuf index {} is not enabled", cbuf_index);
        channel_state->compute_storage_buffers[ssbo_index] = NULL_BINDING;
        return;
    }

    const auto& cbufs = launch_desc.const_buffer_config;
    GPUVAddr ssbo_addr = cbufs[cbuf_index].Address() + cbuf_offset;
    if (indirect_offset != ~0U) {
        const GPUVAddr holder = gpu_memory->Read<u64>(ssbo_addr);
        if (holder == 0) {
            channel_state->compute_storage_buffers[ssbo_index] = NULL_BINDING;
            return;
        }
        ssbo_addr = holder + indirect_offset;
    }
    GPUVAddr pointer = 0;
    u64 size_word = 0; // EDEN_NX2_DRAWPREP_STATS (NoteSsboBind)
    u64* const stats_size_word = Nx2Perf::DrawPrepStats() ? &size_word : nullptr;
    Binding& binding = channel_state->compute_storage_buffers[ssbo_index];
    DeferredPointer& deferred = compute_deferred_pointers[ssbo_index];
    Common::Nx2Direct::t_pointer_waited = false;
    sgate_hashes[StorageBindingSite::Compute][ssbo_index] = shader_hash;
    binding =
        StorageBufferBinding(ssbo_addr, cbuf_index, is_written, kepler_compute->IsNativeMode(),
                             {.shader_hash = shader_hash, .stage = StorageBindingSite::Compute,
                              .index = static_cast<u32>(ssbo_index), .static_size = static_size,
                              .small_reported = small_reported, .written_size = written_size,
                              .access_size = indirect_offset == ~0U ? access_size : 0,
                              .defer = host_base && !is_written && DeferPointers(),
                              .read_class = read_class,
                              .table_pointer = indirect_offset != ~0U},
                             &pointer, &deferred, stats_size_word,
                             SsboBindMemoActive(StorageBindingSite::Compute,
                                                static_cast<u32>(ssbo_index))
                                 ? &ssbo_decode_memos[StorageBindingSite::Compute][ssbo_index]
                                 : nullptr);
    SettleDeferredPointer(binding, deferred, host_base, indirect_offset != ~0U, &pointer,
                          stats_size_word);
    if (stats_size_word != nullptr) [[unlikely]] {
        NoteSsboBind(StorageBindingSite::Compute, static_cast<u32>(ssbo_index), pointer,
                     size_word, is_written);
    }
    read_bound_sites[StorageBindingSite::Compute][ssbo_index] =
        read_bound != nullptr && !read_bound->empty() && indirect_offset == ~0U
            ? ReadBoundSite{.program = read_bound,
                            .pointer = pointer,
                            .cbuf_index = cbuf_index,
                            .cbuf_offset = cbuf_offset,
                            .static_size = static_size}
            : ReadBoundSite{};
    if (is_written && written_size == 0 && written_bound != nullptr && !written_bound->empty()) {
        compute_write_bounds[ssbo_index] = {.program = written_bound,
                                            .pointer = pointer,
                                            .cbuf_index = cbuf_index,
                                            .cbuf_offset = cbuf_offset};
        compute_write_bound_any = true;
    }
    if (Prov::On()) {
        Prov::NoteSsbo(5, binding.gpu_addr, binding.device_addr, binding.size, is_written);
    }
}

template <class P>
void BufferCache<P>::UnbindComputeTextureBuffers() {
    channel_state->enabled_compute_texture_buffers = 0;
    channel_state->written_compute_texture_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                              PixelFormat format, bool is_written, bool is_image) {
    if (tbo_index >= channel_state->compute_texture_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Texture buffer index {} exceeds maximum texture buffer count",
                  tbo_index);
        return;
    }
    channel_state->enabled_compute_texture_buffers |= 1U << tbo_index;
    channel_state->written_compute_texture_buffers |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_compute_texture_buffers |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->compute_texture_buffers[tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::FlushCachedWrites() {
    memory_tracker.FlushCachedWrites();
}

template <class P>
bool BufferCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_gpu_modified_ranges.Empty() || !committed_gpu_modified_ranges.empty();
}

template <class P>
void BufferCache<P>::AccumulateFlushes() {
    if (uncommitted_gpu_modified_ranges.Empty()) {
        return;
    }
    committed_gpu_modified_ranges.emplace_back(std::move(uncommitted_gpu_modified_ranges));
}

template <class P>
bool BufferCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return (!async_buffers.empty() && async_buffers.front().has_value());
}

template <class P>
void BufferCache<P>::CommitAsyncFlushesHigh() {
    GpuCensus::Scope census_scope{GpuCensus::Key::CommitCalls, GpuCensus::Key::CommitNs};
    AccumulateFlushes();

    if (committed_gpu_modified_ranges.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }

    auto it = committed_gpu_modified_ranges.begin();
    while (it != committed_gpu_modified_ranges.end()) {
        auto& current_intervals = *it;
        auto next_it = std::next(it);
        while (next_it != committed_gpu_modified_ranges.end()) {
            next_it->ForEach([&current_intervals](DAddr start, DAddr end) {
                current_intervals.Subtract(start, end - start);
            });
            next_it++;
        }
        it++;
    }

    boost::container::small_vector<std::pair<BufferCopy, BufferId>, 16> downloads;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    for (const Common::RangeSet<DAddr>& range_set : committed_gpu_modified_ranges) {
        range_set.ForEach([&](DAddr interval_lower, DAddr interval_upper) {
            const std::size_t size = interval_upper - interval_lower;
            const DAddr device_addr = interval_lower;
            ForEachBufferInRange(device_addr, size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_start = buffer.CpuAddr();
                const DAddr buffer_end = buffer_start + buffer.SizeBytes();
                const DAddr new_start = (std::max)(buffer_start, device_addr);
                const DAddr new_end = (std::min)(buffer_end, device_addr + size);
                memory_tracker.ForEachDownloadRange(
                    new_start, new_end - new_start, false,
                    [&](u64 device_addr_out, u64 range_size) {
                        const DAddr buffer_addr = buffer.CpuAddr();
                        const auto add_download = [&](DAddr start, DAddr end) {
                            const u64 new_offset = start - buffer_addr;
                            const u64 new_size = end - start;
                            downloads.push_back({
                                BufferCopy{
                                    .src_offset = new_offset,
                                    .dst_offset = total_size_bytes,
                                    .size = new_size,
                                },
                                buffer_id,
                            });
                            // Align up to avoid cache conflicts
                            constexpr u64 align = 64ULL;
                            constexpr u64 mask = ~(align - 1ULL);
                            total_size_bytes += (new_size + align - 1) & mask;
                            largest_copy = (std::max)(largest_copy, new_size);
                        };

                        gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                           add_download);
                    });
            });
        });
    }
    committed_gpu_modified_ranges.clear();
    if (downloads.empty()) {
        if (GpuCensus::On()) [[unlikely]] {
            GpuCensus::NoteDownloadCopies({}); // the marks queued nothing still GPU-modified
        }
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }
    Nx2Profile::Add(Nx2Profile::Counter::DownloadBytes, total_size_bytes);
    Nx2Profile::Add(Nx2Profile::Counter::DownloadCopies, downloads.size());
    if (GpuCensus::On()) [[unlikely]] {
        u64 bytes = 0;
        u64 pages = 0;
        std::vector<std::pair<u64, u64>> copies;
        copies.reserve(downloads.size());
        u64 tick = 0; // a query copy destination's uses (none on OpenGL)
        if constexpr (!IS_OPENGL) {
            tick = runtime.CurrentTick();
        }
        for (const auto& [copy, buffer_id] : downloads) {
            const DAddr begin = slot_buffers[buffer_id].CpuAddr() + copy.src_offset;
            bytes += copy.size;
            pages += ((begin + copy.size - 1) >> Core::DEVICE_PAGEBITS) -
                     (begin >> Core::DEVICE_PAGEBITS) + 1;
            copies.emplace_back(begin, copy.size);
            GpuCensus::NoteQueryUse(GpuCensus::QueryUse::Download, begin, copy.size, tick);
        }
        GpuCensus::Add(GpuCensus::Key::QueuedCopies, downloads.size());
        GpuCensus::Add(GpuCensus::Key::QueuedBytes, bytes);
        GpuCensus::Add(GpuCensus::Key::QueuedPages, pages);
        GpuCensus::NoteDownloadCopies(copies);
    }
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
    boost::container::small_vector<PendingCopy, 4> normalized_copies;
    Common::RangeSet<DAddr> owed;
    Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbAsyncFlush};
    runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
    for (auto& [copy, buffer_id] : downloads) {
        copy.dst_offset += download_staging.offset;
        const std::array copies{copy};
        BufferCopy second_copy{copy};
        Buffer& buffer = slot_buffers[buffer_id];
        second_copy.src_offset = static_cast<size_t>(buffer.CpuAddr()) + copy.src_offset;
        const DAddr orig_device_addr = static_cast<DAddr>(second_copy.src_offset);
        if (Nx2Profile::Enabled()) {
            Nx2Profile::Add(Nx2Profile::Counter::DownloadBytesOnDmaPages,
                            Nx2Profile::BytesOnDmaReadPages(orig_device_addr, copy.size));
        }
        async_downloads.Add(orig_device_addr, copy.size);
        owed.Add(orig_device_addr, copy.size);
        // EDEN_NX2_COH_DIR: a snapshot of the copy's bytes is recorded below
        auto ticket = CohDir::FeedStaged(CohDir::Kind::BufCopy, 0, orig_device_addr,
                                         orig_device_addr + copy.size);
        buffer.MarkUsage(copy.src_offset, copy.size, false);
        runtime.CopyBuffer(download_staging.buffer, buffer, copies, false, Nx2Perf::BreakReason::Readback);
        normalized_copies.push_back({second_copy, std::move(ticket)});
    }
    runtime.PostCopyBarrier(Nx2Perf::BreakReason::Readback);
    pending_downloads.emplace_back(std::move(normalized_copies));
    pending_download_owed.emplace_back(std::move(owed));
    CohDir::FeedStageCommit(CohDir::Kind::BufCopy); // EDEN_NX2_COH_DIR
    async_buffers.emplace_back(download_staging);
}

template <class P>
void BufferCache<P>::CommitAsyncFlushes() {
    CommitAsyncFlushesHigh();
}

template <class P>
void BufferCache<P>::PopAsyncFlushes() {
    PopAsyncBuffers();
}

template <class P>
bool BufferCache<P>::ReadTrapMemoUsed() const {
    return Core::Memory::ReadTrapsConfigured() || Prov::Enabled();
}

template <class P>
void BufferCache<P>::PopAsyncBuffers() {
    GpuCensus::Scope census_scope{GpuCensus::Key::PopCalls, GpuCensus::Key::PopNs};
    if (async_buffers.empty()) {
        return;
    }
    if (!async_buffers.front().has_value()) {
        async_buffers.pop_front();
        return;
    }
    auto& downloads = pending_downloads.front();
    auto& async_buffer = async_buffers.front();
    u8* base = async_buffer->mapped_span.data();
    const size_t base_offset = async_buffer->offset;
    // The download census: the bytes and pages written, and (EDEN_NX2_GPU_CENSUS_DL_COMPARE=1,
    // default off even with the census: it compares every page in the lock hold and doubles it)
    // the pages they change.
    const bool census = GpuCensus::On();
    static const bool census_compare = [] {
        const char* const value = std::getenv("EDEN_NX2_GPU_CENSUS_DL_COMPARE");
        return value != nullptr && value[0] == '1';
    }();
    const auto census_copy = [&](DAddr start, DAddr end, const u8* data) {
        u64 pages = 0;
        u64 changed = 0;
        for (DAddr at = start; at < end;) {
            const DAddr next = (std::min)(Common::AlignDown(at, Core::DEVICE_PAGESIZE) +
                                              Core::DEVICE_PAGESIZE,
                                          end);
            ++pages;
            if (census_compare) {
                const u8* const guest = device_memory.GetPointer<u8>(at);
                if (guest == nullptr ||
                    std::memcmp(guest, data + (at - start), next - at) != 0) {
                    ++changed;
                }
            }
            at = next;
        }
        GpuCensus::Add(GpuCensus::Key::CopiedBytes, end - start);
        GpuCensus::Add(GpuCensus::Key::CopiedPages, pages);
        GpuCensus::Add(GpuCensus::Key::ChangedPages, changed);
    };
    const auto unmark = [&](DAddr start, DAddr end) {
        if (uncommitted_gpu_modified_ranges.Intersects(start, end - start) ||
            (!owed_gap_ranges.Empty() && owed_gap_ranges.Intersects(start, end - start)) ||
            std::ranges::any_of(committed_gpu_modified_ranges, [&](const auto& ranges) {
                return ranges.Intersects(start, end - start);
            })) {
            return;
        }
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Unmark(PageCensus::Kind::AsyncDownload, start, end - start);
        }
        gpu_modified_ranges.Subtract(start, end - start);
    };
    if (Nx2Perf::DrawPrepStats() && !downloads.empty()) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::PopLands);
    }
    const Common::RangeSet<DAddr>& owed = pending_download_owed.front();
    CohDir::FeedStagePop(CohDir::Kind::BufCopy); // EDEN_NX2_COH_DIR: this batch lands now
    for (const auto& [copy, ticket] : downloads) {
        const DAddr device_addr = static_cast<DAddr>(copy.src_offset);
        const u64 dst_offset = copy.dst_offset - base_offset;
        const u8* read_mapped_memory = base + dst_offset;
        const auto land = [&](DAddr start, DAddr end) {
            if (census) [[unlikely]] {
                census_copy(start, end, &read_mapped_memory[start - device_addr]);
            }
            // Through WriteBackDownload, as the sync download paths: the 64-byte chunks with
            // collected CPU writes not applied yet keep the CPU's bytes.
            WriteBackDownload(start, &read_mapped_memory[start - device_addr], end - start, ticket, true);
        };
        // Only this entry's own pieces: those ClearDownload dropped stay with any later entry
        // that queued them again.
        owed.ForEachInRange(device_addr, copy.size, [&](DAddr start, DAddr end) {
            land(start, end);
            async_downloads.Subtract(start, end - start,
                                     [&](DAddr begin, DAddr stop) { unmark(begin, stop); });
        });
    }
    async_buffers_death_ring.emplace_back(*async_buffer);
    async_buffers.pop_front();
    pending_downloads.pop_front();
    pending_download_owed.pop_front();
    CohDir::FeedStageRetire(CohDir::Kind::BufCopy); // EDEN_NX2_COH_DIR
}

template <class P>
void BufferCache<P>::CensusProbe(DAddr page, PageCensus::Probe& out) {
    constexpr u64 size = PageCensus::PageSize;
    out.tracker_gpu = memory_tracker.IsRegionGpuModified(page, size);
    PageCensus::Probe::Mask gpu_bytes;
    gpu_modified_ranges.ForEachInRange(page, size, [&](DAddr start, DAddr end) {
        for (DAddr a = std::max(start, page); a < std::min<DAddr>(end, page + size); ++a) {
            gpu_bytes.set(a - page);
        }
    });
    out.gpu_range_bytes = static_cast<u32>(gpu_bytes.count());
    ForEachBufferInRange(page, size, [&](BufferId, Buffer& buffer) {
        if (out.found || buffer.CpuAddr() > page ||
            buffer.CpuAddr() + buffer.SizeBytes() < page + size) {
            return;
        }
        out.found = true;
        if constexpr (requires { buffer.HostReadbackMemory(); }) {
            const std::span<const u8> host = buffer.HostReadbackMemory();
            const u8* const guest = device_memory.template GetPointer<u8>(page);
            if (host.size() < buffer.Offset(page) + size || guest == nullptr) {
                return;
            }
            out.mapped = true;
            const u8* const data = host.data() + buffer.Offset(page);
            for (u64 i = 0; i < size; ++i) {
                if (gpu_bytes[i] && data[i] != guest[i]) {
                    out.diff.set(i);
                }
            }
            out.diff_bytes = static_cast<u32>(out.diff.count());
        }
    });
}

template <class P>
bool BufferCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    // One lookup instead of visiting every range inside (~4% of the GPU thread for title 1's
    // inline uploads once GPU-written ranges are no longer cleared by downloads).
    return gpu_modified_ranges.Intersects(addr, size);
}

template <class P>
bool BufferCache<P>::StorageBufferAliases(GPUVAddr descriptor, u32 cbuf_index,
                                          GPUVAddr target, u32 size,
                                          std::pair<GPUVAddr, u32>* binding_out,
                                          bool table_pointer) const {
    // Inside one 4 KiB block a translated start proves the whole range mapped.
    const bool descriptor_mapped =
        (WithinGpuBlock(descriptor, 16) && gpu_memory->GpuToCpuAddressWalked(descriptor)) ||
        gpu_memory->IsFullyMappedRange(descriptor, 16);
    if (!descriptor_mapped ||
        gpu_memory->IsMemoryDirty(descriptor, 16, VideoCommon::CacheType::BufferCache) ||
        GuestBuffersAlias(descriptor, 16, target, size)) return true;
    // The widest binding the descriptor can make, written or not: read-only bindings round up to
    // the page; a written table pointer keeps the 64 MiB cap, which is wider than a read-only one
    // when EDEN_NX2_TABLE_PTR_REACH_MIB sets less (graphics reach): then both are decoded.
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    Binding binding = StorageBufferBinding(descriptor, cbuf_index, false, native,
                                           {.table_pointer = table_pointer});
    if (table_pointer && native && Nx2TablePtr::reach[1] < 64_MiB) {
        const Binding written = StorageBufferBinding(descriptor, cbuf_index, true, native,
                                                     {.table_pointer = true});
        if (written.gpu_addr == binding.gpu_addr && written.size > binding.size) {
            binding = written;
        } else if (written.gpu_addr != binding.gpu_addr && written.size != 0) [[unlikely]] {
            return true; // not one range: unsure
        }
    }
    if (binding_out != nullptr) {
        *binding_out = {binding.gpu_addr, binding.size};
    }
    if (binding.gpu_addr == 0 || binding.size == 0) return false;
    if (Nx2Alias::StatsEnabled()) {
        const u32 bytes = binding.size;
        const size_t bucket = bytes <= 256 ? 0 : bytes <= 4_KiB ? 1 : bytes <= 64_KiB ? 2
            : bytes <= 1_MiB ? 3 : bytes < 8_MiB ? 4 : bytes == 8_MiB ? 5 : 6;
        ++guest_alias_stats.ssbo_sizes[bucket];
    }
    return GuestBuffersAlias(binding.gpu_addr, binding.size, target, size);
}

template <class P>
bool BufferCache<P>::GuestBuffersAlias(GPUVAddr source, u32 source_size,
                                       GPUVAddr target, u32 target_size) const {
    // The answer only depends on the page tables.
    const size_t memory_id = gpu_memory->GetID();
    const u64 generation = gpu_memory->MappingGeneration();
    // Multiplicative mixing: the XOR of shifted addresses put the ~40 pairs of a race into a
    // few of the 64 slots (2,200 conflict misses per frame).
    const u64 hash = (source * 0x9E3779B97F4A7C15ULL) ^ (target * 0xC2B2AE3D27D4EB4FULL) ^
                     (((u64{source_size} << 32) | target_size) * 0x165667B19E3779F9ULL) ^
                     u64{memory_id};
    // Two ways per set, most recently used first: in a direct-mapped table two pairs that
    // share a slot evict each other on every draw.
    const size_t set = (((hash ^ (hash >> 29)) >> 32) % (GuestAliasProofCount / 2)) * 2;
    const auto matches = [&](const GuestAliasProof& proof) {
        return proof.generation == generation && proof.memory_id == memory_id &&
               proof.source == source && proof.source_size == source_size &&
               proof.target == target && proof.target_size == target_size;
    };
    auto& proof = guest_alias_proofs[set];
    if (!matches(proof)) {
        std::swap(proof, guest_alias_proofs[set + 1]);
    }
    const bool stats = Nx2Alias::StatsEnabled();
    bool aliases;
    if (matches(proof)) {
        aliases = proof.aliases;
        if (stats) {
            ++guest_alias_stats.calls;
            ++guest_alias_stats.hits;
        }
    } else {
        if (stats) {
            ++guest_alias_stats.calls;
            const u64 key = Nx2Alias::KeyHash({memory_id, source, source_size, target, target_size});
            const auto [it, inserted] = guest_alias_stats.pairs.try_emplace(key, generation);
            if (inserted) {
                ++guest_alias_stats.miss_new;
            } else if (it->second != generation) {
                ++guest_alias_stats.miss_generation;
            } else {
                ++guest_alias_stats.miss_conflict;
            }
            it->second = generation;
            if (!WithinGpuBlock(source, source_size) || !WithinGpuBlock(target, target_size)) {
                guest_alias_stats.pages_walked_full += ((source & 0xFFF) + source_size + 0xFFF) >> 12;
                guest_alias_stats.pages_walked_full += ((target & 0xFFF) + target_size + 0xFFF) >> 12;
            }
        }
        aliases = GuestBuffersAliasSegments(source, source_size, target, target_size, memory_id,
                                            generation);
        proof = GuestAliasProof{
            .memory_id = memory_id,
            .generation = generation,
            .source = source,
            .target = target,
            .source_size = source_size,
            .target_size = target_size,
            .aliases = aliases,
        };
    }
    if (Nx2Alias::ShadowEnabled()) {
        const bool walked = GuestBuffersAliasUncached(source, source_size, target, target_size);
        ++guest_alias_stats.shadow_checks;
        if (walked != aliases && guest_alias_stats.shadow_mismatches++ < 16) {
            LOG_ERROR(HW_GPU,
                      "Alias shadow mismatch: source={:#x}+{:#x} target={:#x}+{:#x} "
                      "generation={} proven={} walked={}",
                      source, source_size, target, target_size, generation, aliases, walked);
        }
    }
    return aliases;
}

template <class P>
bool BufferCache<P>::GuestBuffersAliasSegments(GPUVAddr source, u32 source_size, GPUVAddr target,
                                               u32 target_size, size_t memory_id,
                                               u64 generation) const {
    // Two ranges inside 4 KiB blocks take GuestBuffersAliasUncached's own short path.
    if (WithinGpuBlock(source, source_size) && WithinGpuBlock(target, target_size)) {
        return GuestBuffersAliasUncached(source, source_size, target, target_size);
    }
    const bool stats = Nx2Alias::StatsEnabled();
    // Two ways per set, most recently used first (as guest_alias_proofs).
    const u64 hash = (source * 0x9E3779B97F4A7C15ULL) ^
                     ((u64{source_size} << 8 | u64{memory_id}) * 0xC2B2AE3D27D4EB4FULL);
    const size_t set = (((hash ^ (hash >> 29)) >> 32) % (GuestSourceSegmentCount / 2)) * 2;
    const auto matches = [&](const GuestSourceSegments& entry) {
        return entry.generation == generation && entry.memory_id == memory_id &&
               entry.source == source && entry.source_size == source_size;
    };
    auto& entry = guest_source_segments[set];
    if (!matches(entry)) {
        std::swap(entry, guest_source_segments[set + 1]);
    }
    if (matches(entry)) {
        if (stats) ++guest_alias_stats.segment_hits;
    } else {
        if (stats) {
            const u64 key = Nx2Alias::KeyHash({memory_id, source, source_size});
            const auto [it, inserted] = guest_alias_stats.sources.try_emplace(key, generation);
            if (inserted) {
                ++guest_alias_stats.segment_miss_new;
            } else if (it->second != generation) {
                ++guest_alias_stats.segment_miss_generation;
            } else {
                ++guest_alias_stats.segment_miss_conflict;
            }
            it->second = generation;
            guest_alias_stats.pages_walked += ((source & 0xFFF) + source_size + 0xFFF) >> 12;
        }
        // GuestBuffersAliasUncached's walk of the source, kept: any target aliases a source that
        // is not fully mapped or has a range without translation.
        entry.memory_id = memory_id;
        entry.generation = generation;
        entry.source = source;
        entry.source_size = source_size;
        entry.segments.clear();
        entry.aliases_any = !gpu_memory->IsFullyMappedRange(source, source_size);
        if (!entry.aliases_any) {
            for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(source, source_size)) {
                const auto physical = gpu_memory->GpuToCpuAddress(address);
                if (!physical) {
                    entry.aliases_any = true;
                    break;
                }
                entry.segments.emplace_back(*physical, bytes);
            }
        }
    }
    if (entry.aliases_any) return true;
    // The target (12 bytes of cbuf0) inside one 4 KiB block lies in one GPU page: a walked
    // translation proves it mapped as one segment.
    boost::container::small_vector<std::pair<DAddr, u64>, 4> target_segments;
    bool target_untranslated = false;
    const std::optional<DAddr> target_walked =
        WithinGpuBlock(target, target_size) ? gpu_memory->GpuToCpuAddressWalked(target)
                                            : std::nullopt;
    if (target_walked) {
        target_segments.emplace_back(*target_walked, target_size);
    } else {
        if (stats) guest_alias_stats.pages_walked += ((target & 0xFFF) + target_size + 0xFFF) >> 12;
        if (!gpu_memory->IsFullyMappedRange(target, target_size)) return true;
        for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(target, target_size)) {
            const auto physical = gpu_memory->GpuToCpuAddress(address);
            if (!physical) {
                target_untranslated = true;
                break;
            }
            target_segments.emplace_back(*physical, bytes);
        }
    }
    if (entry.segments.empty()) return false;
    if (target_untranslated) return true;
    for (const auto& [physical, bytes] : entry.segments) {
        for (const auto& [target_physical, target_bytes] : target_segments) {
            if (physical < target_physical + target_bytes && target_physical < physical + bytes) {
                return true;
            }
        }
    }
    return false;
}

template <class P>
void BufferCache<P>::LogGuestAliasStats(u64 frames) const {
    auto& st = guest_alias_stats;
    const u64 generation = gpu_memory != nullptr ? gpu_memory->MappingGeneration() : 0;
    const double f = static_cast<double>(frames);
    LOG_INFO(HW_GPU,
             "Alias proofs per frame: calls {:.1f} hits {:.1f} miss new/generation/conflict "
             "{:.1f}/{:.1f}/{:.1f}; unique pairs {} sources {}; segments hits {:.1f} miss "
             "new/generation/conflict {:.1f}/{:.1f}/{:.1f}; pages walked {:.1f} (full walk per pair "
             "miss: {:.1f}); mapping "
             "generation bumps {:.2f}; ssbo sizes <=256/4K/64K/1M/<8M/8M/>8M {}; shadow checks "
             "{} mismatches {}",
             st.calls / f, st.hits / f, st.miss_new / f, st.miss_generation / f,
             st.miss_conflict / f, st.pairs.size(), st.sources.size(), st.segment_hits / f,
             st.segment_miss_new / f, st.segment_miss_generation / f,
             st.segment_miss_conflict / f, st.pages_walked / f, st.pages_walked_full / f,
             st.last_generation != 0 ? (generation - st.last_generation) / f : 0.0,
             fmt::join(st.ssbo_sizes, "/"), st.shadow_checks, st.shadow_mismatches);
    const u64 mismatches = st.shadow_mismatches;
    const u64 checks = st.shadow_checks;
    st = GuestAliasStats{};
    // Shadow totals cover the whole run.
    st.shadow_mismatches = mismatches;
    st.shadow_checks = checks;
    st.last_generation = generation;
}

template <class P>
bool BufferCache<P>::GuestBuffersAliasUncached(GPUVAddr source, u32 source_size,
                                               GPUVAddr target, u32 target_size) const {
    // Ranges inside one 4 KiB block lie in one GPU page each (pages are at least that large):
    // when the walk sees both mapped, each is one segment translating linearly from its start,
    // so compare the device ranges without walking. Anything else takes the full walk.
    if (WithinGpuBlock(source, source_size) && WithinGpuBlock(target, target_size)) {
        const std::optional<DAddr> physical = gpu_memory->GpuToCpuAddressWalked(source);
        const std::optional<DAddr> target_physical = gpu_memory->GpuToCpuAddressWalked(target);
        if (physical && target_physical) {
            return *physical < *target_physical + target_size &&
                   *target_physical < *physical + source_size;
        }
    }
    if (!gpu_memory->IsFullyMappedRange(source, source_size) ||
        !gpu_memory->IsFullyMappedRange(target, target_size)) return true;
    const auto target_ranges = gpu_memory->GetSubmappedRange(target, target_size);
    for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(source, source_size)) {
        const auto physical = gpu_memory->GpuToCpuAddress(address);
        if (!physical) return true;
        for (const auto& [target_address, target_bytes] : target_ranges) {
            const auto target_physical = gpu_memory->GpuToCpuAddress(target_address);
            if (!target_physical || (*physical < *target_physical + target_bytes &&
                                     *target_physical < *physical + bytes)) return true;
        }
    }
    return false;
}

template <class P>
void BufferCache<P>::NoteCpuRead(DAddr addr, size_t size) {
    if (AsyncBufferDownloads()) {
        return;
    }
    size_t covered = 0;
    cpu_read_ranges.ForEachInRange(addr, size,
                                   [&](DAddr start, DAddr end) { covered += end - start; });
    if (covered >= size) {
        return;
    }
    cpu_read_ranges.Add(addr, size);
    if (Nx2Profile::Enabled()) {
        static u64 noted{};
        if ((++noted & 255) == 1) {
            LOG_INFO(HW_GPU, "CPU-read buffer pages noted: {} (latest {:#x})", noted, addr);
        }
    }
}

template <class P>
bool BufferCache<P>::IsRegionRegistered(DAddr addr, size_t size) {
    const DAddr end_addr = addr + size;
    const u64 page_end = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    for (u64 page = addr >> CACHING_PAGEBITS; page < page_end;) {
        const BufferId buffer_id = page_table[page];
        if (!buffer_id) {
            ++page;
            continue;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buf_start_addr = buffer.CpuAddr();
        const DAddr buf_end_addr = buf_start_addr + buffer.SizeBytes();
        if (buf_start_addr < end_addr && addr < buf_end_addr) {
            return true;
        }
        page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    }
    return false;
}

template <class P>
bool BufferCache<P>::IsRegionCpuModified(DAddr addr, size_t size) {
    return memory_tracker.IsRegionCpuModified(addr, size);
}

template <class P>
void BufferCache<P>::BindHostIndexBuffer() {
    if (skip_index_binding) {
        return;
    }
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Index};
    Buffer& buffer = slot_buffers[channel_state->index_buffer.buffer_id];
    TouchBuffer(buffer, channel_state->index_buffer.buffer_id);
    const u32 offset = buffer.Offset(channel_state->index_buffer.device_addr);
    const u32 size = channel_state->index_buffer.size;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const bool restart = maxwell3d->regs.primitive_restart.enabled != 0;
    if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        if (draw_state.index_buffer.format == Maxwell::IndexFormat::UnsignedByte &&
            draw_state.topology != Maxwell::PrimitiveTopology::Quads &&
            draw_state.topology != Maxwell::PrimitiveTopology::QuadStrip) {
            Nx2Perf::Add(Nx2Perf::Counter::U8DrawGuest);
            // CPU-current guest bytes are widened straight into the upload ring: no host buffer
            // sync and no Uint8Pass breaking the render pass. GPU-written ranges keep Uint8Pass.
            // The whole [0, first + count) range is widened since the draw reads from firstIndex.
            const DAddr device_addr = channel_state->index_buffer.device_addr;
            if (size != 0 && !current_draw_indirect &&
                draw_state.inline_index_draw_indexes.empty() &&
                !IsRegionGpuModified(device_addr, size) && !R1OwesInline(device_addr, size)) {
                R1NoteBypass(device_addr, size); // EDEN_NX2_COH_R1: the widening reads RAM
                Nx2Perf::Add(Nx2Perf::Counter::CcU8WidenBytes, size); // copycensus
                runtime.BindWidenedU8IndexBuffer(draw_state.topology, restart,
                                                 ImmediateBufferWithData(device_addr, size));
                return;
            }
        }
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            // perf-v031 P2, EDEN_NX2_QUAD_CPU=1|0 (default 1): the U8 branch's gates and read for
            // quads, expanded as QuadIndexedPass would (no compute pass breaking the render
            // pass). Only for first index 0: the pass adds first as a base but reads from element
            // 0, which the CPU path does not copy. Everything else keeps the pass.
            static const bool quad_cpu = [] {
                const char* const value = std::getenv("EDEN_NX2_QUAD_CPU");
                const bool on = value == nullptr || value[0] != '0';
                LOG_INFO(HW_GPU, "EDEN_NX2_QUAD_CPU: {}", on ? "on" : "off");
                return on;
            }();
            if (draw_state.base_index != 0) {
                Nx2Perf::Add(Nx2Perf::Counter::QuadBaseIndexNonzero);
            }
            if (quad_cpu) {
                const DAddr device_addr = channel_state->index_buffer.device_addr;
                const u32 count = draw_state.index_buffer.count;
                const u32 bytes = count * u32(draw_state.index_buffer.FormatSizeInBytes());
                Nx2Perf::Counter fallback;
                if (current_draw_indirect) {
                    fallback = Nx2Perf::Counter::QuadFbIndirect;
                } else if (!draw_state.inline_index_draw_indexes.empty()) {
                    fallback = Nx2Perf::Counter::QuadFbInline;
                } else if (draw_state.index_buffer.first != 0) {
                    fallback = Nx2Perf::Counter::QuadFbFirstNonzero;
                } else if (count < 4 || size < bytes) {
                    fallback = Nx2Perf::Counter::QuadFbShort;
                } else if (IsRegionGpuModified(device_addr, bytes)) {
                    fallback = Nx2Perf::Counter::QuadFbGpuModified;
                } else if (R1OwesInline(device_addr, bytes)) {
                    fallback = Nx2Perf::Counter::QuadFbR1;
                } else if (IsDirectWritePending(device_addr, bytes)) {
                    // The read below would wait for that GPU write; the pass stays GPU-ordered.
                    fallback = Nx2Perf::Counter::QuadFbDirectPending;
                } else {
                    const Nx2Perf::ScopedNs quad_ns{Nx2Perf::Counter::QuadCpuNs, Nx2Perf::enabled};
                    R1NoteBypass(device_addr, bytes); // EDEN_NX2_COH_R1: the expansion reads RAM
                    Nx2Perf::Add(Nx2Perf::Counter::CcQuadExpandBytes, bytes); // copycensus
                    runtime.BindExpandedQuadIndexBuffer(
                        draw_state.index_buffer.format,
                        draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip,
                        ImmediateBufferWithData(device_addr, bytes));
                    return;
                }
                Nx2Perf::Add(fallback);
            }
        }
    }
    if (draw_state.inline_index_draw_indexes.empty()) {
        bool synced = false;
        if constexpr (!IS_OPENGL && !HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
            if (const auto direct = ResolveDirectGeometry(channel_state->index_buffer.device_addr,
                                                          size)) [[unlikely]] {
                runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format,
                                        draw_state.index_buffer.first,
                                        draw_state.index_buffer.count, direct->first,
                                        direct->second, size, restart);
                Nx2Perf::Add(Nx2Perf::Counter::DirectIndexBindings);
                return;
            }
            if (const auto shadow = TryShadowBinding(channel_state->index_buffer.buffer_id,
                                                     channel_state->index_buffer.device_addr,
                                                     size, false, false, synced)) {
                runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format,
                                        draw_state.index_buffer.first,
                                        draw_state.index_buffer.count, shadow->buffer,
                                        static_cast<u32>(shadow->offset), size, restart);
                return;
            }
        }
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, channel_state->index_buffer.device_addr, size);
        }
    } else {
        Nx2Perf::Add(Nx2Perf::Counter::Uploads);
        Nx2Perf::Add(Nx2Perf::Counter::UploadBytes, size);
        Nx2Perf::UploadSiteScope inline_site{Nx2Perf::UploadSite::Inline};
        Nx2Perf::AddUploadSiteBytes(size); // copycensus
        if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
            const std::array<BufferCopy, 1> direct{{BufferCopy{.src_offset = 0, .dst_offset = 0, .size = size}}};
            if (u8* const mapped = DirectWritePointer(buffer, direct)) {
                std::memcpy(mapped, draw_state.inline_index_draw_indexes.data(), size);
                Nx2Perf::Add(Nx2Perf::Counter::UploadDirect);
                Nx2Perf::Add(Nx2Perf::Counter::UploadDirectBytes, size);
            } else {
                auto upload_staging = runtime.UploadStagingBuffer(size);
                std::array<BufferCopy, 1> copies{{BufferCopy{.src_offset = upload_staging.offset, .dst_offset = 0, .size = size}}};
                std::memcpy(upload_staging.mapped_span.data(), draw_state.inline_index_draw_indexes.data(), size);
                runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, Nx2Perf::BreakReason::Upload);
                if constexpr (!IS_OPENGL) {
                    buffer.MarkPendingTransfer(0, size, Buffer::PendingUpload | Buffer::PendingInMain);
                }
            }
        } else {
            buffer.ImmediateUpload(0, draw_state.inline_index_draw_indexes);
        }
    }
    if constexpr (HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const u32 new_offset = offset + draw_state.index_buffer.first * u32(draw_state.index_buffer.FormatSizeInBytes());
        runtime.BindIndexBuffer(buffer, new_offset, size);
    } else {
        buffer.MarkUsage(offset, size, false);
        runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format, draw_state.index_buffer.first, draw_state.index_buffer.count, buffer, offset, size, restart);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size,
                                          u32 stride) {
    if constexpr (IS_OPENGL) {
        runtime.BindVertexBuffer(index, buffer, offset, size, stride);
    } else {
        runtime.BindVertexBuffer(index, buffer.Handle(), offset, size, stride);
    }
}

template <class P>
Binding& BufferCache<P>::VertexBufferSlot(u32 index) {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
const Binding& BufferCache<P>::VertexBufferSlot(u32 index) const {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
void BufferCache<P>::UpdateVertexBufferSlot(u32 index, const Binding& binding) {
    Binding& slot = VertexBufferSlot(index);
    if (slot.device_addr != binding.device_addr || slot.size != binding.size) {
        ++vertex_buffers_serial;
    }
    slot = binding;
    if (binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
        enabled_vertex_buffers_mask |= (1u << index);
    } else {
        enabled_vertex_buffers_mask &= ~(1u << index);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Vertex};

#ifdef __ANDROID__
    const bool use_optimized_vertex_buffers = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool use_optimized_vertex_buffers = true;
#endif

    if (use_optimized_vertex_buffers) {
        auto& flags = maxwell3d->dirty.flags;
        u32 enabled_mask = enabled_vertex_buffers_mask;
        HostBindings<Buffer> bindings{};
        u32 last_index = (std::numeric_limits<u32>::max)();
        const auto flush_bindings = [&]() {
            if (bindings.buffers.empty()) {
                return;
            }
            bindings.max_index = bindings.min_index + static_cast<u32>(bindings.buffers.size());
            runtime.BindVertexBuffers(bindings);
            bindings = HostBindings<Buffer>{};
            last_index = (std::numeric_limits<u32>::max)();
        };
        while (enabled_mask != 0) {
            const u32 index = std::countr_zero(enabled_mask);
            enabled_mask &= (enabled_mask - 1);
            const Binding& binding = VertexBufferSlot(index);
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            bool synced = false;
            if constexpr (!IS_OPENGL) {
                if (const auto direct = ResolveDirectGeometry(binding.device_addr, binding.size))
                    [[unlikely]] {
                    flush_bindings();
                    runtime.BindVertexBuffer(index, direct->first, direct->second, binding.size,
                                             maxwell3d->regs.vertex_streams[index].stride);
                    Nx2Perf::Add(Nx2Perf::Counter::DirectVertexBindings);
                    // Every draw binds it again: its class R note is for the work recorded then.
                    flags[Dirty::VertexBuffer0 + index] = true;
                    continue;
                }
                if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr,
                                                         binding.size, false, false, synced)) {
                    flush_bindings();
                    runtime.BindVertexBuffer(index, shadow->buffer,
                                             static_cast<u32>(shadow->offset), binding.size,
                                             maxwell3d->regs.vertex_streams[index].stride);
                    // The next draw must bind again: the cached buffer, or a newer snapshot.
                    flags[Dirty::VertexBuffer0 + index] = true;
                    continue;
                }
            }
            if (!synced) {
                const ReadOnlySync read_only_sync{sync_read_only, true};
                SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            }
            if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
                LOG_INFO(HW_GPU, "DT p={} VB idx={} daddr={:#x} size={:#x} stride={} gpu_mod={} divisor={}",
                         Core::g_nx2_present_count.load(), index, binding.device_addr, binding.size,
                         maxwell3d->regs.vertex_streams[index].stride,
                         IsRegionGpuModified(binding.device_addr, binding.size),
                         maxwell3d->regs.vertex_stream_instances.IsInstancingEnabled(index));
                if (Nx2Watch::Enabled()) Nx2Watch::Add(binding.device_addr, binding.size, binding.device_addr);
            }
            if (!flags[Dirty::VertexBuffer0 + index]) {
                flush_bindings();
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;
            const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
            const u32 offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, binding.size, false);
            if constexpr (!IS_OPENGL) {
                buffer.NoteVertexBind(offset, binding.size); // EDEN_NX2_RP_KEEP_UPLOAD
            }
            if (!bindings.buffers.empty() && index != last_index + 1) {
                flush_bindings();
            }
            if (bindings.buffers.empty()) {
                bindings.min_index = index;
            }
            bindings.buffers.push_back(&buffer);
            bindings.offsets.push_back(offset);
            bindings.sizes.push_back(binding.size);
            bindings.strides.push_back(stride);
            last_index = index;
        }
        flush_bindings();
    } else {
        HostBindings<typename P::Buffer> host_bindings;
        bool any_valid{false};
        auto& flags = maxwell3d->dirty.flags;
        for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
            const Binding& binding = channel_state->vertex_buffers[index];
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            if (!flags[Dirty::VertexBuffer0 + index]) {
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;

            host_bindings.min_index = (std::min)(host_bindings.min_index, index);
            host_bindings.max_index = (std::max)(host_bindings.max_index, index);
            any_valid = true;
        }

        if (any_valid) {
            host_bindings.max_index++;
            for (u32 index = host_bindings.min_index; index < host_bindings.max_index; index++) {
                flags[Dirty::VertexBuffer0 + index] = false;

                const Binding& binding = channel_state->vertex_buffers[index];
                Buffer& buffer = slot_buffers[binding.buffer_id];

                const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
                const u32 offset = buffer.Offset(binding.device_addr);
                buffer.MarkUsage(offset, binding.size, false);
                if constexpr (!IS_OPENGL) {
                    buffer.NoteVertexBind(offset, binding.size); // EDEN_NX2_RP_KEEP_UPLOAD
                }

                host_bindings.buffers.push_back(&buffer);
                host_bindings.offsets.push_back(offset);
                host_bindings.sizes.push_back(binding.size);
                host_bindings.strides.push_back(stride);
            }
            runtime.BindVertexBuffers(host_bindings);
        }
    }
}

template <class P>
void BufferCache<P>::BindHostDrawIndirectBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Indirect};
    const auto bind_buffer = [this](const Binding& binding) {
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const ReadOnlySync read_only_sync{sync_read_only, true};
        SynchronizeBuffer(buffer, binding.device_addr, binding.size);
        buffer.MarkUsage(buffer.Offset(binding.device_addr), binding.size, false);
    };
    if (current_draw_indirect->include_count) {
        bind_buffer(channel_state->count_buffer_binding);
    }
    bind_buffer(channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffers(size_t stage) {
    u32 dirty = ~0U;
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        dirty = std::exchange(channel_state->dirty_uniform_buffers[stage], 0);
    }
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        const bool needs_bind = ((dirty >> index) & 1) != 0;
        BindHostGraphicsUniformBuffer(stage, index, binding_index, needs_bind);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            ++binding_index;
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::UboGfx};
    ++channel_state->uniform_cache_shots[0];
    if (Nx2Perf::DrawPrepStats()) {
        Nx2Perf::Add(Nx2Perf::Counter::DpUboBinds);
    }
    const Binding& binding = channel_state->uniform_buffers[stage][index];
    // Banks 24-31 (the root tables) are read from bank 17, which such games do not bind.
    using RootTables = Tegra::Engines::Maxwell3D::RootTables;
    if (index == RootTables::Bank &&
        !maxwell3d->state.shader_stages[stage].const_buffers[index].enabled &&
        maxwell3d->root_tables.loaded &&
        (*channel_state->uniform_buffer_sizes)[stage][index] != 0 && Nx2RootTables::on) {
        return BindRootTableUniform(stage, binding_index);
    }
    const DAddr device_addr = binding.device_addr;
    const u32 size = (std::min)(binding.size, (*channel_state->uniform_buffer_sizes)[stage][index]);
    if constexpr (!IS_OPENGL) {
        // EDEN_NX2_UBO_TAGS: the slot's ring slice again, when the front tagged no change of its
        // bytes since they were last compared or copied here. That was on the stream path below
        // with the range not GPU-modified, and it still is not (a GPU write over it is a packet
        // the front tags the slot for): the bytes are the ones any path below would bind. The
        // buffer's LRU touch is left to the slot's first use of a command list or command
        // buffer, which never takes this path.
        if (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off &&
            !Core::g_nx2_trace_draw.load(std::memory_order_relaxed) &&
            runtime.BindCleanUniform(device_memory, stage, index, device_addr, size)) {
            channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
            channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
            return;
        }
        // Graphics uniform buffers over pending direct writes still wait (no copy inside a
        // render pass): counted with the perf trigger.
        if (Nx2Perf::enabled && DeferPointers() &&
            Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) &&
            runtime.Direct().WritePending(device_addr, size)) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::UboPendingGraphics);
        }
    }
    Buffer& buffer = slot_buffers[binding.buffer_id];
    TouchBuffer(buffer, binding.buffer_id);
    const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
    const u32 offset = has_host_buffer ? buffer.Offset(device_addr) : 0;
    const bool needs_alignment_stream = [&]() {
        if constexpr (IS_OPENGL) {
            return false;
        } else {
            if (!has_host_buffer) {
                return false;
            }
            const u32 alignment = runtime.GetUniformBufferAlignment();
            return alignment > 1 && (offset % alignment) != 0;
        }
    }();
    const bool use_fast_buffer = needs_alignment_stream
        || (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size
            && !memory_tracker.IsRegionGpuModified(device_addr, size));
    if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        LOG_INFO(HW_GPU, "DT p={} UBO stage={} idx={} daddr={:#x} size={:#x} off={:#x} align_stream={} fast={} gpu_mod={}",
                 Core::g_nx2_present_count.load(), stage, index, device_addr, size, offset,
                 needs_alignment_stream, use_fast_buffer,
                 has_host_buffer && memory_tracker.IsRegionGpuModified(device_addr, size));
        if (Nx2Watch::Enabled()) Nx2Watch::Add(device_addr, size, device_addr);
    }
    if (use_fast_buffer) {
        if (needs_alignment_stream && GpuCensus::gap_probe_on) [[unlikely]] {
            // The stream copies guest memory without the GPU-modified check (the dlpages
            // tripwire, gc_dlp_unsafe_read_gap_pages_ubo).
            GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Ubo, device_addr, size,
                                      __builtin_return_address(0));
        }
        if constexpr (IS_OPENGL) {
            if (runtime.HasFastBufferSubData()) {
                // Fast path for Nvidia
                const bool should_fast_bind =
                    !HasFastUniformBufferBound(stage, binding_index) ||
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
                if (should_fast_bind) {
                    // We only have to bind when the currently bound buffer is not the fast version
                    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
                    runtime.BindFastUniformBuffer(stage, binding_index, size);
                }
                const auto span = ImmediateBufferWithData(device_addr, size);
                runtime.PushFastUniformBuffer(stage, binding_index, span);
                return;
            }
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        if (Nx2Perf::DrawPrepStats()) {
            CountFastUniformBuffer(stage, index, device_addr, size);
        }
        // Stream buffer path to avoid stalling on non-Nvidia drivers or Vulkan
        if constexpr (!IS_OPENGL) {
            // A misaligned slot is streamed whatever the cache holds: over GPU-modified memory
            // the bytes read are not the slot's for good (the download lands later). Only
            // looked up with EDEN_NX2_UBO_TAGS (without it the answer is not used).
            const bool may_untag =
                !needs_alignment_stream || (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off &&
                                            !memory_tracker.IsRegionGpuModified(device_addr, size));
            if (runtime.BindSmallUniformReusing(device_memory, stage, index, device_addr, size,
                                                may_untag)) {
                return;
            }
        }
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        Nx2Perf::Add(Nx2Perf::Counter::CcUboStream); // copycensus
        Nx2Perf::Add(Nx2Perf::Counter::CcUboStreamBytes, size);
        return;
    }
    bool synced = false;
    if constexpr (!IS_OPENGL) {
        if (const auto shadow =
                TryShadowBinding(binding.buffer_id, device_addr, size, false, false, synced)) {
            channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
            channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
            runtime.BindShadowBuffer(*shadow, size);
            if (Nx2Perf::DrawPrepStats()) {
                Nx2Perf::Add(Nx2Perf::Counter::DpUboShadow);
            }
            return;
        }
    }
    if (Nx2Perf::DrawPrepStats()) {
        Nx2Perf::Add(Nx2Perf::Counter::DpUboClassic);
    }
    // Classic cached path
    const ReadOnlySync read_only_sync{sync_read_only, true};
    if (synced || SynchronizeBuffer(buffer, device_addr, size)) {
        ++channel_state->uniform_cache_hits[0];
    }
    // Skip binding if it's not needed and if the bound buffer is not the fast version
    // This exists to avoid instances where the fast buffer is bound and a GPU write happens
    needs_bind |= HasFastUniformBufferBound(stage, binding_index);
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        needs_bind |= channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
    }
    if (!needs_bind) {
        return;
    }
    if constexpr (IS_OPENGL) {
        // Mark the index as dirty if offset doesn't match
        const bool is_copy_bind = offset != 0 && !runtime.SupportsNonZeroUniformOffset();
        channel_state->dirty_uniform_buffers[stage] |= (is_copy_bind ? 1U : 0U) << index;
    }
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    }
    buffer.MarkUsage(offset, size, false);
    if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
        runtime.BindUniformBuffer(stage, binding_index, buffer, offset, size);
    } else {
        runtime.BindUniformBuffer(buffer, offset, size);
    }
    channel_state->fast_bound_uniform_buffers[stage] &= ~(1u << binding_index);
}

template <class P>
void BufferCache<P>::BindRootTableUniform(size_t stage, u32 binding_index) {
    using RootTables = Tegra::Engines::Maxwell3D::RootTables;
    const auto& tables = maxwell3d->root_tables;
    // The size the shaders read; past the tables it reads zeros.
    const u32 size = (*channel_state->uniform_buffer_sizes)[stage][RootTables::Bank];
    const std::span<const u8> bytes{reinterpret_cast<const u8*>(tables.words.data()),
                                    sizeof(tables.words)};
    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    if constexpr (IS_OPENGL) {
        const u32 copied = (std::min)(size, static_cast<u32>(bytes.size()));
        runtime.BindFastUniformBuffer(stage, binding_index, copied);
        runtime.PushFastUniformBuffer(stage, binding_index, bytes.first(copied));
    } else {
        runtime.BindRootTableUniform(stage, bytes, size, tables.version);
    }
}

template <class P>
void BufferCache<P>::CountFastUniformBuffer(size_t stage, u32 index, DAddr device_addr, u32 size) {
    using Nx2Perf::Counter;
    Nx2Perf::Add(Counter::DpUboFast);
    Nx2Perf::Add(Counter::DpUboFastBytes, size);
    if (!memory_tracker.IsRegionCpuModified(device_addr, size)) {
        Nx2Perf::Add(Counter::DpUboFastCpuClean);
    }
    if (size > DEFAULT_SKIP_CACHE_SIZE) {
        return;
    }
    if (!uniform_copy_stats) {
        uniform_copy_stats = std::make_unique<
            std::array<std::array<UniformCopyStat, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>>();
    }
    UniformCopyStat& slot = (*uniform_copy_stats)[stage][index];
    std::array<u8, DEFAULT_SKIP_CACHE_SIZE> bytes;
    device_memory.ReadBlockUnsafe(device_addr, bytes.data(), size);
    u64 tick{};
    if constexpr (requires { runtime.CurrentTick(); }) {
        tick = runtime.CurrentTick();
    }
    if (slot.device_addr == device_addr && slot.size == size) {
        Nx2Perf::Add(Counter::DpUboFastSameAddr);
        if (std::memcmp(slot.bytes.data(), bytes.data(), size) == 0) {
            Nx2Perf::Add(Counter::DpUboFastSame);
            if (slot.tick == tick) {
                Nx2Perf::Add(Counter::DpUboFastSameTick);
            }
        }
    }
    slot.device_addr = device_addr;
    slot.size = size;
    slot.tick = tick;
    std::memcpy(slot.bytes.data(), bytes.data(), size);
}

template <class P>
void BufferCache<P>::NoteSsboBind(u32 stage, u32 index, GPUVAddr pointer, u64 size_word,
                                  bool is_written) {
    if (!ssbo_resolve_stats) {
        ssbo_resolve_stats = std::make_unique<
            std::array<std::array<SsboResolveStat, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>>();
    }
    SsboResolveStat& slot = (*ssbo_resolve_stats)[stage][index];
    slot.pointer = pointer;
    slot.size_word = size_word;
    slot.written = is_written;
}

template <class P>
typename BufferCache<P>::SsboGenerations BufferCache<P>::SsboGenerationsNow() const {
    return {
        .gpu = gpu_memory->MappingGeneration(),
        .device = device_memory.MappingGeneration(),
        .direct = Nx2Perf::direct_state_gen.load(std::memory_order_acquire),
    };
}

template <class P>
void BufferCache<P>::NoteSsboResolve(const Binding& binding, u32 stage, u32 index, bool direct,
                                     const SsboGenerations& generations) {
    if (!ssbo_resolve_stats || binding.device_addr == 0 || binding.size == 0) {
        return;
    }
    using Nx2Perf::Counter;
    static_assert(static_cast<u32>(Counter::SsboBindCsDemotedValid) -
                      static_cast<u32>(Counter::SsboBindGfxDirectResolved) ==
                  11);
    // Resolved, same, valid: graphics direct, graphics demoted, compute direct, compute demoted.
    const u32 first = static_cast<u32>(Counter::SsboBindGfxDirectResolved) +
                      (stage == StorageBindingSite::Compute ? 6 : 0) + (direct ? 0 : 3);
    SsboResolveStat& slot = (*ssbo_resolve_stats)[stage][index];
    const size_t gpu_id = gpu_memory->GetID();
    const u64 gpu_generation = generations.gpu;
    const u64 device_generation = generations.device;
    const u64 direct_generation = generations.direct;
    Nx2Perf::Add(static_cast<Counter>(first));
    if (slot.resolved && slot.pointer == slot.last_pointer &&
        slot.size_word == slot.last_size_word && slot.written == slot.last_written) {
        Nx2Perf::Add(static_cast<Counter>(first + 1));
        if (slot.gpu_id == gpu_id && slot.gpu_generation == gpu_generation &&
            slot.device_generation == device_generation &&
            slot.direct_generation == direct_generation) {
            Nx2Perf::Add(static_cast<Counter>(first + 2));
        }
    }
    slot.last_pointer = slot.pointer;
    slot.last_size_word = slot.size_word;
    slot.last_written = slot.written;
    slot.resolved = true;
    slot.gpu_id = gpu_id;
    slot.gpu_generation = gpu_generation;
    slot.device_generation = device_generation;
    slot.direct_generation = direct_generation;
}

template <class P>
void BufferCache<P>::ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                              std::vector<MultiRangeSegment>& pool) {
    binding.segment_first = 0;
    binding.segment_count = 0;
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.gpu_addr == 0 || binding.size == 0) {
            return;
        }
        if (WithinGpuBlock(binding.gpu_addr, binding.size)) {
            return; // One page: never more than one segment
        }
        const bool sparse_written = is_written && !runtime.PrefersSparseSources();
        if (sparse_written && !Nx2Perf::enabled) {
            return;
        }
        // Mapped onto one run of device addresses: the segment walk (GetSubmappedRange, the same
        // page walk) finds one segment, and one is no multi-range. MaxContinuousRange keeps its
        // walks' answers and runs per page table generation; the lookup walked each new size.
        if (gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) >= binding.size) {
            Nx2Perf::Add(Nx2Perf::Counter::RangeFastpath);
            virtual_ranges.ApplyPendingUnmaps();
            return;
        }
        const bool compute = &pool == &compute_segments;
        if (sparse_written) {
            const VirtualSegments* found =
                virtual_ranges.Query(*gpu_memory, binding.gpu_addr, binding.size, compute);
            if (found && found->size() >= 2) {
                Nx2Perf::Add(Nx2Perf::Counter::MultiRangeWrittenFallback);
            }
            return;
        }
        const VirtualSegments* found =
            virtual_ranges.Query(*gpu_memory, binding.gpu_addr, binding.size, compute);
        if (!found || found->size() < 2) {
            return;
        }
        const VirtualSegments segments = *found;
        const u32 first = static_cast<u32>(pool.size());
        const bool prefer_sparse = runtime.PrefersSparseSources();
        for (const VirtualSegment& segment : segments) {
            const BufferId buffer_id =
                FindBuffer(segment.device_addr, segment.size, prefer_sparse);
            if (!buffer_id) {
                pool.resize(first);
                return;
            }
            pool.push_back(MultiRangeSegment{
                .buffer_id = buffer_id,
                .device_addr = segment.device_addr,
                .size = segment.size,
            });
        }
        binding.segment_first = first;
        binding.segment_count = static_cast<u32>(segments.size());
    }
}

template <class P>
bool BufferCache<P>::BindMultiRangeStorage(const Binding& binding, bool is_written,
                                           std::span<const MultiRangeSegment> pool) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.segment_count < 2) {
            return false;
        }
        if (binding.segment_first + binding.segment_count > pool.size()) {
            return false;
        }
        const u64 key = (static_cast<u64>(gpu_memory->GetID()) << 48) ^ binding.gpu_addr;
        runtime.ResetMultiRange();
        ro_shadow_binding_size = binding.size;
        SCOPE_EXIT {
            ro_shadow_binding_size = 0;
        };
        for (u32 index = 0; index < binding.segment_count; ++index) {
            const MultiRangeSegment& segment = pool[binding.segment_first + index];
            Buffer& buffer = slot_buffers[segment.buffer_id];
            TouchBuffer(buffer, segment.buffer_id);
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            SynchronizeBuffer(buffer, segment.device_addr, segment.size);
            const u32 offset = buffer.Offset(segment.device_addr);
            buffer.MarkUsage(offset, segment.size, false);
            if (is_written) {
                coh_bind_source = binding.size_source; // EDEN_NX2_COH: the binding's reach class
                coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
                MarkWrittenBuffer(segment.buffer_id, segment.device_addr, segment.size);
            }
            runtime.PushMultiRangeSource(buffer, offset, segment.size);
        }
        runtime.InvalidateMultiRange(key);
        const bool bound = runtime.BindMultiRangeStorageBuffer(key, is_written);
        if (bound && is_written) {
            // Counted once bound: a refused written one is counted by its single-range path.
            for (u32 index = 0; index < binding.segment_count; ++index) {
                NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteMultiRange,
                                   pool[binding.segment_first + index].size);
            }
        }
        return bound;
    } else {
        return false;
    }
}

template <class P>
void BufferCache<P>::BindHostGraphicsStorageBuffers(size_t stage) {
    nx2_mark_stage = static_cast<u32>(stage);
    SCOPE_EXIT {
        nx2_mark_stage = ~0U;
    };
    u32 binding_index = 0;
    auto& host_bases = storage_host_bases[stage];
    host_bases.fill(0);
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        const Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        // Every bound range starts at the binding's (aligned) address.
        host_bases[index] = static_cast<u32>(binding.gpu_addr);
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Use(PageCensus::Kind::SsboGfx, static_cast<u32>(stage), index,
                            binding.device_addr, binding.size, is_written);
        }
        Nx2Perf::UploadSiteScope upload_site{is_written ? Nx2Perf::UploadSite::SsboRw
                                                        : Nx2Perf::UploadSite::SsboRo};
        CountStorageRoute(binding, is_written); // copycensus
        if constexpr (!IS_OPENGL) {
            // EDEN_NX2_DEP_CENSUS: a guessed (native) size's provable reach, as compute's
            if (runtime.DepCensusCapture() && binding.native) [[unlikely]] {
                runtime.SetDispatchReach(binding.deferred
                                             ? std::nullopt
                                             : ProvableWriterReach(binding,
                                                                   static_cast<u32>(stage), index,
                                                                   is_written));
                runtime.SetDispatchDevice(binding.device_addr); // (the witness's candidates)
            }
        }
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (binding.direct) {
                // Consumes the admission routing made (TryDirectStorage).
                if (!BindDirectStorage(binding, is_written, static_cast<u32>(stage), index,
                                       direct_admissions[stage][index],
                                       deferred_pointers[stage][index])) {
                    runtime.BindStorageBuffer(slot_buffers[NULL_BUFFER_ID], 0, 0, false);
                }
                return;
            }
        }
        // ssbo_resolve_gfx_demoted_bind_*: the host bind of a timed demoted resolve.
        const bool timed_bind = ((ssbo_resolve_demoted_binds[stage] >> index) & 1) != 0;
#ifdef NX2_COH_DIAG
        L5::Binding l5_bind{timed_bind, false, is_written};
#endif
        const u64 bind_start = timed_bind ? Nx2Perf::CsNowNs() : 0;
        SCOPE_EXIT {
            if (timed_bind) [[unlikely]] {
                ssbo_resolve_demoted_binds[stage] &= ~(u64{1} << index);
                Nx2Perf::Add(Nx2Perf::Counter::SsboResolveGfxDemotedBindN);
                Nx2Perf::Add(Nx2Perf::Counter::SsboResolveGfxDemotedBindNs,
                             Nx2Perf::CsNowNs() - bind_start);
            }
        };
        // EDEN_NX2_LC_STATS: lc_gfx_leg_bind_* (this legacy bind), lc_gfx_leg_sync_* (its sync
        // part, by whether anything was uploaded).
        const bool lc_stats = Nx2Perf::LcStats();
        const u64 lc_bind_start = lc_stats ? Nx2Perf::CsNowNs() : 0;
        SCOPE_EXIT {
            if (lc_stats) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::LcGfxLegBindN);
                Nx2Perf::Add(Nx2Perf::Counter::LcGfxLegBindNs, Nx2Perf::CsNowNs() - lc_bind_start);
            }
        };
        const auto lc_sync_done = [](u64 start, bool clean) {
            Nx2Perf::Add(clean ? Nx2Perf::Counter::LcGfxLegSyncCleanN
                               : Nx2Perf::Counter::LcGfxLegSyncDirtyN);
            Nx2Perf::Add(clean ? Nx2Perf::Counter::LcGfxLegSyncCleanNs
                               : Nx2Perf::Counter::LcGfxLegSyncDirtyNs,
                         Nx2Perf::CsNowNs() - start);
        };
        if (BindMultiRangeStorage(binding, is_written, graphics_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        const u64 lc_sync_start = lc_stats ? Nx2Perf::CsNowNs() : 0;
        // EDEN_NX2_COH_R1: this binding's reach class for its repair
        Coh::t_sync_reach = {binding.device_addr, size,
                             binding.size_source >= static_cast<u8>(SizeSource::Guess8M)};
        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     is_written, false, synced)) {
                if (lc_stats) [[unlikely]] {
                    lc_sync_done(lc_sync_start, false);
                }
                runtime.BindShadowBuffer(*shadow, size);
                return;
            }
        }
        // A shadow writer whose lease is refused takes the legacy written path.
        const bool writeback =
            binding.writeback &&
            BindShadowWriter(buffer, binding,
                             binding.written_size != 0 ? (std::min)(binding.written_size, size)
                                                       : size);
        bool lc_clean = synced && !writeback;
        if (!writeback && !synced) {
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            lc_clean = SynchronizeBuffer(buffer, binding.device_addr, size);
        }
        if (lc_stats) [[unlikely]] {
            lc_sync_done(lc_sync_start, lc_clean);
            LcSlotKey& last = lc_slot_keys[stage][index];
            const LcSlotKey key{binding.device_addr, size, binding.buffer_id};
            if (lc_clean && !is_written && last == key) {
                Nx2Perf::Add(Nx2Perf::Counter::LcGfxLegRoCleanSame);
            }
            last = key;
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        buffer.MarkUsage(offset, size, false);

        if (is_written && !writeback) {
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteStorage, (binding.written_size != 0 ? binding.written_size : size));
            coh_bind_source = binding.size_source; // EDEN_NX2_COH: the reach class
            coh_bind_bounded = binding.written_size != 0;
            coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr,
                              binding.written_size != 0 ? binding.written_size : size);
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindStorageBuffer(stage, binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsTextureBuffers(size_t stage) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::TexBuf};
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->texture_buffers[stage][index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        const bool is_written = ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0;
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Use(PageCensus::Kind::TexBufGfx, static_cast<u32>(stage), index,
                            binding.device_addr, size, is_written);
        }
        const ReadOnlySync read_only_sync{sync_read_only, !is_written};
        SynchronizeBuffer(buffer, binding.device_addr, size);

        if (is_written) {
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTexel, size);
            coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size, false);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_texture_buffers[stage] >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    HostBindings<typename P::Buffer> host_bindings;
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        const Binding& binding = channel_state->transform_feedback_buffers[index];
        const auto& control = maxwell3d->regs.transform_feedback.controls[index];
        const bool has_layout = control.varying_count != 0 || control.stride != 0;

        Buffer* host_buffer = &slot_buffers[NULL_BUFFER_ID];
        u32 offset = 0;
        u32 size = 0;

        if (has_layout && binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            size = binding.size;
            if (PageCensus::On()) [[unlikely]] {
                PageCensus::Use(PageCensus::Kind::Xfb, 0, index, binding.device_addr, size, true);
            }
            SynchronizeBuffer(buffer, binding.device_addr, size);
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTfb, size);
            coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
            offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, size, false);
            host_buffer = &buffer;
        }

        host_bindings.buffers.push_back(host_buffer);
        host_bindings.offsets.push_back(offset);
        host_bindings.sizes.push_back(size);
    }
    runtime.BindTransformFeedbackBuffers(host_bindings);
}

template <class P>
void BufferCache<P>::BindHostComputeUniformBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::UboCompute};
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        // Mark all uniform buffers as dirty
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->fast_bound_uniform_buffers.fill(0);
    }
    u32 binding_index = 0;
    compute_uniform_views.fill({});
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        const Binding& binding = channel_state->compute_uniform_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size =
            (std::min)(binding.size, (*channel_state->compute_uniform_buffer_sizes)[index]);
        ComputeUniformView& view = compute_uniform_views[index];
        view = {.bytes = nullptr, .cached = false, .device_addr = binding.device_addr,
                .size = size, .buffer_id = binding.buffer_id};
        if constexpr (!IS_OPENGL && !NEEDS_BIND_UNIFORM_INDEX) {
            if (BindSnapshotUniform(binding.device_addr, size, binding_index, view.bytes))
                [[unlikely]] {
                return;
            }
        }
        const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
        const u32 offset = has_host_buffer ? buffer.Offset(binding.device_addr) : 0;
        const bool needs_alignment_stream = [&]() {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                if (!has_host_buffer) {
                    return false;
                }
                const u32 alignment = runtime.GetUniformBufferAlignment();
                return alignment > 1 && (offset % alignment) != 0;
            }
        }();
        // Small buffers the GPU has not written are streamed, as graphics ones are: synchronizing
        // them made every dispatch re-protect pages an inline upload had just unprotected (two
        // VirtualProtect calls per dispatch, ~4,000 dispatches a second in title 1).
        const bool use_fast_buffer =
            needs_alignment_stream ||
            (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size &&
             !memory_tracker.IsRegionGpuModified(binding.device_addr, size));
        if constexpr (!IS_OPENGL) {
            if (use_fast_buffer) {
                if (needs_alignment_stream && GpuCensus::gap_probe_on) [[unlikely]] {
                    // As graphics: no GPU-modified check (gc_dlp_unsafe_read_gap_pages_ubo).
                    GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Ubo, binding.device_addr, size,
                                              __builtin_return_address(0));
                }
                const std::span<u8> span =
                    runtime.BindMappedUniformBuffer(0, binding_index, size);
                R1NoteBypass(binding.device_addr, size); // EDEN_NX2_COH_R1: the stream reads RAM
                device_memory.ReadBlockUnsafe(binding.device_addr, span.data(), size);
                Nx2Perf::Add(Nx2Perf::Counter::CcUboCsStreamBytes, size); // copycensus
                view.bytes = span.data();
                return;
            }
        }

        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_UNIFORM_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     false, true, synced)) {
                runtime.BindShadowBuffer(*shadow, size);
                if constexpr (requires { shadow->mapped_span; }) {
                    view.bytes = shadow->mapped_span.size() >= size ? shadow->mapped_span.data()
                                                                    : nullptr;
                    view.size = view.bytes != nullptr ? size : 0;
                }
                return;
            }
        }
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, binding.device_addr, size);
        }
        if (compute_write_bound_any && has_host_buffer) {
            // What the cached buffer holds now, except GPU-written bytes (ComputeUniformWord).
            std::vector<u8>& copy = compute_uniform_copies[index];
            copy.resize(size);
            device_memory.ReadBlockUnsafe(binding.device_addr, copy.data(), size);
            view.bytes = copy.data();
            view.cached = true;
        }

        buffer.MarkUsage(offset, size, false);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            runtime.BindComputeUniformBuffer(binding_index, buffer, offset, size);
            ++binding_index;
        } else {
            runtime.BindUniformBuffer(buffer, offset, size);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeStorageBuffers() {
    nx2_mark_stage = 5;
    Nx2Perf::t_lc_compute = true; // legacycost: lc_round_ssbo_cs, the census's compute fields
    SCOPE_EXIT {
        nx2_mark_stage = ~0U;
        Nx2Perf::t_lc_compute = false;
    };
    u32 binding_index = 0;
    compute_written_binding_sizes.fill(0);
    compute_storage_host_bases.fill(0);
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        const Binding& binding = channel_state->compute_storage_buffers[index];
        compute_storage_host_bases[index] = static_cast<u32>(binding.gpu_addr);
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Use(PageCensus::Kind::SsboCompute, 5, index, binding.device_addr,
                            binding.size, is_written);
        }
        compute_written_binding_sizes[index] = is_written ? binding.size : 0;
        if constexpr (!IS_OPENGL) {
            if ((GpuCensus::On() || runtime.DepCensusCapture()) && binding.native) [[unlikely]] {
                runtime.SetDispatchReach(compute_census_reach[index]);
                runtime.SetDispatchDevice(binding.device_addr); // (the witness's candidates)
            }
        }
        Nx2Perf::UploadSiteScope upload_site{is_written ? Nx2Perf::UploadSite::SsboRw
                                                        : Nx2Perf::UploadSite::SsboRo};
        CountStorageRoute(binding, is_written); // copycensus
        // cs_bind_direct_ns / cs_bind_demoted_ns: this binding's host bind (stats only).
        const Nx2Perf::CsPhaseScope cs_bind{
            !Nx2Perf::DrawPrepStats() ? Nx2Perf::CsPhase::Bind
            : binding.direct          ? Nx2Perf::CsPhase::BindDirect
            : Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)
                ? Nx2Perf::CsPhase::BindDemoted
                : Nx2Perf::CsPhase::Bind};
        // Multi-range bindings mark every segment whole.
        compute_marked_sizes[index] = binding.size;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (binding.direct) {
                // Consumes the admission AdmitComputeStorage made (its extent, not a second
                // evaluation here).
                DirectAdmission& admission =
                    direct_admissions[StorageBindingSite::Compute][index];
                const bool bound = BindDirectStorage(binding, is_written,
                                                     StorageBindingSite::Compute, index, admission,
                                                     compute_deferred_pointers[index]);
                // The admission's extent (one taken again at the bind, if it was stale).
                compute_marked_sizes[index] = bound ? admission.written : 0;
                if (!bound) {
                    runtime.BindStorageBuffer(slot_buffers[NULL_BUFFER_ID], 0, 0, false);
                } else if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
                    NoteCsWrittenSource(binding, admission.written, admission.shader_bound, true);
                }
                return;
            }
        }
        if (Nx2Perf::DrawPrepStats() &&
            Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) [[unlikely]] {
            const u32 bytes = binding.size;
            Nx2Perf::Add(bytes <= 256_KiB ? Nx2Perf::Counter::CsDemotedBindLe256K
                         : bytes <= 4_MiB ? Nx2Perf::Counter::CsDemotedBindLe4M
                         : bytes <= 16_MiB ? Nx2Perf::Counter::CsDemotedBindLe16M
                         : bytes <= 64_MiB ? Nx2Perf::Counter::CsDemotedBindLe64M
                                           : Nx2Perf::Counter::CsDemotedBindGt64M);
        }
        // ssbo_resolve_cs_demoted_bind_*: the host bind of a timed demoted resolve.
        const bool timed_bind =
            ((ssbo_resolve_demoted_binds[StorageBindingSite::Compute] >> index) & 1) != 0;
#ifdef NX2_COH_DIAG
        L5::Binding l5_bind{timed_bind, true, is_written};
#endif
        const u64 bind_start = timed_bind ? Nx2Perf::CsNowNs() : 0;
        SCOPE_EXIT {
            if (timed_bind) [[unlikely]] {
                ssbo_resolve_demoted_binds[StorageBindingSite::Compute] &= ~(u64{1} << index);
                Nx2Perf::Add(Nx2Perf::Counter::SsboResolveCsDemotedBindN);
                Nx2Perf::Add(Nx2Perf::Counter::SsboResolveCsDemotedBindNs,
                             Nx2Perf::CsNowNs() - bind_start);
            }
        };
        if (BindMultiRangeStorage(binding, is_written, compute_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        // EDEN_NX2_COH_R1: this binding's reach class for its repair
        Coh::t_sync_reach = {binding.device_addr, size,
                             binding.size_source >= static_cast<u8>(SizeSource::Guess8M)};
        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     is_written, true, synced)) {
                runtime.BindShadowBuffer(*shadow, size);
                return;
            }
        }
        bool writeback = false;
        if (binding.writeback) {
            bool shader_bound = false;
            const u32 written =
                is_written ? ComputeWrittenSize(index, binding, false, &shader_bound) : 0;
            compute_marked_sizes[index] = written;
            if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
                NoteCsWrittenSource(binding, written, shader_bound, false);
            }
            // A shadow writer whose lease is refused takes the legacy written path.
            // EDEN_NX2_COH: its reach class (taken at its emit)
            coh_bind_bounded = shader_bound | coh_bound_proven;
            writeback = BindShadowWriter(buffer, binding, written);
            coh_bind_bounded = false;
        }
        if (!writeback && !synced) {
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            SynchronizeBuffer(buffer, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        buffer.MarkUsage(offset, size, false);

        if (is_written && !writeback) {
            bool shader_bound = false;
            const u32 written = ComputeWrittenSize(index, binding, false, &shader_bound);
            compute_marked_sizes[index] = written;
            if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
                NoteCsWrittenSource(binding, written, shader_bound, false);
            }
            if (written != 0) { // 0: the dispatch launches no workgroup
                NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteStorage, written);
                if (GpuCensus::On()) [[unlikely]] {
                    GpuCensus::NoteWriterMark(
                        Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                        shader_bound ? static_cast<u8>(SizeSource::Shader) : binding.size_source,
                        written, binding.size);
                }
                coh_bind_source = binding.size_source; // EDEN_NX2_COH: the reach class
                coh_bind_bounded = shader_bound | coh_bound_proven;
                coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
                MarkWrittenBuffer(binding.buffer_id, binding.device_addr, written, true);
            }
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindComputeStorageBuffer(binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeTextureBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::TexBuf};
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->compute_texture_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        const bool is_written =
            ((channel_state->written_compute_texture_buffers >> index) & 1) != 0;
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Use(PageCensus::Kind::TexBufCompute, 5, index, binding.device_addr, size,
                            is_written);
        }
        const ReadOnlySync read_only_sync{sync_read_only, !is_written};
        SynchronizeBuffer(buffer, binding.device_addr, size);

        if (is_written) {
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTexel, size);
            coh_bind_op = true; // EDEN_NX2_COH: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size, false);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_compute_texture_buffers >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateGraphicsBuffers(bool is_indexed) {
    ++update_pass; // ReachUniformWord's clean uniform buffers
    CancelWriteBacks(); // a draw/dispatch bound but never recorded
    graphics_segments.clear();
    BufferOperations([&]() {
        if (is_indexed) {
            UpdateIndexBuffer();
        }
        UpdateVertexBuffers();
        UpdateTransformFeedbackBuffers();
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            UpdateUniformBuffers(stage);
            UpdateStorageBuffers(stage);
            UpdateTextureBuffers(stage);
        }
        ReconcileDirectAliases(true);
        if (current_draw_indirect) {
            UpdateDrawIndirect();
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateComputeBuffers() {
    ++update_pass; // ReachUniformWord's clean uniform buffers
    CancelWriteBacks(); // a draw/dispatch bound but never recorded
    compute_segments.clear();
    BufferOperations([&]() {
        UpdateComputeUniformBuffers();
        UpdateComputeStorageBuffers();
        UpdateComputeTextureBuffers();
        ReconcileDirectAliases(false);
    });
}

template <class P>
void BufferCache<P>::UpdateIndexBuffer() {
    // We have to check for the dirty flags and index count
    // The index count is currently changed without updating the dirty flags
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const auto& index_buffer_ref = draw_state.index_buffer;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::IndexBuffer]) {
        return;
    }
    flags[Dirty::IndexBuffer] = false;
    if (!draw_state.inline_index_draw_indexes.empty()) [[unlikely]] {
        auto inline_index_size = static_cast<u32>(draw_state.inline_index_draw_indexes.size());
        u32 buffer_size = Common::AlignUp(inline_index_size, CACHING_PAGESIZE);
        if (inline_buffer_id == NULL_BUFFER_ID) [[unlikely]] {
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        if (slot_buffers[inline_buffer_id].SizeBytes() < buffer_size) [[unlikely]] {
            // Unregistered (LRU entry, byte accounting) like any deleted buffer: an erased slot
            // left its LRU entry behind, and the collector then evicted whichever buffer reused
            // the slot. Recorded draws may still read it (the delayed destruction ring).
            DeleteBuffer(inline_buffer_id, true);
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        channel_state->index_buffer = Binding{
            .device_addr = 0,
            .size = inline_index_size,
            .buffer_id = inline_buffer_id,
        };
        return;
    }

    const GPUVAddr gpu_addr_begin = index_buffer_ref.StartAddress();
    const GPUVAddr gpu_addr_end = index_buffer_ref.EndAddress();
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    const u32 draw_size = (index_buffer_ref.count + index_buffer_ref.first) * u32(index_buffer_ref.FormatSizeInBytes());
    const u32 size = (std::min)(address_size, draw_size);
    if (size == 0 || !device_addr) {
        channel_state->index_buffer = NULL_BINDING;
        return;
    }
    channel_state->index_buffer = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = FindBuffer(*device_addr, size, false),
    };
    RejectPastPageTable(channel_state->index_buffer, "index", 0, 0);
}

template <class P>
void BufferCache<P>::UpdateVertexBuffers() {
    auto& flags = maxwell3d->dirty.flags;
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffers]) {
        return;
    }
    flags[Dirty::VertexBuffers] = false;

    for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
        UpdateVertexBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateVertexBuffer(u32 index) {
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index]) {
        return;
    }
    const auto& array = maxwell3d->regs.vertex_streams[index];
    const auto& limit = maxwell3d->regs.vertex_stream_limits[index];
    const GPUVAddr gpu_addr_begin = array.Address();
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const u64 native_size = native ? maxwell3d->regs.NativeVertexStreamSize(index) : 0;
    if (native && array.enable != 0 && native_size > (std::numeric_limits<u32>::max)()) {
        throw std::runtime_error("Native vertex stream exceeds supported 32-bit buffer size");
    }
    const GPUVAddr gpu_addr_end = native ? gpu_addr_begin + native_size : limit.Address() + 1;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    u32 size = address_size; // TODO: Analyze stride and number of vertices
    if (array.enable == 0 || size == 0 || !device_addr) {
        channel_state->vertex_buffers[index] = NULL_BINDING;
        UpdateVertexBufferSlot(index, NULL_BINDING);
        return;
    }
    if (!gpu_memory->IsWithinGPUAddressRange(gpu_addr_end) || size >= 64_MiB) {
        size = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr_begin, size));
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    RejectPastPageTable(binding, "vertex", 0, index);
    channel_state->vertex_buffers[index] = binding;
    UpdateVertexBufferSlot(index, binding);
}

template <class P>
void BufferCache<P>::UpdateDrawIndirect() {
    const auto update = [this](GPUVAddr gpu_addr, size_t size, Binding& binding) {
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr) {
            binding = NULL_BINDING;
            return;
        }
        binding = Binding{
            .device_addr = *device_addr,
            .size = static_cast<u32>(size),
            .buffer_id = FindBuffer(*device_addr, static_cast<u32>(size), false),
        };
        RejectPastPageTable(binding, "indirect", 0, 0);
    };
    if (current_draw_indirect->include_count) {
        update(current_draw_indirect->count_start_address, sizeof(u32),
               channel_state->count_buffer_binding);
    }
    update(current_draw_indirect->indirect_start_address, current_draw_indirect->buffer_size,
           channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::UpdateUniformBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        Binding& binding = channel_state->uniform_buffers[stage][index];
        if (binding.buffer_id) {
            // Already updated
            return;
        }
        // Mark as dirty
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers[stage] |= 1U << index;
        }
        // Resolve buffer
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "uniform", stage, index);
    });
}

template <class P>
void BufferCache<P>::UpdateStorageBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        // Resolve buffer
        Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        // Sampled before the resolve: a change during it makes the next resolve not *_valid.
        const bool stats = Nx2Perf::DrawPrepStats();
        const SsboGenerations generations = stats ? SsboGenerationsNow() : SsboGenerations{};
        // ssbo_resolve_*: one resolve in 64 timed, by its path.
#ifdef NX2_COH_DIAG
        const bool timed = stats && L5::Sample(ssbo_resolve_sample);
#else
        const bool timed = stats && (++ssbo_resolve_sample & 63) == 0;
#endif
        const u32 memo_touches =
            timed ? ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoTouch)] : 0;
        if (stats) [[unlikely]] {
            ssbo_resolve_demoted_binds[stage] &= ~(u64{1} << index); // set below for this one
        }
        ssbo_resolve_timed = timed;
        ssbo_resolve_demoted = false;
        ssbo_resolve_excluded_ns = 0;
        const u64 resolve_start = timed ? Nx2Perf::CsNowNs() : 0;
        const u64 lc_resolve_start = Nx2Perf::LcStats() ? Nx2Perf::CsNowNs() : 0;
        const bool direct =
            TryDirectStorageMemo(binding, is_written, static_cast<u32>(stage), index);
        const u64 resolve_ns =
            timed ? Nx2Perf::CsNowNs() - resolve_start - ssbo_resolve_excluded_ns : 0;
        ssbo_resolve_timed = false;
        if (stats) [[unlikely]] {
            NoteSsboResolve(binding, static_cast<u32>(stage), index, direct, generations);
        }
        if (direct) {
            if (timed) [[unlikely]] {
                const bool memo_hit =
                    ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoTouch)] !=
                    memo_touches;
                Nx2Perf::SsboResolveTime(false, memo_hit ? 1 : 2, resolve_ns);
            }
            return;
        }
        if (Nx2Perf::AliasCensus() && is_written && !binding.deferred &&
            Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) [[unlikely]] {
            MeasureWriterAliases(binding, static_cast<u32>(stage), index); // census (EDEN_NX2_ALIAS_CENSUS)
        }
        const bool timed_demoted = timed && ssbo_resolve_demoted;
        const u64 legacy_start = timed ? Nx2Perf::CsNowNs() : 0;
        SCOPE_EXIT {
            if (lc_resolve_start != 0) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::LcGfxLegResolveN);
                Nx2Perf::Add(Nx2Perf::Counter::LcGfxLegResolveNs,
                             Nx2Perf::CsNowNs() - lc_resolve_start);
            }
            if (timed) [[unlikely]] {
                // The legacy resolve below is part of it.
                Nx2Perf::SsboResolveTime(false, timed_demoted ? 0 : 3,
                                         resolve_ns + (Nx2Perf::CsNowNs() - legacy_start));
                if (timed_demoted) {
                    ssbo_resolve_demoted_binds[stage] |= u64{1} << index;
                }
            }
        };
        if (binding.deferred) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
            GPUVAddr pointer = 0;
            RemakeDeferred(binding, deferred_pointers[stage][index], &pointer);
            read_bound_sites[stage][index].pointer = pointer;
        }
        DemoteForLegacyWrite(binding, is_written, static_cast<u32>(stage), index);
        const BufferId buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        binding.buffer_id = buffer_id;
        RejectPastPageTable(binding, "storage", stage, index, is_written);
        ResolveMultiRangeStorage(binding, is_written, graphics_segments);
        if (binding.writeback && binding.segment_count != 0) [[unlikely]] {
            binding.writeback = false; // multi-range: a legacy writer (no single window)
            DemoteForLegacyWrite(binding, true, static_cast<u32>(stage), index);
        }
    });
}

template <class P>
void BufferCache<P>::UpdateTextureBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        Binding& binding = channel_state->texture_buffers[stage][index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "texture", stage, index);
    });
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        UpdateTransformFeedbackBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffer(u32 index) {
    const auto& binding = maxwell3d->regs.transform_feedback.buffers[index];
    const GPUVAddr gpu_addr = binding.Address() + binding.start_offset;
    const u32 size = binding.size;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (binding.enable == 0 || size == 0 || !device_addr) {
        channel_state->transform_feedback_buffers[index] = NULL_BINDING;
        return;
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    channel_state->transform_feedback_buffers[index] = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    RejectPastPageTable(channel_state->transform_feedback_buffers[index], "transform feedback", 0,
                        index);
}

template <class P>
void BufferCache<P>::UpdateComputeUniformBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        Binding& binding = channel_state->compute_uniform_buffers[index];
        binding = NULL_BINDING;
        const auto& launch_desc = kepler_compute->launch_description;
        if (((launch_desc.const_buffer_enable_mask >> index) & 1) != 0) {
            const auto& cbuf = launch_desc.const_buffer_config[index];
            const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(cbuf.Address());
            if (device_addr) {
                binding.device_addr = *device_addr;
                binding.size = cbuf.size;
            }
            if (!device_addr || cbuf.size == 0) [[unlikely]] {
                Nx2Diag::Note(Nx2Diag::Counter::NullUboCompute, [&] {
                    return fmt::format("compute shader {:016x} cbuf {}: address {:#x} size {:#x}{}",
                                       Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                                       index, cbuf.Address(), cbuf.size,
                                       device_addr ? "" : " (unmapped)");
                });
            }
        } else [[unlikely]] {
            Nx2Diag::Note(Nx2Diag::Counter::UboNotEnabled, [&] {
                return fmt::format("compute shader {:016x} cbuf {}: not enabled in the QMD",
                                   Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                                   index);
            });
        }
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute uniform", 5, index);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeStorageBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        // Resolve buffer
        Binding& binding = channel_state->compute_storage_buffers[index];
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        // cs_bind_direct_ns / cs_bind_demoted_ns: the resolve, told its kind once it is known.
        Nx2Perf::CsPhaseScope cs_bind{Nx2Perf::CsPhase::Bind};
        const bool dep_census = [&] {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                return runtime.DepCensusCapture(); // EDEN_NX2_DEP_CENSUS
            }
        }();
        if ((GpuCensus::On() || dep_census) && binding.native) [[unlikely]] {
            // A deferred pointer is made again below: its reach is not known here.
            compute_census_reach[index] =
                binding.deferred ? std::nullopt
                                 : ProvableWriterReach(binding, StorageBindingSite::Compute, index,
                                                       is_written);
        }
        // Sampled before the resolve: a change during it makes the next resolve not *_valid.
        const bool stats = Nx2Perf::DrawPrepStats();
        const SsboGenerations generations = stats ? SsboGenerationsNow() : SsboGenerations{};
        // ssbo_resolve_*: one resolve in 64 timed, by its path.
#ifdef NX2_COH_DIAG
        const bool timed = stats && L5::Sample(ssbo_resolve_sample);
#else
        const bool timed = stats && (++ssbo_resolve_sample & 63) == 0;
#endif
        const u32 memo_touches =
            timed ? ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoTouch)] : 0;
        if (stats) [[unlikely]] {
            // Set below for this one.
            ssbo_resolve_demoted_binds[StorageBindingSite::Compute] &= ~(u64{1} << index);
        }
        ssbo_resolve_timed = timed;
        ssbo_resolve_demoted = false;
        ssbo_resolve_excluded_ns = 0;
        const u64 resolve_start = timed ? Nx2Perf::CsNowNs() : 0;
        const bool direct =
            TryDirectStorageMemo(binding, is_written, StorageBindingSite::Compute, index);
        const u64 resolve_ns =
            timed ? Nx2Perf::CsNowNs() - resolve_start - ssbo_resolve_excluded_ns : 0;
        ssbo_resolve_timed = false;
        if (stats) [[unlikely]] {
            cs_bind.Retag(direct ? Nx2Perf::CsPhase::BindDirect
                          : Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)
                              ? Nx2Perf::CsPhase::BindDemoted
                              : Nx2Perf::CsPhase::Bind);
            NoteSsboResolve(binding, StorageBindingSite::Compute, index, direct, generations);
        }
        if (direct) {
            if (timed) [[unlikely]] {
                const bool memo_hit =
                    ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoTouch)] !=
                    memo_touches;
                Nx2Perf::SsboResolveTime(true, memo_hit ? 1 : 2, resolve_ns);
            }
            return;
        }
        if (Nx2Perf::AliasCensus() && is_written && !binding.deferred &&
            Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) [[unlikely]] {
            MeasureWriterAliases(binding, StorageBindingSite::Compute, index); // census (EDEN_NX2_ALIAS_CENSUS)
        }
        const bool timed_demoted = timed && ssbo_resolve_demoted;
        const u64 legacy_start = timed ? Nx2Perf::CsNowNs() : 0;
        SCOPE_EXIT {
            if (timed) [[unlikely]] {
                // The legacy resolve below is part of it.
                Nx2Perf::SsboResolveTime(true, timed_demoted ? 0 : 3,
                                         resolve_ns + (Nx2Perf::CsNowNs() - legacy_start));
                if (timed_demoted) {
                    ssbo_resolve_demoted_binds[StorageBindingSite::Compute] |= u64{1} << index;
                }
            }
        };
        if (binding.deferred) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
            GPUVAddr pointer = 0;
            RemakeDeferred(binding, compute_deferred_pointers[index], &pointer);
            if (compute_write_bounds[index].program != nullptr) {
                compute_write_bounds[index].pointer = pointer;
            }
            read_bound_sites[StorageBindingSite::Compute][index].pointer = pointer;
        }
        DemoteForLegacyWrite(binding, is_written, StorageBindingSite::Compute, index);
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute storage", 5, index, is_written);
        ResolveMultiRangeStorage(binding, is_written, compute_segments);
        if (binding.writeback && binding.segment_count != 0) [[unlikely]] {
            binding.writeback = false; // multi-range: a legacy writer (no single window)
            DemoteForLegacyWrite(binding, true, StorageBindingSite::Compute, index);
        }
    });
}

template <class P>
void BufferCache<P>::UpdateComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        Binding& binding = channel_state->compute_texture_buffers[index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute texture", 5, index);
    });
}

template <class P>
void BufferCache<P>::MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync,
                                       std::source_location location) {
    // EDEN_NX2_COH: a guest write through the buffer copy (bound for writing: it may not run),
    // by its reach class (where the size came from; the caller's note, taken there)
#ifdef NX2_COH_DIAG
    L5::Charge l5_mark{L5::Mark};
#endif
    CohMarkWritten(buffer_id, device_addr, size);
    Nx2Perf::CsPhaseScope cs_phase{Nx2Perf::CsPhase::MarkWritten}; // cs_mark_written_ns
    LcMaps::NoteBytes(device_addr, size, LcMaps::Field::GpuWrBytes); // EDEN_NX2_LC_MAPS
    // cs_mark_written_calls / _bytes; cs_mark_repeat_*: every byte under marks of the current
    // tick already (gpu_marks; they are exact but past 256 live ones, when one hull holds them).
    Nx2Perf::CsNoteMarkWritten(size, [&] {
        if constexpr (IS_OPENGL) {
            return false;
        } else {
            const u64 tick = runtime.CurrentTick();
            const DAddr end = device_addr + size;
            DAddr covered = device_addr;
            for (bool grew = true; grew && covered < end;) {
                grew = false;
                for (const GpuMark& mark : gpu_marks) {
                    if (mark.tick == tick && mark.begin <= covered && covered < mark.end) {
                        covered = mark.end;
                        grew = true;
                    }
                }
            }
            return covered >= end;
        }
    });
    if (Nx2Direct::Pages::AnyIn(device_addr, size)) [[unlikely]] {
        // A cache copy written by the GPU over direct pages (a texture buffer, a DMA image
        // download, transform feedback): the pages become class S, so the cache's copy is the one
        // that is downloaded. It was synchronized from guest memory after the direct writes
        // before it (the reads wait for them).
        Nx2Direct::Pages::DemoteFor(device_addr, size, "legacy GPU write, stage", nx2_mark_stage,
                                    Nx2Direct::Pages::Source::MarkWritten);
        Nx2Perf::Add(Nx2Perf::Counter::DirectLegacyWrites);
        Nx2Perf::Add(Nx2Perf::Counter::DemoteLegacyGpu);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU, "nx2direct: legacy GPU write over direct pages {:#x}+{:#x} (stage {}): "
                                "demoted",
                        device_addr, size, nx2_mark_stage);
        }
    }
    if constexpr (!IS_OPENGL) {
        if (needs_sync) {
            Buffer& buffer = slot_buffers[buffer_id];
            buffer.setWriteTick(runtime.CurrentTick());
        }
    }
    if (PageCensus::On()) [[unlikely]] {
        PageCensus::Mark(device_addr, size);
    }
    if (Nx2ParamWatch::Enabled()) [[unlikely]] {
        const u64 watch = Nx2ParamWatch::watch_daddr.load(std::memory_order_relaxed);
        static u64 seen{};
        if (watch != 0 && device_addr <= watch && watch < device_addr + size &&
            (++seen <= 200 || (seen & 63) == 0)) {
            LOG_INFO(HW_GPU,
                     "ParamMark watch={:#x} mark=[{:#x}+{:#x}) offset={:#x} stage={} cs={:016x} "
                     "tick={} present={}",
                     watch, device_addr, size, watch - device_addr, nx2_mark_stage,
                     Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                     runtime.CurrentTick(), Core::g_nx2_present_count.load());
        }
    }
    if (Nx2ParamWatch::MarkWatchHits(device_addr, size)) [[unlikely]] {
        const Nx2ParamWatch::MarkWatchRange& watch = Nx2ParamWatch::MarkWatch();
        const u64 cs = Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed);
        Nx2ParamWatch::mark_watch_last = {.begin = device_addr, .size = size,
                                          .tick = runtime.CurrentTick(), .cs = cs,
                                          .stage = nx2_mark_stage};
        static u64 seen{};
        if (++seen <= 200 || (seen & 63) == 0) {
            LOG_INFO(HW_GPU,
                     "MarkWatch watch=[{:#x}+{:#x}) mark=[{:#x}+{:#x}) stage={} cs={:016x} tick={} "
                     "present={} n={}",
                     watch.begin, watch.end - watch.begin, device_addr, size, nx2_mark_stage, cs,
                     runtime.CurrentTick(), Core::g_nx2_present_count.load(), seen);
        }
    }
    memory_tracker.MarkRegionAsGpuModified(device_addr, size);
    gpu_modified_ranges.Add(device_addr, size);
    NoteGpuMark(device_addr, size);
    QueueDownload(device_addr, size, location);
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(device_addr, size);
    }
    // Only a draw/dispatch's binding is a candidate writer: an unattributed mark (writer 0) must
    // not hide a real last writer such as an explicit copy.
    if (Prov::On() && Prov::CurrentWriter() != 0) {
        Prov::NoteWrite(device_addr, size, 0, Prov::CurrentWriter());
    }
}


template <class P>
bool BufferCache<P>::TryDirectStorage(Binding& binding, bool is_written, u32 stage, u32 index,
                                      std::optional<bool> image_conflict) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        binding.direct = false;
        if (stage == StorageBindingSite::Compute &&
            ((compute_reroute_slots >> index) & 1) != 0) [[unlikely]] {
            return false; // its admission was refused in this dispatch: legacy
        }
        binding.writeback = false;
        if (!Nx2Direct::Enabled() || binding.device_addr == 0 || binding.size == 0 ||
            !gpu_memory->DirectAllowed()) {
            return false;
        }
        const bool d3_stats = Nx2Perf::D3Stats();
        if (d3_stats) [[unlikely]] {
            // The stats walk stays outside d3_resolve_ns.
            Nx2Perf::Add(Nx2Perf::Counter::D3Resolves);
            runtime.Direct().NoteD3Reach(binding.device_addr, binding.size, gpu_memory->GetID(),
                                         gpu_memory->MappingGeneration());
        }
        Nx2Perf::ScopedNs d3_ns{Nx2Perf::Counter::D3ResolveNs, d3_stats};
        if (is_written &&
            (image_conflict ? *image_conflict
                            : direct_image_conflict &&
                                  direct_image_conflict(binding.device_addr,
                                                        binding.written_size != 0
                                                            ? binding.written_size
                                                            : binding.size))) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectTexConflict);
            return false;
        }
        if (is_written && Nx2Direct::Get().ro_only) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackRoOnly);
            return false;
        }
        // D3.3 S1/S5: over CPU-hot pages a read-only binding reads a shadow (a cache copy synced
        // without demote), a writer writes one and its written bytes are copied back into guest
        // memory after the draw/dispatch (pages must be direct, the range one window).
        if (runtime.Direct().CpuHotIn(binding.device_addr, binding.size)) {
            if (!is_written) {
                Nx2Perf::Add(Nx2Perf::Counter::ShadowRouteStorage);
                return false;
            }
            const u32 written = binding.written_size != 0
                                    ? (std::min)(binding.written_size, binding.size)
                                    : binding.size;
            auto& direct = runtime.Direct();
            typename std::remove_reference_t<decltype(direct)>::Fallback why{};
            // A backing page with two device mappings is not eligible: the draw could write one
            // backing through two device ranges, and its write-back copy one of them only.
            // Off by default (EDEN_NX2_DIRECT_SHADOW_WRITERS=1): nothing checks the device
            // mapping again between the bind and the emit.
            if (Nx2Direct::Get().shadow_writers && Nx2Direct::Enabled() &&
                !Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size) &&
                Nx2Direct::Pages::AllIn(binding.device_addr, written) &&
                !device_memory.AnyBackingMultiMapped(binding.device_addr, written) &&
                gpu_memory->MaxContinuousRange(binding.gpu_addr, written) >= written &&
                direct.Resolve(binding.device_addr, written, true, why)) {
                binding.writeback = true;
                Nx2Perf::Add(Nx2Perf::Counter::WriterRouteWriteback);
            } else {
                Nx2Perf::Add(Nx2Perf::Counter::WriterRouteHotLegacy);
            }
            return false;
        }
        if (Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) {
            // Over class S pages: legacy, whole (a native binding's size is a guess of how far
            // the shader may reach, never cut).
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackDemoted);
#ifdef NX2_COH_DIAG
            L5::Demoted(stage == StorageBindingSite::Compute, is_written, ssbo_resolve_timed,
                        ssbo_resolve_sample);
#endif
            if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
                // A timed resolve (ssbo_resolve_*) leaves this bookkeeping out.
                const u64 stats_start = ssbo_resolve_timed ? Nx2Perf::CsNowNs() : 0;
                SCOPE_EXIT {
                    if (ssbo_resolve_timed) {
                        ssbo_resolve_demoted = true;
                        ssbo_resolve_excluded_ns += Nx2Perf::CsNowNs() - stats_start;
                    }
                };
                // ssbo_demoted_age_*: frames since the last conflicting guest write on its pages.
                const u64 age = Nx2Direct::Pages::ConflictAge(binding.device_addr, binding.size);
                const u32 bucket = age == ~u64{0} ? 5
                                   : age == 0     ? 0
                                   : age == 1     ? 1
                                   : age < 8      ? 2
                                   : age < 64     ? 3
                                                  : 4;
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::SsboDemotedAge0) + bucket));
                NoteDemotedResolve(binding, is_written, stage == StorageBindingSite::Compute);
            }
            static_assert(static_cast<u32>(Shader::ReadBoundClass::Count) == 8 &&
                          static_cast<u32>(Nx2Perf::Counter::SGateHitsOther) -
                                  static_cast<u32>(Nx2Perf::Counter::SGateHitsStatic) == 7 &&
                          static_cast<u32>(Nx2Perf::Counter::SGateKibOther) -
                                  static_cast<u32>(Nx2Perf::Counter::SGateKibStatic) == 7);
            if (is_written) {
                Nx2Perf::Add(Nx2Perf::Counter::SGateWritten);
                // D3.2 handoff sizing: guessed (native) vs exact ranges, their size and the part
                // the shader writes.
                Nx2Perf::Add(binding.native ? Nx2Perf::Counter::SGateWrittenNative
                                            : Nx2Perf::Counter::SGateWrittenExact);
                Nx2Perf::Add(Nx2Perf::Counter::SGateWrittenRangeKib, binding.size >> 10);
                Nx2Perf::Add(Nx2Perf::Counter::SGateWrittenBytesKib,
                             (binding.written_size != 0 ? (std::min)(binding.written_size,
                                                                     binding.size)
                                                        : binding.size) >> 10);
            } else if (binding.read_class < 8) {
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::SGateHitsStatic) + binding.read_class));
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                                 static_cast<u32>(Nx2Perf::Counter::SGateKibStatic) +
                                 binding.read_class),
                             binding.size >> 10);
                if (binding.read_class == static_cast<u8>(Shader::ReadBoundClass::Fallback) &&
                    Nx2SGateLog::On()) [[unlikely]] {
                    Nx2SGateLog::Note(Nx2SGateLog::Fallback, sgate_hashes[stage][index], stage,
                                      index, binding.gpu_addr, binding.size, is_written);
                }
            }
            if (d3_stats) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::D3DemotedNative, binding.native ? 1 : 0);
                Nx2Perf::Add(Nx2Perf::Counter::D3DemotedKib, binding.size >> 10);
            }
            static std::atomic<u32> logged{};
            if (binding.size >= (u64{1} << 20) &&
                logged.fetch_add(1, std::memory_order_relaxed) < 24) {
                LOG_INFO(HW_GPU, "nx2direct: legacy {} binding {:#x}+{:#x} over class S pages "
                                 "(native {}, undemoted prefix {:#x})",
                         is_written ? "written" : "read-only", binding.device_addr, binding.size,
                         binding.native,
                         Nx2Direct::Pages::UndemotedPrefix(binding.device_addr, binding.size));
            }
            return false;
        }
        auto& direct = runtime.Direct();
        using Fallback = std::remove_reference_t<decltype(direct)>::Fallback;
        // DirectMemory::Fallback order (direct_fallback_*).
        static_assert(static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnleasable) -
                          static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnavailable) ==
                      static_cast<u32>(Fallback::Unleasable));
        static_assert(static_cast<u32>(Fallback::Unleasable) + 1 ==
                      static_cast<u32>(Fallback::Count));
        const auto fallback = [](Fallback why) {
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnavailable) +
                static_cast<u32>(why)));
            return false;
        };
        Fallback why{};
        // One device range only if the GPU range maps contiguously (else a multi-range binding).
        if (gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) < binding.size) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackMultiRange);
            return false;
        }
        const bool already = Nx2Direct::Pages::AllIn(binding.device_addr, binding.size);
        // The generation the resolve's walk (or memo) is at least as new as, for EnsureDirect's
        // check after its mark. Not read when the pages are direct already (no mark, unless a
        // retire raced: then FORCE_REWALK_GENERATION makes it walk again).
        using DeviceMemory = std::remove_reference_t<decltype(device_memory)>;
        const u64 walked = already ? DeviceMemory::FORCE_REWALK_GENERATION
                                   : device_memory.MappingGeneration();
        const auto slice = direct.Resolve(binding.device_addr, binding.size, already, why);
        if (!slice) {
            const bool host_range = why == Fallback::Unavailable || why == Fallback::Unmapped ||
                                    why == Fallback::NonContiguous ||
                                    why == Fallback::OutsideBacking || why == Fallback::TooLarge ||
                                    why == Fallback::Unleasable;
            if (host_range) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 24) {
                    LOG_INFO(HW_GPU,
                             "nx2direct: legacy {} binding {:#x}+{:#x} (gpu {:#x}): reason {}, "
                             "over direct pages {}",
                             is_written ? "written" : "read-only", binding.device_addr,
                             binding.size, binding.gpu_addr, static_cast<u32>(why),
                             Nx2Direct::Pages::AnyIn(binding.device_addr, binding.size));
                }
            } else if (already) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_CRITICAL(HW_GPU,
                                 "nx2direct: no window for direct pages {:#x}+{:#x}: legacy "
                                 "binding over direct pages",
                                 binding.device_addr, binding.size);
                }
            }
            return fallback(why);
        }
        if (!CanConvertToDirect(binding.device_addr, binding.size)) [[unlikely]] {
            // A texture readback writes some of it at its fence: legacy until then.
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackTexDownload);
            return false;
        }
        if (!EnsureDirect(binding.device_addr, binding.size, walked)) [[unlikely]] {
            return false; // direct_convert_raced
        }
        // Graphics: admitted now (its extent is static), where a refusal still routes it
        // legacy (the pages it missed are demoted). Compute: admitted once the uniform buffers
        // are bound (AdmitComputeStorage).
        if (stage != StorageBindingSite::Compute &&
            !AdmitDirectStorage(binding, is_written, stage, index,
                                binding.written_size != 0 ? binding.written_size : binding.size,
                                false, std::remove_reference_t<decltype(direct)>::AccessRefusable))
            [[unlikely]] {
            return false; // direct_refused_lease
        }
        binding.direct = true;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.segment_first = 0;
        binding.segment_count = 0;
        return true;
    }
}

template <class P>
void BufferCache<P>::NoteDemotedResolve(const Binding& binding, bool is_written, bool compute) {
    if constexpr (!IS_OPENGL) {
        using Nx2Perf::Counter;
        using DemoteRule = Nx2Direct::Pages::DemoteRule;
        const auto add = [](Counter first, u32 offset) {
            Nx2Perf::Add(static_cast<Counter>(static_cast<u32>(first) + offset));
        };
        const DAddr addr = binding.device_addr;
        const u64 size = binding.size;
        const u32 split = (compute ? 2U : 0U) + (is_written ? 1U : 0U); // Gfx/Cs, Rd/Wr
        add(Counter::SsboDemotedGfxRd, split);
        const DemoteRule rule = Nx2Direct::Pages::FirstDemoteRule(addr, size);
        add(Counter::SsboDemotedRuleUnknown, static_cast<u32>(rule));
        // The tracker's CPU-modified state: class S pages are tracked as any cached page, so
        // this also sees guest writes after the demotion (no lease, no conflict stamp needed).
        // (No region is created and no use is dropped: the counters change no state.)
        const bool cpu_dirty = memory_tracker.IsRegionCpuModifiedNoCreate(addr, size);
        if (cpu_dirty) {
            add(Counter::SsboDemotedCpuDirtyGfxRd, split);
        }
        // The demoting rule's condition, asked again now where it is a state (read only).
        std::optional<bool> holds;
        switch (rule) {
        case DemoteRule::RoPending:
            holds = runtime.Direct().WritePending(addr, size);
            break;
        case DemoteRule::WriterSync:
        case DemoteRule::LegacyWrite:
        case DemoteRule::Alias:
        case DemoteRule::MarkWritten:
            holds = IsRegionGpuModified(addr, size); // a legacy GPU writer's bytes outstanding
            break;
        case DemoteRule::RFault:
        case DemoteRule::HostR: {
            // A guest write while GPU reads of the bytes are in flight: CPU-dirty, and a use of
            // a cached copy of them not run yet.
            bool in_flight = false;
            if (cpu_dirty) {
                ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
                    const DAddr begin = (std::max)(addr, buffer.CpuAddr());
                    const DAddr end = (std::min)(addr + size, buffer.CpuAddr() + buffer.SizeBytes());
                    if (begin < end &&
                        !runtime.IsFree(buffer.PeekRangeUseTick(begin - buffer.CpuAddr(), end - begin))) {
                        in_flight = true;
                    }
                });
            }
            holds = in_flight;
            break;
        }
        default:
            break; // the other ro_* rules depend on the reader or the frame's budgets
        }
        if (holds) {
            add(*holds ? Counter::SsboDemotedHoldsGfxRd : Counter::SsboDemotedLapsedGfxRd, split);
        }
    }
}

template <class P>
void BufferCache<P>::NoteCsWrittenSource(const Binding& binding, u32 written, bool shader_bound,
                                         bool direct) {
    const u32 bytes = (std::min)(written, binding.size);
    if (bytes == 0) {
        return;
    }
    const u8 source =
        shader_bound ? static_cast<u8>(SizeSource::Shader) : static_cast<u8>(binding.size_source);
    Nx2Perf::CsNoteWrittenSource(source, bytes);
    if (direct) {
        Nx2Direct::Pages::StampMarkSource(binding.device_addr, bytes, source);
    }
}

template <class P>
bool BufferCache<P>::TryDirectStorageMemo(Binding& binding, bool is_written, u32 stage,
                                          u32 index) {
    if constexpr (IS_OPENGL) {
        return TryDirectStorage(binding, is_written, stage, index);
    } else {
        if (binding.device_addr == 0 || binding.size == 0 ||
            (stage == StorageBindingSite::Compute &&
             ((compute_reroute_slots >> index) & 1) != 0)) {
            return TryDirectStorage(binding, is_written, stage, index);
        }
        // Backoff: a slot that rarely hits (compute dispatches mostly) costs more with the memo
        // than without it; its memo is not looked up or kept meanwhile (every input versioned:
        // a stale one is still checked). Verify: counted, the memo used and compared anyway.
        const bool verify = Nx2Perf::ssbo_bind_memo_verify;
        SsboMemoBackoff& backoff = ssbo_memo_backoffs[stage][index];
        const bool backed_off = backoff.skip != 0;
        if (backed_off) {
            --backoff.skip;
            ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoBackoff)];
            if (!verify) {
                return TryDirectStorage(binding, is_written, stage, index);
            }
        }
        // What a direct decision depends on besides the range and the write flag, sampled
        // before it: the GPU mapping (MaxContinuousRange), the device mapping (the window's host
        // range; odd while it is rewritten) and direct_state_gen (pages direct or demoted,
        // CPU-hot pages, windows created or retired). A written binding asks
        // direct_image_conflict again (images become GPU-modified with every render pass:
        // unversioned), once: TryDirectStorage takes the answer. CanConvertToDirect and
        // EnsureDirect act only on pages not all direct yet: none in a decision kept (a Mark
        // bumps direct_state_gen).
        SsboDirectMemo& memo = ssbo_direct_memos[stage][index];
        const size_t gpu_id = gpu_memory->GetID();
        const u64 gpu_generation = gpu_memory->MappingGeneration();
        const u64 device_generation = device_memory.MappingGeneration();
        const u64 direct_generation = Nx2Perf::direct_state_gen.load(std::memory_order_acquire);
        // The slot-local key (the binding range and write flag) apart from the tokens.
        const bool key_match =
            memo.device_addr == binding.device_addr && memo.gpu_addr == binding.gpu_addr &&
            memo.size == binding.size && memo.written_size == binding.written_size &&
            memo.is_written == is_written;
        const bool tokens_match =
            memo.valid && !binding.deferred && (device_generation & 1) == 0 && key_match &&
            memo.gpu_id == gpu_id && memo.gpu_generation == gpu_generation &&
            memo.device_generation == device_generation &&
            memo.direct_generation == direct_generation;
        std::optional<bool> image_conflict;
        if (tokens_match && is_written) {
            image_conflict = direct_image_conflict &&
                             direct_image_conflict(binding.device_addr,
                                                   binding.written_size != 0
                                                       ? binding.written_size
                                                       : binding.size);
        }
        bool candidate = tokens_match && !image_conflict.value_or(false);
        Binding expected = binding;
        if (candidate) {
            expected.direct = true;
            expected.writeback = false;
            expected.buffer_id = NULL_BUFFER_ID;
            expected.segment_first = 0;
            expected.segment_count = 0;
            if (!verify) {
                // TryDirectStorage's Resolve marks the window used now (last_tick, LRU): a later
                // slot of this update pass at the live cap must not retire it before this one's
                // bind. Its window exists (a retirement bumps direct_state_gen).
                auto& direct = runtime.Direct();
                typename std::remove_reference_t<decltype(direct)>::Fallback why{};
                const auto slice = direct.Resolve(binding.device_addr, binding.size, true, why);
                // Graphics: admitted as TryDirectStorage does (refused: its missed pages are
                // demoted and the full resolve below routes it legacy); compute later.
                if (slice &&
                    (stage == StorageBindingSite::Compute ||
                     AdmitDirectStorage(
                         expected, is_written, stage, index,
                         expected.written_size != 0 ? expected.written_size : expected.size,
                         false, std::remove_reference_t<decltype(direct)>::AccessRefusable)))
                    [[likely]] {
                    ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoTouch)];
                    ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoHits)];
                    if (Nx2Perf::D3Stats()) [[unlikely]] {
                        Nx2Perf::Add(Nx2Perf::Counter::D3Resolves);
                        direct.NoteD3Reach(binding.device_addr, binding.size, gpu_id,
                                           gpu_generation);
                    }
                    binding = expected;
                    if ((backoff.misses | backoff.level) != 0) {
                        backoff.misses = 0;
                        backoff.level = 0;
                    }
                    return true;
                }
                candidate = false; // no window after all: as before
            }
        }
        // Hits counted in verify too (then compared); those in a would-be backoff are the hits
        // the backoff costs with 1 (ssbo_bind_memo_backoff_lost).
        ++ssbo_bind_memo_counts[SsboMemoCount(candidate ? Nx2Perf::Counter::SsboBindMemoHits
                                                        : Nx2Perf::Counter::SsboBindMemoMisses)];
        if (backed_off && candidate) {
            ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoBackoffLost)];
        }
        // A miss counts toward backoff only when it is the slot's own: another range or write
        // flag than the stored memo's, a stored decision that was not direct, a deferred
        // binding or an image conflict. One from token changes alone (generations, memory
        // manager, an odd device generation, a window gone) or with no memo stored yet
        // (device_addr 0: never stored) neither counts nor ends the streak: global bumps come
        // in bursts and the slots hit again right after. Verify in a would-be backoff: misses
        // not counted (ssbo_bind_memo_backoff as with 1).
        const bool slot_miss = memo.device_addr != 0 &&
                               (!key_match || !memo.valid || binding.deferred ||
                                image_conflict.value_or(false));
        if (!backed_off) {
            if (candidate) {
                if ((backoff.misses | backoff.level) != 0) {
                    backoff.misses = 0;
                    backoff.level = 0;
                }
            } else if (slot_miss && ++backoff.misses >= SsboMemoBackoff::MISSES) {
                backoff.misses = 0;
                backoff.skip = static_cast<u16>(SsboMemoBackoff::RESOLVES << backoff.level);
                if (backoff.level < SsboMemoBackoff::MAX_LEVEL) {
                    ++backoff.level;
                }
            }
        }
        const bool direct = TryDirectStorage(binding, is_written, stage, index, image_conflict);
        if (candidate && (!direct || !SameStorageBinding(expected, binding))) [[unlikely]] {
            NoteSsboBindMemoMismatch("direct decision", stage, index, expected, binding, true,
                                     direct);
        }
        memo = SsboDirectMemo{
            .valid = direct && !binding.deferred && (device_generation & 1) == 0,
            .is_written = is_written,
            .device_addr = binding.device_addr,
            .gpu_addr = binding.gpu_addr,
            .size = binding.size,
            .written_size = binding.written_size,
            .gpu_id = gpu_id,
            .gpu_generation = gpu_generation,
            .device_generation = device_generation,
            .direct_generation = direct_generation,
        };
        return direct;
    }
}

template <class P>
void BufferCache<P>::RefreshRedemotedDirectWrites() {
    // R2 (D3.3 S1): every cache copy (shadow or legacy) over a draw's direct written bytes
    // re-reads them at its next use (its sync waits for the writes): their pages are marked
    // CPU-modified after the draw's binds. Direct pages keep that mark through syncs; pages a
    // legacy sync of the same draw demoted again would otherwise lose it. Not a page with GPU
    // writes in the cache: a CPU-modified page is untracked, and the download would skip them
    // (counted; such a page keeps its copy).
    constexpr u64 PAGE = Nx2Direct::Pages::PAGE_SIZE;
    for (const auto& [addr, size] : direct_written_ranges) {
        // All direct: their CPU-modified marks survive every sync (word managers keep them), so
        // a copy re-reads them anyway; only pages that are not direct any more need the mark.
        if (size == 0 || Nx2Direct::Pages::AllIn(addr, size)) [[likely]] {
            continue;
        }
        const DAddr first = Common::AlignDown(addr, PAGE);
        const DAddr last = Common::AlignUp(addr + size, PAGE);
        if (!IsRegionGpuModified(first, last - first) &&
            !memory_tracker.IsRegionGpuModified(first, last - first)) [[likely]] {
            memory_tracker.MarkRegionAsCpuModified(first, last - first);
            ForgetReadTraps(first, last - first);
            continue;
        }
        for (DAddr page = first; page < last; page += PAGE) {
            if (IsRegionGpuModified(page, PAGE) || memory_tracker.IsRegionGpuModified(page, PAGE)) {
                Nx2Perf::Add(Nx2Perf::Counter::RedemoteRefreshSkippedGpu);
                continue;
            }
            memory_tracker.MarkRegionAsCpuModified(page, PAGE);
            ForgetReadTraps(page, PAGE);
        }
    }
}

template <class P>
std::optional<u64> BufferCache<P>::ProvableWriterReach(const Binding& binding, u32 stage,
                                                       u32 index, bool written) {
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        using C = Nx2Perf::Counter;
        const bool compute = stage == StorageBindingSite::Compute;
        Nx2Perf::Add(compute ? C::SwCompute : C::SwGraphics);
        if (!binding.native) {
            // An exact descriptor size bounds every access.
            Nx2Perf::Add(C::SwProvable);
            return u64{binding.size};
        }
        // Write reach: constant-offset writes (written_size) or the dispatch's write bound.
        std::optional<u64> write_reach;
        if (!written) {
            write_reach = 0;
        } else if (binding.written_size != 0) {
            write_reach = (std::min)(binding.written_size, binding.size);
        } else if (compute && index < NUM_COMPUTE_STORAGE_BUFFERS) {
            const u32 written = ComputeWrittenSize(index, binding, true);
            if (written < binding.size) {
                write_reach = written;
            }
        }
        Nx2Perf::Add(write_reach ? C::SwWriteBounded : C::SwWriteUnknown);
        // Read reach: the binding's read_bound program with the current uniforms.
        std::optional<u64> read_reach;
        const ReadBoundSite* const site =
            stage <= NUM_STAGES && index < NUM_COMPUTE_STORAGE_BUFFERS
                ? &read_bound_sites[stage][index]
                : nullptr;
        if (site == nullptr || site->program == nullptr || site->pointer == 0) {
            Nx2Perf::Add(C::SwReadNoSite);
        } else {
            const auto word = [&](u32 cbuf, u32 offset) {
                return ReachUniformWord(stage, cbuf, offset);
            };
            const std::optional<u32> pointer_word = word(site->cbuf_index, site->cbuf_offset);
            if (!pointer_word || *pointer_word != static_cast<u32>(site->pointer) ||
                site->pointer < binding.gpu_addr) {
                Nx2Perf::Add(C::SwReadPointer);
            } else {
                const bool indirect =
                    compute && kepler_compute->GetIndirectComputeAddress().has_value();
                const auto grid = [&](u32 axis) -> std::optional<u32> {
                    if (!compute || indirect) {
                        return std::nullopt;
                    }
                    const auto& launch = kepler_compute->launch_description;
                    return axis == 0   ? static_cast<u32>(launch.grid_dim_x)
                           : axis == 1 ? static_cast<u32>(launch.grid_dim_y)
                                       : static_cast<u32>(launch.grid_dim_z);
                };
                const std::optional<u64> dynamic = Shader::EvaluateBound(
                    *site->program, static_cast<u32>(site->pointer),
                    static_cast<u32>(binding.gpu_addr), word, grid,
                    [](u32) { return std::optional<std::pair<u32, u32>>{}; });
                if (dynamic) {
                    read_reach = Common::AlignUp(
                        (std::max)(*dynamic, site->pointer - binding.gpu_addr + site->static_size),
                        u64{16});
                } else {
                    Nx2Perf::Add(C::SwReadUnbounded);
                }
            }
        }
        if (read_reach) {
            Nx2Perf::Add(C::SwReadBounded);
        } else {
            Nx2Perf::Add(static_cast<C>(static_cast<u32>(C::SwReadClassStatic) +
                                        (std::min)(binding.read_class, u8{7})));
        }
        if (!write_reach || !read_reach) {
            return std::nullopt;
        }
        Nx2Perf::Add(C::SwProvable);
        const u64 reach = (std::min)(u64{(std::max)(*write_reach, *read_reach)}, u64{binding.size});
        if (!Nx2Perf::enabled) {
            return reach;
        }
        Nx2Perf::Add(reach <= 4_KiB    ? C::SwReachLe4K
                     : reach <= 64_KiB ? C::SwReachLe64K
                     : reach <= 1_MiB  ? C::SwReachLe1M
                     : reach <= 16_MiB ? C::SwReachLe16M
                                       : C::SwReachOver16M);
        const u64 s_bytes = Nx2Direct::Pages::DemotedBytes(binding.device_addr, reach);
        const u64 direct_bytes = Nx2Direct::Pages::DirectBytes(binding.device_addr, reach);
        const u64 pages_bytes =
            Common::AlignUp(binding.device_addr + reach, Nx2Direct::Pages::PAGE_SIZE) -
            Common::AlignDown(binding.device_addr, Nx2Direct::Pages::PAGE_SIZE);
        Nx2Perf::Add(C::SwReachSKib, s_bytes >> 10);
        Nx2Perf::Add(C::SwReachDirectKib, direct_bytes >> 10);
        Nx2Perf::Add(C::SwReachPlainKib,
                     (pages_bytes - (std::min)(pages_bytes, s_bytes + direct_bytes)) >> 10);
        const bool hot = runtime.Direct().CpuHotIn(binding.device_addr, reach);
        if (hot) {
            Nx2Perf::Add(C::SwReachHot);
        } else if (reach <= 1_MiB) {
            Nx2Perf::Add(C::SwProvableSmall);
        }
        return reach;
    }
}

template <class P>
void BufferCache<P>::MeasureWriterAliases(const Binding& binding, u32 stage, u32 index) {
    using C = Nx2Perf::Counter;
    const std::optional<u64> reach = ProvableWriterReach(binding, stage, index);
    if (!reach || *reach == 0) {
        return;
    }
    constexpr u64 PAGE = 4_KiB;
    const DAddr reach_first = Common::AlignDown(binding.device_addr, PAGE);
    const DAddr reach_last = Common::AlignUp(binding.device_addr + *reach, PAGE);
    const DAddr guess_last = Common::AlignUp(binding.device_addr + binding.size, PAGE);
    bool any = false;
    // kind: 0 read-only storage, 1 written storage, 2 texel, 3 uniform.
    const auto check = [&](const Binding& other, u32 kind) {
        if (&other == &binding || other.size == 0 || other.device_addr == 0) {
            return;
        }
        const DAddr begin = other.device_addr;
        const DAddr end = other.device_addr + other.size;
        if (begin < reach_last && reach_first < end) {
            Nx2Perf::Add(static_cast<C>(static_cast<u32>(C::AliasReachRoStorage) + kind));
            any = true;
        } else if (begin < guess_last && reach_first < end) {
            Nx2Perf::Add(static_cast<C>(static_cast<u32>(C::AliasGuessRoStorage) + kind));
            any = true;
        }
    };
    if (stage == StorageBindingSite::Compute) {
        ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 i) {
            check(channel_state->compute_storage_buffers[i],
                  ((channel_state->written_compute_storage_buffers >> i) & 1) != 0 ? 1 : 0);
        });
        ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 i) {
            check(channel_state->compute_texture_buffers[i], 2);
        });
        ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 i) {
            check(channel_state->compute_uniform_buffers[i], 3);
        });
    } else {
        for (size_t s = 0; s < NUM_STAGES; ++s) {
            ForEachEnabledBit(channel_state->enabled_storage_buffers[s], [&](u32 i) {
                check(channel_state->storage_buffers[s][i],
                      ((channel_state->written_storage_buffers[s] >> i) & 1) != 0 ? 1 : 0);
            });
            ForEachEnabledBit(channel_state->enabled_texture_buffers[s], [&](u32 i) {
                check(channel_state->texture_buffers[s][i], 2);
            });
            ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[s], [&](u32 i) {
                check(channel_state->uniform_buffers[s][i], 3);
            });
        }
    }
    if (!any) {
        Nx2Perf::Add(C::AliasNone);
    }
}

template <class P>
bool BufferCache<P>::BindShadowWriter(Buffer& buffer, const Binding& binding, u32 written) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        // At most the range routing checked (a window, all direct).
        written = (std::min)(written, binding.written_size != 0
                                          ? (std::min)(binding.written_size, binding.size)
                                          : binding.size);
        if (binding.buffer_id == NULL_BUFFER_ID) {
            written = 0;
        }
        if (written == 0) {
            // The snapshot only: nothing is written back.
            sync_no_demote = true;
            SCOPE_EXIT {
                sync_no_demote = false;
            };
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            return true;
        }
        // The one admission of the write-back (the flush only records and publishes): its
        // window slice resolved, G over the written bytes on that backing before the snapshot
        // (guest accesses of them wait until the write-back ran: no guest store between the
        // snapshot and the write-back is lost), and the snapshot itself, all under one device
        // mapping generation: the snapshot reads through the device address again, so a remap
        // in between could read another backing than the leased one. One retry, then legacy
        // (the caller's writer sync re-reads and demotes). Only inside a record window: the
        // flush's copy must count for the command buffer the lease protects.
        if (!runtime.InRecordWindow()) [[unlikely]] {
            return false;
        }
        using DirectT = std::remove_reference_t<decltype(direct)>;
        std::optional<typename DirectT::Slice> slice;
        u64 generation = 0;
        bool accepted = false;
        for (int attempt = 0; attempt < 2 && !accepted; ++attempt) {
            if (attempt != 0) {
                Nx2Perf::Add(Nx2Perf::Counter::WriterRouteRemapRetries);
            }
            // Even: a Map/Unmap in progress elsewhere is waited out, not an attempt used (bounded:
            // past it the legacy writer path).
            if (!StableMappingGeneration(generation)) {
                return false;
            }
            typename DirectT::Fallback why{};
            slice = direct.Resolve(binding.device_addr, written, true, why);
            if (!slice) {
                return false;
            }
            // A backing page that gained another device mapping since routing: not eligible
            // (the unchanged generation below validates this read with the rest).
            if (device_memory.AnyBackingMultiMapped(binding.device_addr, binding.size)) {
                return false;
            }
            bool raced = false;
            if (!direct.NoteGpuAccess(binding.device_addr, written, slice->host, true, true,
                                      DirectT::LeaseOrigin::Storage, DirectT::AccessRefusable,
                                      generation, &raced)) {
                if (raced) {
                    continue; // a remap since the resolve: nothing demoted, the next attempt
                }
                return false;
            }
            direct.AcknowledgeProtection();
            {
                // The snapshot: guest memory after the direct writes recorded so far, no demote.
                sync_no_demote = true;
                SCOPE_EXIT {
                    sync_no_demote = false;
                };
                SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            }
            // Strict: the generation unchanged across the resolve, the lease and the snapshot.
            // A later walk proving the range maps the backing again would not prove the
            // snapshot read it (a remap and back in between).
            std::atomic_thread_fence(std::memory_order_acquire); // the snapshot, then the confirm
            accepted = device_memory.MappingGeneration() == generation && !RemapCheckFires();
        }
        if (!accepted) {
            Nx2Perf::Add(Nx2Perf::Counter::WriterRouteRemapRaced);
            return false;
        }
        {
            pending_writebacks.push_back({.handle = buffer.Handle(),
                                          .offset = buffer.Offset(binding.device_addr),
                                          .addr = binding.device_addr,
                                          .window = slice->buffer,
                                          .window_offset = slice->offset,
                                          .host = slice->host,
                                          .generation = generation,
                                          .size = written});
            // EDEN_NX2_COH: written through the cache copy, copied back into the window after
            // the operation (the writer is the buffer copy)
            CohBindWritten(binding.buffer_id, Coh::ViewBuffer, binding.device_addr, written,
                           binding.size_source, coh_bind_bounded | (binding.written_size != 0),
                           true);
            // Images over the bytes are uploaded again at their next use (as for direct writes);
            // command data on them counts as GPU-written (the DMA pusher's native paths).
            direct_written_ranges.emplace_back(binding.device_addr, written);
            if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
                Tegra::Nx2MarkGpuWritten(binding.device_addr, written);
            }
        }
        return true;
    }
}

template <class P>
void BufferCache<P>::CancelWriteBacks() {
    if (!pending_writebacks.empty()) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackCancelled, pending_writebacks.size());
        pending_writebacks.clear();
    }
}

template <class P>
void BufferCache<P>::FlushWriteBacks(bool graphics) {
    if constexpr (!IS_OPENGL) {
        if (pending_writebacks.empty()) [[likely]] {
            return;
        }
        auto& direct = runtime.Direct();
        if (!runtime.InRecordWindow()) [[unlikely]] {
            // BindShadowWriter admits only inside one, and the window closes after this flush.
            Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackOutsideWindow);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_CRITICAL(HW_GPU, "nx2direct: {} shadow writer write-backs flushed outside a "
                                     "record window",
                             pending_writebacks.size());
            }
        }
        for (const WriteBack& wb : pending_writebacks) {
            if (WriteBackSubmitFires()) [[unlikely]] {
                // EDEN_NX2_DIRECT_TEST=wbsubmit: a submit inside the window
                if (!runtime.Finish()) [[unlikely]] {
                    return;
                }
            }
            // Into the window slice the bind admitted (resolved, leased, acknowledged there),
            // always: the copy lands in the backing that lease protects, whatever wb.addr maps
            // now. No lease here: the bind's covers the command buffer this window records into.
            typename std::remove_reference_t<decltype(direct)>::Slice into{};
            into.buffer = wb.window;
            into.offset = wb.window_offset;
            into.host = wb.host;
            direct.RecordCopyToSlice(wb.handle, wb.offset, into, wb.size);
            // The pending write is published under wb.addr only while it still maps that backing
            // (a seqlock read: a Map in progress elsewhere is waited out, not taken as a remap;
            // past the bounded wait it is published, the conservative answer).
            u64 generation = 0;
            bool mapped = !StableMappingGeneration(generation) ||
                          (generation == wb.generation && !RemapCheckFires());
            if (!mapped) {
                Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackWalks);
                mapped = StillMapsBacking(wb.addr, wb.size, wb.host);
            }
            if (!mapped) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackRemapped);
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_CRITICAL(HW_GPU,
                                 "nx2direct: shadow writer write-back {:#x}+{:#x}: device range "
                                 "remapped since the bind, written into the leased backing "
                                 "only (no pending write noted)",
                                 wb.addr, wb.size);
                }
                continue;
            }
            PublishGuestWrite(wb.addr, wb.size);
            if (Nx2Direct::Pages::DemotedIn(wb.addr, wb.size) ||
                !Nx2Direct::Pages::AllIn(wb.addr, wb.size)) {
                // Its pages went class S meanwhile (another copy of the draw synced them): guest
                // memory gets the bytes anyway (the cache copy holds the same ones after the
                // draw, so the class S copies stay authoritative and equal).
                Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackForced);
                // Class S: the registered cache copies are authoritative. One a join made after
                // the bind (not the buffer the draw wrote) still holds the pre-draw bytes:
                // exactly the written bytes are copied into it too (its other bytes, GPU-written
                // ones included, stay).
                ForEachBufferInRange(wb.addr, wb.size, [&](BufferId, Buffer& buffer) {
                    if (buffer.Handle() == wb.handle) {
                        return;
                    }
                    const DAddr begin = (std::max)(wb.addr, buffer.CpuAddr());
                    const DAddr end =
                        (std::min)(wb.addr + wb.size, buffer.CpuAddr() + buffer.SizeBytes());
                    if (begin >= end) {
                        return;
                    }
                    typename std::remove_reference_t<decltype(direct)>::Slice copy{};
                    copy.buffer = buffer.Handle();
                    copy.offset = buffer.Offset(begin);
                    buffer.MarkUsage(copy.offset, end - begin);
                    direct.RecordCopyToSlice(wb.handle, wb.offset + (begin - wb.addr), copy,
                                             end - begin);
                    Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackReplacements);
                });
            }
            Nx2Perf::Add(Nx2Perf::Counter::WriterWritebacks);
            Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackBytes, wb.size);
            if (graphics) {
                Nx2Perf::Add(Nx2Perf::Counter::WriterWritebackPassBreaks);
            }
        }
        pending_writebacks.clear();
    }
}

template <class P>
bool BufferCache<P>::DeferPointers() {
    // Don't wait for pending pointer words. The OoT vegetation flash that the per-frame wait used
    // to hide was the macro occlusion read racing its report (fixed by the occlusion read wait and
    // the occlusion test HLE), not these bindings.
    return Nx2Direct::Enabled();
}

template <class P>
bool BufferCache<P>::DirectFeasible(const Binding& binding, bool is_written) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // TryDirectStorage's tests up to the window, without counters or side effects (HostRange
        // without its heal: the acting resolve heals and counts).
        if (!Nx2Direct::Enabled() || binding.device_addr == 0 || binding.size == 0 ||
            !gpu_memory->DirectAllowed() || (is_written && Nx2Direct::Get().ro_only) ||
            (is_written && direct_image_conflict &&
             direct_image_conflict(binding.device_addr, binding.written_size != 0
                                                            ? binding.written_size
                                                            : binding.size)) ||
            Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size) ||
            gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) < binding.size) {
            return false;
        }
        typename std::remove_reference_t<decltype(runtime.Direct())>::Fallback why{};
        return runtime.Direct().HostRange(binding.device_addr, binding.size, why, false) != nullptr;
    }
}

template <class P>
void BufferCache<P>::RemakeDeferred(Binding& binding, const DeferredPointer& deferred,
                                    GPUVAddr* pointer, u64* size_word) {
    if constexpr (!IS_OPENGL) {
        // The legacy copy covers only where the pointer points: wait for its writer, read again.
        const std::optional<DAddr> slot =
            deferred.slot != 0 ? std::optional<DAddr>{deferred.slot}
                               : gpu_memory->GpuToCpuAddress(deferred.ssbo_addr);
        if (slot && !runtime.Direct().WaitWrites(*slot, 16)) [[unlikely]] {
            binding = NULL_BINDING;
            return;
        }
        binding = StorageBufferBinding(deferred.ssbo_addr, deferred.cbuf_index,
                                       deferred.is_written, deferred.native, deferred.site,
                                       pointer, nullptr, size_word);
    }
}

template <class P>
void BufferCache<P>::SettleDeferredPointer(Binding& binding, const DeferredPointer& deferred,
                                           bool host_base, bool indirect, GPUVAddr* pointer,
                                           u64* size_word) {
    using Counter = Nx2Perf::Counter;
    if (std::exchange(Common::Nx2Direct::t_read_deferred, false) || binding.deferred)
        [[unlikely]] {
        if (binding.deferred && runtime.Direct().SlotMoving(deferred.slot)) [[unlikely]] {
            // Its words moved under a deferred binding before (a miss): wait for it from now on.
            Nx2Perf::Add(Counter::PointerWaitMoved);
            RemakeDeferred(binding, deferred, pointer, size_word);
            return;
        }
        if (binding.deferred && DirectFeasible(binding, deferred.is_written)) {
            Nx2Perf::Add(Counter::PointerDeferred);
            return;
        }
        // Not a direct binding (or none, from a pointer still being written): wait after all.
        Nx2Perf::Add(Counter::PointerWaitLegacy);
        RemakeDeferred(binding, deferred, pointer, size_word);
        return;
    }
    if (std::exchange(Common::Nx2Direct::t_pointer_waited, false)) [[unlikely]] {
        Nx2Perf::Add(!DeferPointers() ? Counter::PointerWaitOff
                     : indirect       ? Counter::PointerWaitIndirect
                     : !host_base     ? Counter::PointerWaitNoBases
                                      : Counter::PointerWaitOther);
    }
}

template <class P>
auto BufferCache<P>::ResolveDirectGeometry(DAddr device_addr, u32 size) {
    using Result = std::optional<std::pair<typename Runtime::DirectBufferHandle, u32>>;
    if constexpr (IS_OPENGL) {
        return Result{};
    } else {
        if (size == 0 || !Nx2Direct::Pages::AnyIn(device_addr, size)) [[likely]] {
            return Result{};
        }
        if (Nx2Direct::Pages::DemotedIn(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectViFallbackDemoted);
            return Result{};
        }
        if (!Nx2Direct::Pages::AllIn(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectViFallbackPartial);
            return Result{};
        }
        auto& direct = runtime.Direct();
        if (direct.CpuHotIn(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRouteGeometry); // D3.3 S1: a shadow
            return Result{};
        }
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const auto slice = direct.Resolve(device_addr, size, true, why);
        if (!slice) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectViFallbackWindow);
            return Result{};
        }
        if (slice->offset + size > (std::numeric_limits<u32>::max)()) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectViFallbackOffset);
            return Result{};
        }
        // Class R for the work recorded now; the hazards are keyed by host address (KK 0159).
        if (!direct.NoteGpuAccess(device_addr, size, slice->host, false, true,
                                  std::remove_reference_t<decltype(direct)>::LeaseOrigin::Geometry)) {
            return Result{}; // direct_refused_lease
        }
        return Result{std::make_pair(slice->buffer, static_cast<u32>(slice->offset))};
    }
}

template <class P>
bool BufferCache<P>::BindSnapshotUniform(DAddr device_addr, u32 size, u32 binding_index,
                                         const u8*& bytes) {
    if constexpr (IS_OPENGL || NEEDS_BIND_UNIFORM_INDEX) {
        return false;
    } else {
        if (size == 0 || !DeferPointers() ||
            !Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[likely]] {
            return false;
        }
        auto& direct = runtime.Direct();
        if (!direct.WritePending(device_addr, size)) [[likely]] {
            return false;
        }
        // Only where guest memory is the one copy of every byte (direct, not demoted): a legacy
        // copy's GPU-written bytes or queued data would be lost (the regular path waits).
        if (!Nx2Direct::Pages::AllIn(device_addr, size) ||
            Nx2Direct::Pages::DemotedIn(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::UboSnapshotFallback);
            return false;
        }
        if (direct.CpuHotIn(device_addr, size)) {
            // D3.3 S1: no patch reads (R leases) over CPU-hot pages; the regular path waits.
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRouteUniformPatch);
            return false;
        }
        using Slice = typename std::remove_reference_t<decltype(direct)>::Slice;
        struct Patch {
            DAddr begin;
            u64 size;
            Slice slice;
        };
        boost::container::small_vector<Patch, 4> patches;
        bool ok = true;
        for (const auto& [begin, end] : direct.PendingWritesIn(device_addr, size)) {
            typename std::remove_reference_t<decltype(direct)>::Fallback why{};
            u8* const host = direct.HostRange(begin, end - begin, why);
            const auto slice = host != nullptr ? direct.Acquire(host, end - begin, true, why)
                                               : std::nullopt;
            if (!slice) {
                ok = false;
                break;
            }
            patches.push_back({begin, end - begin, *slice});
        }
        // Read on the GPU timeline after their writers: guest writes wait meanwhile (R). Every
        // patch's lease before the buffer is bound: a refused one leaves the regular path.
        for (const Patch& patch : patches) {
            if (!ok) {
                break;
            }
            ok = direct.NoteGpuAccess(
                patch.begin, patch.size, patch.slice.host, false, true,
                std::remove_reference_t<decltype(direct)>::LeaseOrigin::UniformPatch);
        }
        if (!ok || patches.empty()) {
            // The regular path reads guest memory and waits for the writes.
            Nx2Perf::Add(Nx2Perf::Counter::UboSnapshotFallback);
            return false;
        }
        const auto ref = runtime.BindMappedUniformBufferRef(size);
        {
            // Guest memory as it is now; the pending bytes are copied over it on the GPU.
            Common::Nx2Direct::ReaderSiteScope reader_site{3};
            device_memory.ReadBlockUnsafe(device_addr, ref.mapped_span.data(), size);
            Common::Nx2Direct::t_read_deferred = false;
        }
        Nx2Perf::Add(Nx2Perf::Counter::CcUboSnapshotBytes, size); // copycensus
        for (const Patch& patch : patches) {
            direct.RecordCopyFromSlice(patch.slice, patch.size, ref.buffer,
                                       ref.offset + (patch.begin - device_addr));
        }
        Nx2Perf::Add(Nx2Perf::Counter::UboSnapshots);
        // The CPU's bytes are not what the shader reads where the GPU patches them: no CPU view
        // (ComputeUniformWord unknown, write bounds fall back to the whole binding).
        bytes = nullptr;
        (void)binding_index;
        return true;
    }
}

template <class P>
void BufferCache<P>::NoteHandoffPending(DAddr addr, u64 size, const char* what) {
    if constexpr (!IS_OPENGL) {
        if (Nx2Direct::Pages::AnyIn(addr, size) && runtime.Direct().WritePending(addr, size))
            [[unlikely]] {
            // Direct to legacy over GPU writes not known run: the legacy copy's upload must wait
            // for them (BeforeGuestRead); counted to check that against image errors.
            Nx2Perf::Add(Nx2Perf::Counter::DirectHandoffPending);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                LOG_INFO(HW_GPU, "nx2direct: {} over pending direct writes {:#x}+{:#x} (stage {})",
                         what, addr, size, nx2_mark_stage);
            }
        }
    }
}

template <class P>
void BufferCache<P>::ReconcileDirectAliases(bool graphics) {
    if constexpr (IS_OPENGL) {
        return;
    } else {
        if (!Nx2Direct::Enabled()) [[likely]] {
            return;
        }
        struct Entry {
            Binding* binding;
            bool written;
            size_t stage;
            u32 index;
            bool is_storage;
        };
        // Storage buffers, and texel/image buffers (always legacy copies) aliasing them.
        std::array<Entry, NUM_STAGES * (NUM_STORAGE_BUFFERS + NUM_TEXTURE_BUFFERS) +
                              NUM_COMPUTE_STORAGE_BUFFERS + NUM_TEXTURE_BUFFERS>
            entries;
        size_t count = 0;
        bool any_direct = false;
        const auto add = [&](Binding& binding, bool written, size_t stage, u32 index,
                             bool is_storage) {
            if (binding.size == 0 || count == entries.size()) {
                return;
            }
            entries[count++] = {&binding, written, stage, index, is_storage};
            any_direct |= binding.direct;
        };
        if (graphics) {
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                    add(channel_state->storage_buffers[stage][index],
                        ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0, stage,
                        index, true);
                });
                ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
                    add(channel_state->texture_buffers[stage][index],
                        ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0, stage,
                        index, false);
                });
            }
        } else {
            ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
                add(channel_state->compute_storage_buffers[index],
                    ((channel_state->written_compute_storage_buffers >> index) & 1) != 0, 5, index,
                    true);
            });
            ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
                add(channel_state->compute_texture_buffers[index],
                    ((channel_state->written_compute_texture_buffers >> index) & 1) != 0, 5, index,
                    false);
            });
        }
        const auto overlaps = [](const Binding& a, const Binding& b) {
            return a.device_addr < b.device_addr + b.size && b.device_addr < a.device_addr + a.size;
        };
        // D3.3 S5: a shadow writer shares its bytes with no other binding of the draw (its group
        // would need one backing and its write-back would race theirs): else a legacy writer.
        for (size_t i = 0; i < count; ++i) {
            Binding& binding = *entries[i].binding;
            if (!binding.writeback) [[likely]] {
                continue;
            }
            for (size_t j = 0; j < count; ++j) {
                if (j != i && overlaps(binding, *entries[j].binding)) {
                    binding.writeback = false;
                    DemoteForLegacyWrite(binding, true, static_cast<u32>(entries[i].stage),
                                         entries[i].index, true);
                    Nx2Perf::Add(Nx2Perf::Counter::WriterRouteHotLegacy);
                    break;
                }
            }
        }
        if (!any_direct) [[likely]] {
            return;
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < count; ++i) {
                Entry& a = entries[i];
                Binding& binding = *a.binding;
                if (!binding.direct) {
                    continue;
                }
                bool legacy = Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size);
                // A legacy multi-range binding reads all of its segments (D4 step 1 review). A
                // legacy writer counts by whole pages: on a page it shares with a direct writer
                // its GPU marks and the direct bytes can't both be kept (a CPU-modified page is
                // untracked), so both go to one backing.
                const auto& segments = graphics ? graphics_segments : compute_segments;
                const auto overlaps_legacy = [&](const Binding& other, bool other_written) {
                    const auto overlaps_range = [&](DAddr addr, u64 size) {
                        constexpr u64 PAGE = Nx2Direct::Pages::PAGE_SIZE;
                        Binding range{};
                        range.device_addr = other_written ? Common::AlignDown(addr, PAGE) : addr;
                        range.size = static_cast<u32>(
                            (other_written ? Common::AlignUp(addr + size, PAGE) : addr + size) -
                            range.device_addr);
                        return overlaps(binding, range);
                    };
                    if (other.segment_count == 0) {
                        return overlaps_range(other.device_addr, other.size);
                    }
                    if (other.segment_first + other.segment_count > segments.size()) {
                        return true; // not this pass's segments: assume an overlap
                    }
                    for (u32 s = 0; s < other.segment_count; ++s) {
                        const MultiRangeSegment& segment = segments[other.segment_first + s];
                        if (overlaps_range(segment.device_addr, segment.size)) {
                            return true;
                        }
                    }
                    return false;
                };
                // Read-only shadows and direct readers of the same bytes read the same guest
                // memory: only a writer joins the group (D3.3 S5 brings shadow writers).
                for (size_t j = 0; j < count && !legacy; ++j) {
                    const Entry& b = entries[j];
                    legacy = j != i && !b.binding->direct &&
                             (a.written || b.written) && overlaps_legacy(*b.binding, b.written);
                }
                if (!legacy) {
                    continue;
                }
                Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackAlias);
                NoteHandoffPending(binding.device_addr, binding.size, "alias fallback");
                binding.direct = false;
                if (binding.deferred && a.is_storage) [[unlikely]] {
                    Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
                    GPUVAddr pointer = 0;
                    if (graphics) {
                        RemakeDeferred(binding, deferred_pointers[a.stage][a.index], &pointer);
                    } else {
                        RemakeDeferred(binding, compute_deferred_pointers[a.index], &pointer);
                        if (compute_write_bounds[a.index].program != nullptr) {
                            compute_write_bounds[a.index].pointer = pointer;
                        }
                    }
                    read_bound_sites[a.stage][a.index].pointer = pointer;
                }
                DemoteForLegacyWrite(binding, a.written, a.stage, a.index, true);
                binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
                RejectPastPageTable(binding, graphics ? "storage" : "compute storage", a.stage,
                                    a.index, a.written);
                ResolveMultiRangeStorage(binding, a.written,
                                         graphics ? graphics_segments : compute_segments);
                changed = true;
            }
        }
    }
}

template <class P>
void BufferCache<P>::DemoteForLegacyWrite(const Binding& binding, bool is_written, u32 stage,
                                          u32 index, bool alias) {
    if (!is_written || binding.writeback) [[likely]] {
        return; // a shadow writer's pages stay direct (its write-back reaches guest memory)
    }
    // The bytes the shader can write (SDR N3): its constant-offset writes (written_size), a
    // compute write bound for this dispatch (the uniforms resolved now), else all of the binding.
    // The rest of it is synchronized from guest memory like a read-only binding's.
    u32 written = binding.written_size != 0 ? (std::min)(binding.written_size, binding.size)
                                            : binding.size;
    if (binding.written_size == 0 && stage == StorageBindingSite::Compute &&
        index < NUM_COMPUTE_STORAGE_BUFFERS) {
        written = (std::min)(ComputeWrittenSize(index, binding, true), binding.size);
    }
    if (written < binding.size) {
        Nx2Perf::Add(Nx2Perf::Counter::LegacyWriteCutKib, (binding.size - written) >> 10);
    }
    if (!Nx2Direct::Pages::AnyIn(binding.device_addr, written)) [[likely]] {
        return;
    }
    // A cache copy the GPU writes over direct pages: a second writer of those bytes. They become
    // class S (legacy, sticky) before the copy is synchronized (from guest memory, after the
    // direct writes recorded so far: the reads wait), so there is one copy again.
    NoteHandoffPending(binding.device_addr, written, "written legacy storage");
    Nx2Direct::Pages::DemoteFor(binding.device_addr, written, "written legacy storage, stage",
                                nx2_mark_stage,
                                alias ? Nx2Direct::Pages::Source::Alias
                                      : Nx2Direct::Pages::Source::LegacyWrite);
    Nx2Perf::Add(Nx2Perf::Counter::DirectDemotes);
    Nx2Perf::Add(Nx2Perf::Counter::DemoteLegacyWritten);
}

template <class P>
bool BufferCache<P>::EnsureDirect(DAddr addr, u64 size, u64 walked_generation) {
    if (Nx2Direct::Pages::AllIn(addr, size)) [[likely]] {
        return true;
    }
    // The caller's walk found the pages leasable at walked_generation or later; a device Map
    // since may have retired their bits before this mark sets them (a Map's retire comes before
    // its final generation bump), so a generation that moved means walking again.
    const u64 generation = walked_generation;
    Nx2Direct::Pages::Mark(addr, size, [&](DAddr begin, DAddr end) {
        const u64 length = end - begin;
        Nx2Perf::Add(Nx2Perf::Counter::DirectConvertPages, length / Nx2Direct::Pages::PAGE_SIZE);
        // GPU writes the cache holds and guest memory lacks go there first: from now on guest
        // memory is the one copy.
        if (IsRegionGpuModified(begin, length) ||
            memory_tracker.IsRegionGpuModified(begin, length)) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectConvertFlushes);
            DownloadMemory(begin, length);
        }
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Unmark(PageCensus::Kind::CpuInvalidate, begin, length);
        }
        ClearDownload(begin, length);
        gpu_modified_ranges.Subtract(begin, length);
        memory_tracker.UnmarkRegionAsGpuModified(begin, length);
    });
    // CPU modified and untracked: the cache stops write-protecting the pages (no precise stores,
    // transfers or read faults for them) and re-reads them whenever a copy of them is used.
    memory_tracker.MarkRegionAsCpuModified(Common::AlignDown(addr, Nx2Direct::Pages::PAGE_SIZE),
                                           Common::AlignUp(addr + size, Nx2Direct::Pages::PAGE_SIZE) -
                                               Common::AlignDown(addr, Nx2Direct::Pages::PAGE_SIZE));
    ForgetReadTraps(Common::AlignDown(addr, Nx2Direct::Pages::PAGE_SIZE),
                    Common::AlignUp(addr + size, Nx2Direct::Pages::PAGE_SIZE) -
                        Common::AlignDown(addr, Nx2Direct::Pages::PAGE_SIZE));
    // A Map or Unmap in progress or done since the walk: walk again. A failed walk takes the
    // unleasable pages out again (plain pages, the cache state above is right for them too) and
    // keeps the range legacy.
    if ((generation & 1) != 0 || device_memory.MappingGeneration() != generation) [[unlikely]] {
        bool unleasable = false;
        if (device_memory.HostSpan(addr, size, unleasable) == nullptr) {
            // Every unleasable page of the range, not only the first (HostSpan stops there or
            // at nothing when it failed for contiguity first).
            u64 retired = 0;
            device_memory.ForEachUnleasable(addr, size, [&](DAddr begin, u64 bytes) {
                retired += Nx2Direct::Pages::Retire(begin, bytes);
            });
            unleasable |= retired != 0;
            if (unleasable) {
                Nx2Perf::Add(Nx2Perf::Counter::DirectConvertRaced);
            } else {
                // Still leasable, but no longer one host range (or a page unmapped): the bits
                // stay (the process's own remaps keep theirs), only this use goes legacy.
                Nx2Perf::Add(device_memory.GetPointer<u8>(addr) == nullptr
                                 ? Nx2Perf::Counter::DirectFallbackUnmapped
                                 : Nx2Perf::Counter::DirectFallbackNonContiguous);
            }
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                if (unleasable) {
                    LOG_WARNING(HW_GPU,
                                "nx2direct: conversion of {:#x}+{:#x} raced a device remap to an "
                                "owner no lease protects: {} pages plain again, legacy",
                                addr, size, retired);
                } else {
                    LOG_WARNING(HW_GPU,
                                "nx2direct: conversion of {:#x}+{:#x} raced a device remap: no "
                                "longer one host range, legacy (direct bits kept)",
                                addr, size);
                }
            }
            return false;
        }
    }
    return true;
}

template <class P>
bool BufferCache<P>::DirectWholeMarks() {
    // EDEN_NX2_DIRECT_WHOLE_MARKS=1: every written binding counts as written whole.
    static const bool whole_marks = [] {
        const char* value = std::getenv("EDEN_NX2_DIRECT_WHOLE_MARKS");
        return value != nullptr && value[0] == '1';
    }();
    return whole_marks;
}

template <class P>
u32 BufferCache<P>::DirectWrittenBytes(const Binding& binding, bool is_written, u32 written) {
    if (!is_written || written == 0) {
        return 0;
    }
    return DirectWholeMarks() ? binding.size : (std::min)(written, binding.size);
}

template <class P>
bool BufferCache<P>::AdmitDirectStorage(const Binding& binding, bool is_written, u32 stage,
                                        u32 index, u32 written, bool shader_bound, u8 flags) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        // The slice resolved under a sampled generation: a refusal after a device remap since
        // (the old mapping's backing in the slice) demotes nothing and is resolved and leased
        // once more (direct_lease_raced); only one under an unchanged generation is final.
        for (int attempt = 0; attempt < 2; ++attempt) {
            const u64 generation = device_memory.MappingGeneration();
            typename std::remove_reference_t<decltype(direct)>::Fallback why{};
            const auto slice = direct.Resolve(binding.device_addr, binding.size, true, why);
            if (!slice) {
                // A resolve under an odd or moved generation may have seen a remap in progress:
                // resolved once more, as a raced lease.
                if (attempt == 0 && ((generation & 1) != 0 ||
                                     device_memory.MappingGeneration() != generation)) {
                    Nx2Perf::Add(Nx2Perf::Counter::DirectLeaseRaced);
                    continue;
                }
                return false;
            }
            bool raced = false;
            if (!LeaseDirectStorage(binding, DirectWrittenBytes(binding, is_written, written),
                                    slice->host, flags, generation, &raced)) {
                if (attempt == 0 && raced) {
                    continue;
                }
                return false;
            }
            if (stage <= StorageBindingSite::Compute && index < NUM_COMPUTE_STORAGE_BUFFERS) {
                direct_admissions[stage][index] = DirectAdmission{
                    .buffer = slice->buffer,
                    .address = slice->address,
                    .offset = slice->offset,
                    .host = slice->host,
                    .written = is_written ? written : 0,
                    .shader_bound = shader_bound,
                    .bound_proven = coh_bound_proven,
                    .pass = update_pass,
                };
            }
            return true;
        }
        return false;
    }
}

template <class P>
bool BufferCache<P>::AdmitComputeStorage() {
    if constexpr (IS_OPENGL) {
        return true;
    } else {
        constexpr u32 stage = StorageBindingSite::Compute;
        auto& direct = runtime.Direct();
        using DirectT = std::remove_reference_t<decltype(direct)>;
        bool all = true;
        ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
            const Binding& binding = channel_state->compute_storage_buffers[index];
            if (!binding.direct) {
                return;
            }
            const bool is_written =
                ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
            if (Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) [[unlikely]] {
                // A uniform buffer's read-only sync demoted pages it overlaps since routing:
                // class S is legacy, re-routed (as a refusal, counted apart: no lease refused).
                compute_reroute_slots |= u64{1} << index;
                Nx2Perf::Add(Nx2Perf::Counter::DirectRerouteDemoted);
                all = false;
                return;
            }
            // The extent from the uniform buffers as bound for this dispatch.
            bool shader_bound = false;
            const u32 written =
                is_written ? ComputeWrittenSize(index, binding, false, &shader_bound) : 0;
            if (!AdmitDirectStorage(binding, is_written, stage, index, written, shader_bound,
                                    DirectT::AccessRefusable | DirectT::AccessBind)) {
                // Every refusal of this pass collected; the update re-routes them legacy.
                compute_reroute_slots |= u64{1} << index;
                Nx2Perf::Add(Nx2Perf::Counter::DirectBindRerouted);
                all = false;
            }
        });
        return all;
    }
}

template <class P>
bool BufferCache<P>::LeaseDirectStorage(const Binding& binding, u32 written_bytes, u64 host,
                                        u8 flags, u64 resolved_generation, bool* raced) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // Class G where it writes, class R for the rest: protected for the guest until this
        // work completed, on the backing `host` (the window slice's) reaches. A native binding's
        // size is a guess (up to 64 MiB): the shader may read far less.
        auto& direct = runtime.Direct();
        using Origin = typename std::remove_reference_t<decltype(direct)>::LeaseOrigin;
        if (written_bytes != 0 &&
            !direct.NoteGpuAccess(binding.device_addr, written_bytes, host, true, true,
                                  Origin::Storage, flags, resolved_generation, raced)) {
            return false;
        }
        // A refused R tail leaves the G part's lease in place: it protects the pages for this
        // tick and is released with it (no GPU work is recorded over them; harmless).
        return binding.size <= written_bytes ||
               direct.NoteGpuAccess(binding.device_addr + written_bytes,
                                    binding.size - written_bytes, host + written_bytes, false,
                                    !binding.native, Origin::Storage, flags,
                                    resolved_generation, raced);
    }
}

template <class P>
bool BufferCache<P>::BindDirectStorage(const Binding& binding, bool is_written, u32 stage,
                                       u32 index, DirectAdmission& admission,
                                       const DeferredPointer& deferred) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // D3ResolveNs here: the notes and the bind only (the resolve and the lease are in the
        // admission, at routing or AdmitComputeStorage).
        Nx2Perf::ScopedNs d3_ns{Nx2Perf::Counter::D3ResolveNs, Nx2Perf::D3Stats()};
        auto& direct = runtime.Direct();
        if (admission.pass != update_pass) [[unlikely]] {
            // Every direct binding is admitted in its update pass (routing, or
            // AdmitComputeStorage): a tripwire. Admitted now with the current split (the
            // binding's written size; compute: the bound uniforms' write bound), not refusable
            // by the test hooks; bound as none only if that is refused.
            Nx2Perf::Add(Nx2Perf::Counter::DirectAdmissionStale);
            bool shader_bound = false;
            const u32 split =
                stage != StorageBindingSite::Compute
                    ? (binding.written_size != 0 ? binding.written_size : binding.size)
                : is_written ? ComputeWrittenSize(index, binding, false, &shader_bound)
                             : 0;
            const bool admitted =
                AdmitDirectStorage(binding, is_written, stage, index, split, shader_bound, 0);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_CRITICAL(HW_GPU,
                             "nx2direct: direct binding {:#x}+{:#x} without an admission of this "
                             "pass: {}",
                             binding.device_addr, binding.size,
                             admitted ? "admitted at the bind" : "refused, bound as none");
            }
            if (!admitted) {
                Nx2Perf::Add(Nx2Perf::Counter::DirectBindNone);
                return false;
            }
        }
        const u32 written = admission.written;
        Nx2Perf::Add(Nx2Perf::Counter::DirectBindings);
        const bool writes = is_written && written != 0;
        static const u64 watch = [] {
            const char* value = std::getenv("EDEN_NX2_DIRECT_WATCH");
            return value != nullptr ? std::strtoull(value, nullptr, 16) : u64{0};
        }();
        if (watch != 0 && binding.device_addr <= watch &&
            watch < binding.device_addr + binding.size) [[unlikely]] {
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 40) {
                LOG_INFO(HW_GPU, "nx2direct: watch {:#x} in binding {:#x}+{:#x} written {:#x} "
                                 "stage {} cs {:016x} tick {}",
                         watch, binding.device_addr, binding.size, writes ? written : 0,
                         nx2_mark_stage, Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                         runtime.CurrentTick());
            }
        }
        const u32 written_bytes = DirectWrittenBytes(binding, is_written, written);
        std::optional<Nx2Perf::CsPhaseScope> cs_phase{std::in_place,
                                                      Nx2Perf::CsPhase::MarkWritten};
        // Admitted (leased over this slice, this extent) in this pass: only the notes and the
        // bind remain, nothing here can refuse.
        if (writes) {
            // cs_mark_written_calls / _bytes; cs_mark_repeat_*: written in this tick already.
            Nx2Perf::CsNoteMarkWritten(written_bytes, [&] {
                return direct.WrittenThisTick(binding.device_addr, written_bytes);
            });
            Nx2Perf::Add(Nx2Perf::Counter::DirectBindingsWritten);
            Nx2Perf::Add(Nx2Perf::Counter::WriterRouteDirect); // at bind: once per draw
            if (written_bytes >= binding.size) {
                Nx2Diag::Note(Nx2Diag::Counter::DirectWrittenWhole, [&] {
                    return fmt::format("{:#x}+{:#x} stage {}", binding.device_addr, binding.size,
                                       nx2_mark_stage);
                });
            }
            // The bytes the shader can write, as the cache's GPU-modified marks have them
            // (written_size, ComputeWrittenSize): a native binding runs to the end of its
            // mapping, and what else lives there (command data the DMA pusher reads, MKW's macro
            // parameters) must not wait for this work. Images over them are invalidated.
            // EDEN_NX2_COH: written through the direct window
            CohBindDirect(binding, written_bytes, admission, stage);
            direct.NoteGpuWrite(binding.device_addr, written_bytes);
            direct_written_ranges.emplace_back(binding.device_addr, written_bytes);
            // Command data on these pages is GPU-written (the DMA pusher's native parameter
            // and command list paths look here), as for the cache's marks.
            if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
                Tegra::Nx2MarkGpuWritten(binding.device_addr, written_bytes);
            }
        }
        cs_phase.reset();
        if (PageCensus::On()) [[unlikely]] {
            PageCensus::Mark(binding.device_addr, is_written ? written : 0);
        }
        if (binding.deferred) [[unlikely]] {
            // The pointer word may still change. The binding covers where it pointed: ownership,
            // page demotion and hazards are for exactly that range, so any move is a miss.
            direct.NotePointerCheck({
                .slot = deferred.slot,
                .pointer = deferred.pointer,
                .next_word = deferred.next_word,
                .bound_begin = binding.gpu_addr,
                .bound_end = binding.gpu_addr + binding.size,
                .reach = binding.size,
                .native = deferred.native,
                .written = writes,
                .present = Core::g_nx2_present_count.load(std::memory_order_relaxed),
            });
        }
        typename std::remove_reference_t<decltype(direct)>::Slice slice{};
        slice.buffer = admission.buffer;
        slice.address = admission.address;
        slice.offset = admission.offset;
        slice.host = admission.host;
        runtime.BindDirectStorageBuffer(slice, binding.size, is_written);
        return true;
    }
}

template <class P>
auto BufferCache<P>::ObtainDirectRead(GPUVAddr gpu_addr, u32 size) {
    using Result = std::optional<std::pair<typename Runtime::DirectBufferHandle, u64>>;
    if constexpr (IS_OPENGL) {
        return Result{};
    } else {
        if (!Nx2Direct::Pages::Any()) [[likely]] {
            return Result{};
        }
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr || !Nx2Direct::Pages::AllIn(*device_addr, size) ||
            Nx2Direct::Pages::DemotedIn(*device_addr, size)) {
            return Result{};
        }
        auto& direct = runtime.Direct();
        if (direct.CpuHotIn(*device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRouteObtain); // D3.3 S1: a shadow
            return Result{};
        }
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        u8* const host = direct.HostRange(*device_addr, size, why);
        const auto slice = host != nullptr ? direct.Acquire(host, size, true, why) : std::nullopt;
        if (!slice) {
            return Result{};
        }
        if (!direct.NoteGpuAccess(*device_addr, size, slice->host, false, true,
                                  std::remove_reference_t<decltype(direct)>::LeaseOrigin::ObtainRead)) {
            return Result{};
        }
        direct.AcknowledgeProtection();
        return Result{std::make_pair(slice->buffer, slice->offset)};
    }
}

template <class P>
bool BufferCache<P>::IsDirectWritePending(DAddr addr, u64 size) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        return Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, size);
    }
}

template <class P>
u64 BufferCache<P>::PendingGpuWriteTick(DAddr addr, u64 size) {
    u64 tick = 0;
    ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
        tick = (std::max)(tick, ReadbackTick(buffer, addr, size));
    });
    return tick;
}

template <class P>
template <typename Func>
bool BufferCache<P>::PrepareGuestWrite(DAddr dst, u64 size, Func&& with_slice,
                                       bool convert_plain) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        if (size == 0 || !Nx2Direct::Enabled() ||
            (!convert_plain && !Nx2Direct::Pages::AnyIn(dst, size))) [[likely]] {
            return false;
        }
        if (Nx2Direct::Pages::DemotedIn(dst, size) || !CanConvertToDirect(dst, size)) {
            return false; // class S stays legacy (sticky); a texture readback lands first
        }
        auto& direct = runtime.Direct();
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const u64 walked = device_memory.MappingGeneration(); // before the walk: EnsureDirect
        u8* const host = direct.HostRange(dst, size, why);
        const auto slice = host != nullptr ? direct.Acquire(host, size, true, why) : std::nullopt;
        if (!slice) {
            return false;
        }
        if (!EnsureDirect(dst, size, walked)) [[unlikely]] {
            return false; // direct_convert_raced: the legacy write path
        }
        if constexpr (std::is_same_v<decltype(with_slice(*slice)), bool>) {
            return with_slice(*slice); // false: its lease was refused, nothing recorded
        } else {
            with_slice(*slice);
            return true;
        }
    }
}

template <class P>
template <typename Counter>
void BufferCache<P>::NoteLegacyGpuWrite(Counter site, u64 size) {
    Nx2Perf::Add(site);
    Nx2Perf::Add(Nx2Perf::Counter::LegacyGpuWriteBytes, size);
}

template <class P>
bool BufferCache<P>::CanConvertToDirect(DAddr addr, u64 size) {
    if (Nx2Direct::Pages::AllIn(addr, size)) [[likely]] {
        return true;
    }
    // Pages become direct only for the address space of the hypervisor-run application
    // (MemoryManager::DirectAllowed): a guest write of another process stays legacy.
    if (gpu_memory == nullptr || !gpu_memory->DirectAllowed()) {
        return false;
    }
    if (!texture_fence_write_pending) [[likely]] {
        return true;
    }
    // Whole pages: EnsureDirect converts pages, a readback may target other bytes of them.
    constexpr u64 PAGE = Nx2Direct::Pages::PAGE_SIZE;
    const DAddr begin = Common::AlignDown(addr, PAGE);
    if (!texture_fence_write_pending(begin, Common::AlignUp(addr + size, PAGE) - begin)) {
        return true;
    }
    Nx2Perf::Add(Nx2Perf::Counter::DirectConvertBlockedTexDownload);
    return false;
}

template <class P>
bool BufferCache<P>::LeaseGuestWrite(DAddr dst, u64 size, u64 host, GuestWriteKind kind) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        using Origin = typename std::remove_reference_t<decltype(direct)>::LeaseOrigin;
        return direct.NoteGpuAccess(dst, size, host, true, true,
                                    kind == GuestWriteKind::Dma        ? Origin::DmaDest
                                    : kind == GuestWriteKind::Query    ? Origin::Query
                                    : kind == GuestWriteKind::Snapshot ? Origin::Snapshot
                                                                       : Origin::GuestWrite);
    }
}

template <class P>
bool BufferCache<P>::CommitGuestWrite(DAddr dst, u64 size, u64 host, GuestWriteKind kind) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // The lease first (on the slice's backing): refused, nothing is noted or recorded.
        if (!LeaseGuestWrite(dst, size, host, kind)) [[unlikely]] {
            return false;
        }
        PublishGuestWrite(dst, size);
        return true;
    }
}

template <class P>
void BufferCache<P>::PublishGuestWrite(DAddr dst, u64 size) {
    if constexpr (!IS_OPENGL) {
        runtime.Direct().NoteGpuWrite(dst, size);
        Nx2Perf::Add(Nx2Perf::Counter::GuestWrites);
        Nx2Perf::Add(Nx2Perf::Counter::GuestWriteBytes, size);
    }
}

template <class P>
bool BufferCache<P>::StableMappingGeneration(u64& generation) {
    generation = device_memory.MappingGeneration();
    if ((generation & 1) == 0) [[likely]] {
        return true;
    }
    // A Map/Unmap rewrites entries (a service thread, short): waited for, bounded.
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::yield();
        generation = device_memory.MappingGeneration();
        if ((generation & 1) == 0) {
            return true;
        }
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds{2}) {
            Nx2Perf::Add(Nx2Perf::Counter::MappingGenerationWaitTimeouts);
            static std::atomic<bool> logged{};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_CRITICAL(HW_GPU, "nx2direct: the device mapping generation stayed odd for "
                                     "2 ms (a Map/Unmap that long)");
            }
            return false;
        }
    }
}

template <class P>
bool BufferCache<P>::StillMapsBacking(DAddr addr, u64 size, u64 host) {
    if constexpr (IS_OPENGL) {
        return true;
    } else {
        for (int attempt = 0; attempt < 4; ++attempt) {
            u64 generation;
            if (!StableMappingGeneration(generation)) {
                return true; // conservative: publish
            }
            typename std::remove_reference_t<decltype(runtime.Direct())>::Fallback why{};
            const bool same =
                runtime.Direct().HostRange(addr, size, why, false) == reinterpret_cast<u8*>(host);
            std::atomic_thread_fence(std::memory_order_acquire); // the walk, then the confirm
            if (device_memory.MappingGeneration() == generation) {
                return same;
            }
        }
        return true; // the mappings kept moving: publish (the conservative answer)
    }
}

template <class P>
bool BufferCache<P>::RemapCheckFires() {
    const u64 every = Common::Nx2Direct::Test().remapcheck_every;
    static std::atomic<u64> count{};
    return every != 0 && (count.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0;
}

template <class P>
bool BufferCache<P>::WriteBackSubmitFires() {
    const u64 every = Common::Nx2Direct::Test().wbsubmit_every;
    static std::atomic<u64> count{};
    return every != 0 && (count.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0;
}

template <class P>
template <typename Record>
bool BufferCache<P>::WriteGuest(DAddr dst, u64 size, Record&& record, bool convert_plain,
                                GuestWriteKind kind) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        return PrepareGuestWrite(
            dst, size,
            [&](const auto& slice) {
                if (!CommitGuestWrite(dst, size, slice.host, kind)) {
                    return false;
                }
                runtime.Direct().AcknowledgeProtection();
                record(slice);
                return true;
            },
            convert_plain);
    }
}

template <class P>
bool BufferCache<P>::DirectInlineMemory(DAddr dest_address, std::span<const u8> data) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        const bool written = WriteGuest(dest_address, data.size(), [&](const auto& slice) {
            auto staging = runtime.UploadStagingBuffer(data.size());
            std::memcpy(staging.mapped_span.data(), data.data(), data.size());
            runtime.Direct().RecordCopyToSlice(staging.buffer, staging.offset, slice, data.size());
        });
        if (written) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectInline);
        }
        return written;
    }
}

template <class P>
bool BufferCache<P>::DirectDmaCopy(DAddr src_address, DAddr dest_address, u64 amount) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        if (!Nx2Direct::Pages::AnyIn(dest_address, amount) ||
            Nx2Direct::Pages::DemotedIn(dest_address, amount)) [[likely]] {
            return false;
        }
        auto& direct = runtime.Direct();
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        u8* const src_host = direct.HostRange(src_address, amount, why);
        u8* const dst_host = direct.HostRange(dest_address, amount, why);
        if (src_host == nullptr || dst_host == nullptr ||
            (src_host < dst_host + amount && dst_host < src_host + amount)) {
            return false;
        }
        // The source as the GPU sees it at the copy: guest memory plus the GPU writes the cache
        // still holds for it (downloaded now), plus direct writes recorded before (in order).
        if (!Nx2Direct::Pages::AllIn(src_address, amount) &&
            (IsRegionGpuModified(src_address, amount) ||
             memory_tracker.IsRegionGpuModified(src_address, amount))) {
            // (EDEN_NX2_COH_R1: the tracker's query sees a recorded constant; DownloadMemory
            // fills it first and lands it with the other GPU-written bytes)
            DownloadMemory(src_address, amount);
        }
        if (direct.CpuHotIn(src_address, amount)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRouteDmaSource); // D3.3 S1: legacy copy
            return false;
        }
        const auto src = direct.Acquire(src_host, amount, false, why);
        if (!src) {
            return false;
        }
        // Within one window the regions don't overlap (checked above), as vkCmdCopyBuffer needs.
        const bool written = PrepareGuestWrite(dest_address, amount, [&](const auto& dst) {
            if (!direct.NoteGpuAccess(
                    src_address, amount, src->host, false, true,
                    std::remove_reference_t<decltype(direct)>::LeaseOrigin::DmaSource) ||
                !CommitGuestWrite(dest_address, amount, dst.host, GuestWriteKind::Dma)) {
                return false; // a refused lease: the legacy copy
            }
            direct.AcknowledgeProtection();
            R1NoteBypass(src_address, amount); // EDEN_NX2_COH_R1: the admitted copy reads RAM
            direct.RecordCopyToSlice(src->buffer, src->offset, dst, amount);
            return true;
        });
        if (written) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectDmaCopies);
        }
        return written;
    }
}

template <class P>
bool BufferCache<P>::DirectDmaClear(DAddr dest_address, u64 size, u32 value) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // vkCmdFillBuffer's alignment (a window slice keeps the address's offset in its page).
        if (size % 4 != 0 || dest_address % 4 != 0) {
            return false;
        }
        bool aligned = true;
        const bool written = PrepareGuestWrite(dest_address, size, [&](const auto& slice) {
            if (slice.offset % 4 != 0) {
                aligned = false; // vkCmdFillBuffer: the pages stay direct, the caller fills them
                return true;
            }
            if (!CommitGuestWrite(dest_address, size, slice.host, GuestWriteKind::Dma)) {
                return false; // a refused lease: the legacy clear
            }
            runtime.Direct().AcknowledgeProtection();
            runtime.Direct().RecordFillSlice(slice, size, value);
            return true;
        });
        if (written && aligned) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectDmaClears);
        }
        return written && aligned;
    }
}

template <class P>
bool BufferCache<P>::RejectPastPageTable(Binding& binding, const char* kind, size_t stage,
                                         u32 index, bool is_written) {
    // FindBuffer gives every other nonzero address a buffer.
    if (binding.buffer_id || binding.device_addr == 0) [[likely]] {
        return false;
    }
    LogPastPageTable(kind, stage, index, binding.device_addr, binding.size);
    const std::string_view name{kind};
    const bool compute = stage == StorageBindingSite::Compute;
    if (name.ends_with("storage") || name.ends_with("uniform")) {
        Nx2Diag::Note(name.ends_with("storage")
                          ? (compute ? Nx2Diag::Counter::NullSsboCompute
                                     : Nx2Diag::Counter::NullSsboGraphics)
                          : (compute ? Nx2Diag::Counter::NullUboCompute
                                     : Nx2Diag::Counter::NullUboGraphics),
                      [&] {
                          return fmt::format("{} buffer {} of stage {} at device {:#x}+{:#x}: past "
                                             "the page table",
                                             kind, index, stage, binding.device_addr, binding.size);
                      });
        if (is_written) {
            Nx2Diag::Note(Nx2Diag::Counter::NullSsboWritten, [&] {
                return fmt::format("{} buffer {} of stage {} at device {:#x}+{:#x}: past the page "
                                   "table, written",
                                   kind, index, stage, binding.device_addr, binding.size);
            });
        }
    }
    binding = NULL_BINDING;
    return true;
}

template <class P>
void BufferCache<P>::LogPastPageTable(const char* kind, size_t stage, u32 index, DAddr device_addr,
                                      u32 size) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        LOG_ERROR(HW_GPU,
                  "{} buffer {} of stage {} at {:#x}+{:#x} is past the buffer cache's page "
                  "table, bound as none (logged once)",
                  kind, index, stage, device_addr, size);
    }
}

template <class P>
std::string BufferCache<P>::Nx2HostDumpBuffer(GPUVAddr gpu_addr, u64 size, bool guest_only,
                                              std::vector<u8>& out) {
    std::scoped_lock lock{mutex};
    out.assign(size, 0);
    struct Piece {
        BufferId id;
        u64 dst;
        u64 src;
        u64 size;
    };
    std::vector<Piece> pieces;
    std::vector<std::array<u64, 3>> guest_reads; // dst, device address, size
    u64 from_buffer = 0, from_guest = 0, direct = 0, unmapped = 0;
    std::string buffers;
    for (u64 offset = 0; offset < size;) {
        const GPUVAddr va = gpu_addr + offset;
        const u64 chunk = std::min<u64>(((va | 0xfff) + 1) - va, size - offset);
        const std::optional<DAddr> daddr = gpu_memory->GpuToCpuAddress(va);
        if (!daddr) {
            unmapped += chunk;
            offset += chunk;
            continue;
        }
        direct += Nx2Direct::Pages::AllIn(*daddr, chunk) ? chunk : 0;
        const u64 page = *daddr >> CACHING_PAGEBITS;
        const BufferId id = !guest_only && page < page_table.size() ? page_table[page] : BufferId{};
        if (id && slot_buffers[id].IsInBounds(*daddr, chunk)) {
            const u64 src = slot_buffers[id].Offset(*daddr);
            if (!pieces.empty() && pieces.back().id == id &&
                pieces.back().dst + pieces.back().size == offset &&
                pieces.back().src + pieces.back().size == src) {
                pieces.back().size += chunk;
            } else {
                if (std::ranges::none_of(pieces, [id](const Piece& p) { return p.id == id; })) {
                    const Buffer& buffer = slot_buffers[id];
                    buffers += fmt::format(R"({}[{},"{:x}",{}])", buffers.empty() ? "" : ",",
                                           id.index, buffer.CpuAddr(), buffer.SizeBytes());
                }
                pieces.push_back({id, offset, src, chunk});
            }
            from_buffer += chunk;
        } else {
            guest_reads.push_back({offset, *daddr, chunk});
            from_guest += chunk;
        }
        offset += chunk;
    }
    if (!runtime.Finish()) [[unlikely]] {
        return {};
    }
    if (from_buffer != 0) {
        auto staging = runtime.DownloadStagingBuffer(from_buffer);
        u64 staged = 0;
        runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
        for (const Piece& piece : pieces) {
            const std::array copies{BufferCopy{
                .src_offset = piece.src,
                .dst_offset = staging.offset + staged,
                .size = piece.size,
            }};
            runtime.CopyBuffer(staging.buffer, slot_buffers[piece.id].Handle(), copies, false,
                               Nx2Perf::BreakReason::Readback);
            staged += piece.size;
        }
        if (!runtime.Finish()) [[unlikely]] {
            return {};
        }
        staged = 0;
        for (const Piece& piece : pieces) {
            std::memcpy(out.data() + piece.dst, staging.mapped_span.data() + staged, piece.size);
            staged += piece.size;
        }
    }
    for (const auto& [dst, daddr, bytes] : guest_reads) {
        device_memory.ReadBlockUnsafe(daddr, out.data() + dst, bytes);
    }
    return fmt::format(R"("from_buffer":{},"from_guest":{},"direct":{},"unmapped":{},)"
                       R"("pieces":{},"buffers":[{}])",
                       from_buffer, from_guest, direct, unmapped, pieces.size(), buffers);
}

template <class P>
BufferId BufferCache<P>::FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible) {
    const u64 page = device_addr >> CACHING_PAGEBITS;
    // The page table covers 2^36 bytes; Mario Kart World has bound a uniform buffer far past it.
    if (device_addr == 0 || page >= page_table.size()) {
        return NULL_BUFFER_ID;
    }
    const BufferId buffer_id = page_table[page];
    if (buffer_id) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsInBounds(device_addr, size)) {
            const bool should_sync = Settings::IsGPUFenceBehaviorAccurate();
            if (should_sync) {
                SynchronizeBufferWrites(buffer);
            }
            bool usable = true;
            if constexpr (requires { buffer.IsSparseCompatible(); }) {
                if (sparse_compatible && !buffer.IsSparseCompatible()) {
                    usable = false;
                }
            }
            if (usable) {
                return buffer_id;
            }
        }
    }
    return CreateBuffer(device_addr, size, sparse_compatible);
}

template <class P>
void BufferCache<P>::SynchronizeBufferWrites(Buffer& buffer) {
    if constexpr (!IS_OPENGL) {
        const u64 buffer_tick = buffer.getWriteTick();
        if (!runtime.IsFree(buffer_tick)) {
            // Accuracy pacing only; mapped reads and downloads have their own checked wait.
            (void)runtime.Wait(buffer_tick);
        }
    }
}

template <class P>
typename BufferCache<P>::OverlapResult BufferCache<P>::ResolveOverlaps(DAddr device_addr,
                                                                       u32 wanted_size) {
    static constexpr int STREAM_LEAP_THRESHOLD = 16;
    boost::container::small_vector<BufferId, 16> overlap_ids;
    DAddr begin = device_addr;
    DAddr end = device_addr + wanted_size;
    const DAddr wanted_begin = begin;
    const DAddr wanted_end = end;
    int stream_score = 0;
    bool has_stream_leap = false;
    auto expand_begin = [&](DAddr add_value) {
        static constexpr DAddr min_page = CACHING_PAGESIZE + Core::DEVICE_PAGESIZE;
        if (begin <= min_page) {
            return; // begin - min_page would wrap
        }
        if (add_value > begin - min_page) {
            begin = min_page;
            device_addr = Core::DEVICE_PAGESIZE;
            return;
        }
        begin -= add_value;
        device_addr = begin - CACHING_PAGESIZE;
    };
    auto expand_end = [&](DAddr add_value) {
        static constexpr DAddr max_page = 1ULL << Tegra::MaxwellDeviceMemoryManager::AS_BITS;
        if (add_value > max_page - end) {
            end = max_page;
            return;
        }
        end += add_value;
    };
    // A guest range aligned down to 0 is resolved like any other (host-only buffers don't get
    // here: CreateBuffer).
    for (; device_addr >> CACHING_PAGEBITS < Common::DivCeil(end, CACHING_PAGESIZE);
         device_addr += CACHING_PAGESIZE) {
        const BufferId overlap_id = page_table[device_addr >> CACHING_PAGEBITS];
        if (!overlap_id) {
            continue;
        }
        Buffer& overlap = slot_buffers[overlap_id];
        if (overlap.IsPicked()) {
            continue;
        }
        overlap_ids.push_back(overlap_id);
        overlap.Pick();
        const DAddr overlap_device_addr = overlap.CpuAddr();
        Tegra::UpCensus::BufferJoin(overlap_device_addr, overlap.SizeBytes(), wanted_begin,
                                    wanted_end, CACHING_PAGESIZE);
        const bool expands_left = overlap_device_addr < begin;
        if (expands_left) {
            begin = overlap_device_addr;
        }
        const DAddr overlap_end = overlap_device_addr + overlap.SizeBytes();
        const bool expands_right = overlap_end > end;
        if (overlap_end > end) {
            end = overlap_end;
        }
        stream_score += overlap.StreamScore();
        if (stream_score > STREAM_LEAP_THRESHOLD && !has_stream_leap) {
            // When this memory region has been joined a bunch of times, we assume it's being used
            // as a stream buffer. Increase the size to skip constantly recreating buffers.
            has_stream_leap = true;
            if (expands_right) {
                expand_begin(CACHING_PAGESIZE * 128);
            }
            if (expands_left) {
                expand_end(CACHING_PAGESIZE * 128);
            }
        }
    }
    return OverlapResult{
        .ids = std::move(overlap_ids),
        .begin = begin,
        .end = end,
        .has_stream_leap = has_stream_leap,
    };
}

template <class P>
void BufferCache<P>::JoinOverlap(BufferId new_buffer_id, BufferId overlap_id,
                                 bool accumulate_stream_score) {
    Buffer& new_buffer = slot_buffers[new_buffer_id];
    Buffer& overlap = slot_buffers[overlap_id];
    if (accumulate_stream_score) {
        new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
    }
    boost::container::small_vector<BufferCopy, 10> copies;
    const size_t dst_base_offset = overlap.CpuAddr() - new_buffer.CpuAddr();
    copies.push_back(BufferCopy{
        .src_offset = 0,
        .dst_offset = dst_base_offset,
        .size = overlap.SizeBytes(),
    });
    new_buffer.MarkUsage(copies[0].dst_offset, copies[0].size);
    if constexpr (!IS_OPENGL) {
        // Query values queued into the old copy (PendingGpuData) move with its bytes: the new
        // copy holds them until a fence after this copy (conservative: the current tick).
        if (overlap.HasPendingTransfer(0, overlap.SizeBytes(), Buffer::PendingGpuData)) {
            new_buffer.MarkPendingTransfer(copies[0].dst_offset, copies[0].size,
                                           Buffer::PendingGpuData | Buffer::PendingInMain);
        }
    }
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::OverlapJoin};
    Nx2Perf::Add(Nx2Perf::Counter::CcJoinBytes, overlap.SizeBytes()); // copycensus
    runtime.CopyBuffer(new_buffer, overlap, copies, true, Nx2Perf::BreakReason::Upload);
#ifdef YUZU_LEGACY
    if (immediately_free && !runtime.Finish()) [[unlikely]] {
        return;
    }
#endif
    DeleteBuffer(overlap_id, true);
}

template <class P>
void BufferCache<P>::CohNoteCompared(const Buffer& buffer, DAddr ro_begin,
                                     DAddr ro_end) noexcept {
    if (!CohDir::on && !CohCensus::on) {
        return;
    }
    // As the compare ran: the buffer's part of the range, outside the GPU-modified ranges
    const DAddr base = buffer.CpuAddr();
    const DAddr begin = (std::max)(ro_begin, base);
    const DAddr end = (std::min)(ro_end, base + buffer.SizeBytes());
    if (begin >= end) {
        return;
    }
    DAddr cursor = begin;
    try {
        gpu_modified_ranges.ForEachInRange(begin, end - begin,
                                           [&](DAddr gpu_start, DAddr gpu_end) {
            if (gpu_start > cursor && cursor < end) {
                CohDir::Uploaded(CohDir::BufView, cursor, (std::min)(gpu_start, end), true);
                CohCensus::NoteCompared(cursor, (std::min)(gpu_start, end) - cursor);
            }
            cursor = (std::max)(cursor, gpu_end);
        });
    } catch (...) {
        return;
    }
    if (end > cursor) {
        CohDir::Uploaded(CohDir::BufView, cursor, end, true);
        CohCensus::NoteCompared(cursor, end - cursor);
    }
}

template <class P>
BufferId BufferCache<P>::CreateBuffer(DAddr device_addr, u32 wanted_size,
                                      bool sparse_compatible) {
    // Address 0 (before alignment) is a host allocation (inline indices): no overlaps, page
    // table entries, downloads or CPU marks over guest pages 0..size.
    const bool host_only = device_addr == 0;
    DAddr device_addr_end = Common::AlignUp(device_addr + wanted_size, CACHING_PAGESIZE);
    device_addr = Common::AlignDown(device_addr, CACHING_PAGESIZE);
    wanted_size = static_cast<u32>(device_addr_end - device_addr);
    const OverlapResult overlap = host_only
                                      ? OverlapResult{.begin = device_addr, .end = device_addr_end}
                                      : ResolveOverlaps(device_addr, wanted_size);
    const u32 size = static_cast<u32>(overlap.end - overlap.begin);
    const BufferId new_buffer_id =
        slot_buffers.insert(runtime, overlap.begin, size, sparse_compatible);
    auto& new_buffer = slot_buffers[new_buffer_id];
    // EDEN_NX2_COH_CENSUS (before its clear and the copies out of the buffers it joins)
    CohDir::ProdBufferBorn(reinterpret_cast<u64>(new_buffer.Handle()), overlap.begin, size,
                          host_only);
    CohCensus::BufferBorn(reinterpret_cast<u64>(new_buffer.Handle()), overlap.begin, size,
                          host_only);
    if (host_only) {
        new_buffer.MarkHostOnly();
    }
    const size_t size_bytes = new_buffer.SizeBytes();
    bool cleared = false;
    if constexpr (!IS_OPENGL) {
        // Nothing can use a brand-new buffer yet: the CPU clears it, without a fill that breaks
        // the render pass and a use that keeps CPU uploads off it until the GPU ran it.
        const std::span<u8> mapped = new_buffer.HostWriteMemory();
        if (mapped.size() >= size_bytes && size_bytes <= 64_MiB) {
            std::memset(mapped.data(), 0, size_bytes);
            Nx2Perf::Add(Nx2Perf::Counter::ClearDirect);
            cleared = true;
        }
    }
    if (!cleared) {
        runtime.ClearBuffer(new_buffer, 0, size_bytes, 0, Nx2Perf::BreakReason::Clear);
        new_buffer.MarkUsage(0, size_bytes);
    }
    for (const BufferId overlap_id : overlap.ids) {
        JoinOverlap(new_buffer_id, overlap_id, !overlap.has_stream_leap);
    }
    Register(new_buffer_id);
    TouchBuffer(new_buffer, new_buffer_id);
    return new_buffer_id;
}

template <class P>
void BufferCache<P>::Register(BufferId buffer_id) {
    ChangeRegister<true>(buffer_id);
}

template <class P>
void BufferCache<P>::Unregister(BufferId buffer_id) {
    ChangeRegister<false>(buffer_id);
}

template <class P>
template <bool insert>
void BufferCache<P>::ChangeRegister(BufferId buffer_id) {
    Buffer& buffer = slot_buffers[buffer_id];
    const auto size = buffer.SizeBytes();
    if (insert) {
        buffer_bytes += Common::AlignUp(size, 1024);
        total_used_memory += Common::AlignUp(size, 1024);
        buffer.setLRUID(lru_cache.Insert(buffer_id, frame_tick));
    } else {
        buffer_bytes -= Common::AlignUp(size, 1024);
        total_used_memory -= Common::AlignUp(size, 1024);
        lru_cache.Free(buffer.getLRUID());
    }
    if (buffer.IsHostOnly()) {
        return; // no guest pages
    }
    const DAddr device_addr_begin = buffer.CpuAddr();
    const DAddr device_addr_end = device_addr_begin + size;
    const u64 page_begin = device_addr_begin / CACHING_PAGESIZE;
    const u64 page_end = Common::DivCeil(device_addr_end, CACHING_PAGESIZE);
    for (u64 page = page_begin; page != page_end; ++page) {
        if constexpr (insert) {
            page_table[page] = buffer_id;
        } else {
            page_table[page] = BufferId{};
        }
    }
}

template <class P>
void BufferCache<P>::TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept {
    if (buffer_id != NULL_BUFFER_ID) {
        lru_cache.Touch(buffer.getLRUID(), frame_tick);
    }
}

template <class P>
bool BufferCache<P>::SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size) {
#ifdef NX2_COH_DIAG
    L5::Charge l5_sync{L5::Sync};
#endif
    if (CohDir::HasUpload(device_addr, size) ||
        (r1_coh_pages && memory_tracker.IsRegionCoh(device_addr, size))) [[unlikely]] {
        R1Repair(&buffer, device_addr, size);
    }
    Nx2Perf::CsPhaseScope cs_phase{Nx2Perf::CsPhase::Sync}; // cs_sync_ns (in a dispatch)
    // legacycost: this sync's kick rounds (lc_sync_r*).
    const u32 lc_rounds = Nx2Perf::t_lc_rounds;
    SCOPE_EXIT {
        Nx2Perf::LcSyncEnd(Nx2Perf::t_lc_rounds - lc_rounds);
    };
    if (LcMaps::On()) [[unlikely]] {
        using Site = Nx2Perf::UploadSite;
        const Site site = Nx2Perf::upload_site;
        LcMaps::Note(device_addr,
                     site == Site::SsboRo || site == Site::SsboRw     ? LcMaps::Field::SyncSsbo
                     : site == Site::UboGfx || site == Site::UboCompute ? LcMaps::Field::SyncUbo
                     : site == Site::Vertex                           ? LcMaps::Field::SyncVertex
                     : site == Site::Index                            ? LcMaps::Field::SyncIndex
                     : site == Site::TexBuf                           ? LcMaps::Field::SyncTexBuf
                                                                      : LcMaps::Field::SyncOther);
    }
    // EDEN_NX2_SYNC_FAST=verify: TryShadowBinding found this range clean before the busy test.
    bool verify_clean = false;
    if (Nx2Perf::sync_fast_verify) [[unlikely]] {
        verify_clean = sync_fast_clean_verdict == std::pair<DAddr, u32>{device_addr, size};
        sync_fast_clean_verdict = {};
        if (verify_clean) {
            Nx2Perf::Add(Nx2Perf::Counter::SyncFastCheckSync);
        }
    }
    const auto verify_clean_fail = [&](const char* what) {
        if (verify_clean) [[unlikely]] {
            verify_clean = false; // once per sync
            Nx2Perf::SyncFastVerifyFail(Nx2Perf::Counter::SyncFastVerifySync, what, device_addr,
                                        size);
        }
    };
    if (PageCensus::On() && !PageCensus::InInline()) [[unlikely]] {
        PageCensus::Sync(device_addr, size);
    }
#ifdef __ANDROID__
    const bool use_optimized_vertex_buffers = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool use_optimized_vertex_buffers = true;
#endif

    if (use_optimized_vertex_buffers) {
        // Step A: read-only syncs over direct pages up to this size (the page-rounded sync's, or
        // a multi-range binding's) are shadow copies, not demotes, within per-frame budgets of
        // bytes and copies. EDEN_NX2_RO_SHADOW_CAP_KIB (256, 0: off, as before),
        // EDEN_NX2_RO_SHADOW_BUDGET_KIB (8192, 0: no limit), EDEN_NX2_RO_SHADOW_COUNT (64, 0: no
        // limit; RO_SHADOW_RANGES_MAX copies a frame at most either way). The unchanged-copy
        // compare reads at most EDEN_NX2_RO_SHADOW_CMP_KIB a frame (16384, 0: no limit).
        static const u64 ro_shadow_cap = [] {
            const char* value = std::getenv("EDEN_NX2_RO_SHADOW_CAP_KIB");
            return (value != nullptr ? std::strtoull(value, nullptr, 0) : u64{256}) << 10;
        }();
        static const u64 ro_shadow_budget = [] {
            const char* value = std::getenv("EDEN_NX2_RO_SHADOW_BUDGET_KIB");
            return (value != nullptr ? std::strtoull(value, nullptr, 0) : u64{8192}) << 10;
        }();
        static const u64 ro_shadow_count = [] {
            const char* value = std::getenv("EDEN_NX2_RO_SHADOW_COUNT");
            return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{64};
        }();
        static const u64 ro_shadow_cmp_budget = [] {
            const char* value = std::getenv("EDEN_NX2_RO_SHADOW_CMP_KIB");
            return (value != nullptr ? std::strtoull(value, nullptr, 0) : u64{16384}) << 10;
        }();
        upload_copies.clear();
        // SDR N1: how much of the class S pages this sync covers the CPU really wrote.
        const bool s_stats = Nx2Perf::enabled && Nx2Direct::Enabled();
        const u64 s_total = s_stats ? Nx2Direct::Pages::DemotedBytes(device_addr, size) : 0;
        u64 s_dirty = 0;
        SCOPE_EXIT {
            if (s_total != 0) {
                Nx2Perf::Add(Nx2Perf::Counter::SDirtyKib, s_dirty >> 10);
                Nx2Perf::Add(Nx2Perf::Counter::WouldPromoteKib,
                             (s_total - (std::min)(s_dirty, s_total)) >> 10);
            }
        };
        if (!sync_read_only && !sync_no_demote && Nx2Direct::Enabled() &&
            Nx2Direct::Pages::AnyIn(device_addr, size)) [[unlikely]] {
            // A writer's copy (or an unannotated use) over direct pages: demoted before the
            // tracker pass, so the pass clears their CPU-modified/untracked state (it keeps it
            // for direct pages) and the GPU writes marked later stay downloadable. Synced from
            // guest memory after the direct writes recorded so far (the reads wait).
            verify_clean_fail("clean range demoted by its sync");
            Nx2Perf::Add(Nx2Perf::Counter::DirectLegacySyncs);
            NoteHandoffPending(device_addr, size, "legacy writer sync");
            Nx2Direct::Pages::DemoteFor(device_addr, size, "sync of a writer's copy, upload site",
                                        static_cast<u64>(Nx2Perf::upload_site),
                                        Nx2Direct::Pages::Source::WriterSync);
            Nx2Perf::Add(Nx2Perf::Counter::DirectDemotes);
            Nx2Perf::Add(Nx2Perf::Counter::DemoteLegacySync);
        }
        // Step A: a read-only sync over direct pages (not CPU-hot ones: S1 below) is a shadow
        // copy, no demote, decided once for the whole sync, so no binding ends up part shadowed,
        // part class S. Its upload is clipped to the sync's bytes [ro_begin, ro_end) (4-byte
        // aligned), except an edge page not all direct, which keeps its whole page (the pass
        // below clears its CPU-modified bit). The direct bytes clipped off stay CPU-modified (the
        // bit is never cleared for direct pages), so a later sync over them still copies them:
        // the copy is a per-use snapshot, neither CPU nor direct GPU writes leave it stale. No
        // wait: a recorded direct write pending in the clipped range demotes instead. The pass
        // checks the clip again per page (a page may be demoted meanwhile).
        bool ro_shadow = false;
        bool ro_unchanged = false;
        // ssbo_demoted_rule_*: why a read-only sync over direct pages demotes them (step A).
        using DemoteRule = Nx2Direct::Pages::DemoteRule;
        DemoteRule ro_rule = DemoteRule::RoOther;
        DAddr ro_begin = device_addr;
        DAddr ro_end = device_addr + size;
        if (sync_read_only && !sync_no_demote && ro_shadow_cap != 0 && size != 0 &&
            Nx2Direct::Enabled() && Nx2Direct::Pages::AnyIn(device_addr, size)) [[unlikely]] {
            verify_clean_fail("clean range holds direct pages");
            constexpr u64 page_size = Nx2Direct::Pages::PAGE_SIZE;
            const DAddr first_page = Common::AlignDown(device_addr, page_size);
            const DAddr last_end = Common::AlignUp(device_addr + size, page_size);
            ro_begin = Common::AlignDown(device_addr, 4);
            ro_end = Common::AlignUp(device_addr + size, 4);
            if (ro_begin != first_page &&
                !Nx2Direct::Pages::AllIn(first_page, ro_begin - first_page)) {
                ro_begin = first_page;
            }
            if (ro_end != last_end && !Nx2Direct::Pages::AllIn(ro_end, last_end - ro_end)) {
                ro_end = last_end;
            }
            const u64 ro_size = ro_end - ro_begin;
            // The cache copy holds the guest bytes of [ro_begin, ro_end) already (outside the
            // GPU-modified ranges, which syncs never upload): nothing recorded may still write
            // it (a pending upload or a GPU use that may write it unmarked), and its memory is
            // mapped coherent (UMA).
            const auto copy_current = [&] {
                if constexpr (IS_OPENGL) {
                    return false;
                } else {
                    const std::span<u8> mapped = buffer.HostWriteMemory();
                    const DAddr base = buffer.CpuAddr();
                    const DAddr begin = (std::max)(ro_begin, base);
                    const DAddr end = (std::min)(ro_end, base + buffer.SizeBytes());
                    if (mapped.empty() || begin >= end ||
                        buffer.HasPendingTransfer(begin - base, end - begin) ||
                        buffer.RangeUseTick(begin - base, end - begin, true) != 0) {
                        return false;
                    }
                    // The compare's work is bounded a frame: past it the sync takes the paths
                    // below (a copy within the copy budgets, else a demote).
                    if (ro_shadow_cmp_budget != 0 &&
                        ro_shadow_frame_cmp_bytes + (end - begin) > ro_shadow_cmp_budget) {
                        Nx2Perf::Add(Nx2Perf::Counter::RoShadowCmpOverBudget);
                        return false;
                    }
                    ro_shadow_frame_cmp_bytes += end - begin;
                    bool same = true;
                    const auto compare = [&](DAddr from, DAddr to) {
                        for (DAddr addr = from; same && addr < to;) {
                            const DAddr stop =
                                (std::min)(to, Common::AlignDown(addr, page_size) + page_size);
                            const u8* const guest = device_memory.GetPointer<u8>(addr);
                            same = guest != nullptr &&
                                   std::memcmp(guest, mapped.data() + (addr - base),
                                               stop - addr) == 0;
                            addr = stop;
                        }
                    };
                    DAddr cursor = begin;
                    gpu_modified_ranges.ForEachInRange(begin, end - begin,
                                                       [&](DAddr gpu_start, DAddr gpu_end) {
                        compare(cursor, gpu_start);
                        cursor = (std::max)(cursor, gpu_end);
                    });
                    compare(cursor, end);
                    return same;
                }
            };
            const auto overlaps = [&](const std::pair<DAddr, DAddr>& range) {
                return range.first < ro_end && ro_begin < range.second;
            };
            if (Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::Recorder ||
                Common::Nx2Direct::t_reader_site == 3) {
                // Only the recording thread sees every direct write noted for the work it
                // records (the draw's own too); a site 3 read must not depend on them.
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowReaderDemote);
                ro_rule = DemoteRule::RoReader;
            } else if ((std::max)(last_end - first_page, ro_shadow_binding_size) > ro_shadow_cap) {
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowOverCap);
                ro_rule = DemoteRule::RoCap;
            } else if (runtime.Direct().WritePending(ro_begin, ro_size)) {
                // Lock-free over the pending-write tree: the direct writes noted so far (with
                // the tick being recorded), the bindings of this draw prepared before this one
                // included, not writers of the draw prepared after it.
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowPendingDemote);
                ro_rule = DemoteRule::RoPending;
            } else if (copy_current()) {
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowUnchangedSkip);
                // EDEN_NX2_COH_CENSUS: the copy was compared equal to guest memory
                CohNoteCompared(buffer, ro_begin, ro_end);
                ro_shadow = true;
                ro_unchanged = true;
            } else if (std::ranges::any_of(ro_shadow_frame_ranges, overlaps)) {
                // Copied this frame already and changed: a class S copy costs less than copying
                // (a transfer, a render pass break) at every use.
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowRepeatDemote);
                ro_rule = DemoteRule::RoRepeat;
            } else if ((ro_shadow_count != 0 && ro_shadow_frame_count >= ro_shadow_count) ||
                       ro_shadow_frame_ranges.size() >= RO_SHADOW_RANGES_MAX) {
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowOverCount);
                ro_rule = DemoteRule::RoCount;
            } else if (ro_shadow_budget != 0 &&
                       ro_shadow_frame_bytes + ro_size > ro_shadow_budget) {
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowOverBudget);
                ro_rule = DemoteRule::RoBudget;
            } else {
                ro_shadow = true;
                ++ro_shadow_frame_count;
                ro_shadow_frame_bytes += ro_size;
                ro_shadow_frame_ranges.emplace_back(ro_begin, ro_end);
            }
        }
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        const DAddr buffer_start = buffer.cpu_addr_cached;
        const auto add_upload = [&](DAddr start, DAddr end) {
            if (start == end) return;
            const u64 range_size = end - start;
            upload_copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = start - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        };
        // A part of the pass's upload: [part_begin, part_begin + part_size), GPU-modified bytes
        // excluded.
        const auto upload_part = [&](DAddr part_begin, u64 part_size) {
            const bool any_direct = Nx2Direct::Pages::AnyIn(part_begin, part_size);
            const bool shadow =
                any_direct &&
                (sync_no_demote ||
                 (sync_read_only && runtime.Direct().CpuHotIn(part_begin, part_size)));
            if (shadow) [[unlikely]] {
                // D3.3 S1: over CPU-hot pages this copy is a shadow: synced from guest memory
                // after the direct writes recorded so far (the reads wait), no demote; the pages
                // stay direct (their CPU-modified bits survive syncs: re-read at the next use).
                NoteHandoffPending(part_begin, part_size, "shadow sync");
                Nx2Perf::Add(Nx2Perf::Counter::ShadowSyncs);
                Nx2Perf::Add(Nx2Perf::Counter::ShadowSyncKib, part_size >> 10);
            } else if (any_direct && ro_shadow) [[unlikely]] {
                // Step A: synced from guest memory with no direct write pending in the range
                // (checked above: the reads don't wait), no demote: the pages stay direct.
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowSyncs);
                Nx2Perf::Add(Nx2Perf::Counter::RoShadowKib, part_size >> 10);
            } else if (any_direct) [[unlikely]] {
                // A cache copy of direct pages is used (a uniform, vertex, index or texel
                // buffer, a binding that could not go direct): they become class S, the copy
                // made here from guest memory (after the GPU writes recorded into them ran: the
                // reads wait) is the one copy from now on, kept in sync as any other.
                Nx2Perf::Add(Nx2Perf::Counter::DirectLegacySyncs);
                NoteHandoffPending(part_begin, part_size, "legacy sync");
                Nx2Perf::Add(Nx2Perf::Counter::DirectLegacySyncKib, part_size >> 10);
                Nx2Direct::Pages::DemoteFor(part_begin, part_size,
                                            fmt::format("sync of {:#x}+{:#x}, upload site",
                                                        device_addr, size)
                                                .c_str(),
                                            static_cast<u64>(Nx2Perf::upload_site),
                                            Nx2Direct::Pages::Source::RoSync, ro_rule);
                Nx2Perf::Add(Nx2Perf::Counter::DirectDemotes);
                Nx2Perf::Add(Nx2Perf::Counter::DemoteLegacySync);
                // Census: the reader and the synced range's size.
                const u32 site = static_cast<u32>(Nx2Perf::upload_site);
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::RoSyncUboGfx) + site));
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                                 static_cast<u32>(Nx2Perf::Counter::RoSyncKibUboGfx) + site),
                             part_size >> 10);
                Nx2Perf::Add(size <= 4_KiB      ? Nx2Perf::Counter::RoSyncLe4K
                             : size <= 64_KiB   ? Nx2Perf::Counter::RoSyncLe64K
                             : size <= 256_KiB  ? Nx2Perf::Counter::RoSyncLe256K
                                                : Nx2Perf::Counter::RoSyncOver256K);
            }
            DAddr upload_start = part_begin;
            gpu_modified_ranges.ForEachInRange(part_begin, part_size, [&](DAddr gpu_start, DAddr gpu_end) {
                add_upload(upload_start, gpu_start);
                upload_start = gpu_end;
            });
            add_upload(upload_start, part_begin + part_size);
        };
        // The api path with EDEN_NX2_HV_TLBI_BATCH=1: the page pass's re-protects owe
        // one invalidation over the pages they revoked, made at its end (KickDeferScope), still
        // before UploadMemory below reads the guest bytes.
        std::optional<Common::Nx2Direct::KickDeferScope> kick_defer;
        kick_defer.emplace(Nx2Perf::hv_tlbi_batch && Nx2Perf::HvTlbiApiOn());
        memory_tracker.ForEachUploadRange(device_addr, size, [&](u64 device_addr_out, u64 range_size) {
            verify_clean_fail("clean range uploaded by its sync");
            if (s_total != 0) {
                s_dirty += Nx2Direct::Pages::DemotedBytes(device_addr_out, range_size);
            }
            LcMaps::NoteBytes(device_addr_out, range_size, LcMaps::Field::DirtyBytes);
            if (!ro_shadow) [[likely]] {
                upload_part(device_addr_out, range_size);
                return;
            }
            // Step A, per page against the state the pass cleared by: it cleared the
            // CPU-modified bit of each page not direct then, and a guest fault or a kernel/HLE
            // access may have demoted pages since the decision above (without the buffer cache
            // lock). Only this thread marks pages direct and Pages::Mark takes back any page a
            // racing Demote flagged, so a demoted page is never direct again: a page direct now
            // was direct at the pass and kept its bit, so it is clipped to the sync's bytes, or
            // skipped as the cache copy holds them (ro_unchanged). Any other page is uploaded
            // whole (no page is left without its upload). That is safe for a page demoted since
            // the pass: a fault waits for the page's direct writer before it demotes, so guest
            // memory holds the written bytes, and no direct binding writes the page again behind
            // the cache copy.
            DAddr run_begin = 0;
            DAddr run_end = 0;
            const auto queue = [&](DAddr begin, DAddr end) {
                if (begin >= end) {
                    return;
                }
                if (run_end != begin) {
                    if (run_begin < run_end) {
                        upload_part(run_begin, run_end - run_begin);
                    }
                    run_begin = begin;
                }
                run_end = end;
            };
            constexpr u64 page_size = Nx2Direct::Pages::PAGE_SIZE;
            const DAddr range_end = device_addr_out + range_size;
            for (DAddr page = device_addr_out; page < range_end;) {
                const DAddr page_end =
                    (std::min)(range_end, Common::AlignDown(page, page_size) + page_size);
                if (!Nx2Direct::Pages::AllIn(page, page_end - page)) {
                    queue(page, page_end);
                } else if (!ro_unchanged) {
                    queue((std::max)(page, ro_begin), (std::min)(page_end, ro_end));
                }
                page = page_end;
            }
            if (run_begin < run_end) {
                upload_part(run_begin, run_end - run_begin);
            }
        });
        kick_defer.reset(); // the owed kick, before any guest byte is read
        if (total_size_bytes == 0) {
            return true;
        }
        if (LcMaps::On()) [[unlikely]] {
            LcMaps::Note(device_addr, LcMaps::Field::UpN);
            for (const BufferCopy& copy : upload_copies) {
                LcMaps::NoteBytes(buffer_start + copy.dst_offset, copy.size,
                                  LcMaps::Field::UpBytes);
            }
        }
        const std::span<BufferCopy> copies_span(upload_copies.data(), upload_copies.size());
        const bool in_main_cmdbuf = UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        // Direct writes need no barrier, and the upload command buffer ends with its own.
        if (in_main_cmdbuf) {
            any_buffer_uploaded = true;
        }
        return false;
    } else {
        boost::container::small_vector<BufferCopy, 4> copies;
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        DAddr buffer_start = buffer.CpuAddr();
        memory_tracker.ForEachUploadRange(device_addr, size, [&](u64 device_addr_out, u64 range_size) {
            verify_clean_fail("clean range uploaded by its sync");
            copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = device_addr_out - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        });
        if (total_size_bytes == 0) {
            return true;
        }
        const std::span<BufferCopy> copies_span(copies.data(), copies.size());
        UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        return false;
    }
}

template <class P>
std::pair<DAddr, DAddr> BufferCache<P>::R1Arm(DAddr device_addr, u64 size) {
    R1ApplyPending(); // (pages a drop or cut queued before this record)
    const DAddr lo = Common::AlignUp(device_addr, Core::DEVICE_PAGESIZE);
    const DAddr hi = Common::AlignDown(device_addr + size, Core::DEVICE_PAGESIZE);
    Nx2Perf::Add(Nx2Perf::Counter::CohR1EdgeBytes, size - (hi > lo ? hi - lo : 0));
    if (hi <= lo) {
        return {0, 0};
    }
    // Old download obligations and GPU-owned intervals over the recorded bytes are superseded
    // by the clear (an old download landing later would put them over the clear's bytes); the
    // neighbours keep theirs
    ClearDownload(lo, hi - lo);
    gpu_modified_ranges.Subtract(lo, hi - lo);
    memory_tracker.UnmarkRegionAsCpuModified(lo, hi - lo);
    r1_coh_pages += memory_tracker.ChangeRegionCoh(lo, hi - lo, true);
    // A store fault there is never deferred past its announce (a deferred fault unprotects the
    // page first: stores would land unseen before the page is cut)
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(lo, hi - lo);
    }
    // The front's flush query sees the pages (their bits stay while a record owes them); a
    // uniform slot's ring slice taken before is compared again (EDEN_NX2_UBO_TAGS)
    Tegra::Nx2MarkGpuModified(lo, hi - lo);
    UboTags::guest_writebacks.fetch_add(1, std::memory_order_release);
    Nx2Direct::Pages::Demote(lo, hi - lo, Nx2Direct::Pages::Source::R1);
    Nx2Perf::Add(Nx2Perf::Counter::CohR1Demoted, (hi - lo) / Core::DEVICE_PAGESIZE);
    return {lo, hi};
}

template <class P>
void BufferCache<P>::R1ApplyPending() noexcept {
    if (!Coh::r1_pending.load(std::memory_order_acquire)) {
        return;
    }
    size_t done = 0;
    try {
        Coh::R1TakePending(r1_pending_scratch);
        for (; done < r1_pending_scratch.size(); ++done) {
            const Coh::R1PendingRun& run = r1_pending_scratch[done];
            const u64 cleared =
                memory_tracker.ChangeRegionCoh(run.begin, run.end - run.begin, false);
            r1_coh_pages -= (std::min)(r1_coh_pages, cleared);
            Nx2Perf::Add(Nx2Perf::Counter::CohR1CohCleared, cleared);
            if (!run.cpu) {
                continue;
            }
            for (DAddr page = run.begin; page < run.end; page += Core::DEVICE_PAGESIZE) {
                if (!IsRegionRegistered(page, Core::DEVICE_PAGESIZE)) {
                    // Given up by a CPU write with no buffer over the page: CPU-modified as
                    // without R1 (R1Arm tracked it, no store marks an unregistered page, and a
                    // buffer made later must upload the CPU's bytes). A registered page keeps
                    // the normal ownership handling (OnCPUWrite: GPU-owned bytes there stay
                    // visible)
                    memory_tracker.MarkRegionAsCpuModified(page, Core::DEVICE_PAGESIZE);
                }
            }
        }
    } catch (...) {
        // (the rest stays pending)
        Coh::R1Requeue(std::span{r1_pending_scratch}.subspan(
            (std::min)(done, r1_pending_scratch.size())));
    }
}

template <class P>
bool BufferCache<P>::R1MayHold(DAddr device_addr, u64 size) noexcept {
    if (const u64 epoch = Coh::r1_epoch.load(std::memory_order_acquire);
        epoch != r1_extents_epoch) {
        r1_extent_count = Coh::R1Extents(r1_extents.data(), static_cast<u32>(r1_extents.size()),
                                         r1_extents_epoch);
        Nx2Perf::Add(Nx2Perf::Counter::CohR1ExtentRefresh);
    }
    const DAddr end = device_addr + size;
    for (u32 i = 0; i < r1_extent_count; ++i) {
        if (r1_extents[i].first < end && device_addr < r1_extents[i].second) {
            return true;
        }
    }
    return false;
}

template <class P>
void BufferCache<P>::R1DrainSyncCounts() noexcept {
    Nx2Perf::Add(Nx2Perf::Counter::CohR1SyncZero, std::exchange(r1_sync_zero, 0));
    Nx2Perf::Add(Nx2Perf::Counter::CohR1SyncFiltered, std::exchange(r1_sync_filtered, 0));
    Nx2Perf::Add(Nx2Perf::Counter::CohR1SyncQueried, std::exchange(r1_sync_queried, 0));
}

template <class P>
bool BufferCache<P>::R1Owes(DAddr device_addr, u64 size) noexcept {
    // The page word first (cheap), then the record's exact bytes: a page keeps its word while a
    // neighbouring fragment of a cut record lives on it, and a reader of other bytes there
    // (a report next to it, indices sharing the page) must not be sent to the buffer path
    return r1_coh_pages != 0 && memory_tracker.IsRegionCoh(device_addr, size) &&
           Coh::R1Overlaps(device_addr, size);
}

template <class P>
void BufferCache<P>::R1RepairRange(DAddr device_addr, u64 size) noexcept {
    if (r1_coh_pages == 0 || size == 0) {
        return;
    }
    try {
        R1ApplyPending();
        if (!memory_tracker.IsRegionCoh(device_addr, size)) {
            return;
        }
        Nx2Perf::Add(Nx2Perf::Counter::CohR1DownloadOwed);
        const DAddr end = device_addr + size;
        ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
            const DAddr lo = (std::max)(device_addr, buffer.CpuAddr());
            const DAddr hi = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
            if (lo < hi) {
                R1Repair(&buffer, lo, hi - lo);
            }
        });
        // Pages still owed: no buffer copy over them to fill (nothing is landed for those; the
        // cleared image's own flush is their way into guest memory), or record bytes outside
        // the range asked for
        if (memory_tracker.IsRegionCoh(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::CohR1DownloadUnfilled);
        }
    } catch (...) {
    }
}

template <class P>
void BufferCache<P>::R1SelfTest() noexcept {
    if (!Coh::r1_on) {
        return;
    }
    // Synthetic pages near the end of the device address space (no mapping uses them)
    constexpr DAddr Base = (DAddr{1} << 36) - 0x200000;
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    std::optional<Coh::SelfTestCounters> counters_held{std::in_place}; // (until the tally below)
    try {
        // 1. A CPU write touching one page of a record: that page owes no repair any more, the
        //    other still does (armed by hand: R1Arm would track the synthetic pages in device
        //    memory)
        //    Tracked as R1Arm does (unmapped device pages: the caching count skips them); the
        //    page a CPU write gives up is CPU-modified again (a buffer made later uploads it)
        memory_tracker.UnmarkRegionAsCpuModified(Base, 0x2000);
        r1_coh_pages += memory_tracker.ChangeRegionCoh(Base, 0x2000, true);
        Coh::R1Record(Base, Base + 0x2000, 0x12345678);
        Coh::R1CpuTouch(Base + 0x10, 4);
        R1ApplyPending();
        check(!memory_tracker.IsRegionCoh(Base, 0x1000) && !R1Owes(Base, 0x1000) &&
                  memory_tracker.IsRegionCpuModified(Base, 0x1000) &&
                  memory_tracker.IsRegionCoh(Base + 0x1000, 0x1000) &&
                  R1Owes(Base + 0x1000, 0x10) &&
                  // (its CPU bit: the coverage's all_modified leaves the coherence word out)
                  !memory_tracker.CpuCoverage(Base + 0x1000, 0x1000).all_modified,
              "1: touched page given up (CPU-modified), the other owed (tracked)");
        // 2. The front's published page bit stays while a record owes the page
        gpu_modified_ranges.Add(Base + 0x1100, 0x40);
        gpu_modified_ranges.Subtract(Base + 0x1100, 0x40);
        check(Tegra::Nx2IsRangeGpuModified(Base + 0x1000, 0x1000), "2: front bit kept");
        // 3. The buffer GC's cut over the record: nothing owed after
        R1CpuCut(Base, 0x2000);
        check(!Coh::R1Overlaps(Base, 0x2000) && !memory_tracker.IsRegionCoh(Base, 0x2000),
              "3: GC cut");
        gpu_modified_ranges.Add(Base, 0x2000); // (clears the synthetic front bits again)
        gpu_modified_ranges.Subtract(Base, 0x2000);
        // 4. The sync pre-filter's extents, taken again after the records changed: every live
        //    record inside them, a gap between two records outside; past 8 records their hull
        const auto inside = [&](DAddr begin, DAddr end) {
            (void)R1MayHold(0, 1); // (takes the extents again if the epoch moved)
            return std::ranges::any_of(
                std::span{r1_extents.data(), r1_extent_count},
                [&](const auto& extent) { return extent.first <= begin && end <= extent.second; });
        };
        Coh::R1Record(Base + 0x10000, Base + 0x11000, 0x01010101);
        Coh::R1Record(Base + 0x20000, Base + 0x20800, 0x02020202);
        check(inside(Base + 0x10000, Base + 0x11000) && inside(Base + 0x20000, Base + 0x20800) &&
                  !R1MayHold(Base + 0x15000, 0x1000),
              "4: extents hold the records, not the gap");
        for (DAddr at = Base + 0x30000; at < Base + 0x30000 + 9 * 0x2000; at += 0x2000) {
            Coh::R1Record(at, at + 0x1000, 0x03030303);
        }
        bool all = inside(Base + 0x10000, Base + 0x11000) && inside(Base + 0x20000, Base + 0x20800);
        for (DAddr at = Base + 0x30000; at < Base + 0x30000 + 9 * 0x2000; at += 0x2000) {
            all = all && inside(at, at + 0x1000);
        }
        check(all && r1_extent_count == 1, "4: past 8 records their hull holds them all");
        Coh::R1Cut(Base, 0x100000, false); // (as an unmap: all records gone)
        R1ApplyPending();
        check(!R1MayHold(Base, 0x100000), "4: no extent after the cut");
        // 5. One download request over two adjacent buffers: each buffer's collect takes its own
        //    GPU-written bytes, with offsets from its own start, and leaves the other's
        {
            const DAddr A = Base + 0x100000;
            const DAddr B = A + 0x2000;
            memory_tracker.UnmarkRegionAsCpuModified(A, 0x4000);
            memory_tracker.MarkRegionAsGpuModified(A + 0x1000, 0x2000);
            gpu_modified_ranges.Add(A + 0x1800, 0x1000); // 0x800 in each buffer
            boost::container::small_vector<BufferCopy, 1> copies;
            u64 total = 0;
            u64 largest = 0;
            const auto [a_begin, a_end] = DownloadDemand(A, A + 0x2000, A, 0x4000);
            CollectDownloadRanges(A, a_begin, a_end - a_begin, copies, total, largest);
            check(a_begin == A && a_end == B && copies.size() == 1 &&
                      copies[0].src_offset == 0x1800 && copies[0].size == 0x800 &&
                      gpu_modified_ranges.Intersects(B, 0x800) &&
                      !gpu_modified_ranges.Intersects(A, 0x2000),
                  "5: the first buffer's collect takes its own bytes only");
            copies.clear();
            total = 0;
            const auto [b_begin, b_end] = DownloadDemand(B, B + 0x2000, A, 0x4000);
            CollectDownloadRanges(B, b_begin, b_end - b_begin, copies, total, largest);
            check(b_begin == B && b_end == B + 0x2000 && copies.size() == 1 &&
                      copies[0].src_offset == 0 && copies[0].size == 0x800 &&
                      !gpu_modified_ranges.Intersects(A, 0x4000),
                  "5: the second buffer's collect takes the rest, from its own start");
            gpu_modified_ranges.Subtract(A, 0x4000);
            memory_tracker.MarkRegionAsCpuModified(A, 0x4000);
        }
        // 12. A DMA clear that is refused (no buffer copy over the range) cuts nothing (plan
        //     amendment 6: the cut comes behind acceptance); the fill then reaches guest
        //     memory, and the hand-over funnel of that CPU write (WriteMemory's first
        //     statement, called here by itself: the rest of WriteMemory wants mapped pages)
        //     cuts the record's page and is tallied
        {
            const DAddr C = Base + 0x110000;
            Coh::R1Record(C, C + 0x1000, 0x0C0C0C0C);
            const bool taken = DMAClearAt(C + 0x100, 0x40, 0);
            check(!taken && Coh::R1Overlaps(C + 0x100, 0x40) && Coh::R1Overlaps(C, 0x1000),
                  "12: a refused DMA clear keeps the record");
            const u64 before = Coh::R1FunnelCuts(Coh::R1FunnelWriteMemory);
            Coh::R1CpuTouch(C + 0x100, 0x40, Coh::R1FunnelWriteMemory);
            R1ApplyPending();
            check(!Coh::R1Overlaps(C, 0x1000) &&
                      Coh::R1FunnelCuts(Coh::R1FunnelWriteMemory) == before + 1,
                  "12: its guest-memory fill cuts by the write_memory funnel");
        }
        // 13. A guessed writer's reach is fixed before its own sync repair takes the pieces of
        //     the image that holds its base. Image A over four pages, its first page taken
        //     by an earlier consumer, only its second page still recorded; a newer clear B of
        //     another image over the last two. A guessed writer from A's second page: its
        //     sync repair takes A's piece (B is no holder's: it stays), after which no record
        //     names A. The reach fixed before reaches A's end, so the commit cuts B.
        if (Coh::g_op.reserved == 0) {
            const DAddr D = Base + 0x120000;
            const bool was_open = Coh::g_op.open;
            memory_tracker.UnmarkRegionAsCpuModified(D, 0x4000);
            r1_coh_pages += memory_tracker.ChangeRegionCoh(D, 0x4000, true);
            Coh::R1Record(D + 0x1000, D + 0x2000, 0x0A0A0A0A, D, D + 0x4000);
            Coh::R1Record(D + 0x2000, D + 0x4000, 0x0B0B0B0B, D + 0x2000, D + 0x4000);
            Coh::BeginOp(); // (the sync and the bind are one operation's)
            Coh::t_sync_reach = {D + 0x1000, 0x3000, true};
            std::array<Coh::R1Piece, 4> pieces{};
            const u32 taken = Coh::R1Take(D + 0x1000, 0x3000, true, pieces.data(), 4);
            const Coh::R1Reach fixed = Coh::t_sync_reach;
            check(taken == 1 && pieces[0].pattern == 0x0A0A0A0A && fixed.limit_valid &&
                      fixed.limit == D + 0x4000 && Coh::R1Overlaps(D + 0x2000, 0x2000) &&
                      Coh::R1GuessedLimit(D + 0x1000, 0x3000) == D + 0x1000,
                  "13: the reach is fixed before the repair; afterwards no holder is left");
            CohBindWritten(NULL_BUFFER_ID, Coh::ViewBuffer, D + 0x1000, 0x3000,
                           static_cast<u8>(SizeSource::Guess8M), false, true);
            const bool reserved = Coh::g_op.reserved == 1 &&
                                  Coh::g_op.reservations[0].limit == D + 0x4000;
            for (const Coh::Reservation& reservation : Coh::TakeReservations()) {
                Coh::CommitReservation(reservation, false);
            }
            Coh::CommitOp();
            check(reserved && !Coh::R1Overlaps(D, 0x4000),
                  "13: the writer is reserved with that reach and its commit cuts the newer record");
            Coh::g_op.open = was_open;
            Coh::t_sync_reach = {};
            R1ApplyPending();
            r1_coh_pages -= (std::min)(r1_coh_pages,
                                       memory_tracker.ChangeRegionCoh(D, 0x4000, false));
            memory_tracker.MarkRegionAsCpuModified(D, 0x4000);
        }
        // 14. The take against a store section (2C-c point 2). Another thread is in a section
        //     on the first page of a record: it holds the page's store lock, has stored, and
        //     has not cut yet. The take must wait for the section's end, and then finds the
        //     page cut: it takes the second page only. (Without the lock it would take the
        //     first page's constant with the store's bytes already in guest memory.)
        //     (Not with the debug ownership check, whose bounded wait gives the take up.)
        if (const char* const debug = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
            Coh::r1_excl && (debug == nullptr || debug[0] != '1')) {
            const DAddr S = Base + 0x30000;
            Coh::R1Record(S, S + 0x2000, 0x14141414);
            std::mutex& stripe = Core::Memory::CachedWriteLock(
                reinterpret_cast<const void*>(static_cast<uintptr_t>(S)));
            std::atomic<int> stage{0}; // 1: in the section; 2: the take returned
            bool blocked = false;
            std::thread section{[&] {
                stripe.lock();
                stage.store(1);
                // (the store happened; the take is asked for now and must not come back)
                std::this_thread::sleep_for(std::chrono::milliseconds{3});
                blocked = stage.load() == 1;
                Coh::R1CpuTouch(S + 0x100, 8, Coh::R1FunnelSectionEnd); // the section's cut
                stripe.unlock();
            }};
            while (stage.load() == 0) {
                std::this_thread::yield();
            }
            std::array<Coh::R1Piece, 4> pieces{};
            const u32 taken = R1TakeLocked(S, 0x2000, false, pieces.data(), 4);
            stage.store(2);
            section.join();
            check(blocked, "14: the take waits for the section's end");
            check(taken == 1 && pieces[0].begin == S + 0x1000 && pieces[0].end == S + 0x2000,
                  "14: the take finds the section's page cut");
            Coh::R1Cut(S, 0x2000, false);
            std::vector<Coh::R1PendingRun> runs;
            Coh::R1TakePending(runs); // (synthetic pages: nothing armed for them)
        }
    } catch (...) {
        check(false, "exception");
    }
    counters_held.reset();
    Coh::SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "EDEN_NX2_COH_R1 buffer self-test: {} failed ({})", failed, detail);
    } else {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_R1 buffer self-test: passed (cases 1-5, 12-14)");
    }
}

template <class P>
void BufferCache<P>::R1CpuCut(DAddr device_addr, u64 size) noexcept {
    if (r1_coh_pages == 0 || size == 0) {
        return;
    }
    Coh::R1CpuTouch(device_addr, size, Coh::R1FunnelGc);
    R1ApplyPending();
}

template <class P>
void BufferCache<P>::R1NoteBypass(DAddr device_addr, u64 size) noexcept {
    if (r1_coh_pages != 0 && size != 0 && memory_tracker.IsRegionCoh(device_addr, size)) {
        Nx2Perf::Add(Nx2Perf::Counter::CohR1BypassReads);
    }
}

template <class P>
void BufferCache<P>::RepairImageBytes(Buffer* target, DAddr device_addr, u64 size) noexcept {
    if (!CohDir::uploads_pending.load(std::memory_order_acquire) || !target) {
        return;
    }
    auto& buffer = *target;
    std::vector<CohDir::UploadRun> runs;
    CohDir::TakeUploads((std::max)(buffer.CpuAddr(), device_addr),
                        (std::min)(buffer.CpuAddr() + buffer.SizeBytes(), device_addr + size), runs);
    for (const auto& run : runs) {
        const u64 bytes = run.end - run.begin;
        ClearDownload(run.begin, bytes);
        gpu_modified_ranges.Subtract(run.begin, bytes);
        std::array copies{BufferCopy{.src_offset = 0, .dst_offset = run.begin - buffer.CpuAddr(),
                                     .size = bytes}};
        if (UploadMemory(buffer, bytes, bytes, copies)) {
            any_buffer_uploaded = true;
        }
    }
}

template <class P>
void BufferCache<P>::R1Repair(BufferId buffer_id, DAddr device_addr, u64 size) noexcept {
    const bool clean = (r1_coh_pages == 0) & !CohDir::uploads_pending.load(std::memory_order_acquire);
    if (clean || buffer_id == NULL_BUFFER_ID) {
        r1_sync_zero += static_cast<u64>((r1_coh_pages == 0) & Coh::r1_on);
        return;
    }
    R1Repair(&slot_buffers[buffer_id], device_addr, size);
}

template <class P>
void BufferCache<P>::R1Repair(Buffer* buffer, DAddr device_addr, u64 size) noexcept {
    if (CohDir::HasUpload(device_addr, size)) RepairImageBytes(buffer, device_addr, size);
    R1ApplyPending();
    if (r1_coh_pages == 0 || size == 0) {
        r1_sync_zero += static_cast<u64>((r1_coh_pages == 0) & Coh::r1_on);
        return;
    }
    if (!R1MayHold(device_addr, size)) {
        ++r1_sync_filtered;
        return;
    }
    ++r1_sync_queried;
    if constexpr (!IS_OPENGL) {
        try {
            if (buffer == nullptr || !memory_tracker.IsRegionCoh(device_addr, size)) {
                return;
            }
            const Coh::R1Reach reach = Coh::t_sync_reach;
            const bool guessed =
                reach.guessed && reach.device_addr == device_addr && reach.size == size;
            const Coh::Materialising materialising; // (a copy of the clear: it mints nothing)
            std::array<Coh::R1Piece, 8> pieces;
            for (u32 count = static_cast<u32>(pieces.size()); count == pieces.size();) {
            count = R1TakeLocked(device_addr, size, guessed, pieces.data(),
                                 static_cast<u32>(pieces.size()));
            for (u32 i = 0; i < count; ++i) {
                const Coh::R1Piece& piece = pieces[i];
                // The 4-byte aligned interior by a fill; unaligned remnants (a store or a rounded
                // invalidation cut the record mid-word) by a copy of exactly their bytes
                const DAddr lo = (std::min)(Common::AlignUp(piece.begin, 4), piece.end);
                const DAddr hi = (std::max)(Common::AlignDown(piece.end, 4), lo);
                if (hi > lo) {
                    runtime.ClearBuffer(buffer->Handle(), buffer->Offset(lo), hi - lo,
                                        piece.pattern, Nx2Perf::BreakReason::Clear);
                }
                std::array<BufferCopy, 2> copies;
                size_t num_copies = 0;
                u64 remnant = 0;
                if (piece.begin < lo) {
                    copies[num_copies++] = {.src_offset = 0, .dst_offset = buffer->Offset(piece.begin),
                                            .size = lo - piece.begin};
                    remnant += lo - piece.begin;
                }
                if (hi < piece.end) {
                    copies[num_copies++] = {.src_offset = 0, .dst_offset = buffer->Offset(hi),
                                            .size = piece.end - hi};
                    remnant += piece.end - hi;
                }
                if (num_copies != 0) {
                    auto staging = runtime.UploadStagingBuffer(8);
                    // The pattern at each remnant's own phase (its address mod 4)
                    for (size_t c = 0; c < num_copies; ++c) {
                        const DAddr at = buffer->CpuAddr() + copies[c].dst_offset;
                        copies[c].src_offset = staging.offset + c * 4 + (at & 3);
                    }
                    for (u32 b = 0; b < 8; ++b) {
                        staging.mapped_span[b] = static_cast<u8>(piece.pattern >> (8 * (b % 4)));
                    }
                    runtime.CopyBuffer(buffer->Handle(), staging.buffer,
                                       std::span<const BufferCopy>{copies.data(), num_copies},
                                       true, Nx2Perf::BreakReason::Upload);
                    Nx2Perf::Add(Nx2Perf::Counter::CohR1RemnantBytes, remnant);
                }
                const u32 fill_size = static_cast<u32>(piece.end - piece.begin);
                buffer->MarkUsage(buffer->Offset(piece.begin), fill_size, true);
                // Written (as ObtainCPUBuffer's MarkAsWritten): the buffer copy
                // holds the clear's bytes, guest memory does not (a CPU read downloads them)
                MarkWrittenBuffer(FindBuffer(piece.begin, fill_size, false), piece.begin,
                                  fill_size, true);
                CohDir::Filled(piece.begin, piece.end, piece.pattern);
                Nx2Perf::Add(Nx2Perf::Counter::CohR1Fills);
                Nx2Perf::Add(Nx2Perf::Counter::CohR1FillBytes, fill_size);
            }
            } // (drained: every piece, not the first 8)
            // Pages of the range left with no record bytes stop owing a repair
            const DAddr first = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
            const DAddr last = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
            for (DAddr page = first; page < last; page += Core::DEVICE_PAGESIZE) {
                if (memory_tracker.IsRegionCoh(page, Core::DEVICE_PAGESIZE) &&
                    !Coh::R1Overlaps(page, Core::DEVICE_PAGESIZE)) {
                    const u64 cleared =
                        memory_tracker.ChangeRegionCoh(page, Core::DEVICE_PAGESIZE, false);
                    r1_coh_pages -= (std::min)(r1_coh_pages, cleared);
                    Nx2Perf::Add(Nx2Perf::Counter::CohR1CohCleared, cleared);
                }
            }
        } catch (...) {
        }
    }
}

template <class P>
u32 BufferCache<P>::R1TakeLocked(DAddr device_addr, u64 size, bool guessed, Coh::R1Piece* out,
                                 u32 max) noexcept {
    std::array<Coh::R1Piece, 8> candidates;
    max = (std::min)(max, static_cast<u32>(candidates.size()));
retry:
    const u32 seen = Coh::r1_excl ? Coh::R1Peek(device_addr, size, guessed, candidates.data(), max) : 0;
    if (seen == 0) {
        // (the take's reach and counts; it finds nothing: records are made under this lock)
        return Coh::R1Take(device_addr, size, guessed, out, max);
    }
    static const bool ownership_check = [] {
        const char* value = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
        return value != nullptr && value[0] == '1';
    }();
    // The stripes of the candidates' pages: a bit each, so they come out distinct and in
    // address order. A page without host memory has no store section; it takes the stripe of
    // its device address (the self-test's pages).
    constexpr size_t Stripes = 1024;
    std::mutex* const base = &Core::Memory::CachedWriteLock(nullptr);
    std::array<u64, Stripes / 64> wanted{};
    for (u32 i = 0; i < seen; ++i) {
        const DAddr first = Common::AlignDown(candidates[i].begin, Core::DEVICE_PAGESIZE);
        for (DAddr page = first; page < candidates[i].end; page += Core::DEVICE_PAGESIZE) {
            const u8* const host = device_memory.template GetPointer<u8>(page);
            std::mutex* const lock = &Core::Memory::CachedWriteLock(
                host != nullptr ? static_cast<const void*>(host)
                                : reinterpret_cast<const void*>(static_cast<uintptr_t>(page)));
            const size_t index = static_cast<size_t>(lock - base);
            wanted[(index / 64) % wanted.size()] |= u64{1} << (index % 64);
        }
    }
    const u64 start = Nx2Perf::enabled ? Nx2Perf::CsNowNs() : 0;
    u64 locked = 0;
    u64 waits = 0;
    bool all = true;
    const auto release = [&](size_t upto_word, u64 upto_bits) {
        for (size_t word = 0; word <= upto_word && word < wanted.size(); ++word) {
            u64 bits = wanted[word] & (word == upto_word ? upto_bits : ~u64{0});
            for (; bits != 0; bits &= bits - 1) {
                base[word * 64 + static_cast<size_t>(std::countr_zero(bits))].unlock();
            }
        }
    };
    size_t stop_word = wanted.size();
    u64 stop_bits = 0;
    for (size_t word = 0; word < wanted.size() && all; ++word) {
        for (u64 bits = wanted[word]; bits != 0; bits &= bits - 1) {
            std::mutex& lock = base[word * 64 + static_cast<size_t>(std::countr_zero(bits))];
            if (!lock.try_lock()) {
                // WriteBackDownload's protocol (LockGuestPage): an ownership transfer that
                // holds the page lock only try-locks the caches and lets go while a thread
                // waits here; with the debug ownership check, a bounded wait, then no take
                ++waits;
                if (!ownership_check) {
                    std::atomic<u32>& waiters = Core::Memory::CachedWriteLockWaiters();
                    waiters.fetch_add(1, std::memory_order_relaxed);
                    lock.lock();
                    waiters.fetch_sub(1, std::memory_order_relaxed);
                } else {
                    bool got = false;
                    for (int attempt = 0; !got && attempt < 1000; ++attempt) {
                        std::this_thread::yield();
                        got = lock.try_lock();
                    }
                    if (!got) {
                        all = false;
                        stop_word = word;
                        stop_bits = (bits & (~bits + 1)) - 1; // (the stripes below this one)
                        break;
                    }
                }
            }
            ++locked;
        }
    }
    u32 count = 0;
    if (all) {
        count = Coh::R1Take(device_addr, size, guessed, out, max, {candidates.data(), seen});
        release(wanted.size() - 1, ~u64{0});
        if (count == Coh::RetryTake) {
            goto retry;
        }
    } else {
        release(stop_word, stop_bits); // (nothing is taken: the pages keep owing the repair)
        Nx2Perf::Add(Nx2Perf::Counter::CohExactLockBusy);
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohR1TakeLocked);
    Nx2Perf::Add(Nx2Perf::Counter::CohR1TakeStripes, locked);
    Nx2Perf::Add(Nx2Perf::Counter::CohR1TakeWaits, waits);
    if (start != 0) {
        Nx2Perf::Add(Nx2Perf::Counter::CohR1TakeLockNs, Nx2Perf::CsNowNs() - start);
    }
    return count;
}

template <class P>
bool BufferCache<P>::UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                                  std::span<BufferCopy> copies) {
    // EDEN_NX2_COH_DIR: a refresh from guest memory (one call; it returns at once with the
    // switch off)
    CohDir::FeedBufferUpload(buffer.CpuAddr(), copies);
#ifdef NX2_COH_DIAG
    if constexpr (!IS_OPENGL) {
        if (CohCensus::on && CohDir::settle) {
            for (const auto& copy : copies) {
                const auto offset = copy.dst_offset;
                const auto lo = buffer.CpuAddr() + offset;
                auto sample = CohDir::SampleDiscard(0, lo, lo + copy.size, true);
                if (!sample) continue;
                CohDir::TraceNow();
                const auto mapped = buffer.HostWriteMemory();
                if (!mapped.empty() && !buffer.HasPendingTransfer(offset, copy.size) &&
                    !buffer.RangeUseTick(offset, copy.size, true)) {
                    const u8* data = mapped.data() + offset;
                    CohDir::ResolveDiscard(sample, std::vector<u8>(data, data + copy.size), {});
                } else {
                    // Poll completion at the existing frame boundary. Mark the read
                    // first so direct upload and reordering cannot pass the snapshot.
                    auto map = runtime.DownloadStagingBuffer(copy.size, true);
                    const std::array snapshot{BufferCopy{.src_offset = offset,
                        .dst_offset = map.offset, .size = copy.size}};
                    runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
                    buffer.MarkUsage(offset, copy.size, false);
                    runtime.CopyBuffer(map.buffer, buffer, snapshot, false, Nx2Perf::BreakReason::Readback);
                    runtime.PostCopyBarrier(Nx2Perf::BreakReason::Readback);
                    refresh_reads.push_back({map, runtime.CurrentTick(), copy.size, std::move(sample)});
                }
            }
        }
    }
#endif
    Nx2Perf::Add(Nx2Perf::Counter::Uploads);
    Nx2Perf::Add(Nx2Perf::Counter::UploadBytes, total_size_bytes);
    Nx2Perf::AddUploadSiteBytes(total_size_bytes); // copycensus
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcUploadNs, Nx2Perf::enabled};
#ifdef NX2_COH_DIAG
    L5::Charge l5_upload{L5::Upload, total_size_bytes};
#endif
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        return MappedUploadMemory(buffer, total_size_bytes, copies);
    } else {
        ImmediateUploadMemory(buffer, largest_copy, copies);
        return true;
    }
}

template <class P>
void BufferCache<P>::ImmediateUploadMemory([[maybe_unused]] Buffer& buffer,
                                           [[maybe_unused]] u64 largest_copy,
                                           [[maybe_unused]] std::span<const BufferCopy> copies) {
    if constexpr (!USE_MEMORY_MAPS_FOR_UPLOADS) {
        std::span<u8> immediate_buffer;
        for (const BufferCopy& copy : copies) {
            std::span<const u8> upload_span;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            if (IsRangeGranular(device_addr, copy.size)) {
                Common::Nx2Direct::BeforeGuestRead(device_addr, copy.size);
                auto* const ptr = device_memory.GetPointer<u8>(device_addr);
                if (ptr != nullptr) {
                    upload_span = std::span(ptr, copy.size);
                }
            } else {
                if (immediate_buffer.empty()) {
                    immediate_buffer = ImmediateBuffer(largest_copy);
                }
                device_memory.ReadBlockUnsafe(device_addr, immediate_buffer.data(), copy.size);
                upload_span = immediate_buffer.subspan(0, copy.size);
            }
            buffer.ImmediateUpload(copy.dst_offset, upload_span);
        }
    }
}

template <class P>
u8* BufferCache<P>::DirectWritePointer(Buffer& buffer, std::span<const BufferCopy> copies) {
    // The CPU may write the ranges straight into the mapped buffer when no GPU work recorded or
    // in flight touches them: no use (MarkUsage, kept until the GPU ran the last one) and no
    // transfer still to write them. The writes are coherent and land before the vkQueueSubmit of
    // any later command reading them. GPU-written ranges never get here: uploads skip them.
    // Grouped array captures (EDEN_NX2_ARRAY_CAPTURE_GROUP) rely on this for correctness: a
    // snapshot copied ahead from a cache buffer marks its range used (MarkUsage), and the
    // IsRangeBusy check below keeps a CPU write from changing the bytes before that copy ran.
    if constexpr (IS_OPENGL) {
        return nullptr;
    } else {
        const std::span<u8> mapped = buffer.HostWriteMemory();
        if (mapped.empty()) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectRejectNotMapped);
            return nullptr;
        }
        if (runtime.IsFree(buffer.LastUsageTick())) {
            buffer.ResetUsageTracking();
        }
        // Every use counts (IsRangeBusy, RangeUseTick with writes_only false): reads, and writes
        // of storage and transform feedback bindings, which may_write does not track.
        bool stale_bitmap = false;
        for (const BufferCopy& copy : copies) {
            if (!buffer.IsRangeBusy(copy.dst_offset, copy.size)) {
                stale_bitmap = stale_bitmap || (Nx2Perf::enabled &&
                                                buffer.IsRegionUsed(copy.dst_offset, copy.size));
                continue;
            }
            Nx2Perf::Add(Nx2Perf::Counter::DirectRejectInUse);
            if (Nx2Perf::enabled) {
                using Nx2Perf::Counter;
                const u64 recorded =
                    runtime.RecordedTick(buffer.RangeUseTick(copy.dst_offset, copy.size, false));
                Nx2Perf::Add(recorded < runtime.CurrentTick() ? Counter::DirectRejectInflight
                             : runtime.SubmitOwed()           ? Counter::DirectRejectCurOwed
                                                              : Counter::DirectRejectCur);
            }
            return nullptr;
        }
        for (const BufferCopy& copy : copies) {
            if (buffer.HasPendingTransfer(copy.dst_offset, copy.size)) {
                Nx2Perf::Add(Nx2Perf::Counter::DirectRejectPendingTransfer);
                return nullptr;
            }
        }
        if (stale_bitmap) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectAcceptRangeFree);
        }
        return mapped.data();
    }
}

template <class P>
std::optional<typename BufferCache<P>::Async_Buffer> BufferCache<P>::TryShadowBinding(
    BufferId buffer_id, DAddr device_addr, u32 size, bool is_written, bool is_compute,
    bool& synced) {
#ifdef NX2_COH_DIAG
    L5::Charge l5_try{L5::Sync};
#endif
    // EDEN_NX2_COH_R1: repairs before the clean test and the read-only shadow (which reads
    // guest memory: refused afterwards, the filled range is GPU-modified)
    Nx2Perf::CsPhaseScope cs_phase{Nx2Perf::CsPhase::Sync}; // cs_sync_ns (in a dispatch)
    // A read-only binding the guest CPU wrote while the GPU still uses (or will still write) the
    // cached copy needs a GPU copy, and a render pass break, to sync. A snapshot of the guest bytes
    // in the upload ring is bound instead, like small uniform buffers are. The cached range stays
    // CPU-dirty and syncs once it is idle. Ring slices live until the GPU ran their command buffer.
    // `synced` tells the caller SynchronizeBuffer would change nothing: the page pass here then
    // replaces its pass.
    synced = false;
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        // Perf mode: the refusal, for the sync upload it leaves (Nx2Perf::UploadBreak).
        const auto refuse = [&](Nx2Perf::UploadBreakWhy why) {
            if (Nx2Perf::enabled) {
                Nx2Perf::shadow_refusal = {.addr = device_addr, .size = size, .why = why};
            }
        };
        if (Nx2Perf::enabled) {
            Nx2Perf::shadow_refusal = {};
        }
        if (buffer_id == NULL_BUFFER_ID || size == 0) {
            return std::nullopt;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const u32 offset = buffer.Offset(device_addr);
        if (runtime.IsFree(buffer.LastUsageTick())) {
            buffer.ResetUsageTracking();
        }
        // EDEN_NX2_DRAWPREP_STATS: shadow_try_* / shadow_clean_* by the caller's bind site.
        int stats_site = -1;
        if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
            using Site = Nx2Perf::UploadSite;
            const Site site = Nx2Perf::upload_site;
            stats_site = site == Site::Index      ? 0
                         : site == Site::Vertex   ? 1
                         : site == Site::UboGfx   ? 2
                         : site == Site::UboCompute ? 3
                         : site == Site::SsboRo || site == Site::SsboRw ? (is_compute ? 5 : 4)
                                                                        : -1;
            if (stats_site >= 0) {
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::ShadowTryIndex) + stats_site));
            }
        }
        // Sync fast bit 2: the CPU coverage before the busy test. A range with no CPU-modified
        // and no untracked page holds no direct page either (those stay CPU-modified and
        // untracked): SynchronizeBuffer would change nothing. EDEN_NX2_SYNC_FAST=verify: the
        // verdict is noted for the caller's SynchronizeBuffer (left to it below), which must find
        // nothing to do.
        std::optional<CpuPageCoverage> early;
        bool early_clean = false;
        if (Nx2Perf::sync_fast_verify) [[unlikely]] {
            sync_fast_clean_verdict = {}; // only a verdict of this call may reach a sync
        }
        // Stops at the first dirty word: a dirty range (often all of it) pays one word here,
        // the full coverage below only if it is busy.
        early_clean = !memory_tracker.IsRegionCpuModifiedOrUntracked(device_addr, size);
        // Type::Coh is in the word just tested. Only a dirty word or a pending
        // image upload can require a repair. Re-read after pending cuts drain.
        if (CohDir::HasUpload(device_addr, size) ||
            (!early_clean && r1_coh_pages && memory_tracker.IsRegionCoh(device_addr, size))) [[unlikely]] {
            R1Repair(buffer_id, device_addr, size);
            early_clean = !memory_tracker.IsRegionCpuModifiedOrUntracked(device_addr, size);
        }
        if (early_clean) {
            early = CpuPageCoverage{
                .any_modified = false, .all_modified = false, .any_untracked = false};
        }
        if (early_clean && !Nx2Perf::sync_fast_verify) {
            // shadow_clean_* as without the bit: the clean ranges the busy test passes.
            if (stats_site >= 0 && !buffer.IsRangeBusy(offset, size) &&
                !buffer.HasPendingTransfer(offset, size)) [[unlikely]] {
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::ShadowCleanIndex) + stats_site));
            }
            synced = true;
            return std::nullopt;
        }
        // Every use counts (IsRangeBusy): storage and transform feedback writers lack may_write.
        // Grouped array captures (EDEN_NX2_ARRAY_CAPTURE_GROUP) rely on it too: a snapshot copied
        // ahead marks its range used (MarkUsage) so the sync below does not go around it.
        if (!buffer.IsRangeBusy(offset, size) && !buffer.HasPendingTransfer(offset, size)) {
            if (early_clean) [[unlikely]] {
                sync_fast_clean_verdict = {device_addr, size};
            }
            if (stats_site >= 0) [[unlikely]] {
                const CpuPageCoverage clean =
                    early ? *early : memory_tracker.CpuCoverage(device_addr, size);
                if (!clean.any_modified && !clean.any_untracked) {
                    Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                        static_cast<u32>(Nx2Perf::Counter::ShadowCleanIndex) + stats_site));
                }
            }
            return std::nullopt; // A direct write or the upload command buffer syncs it, no break
        }
        const CpuPageCoverage pages = early ? *early : memory_tracker.CpuCoverage(device_addr, size);
        if (!pages.any_modified) {
            // No upload range, and no untracked page for ForEachUploadRange to protect again.
            synced = !pages.any_untracked;
            return std::nullopt;
        }
        if (is_written) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectWritten);
            refuse(Nx2Perf::UploadBreakWhy::NotReadOnly);
            return std::nullopt;
        }
        if (size > UMA_SHADOW_MAX_BYTES) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectTooBig);
            refuse(Nx2Perf::UploadBreakWhy::TooLarge);
            return std::nullopt;
        }
        // Guest memory must be authoritative for every byte: only when each page of the binding
        // is CPU-dirty would the cached path have uploaded all of it from guest memory too (after
        // any earlier GPU write into it). Clean pages may hold GPU data guest memory lacks, such
        // as query values published only at a later fence.
        if (!pages.all_modified) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectPartialDirty);
            refuse(Nx2Perf::UploadBreakWhy::PartialDirty);
            return std::nullopt;
        }
        // GPU-written bytes exist only in the cached copy, as do queued query values.
        if (IsRegionGpuModified(device_addr, size) ||
            memory_tracker.IsRegionGpuModified(device_addr, size)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectGpuModified);
            refuse(Nx2Perf::UploadBreakWhy::GpuWritten);
            return std::nullopt;
        }
        if (buffer.HasPendingTransfer(offset, size, Buffer::PendingGpuData)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectGpuPending);
            refuse(Nx2Perf::UploadBreakWhy::GpuWritten);
            return std::nullopt;
        }
        // Nor may this draw or dispatch write the range through another binding (bound later, so
        // not GPU-modified yet): the shader would not see its own writes.
        bool aliases_written = false;
        const auto scan = [&](u64 mask, const auto& bindings) {
            ForEachEnabledBit(mask, [&](u32 index) {
                const auto& other = bindings[index];
                aliases_written |= other.size != 0 && other.device_addr < device_addr + size &&
                                   device_addr < other.device_addr + other.size;
            });
        };
        if (is_compute) {
            scan(channel_state->enabled_compute_storage_buffers &
                     channel_state->written_compute_storage_buffers,
                 channel_state->compute_storage_buffers);
            scan(channel_state->enabled_compute_texture_buffers &
                     channel_state->written_compute_texture_buffers,
                 channel_state->compute_texture_buffers);
        } else {
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                scan(channel_state->enabled_storage_buffers[stage] &
                         channel_state->written_storage_buffers[stage],
                     channel_state->storage_buffers[stage]);
                scan(channel_state->enabled_texture_buffers[stage] &
                         channel_state->written_texture_buffers[stage],
                     channel_state->texture_buffers[stage]);
            }
        }
        if (aliases_written) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectWritten);
            refuse(Nx2Perf::UploadBreakWhy::NotReadOnly);
            return std::nullopt;
        }
#ifdef NX2_COH_DIAG
        L5::Charge l5_shadow{L5::Shadow, size};
        L5::ReadScope l5_read{L5::ReadShadow, device_addr, size};
#endif
        std::span<const u8> bytes;
        if (device_memory.GetPointer<u8>(device_addr) != nullptr) {
            bytes = ImmediateBufferWithData(device_addr, size);
        } else {
            const std::span<u8> scratch = ImmediateBuffer(size);
            device_memory.ReadBlockUnsafe(device_addr, scratch.data(), size);
            bytes = scratch;
        }
        return runtime.ShadowUpload(bytes, device_addr);
    }
}

template <class P>
bool BufferCache<P>::MappedUploadMemory([[maybe_unused]] Buffer& buffer,
                                        [[maybe_unused]] u64 total_size_bytes,
                                        [[maybe_unused]] std::span<BufferCopy> copies) {
    if constexpr (USE_MEMORY_MAPS) {
        if (u8* const mapped = DirectWritePointer(buffer, copies)) {
            for (const BufferCopy& copy : copies) {
                // EDEN_NX2_COH_CENSUS: an upload no command shows (compared with the bytes it
                // replaces: equal ones move nothing)
                CohCensus::NoteMappedUpload(buffer.CpuAddr() + copy.dst_offset, copy.size,
                                            mapped + copy.dst_offset);
#ifdef NX2_COH_DIAG
                L5::ReadScope l5_read{L5::ReadDirect, buffer.CpuAddr() + copy.dst_offset, copy.size};
#endif
                device_memory.ReadBlockUnsafe(buffer.CpuAddr() + copy.dst_offset,
                                              mapped + copy.dst_offset, copy.size);
                if (CohCensus::on && CohDir::settle) {
                    CohDir::WitnessRead(buffer.CpuAddr() + copy.dst_offset, copy.size,
                                        mapped + copy.dst_offset);
                }
            }
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirect);
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirectBytes, total_size_bytes);
            return false;
        }
        auto upload_staging = runtime.UploadStagingBuffer(total_size_bytes);
        const std::span<u8> staging_pointer = upload_staging.mapped_span;
        for (BufferCopy& copy : copies) {
            u8* const src_pointer = staging_pointer.data() + copy.src_offset;
#ifdef NX2_COH_DIAG
            L5::ReadScope l5_read{L5::ReadStaged, buffer.CpuAddr() + copy.dst_offset, copy.size};
#endif
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            device_memory.ReadBlockUnsafe(device_addr, src_pointer, copy.size);
            if (CohCensus::on && CohDir::settle) {
                CohDir::WitnessRead(device_addr, copy.size, src_pointer);
            }
            // Apply the staging offset
            copy.src_offset += upload_staging.offset;
        }
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        // Perf mode: a pass end for this sync upload, with the shadow refusal over its range.
        Nx2Perf::UploadBreakNote note{.why = Nx2Perf::UploadBreakWhy::NoShadow};
        if (Nx2Perf::enabled && !copies.empty()) {
            note.addr = buffer.CpuAddr() + copies.front().dst_offset;
            for (const BufferCopy& copy : copies) {
                note.why = Nx2Perf::ShadowRefusalFor(buffer.CpuAddr() + copy.dst_offset, copy.size);
                if (note.why != Nx2Perf::UploadBreakWhy::NoShadow) {
                    break;
                }
            }
        }
        const Nx2Perf::UploadBreakScope break_note{note};
        const bool reordered = runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true,
                                                  Nx2Perf::BreakReason::Upload, can_reorder);
        if constexpr (!IS_OPENGL) {
            const u8 kind = reordered ? Buffer::PendingUpload
                                      : Buffer::PendingUpload | Buffer::PendingInMain;
            for (const BufferCopy& copy : copies) {
                buffer.MarkPendingTransfer(copy.dst_offset, copy.size, kind);
            }
            // EDEN_NX2_RP_KEEP_UPLOAD: the pass slot's copies have their own post-copy barrier
            // (no PostCopyBarrier, which would end the pass).
            if (runtime.TakeUploadInSlot()) {
                return false;
            }
        }
        return !reordered;
    }
    return true;
}

template <class P>
bool BufferCache<P>::InlineMemory(DAddr dest_address, size_t copy_size,
                                  std::span<const u8> inlined_buffer) {
    const bool is_dirty = IsRegionRegistered(dest_address, copy_size);
    if (!is_dirty) {
        if (Nx2Perf::enabled) Nx2Inline::Add(Nx2Inline::Stat::Unregistered);
        return false;
    }
    DAddr aligned_start = Common::AlignDown(dest_address, DEVICE_PAGESIZE);
    DAddr aligned_end = Common::AlignUp(dest_address + copy_size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        if (Nx2Perf::enabled) Nx2Inline::Add(Nx2Inline::Stat::CleanPage);
        return false;
    }
    if (Nx2Perf::enabled) {
        Nx2Inline::Add(Nx2Inline::Stat::GpuPage);
        if (IsRegionGpuModified(dest_address, copy_size)) {
            Nx2Inline::Add(Nx2Inline::Stat::GpuExact);
        }
        bool dims_only = true;
        gpu_modified_ranges.ForEachInRange(aligned_start, aligned_end - aligned_start,
                                           [&](DAddr start, DAddr end) {
            dims_only &= end - start <= 12 && Nx2Inline::IsDimsSlot(start);
        });
        if (dims_only) Nx2Inline::Add(Nx2Inline::Stat::DimsOnlyPage);
        Nx2Inline::counting = true;
    }

    InlineMemoryImplementation(dest_address, copy_size, inlined_buffer);
    if (Nx2Perf::enabled) Nx2Inline::counting = false;

    return true;
}

template <class P>
void BufferCache<P>::InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                                std::span<const u8> inlined_buffer, bool stored) {
    Nx2WatchLog("inline", dest_address, copy_size);
    // CachedWriteMemory's uploads keep their own site.
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::upload_site == Nx2Perf::UploadSite::CachedWrite
                                             ? Nx2Perf::UploadSite::CachedWrite
                                             : Nx2Perf::UploadSite::Inline};
    std::optional<PageCensus::InlineScope> census_inline;
    if (PageCensus::On()) [[unlikely]] {
        PageCensus::Unmark(PageCensus::Kind::Inline, dest_address, copy_size);
        census_inline.emplace();
    }
    if (stored) {
        ClearDownload(dest_address, copy_size);
        gpu_modified_ranges.Subtract(dest_address, copy_size);
    }

    BufferId buffer_id = FindBuffer(dest_address, static_cast<u32>(copy_size), false);
    auto& buffer = slot_buffers[buffer_id];
    SynchronizeBuffer(buffer, dest_address, static_cast<u32>(copy_size));

    Nx2Perf::Add(Nx2Perf::Counter::Uploads);
    Nx2Perf::Add(Nx2Perf::Counter::UploadBytes, copy_size);
    Nx2Perf::AddUploadSiteBytes(copy_size); // copycensus
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        const u32 dst_offset = buffer.Offset(dest_address);
        const std::array direct{BufferCopy{.src_offset = 0, .dst_offset = dst_offset, .size = copy_size}};
        if (u8* const mapped = DirectWritePointer(buffer, direct)) {
            CohCensus::NoteMappedUpload(dest_address, copy_size, mapped + dst_offset); // census
            std::memcpy(mapped + dst_offset, inlined_buffer.data(), copy_size);
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirect);
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirectBytes, copy_size);
            if (Nx2Perf::enabled && Nx2Inline::counting) Nx2Inline::Add(Nx2Inline::Stat::Direct);
            return;
        }
        if (Nx2Perf::enabled && Nx2Inline::counting) {
            // DirectWritePointer's reason, read back (it only drops uses found run).
            using Nx2Inline::Stat;
            Nx2Inline::Add(buffer.HostWriteMemory().empty()            ? Stat::RejNotMapped
                           : buffer.IsRangeBusy(dst_offset, copy_size) ? Stat::RejInUse
                                                                       : Stat::RejPending);
        }
        auto upload_staging = runtime.UploadStagingBuffer(copy_size);
        std::array copies{BufferCopy{
            .src_offset = upload_staging.offset,
            .dst_offset = dst_offset,
            .size = copy_size,
        }};
        u8* const src_pointer = upload_staging.mapped_span.data();
        std::memcpy(src_pointer, inlined_buffer.data(), copy_size);
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        const bool reordered = runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true,
                                                  Nx2Perf::BreakReason::Upload, can_reorder);
        if (Nx2Perf::enabled && Nx2Inline::counting) {
            Nx2Inline::Add(reordered ? Nx2Inline::Stat::Reorder : Nx2Inline::Stat::Inpass);
        }
        if constexpr (!IS_OPENGL) {
            buffer.MarkPendingTransfer(dst_offset, copy_size,
                                       reordered ? Buffer::PendingUpload
                                                 : Buffer::PendingUpload | Buffer::PendingInMain);
        }
    } else {
        buffer.ImmediateUpload(buffer.Offset(dest_address), inlined_buffer.first(copy_size));
    }
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer) {
    DownloadBufferMemory(buffer, buffer.CpuAddr(), buffer.SizeBytes());
}

template <class P>
void BufferCache<P>::DownloadBuffersMemory(std::span<const BufferId> buffer_ids) {
    Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::Buffer}; // back_wait_buffer_*
    struct Download {
        BufferId buffer_id;
        BufferCopy copy;
        CohDir::Ticket ticket{};
    };
    std::vector<Download> downloads;
    u64 total_size_bytes = 0;
    for (const BufferId buffer_id : buffer_ids) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsHostOnly()) {
            continue; // its bytes are no guest memory's
        }
        const DAddr buffer_addr = buffer.CpuAddr();
        memory_tracker.ForEachDownloadRangeAndClear(
            buffer_addr, buffer.SizeBytes(), [&](u64 device_addr_out, u64 range_size) {
                gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                   [&](DAddr start, DAddr end) {
                    downloads.push_back({buffer_id, BufferCopy{
                                                        .src_offset = start - buffer_addr,
                                                        .dst_offset = total_size_bytes,
                                                        .size = end - start,
                                                    }});
                    total_size_bytes += Common::AlignUp(end - start, 64);
                });
                if (PageCensus::On()) [[unlikely]] {
                    PageCensus::Unmark(PageCensus::Kind::Download, device_addr_out, range_size);
                }
                ClearDownload(device_addr_out, range_size);
                gpu_modified_ranges.Subtract(device_addr_out, range_size);
            });
    }
    if (total_size_bytes == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSync); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSyncBytes, total_size_bytes);
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcBufDlSyncNs, Nx2Perf::enabled};
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
    Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbBufferDownload};
    for (Download& download : downloads) {
        download.copy.dst_offset += download_staging.offset;
        Buffer& buffer = slot_buffers[download.buffer_id];
        const DAddr begin = buffer.CpuAddr() + download.copy.src_offset;
        download.ticket = CohDir::CaptureTicket(CohDir::Path::BufferSync, 0, begin,
                                                begin + download.copy.size);
        buffer.MarkUsage(download.copy.src_offset, download.copy.size);
        runtime.CopyBuffer(download_staging.buffer, buffer, std::span{&download.copy, 1}, true,
                           Nx2Perf::BreakReason::Readback);
    }
    if (!runtime.Finish()) [[unlikely]] {
        return;
    }
    Nx2Perf::Readback(Nx2Perf::readback_site, Nx2Perf::ReadbackWait::Flush);
    const u8* const mapped_memory = download_staging.mapped_span.data();
    for (const Download& download : downloads) {
        const DAddr device_addr = slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
        WriteBackDownload(
            device_addr, mapped_memory + (download.copy.dst_offset - download_staging.offset),
            download.copy.size, download.ticket);
    }
}

template <class P>
void BufferCache<P>::CollectDownloadRanges(DAddr buffer_addr, DAddr query_addr, u64 query_size,
                                           boost::container::small_vector<BufferCopy, 1>& copies,
                                           u64& total_size_bytes, u64& largest_copy) {
    memory_tracker.ForEachDownloadRangeAndClear(
        query_addr, query_size, [&](u64 device_addr_out, u64 range_size) {
            const auto add_download = [&](DAddr start, DAddr end) {
                const u64 new_offset = start - buffer_addr;
                const u64 new_size = end - start;
                copies.push_back(BufferCopy{
                    .src_offset = new_offset,
                    .dst_offset = total_size_bytes,
                    .size = new_size,
                });
                // Align up to avoid cache conflicts
                constexpr u64 align = 64ULL;
                constexpr u64 mask = ~(align - 1ULL);
                total_size_bytes += (new_size + align - 1) & mask;
                largest_copy = (std::max)(largest_copy, new_size);
            };

            gpu_modified_ranges.ForEachInRange(device_addr_out, range_size, add_download);
            if (PageCensus::On()) [[unlikely]] {
                PageCensus::Unmark(PageCensus::Kind::Download, device_addr_out, range_size);
            }
            ClearDownload(device_addr_out, range_size);
            gpu_modified_ranges.Subtract(device_addr_out, range_size);
        });
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer, DAddr device_addr, u64 size) {
    if (buffer.IsHostOnly()) {
        return; // its bytes are no guest memory's
    }
    Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::Buffer}; // back_wait_buffer_*
    boost::container::small_vector<BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    const auto collect = [&](DAddr query_addr, u64 query_size) {
        CollectDownloadRanges(buffer.CpuAddr(), query_addr, query_size, copies, total_size_bytes,
                              largest_copy);
    };
    // The tracker downloads whole 4 KiB pages: every GPU-written byte of the pages the range
    // touches. Those are the bytes whose producing work the readback waits for.
    const DAddr buffer_begin = buffer.CpuAddr();
    const DAddr buffer_end = buffer.CpuAddr() + buffer.SizeBytes();
    const auto [demand_begin, demand_end] =
        DownloadDemand(buffer_begin, buffer_end, device_addr, size);
    // EDEN_NX2_MARK_WATCH: who holds the watched pages, taken before the downloads clear it.
    std::string watch_owner;
    if constexpr (requires { runtime.ReadBufferMapped(buffer, u64{}, DAddr{}, u64{}); }) {
        if (Nx2ParamWatch::MarkWatchHits(demand_begin, demand_end - demand_begin)) [[unlikely]] {
            const Nx2ParamWatch::MarkWatchLast& last = Nx2ParamWatch::mark_watch_last;
            const u64 offset = demand_begin - buffer_begin;
            watch_owner = fmt::format(
                "query_pending={} last_mark=[{:#x}+{:#x})@{} stage={} cs={:016x} owner: {}",
                buffer.HasPendingTransfer(offset, demand_end - demand_begin,
                                          Buffer::PendingGpuData)
                    ? 1
                    : 0,
                last.begin, last.size, last.tick, last.stage, last.cs,
                DescribeGpuOwnership(demand_begin, demand_end - demand_begin));
        }
    }
    // This buffer's part of the request only: a request over several buffers reaches each of
    // them (DownloadMemory), and the offsets below are this buffer's
    collect(demand_begin, demand_end - demand_begin);
    if constexpr (requires { runtime.ReadBufferMapped(buffer, u64{}, DAddr{}, u64{}); }) {
        if (total_size_bytes != 0 && !buffer.HostReadbackMemory().empty()) {
            // Indirect command records share pages: download nearby GPU-dirty pages with this
            // one, but only those whose GPU work has finished, so the wait stays the demanded
            // range's own. The exact dirty ranges exclude bytes overwritten by the CPU.
            static const u64 window = [] {
                const char* value = std::getenv("EDEN_NX2_READBACK_PREFETCH_KIB");
                const u64 kib = value != nullptr ? std::strtoull(value, nullptr, 10) : 64;
                return kib >= 4 && kib <= 1024 && std::has_single_bit(kib) ? kib * 1024
                                                                          : u64{64 * 1024};
            }();
            const DAddr begin = (std::max)(buffer_begin, Common::AlignDown(device_addr, window));
            const DAddr end = (std::min)(buffer_end, Common::AlignUp(device_addr + size, window));
            runtime.RefreshGpuTick();
            for (DAddr page = begin; page < end; page += Core::DEVICE_PAGESIZE) {
                if (page >= demand_begin && page < demand_end) {
                    continue;
                }
                const u64 page_size = (std::min)(end - page, u64{Core::DEVICE_PAGESIZE});
                if (!memory_tracker.IsRegionGpuModified(page, page_size)) {
                    continue;
                }
                if (runtime.IsFree(ReadbackTick(buffer, page, page_size))) {
                    collect(page, page_size);
                    Nx2Perf::Add(Nx2Perf::Counter::RbPrefetchPages);
                } else {
                    Nx2Perf::Add(Nx2Perf::Counter::RbPrefetchSkipped);
                }
            }
        }
    }
    if (total_size_bytes == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSync); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSyncBytes, total_size_bytes);
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcBufDlSyncNs, Nx2Perf::enabled};

    // Freeze before the first wait; the staging offset can change, the order cannot.
    const CohDir::BufferTickets tickets{buffer.CpuAddr(), {copies.data(), copies.size()}};
    if constexpr (USE_MEMORY_MAPS) {
        if constexpr (requires { runtime.ReadBufferMapped(buffer, u64{}, DAddr{}, u64{}); }) {
            const u64 tick = ReadbackTick(buffer, demand_begin, demand_end - demand_begin);
            runtime.RefreshGpuTick();
            NoteReadbackRange(demand_begin, demand_end, !runtime.IsFree(tick));
            if (const auto mapped =
                    runtime.ReadBufferMapped(buffer, tick, device_addr, size, watch_owner);
                !mapped.empty()) {
                for (const BufferCopy& copy : copies) {
                    WriteBackDownload(buffer.CpuAddr() + copy.src_offset,
                                      mapped.data() + copy.src_offset, copy.size, tickets[copy]);
                }
                return;
            }
        }
        auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
        const u8* const mapped_memory = download_staging.mapped_span.data();
        const std::span<BufferCopy> copies_span(copies.data(), copies.data() + copies.size());
        for (BufferCopy& copy : copies) {
            // Modify copies to have the staging offset in mind
            copy.dst_offset += download_staging.offset;
            buffer.MarkUsage(copy.src_offset, copy.size);
        }
        Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbBufferDownload};
        runtime.CopyBuffer(download_staging.buffer, buffer, copies_span, true, Nx2Perf::BreakReason::Readback);
        if constexpr (!IS_OPENGL) {
            NoteReadbackRange(demand_begin, demand_end, true);
        }
        if (!runtime.Finish()) [[unlikely]] {
            return;
        }
        Nx2Perf::Readback(Nx2Perf::readback_site, Nx2Perf::ReadbackWait::Flush);
        for (const BufferCopy& copy : copies) {
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            // Undo the modified offset
            const u64 dst_offset = copy.dst_offset - download_staging.offset;
            const u8* copy_mapped_memory = mapped_memory + dst_offset;
            WriteBackDownload(copy_device_addr, copy_mapped_memory, copy.size, tickets[copy]);
        }
    } else {
        const std::span<u8> immediate_buffer = ImmediateBuffer(largest_copy);
        for (const BufferCopy& copy : copies) {
            buffer.ImmediateDownload(copy.src_offset, immediate_buffer.subspan(0, copy.size));
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            WriteBackDownload(copy_device_addr, immediate_buffer.data(), copy.size, tickets[copy]);
        }
    }
}

template <class P>
void BufferCache<P>::DeleteBuffer(BufferId buffer_id, bool do_not_mark) {
    if (inline_buffer_id == buffer_id) {
        inline_buffer_id = NULL_BUFFER_ID; // evicted: the next inline draw creates one
    }
    CohDir::ProdBufferDead(reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()));
    CohCensus::BufferDead(reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()));
    bool sparse_source = false;
    if constexpr (requires { runtime.OnBufferDeleted(slot_buffers[buffer_id]); }) {
        sparse_source = runtime.OnBufferDeleted(slot_buffers[buffer_id]);
    }
    const bool host_only = slot_buffers[buffer_id].IsHostOnly();
    if (!host_only) {
        read_trapped_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(),
                                     slot_buffers[buffer_id].SizeBytes());
        inval_trap_pages.Unmark(slot_buffers[buffer_id].CpuAddr(), slot_buffers[buffer_id].SizeBytes(),
                                [this](u64 page) {
                                    return read_trapped_ranges.Intersects(
                                        page, InvalSkip::PageFlags::PAGE_SIZE);
                                });
    }
    // Every channel keeps its own bindings, and a resolved uniform buffer id survives across its
    // draws (UpdateUniformBuffers resolves null ids only). A channel left out would bind whatever
    // buffer reuses the slot next, at the old address's offset. Each channel's own dirty flags
    // (the back mirror's, which this thread applies) re-resolve index and vertex buffers; the
    // others are resolved again by the update pass (has_deleted_buffers). Returns the bindings
    // cleared.
    const auto scrub = [&](BufferCacheChannelInfo& channel) {
        u64 cleared = 0;
        const auto scalar_replace = [&](Binding& binding) {
            if (binding.buffer_id == buffer_id) {
                binding.buffer_id = BufferId{};
                ++cleared;
            }
        };
        const auto replace = [&](auto& bindings) {
            std::ranges::for_each(bindings, scalar_replace);
        };
        auto& flags = channel.maxwell3d.dirty.flags;
        if (channel.index_buffer.buffer_id == buffer_id) {
            channel.index_buffer.buffer_id = BufferId{};
            flags[Dirty::IndexBuffer] = true;
            ++cleared;
        }
        for (u32 index = 0; index < channel.vertex_buffers.size(); index++) {
            auto& binding = channel.vertex_buffers[index];
            if (binding.buffer_id != buffer_id) {
                continue;
            }
            binding.buffer_id = BufferId{};
            // The host vertex slots are the bound channel's; a channel switch dirties them all.
            if (&channel == channel_state) {
                UpdateVertexBufferSlot(index, binding);
            }
            flags[Dirty::VertexBuffers] = true;
            flags[Dirty::VertexBuffer0 + index] = true;
            ++cleared;
        }
        std::ranges::for_each(channel.uniform_buffers, replace);
        std::ranges::for_each(channel.storage_buffers, replace);
        std::ranges::for_each(channel.texture_buffers, replace);
        replace(channel.transform_feedback_buffers);
        scalar_replace(channel.count_buffer_binding);
        scalar_replace(channel.indirect_buffer_binding);
        replace(channel.compute_uniform_buffers);
        replace(channel.compute_storage_buffers);
        replace(channel.compute_texture_buffers);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel.dirty_uniform_buffers.fill(~u32{0});
            channel.uniform_buffer_binding_sizes.fill({});
        }
        channel.has_deleted_buffers = true;
        return cleared;
    };
    scrub(*channel_state);
    u64 cleared_other = 0;
    for (const size_t channel_id : active_channel_ids) {
        if (&channel_storage[channel_id] != channel_state) {
            cleared_other += scrub(channel_storage[channel_id]);
        }
    }
    if (cleared_other != 0) {
        Nx2Perf::Add(Nx2Perf::Counter::BufferScrubOther, cleared_other);
    }

    // Mark the whole buffer as CPU written to stop tracking CPU writes
    if (!do_not_mark && !host_only) {
        Buffer& buffer = slot_buffers[buffer_id];
        // EDEN_NX2_COH_R1: its pages are untracked now: their record bytes go (as for a CPU
        // write; stores there are no longer seen)
        R1CpuCut(buffer.CpuAddr(), buffer.SizeBytes());
        memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddr(), buffer.SizeBytes());
    }

    Unregister(buffer_id);

    if constexpr (requires { runtime.RetireSparseSource(std::move(slot_buffers[buffer_id])); }) {
        if (sparse_source) {
            // Its memory is bound by a sparse alias: kept until the GPU passed the current tick.
            runtime.RetireSparseSource(std::move(slot_buffers[buffer_id]));
            slot_buffers.erase(buffer_id);
            return;
        }
    }
#ifdef YUZU_LEGACY
    if (!do_not_mark || !immediately_free)
#endif
        delayed_destruction_ring.Push(std::move(slot_buffers[buffer_id]));

    slot_buffers.erase(buffer_id);
}

template <class P>
std::optional<u32> BufferCache<P>::ComputeUniformWord(u32 index, u32 offset) {
    if (index >= NUM_COMPUTE_UNIFORM_BUFFERS || offset % sizeof(u32) != 0 ||
        ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0) {
        return std::nullopt;
    }
    const ComputeUniformView& view = compute_uniform_views[index];
    if (offset >= view.size || view.size - offset < sizeof(u32)) {
        return std::nullopt;
    }
    if (view.bytes == nullptr) {
        return std::nullopt;
    }
    if (view.cached) {
        // The synchronized cached buffer holds guest memory's bytes except the GPU-written ones
        // (gpu_modified_ranges: not downloaded yet) and queued GPU data such as query values.
        const DAddr addr = view.device_addr + offset;
        if (view.buffer_id == NULL_BUFFER_ID || IsRegionGpuModified(addr, sizeof(u32)) ||
            R1OwesInline(addr, sizeof(u32))) {
            return std::nullopt;
        }
        if constexpr (!IS_OPENGL) {
            Buffer& buffer = slot_buffers[view.buffer_id];
            if (buffer.HasPendingTransfer(buffer.Offset(addr), sizeof(u32),
                                          Buffer::PendingGpuData)) {
                return std::nullopt;
            }
        }
    }
    u32 value;
    std::memcpy(&value, view.bytes + offset, sizeof(value));
    return value;
}

template <class P>
std::optional<u32> BufferCache<P>::CurrentUniformWord(u32 stage, u32 index, u32 offset) {
    if (offset % sizeof(u32) != 0) {
        return std::nullopt;
    }
    const bool compute = stage == StorageBindingSite::Compute;
    if (compute ? index >= NUM_COMPUTE_UNIFORM_BUFFERS ||
                      ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0
                : stage >= NUM_STAGES || index >= NUM_GRAPHICS_UNIFORM_BUFFERS ||
                      ((channel_state->enabled_uniform_buffer_masks[stage] >> index) & 1) == 0) {
        return std::nullopt;
    }
    // UpdateComputeUniformBuffers / UpdateUniformBuffers (stage by stage, before its storage
    // buffers) resolved them for this dispatch or draw.
    const Binding& binding = compute ? channel_state->compute_uniform_buffers[index]
                                     : channel_state->uniform_buffers[stage][index];
    if (binding.device_addr == 0 || offset >= binding.size || binding.size - offset < sizeof(u32)) {
        return std::nullopt;
    }
    // As ComputeUniformWord: guest memory, unless the GPU wrote the word (not downloaded yet, or
    // a direct write still pending) or the cache buffer holds queued GPU data there.
    const DAddr addr = binding.device_addr + offset;
    if (IsRegionGpuModified(addr, sizeof(u32)) || R1OwesInline(addr, sizeof(u32))) {
        return std::nullopt;
    }
    if constexpr (!IS_OPENGL) {
        if (Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, sizeof(u32))) {
            return std::nullopt;
        }
        // The cache buffers over the word now (the binding's buffer_id may be a stale one).
        bool gpu_pending = false;
        ForEachBufferInRange(addr, sizeof(u32), [&](BufferId, Buffer& buffer) {
            gpu_pending |= buffer.CpuAddr() <= addr &&
                           addr + sizeof(u32) <= buffer.CpuAddr() + buffer.SizeBytes() &&
                           buffer.HasPendingTransfer(buffer.Offset(addr), sizeof(u32),
                                                     Buffer::PendingGpuData);
        });
        if (gpu_pending) {
            return std::nullopt;
        }
    }
    const u8* const bytes = device_memory.GetPointer<u8>(addr);
    if (bytes == nullptr) {
        return std::nullopt;
    }
    u32 value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

template <class P>
std::optional<u32> BufferCache<P>::ReachUniformWord(u32 stage, u32 index, u32 offset) {
    if constexpr (IS_OPENGL) {
        return CurrentUniformWord(stage, index, offset);
    } else {
        const bool compute = stage == StorageBindingSite::Compute;
        if (offset % sizeof(u32) != 0 ||
            (compute ? index >= NUM_COMPUTE_UNIFORM_BUFFERS ||
                           ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0
                     : stage >= NUM_STAGES || index >= NUM_GRAPHICS_UNIFORM_BUFFERS ||
                           ((channel_state->enabled_uniform_buffer_masks[stage] >> index) & 1) ==
                               0)) {
            return std::nullopt;
        }
        const Binding& binding = compute ? channel_state->compute_uniform_buffers[index]
                                         : channel_state->uniform_buffers[stage][index];
        if (binding.device_addr == 0 || offset >= binding.size ||
            binding.size - offset < sizeof(u32)) {
            return std::nullopt;
        }
        // CurrentUniformWord's checks over the whole buffer, once a pass: clean, every word is
        // guest memory's. Invariant: nothing in an update pass adds GPU-modified marks, pending
        // direct writes or PendingGpuData (they come when work is bound, after it); waits and
        // downloads in it only remove them.
        UniformClean& state = uniform_clean[stage][index];
        if (state.pass != update_pass || state.addr != binding.device_addr ||
            state.size != binding.size) {
            const DAddr addr = binding.device_addr;
            const u32 size = binding.size;
            bool clean = !IsRegionGpuModified(addr, size) && !R1OwesInline(addr, size) &&
                         !(Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, size));
            if (clean) {
                ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
                    const DAddr begin = (std::max)(addr, buffer.CpuAddr());
                    const DAddr end = (std::min)(addr + size, buffer.CpuAddr() + buffer.SizeBytes());
                    clean = clean && (begin >= end ||
                                      !buffer.HasPendingTransfer(buffer.Offset(begin), end - begin,
                                                        Buffer::PendingGpuData));
                });
            }
            state = {.addr = addr, .size = size, .pass = update_pass, .clean = clean};
        }
        if (!state.clean) {
            return CurrentUniformWord(stage, index, offset);
        }
        const u8* const bytes = device_memory.GetPointer<u8>(binding.device_addr + offset);
        if (bytes == nullptr) {
            return std::nullopt;
        }
        u32 value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
}

template <class P>
u32 BufferCache<P>::ComputeWrittenSize(u32 index, const Binding& binding, bool current,
                                       bool* shader_bound) {
    // `current`: before BindHostComputeBuffers (the views are still the previous dispatch's).
    const auto uniform_word = [&](u32 cbuf, u32 offset) {
        return current ? CurrentUniformWord(StorageBindingSite::Compute, cbuf, offset)
                       : ComputeUniformWord(cbuf, offset);
    };
    coh_bound_proven = false; // EDEN_NX2_COH: until the bound below evaluates
    const u32 size = binding.size;
    const u32 known = binding.written_size != 0 ? binding.written_size : size;
    const ComputeWriteBound& bound = compute_write_bounds[index];
    if (bound.program == nullptr || bound.pointer == 0) {
        if (shader_bound != nullptr) {
            *shader_bound = known < size;
        }
        return known;
    }
    // The program's offsets start at the shader's own copy of the pointer, the dispatch's uniform
    // word the binding was read from. A program without a Base leaf would not check that: require
    // it here for every program, else the whole binding (also a pointer loaded through another).
    if (const std::optional<u32> word = uniform_word(bound.cbuf_index, bound.cbuf_offset);
        !word || *word != static_cast<u32>(bound.pointer)) {
        Nx2Diag::Note(Nx2Diag::Counter::WriteBoundUnknown, [&] {
            return fmt::format("compute shader {:016x} binding {}: pointer {:#x} but c{}[{:#x}] "
                               "{}",
                               Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                               bound.pointer, bound.cbuf_index, bound.cbuf_offset,
                               word ? fmt::format("{:#x}", *word) : std::string{"unknown"});
        });
        return size;
    }
    // The shader's offsets start at the binding's aligned base, which StorageBufferBinding took
    // from the same pointer.
    const auto& launch_desc = kepler_compute->launch_description;
    const bool indirect = kepler_compute->GetIndirectComputeAddress().has_value();
    const auto grid = [&](u32 axis) -> std::optional<u32> {
        if (indirect) {
            return std::nullopt;
        }
        return axis == 0   ? static_cast<u32>(launch_desc.grid_dim_x)
               : axis == 1 ? static_cast<u32>(launch_desc.grid_dim_y)
                           : static_cast<u32>(launch_desc.grid_dim_z);
    };
    const std::optional<u64> reach = Shader::EvaluateWriteBound(
        *bound.program, static_cast<u32>(bound.pointer), static_cast<u32>(binding.gpu_addr),
        [&](u32 cbuf, u32 offset) { return uniform_word(cbuf, offset); }, grid);
    if (!reach) {
        Nx2Diag::Note(Nx2Diag::Counter::WriteBoundUnknown, [&] {
            std::string words;
            (void)Shader::EvaluateWriteBound(
                *bound.program, static_cast<u32>(bound.pointer),
                static_cast<u32>(binding.gpu_addr),
                [&](u32 cbuf, u32 offset) {
                    const std::optional<u32> word = uniform_word(cbuf, offset);
                    words += word ? fmt::format(" c{}[{:#x}]={:#x}", cbuf, offset, *word)
                                  : fmt::format(" c{}[{:#x}]=?", cbuf, offset);
                    return word;
                },
                grid);
            return fmt::format("compute shader {:016x} binding {}: pointer {:#x}, size {:#x}, "
                               "grid {}x{}x{}{},{}",
                               Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                               bound.pointer, size, launch_desc.grid_dim_x.Value(),
                               launch_desc.grid_dim_y.Value(), launch_desc.grid_dim_z.Value(),
                               indirect ? " (indirect)" : "", words);
        });
        return size;
    }
    // EDEN_NX2_COH: the bound was evaluated; the result is a proven reach also when it is not
    // shorter than the binding (`shader_bound` only says "shortened")
    coh_bound_proven = true;
    if (shader_bound != nullptr) {
        *shader_bound = *reach < size;
    }
    return *reach < size ? static_cast<u32>(*reach) : size;
}

template <class P>
template <typename Descriptor>
Binding BufferCache<P>::StorageBufferBinding(Descriptor descriptor, u32 cbuf_index,
                                             bool is_written, bool native_pointer,
                                             StorageBindingSite site, GPUVAddr* pointer,
                                             DeferredPointer* deferred,
                                             u64* size_word,
                                             SsboDecodeMemo* decode_memo) const {
    // The root specialization has no guest descriptor slot, including on diagnostic paths.
    constexpr bool root = std::is_same_v<Descriptor, RootDescriptor>;
    GPUVAddr ssbo_addr{};
    if constexpr (!root) {
        ssbo_addr = descriptor;
    }
    const auto word = [&](bool size) -> u64 {
        if constexpr (root) {
            return size ? descriptor.size : descriptor.address;
        } else {
            return gpu_memory->Read<u64>(ssbo_addr + (size ? 8 : 0));
        }
    };
    // The pointer and size words (counted apart when they wait for direct GPU writes: a pointer
    // read before the GPU wrote it binds the old buffer while the shader follows the new one,
    // OoT's vegetation flashed white with the camera moving). A shader whose offsets count from
    // a host base doesn't need them current: they are read as they are (site 3) and the binding
    // goes direct over a window around them (Binding::deferred).
    const bool defer = !root && site.defer && deferred != nullptr;
    Common::Nx2Direct::ReaderSiteScope reader_site{static_cast<u8>(defer ? 3 : 2)};
    Common::Nx2Direct::t_read_deferred = false;
    // EDEN_NX2_SSBO_BIND_MEMO: the generation is sampled before the reads and the decode (a
    // mapping change during them leaves a decode that is not reused). Not with the debug watches
    // below, which run per bind.
    const bool memo_usable = decode_memo != nullptr &&
                             !Core::g_nx2_cs_readback_on.load(std::memory_order_relaxed) &&
                             !Nx2Watch::Enabled() &&
                             !Core::g_nx2_trace_draw.load(std::memory_order_relaxed);
    const bool memo_verify = Nx2Perf::ssbo_bind_memo_verify;
    const u64 memo_generation = memo_usable ? gpu_memory->MappingGeneration() : 0;
    const GPUVAddr gpu_addr = word(false);
    if (pointer) {
        *pointer = gpu_addr;
    }
    if (size_word) {
        *size_word = 0; // EDEN_NX2_DRAWPREP_STATS (NoteSsboBind)
    }
    if (defer) {
        // How to make the binding again; if it comes out deferred, also what it was made from
        // (a deferred read that ends in no binding leaves t_read_deferred set: remade too).
        StorageBindingSite remake = site;
        remake.defer = false;
        *deferred = DeferredPointer{
            .ssbo_addr = ssbo_addr,
            .pointer = gpu_addr,
            .cbuf_index = cbuf_index,
            .is_written = is_written,
            .native = native_pointer,
            .site = remake,
        };
    }
    // Nx2Diag details: which binding of which shader, and what it got.
    const auto where = [&](GPUVAddr addr, u64 bytes) {
        return fmt::format("{} shader {:016x} binding {} (cbuf {} pointer at {:#x}): addr {:#x} "
                           "size {:#x}{}",
                           site.stage == StorageBindingSite::Compute
                               ? std::string{"compute"}
                               : fmt::format("stage {}", site.stage),
                           site.shader_hash,
                           site.index, cbuf_index, ssbo_addr, addr, bytes,
                           is_written ? " written" : "");
    };
    const auto note_null = [&](GPUVAddr addr, u64 bytes) {
        if (site.stage == StorageBindingSite::AliasCheck) {
            return;
        }
        // A read-only slot left at 0 is usually an optional buffer the draw does not use.
        Nx2Diag::Note(addr == 0 && !is_written ? Nx2Diag::Counter::NullSsboZero
                      : site.stage == StorageBindingSite::Compute
                          ? Nx2Diag::Counter::NullSsboCompute
                          : Nx2Diag::Counter::NullSsboGraphics,
                      [&] { return where(addr, bytes); });
        if (is_written) {
            Nx2Diag::Note(Nx2Diag::Counter::NullSsboWritten, [&] { return where(addr, bytes); });
        }
        if (Nx2SGateLog::On()) [[unlikely]] {
            Nx2SGateLog::Note(Nx2SGateLog::Null, site.shader_hash, site.stage, site.index, addr,
                              bytes, is_written);
        }
    };

    if (gpu_addr == 0) {
        note_null(0, 0);
        return NULL_BINDING;
    }

    // The shader's constant offsets reach past the logical size `logical` (bound `bound` bytes
    // from `aligned`): reported once per pipeline binding (see below).
    const auto report_small = [&](u32 logical, u32 bound, GPUVAddr aligned) {
        if (site.static_size <= logical) [[likely]] {
            return;
        }
        const u64 bit = u64{1} << site.index;
        if (site.small_reported &&
            (site.small_reported->load(std::memory_order_relaxed) & bit) == 0 &&
            (site.small_reported->fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
            const bool out_of_bounds = u64{gpu_addr - aligned} + site.static_size > bound;
            Nx2Diag::Note(out_of_bounds ? Nx2Diag::Counter::SmallSsbo
                                        : Nx2Diag::Counter::StaleSsbo,
                          [&] {
                return where(gpu_addr, logical) +
                       fmt::format(", bound {:#x} from {:#x}, shader reaches {:#x}: {}", bound,
                                   aligned, site.static_size,
                                   out_of_bounds ? "accesses past the bound range may read 0 "
                                                   "(out of bounds)"
                                                 : "accesses past the synchronized range may "
                                                   "read stale data");
            });
        }
    };
    // EDEN_NX2_SSBO_BIND_MEMO: the size word is read before the decode (as the decode would, after
    // the pointer word); the same words and site fields under the same mapping decode the same
    // binding. Its Nx2Diag notes (SsboDecodeDiag) and the small binding report are made again.
    enum SsboDecodeDiag : u8 {
        DiagClamp64M = 1,
        DiagClamp8M = 2,
        DiagLayoutOver4G = 4,
        DiagClampContinuous = 8,
        DiagTableOver64M = 16, ///< A read-only table pointer's mapping run past 64 MiB
    };
    u8 memo_diag = 0;
    std::optional<u64> memo_size_word;
    std::optional<Binding> memo_expected; // verify: the binding the memo would have given
    if (memo_usable) {
        if (!native_pointer || site.sized) {
            memo_size_word = word(true);
        }
        // The reads may have waited for GPU writes, while the GPU front mapped (a map next to
        // free space need not drain the back: a longer layout run): reused only if the mapping
        // is still the one before the reads, the generation a miss stores.
        const SsboDecodeMemo& memo = *decode_memo;
        if (memo.gpu_generation == memo_generation && memo.gpu_id == gpu_memory->GetID() &&
            memo.pointer == gpu_addr && memo.size_word == memo_size_word.value_or(0) &&
            memo.native == native_pointer && memo.is_written == is_written &&
            memo.access_size == site.access_size && memo.written_size == site.written_size &&
            memo.read_class == site.read_class && memo.table_pointer == site.table_pointer &&
            memo.sized == site.sized && !Common::Nx2Direct::t_read_deferred &&
            gpu_memory->MappingGeneration() == memo_generation) {
            // Verify too (then compared).
            ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoDecodeHits)];
            if (memo_verify) {
                memo_expected = memo.binding;
            } else {
                if (size_word) {
                    *size_word = memo_size_word.value_or(0);
                }
                const auto again = [&](u8 bit, Nx2Diag::Counter counter) {
                    if ((memo.diag & bit) != 0) [[unlikely]] {
                        Nx2Diag::Note(counter, [&] {
                            return where(gpu_addr, memo.binding.size) + " (reused decode)";
                        });
                    }
                };
                again(DiagClamp64M, Nx2Diag::Counter::Clamp64M);
                again(DiagClamp8M, Nx2Diag::Counter::Clamp8M);
                again(DiagLayoutOver4G, Nx2Diag::Counter::LayoutOver4G);
                again(DiagClampContinuous, Nx2Diag::Counter::ClampContinuous);
                if ((memo.diag & DiagTableOver64M) != 0 && Nx2Perf::DrawPrepStats()) [[unlikely]] {
                    Nx2Perf::Add(site.stage == StorageBindingSite::Compute
                                     ? Nx2Perf::Counter::TablePtrOver64MCs
                                     : Nx2Perf::Counter::TablePtrOver64MGfx);
                }
                report_small(memo.logical_size, memo.report_size, memo.binding.gpu_addr);
                return memo.binding;
            }
        }
    }
    // EDEN_NX2_SSBO_BIND_MEMO: the decode's result, kept for the next bind of the slot (verify:
    // compared with the memo's first). `logical` and `reported`: the small binding report's.
    const auto memo_finish = [&](const Binding& result, u32 logical, u32 reported) {
        if (!memo_usable) {
            return;
        }
        if (memo_expected && !SameStorageBinding(*memo_expected, result)) [[unlikely]] {
            NoteSsboBindMemoMismatch("decode", site.stage, site.index, *memo_expected, result,
                                     false, false);
        }
        if (result.device_addr == 0 || result.deferred) {
            decode_memo->gpu_generation = 0;
            return;
        }
        *decode_memo = SsboDecodeMemo{
            .gpu_generation = memo_generation,
            .gpu_id = gpu_memory->GetID(),
            .pointer = gpu_addr,
            .size_word = memo_size_word.value_or(0),
            .access_size = site.access_size,
            .written_size = site.written_size,
            .logical_size = logical,
            .report_size = reported,
            .read_class = site.read_class,
            .diag = memo_diag,
            .native = native_pointer,
            .is_written = is_written,
            .table_pointer = site.table_pointer,
            .sized = site.sized,
            .binding = result,
        };
    };

    SizeSource size_source = SizeSource::Exact;
    u32 size = [&]() {
        // Clamp before narrowing: a mapping run of 4 GiB or more must not wrap to a small size.
        const u64 memory_layout_size = gpu_memory->GetMemoryLayoutSize(gpu_addr);
        // The caps below, as min() but counted (Nx2Diag) when one applies.
        const auto cap = [&](u64 limit, Nx2Diag::Counter counter) {
            if (memory_layout_size <= limit) [[likely]] {
                return static_cast<u32>(memory_layout_size);
            }
            if (site.stage != StorageBindingSite::AliasCheck) {
                memo_diag |= counter == Nx2Diag::Counter::Clamp64M ? DiagClamp64M : DiagClamp8M;
                Nx2Diag::Note(counter, [&] {
                    return where(gpu_addr, limit) +
                           fmt::format(", mapping run {:#x}", memory_layout_size);
                });
                if (memory_layout_size >= (u64{1} << 32)) {
                    memo_diag |= DiagLayoutOver4G;
                    Nx2Diag::Note(Nx2Diag::Counter::LayoutOver4G, [&] {
                        return where(gpu_addr, limit) +
                               fmt::format(", mapping run {:#x}", memory_layout_size);
                    });
                }
            }
            return static_cast<u32>(limit);
        };
        // A native (Switch 2) compute program's pointer is bare: the word after it is another
        // parameter (a dimension, stride or texture handle), not an NVN buffer size. Its buffers
        // can be whole images: OoT's title network reads and writes 1920x1080 RGBA16F activations
        // (16.6 MB), whose rows past 8 MiB read as zero (black). 64 MiB holds a 4K RGBA16F one.
        if (native_pointer) {
            size_source = SizeSource::Guess64M;
            if (site.sized) {
                // A declared size only extends the binding: a smaller one keeps the bare range
                // (the shader's reach still shortens it below).
                const u64 declared =
                    memo_size_word ? *memo_size_word : word(true);
                if (size_word) {
                    *size_word = declared;
                }
                if (NvnDeclaredSizeExtends(declared, 64_MiB, memory_layout_size)) {
                    size_source = SizeSource::Exact;
                    // As a table pointer's reach: 1 GiB at most, within the device's storage
                    // buffer range less the alignment slack.
                    u64 limit = 1024_MiB;
                    if constexpr (requires { runtime.GetMaxStorageBufferRange(); }) {
                        const u64 range = runtime.GetMaxStorageBufferRange();
                        limit = (std::min)(limit, range - (std::min)(range, u64{64_KiB}));
                    }
                    return static_cast<u32>((std::min)(declared, limit));
                }
            }
            if (site.table_pointer && !is_written) {
                const bool compute = site.stage == StorageBindingSite::Compute;
                if (memory_layout_size > 64_MiB && site.stage != StorageBindingSite::AliasCheck) {
                    memo_diag |= DiagTableOver64M;
                    if (Nx2Perf::DrawPrepStats()) [[unlikely]] {
                        Nx2Perf::Add(compute ? Nx2Perf::Counter::TablePtrOver64MCs
                                             : Nx2Perf::Counter::TablePtrOver64MGfx);
                        Nx2Perf::StoreMax(Nx2Perf::Counter::TablePtrRunMaxMib,
                                          memory_layout_size >> 20);
                    }
                }
                u64 reach = Nx2TablePtr::reach[compute ? 0 : 1];
                if constexpr (requires { runtime.GetMaxStorageBufferRange(); }) {
                    // Past 64 MiB: within the device's range, less the alignment slack.
                    if (reach > 64_MiB) {
                        const u64 range = runtime.GetMaxStorageBufferRange();
                        reach = (std::min)(reach, range - (std::min)(range, u64{64_KiB}));
                    }
                }
                return cap(reach, Nx2Diag::Counter::Clamp64M);
            }
            return cap(64_MiB, Nx2Diag::Counter::Clamp64M);
        }
        const u64 next_qword = memo_size_word ? *memo_size_word : word(true);
        if (size_word) {
            *size_word = next_qword;
        }
        const u32 packed_size = static_cast<u32>(next_qword);
        const bool next_qword_is_size = static_cast<u32>(next_qword >> 32) == 0 &&
                                        packed_size != 0 &&
                                        packed_size <= memory_layout_size;
        if (next_qword_is_size) {
            return packed_size;
        }
        size_source = SizeSource::Guess8M;
        return cap(8_MiB, Nx2Diag::Counter::Clamp8M);
    }();
    // Alignment only applies to the offset of the buffer
    const u32 alignment = runtime.GetStorageBufferAlignment();
    // The shader reaches no byte past this from the pointer (see the binding size below): the
    // mapping and device range need to hold only that much.
    if (site.access_size != 0 && u64{site.access_size} + alignment - 1 < size) {
        size = site.access_size + alignment - 1;
        size_source = SizeSource::Shader;
    }
    if (native_pointer && size != 0) {
        // Stop where the mapping or its device range does: the binding is one device range.
        const u32 contiguous = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr, size));
        if (contiguous < size && site.stage != StorageBindingSite::AliasCheck) [[unlikely]] {
            memo_diag |= DiagClampContinuous;
            Nx2Diag::Note(Nx2Diag::Counter::ClampContinuous, [&] {
                return where(gpu_addr, contiguous) + fmt::format(", wanted {:#x}", size);
            });
        }
        size = contiguous;
    }

    if (Core::g_nx2_cs_readback_on.load(std::memory_order_relaxed)) {
        const u32 n = Core::g_nx2_cs_rb_count.load(std::memory_order_relaxed);
        if (n < Core::g_nx2_cs_rb_va.size()) {
            Core::g_nx2_cs_rb_va[n].store(gpu_addr);
            Core::g_nx2_cs_rb_size[n].store(size);
            Core::g_nx2_cs_rb_written[n].store(is_written ? 1 : 0);
            Core::g_nx2_cs_rb_count.store(n + 1);
        }
    }
    if (Nx2Watch::Enabled() && !Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        for (size_t i = 0; i < Core::g_nx2_watch_va.size(); ++i) {
            const u64 va = Core::g_nx2_watch_va[i].load(std::memory_order_relaxed);
            const u64 vs = Core::g_nx2_watch_va_size[i].load(std::memory_order_relaxed);
            if (va != 0 && gpu_addr < va + vs && va < gpu_addr + size) {
                LOG_INFO(HW_GPU, "DT p={} ARGSWATCH{} ssbo addr={:#x} size={:#x} argsoff={:#x} w={} cs={:016x}",
                         Core::g_nx2_present_count.load(), i, gpu_addr, size, va - gpu_addr, is_written,
                         Core::g_nx2_current_cs_hash.load());
            }
        }
    }
    if (Nx2Watch::Enabled()) {
        if (const auto d = gpu_memory->GpuToCpuAddress(gpu_addr)) {
            if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
                Nx2Watch::Add(gpu_addr, size, *d);
            } else if (const int i = Nx2Watch::FindDa(*d, size); i >= 0) {
                LOG_INFO(HW_GPU, "DT p={} WATCH{} ssbo addr={:#x} off={:#x} size={:#x} w={} cs={:016x}",
                         Core::g_nx2_present_count.load(), i, gpu_addr,
                         *d - Nx2Watch::Ranges()[i].daddr, size, is_written,
                         Core::g_nx2_current_cs_hash.load());
            }
        }
    }
    if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        const auto desc_daddr = root ? std::nullopt : gpu_memory->GpuToCpuAddress(ssbo_addr);
        const auto data_daddr = gpu_memory->GpuToCpuAddress(gpu_addr);
        const bool desc_gpu = desc_daddr && const_cast<BufferCache<P>*>(this)->IsRegionGpuModified(*desc_daddr, 16);
        const bool data_gpu = data_daddr && const_cast<BufferCache<P>*>(this)->IsRegionGpuModified(*data_daddr, size);
        LOG_INFO(HW_GPU, "DT p={} SSBO cbuf={} desc={:#x} gpu_desc={} addr={:#x} size={:#x} gpu_data={} w={}",
                 Core::g_nx2_present_count.load(), cbuf_index, ssbo_addr, desc_gpu, gpu_addr, size,
                 data_gpu, is_written);
    }
    const GPUVAddr aligned_gpu_addr = Common::AlignDown(gpu_addr, alignment);
    const u32 aligned_size = static_cast<u32>(gpu_addr - aligned_gpu_addr) + size;

    const std::optional<DAddr> aligned_device_addr = gpu_memory->GpuToCpuAddress(aligned_gpu_addr);
    if (!aligned_device_addr || size == 0) {
        LOG_DEBUG(HW_GPU, "Failed to find storage buffer for cbuf index {}", cbuf_index);
        note_null(gpu_addr, size);
        memo_finish(NULL_BINDING, 0, 0);
        return NULL_BINDING;
    }
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    ASSERT_MSG(device_addr, "Unaligned storage buffer address not found for cbuf index {}",
               cbuf_index);
    // The end address used for size calculation does not need to be aligned
    const DAddr cpu_end = Common::AlignUp(*device_addr + size, Core::DEVICE_PAGESIZE);

    u32 binding_size = static_cast<u32>(cpu_end - *aligned_device_addr);
    if (is_written) {
        binding_size = aligned_size;
    }
    // The shader's constant offsets reach past the logical size: the buffer cache keeps only that
    // range in sync (Ocarina's white flicker read stale bytes there inside a page-rounded binding).
    // Past the bound size as well (offsets start at the aligned base), the accesses are out of
    // bounds: they read 0 or are dropped. Reported once per pipeline binding, the worse one.
    report_small(size, binding_size, aligned_gpu_addr);
    const u32 report_size = binding_size;
    // Every access at a constant offset (site.access_size past the pointer): the shader reaches no
    // byte past it, so bind and keep in sync only that much. A native binding runs to the end of
    // its mapping (up to 64 MiB), and each bind marks, scans and syncs all of it.
    // The shader's offsets are its own pointer word Q plus a constant, less Q aligned down: from
    // the binding's aligned base, at most alignment - 1 + access_size, whatever Q is. Q is the
    // uniform buffer's word as the draw sees it, which can differ from the guest memory word this
    // binding was read from (a cached uniform buffer holding a GPU write), so the reach does not
    // use this pointer's own misalignment.
    if (site.access_size != 0) {
        const u64 reach = Common::AlignUp(u64{alignment} - 1 + site.access_size, u64{16});
        if (reach < binding_size) {
            binding_size = static_cast<u32>(reach);
            size_source = SizeSource::Shader;
        }
    }
    // Every write at a constant offset (site.written_size past the pointer): only that much can be
    // GPU-written. A native binding runs to the end of its mapping, and marking all of it puts
    // whatever else lives there (MKW: a pushbuffer's macro parameters, read back with a whole-GPU
    // wait every frame) under GPU ownership.
    // As for access_size, the shader's offsets come from its own pointer word: from the aligned
    // base its writes end by alignment - 1 + written_size, whatever that word is.
    u32 written_size = 0;
    if (is_written && site.written_size != 0) {
        const u64 reach = u64{alignment} - 1 + site.written_size;
        written_size = reach < binding_size ? static_cast<u32>(reach) : 0;
    }
    Binding binding{
        .device_addr = *aligned_device_addr,
        .gpu_addr = aligned_gpu_addr,
        .size = binding_size,
        .buffer_id = BufferId{},
        .written_size = written_size,
        .native = native_pointer && site.access_size == 0,
        .read_class = site.read_class,
        .size_source = static_cast<u8>(size_source),
    };
    if (defer && Common::Nx2Direct::t_read_deferred) [[unlikely]] {
        if (const std::optional<DAddr> slot = gpu_memory->GpuToCpuAddress(ssbo_addr)) {
            deferred->slot = *slot;
            deferred->next_word = word(true);
            Common::Nx2Direct::t_read_deferred = false;
            binding.deferred = true;
        }
    }
    memo_finish(binding, size, report_size);
    return binding;
}

template <class P>
TextureBufferBinding BufferCache<P>::GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                             PixelFormat format) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    TextureBufferBinding binding;
    if (!device_addr || size == 0) {
        binding.device_addr = 0;
        binding.size = 0;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.format = PixelFormat::Invalid;
    } else {
        binding.device_addr = *device_addr;
        binding.size = size;
        binding.buffer_id = BufferId{};
        binding.format = format;
    }
    return binding;
}

template <class P>
std::span<const u8> BufferCache<P>::ImmediateBufferWithData(DAddr device_addr, size_t size) {
    Common::Nx2Direct::BeforeGuestRead(device_addr, size);
    u8* const base_pointer = device_memory.GetPointer<u8>(device_addr);
    if (IsRangeGranular(device_addr, size) ||
        base_pointer + size == device_memory.GetPointer<u8>(device_addr + size)) {
        return std::span(base_pointer, size);
    } else {
        const std::span<u8> span = ImmediateBuffer(size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return span;
    }
}

template <class P>
std::span<u8> BufferCache<P>::ImmediateBuffer(size_t wanted_capacity) {
    immediate_buffer_alloc.resize_destructive(wanted_capacity);
    return std::span<u8>(immediate_buffer_alloc.data(), wanted_capacity);
}

template <class P>
bool BufferCache<P>::HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept {
    return ((channel_state->fast_bound_uniform_buffers[stage] >> binding_index) & 1u) != 0;
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectCount() {
    auto& buffer = slot_buffers[channel_state->count_buffer_binding.buffer_id];
    return std::make_pair(&buffer, buffer.Offset(channel_state->count_buffer_binding.device_addr));
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectBuffer() {
    auto& buffer = slot_buffers[channel_state->indirect_buffer_binding.buffer_id];
    return std::make_pair(&buffer,
                          buffer.Offset(channel_state->indirect_buffer_binding.device_addr));
}

} // namespace VideoCommon
