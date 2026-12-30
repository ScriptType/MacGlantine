// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <cxxabi.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#endif

#include "common/logging.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/formatter.h"

namespace VideoCommon::GpuCensus {
namespace {

using Nx2Perf::BreakReason;

constexpr size_t NumReasons = static_cast<size_t>(BreakReason::Count);
/// Reason groups: the BreakReasons, then sites without one (id 0).
constexpr size_t NumGroups = NumReasons + 1;
constexpr size_t NumBarriers = static_cast<size_t>(Barrier::Count);
constexpr size_t MaxSites = 256;
constexpr u64 SummaryFrames = 300;

constexpr std::array<const char*, NumBarriers> barrier_names{
    "relaxed", "indirect", "other_work", "unknown", "full",
    "free",    "exact",    "unproven",   "image",   "guess",
};

/// The driver's per-site fields (KK patch 0164, enum kk_census_field).
enum Field : u32 {
    Opens, CopyOpens, FirstOpens, Cmds, Bytes, Dispatches, Pairs, PairOther, PairNoBarrier,
    PairBarrier, PairMultiBar, BarrierPairs, NumFields,
};

struct Site {
    const char* file;
    u32 line;
    BreakReason reason;
    Nx2Perf::UploadSite upload;
    Nx2Perf::Counter break_site;
    Barrier barrier;

    bool operator==(const Site&) const = default;
};

std::mutex table_mutex;
std::array<Site, MaxSites> sites{};
/// Entries [1, count) are valid; written before count is published.
std::atomic<u32> site_count{1};

std::array<std::atomic<u64>, NumBarriers> pre_barriers{};

constexpr size_t NumKeys = static_cast<size_t>(Key::Count);
constexpr std::array<const char*, NumKeys> key_names{
    "dl_commit_calls", "dl_commit_ns",     "dl_pop_calls",     "dl_pop_ns",
    "dl_queued_copies", "dl_queued_bytes", "dl_queued_pages",  "dl_copied_bytes",
    "dl_copied_pages", "dl_changed_pages", "dl_fence_holds",   "dl_fence_hold_ns",
    "dl_marked_bytes", "mcr_calls",        "mcr_answer_hits",  "mcr_run_hits",
    "mcr_walks",       "fence_signals",    "fence_signal_ns",  "query_reports",
    "query_report_ns", "q_dests",          "q_dest_bytes",     "q_dests_unused",
    "q_dests_dl_only", "q_dests_cond",     "q_dests_bind",     "q_use_storage",
    "q_use_uniform",   "q_use_vertex",     "q_use_index",      "q_use_cond",
    "q_use_download",  "alias_copies",     "alias_bytes",
    "qmd_drains",      "qmd_drain_ns",     "qmd_drain_bytes",  "qmd_drain_bounded",
    "qmd_drain_guessed", "qmd_drain_wildcard", "fiv_calls",    "fiv_views",
    "fiv_same",        "mcr_walk_new",     "mcr_walk_answer_stale", "mcr_walk_run_stale",
    "mcr_run_extends", "mcr_runs_forgotten", "rtclip_cases",     "rtclip_clip_eq_existing",
    "rtclip_reg_is_pad_of_clip",
    "park_count",      "park_gated",       "park_geq",         "park_geq_proven",
    "park_back_idle_ns", "park_drain_same", "park_drain_other", "park_drain_none",
    "up4m_count",      "up4m_bytes",       "up4m_creation",    "up4m_later",
    "up4m_joined",     "up4m_no_join",     "up4m_first_full_clear", "up4m_first_other",
    "up4m_pair",
    "bind_configures", "bind_resources",   "bind_changed",     "bind_le2_changed",
    "bind_first",      "bind_refreshes",   "bind_refresh_draws", "bind_payload_reused",
    "dlp_queued_bytes", "dlp_queued_pages", "dlp_old_only_bytes", "dlp_old_only_pages",
    "bind_view_resources", "bind_view_changed", "bind_sampler_resources", "bind_sampler_changed",
    "bind_uniform_resources", "bind_uniform_changed", "bind_storage_resources",
    "bind_storage_changed", "bind_vertex_resources", "bind_vertex_changed",
    "bind_index_resources", "bind_index_changed",
    "mcr_sh_mix_walk_hits", "mcr_sh_big_walk_hits", "mcr_sh_on_walk_hits", "mcr_sh_near_walk_hits",
    "dlp_gap_set_pages", "dlp_gap_clear_pages", "dlp_unsafe_read_gap_pages",
    "dlp_unsafe_read_gap_pages_block", "dlp_unsafe_read_gap_pages_span",
    "dlp_unsafe_read_gap_pages_ptr", "dlp_unsafe_read_gap_pages_memo",
    "dlp_unsafe_read_gap_pages_dma", "dlp_unsafe_read_gap_pages_ubo",
    "dlp_partial_write_gap_pages", "dlp_promoted_pages", "dlp_owed_gap_bytes",
};
static_assert(static_cast<size_t>(Key::DlpOwedGapBytes) + 1 == NumKeys &&
              key_names[NumKeys - 1] != nullptr);
static_assert(static_cast<size_t>(Key::QueryUseDownload) - static_cast<size_t>(Key::QueryUseStorage) + 1 ==
              static_cast<size_t>(QueryUse::Count));
std::array<std::atomic<u64>, NumKeys> key_values{};
Common::SpinRecursiveMutex::WaitStats fence_wait_stats;

/// Render pass ends by reason and size class (small, big), and those whose next pass began on
/// the same targets; by census site for the summary.
std::array<std::array<std::atomic<u64>, 2>, NumReasons> pass_ends{};
std::array<std::array<std::atomic<u64>, 2>, NumReasons> pass_same{};
struct PassSite {
    std::atomic<u64> ends, big, same;
};
std::array<PassSite, MaxSites> pass_sites{};

/// Query copy destinations of the command buffer of query_tick (under query_mutex).
struct QueryDest {
    u64 begin, end;
    u8 uses; ///< 1 << QueryUse
};
std::mutex query_mutex;
std::vector<QueryDest> query_dests;
std::atomic<u64> query_tick{}; ///< 0: none live
constexpr size_t MaxQueryDests = 1024;

/// Image copy regions since the previous summary (under alias_mutex), by images and levels.
constexpr size_t NumImageUses = static_cast<size_t>(ImageUse::Count);
constexpr std::array<const char*, NumImageUses> use_names{"none", "rt", "ds", "tex", "csrc",
                                                          "cdst"};
struct AliasEntry {
    AliasCopy copy; ///< The first region's shape (bytes: the sum)
    u64 count;
    /// Regions by (source use, destination use) at the copy.
    std::array<u32, NumImageUses * NumImageUses> uses;
};
std::mutex alias_mutex;
std::vector<AliasEntry> alias_entries;
constexpr size_t MaxAliasEntries = 512;

/// Render target lookups over a narrower image since the previous summary (under rtclip_mutex),
/// by their shapes.
struct RtClipEntry {
    RtClip clip;
    u64 count;
};
std::mutex rtclip_mutex;
std::vector<RtClipEntry> rtclip_entries;
constexpr size_t MaxRtClipEntries = 256;

/// Launch descriptor drains since the previous summary (under qmd_mutex), by writer origin and
/// bound.
struct QmdDrainEntry {
    const char* origin;
    DrainBound bound;
    u64 count, bytes, ns;
};
std::mutex qmd_mutex;
std::vector<QmdDrainEntry> qmd_entries;
constexpr size_t MaxQmdEntries = 64;
constexpr std::array<const char*, static_cast<size_t>(DrainBound::Count)> bound_names{
    "bounded", "guessed", "wildcard"};

/// A GPU write mark site that queued download ranges (NoteDownloadMark).
struct MarkSite {
    const char* file;
    u32 line;
    u32 stage;
    bool cpu_read;

    bool operator==(const MarkSite&) const = default;
};
constexpr size_t MaxMarkSites = 128;
std::mutex mark_mutex;
/// Entries [0, count) are valid; written before count is published. Marks past the table's end
/// count in the last slot ("other").
std::array<MarkSite, MaxMarkSites> mark_sites{};
std::atomic<u32> mark_site_count{};
std::array<std::atomic<u64>, MaxMarkSites + 1> mark_bytes{};

/// The marks since the previous commit with bytes queued (under mark_mutex).
struct Mark {
    u64 begin, end, cs_hash;
    u32 site;
};
std::vector<Mark> commit_marks;
constexpr size_t MaxCommitMarks = 1024;

/// Readback ranges since the previous summary (under mark_mutex), by device address range.
struct ReadbackRange {
    u64 begin, size, bytes, copies, cs_hash;
    u32 site; ///< MaxMarkSites + 1: no overlapping mark
};
std::vector<ReadbackRange> readback_ranges;
constexpr size_t MaxReadbackRanges = 256;

/// Step 8a: the marks made through the CPU-read rule (cpu_read_ranges) since the previous
/// summary (under mark_mutex), by stage and shader: marks, bytes queued, marks per 4 KiB device
/// page.
struct CpuReadMarks {
    u32 stage;
    u64 cs_hash, count, bytes;
    std::unordered_map<u64, u64> pages;
};
std::vector<CpuReadMarks> cpu_read_marks;
constexpr size_t MaxCpuReadMarks = 256;
constexpr size_t MaxCpuReadPages = 256;    ///< pages counted per entry
constexpr u64 MaxCpuReadPagesPerMark = 64; ///< pages counted per mark

/// Legacy compute writers' marks since the previous summary (under mark_mutex), by shader, slot
/// and extent source (NoteWriterMark).
struct WriterMarks {
    u64 cs_hash;
    u32 slot;
    u8 source;
    u64 count, bytes, binding_bytes;
};
std::vector<WriterMarks> writer_marks;
constexpr size_t MaxWriterMarks = 256;
u64 writer_marks_dropped_bytes{}; ///< Marks of writers past MaxWriterMarks (under mark_mutex)

/// The dlpages tripwire's gap pages (GapPagesSet): a bit per 4 KiB page of the 36-bit device
/// address space (2 MiB, untouched until used).
constexpr u64 GapPageBits = 12;
constexpr u64 GapPageCount = u64{1} << (36 - GapPageBits);
std::array<std::atomic<u64>, GapPageCount / 64> gap_bits{};

/// Calls `func(word, mask)` for the bitmap words of pages [first, end).
template <typename Func>
void ForGapWords(u64 first, u64 end, Func&& func) {
    end = (std::min)(end, GapPageCount);
    while (first < end) {
        const u64 word = first / 64;
        const u64 stop = (std::min)(end, (word + 1) * 64);
        const u64 bits = stop - first;
        const u64 mask = (bits == 64 ? ~u64{0} : ((u64{1} << bits) - 1)) << (first % 64);
        func(gap_bits[word], mask);
        first = stop;
    }
}

/// Unflushed host reads of gap pages since the previous summary, by caller (under gap_mutex).
struct GapReader {
    const void* caller;
    GapRead site;
    u64 reads, pages;
};
std::mutex gap_mutex;
std::vector<GapReader> gap_readers;
constexpr size_t MaxGapReaders = 64;
constexpr std::array<const char*, static_cast<size_t>(GapRead::Count)> gap_read_names{
    "block", "span", "ptr", "memo", "dma", "ubo"};
static_assert(static_cast<size_t>(Key::DlpUnsafeReadGapPagesUbo) -
                      static_cast<size_t>(Key::DlpUnsafeReadGapPagesBlock) + 1 ==
                  static_cast<size_t>(GapRead::Count),
              "a key per GapRead site, in order");

/// `caller`'s symbol (demangled when it can be) and its offset in its image (for atos -l).
std::string CallerName(const void* caller) {
#ifdef __APPLE__
    Dl_info info{};
    if (dladdr(caller, &info) != 0) {
        const u64 image_offset = reinterpret_cast<u64>(caller) - reinterpret_cast<u64>(info.dli_fbase);
        std::string name = info.dli_sname ? info.dli_sname : "?";
        if (info.dli_sname) {
            int status = 0;
            if (char* const demangled = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status)) {
                name = demangled;
                std::free(demangled);
            }
        }
        const u64 symbol_offset =
            info.dli_saddr ? reinterpret_cast<u64>(caller) - reinterpret_cast<u64>(info.dli_saddr) : 0;
        return fmt::format("{}+{:#x} img={:#x}", name, symbol_offset, image_offset);
    }
#endif
    return fmt::format("{}", caller);
}

std::string MarkSiteName(u32 id) {
    if (id >= mark_site_count.load(std::memory_order_acquire)) {
        return "other";
    }
    const MarkSite& site = mark_sites[id];
    const std::string stage = site.stage < 5    ? fmt::format("gfx{}", site.stage)
                              : site.stage == 5 ? std::string{"cs"}
                                                : std::string{"none"};
    const char* const slash = std::strrchr(site.file, '/');
    return fmt::format("mark.{}{}@{}:{}", stage, site.cpu_read ? ".cpu_read" : "",
                       slash ? slash + 1 : site.file, site.line);
}

std::vector<u64> MarkValues() {
    std::vector<u64> values(MaxMarkSites + 1);
    for (size_t id = 0; id < values.size(); ++id) {
        values[id] = mark_bytes[id].load(std::memory_order_relaxed);
    }
    return values;
}

using SetSiteFn = void (*)(u32);
using CountersFn = const u64* (*)(u32*, u32*);
std::atomic<SetSiteFn> driver_set_site{};
std::atomic<const u64*> driver_counters{};
std::atomic<u32> driver_sites{};

size_t GroupOf(u32 id) {
    return id == 0 || id >= site_count.load(std::memory_order_acquire)
               ? NumReasons
               : static_cast<size_t>(sites[id].reason);
}

const char* GroupName(size_t group) {
    return group < NumReasons ? Nx2Perf::break_reason_names[group] : "none";
}

std::string SiteName(u32 id) {
    if (id == 0 || id >= site_count.load(std::memory_order_acquire)) {
        return "none";
    }
    const Site& site = sites[id];
    std::string name = Nx2Perf::break_reason_names[static_cast<size_t>(site.reason)];
    if (site.reason == BreakReason::Upload) {
        // counter_names' "inpass_<site>" keys name the upload sites
        name += '.';
        name += Nx2Perf::counter_names[static_cast<size_t>(Nx2Perf::Counter::InpassUboGfx) +
                                       static_cast<size_t>(site.upload)] +
                std::strlen("inpass_");
    }
    if (site.break_site != Nx2Perf::Counter::Count) {
        name += '.';
        name += Nx2Perf::counter_names[static_cast<size_t>(site.break_site)];
    }
    const char* const slash = std::strrchr(site.file, '/');
    name += fmt::format("@{}:{}", slash ? slash + 1 : site.file, site.line);
    if (site.barrier != Barrier::None) {
        name += '/';
        name += barrier_names[static_cast<size_t>(site.barrier)];
    }
    return name;
}

/// Per-frame keys in line order.
std::vector<std::string> KeyNames() {
    std::vector<std::string> names;
    for (const char* kind : {"open", "copy_open", "cmds", "bytes"}) {
        for (size_t group = 0; group < NumGroups; ++group) {
            names.push_back(fmt::format("gc_{}_{}", kind, GroupName(group)));
        }
    }
    for (const char* name : {"gc_first_open", "gc_cs_dispatches", "gc_cs_pairs", "gc_cs_pair_other",
                             "gc_cs_pair_nobarrier", "gc_cs_pair_barrier", "gc_cs_pair_multibar"}) {
        names.emplace_back(name);
    }
    for (size_t barrier = 1; barrier < NumBarriers; ++barrier) {
        names.push_back(fmt::format("gc_cs_bar_{}", barrier_names[barrier]));
    }
    for (size_t group = 0; group < NumGroups; ++group) {
        names.push_back(fmt::format("gc_cs_bar_site_{}", GroupName(group)));
    }
    for (size_t barrier = 0; barrier < NumBarriers; ++barrier) {
        names.push_back(fmt::format("gc_hz_{}", barrier_names[barrier]));
    }
    for (const char* name : key_names) {
        names.push_back(fmt::format("gc_{}", name));
    }
    names.emplace_back("gc_dl_fence_waits");
    names.emplace_back("gc_dl_fence_wait_ns");
    for (const char* thread : {"other", "back", "front", "vcpu"}) {
        names.push_back(fmt::format("gc_dl_fence_wait_ns_{}", thread));
    }
    for (size_t reason = 0; reason < NumReasons; ++reason) {
        for (const char* size : {"small", "big"}) {
            names.push_back(fmt::format("gc_pe_{}_{}", Nx2Perf::break_reason_names[reason], size));
            names.push_back(
                fmt::format("gc_pe_{}_{}_same", Nx2Perf::break_reason_names[reason], size));
        }
    }
    return names;
}

/// The driver's cumulative field `f` of site `id` (written by the recording threads).
u64 Load(const u64* kk, u32 id, Field f) {
    return __atomic_load_n(kk + size_t{id} * NumFields + f, __ATOMIC_RELAXED);
}

/// Cumulative values in KeyNames order.
std::vector<u64> Values(size_t count) {
    // Offsets of the key groups after the four per-group ones
    constexpr size_t Totals = 4 * NumGroups;
    constexpr size_t BarClass = Totals + 7;
    constexpr size_t BarSite = BarClass + NumBarriers - 1;
    constexpr size_t Hz = BarSite + NumGroups;
    constexpr size_t KeyBase = Hz + NumBarriers;
    std::vector<u64> values(count);
    const u64* const kk = driver_counters.load(std::memory_order_acquire);
    const u32 kk_sites = (std::min<u32>)(driver_sites.load(std::memory_order_relaxed), MaxSites);
    const u32 known = site_count.load(std::memory_order_acquire);
    for (u32 id = 0; kk != nullptr && id < kk_sites; ++id) {
        const size_t group = GroupOf(id);
        values[0 * NumGroups + group] += Load(kk, id, Opens);
        values[1 * NumGroups + group] += Load(kk, id, CopyOpens);
        values[2 * NumGroups + group] += Load(kk, id, Cmds);
        values[3 * NumGroups + group] += Load(kk, id, Bytes);
        constexpr std::array totals{FirstOpens, Dispatches,  Pairs,       PairOther,
                                    PairNoBarrier, PairBarrier, PairMultiBar};
        for (size_t i = 0; i < totals.size(); ++i) {
            values[Totals + i] += Load(kk, id, totals[i]);
        }
        const Barrier barrier = id != 0 && id < known ? sites[id].barrier : Barrier::None;
        values[barrier != Barrier::None ? BarClass + static_cast<size_t>(barrier) - 1
                                        : BarSite + group] += Load(kk, id, BarrierPairs);
    }
    for (size_t barrier = 0; barrier < NumBarriers; ++barrier) {
        values[Hz + barrier] = pre_barriers[barrier].load(std::memory_order_relaxed);
    }
    for (size_t key = 0; key < NumKeys; ++key) {
        values[KeyBase + key] = key_values[key].load(std::memory_order_relaxed);
    }
    values[KeyBase + NumKeys] = fence_wait_stats.waits.load(std::memory_order_relaxed);
    values[KeyBase + NumKeys + 1] = fence_wait_stats.ns.load(std::memory_order_relaxed);
    constexpr size_t NumWaitClasses = Common::SpinRecursiveMutex::NumWaitClasses;
    for (size_t thread = 0; thread < NumWaitClasses; ++thread) {
        values[KeyBase + NumKeys + 2 + thread] =
            fence_wait_stats.class_ns[thread].load(std::memory_order_relaxed);
    }
    constexpr size_t PassBase = KeyBase + NumKeys + 2 + NumWaitClasses;
    for (size_t reason = 0; reason < NumReasons; ++reason) {
        for (size_t big = 0; big < 2; ++big) {
            values[PassBase + reason * 4 + big * 2] =
                pass_ends[reason][big].load(std::memory_order_relaxed);
            values[PassBase + reason * 4 + big * 2 + 1] =
                pass_same[reason][big].load(std::memory_order_relaxed);
        }
    }
    return values;
}

/// Per site, the driver fields the summary lists.
struct SiteTotals {
    u64 opens, copy_opens, first_opens, cmds, bytes, barrier_pairs;
    u64 pass_ends, pass_big, pass_same; ///< Emulator side (NotePassEnd, NotePassSame)
};

std::vector<SiteTotals> SiteValues() {
    std::vector<SiteTotals> totals(MaxSites);
    const u64* const kk = driver_counters.load(std::memory_order_acquire);
    const u32 kk_sites = (std::min<u32>)(driver_sites.load(std::memory_order_relaxed), MaxSites);
    for (u32 id = 0; kk != nullptr && id < kk_sites; ++id) {
        totals[id] = {Load(kk, id, Opens), Load(kk, id, CopyOpens), Load(kk, id, FirstOpens),
                      Load(kk, id, Cmds),  Load(kk, id, Bytes),     Load(kk, id, BarrierPairs)};
    }
    for (u32 id = 0; id < MaxSites; ++id) {
        totals[id].pass_ends = pass_sites[id].ends.load(std::memory_order_relaxed);
        totals[id].pass_big = pass_sites[id].big.load(std::memory_order_relaxed);
        totals[id].pass_same = pass_sites[id].same.load(std::memory_order_relaxed);
    }
    return totals;
}

std::string AliasSide(u64 image, u32 width, u32 height, u32 format, u32 level) {
    return fmt::format("{:x}:{}x{}:{}:L{}", image & 0xffffff, width, height,
                       static_cast<VideoCore::Surface::PixelFormat>(format), level);
}

void PrintSummary(const std::vector<SiteTotals>& now, const std::vector<SiteTotals>& before,
                  const std::vector<u64>& marks_now, const std::vector<u64>& marks_before,
                  const std::array<u64, NumKeys>& keys_now,
                  const std::array<u64, NumKeys>& keys_before, u64 present, u64 frames) {
    std::vector<SiteTotals> diff(MaxSites);
    std::vector<u32> ids;
    for (u32 id = 0; id < MaxSites; ++id) {
        const SiteTotals& a = now[id];
        const SiteTotals& b = before[id];
        diff[id] = {a.opens - b.opens,   a.copy_opens - b.copy_opens, a.first_opens - b.first_opens,
                    a.cmds - b.cmds,     a.bytes - b.bytes,           a.barrier_pairs - b.barrier_pairs,
                    a.pass_ends - b.pass_ends, a.pass_big - b.pass_big, a.pass_same - b.pass_same};
        ids.push_back(id);
    }
    const double per = 1.0 / static_cast<double>(frames);
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), "nx2perf gpu_census present={} frames={} open:", present,
                   frames);
    std::ranges::sort(ids, [&](u32 a, u32 b) { return diff[a].opens > diff[b].opens; });
    for (size_t i = 0; i < 12 && diff[ids[i]].opens != 0; ++i) {
        const SiteTotals& d = diff[ids[i]];
        fmt::format_to(std::back_inserter(line), " {} o={:.2f} c={:.2f} f={:.2f} n={:.2f} kib={:.1f};",
                       SiteName(ids[i]), d.opens * per, d.copy_opens * per, d.first_opens * per,
                       d.cmds * per, d.bytes * per / 1024.0);
    }
    fmt::format_to(std::back_inserter(line), " bar:");
    std::ranges::sort(ids, [&](u32 a, u32 b) { return diff[a].barrier_pairs > diff[b].barrier_pairs; });
    for (size_t i = 0; i < 12 && diff[ids[i]].barrier_pairs != 0; ++i) {
        fmt::format_to(std::back_inserter(line), " {} p={:.2f};", SiteName(ids[i]),
                       diff[ids[i]].barrier_pairs * per);
    }
    // Commands per copy encoder opened, by site (gc_cmds_* / gc_copy_open_* per site).
    fmt::format_to(std::back_inserter(line), " cpe:");
    std::ranges::sort(ids, [&](u32 a, u32 b) { return diff[a].copy_opens > diff[b].copy_opens; });
    for (size_t i = 0; i < 12 && diff[ids[i]].copy_opens != 0; ++i) {
        const SiteTotals& d = diff[ids[i]];
        fmt::format_to(std::back_inserter(line), " {} c={:.2f} n/c={:.2f};", SiteName(ids[i]),
                       d.copy_opens * per,
                       static_cast<double>(d.cmds) / static_cast<double>(d.copy_opens));
    }
    // Render pass ends by site: per frame, the share of big targets and of restarts on the
    // same targets.
    fmt::format_to(std::back_inserter(line), " pe:");
    std::ranges::sort(ids, [&](u32 a, u32 b) { return diff[a].pass_ends > diff[b].pass_ends; });
    for (size_t i = 0; i < 12 && diff[ids[i]].pass_ends != 0; ++i) {
        const SiteTotals& d = diff[ids[i]];
        const double ends = static_cast<double>(d.pass_ends);
        fmt::format_to(std::back_inserter(line), " {} e={:.2f} big={:.2f} same={:.2f};",
                       SiteName(ids[i]), ends * per, d.pass_big / ends, d.pass_same / ends);
    }
    // Query copy destinations and their later uses in the same command buffer, per frame.
    const auto key = [&](Key k) {
        return static_cast<double>(keys_now[static_cast<size_t>(k)] -
                                   keys_before[static_cast<size_t>(k)]) *
               per;
    };
    fmt::format_to(std::back_inserter(line),
                   " q: dests={:.2f} kib={:.2f} unused={:.2f} dl_only={:.2f} cond={:.2f} "
                   "bind={:.2f} use_storage={:.2f} use_uniform={:.2f} use_vertex={:.2f} "
                   "use_index={:.2f} use_cond={:.2f} use_download={:.2f};",
                   key(Key::QueryDests), key(Key::QueryDestBytes) / 1024.0,
                   key(Key::QueryDestsUnused), key(Key::QueryDestsDlOnly), key(Key::QueryDestsCond),
                   key(Key::QueryDestsBind), key(Key::QueryUseStorage), key(Key::QueryUseUniform),
                   key(Key::QueryUseVertex), key(Key::QueryUseIndex), key(Key::QueryUseCond),
                   key(Key::QueryUseDownload));
    // Texture cache image copies: the top source -> destination pairs by count, then by bytes.
    std::vector<AliasEntry> aliases;
    {
        std::scoped_lock lock{alias_mutex};
        aliases.swap(alias_entries);
    }
    const auto print_aliases = [&](const char* part) {
        fmt::format_to(std::back_inserter(line), " {}:", part);
        for (size_t i = 0; i < 8 && i < aliases.size(); ++i) {
            const AliasCopy& c = aliases[i].copy;
            // The same pair copied the other way (the destination's level as the source).
            u64 reverse = 0;
            for (const AliasEntry& other : aliases) {
                if (other.copy.src == c.dst && other.copy.dst == c.src &&
                    other.copy.src_level == c.dst_level && other.copy.dst_level == c.src_level) {
                    reverse += other.count;
                }
            }
            fmt::format_to(std::back_inserter(line),
                           " {}->{} ext={}x{} n={:.2f} kib={:.2f} rev={:.2f} use=",
                           AliasSide(c.src, c.src_width, c.src_height, c.src_format, c.src_level),
                           AliasSide(c.dst, c.dst_width, c.dst_height, c.dst_format, c.dst_level),
                           c.width, c.height, aliases[i].count * per, c.bytes * per / 1024.0,
                           reverse * per);
            const auto& uses = aliases[i].uses;
            bool first = true;
            for (size_t u = 0; u < uses.size(); ++u) {
                if (uses[u] != 0) {
                    fmt::format_to(std::back_inserter(line), "{}{}>{}:{:.2f}", first ? "" : ",",
                                   use_names[u / NumImageUses], use_names[u % NumImageUses],
                                   uses[u] * per);
                    first = false;
                }
            }
            line.push_back(';');
        }
    };
    std::ranges::sort(aliases, [](const AliasEntry& a, const AliasEntry& b) {
        return a.count > b.count;
    });
    print_aliases("alias");
    std::ranges::sort(aliases, [](const AliasEntry& a, const AliasEntry& b) {
        return a.copy.bytes > b.copy.bytes;
    });
    print_aliases("alias_bytes");
    // Render target lookups over a narrower image or level at their address, by count.
    {
        std::vector<RtClipEntry> clips;
        {
            std::scoped_lock lock{rtclip_mutex};
            clips.swap(rtclip_entries);
        }
        std::ranges::sort(clips, [](const RtClipEntry& a, const RtClipEntry& b) {
            return a.count > b.count;
        });
        fmt::format_to(std::back_inserter(line), " rtclip:");
        for (size_t i = 0; i < 8 && i < clips.size(); ++i) {
            const RtClip& c = clips[i].clip;
            fmt::format_to(std::back_inserter(line),
                           " {} reg={}x{} clip={}x{} ex={}x{}:L{}:{} pad={} n={:.2f};",
                           c.depth ? "ds" : "rt", c.reg_width, c.reg_height, c.clip_width,
                           c.clip_height, c.existing_width, c.existing_height, c.existing_level,
                           static_cast<VideoCore::Surface::PixelFormat>(c.existing_format),
                           c.reg_is_pad ? 1 : 0, clips[i].count * per);
        }
    }
    // Launch descriptor drains by the writer's origin and bound, per frame.
    {
        std::vector<QmdDrainEntry> drains;
        {
            std::scoped_lock lock{qmd_mutex};
            drains.swap(qmd_entries);
        }
        std::ranges::sort(drains, [](const QmdDrainEntry& a, const QmdDrainEntry& b) {
            return a.ns > b.ns;
        });
        fmt::format_to(std::back_inserter(line), " qmd:");
        for (const QmdDrainEntry& entry : drains) {
            fmt::format_to(std::back_inserter(line), " {}/{} n={:.2f} kib={:.1f} us={:.1f};",
                           entry.origin, bound_names[static_cast<size_t>(entry.bound)],
                           entry.count * per, entry.bytes * per / 1024.0,
                           entry.ns * per / 1000.0);
        }
    }
    // The marks that queued download ranges, by bytes per frame.
    fmt::format_to(std::back_inserter(line), " dl:");
    std::vector<u64> marks(marks_now.size());
    std::vector<u32> mark_ids(marks_now.size());
    for (u32 id = 0; id < marks.size(); ++id) {
        marks[id] = marks_now[id] - marks_before[id];
        mark_ids[id] = id;
    }
    std::ranges::sort(mark_ids, [&](u32 a, u32 b) { return marks[a] > marks[b]; });
    for (size_t i = 0; i < 12 && marks[mark_ids[i]] != 0; ++i) {
        fmt::format_to(std::back_inserter(line), " {} kib={:.1f};", MarkSiteName(mark_ids[i]),
                       marks[mark_ids[i]] * per / 1024.0);
    }
    // The top readback ranges (device addresses) and the mark that queued each.
    fmt::format_to(std::back_inserter(line), " rb:");
    std::vector<ReadbackRange> ranges;
    {
        std::scoped_lock lock{mark_mutex};
        ranges.swap(readback_ranges);
    }
    std::ranges::sort(ranges, [](const ReadbackRange& a, const ReadbackRange& b) {
        return a.bytes > b.bytes;
    });
    for (size_t i = 0; i < 8 && i < ranges.size(); ++i) {
        const ReadbackRange& range = ranges[i];
        fmt::format_to(std::back_inserter(line), " [{:#x}+{:#x}) kib={:.1f} n={:.2f} {}",
                       range.begin, range.size, range.bytes * per / 1024.0, range.copies * per,
                       range.site <= MaxMarkSites ? MarkSiteName(range.site) : std::string{"unmarked"});
        if (range.cs_hash != 0) {
            fmt::format_to(std::back_inserter(line), " cs={:016x}", range.cs_hash);
        }
        line.push_back(';');
    }
    // Legacy compute writers' marks (single-range bindings; multi-range ones mark per segment
    // and are not here) by bytes: `dlw: dropped_kib=<KiB/frame of writers past the table>
    // <shader hash>:<slot> src=<extent source> n=<marks/frame> kib=<KiB/frame>
    // bind_kib=<KiB/frame of their bindings>;`
    std::vector<WriterMarks> writers;
    u64 writers_dropped = 0;
    {
        std::scoped_lock lock{mark_mutex};
        writers.swap(writer_marks);
        writers_dropped = std::exchange(writer_marks_dropped_bytes, 0);
    }
    fmt::format_to(std::back_inserter(line), " dlw: dropped_kib={:.1f};",
                   writers_dropped * per / 1024.0);
    std::ranges::sort(writers, [](const WriterMarks& a, const WriterMarks& b) {
        return a.bytes > b.bytes;
    });
    static constexpr std::array<const char*, 4> source_names{"exact", "shader", "guess8m",
                                                             "guess64m"};
    for (size_t i = 0; i < 12 && i < writers.size(); ++i) {
        const WriterMarks& entry = writers[i];
        fmt::format_to(std::back_inserter(line),
                       " {:016x}:{} src={} n={:.2f} kib={:.1f} bind_kib={:.1f};", entry.cs_hash,
                       entry.slot, source_names[entry.source & 3], entry.count * per,
                       entry.bytes * per / 1024.0, entry.binding_bytes * per / 1024.0);
    }
    // Step 8a: the CPU-read rule's marks by count, with the page each marks most (device
    // address). `dlcpu: <stage>:<shader hash> n=<marks/frame> kib=<KiB/frame> page=<addr>
    // page_n=<its marks/frame>;`
    fmt::format_to(std::back_inserter(line), " dlcpu:");
    std::vector<CpuReadMarks> cpu_marks;
    {
        std::scoped_lock lock{mark_mutex};
        cpu_marks.swap(cpu_read_marks);
    }
    std::ranges::sort(cpu_marks, [](const CpuReadMarks& a, const CpuReadMarks& b) {
        return a.count > b.count;
    });
    for (size_t i = 0; i < 8 && i < cpu_marks.size(); ++i) {
        const CpuReadMarks& entry = cpu_marks[i];
        std::pair<u64, u64> top_page{};
        for (const auto& [page, count] : entry.pages) {
            if (count > top_page.second || (count == top_page.second && page < top_page.first)) {
                top_page = {page, count};
            }
        }
        const std::string stage = entry.stage < 5    ? fmt::format("gfx{}", entry.stage)
                                  : entry.stage == 5 ? std::string{"cs"}
                                                     : std::string{"none"};
        fmt::format_to(std::back_inserter(line),
                       " {}:{:016x} n={:.2f} kib={:.1f} page={:#x} page_n={:.2f};", stage,
                       entry.cs_hash, entry.count * per, entry.bytes * per / 1024.0,
                       top_page.first, top_page.second * per);
    }
    // The dlpages tripwire: unflushed host reads of gap pages by caller, by pages.
    // `dlpr: <site>@<symbol>+<offset> img=<image offset> n=<reads/frame> pages=<pages/frame>;`
    fmt::format_to(std::back_inserter(line), " dlpr:");
    std::vector<GapReader> readers;
    {
        std::scoped_lock lock{gap_mutex};
        readers.swap(gap_readers);
    }
    std::ranges::sort(readers, [](const GapReader& a, const GapReader& b) {
        return a.pages > b.pages;
    });
    for (size_t i = 0; i < 8 && i < readers.size(); ++i) {
        const GapReader& entry = readers[i];
        fmt::format_to(std::back_inserter(line), " {}@{} n={:.2f} pages={:.2f};",
                       gap_read_names[static_cast<size_t>(entry.site)], CallerName(entry.caller),
                       entry.reads * per, entry.pages * per);
    }
    line.push_back('\n');
    std::fwrite(line.data(), 1, line.size(), stderr);
}

} // Anonymous namespace

bool On() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_GPU_CENSUS");
        return Nx2Perf::enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

extern const bool gap_probe_on = On();

u8 Intern(BreakReason reason, Barrier barrier, std::source_location location) {
    const Site key{
        .file = location.file_name(),
        .line = location.line(),
        .reason = reason,
        .upload = reason == BreakReason::Upload ? Nx2Perf::upload_site : Nx2Perf::UploadSite::Other,
        .break_site = Nx2Perf::break_site,
        .barrier = barrier,
    };
    thread_local Site last_key{};
    thread_local u8 last_id{};
    if (last_id != 0 && key == last_key) {
        return last_id;
    }
    std::scoped_lock lock{table_mutex};
    const u32 count = site_count.load(std::memory_order_relaxed);
    u32 id = 1;
    while (id < count && !(sites[id] == key)) {
        ++id;
    }
    if (id == count) {
        if (count == MaxSites) {
            return 0;
        }
        sites[id] = key;
        site_count.store(count + 1, std::memory_order_release);
    }
    last_key = key;
    last_id = static_cast<u8>(id);
    return last_id;
}

void BindDriver() {
#ifdef __APPLE__
    for (u32 i = 0, n = _dyld_image_count(); i < n; ++i) {
        const char* const name = _dyld_get_image_name(i);
        if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
            continue;
        }
        void* const handle = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
        if (handle == nullptr) {
            continue;
        }
        const auto set_site = reinterpret_cast<SetSiteFn>(dlsym(handle, "kk_census_set_site"));
        const auto counters = reinterpret_cast<CountersFn>(dlsym(handle, "kk_census_counters"));
        if (set_site == nullptr || counters == nullptr) {
            LOG_WARNING(Render_Vulkan, "GPU census: {} has no census entry points", name);
            return;
        }
        u32 count = 0, fields = 0;
        const u64* const values = counters(&count, &fields);
        if (values == nullptr || fields != NumFields) {
            LOG_WARNING(Render_Vulkan, "GPU census: driver counters off (MESA_KK_CENSUS=1 unset, "
                        "or {} fields instead of {})", fields, static_cast<u32>(NumFields));
            return;
        }
        driver_sites.store(count, std::memory_order_relaxed);
        driver_counters.store(values, std::memory_order_release);
        driver_set_site.store(set_site, std::memory_order_release);
        LOG_INFO(Render_Vulkan, "GPU census: driver counters from {}", name);
        return;
    }
#endif
    LOG_WARNING(Render_Vulkan, "GPU census: KosmicKrisp not loaded, emulator counters only");
}

void SetDriverSite(u8 site) {
    if (const SetSiteFn set_site = driver_set_site.load(std::memory_order_acquire)) {
        set_site(site);
    }
}

void NotePreBarrier(Barrier barrier) {
    pre_barriers[static_cast<size_t>(barrier)].fetch_add(1, std::memory_order_relaxed);
}

void Add(Key key, u64 value) {
    key_values[static_cast<size_t>(key)].fetch_add(value, std::memory_order_relaxed);
}

Common::SpinRecursiveMutex::WaitStats& FenceWaitStats() {
    return fence_wait_stats;
}

void NoteDownloadMark(std::source_location location, u32 stage, bool cpu_read, u64 addr,
                      u64 size, u64 bytes, u64 cs_hash) {
    const MarkSite key{
        .file = location.file_name(),
        .line = location.line(),
        .stage = stage,
        .cpu_read = cpu_read,
    };
    std::scoped_lock lock{mark_mutex};
    thread_local MarkSite last_key{};
    thread_local u32 last_id = ~0U;
    if (last_id == ~0U || !(key == last_key)) {
        const u32 count = mark_site_count.load(std::memory_order_relaxed);
        u32 id = 0;
        while (id < count && !(mark_sites[id] == key)) {
            ++id;
        }
        if (id == count && count < MaxMarkSites) {
            mark_sites[id] = key;
            mark_site_count.store(count + 1, std::memory_order_release);
        }
        last_key = key;
        last_id = id; // MaxMarkSites when the table is full: "other"
    }
    mark_bytes[last_id].fetch_add(bytes, std::memory_order_relaxed);
    Add(Key::MarkedBytes, bytes);
    if (commit_marks.size() < MaxCommitMarks) {
        commit_marks.push_back({addr, addr + size, cs_hash, last_id});
    }
    if (cpu_read) {
        auto it = std::ranges::find_if(cpu_read_marks, [&](const CpuReadMarks& entry) {
            return entry.stage == stage && entry.cs_hash == cs_hash;
        });
        if (it == cpu_read_marks.end()) {
            if (cpu_read_marks.size() == MaxCpuReadMarks) {
                return;
            }
            cpu_read_marks.push_back({stage, cs_hash, 0, 0, {}});
            it = std::prev(cpu_read_marks.end());
        }
        ++it->count;
        it->bytes += bytes;
        constexpr u64 PageBits = 12;
        const u64 first = addr >> PageBits;
        const u64 last = size != 0 ? (addr + size - 1) >> PageBits : first;
        for (u64 page = first; page <= last && page - first < MaxCpuReadPagesPerMark; ++page) {
            const u64 page_addr = page << PageBits;
            if (it->pages.size() < MaxCpuReadPages || it->pages.contains(page_addr)) {
                ++it->pages[page_addr];
            }
        }
    }
}

void NoteWriterMark(u64 cs_hash, u32 slot, u8 source, u64 written, u64 binding_size) {
    std::scoped_lock lock{mark_mutex};
    auto it = std::ranges::find_if(writer_marks, [&](const WriterMarks& entry) {
        return entry.cs_hash == cs_hash && entry.slot == slot && entry.source == source;
    });
    if (it == writer_marks.end()) {
        if (writer_marks.size() == MaxWriterMarks) {
            writer_marks_dropped_bytes += written;
            return;
        }
        writer_marks.push_back({cs_hash, slot, source, 0, 0, 0});
        it = std::prev(writer_marks.end());
    }
    ++it->count;
    it->bytes += written;
    it->binding_bytes += binding_size;
}

void GapPagesSet(u64 addr, u64 size) {
    if (size == 0) {
        return;
    }
    u64 added = 0;
    ForGapWords(addr >> GapPageBits, ((addr + size - 1) >> GapPageBits) + 1,
                [&](std::atomic<u64>& word, u64 mask) {
                    if ((word.load(std::memory_order_relaxed) & mask) != mask) {
                        added += std::popcount(mask & ~word.fetch_or(mask, std::memory_order_relaxed));
                    }
                });
    if (added != 0) {
        Add(Key::DlpGapSetPages, added);
    }
}

void GapPagesClear(u64 addr, u64 size, bool whole_pages) {
    if (size == 0) {
        return;
    }
    constexpr u64 PageSize = u64{1} << GapPageBits;
    const u64 first = (whole_pages ? addr + PageSize - 1 : addr) >> GapPageBits;
    const u64 end = whole_pages ? (addr + size) >> GapPageBits
                                : ((addr + size - 1) >> GapPageBits) + 1;
    u64 cleared = 0;
    ForGapWords(first, end, [&](std::atomic<u64>& word, u64 mask) {
        if ((word.load(std::memory_order_relaxed) & mask) != 0) {
            cleared += std::popcount(mask & word.fetch_and(~mask, std::memory_order_relaxed));
        }
    });
    if (cleared != 0) {
        Add(Key::DlpGapClearPages, cleared);
    }
}

void GapPagesWrite(u64 addr, u64 size, const void* caller) {
    if (size == 0) {
        return;
    }
    constexpr u64 PageMask = (u64{1} << GapPageBits) - 1;
    const u64 end = addr + size;
    u64 partial = 0;
    const auto count_partial = [&](u64 page) {
        ForGapWords(page, page + 1, [&](std::atomic<u64>& word, u64 mask) {
            partial += (word.load(std::memory_order_relaxed) & mask) != 0 ? 1 : 0;
        });
    };
    const u64 first = addr >> GapPageBits;
    const u64 last = (end - 1) >> GapPageBits;
    if ((addr & PageMask) != 0 || (first == last && (end & PageMask) != 0)) {
        count_partial(first);
    }
    if (last != first && (end & PageMask) != 0) {
        count_partial(last);
    }
    if (partial != 0) {
        Add(Key::DlpPartialWriteGapPages, partial);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU,
                        "dlpages tripwire: partial write of {} gap page(s) at {:#x}+{:#x} by {}",
                        partial, addr, size, CallerName(caller));
        }
    }
    GapPagesClear(addr, size, true);
}

void NoteUnsafeRead(GapRead site, u64 addr, u64 size, const void* caller) {
    if (size == 0) {
        return;
    }
    u64 pages = 0;
    ForGapWords(addr >> GapPageBits, ((addr + size - 1) >> GapPageBits) + 1,
                [&](std::atomic<u64>& word, u64 mask) {
                    pages += std::popcount(word.load(std::memory_order_relaxed) & mask);
                });
    if (pages == 0) {
        return;
    }
    Add(Key::DlpUnsafeReadGapPages, pages);
    Add(static_cast<Key>(static_cast<size_t>(Key::DlpUnsafeReadGapPagesBlock) +
                         static_cast<size_t>(site)),
        pages);
    bool first_time = false;
    {
        std::scoped_lock lock{gap_mutex};
        auto it = std::ranges::find_if(gap_readers, [&](const GapReader& entry) {
            return entry.caller == caller && entry.site == site;
        });
        if (it == gap_readers.end()) {
            if (gap_readers.size() == MaxGapReaders) {
                return;
            }
            gap_readers.push_back({caller, site, 0, 0});
            it = std::prev(gap_readers.end());
        }
        ++it->reads;
        it->pages += pages;
        static std::vector<const void*> logged;
        if (logged.size() < 256 && std::ranges::find(logged, caller) == logged.end()) {
            logged.push_back(caller);
            first_time = true;
        }
    }
    if (first_time) {
        LOG_WARNING(HW_GPU, "dlpages tripwire: unflushed {} read of {} gap page(s) at {:#x}+{:#x} by {}",
                    gap_read_names[static_cast<size_t>(site)], pages, addr, size,
                    CallerName(caller));
    }
}

void NoteDownloadCopies(std::span<const std::pair<u64, u64>> copies) {
    std::scoped_lock lock{mark_mutex};
    for (const auto& [begin, size] : copies) {
        const u64 end = begin + size;
        const Mark* best = nullptr;
        u64 best_overlap = 0;
        for (const Mark& mark : commit_marks) {
            const u64 low = (std::max)(begin, mark.begin);
            const u64 high = (std::min)(end, mark.end);
            if (high > low && high - low >= best_overlap) {
                best = &mark;
                best_overlap = high - low;
            }
        }
        const u32 site = best ? best->site : static_cast<u32>(MaxMarkSites + 1);
        const u64 cs_hash = best ? best->cs_hash : 0;
        auto it = std::ranges::find_if(readback_ranges, [&](const ReadbackRange& range) {
            return range.begin == begin && range.size == size;
        });
        if (it == readback_ranges.end()) {
            if (readback_ranges.size() == MaxReadbackRanges) {
                continue;
            }
            readback_ranges.push_back({begin, size, 0, 0, cs_hash, site});
            it = std::prev(readback_ranges.end());
        }
        it->bytes += size;
        ++it->copies;
        if (best != nullptr) {
            it->site = site;
            it->cs_hash = cs_hash;
        }
    }
    commit_marks.clear();
}

namespace {
/// Under query_mutex: the uses of the destinations of the command buffer that ended.
void FinishQueryDests() {
    constexpr u8 Binds = (1U << static_cast<u32>(QueryUse::Storage)) |
                         (1U << static_cast<u32>(QueryUse::Uniform)) |
                         (1U << static_cast<u32>(QueryUse::Vertex)) |
                         (1U << static_cast<u32>(QueryUse::Index));
    constexpr u8 Cond = 1U << static_cast<u32>(QueryUse::Cond);
    for (const QueryDest& dest : query_dests) {
        const Key key = dest.uses == 0           ? Key::QueryDestsUnused
                        : (dest.uses & Binds) != 0 ? Key::QueryDestsBind
                        : (dest.uses & Cond) != 0  ? Key::QueryDestsCond
                                                   : Key::QueryDestsDlOnly;
        Add(key, 1);
    }
    query_dests.clear();
}

std::array<u64, NumKeys> KeyValues() {
    std::array<u64, NumKeys> values{};
    for (size_t key = 0; key < NumKeys; ++key) {
        values[key] = key_values[key].load(std::memory_order_relaxed);
    }
    return values;
}
} // Anonymous namespace

void NoteQueryDest(u64 addr, u64 size, u64 tick) {
    if (size == 0) {
        return;
    }
    std::scoped_lock lock{query_mutex};
    if (query_tick.load(std::memory_order_relaxed) != tick) {
        FinishQueryDests();
        query_tick.store(tick, std::memory_order_relaxed);
    }
    Add(Key::QueryDests, 1);
    Add(Key::QueryDestBytes, size);
    if (query_dests.size() < MaxQueryDests) {
        query_dests.push_back({addr, addr + size, 0});
    }
}

bool QueryDestsLive(u64 tick) {
    return query_tick.load(std::memory_order_relaxed) == tick;
}

void NoteQueryUse(QueryUse use, u64 addr, u64 size, u64 tick) {
    if (size == 0 || !QueryDestsLive(tick)) {
        return;
    }
    std::scoped_lock lock{query_mutex};
    if (query_tick.load(std::memory_order_relaxed) != tick) {
        return;
    }
    bool any = false;
    for (QueryDest& dest : query_dests) {
        if (dest.begin < addr + size && addr < dest.end) {
            dest.uses |= static_cast<u8>(1U << static_cast<u32>(use));
            any = true;
        }
    }
    if (any) {
        Add(static_cast<Key>(static_cast<size_t>(Key::QueryUseStorage) + static_cast<size_t>(use)),
            1);
    }
}

void NotePassEnd(BreakReason reason, bool big, u8 site) {
    pass_ends[static_cast<size_t>(reason)][big ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    pass_sites[site].ends.fetch_add(1, std::memory_order_relaxed);
    if (big) {
        pass_sites[site].big.fetch_add(1, std::memory_order_relaxed);
    }
}

void NotePassSame(BreakReason reason, bool big, u8 site) {
    pass_same[static_cast<size_t>(reason)][big ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    pass_sites[site].same.fetch_add(1, std::memory_order_relaxed);
}

void NoteAliasCopy(const AliasCopy& copy) {
    Add(Key::AliasCopies, 1);
    Add(Key::AliasBytes, copy.bytes);
    std::scoped_lock lock{alias_mutex};
    const auto it = std::ranges::find_if(alias_entries, [&](const AliasEntry& entry) {
        return entry.copy.src == copy.src && entry.copy.dst == copy.dst &&
               entry.copy.src_level == copy.src_level && entry.copy.dst_level == copy.dst_level;
    });
    const size_t use = (std::min<size_t>)(copy.src_use, NumImageUses - 1) * NumImageUses +
                       (std::min<size_t>)(copy.dst_use, NumImageUses - 1);
    if (it != alias_entries.end()) {
        ++it->count;
        it->copy.bytes += copy.bytes;
        ++it->uses[use];
    } else if (alias_entries.size() < MaxAliasEntries) {
        AliasEntry& entry = alias_entries.emplace_back(AliasEntry{copy, 1, {}});
        ++entry.uses[use];
    }
}

void NoteRtClip(const RtClip& clip) {
    Add(Key::RtclipCases, 1);
    if (clip.clip_width == clip.existing_width) {
        Add(Key::RtclipClipEqExisting, 1);
    }
    if (clip.reg_is_pad) {
        Add(Key::RtclipRegIsPadOfClip, 1);
    }
    const auto same = [&](const RtClipEntry& entry) {
        const RtClip& c = entry.clip;
        return c.depth == clip.depth && c.reg_width == clip.reg_width &&
               c.reg_height == clip.reg_height && c.clip_width == clip.clip_width &&
               c.clip_height == clip.clip_height && c.existing_width == clip.existing_width &&
               c.existing_height == clip.existing_height &&
               c.existing_level == clip.existing_level &&
               c.existing_format == clip.existing_format && c.reg_is_pad == clip.reg_is_pad;
    };
    std::scoped_lock lock{rtclip_mutex};
    if (const auto it = std::ranges::find_if(rtclip_entries, same); it != rtclip_entries.end()) {
        ++it->count;
    } else if (rtclip_entries.size() < MaxRtClipEntries) {
        rtclip_entries.push_back({clip, 1});
    }
}

void NoteQmdDrain(const char* origin, DrainBound bound, u64 bytes, u64 ns) {
    Add(Key::QmdDrains, 1);
    Add(Key::QmdDrainNs, ns);
    Add(Key::QmdDrainBytes, bytes);
    Add(bound == DrainBound::Bounded   ? Key::QmdDrainBounded
        : bound == DrainBound::Guessed ? Key::QmdDrainGuessed
                                       : Key::QmdDrainWildcard,
        1);
    std::scoped_lock lock{qmd_mutex};
    const auto it = std::ranges::find_if(qmd_entries, [&](const QmdDrainEntry& entry) {
        return entry.origin == origin && entry.bound == bound;
    });
    if (it != qmd_entries.end()) {
        ++it->count;
        it->bytes += bytes;
        it->ns += ns;
    } else if (qmd_entries.size() < MaxQmdEntries) {
        qmd_entries.push_back({origin, bound, 1, bytes, ns});
    }
}

void Frame(fmt::memory_buffer* line, u64 present) {
    static const std::vector<std::string> names = KeyNames();
    static std::vector<u64> last(names.size());
    static std::vector<SiteTotals> summary_last(MaxSites);
    static std::vector<u64> marks_last(MaxMarkSites + 1);
    static std::array<u64, NumKeys> keys_last{};
    static u64 frames = 0;
    const std::vector<u64> now = Values(names.size());
    if (line == nullptr) {
        static const bool reported = [] {
            // The dlpages tripwire's probes read gap_probe_on, set at static initialization.
            if (gap_probe_on != On()) {
                LOG_ERROR(HW_GPU, "dlpages tripwire: probes off while the census is on");
            } else if (gap_probe_on) {
                LOG_INFO(HW_GPU, "dlpages tripwire: probes on");
            }
            return true;
        }();
        (void)reported;
        last = now;
        summary_last = SiteValues();
        marks_last = MarkValues();
        keys_last = KeyValues();
        {
            std::scoped_lock lock{mark_mutex};
            readback_ranges.clear();
            cpu_read_marks.clear();
            writer_marks.clear();
            writer_marks_dropped_bytes = 0;
        }
        {
            std::scoped_lock lock{alias_mutex};
            alias_entries.clear();
        }
        {
            std::scoped_lock lock{qmd_mutex};
            qmd_entries.clear();
        }
        {
            std::scoped_lock lock{rtclip_mutex};
            rtclip_entries.clear();
        }
        {
            std::scoped_lock lock{gap_mutex};
            gap_readers.clear();
        }
        frames = 0;
        return;
    }
    for (size_t i = 0; i < names.size(); ++i) {
        fmt::format_to(std::back_inserter(*line), " {}={}", names[i], now[i] - last[i]);
    }
    last = now;
    if (++frames == SummaryFrames) {
        std::vector<SiteTotals> totals = SiteValues();
        std::vector<u64> marks = MarkValues();
        const std::array<u64, NumKeys> keys = KeyValues();
        PrintSummary(totals, summary_last, marks, marks_last, keys, keys_last, present, frames);
        summary_last = std::move(totals);
        marks_last = std::move(marks);
        keys_last = keys;
        frames = 0;
    }
}

} // namespace VideoCommon::GpuCensus
