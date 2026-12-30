// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <utility>

#include "common/common_types.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/nx2_sched_class.h"
#include "common/scratch_buffer.h"
#include "common/spin_recursive_mutex.h"
#include "video_core/nx2_switches.h"

// Per-frame renderer counters for the EDEN_NX2_PERF_TRIGGER measurement window. They only count
// while that variable is set (one predictable branch otherwise); the guest present path reads
// them and prints `nx2perf frame` lines inside the window. Draws always count, for the
// EDEN_NX2_STATS_PRESENTS summaries.
namespace VideoCommon::Nx2Perf {

/// The list is nx2_perf_counters.inc.
enum class Counter : u32 {
#define X(name, text) name,
#include "video_core/nx2_perf_counters.inc"
#undef X
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Counter::Count)> counter_names{
#define X(name, text) text,
#include "video_core/nx2_perf_counters.inc"
#undef X
};
inline const bool enabled = std::getenv("EDEN_NX2_PERF_TRIGGER") != nullptr;

/// EDEN_NX2_DRAWPREP_STATS=1 with the perf trigger: the Dp* counters. Some compare bytes and cost
/// GPU-thread time, so measured A/B runs leave them off.
inline bool DrawPrepStats() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_DRAWPREP_STATS");
        return enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

struct Counters {
    std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> values{};
    std::array<std::atomic<u64>, static_cast<size_t>(BreakReason::Count)> break_requests{};
    std::array<std::atomic<u64>, static_cast<size_t>(BreakReason::Count)> break_ends{};
};

inline Counters counters;

static_assert(counter_names.back() != nullptr, "every counter needs a name");

/// D3.2 census from boot: these counters summed since start (`nx2census` lines on stderr every
/// 600 presents and at exit, with the perf trigger set), no measurement window needed.
inline constexpr std::array census_counters{
    Counter::LegacyGpuWriteStorage,
    Counter::LegacyGpuWriteMultiRange,
    Counter::LegacyGpuWriteTexel,
    Counter::LegacyGpuWriteTfb,
    Counter::LegacyGpuWriteObtain,
    Counter::LegacyGpuWriteDma,
    Counter::LegacyGpuWriteQuery,
    Counter::LegacyGpuWriteBytes,
    Counter::DirectQueryCopies,
    Counter::FirstDemoteRoSync,
    Counter::FirstDemoteWriterSync,
    Counter::FirstDemoteLegacyWrite,
    Counter::FirstDemoteAlias,
    Counter::FirstDemoteMarkWritten,
    Counter::FirstDemoteRFault,
    Counter::FirstDemoteHostR,
    Counter::FirstDemoteLease,
    Counter::FirstDemoteR1,
    Counter::FirstDemoteLateRoSync,
    Counter::FirstDemoteLateWriterSync,
    Counter::FirstDemoteLateLegacyWrite,
    Counter::FirstDemoteLateAlias,
    Counter::FirstDemoteLateMarkWritten,
    Counter::FirstDemoteLateRFault,
    Counter::FirstDemoteLateHostR,
    Counter::FirstDemoteLateLease,
    Counter::FirstDemoteLateR1,
    Counter::SparseLockDrops,
    Counter::SparseWaitDrops,
};
/// Counters of the 11-30 fork fixes, summed from boot: their own `nx2census_fix` line beside the
/// `nx2census` one. Fault paths (all but sw_blit_fallback, which counts every software 2D blit)
/// are expected at 0 or near it in steady state.
inline constexpr std::array fix_census_counters{
    Counter::DirtyCollectSplit, Counter::CpuWriteRemarked, Counter::BufferScrubOther,
    Counter::DescRingGuardWaits, Counter::SwBlitFallback, Counter::SwBlitRefused,
    Counter::PipeTransitionMiss, Counter::PipeTransitionEvict,
    Counter::ScratchMaps, Counter::ScratchMaps64m,
};
inline void PrintCensusLine(const char* prefix, const char* when, unsigned long long present,
                            std::span<const Counter> list) {
    char line[2048];
    int at = std::snprintf(line, sizeof(line), "%s %s present=%llu", prefix, when, present);
    for (const Counter counter : list) {
        if (at < 0 || static_cast<size_t>(at) >= sizeof(line)) {
            break;
        }
        at += std::snprintf(line + at, sizeof(line) - at, " %s=%llu",
                            counter_names[static_cast<size_t>(counter)],
                            static_cast<unsigned long long>(
                                counters.values[static_cast<size_t>(counter)].load(
                                    std::memory_order_relaxed)));
    }
    if (at > 0 && static_cast<size_t>(at) < sizeof(line)) {
        // Through the logger (whole lines): raw stderr writes got spliced into log lines that
        // other threads write in pieces (log triage then saw new patterns).
        LOG_INFO(HW_GPU, "{}", std::string_view{line, static_cast<size_t>(at)});
    }
}
inline void PrintCensus(const char* when, unsigned long long present) {
    if (!enabled) {
        return;
    }
    PrintCensusLine("nx2census", when, present, census_counters);
    counters.values[static_cast<size_t>(Counter::ScratchMaps)].store(
        Common::ScratchDetail::maps.load(std::memory_order_relaxed), std::memory_order_relaxed);
    counters.values[static_cast<size_t>(Counter::ScratchMaps64m)].store(
        Common::ScratchDetail::maps_over_64m.load(std::memory_order_relaxed),
        std::memory_order_relaxed);
    PrintCensusLine("nx2census_fix", when, present, fix_census_counters);
}
struct CensusAtExit {
    ~CensusAtExit() {
        PrintCensus("exit", 0);
    }
};
inline CensusAtExit census_at_exit; ///< After `counters`: destroyed before them

/// Innermost BreakSite scope of this thread; Counter::Count when there is none.
inline thread_local Counter break_site = Counter::Count;

/// Attributes the render passes ended inside it to `site`.
struct BreakSite {
    explicit BreakSite(Counter site) : previous{break_site} {
        break_site = site;
    }
    ~BreakSite() {
        break_site = previous;
    }
    BreakSite(const BreakSite&) = delete;
    BreakSite& operator=(const BreakSite&) = delete;
    Counter previous;
};

/// What a buffer readback is for, set around the callers that read GPU-written memory back.
enum class ReadbackSite : u32 { Indirect, Dma, Invalidate, Other };

/// How a readback met the GPU work that produced its bytes.
enum class ReadbackWait : u32 { Free, Wait, Flush };

/// Innermost ReadbackSiteScope of this thread.
inline thread_local ReadbackSite readback_site = ReadbackSite::Other;

struct ReadbackSiteScope {
    explicit ReadbackSiteScope(ReadbackSite site) : previous{readback_site} {
        readback_site = site;
    }
    ~ReadbackSiteScope() {
        readback_site = previous;
    }
    ReadbackSiteScope(const ReadbackSiteScope&) = delete;
    ReadbackSiteScope& operator=(const ReadbackSiteScope&) = delete;
    ReadbackSite previous;
};

static_assert(static_cast<u32>(Counter::RbOtherFlush) - static_cast<u32>(Counter::RbIndirectFree) ==
              static_cast<u32>(ReadbackSite::Other) * 3 + static_cast<u32>(ReadbackWait::Flush));
static_assert(static_cast<u32>(Counter::InpassOther) - static_cast<u32>(Counter::InpassUboGfx) + 1 ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::ReorderUboGfx) - static_cast<u32>(Counter::InpassUboGfx) ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::CcUpBytesOther) - static_cast<u32>(Counter::CcUpBytesUboGfx) +
                  1 ==
              static_cast<u32>(UploadSite::Count));
/// copycensus: `bytes` of a buffer cache upload, by the innermost UploadSite (cc_up_bytes_*).
inline void AddUploadSiteBytes(u64 bytes) {
    if (enabled) {
        counters.values[static_cast<size_t>(Counter::CcUpBytesUboGfx) +
                        static_cast<size_t>(upload_site)]
            .fetch_add(bytes, std::memory_order_relaxed);
    }
}

/// Why a buffer upload that ended a render pass had no shadow snapshot (TryShadowBinding's
/// refusal for an overlapping range), or that the question did not apply.
enum class UploadBreakWhy : u8 {
    TooLarge,     ///< over the shadow cap (UMA_SHADOW_MAX_BYTES)
    GpuWritten,   ///< GPU-written bytes, or GPU data still pending, in the range
    NotReadOnly,  ///< the binding, or another one of the draw aliasing it, is written
    PartialDirty, ///< not every page of the binding CPU-dirty
    ShadowOff,    ///< shadow binds switched off
    NoShadow,     ///< a cache sync upload with no shadow try for its range (a site without one)
    Other,        ///< a copy outside the sync uploads (images, inline index, joins, snapshots)
    Unnoted,      ///< no UploadBreakNote: a barrier or a copy that noted nothing
    Count,
};
/// Why it was not recorded in the upload command buffer instead (CanReorderUpload, CopyBuffer).
enum class UploadReorderFail : u8 {
    Busy,      ///< a recorded use of the range may still run
    Pending,   ///< a transfer into the range is pending (one in the main command buffer)
    Off,       ///< buffer reordering switched off
    NotStream, ///< allowed, but the staging is not in the stream buffer
    NotTried,  ///< the caller does not reorder
    Count,
};
static_assert(static_cast<u32>(Counter::UploadBreakSiteOther) -
                  static_cast<u32>(Counter::UploadBreakSiteUboGfx) + 1 ==
              static_cast<u32>(UploadSite::Count));
/// The upload a render pass end with BreakReason::Upload is for, while active (perf mode only).
struct UploadBreakNote {
    u64 bytes = ~u64{};
    u64 addr = 0;
    UploadBreakWhy why = UploadBreakWhy::Other;
    UploadReorderFail reorder = UploadReorderFail::NotTried;
    bool texture = false;
    bool active = false;
};
inline thread_local UploadBreakNote upload_break_note{};

/// Notes `note` for the pass ends inside it (perf mode, `on`), restoring the outer one after.
struct UploadBreakScope {
    explicit UploadBreakScope(const UploadBreakNote& note, bool on_ = true) {
        if (enabled && on_) {
            previous = upload_break_note;
            upload_break_note = note;
            upload_break_note.active = true;
            on = true;
        }
    }
    ~UploadBreakScope() {
        if (on) {
            upload_break_note = previous;
        }
    }
    UploadBreakScope(const UploadBreakScope&) = delete;
    UploadBreakScope& operator=(const UploadBreakScope&) = delete;
    UploadBreakNote previous{};
    bool on = false;
};

/// TryShadowBinding's last refusal on this thread, for the sync upload it leaves (perf mode only).
struct ShadowRefusal {
    u64 addr = 0;
    u64 size = 0;
    UploadBreakWhy why = UploadBreakWhy::NoShadow;
};
inline thread_local ShadowRefusal shadow_refusal{};
/// CanReorderUpload's last refusal on this thread, for the CopyBuffer after it (perf mode only).
inline thread_local UploadReorderFail reorder_refusal = UploadReorderFail::NotTried;

/// The shadow refusal over [addr, addr + size), NoShadow when there is none.
inline UploadBreakWhy ShadowRefusalFor(u64 addr, u64 size) {
    const ShadowRefusal& refusal = shadow_refusal;
    return refusal.size != 0 && refusal.addr < addr + size && addr < refusal.addr + refusal.size
               ? refusal.why
               : UploadBreakWhy::NoShadow;
}

inline thread_local bool t_xfer_used_big{};        ///< Used: the buffer is 16 MiB or larger
inline thread_local bool t_xfer_used_range_free{}; ///< Used: the range's own uses completed
inline thread_local bool t_xfer_lock_retried{};    ///< The cache locks were taken after a retry
inline thread_local u64 t_xfer_lock_spin_ns{};     ///< ns spent retrying the cache locks
inline thread_local bool t_xfer_lock_timed_out{};  ///< The cache-lock retry ran out of time
/// A read fault's ordered read follows a refusal for unsynced query results only (qrw_ordered_*).
inline thread_local bool t_query_refused_read{};
/// Perf trigger: the GPU back thread's entry batches run (GpuSplit::RunEntries calls), so
/// query reports can read the clock once per batch.
inline thread_local u32 t_entry_batch{};

/// CLOCK_MONOTONIC_RAW ns of the window's first present, 0 until the window begins. The PC
/// sampler starts from it.
inline std::atomic<u64> window_begin_ns{};
/// Same for the window's last present; the per-thread CPU time report waits for it.
inline std::atomic<u64> window_end_ns{};

// Identical straight-line increments in training, timing and sample boots.
using Common::SchedClass::CohSite;
template <CohSite site>
inline void CountCohSite(u64 work = 0, u64 extent = 0) noexcept {
    auto& row = Common::SchedClass::t_coh_site<site>;
    ++row.calls;
    row.work += work;
    row.extent += extent;
}

/// Raises a per-frame maximum counter (the frame report starts it over).
inline void RaiseMax(Counter counter, u64 value) {
    auto& max = counters.values[static_cast<size_t>(counter)];
    u64 seen = max.load(std::memory_order_relaxed);
    while (value > seen && !max.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

/// EDEN_NX2_FRONT_TRIMS_CHECK=1: with a worker, a launch descriptor read that took the grid
/// natively (the QMD grid trim) is read again drained, as without the trim, and compared: every byte but the
/// grid words, and the grid's source (indirect for a GPU copy, or direct with the copied
/// dimensions when it wrote guest memory directly; else the inline dimensions read). The copy's
/// back packet poisons the grid words before it copies (0xdead0000 each: an empty grid when
/// masked), so a copy that wrote nothing can't pass with an equal earlier grid. A failed copy
/// (not dispatched; its packet zeroes the words) is told apart. The first 8
/// mismatches are logged.
inline bool FrontTrimCheck() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FRONT_TRIMS_CHECK");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

inline void Add(Counter counter, u64 amount = 1) {
    if (enabled || counter == Counter::Draws) {
        counters.values[static_cast<size_t>(counter)].fetch_add(amount, std::memory_order_relaxed);
    }
}

/// Guest pointer memo: graphics configure's handle words (per stage, the last 4 KiB page) and the
/// TIC/TSC tables (per table, one entry per 4 KiB page) find the host pointer of their read
/// through a memo kept for one mapping generation (Tegra::MemoryManager::MemoRead, which falls
/// back to a plain read). EDEN_NX2_GUEST_PTR_MEMO=verify (diagnostic): both reads, compared, the
/// plain one used.
inline const bool guest_ptr_memo_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_GUEST_PTR_MEMO");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// EDEN_NX2_GUEST_PTR_MEMO=verify: logs the first 16 mismatches (first 8 bytes of each read).
inline void GuestPtrMemoMismatchLog(u64 gpu_addr, const char* what, u64 detail, u64 memo_bytes,
                                    u64 old_bytes) {
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "guest_ptr_memo mismatch at {:#x} ({} {}): memo {:#018x} read {:#018x}",
                  gpu_addr, what, detail, memo_bytes, old_bytes);
    }
}

/// Beside each TIC/TSC table an ID array indexed like it (DescriptorTable::ids) holds the image
/// view / sampler ID of each entry, read for an unchanged entry instead of a per-channel hash
/// map. EDEN_NX2_DESC_ID_CACHE=verify (diagnostic): the map (image_view_ids, sampler_ids) is kept
/// and used, the array compared with it on every read.
inline const bool desc_id_cache_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_DESC_ID_CACHE");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// EDEN_NX2_DESC_ID_CACHE=verify: logs the first 16 mismatches.
inline void DescIdCacheMismatchLog(const char* what, bool compute, u32 index, u64 table_addr,
                                   u32 map_id, u32 array_id) {
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU,
                  "desc_id_cache mismatch: {} compute={} index={} table={:#x} map={:#x} "
                  "array={:#x}",
                  what, compute, index, table_addr, map_id, array_id);
    }
}


/// Storage binding memo: per storage slot (graphics stage
/// or compute, and index) the previous bind's binding and direct decision are reused while
/// nothing they depend on changed. The pointer and size words are read each time as before (same
/// reader site, waits and SettleDeferredPointer); a bind with the same words and site fields
/// under the same memory manager and GPU mapping generation reuses the decoded binding
/// (BufferCache::StorageBufferBinding, ssbo_bind_memo_decode_hits); a resolve of the same binding
/// that went direct before, under unchanged GPU and device mapping generations and
/// direct_state_gen, binds direct again without TryDirectStorage (a written one asks
/// direct_image_conflict again; ssbo_bind_memo_hits / _misses). Legacy (demoted, shadow,
/// write-back) and deferred bindings are always resolved as before. A reused decision still
/// marks its window used (ssbo_bind_memo_touch); lease notes (DirectMemory::NoteGpuAccess) are
/// made as before. A slot whose decision memo had no hit in 64 of its own misses in a row
/// (another range or write flag, not direct, deferred, image conflict; not generation bumps)
/// keeps no memo (no decode or decision lookups or stores) for its next 64 resolves, doubled
/// up to 1024 while it does not hit in between (ssbo_bind_memo_backoff): always-demoted compute
/// slots never hit and are slower with it. EDEN_NX2_SSBO_BIND_MEMO=verify (diagnostic): the old
/// path is taken and the reused binding / decision compared with it (ssbo_bind_memo_mismatch,
/// the first 16 logged), backoff counted but not applied (ssbo_bind_memo_backoff_lost: the hits
/// it would have cost).
inline const bool ssbo_bind_memo_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_SSBO_BIND_MEMO");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// Sync fast path: TryShadowBinding asks the book before the busy test, and a range that lacks nothing is not synchronized.
/// EDEN_NX2_SYNC_FAST=verify (diagnostic): the old paths, each fast verdict checked against them
/// (the first 16 failures logged).
inline const bool sync_fast_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_SYNC_FAST");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// EDEN_NX2_SYNC_FAST=verify: a fast verdict the old path contradicted (the first 16 logged).
inline void SyncFastVerifyFail(const char* what, u64 addr, u64 size) {
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "sync_fast verify: {} at {:#x}+{:#x}", what, addr, size);
    }
}

/// EDEN_NX2_WAKE_STAMPS=1 with the perf trigger (diagnostic): a guest thread's hand-off to a
/// core, in five cntvct_el0 stamps: (a) it is made runnable from a wait (KThread::SetState, where
/// the frame timeline's READY segment starts), (b) the first PhysicalCore::Interrupt of its core
/// since the core last noticed one, (c) the core notices it (Idle's return after the wait or
/// spin, else CpuManager::HandleInterrupt), (d) that core's scheduler switches to the thread
/// (KScheduler::SwitchThread), (e) the next guest entry there (before hv_vcpu_run). Split by the
/// core's state at (b): wait (blocked in Idle), spin (in the idle poll), kick
/// (running a guest thread: it must leave the guest), other (in host code). A sample is dropped
/// unless a <= b <= c <= d (the interrupt came after the thread was readied), when the core
/// switches to its idle thread first, or enters the guest without a switch. One line per
/// `nx2perf frame` line, right after it:
///   nx2wake present=<p> ab=<phase> <state>_<interval>=<lt1>,<1-2>,<2-4>,<4-8>,<8-16>,<16-32>,
///   <ge32>,<sum_ns> ...
/// for every state (wait, spin, kick, other) and interval (rdy_irq a-b, irq_wake b-c, wake_pick
/// c-d, pick_run d-e, total a-e): counts in those us buckets and the sum in ns. Also the blocking
/// host waits outside the guest cores (HostWait: the GPU thread's queue pop and semaphore park, the
/// split back thread's sleep, the GPU thread's ring sleep, a guest core's wait for its pushed
/// command, the Vulkan worker, the fencing thread): the hw_<site>_* counters of the frame line
/// and, with EDEN_NX2_FRAME_TIMELINE, HostWake records (tools/nx2/frame_timeline.py --classify).
inline const bool wake_stamps = [] {
#if defined(__aarch64__)
    const char* const value = std::getenv("EDEN_NX2_WAKE_STAMPS");
    return enabled && value != nullptr && value[0] == '1';
#else
    return false;
#endif
}();

inline u64 WakeStamp() {
    u64 ticks = 0;
#if defined(__aarch64__)
    asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
#endif
    return ticks;
}

enum WakeState : u32 { WakeWait, WakeSpin, WakeKick, WakeOther, WakeStates };
inline constexpr std::array<const char*, WakeStates> wake_state_names{"wait", "spin", "kick",
                                                                      "other"};
inline constexpr std::array<const char*, 5> wake_interval_names{"rdy_irq", "irq_wake",
                                                                "wake_pick", "pick_run", "total"};
/// [state][interval][bucket 0-6, 7: sum in ns], since the last nx2wake line.
inline std::array<std::array<std::array<std::atomic<u64>, 8>, 5>, WakeStates> wake_hist{};

/// The core host thread's pending hand-off: stamps (b) to (d), 0 not yet; (a) is taken at (d).
struct WakePending {
    u64 ready;
    u64 interrupt;
    u64 noticed;
    u64 pick;
    u32 state;
};
inline thread_local WakePending t_wake{};

/// This host thread's t_wake (core code runs on fibers: Common::FiberSafeTls).
inline WakePending& CurrentWake() {
    return *Common::FiberSafeTls([] { return &t_wake; });
}

/// WakeStamp ticks in ns.
inline u64 WakeNs(u64 ticks) {
    static const u64 frequency = [] {
        u64 value = 1;
#if defined(__aarch64__)
        asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
#endif
        return value;
    }();
    return static_cast<u64>(static_cast<unsigned __int128>(ticks) * 1'000'000'000ULL / frequency);
}

inline void WakeInterval(u32 state, u32 interval, u64 ticks) {
    const u64 ns = WakeNs(ticks);
    const u64 bucket = (std::min<u64>)(std::bit_width(ns / 1000), 6);
    auto& hist = wake_hist[state][interval];
    hist[bucket].fetch_add(1, std::memory_order_relaxed);
    hist[7].fetch_add(ns, std::memory_order_relaxed);
}

/// Guest entry on a core host thread (with wake_stamps): reports its pending hand-off.
inline void WakeGuestEntry() {
    WakePending& wake = CurrentWake();
    if (wake.interrupt == 0) {
        return;
    }
    const u64 now = WakeStamp();
    if (wake.pick != 0 && wake.ready != 0 && wake.ready <= wake.interrupt &&
        wake.interrupt <= wake.noticed && wake.noticed <= wake.pick && wake.pick <= now) {
        WakeInterval(wake.state, 0, wake.interrupt - wake.ready);
        WakeInterval(wake.state, 1, wake.noticed - wake.interrupt);
        WakeInterval(wake.state, 2, wake.pick - wake.noticed);
        WakeInterval(wake.state, 3, now - wake.pick);
        WakeInterval(wake.state, 4, now - wake.ready);
    }
    wake = {};
}

/// Present thread: writes the frame's nx2wake line (`print`) and starts over.
inline void WakeFrameLine(unsigned long long present, unsigned phase, bool print) {
    char line[4096];
    int at = std::snprintf(line, sizeof(line), "nx2wake present=%llu ab=%u", present, phase);
    for (u32 state = 0; state < WakeStates; ++state) {
        for (u32 interval = 0; interval < wake_interval_names.size(); ++interval) {
            auto& hist = wake_hist[state][interval];
            for (u32 i = 0; i < hist.size(); ++i) {
                const u64 value = hist[i].exchange(0, std::memory_order_relaxed);
                if (at <= 0 || static_cast<size_t>(at) >= sizeof(line)) {
                    continue;
                }
                const auto number = static_cast<unsigned long long>(value);
                at += i == 0 ? std::snprintf(line + at, sizeof(line) - at, " %s_%s=%llu",
                                             wake_state_names[state],
                                             wake_interval_names[interval], number)
                             : std::snprintf(line + at, sizeof(line) - at, ",%llu", number);
            }
        }
    }
    if (print && at > 0 && static_cast<size_t>(at) + 1 < sizeof(line)) {
        line[at++] = '\n';
        std::fwrite(line, 1, static_cast<size_t>(at), stderr); // one write per line
    }
}

/// EDEN_NX2_WAKE_STAMPS: blocking host waits outside the guest cores, by site (the Hw* counters,
/// HostWaitCounters per site in this order, and the frame timeline's HostWake records). The
/// waiter clears its site's notify stamp and stamps the wait's start (HostWaitBegin) before its
/// last look at the condition, and keeps that start only when the condition is still unmet; the
/// notifier, after it made the condition true and just before its notify, publishes its stamp
/// into the cleared slot (HostWaitNotify: the first since the clear wins); the waiter, running
/// again, takes that stamp (HostWaitEnd). A guest core's wait for its pushed command (PushSync)
/// has several waiters at once, each on its own fence: its stamps are per fence
/// (PushSyncNotify, PushSyncNotifyStamp) instead of the site's slot.
enum class HostWait : u32 {
    GpuPop,     ///< GPU thread: the command queue pop (PushCommand notifies)
    GpuPark,    ///< GPU thread: channels suspended, Nx2SemaphoreWaiters::WaitForWake (Wake)
    BackSleep,  ///< split back thread: nothing published (Publish, Kick)
    FrontSpace, ///< GPU thread: no ring space or target, GpuSplit::WaitForConsumed (StoreConsumed)
    PushSync,   ///< guest core: its blocking command pushed to the GPU thread (SignalCommand)
    VkWorker,   ///< Vulkan worker: no chunk queued (DispatchWork)
    FenceWait,  ///< fencing thread: no fence queued (SignalFence)
    Count,
};
inline constexpr u32 HostWaitCounters = 10;
static_assert(static_cast<u32>(Counter::HwFenceWaitNotifyNs) + 1 -
                  static_cast<u32>(Counter::HwGpuPopWaits) ==
              static_cast<u32>(HostWait::Count) * HostWaitCounters);

/// The notifier's stamp per site (0: none since the waiter cleared it). PushSync uses
/// push_sync_notify instead.
inline std::array<std::atomic<u64>, static_cast<size_t>(HostWait::Count)> host_wait_notify{};

/// Notifier, after it made the condition true and just before its notify (with wake_stamps):
/// publishes its stamp unless another notifier's is there since the waiter cleared the slot.
inline void HostWaitNotify(HostWait site) {
    u64 expected = 0;
    host_wait_notify[static_cast<size_t>(site)].compare_exchange_strong(
        expected, WakeStamp(), std::memory_order_seq_cst, std::memory_order_relaxed);
}

/// Waiter, before its last look at the condition (with wake_stamps): clears the site's stamp and
/// returns the wait's start for HostWaitEnd (the caller drops it when the condition is met). The
/// fence orders the clear before that look: a notifier that makes the condition true after it
/// stamps after the clear.
inline u64 HostWaitBegin(HostWait site) {
    host_wait_notify[static_cast<size_t>(site)].store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return WakeStamp();
}

/// Waiter, running again after the wait HostWaitBegin started at `begin`, with the notifier's
/// stamp `notify` (0: none): its count, its blocked time's bucket and, after a notify stamped
/// since `begin`, the notify-to-running time.
inline void HostWaitEnd(HostWait site, u64 begin, u64 notify) {
    const u64 now = WakeStamp();
    const u64 blocked_ns = WakeNs(now - begin);
    const u32 first = static_cast<u32>(Counter::HwGpuPopWaits) +
                      static_cast<u32>(site) * HostWaitCounters;
    const u64 us = blocked_ns / 1000;
    const u32 bucket = us < 5     ? 1
                       : us < 10  ? 2
                       : us < 20  ? 3
                       : us < 50  ? 4
                       : us < 100 ? 5
                       : us < 250 ? 6
                                  : 7;
    Add(static_cast<Counter>(first));
    Add(static_cast<Counter>(first + bucket));
    u64 notify_ns = 0;
    if (notify != 0 && notify >= begin && notify <= now) {
        notify_ns = WakeNs(now - notify);
        Add(static_cast<Counter>(first + 8));
        Add(static_cast<Counter>(first + 9), notify_ns);
    }
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::HostWake, static_cast<u64>(site),
                                  blocked_ns, (std::min<u64>)(notify_ns, 0xFFFF'FFFFULL));
}

/// The same with the site's own stamp (all sites but PushSync), taken and cleared.
inline void HostWaitEnd(HostWait site, u64 begin) {
    HostWaitEnd(site, begin,
                host_wait_notify[static_cast<size_t>(site)].exchange(0, std::memory_order_relaxed));
}

/// PushSync: the notify stamps per fence, in a ring indexed by fence & mask (more than the guest
/// cores that can wait at once). An entry's fence is stored after its stamp, and read before
/// and after it, so a waiter takes only its own fence's stamp.
struct PushSyncStamp {
    std::atomic<u64> fence{};
    std::atomic<u64> stamp{};
};
inline constexpr u64 PushSyncRingMask = 63;
inline std::array<PushSyncStamp, PushSyncRingMask + 1> push_sync_notify{};

/// SignalCommand, after it stored the signaled fence and just before its notify (wake_stamps).
inline void PushSyncNotify(u64 fence) {
    auto& entry = push_sync_notify[fence & PushSyncRingMask];
    entry.fence.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    entry.stamp.store(WakeStamp(), std::memory_order_relaxed);
    entry.fence.store(fence, std::memory_order_release);
}

/// A guest core that waited for `fence`, running again: that fence's notify stamp (0: none, or
/// the entry is another fence's by now).
inline u64 PushSyncNotifyStamp(u64 fence) {
    const auto& entry = push_sync_notify[fence & PushSyncRingMask];
    if (entry.fence.load(std::memory_order_acquire) != fence) {
        return 0;
    }
    const u64 stamp = entry.stamp.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return entry.fence.load(std::memory_order_relaxed) == fence ? stamp : 0;
}

/// P1 wake: the tick waits' sites, each with WakeSiteCounters counters from WkGuestWaits.
enum class WakeSite : u32 {
    Guest,   ///< DirectMemory::WaitTickFromGuest (a guest fault on GPU-owned memory)
    Retire,  ///< DirectMemory::WaitBacking (a new mapping over in-flight GPU work)
    Front,   ///< DirectMemory::WaitTickFromFront (draw prep front read)
    Read,    ///< RasterizerVulkan::WaitReadTick (bounded guest buffer read)
    Release, ///< DirectMemory::ReleaserLoop (lease release after GPU completion)
    Count,
};
inline constexpr u32 WakeSiteCounters = 12;
static_assert(static_cast<u32>(Counter::WkFaultDone) - static_cast<u32>(Counter::WkGuestWaits) ==
              static_cast<u32>(WakeSite::Count) * WakeSiteCounters);

/// Counter `offset` of `site`'s block: 0 waits, 1 rounds, 2 lag samples, 3 lag ns, 4-11 the lag
/// buckets (WakeLag).
inline Counter WakeCounter(WakeSite site, u32 offset) {
    return static_cast<Counter>(static_cast<u32>(Counter::WkGuestWaits) +
                                static_cast<u32>(site) * WakeSiteCounters + offset);
}

/// One sleep round of a wait at `site` (`rounds` before it: the first also counts the wait).
inline void WakeRound(WakeSite site, u32 rounds) {
    if (rounds == 0) {
        Add(WakeCounter(site, 0));
    }
    Add(WakeCounter(site, 1));
}

/// One lag sample of `site`, in buckets below 2, 5, 10, 20, 40, 80, 160 us and the rest.
inline void WakeLag(WakeSite site, u64 ns) {
    const u64 us = ns / 1000;
    const u32 bucket = us < 2     ? 0
                       : us < 5   ? 1
                       : us < 10  ? 2
                       : us < 20  ? 3
                       : us < 40  ? 4
                       : us < 80  ? 5
                       : us < 160 ? 6
                                  : 7;
    Add(WakeCounter(site, 2));
    Add(WakeCounter(site, 3), ns);
    Add(WakeCounter(site, 4 + bucket));
}

/// WakeStamp stamps of tick events by tick & TickStampMask (written only with `enabled`):
/// submissions (MasterSemaphore::NextTick) and completions as the pump or the
/// EDEN_NX2_WAKE_STAMPS observer saw them. An entry's tick is stored after its stamp and read
/// before and after it, as push_sync_notify's.
struct TickStamp {
    std::atomic<u64> tick{};
    std::atomic<u64> stamp{};
};
inline constexpr u64 TickStampMask = 255;
using TickStamps = std::array<TickStamp, TickStampMask + 1>;
inline TickStamps submit_stamps{};
inline TickStamps complete_stamps{};

inline void StampTick(TickStamps& ring, u64 tick, u64 stamp) {
    auto& entry = ring[tick & TickStampMask];
    entry.tick.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    entry.stamp.store(stamp, std::memory_order_relaxed);
    entry.tick.store(tick, std::memory_order_release);
}

/// `tick`'s stamp in `ring` (0: none, or the entry is another tick's by now).
inline u64 TickStampOf(const TickStamps& ring, u64 tick) {
    const auto& entry = ring[tick & TickStampMask];
    if (tick == 0 || entry.tick.load(std::memory_order_acquire) != tick) {
        return 0;
    }
    const u64 stamp = entry.stamp.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return entry.tick.load(std::memory_order_relaxed) == tick ? stamp : 0;
}

/// A lag sample of `site` from `tick`'s stamp in `ring` to now (none without a stamp).
inline void WakeLagSince(WakeSite site, const TickStamps& ring, u64 tick) {
    const u64 stamp = TickStampOf(ring, tick);
    const u64 now = WakeStamp();
    if (stamp != 0 && now >= stamp) {
        WakeLag(site, WakeNs(now - stamp));
    }
}

/// A wait returned for a read of `tick`'s work: RecordedTick(tick) must be at or below the GPU
/// tick by now (logged the first times; read before `recorded <= gpu`).
inline void WakeReadCheck(u64 recorded, u64 gpu, u64 tick, const char* site) {
    if (recorded <= gpu) [[likely]] {
        return;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_ERROR(HW_GPU, "wake: {} read before recorded <= gpu: tick {} recorded {} gpu {}",
                  site, tick, recorded, gpu);
    }
}

/// Adds the nanoseconds of its lifetime to `counter` when `on`.
struct ScopedNs {
    ScopedNs(Counter counter_, bool on_) : counter{counter_}, on{on_} {
        if (on) {
            start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedNs() {
        if (on) {
            Add(counter, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()));
        }
    }
    ScopedNs(const ScopedNs&) = delete;
    ScopedNs& operator=(const ScopedNs&) = delete;
    Counter counter;
    bool on;
    std::chrono::steady_clock::time_point start{};
};

/// Adds the microseconds of its lifetime to `counter` (no clock reads outside perf mode).
struct ScopedUs {
    explicit ScopedUs(Counter counter_) : counter{counter_} {
        if (enabled) {
            start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedUs() {
        if (enabled) {
            Add(counter, static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()));
        }
    }
    ScopedUs(const ScopedUs&) = delete;
    ScopedUs& operator=(const ScopedUs&) = delete;
    Counter counter;
    std::chrono::steady_clock::time_point start{};
};
/// What a host wait for the GPU timeline on the back is for (back_wait_*, BackWaitBufferN order).
enum class HostWaitClass : u8 { Buffer, Query, OrderedRead, Other, Count };
static_assert(static_cast<u32>(Counter::BackWaitOtherUs) + 1 -
                  static_cast<u32>(Counter::BackWaitBufferN) ==
              static_cast<u32>(HostWaitClass::Count) * 2);

/// Outermost HostWaitClassScope of this thread (EDEN_NX2_DRAWPREP_STATS only).
inline thread_local HostWaitClass host_wait_class = HostWaitClass::Other;

/// Tags the host GPU waits inside it with `wait_class` unless an outer scope tagged them already
/// (an ordered read's buffer downloads count as the ordered read). No-op without the stats.
struct HostWaitClassScope {
    explicit HostWaitClassScope(HostWaitClass wait_class) {
        if (DrawPrepStats() && host_wait_class == HostWaitClass::Other) [[unlikely]] {
            active = true;
            host_wait_class = wait_class;
        }
    }
    ~HostWaitClassScope() {
        if (active) [[unlikely]] {
            host_wait_class = HostWaitClass::Other;
        }
    }
    HostWaitClassScope(const HostWaitClassScope&) = delete;
    HostWaitClassScope& operator=(const HostWaitClassScope&) = delete;
    bool active = false;
};

/// A host wait for the GPU timeline on the GPU back thread blocked for `us` (the caller checks
/// DrawPrepStats and the thread).
inline void NoteBackHostWait(u64 us) {
    const u32 first = static_cast<u32>(Counter::BackWaitBufferN) +
                      static_cast<u32>(host_wait_class) * 2;
    Add(static_cast<Counter>(first));
    Add(static_cast<Counter>(first + 1), us);
}

/// Around a host wait for the GPU timeline where it blocks: counted (NoteBackHostWait) when on
/// the GPU back thread (`is_back_thread`, asked only with the stats).
struct BackHostWaitScope {
    explicit BackHostWaitScope(bool (*is_back_thread)()) {
        if (DrawPrepStats() && is_back_thread()) [[unlikely]] {
            on = true;
            start = std::chrono::steady_clock::now();
        }
    }
    ~BackHostWaitScope() {
        if (on) [[unlikely]] {
            NoteBackHostWait(static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - start)
                                                  .count()));
        }
    }
    BackHostWaitScope(const BackHostWaitScope&) = delete;
    BackHostWaitScope& operator=(const BackHostWaitScope&) = delete;
    bool on = false;
    std::chrono::steady_clock::time_point start{};
};

// Nx2Direct::Pages::Source order (Source::RoSync = 1 is the first).
static_assert(static_cast<u32>(Counter::FirstDemoteR1) -
                  static_cast<u32>(Counter::FirstDemoteRoSync) ==
              8);
static_assert(static_cast<u32>(Counter::FirstDemoteLateR1) -
                  static_cast<u32>(Counter::FirstDemoteLateRoSync) ==
              8);

inline u64 CsNowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// A readback at `site` met its producing GPU work as `wait`.
inline void Readback(ReadbackSite site, ReadbackWait wait) {
    Add(static_cast<Counter>(static_cast<u32>(Counter::RbIndirectFree) +
                             static_cast<u32>(site) * 3 + static_cast<u32>(wait)));
}

/// A buffer upload copy of `bytes` was recorded, into the upload command buffer when `reorder`.
inline void UploadCopy(bool reorder, u64 bytes) {
    if (!enabled) {
        return;
    }
    const auto first = static_cast<u32>(reorder ? Counter::ReorderUboGfx : Counter::InpassUboGfx);
    Add(static_cast<Counter>(first + static_cast<u32>(upload_site)));
    Add(reorder ? Counter::UploadReorder : Counter::UploadInpass);
    const Counter bucket = bytes <= 256     ? Counter::UpLe256
                           : bytes <= 1024  ? Counter::UpLe1K
                           : bytes <= 4096  ? Counter::UpLe4K
                           : bytes <= 16384 ? Counter::UpLe16K
                           : bytes <= 65536 ? Counter::UpLe64K
                                            : Counter::UpGt64K;
    Add(bucket);
}

/// Someone asked to leave the render pass (whether one was open or not).
inline void BreakRequest(BreakReason reason) {
    if (enabled) {
        counters.break_requests[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    }
}

/// A render pass ended for an upload: its site, size and why it was neither shadowed nor
/// reordered (UploadBreakNote), the first 16 logged.
inline void UploadBreak() {
    static constexpr std::array<const char*, static_cast<size_t>(UploadSite::Count)> site_names{
        "ubo_gfx", "ubo_compute", "ssbo_ro", "ssbo_rw", "texbuf", "vertex", "index", "inline",
        "indirect", "indirect_copy", "dma", "multirange", "overlap_join", "cached_write", "other",
    };
    static constexpr std::array<const char*, static_cast<size_t>(UploadBreakWhy::Count)>
        why_names{"too_large",    "gpu_written", "not_read_only", "partial_dirty",
                  "shadow_off",   "no_shadow",   "other",         "unnoted"};
    static constexpr std::array<const char*, static_cast<size_t>(UploadReorderFail::Count)>
        reorder_names{"busy", "pending", "off", "not_stream", "not_tried"};
    const UploadBreakNote& note = upload_break_note;
    const bool known = note.active && note.bytes != ~u64{};
    const UploadBreakWhy why = note.active ? note.why : UploadBreakWhy::Unnoted;
    const UploadReorderFail reorder = note.active ? note.reorder : UploadReorderFail::NotTried;
    Add(note.active && note.texture
            ? Counter::UploadBreakSiteTexture
            : static_cast<Counter>(static_cast<u32>(Counter::UploadBreakSiteUboGfx) +
                                   static_cast<u32>(upload_site)));
    static std::atomic<u32> logged{0};
    if (logged.load(std::memory_order_relaxed) < 16 &&
        logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_INFO(HW_GPU, "nx2 upload break: site={} bytes={} addr={:#x} why={} reorder={}",
                 note.active && note.texture ? "texture"
                                             : site_names[static_cast<size_t>(upload_site)],
                 known ? static_cast<s64>(note.bytes) : s64{-1}, note.addr,
                 why_names[static_cast<size_t>(why)], reorder_names[static_cast<size_t>(reorder)]);
    }
}

/// A render pass really ended.
inline void BreakEnd(BreakReason reason) {
    if (enabled) {
        if (reason == BreakReason::Upload) {
            UploadBreak();
        }
        counters.break_ends[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
        counters.values[static_cast<size_t>(Counter::RpEnd)].fetch_add(1, std::memory_order_relaxed);
        if (break_site != Counter::Count) {
            counters.values[static_cast<size_t>(break_site)].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

/// A render pass began on the framebuffer and area of the one that `reason` ended.
inline void SameAsPrevious(BreakReason reason) {
    Counter counter = Counter::SamePrevOther;
    switch (reason) {
    case BreakReason::Texture: counter = Counter::SamePrevTexture; break;
    case BreakReason::Readback: counter = Counter::SamePrevReadback; break;
    case BreakReason::Query: counter = Counter::SamePrevQuery; break;
    case BreakReason::Upload: counter = Counter::SamePrevUpload; break;
    case BreakReason::Clear: counter = Counter::SamePrevClear; break;
    default: break;
    }
    Add(Counter::RpSameAsPrev);
    Add(counter);
}

static_assert(static_cast<u32>(Counter::LcRoundOther) - static_cast<u32>(Counter::LcRoundUboGfx) +
                  1 ==
              static_cast<u32>(UploadSite::Count));
/// legacycost: a kick round (Hv::Vm::MarkCached took guest access away), by the upload site
/// (lc_round_*).
inline void LcRound() {
    Add(static_cast<Counter>(static_cast<u32>(Counter::LcRoundUboGfx) +
                             static_cast<u32>(upload_site)));
}

} // namespace VideoCommon::Nx2Perf
