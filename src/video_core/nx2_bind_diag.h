// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

// Bindings that silently read or write nothing: a shader that translated fine gets a null or
// cut-down buffer at run time (Ocarina's sky ambient atomics on a null buffer, its forward
// shaders' storage buffers sized from a word that is no size). Counted only on branches that
// were already rare (the null and failure paths) or taken anyway (a size cap that applies), with
// relaxed atomics. The first few of each kind log their details; `nx2diag summary` lines sum them
// every EDEN_NX2_DIAG_SECONDS (default 10) while new ones come in, and once at exit.
//
// The kinds below FirstGated are real problems and always count. The rest can be benign and
// repeat every frame (a size cap on every bind of a big buffer, an untracked access the backend
// still routes to a bound buffer, an optional slot left at address 0), so they count only with
// EDEN_NX2_DIAG=1; without it they log their first occurrence only.
//
// The same counters cover every other path that drops or substitutes guest work instead of failing
// loudly (a draw recorded with a pipeline that failed to build, a query the backend cannot count,
// a service command auto-stubbed, an ioctl answered with a fake success). Keyed kinds (NoteKey)
// also count per identity (a shader hash, a service command, an ioctl, a method) and log each
// identity's first occurrence once; the summary names the five most frequent identities.
//
// Summary line, only when a count changed since the previous one:
//   nx2diag summary frame=N [exit=1] name=total name=total{label=count,...} ...
namespace VideoCommon::Nx2Diag {

enum class Counter : u32 {
    NullSsboGraphics,  ///< Graphics storage binding: written null, unmapped, size 0, past the table
    NullSsboCompute,   ///< Compute storage binding: the same
    NullSsboWritten,   ///< Of those, bindings the shader writes or atomically updates
    NullUboGraphics,   ///< Graphics uniform buffer at an unmapped address
    NullUboCompute,    ///< Compute uniform buffer unmapped or of size 0
    LayoutOver4G,      ///< Storage mapping runs of 4 GiB or more (a u32 size would wrap)
    UntrackedShaders,  ///< Shaders with untracked global accesses no bound buffer can serve
    UntrackedStoreDraws,      ///< Draws storing through such pointers: the stores are dropped
    UntrackedStoreDispatches, ///< The same for dispatches
    SmallSsbo,         ///< Storage bindings smaller than the shader's constant offsets reach
    StaleSsbo,         ///< Bound far enough, but past the logical (synchronized) size
    /// EDEN_NX2_WRITE_BOUND_CHECK: compute bindings marked short of their size, read back
    WriteBoundChecked,
    WriteBoundOvershoot, ///< Of those, a write past the marked bytes (a wrong bound)
    // Work dropped or run differently than the guest asked.
    SkippedDraws,          ///< Draws not recorded (keyed by reason)
    PipelineFailedDraws,   ///< Draws skipped: their graphics pipeline failed to build (keyed by hash)
    PipelineFailedDispatches, ///< Dispatches skipped: their compute pipeline failed to build
    GraphicsRejected,      ///< Draws skipped: a stage's program failed to translate (keyed by program)
    ComputeGridLimitDrop,  ///< Dispatches dropped: grid beyond the host limits
    DescriptorRingFull,    ///< Descriptor updates dropped: the push ring was full
    SharedMemClampedDispatch, ///< Dispatches of a pipeline whose shared memory was cut to the host's
    SharedSpillSlotAlias,  ///< Dispatches with more workgroups than shared-spill slots (aliased)
    FirstWgUnsplitIndirect, ///< Indirect dispatches the first-workgroup split could not apply to
    FirstWgUnsplitAxis,    ///< Direct dispatches the split could not apply to (multi-axis grid)
    TopologySubstitutedDraw, ///< Draws whose guest topology the host draws as another one
    XfbRequestedUnavailable, ///< Draws with transform feedback on and no host extension
    ShaderDegraded,        ///< Shaders bound whose translation stubbed or dropped something
    QueryPayloadSubstituted, ///< Query reports without a host counter: payload 1 written (by type)
    QueryReportUnmapped,   ///< Query reports to an unmapped address: dropped
    QueryOpUnimpl,         ///< Query operations not implemented (by operation)
    CondModeUnknown,       ///< Render conditions with an unknown mode: drawn
    DmaMethodDropped,      ///< DMA engine methods not implemented (by method)
    UnboundSubchannelMethods, ///< Methods sent to a subchannel with no engine bound
    ParkedMethodsLost,     ///< Methods parked for an unbound subchannel and never replayed
    SemAcquireNotMet,      ///< Semaphore acquires that were not met (the wait is skipped)
    SemOpUnsupported,      ///< Compute semaphore operations not implemented
    GpuUnmappedRead,       ///< GPU reads of an unmapped GPU address (zeros)
    UnmappedDevRead,       ///< Device reads (calls) touching unmapped device memory (zeros)
    UnmappedDevReadBytes,  ///< Bytes of those unmapped (keyed by 1 MiB region)
    UnmappedDevWrite,      ///< Device writes (calls) touching unmapped device memory (dropped)
    UnmappedDevWriteBytes, ///< Bytes of those unmapped (keyed by 1 MiB region)
    TextureTopMipsDiscarded, ///< Images created without their largest mip levels
    SamplerReductionLost,  ///< Samplers whose min/max reduction the host lacks
    UnbackedWrites,        ///< Writes into an unbacked image (lost unless it is replaced first)
    SparseOom,             ///< Sparse image pages that could not be backed (out of memory)
    SparseWriteNotificationMissed, ///< Sparse writes the texture cache was not told of
    IpcAutoStubCalls,      ///< Service commands answered by the auto-stub (by service and command)
    IpcInvalidSession,     ///< Requests on a session without a handler: stubbed response
    ServicePlaceholderOpen, ///< Services opened as a placeholder (by name)
    NvIoctlFakeSuccess,    ///< nvdrv ioctls answered with success and no effect (by device, ioctl)
    TsgOperationFakeSuccess, ///< TSG ioctls answered with success and no effect (by ioctl)
    GpuEventWithoutProducer, ///< nvhost-gpu events handed out that nothing signals (by id)
    EventfdFakeSuccess,    ///< bsd eventfd calls answered with success and no effect
    ComputeRejected,       ///< Native compute dispatches dropped: the program failed to translate
    UnbuiltSkipPhantom,    ///< Draws dropped by async shader building while Z-pass counting: one
                           ///< phantom sample counted in their place
    UnbuiltSkipPhantomReports, ///< Z-pass reports whose value includes such phantom samples
    UnbuiltSkipReadback,   ///< Guest reads of an image a dropped draw targeted <= 2 frames before
    // Counted only with EDEN_NX2_DIAG=1 (see above).
    Clamp64M,          ///< Native storage binding cut to 64 MiB
    Clamp8M,           ///< Storage binding without a size word cut to 8 MiB
    ClampContinuous,   ///< Native storage binding cut where its device range ends
    NullSsboZero,      ///< Read-only storage binding whose pointer is 0 (an unused optional slot)
    UboNotEnabled,     ///< Compute uniform buffer the shader declares, disabled in the QMD
    UntrackedRouted,   ///< Shaders whose untracked accesses go to a bound buffer at run time
    UntrackedRoutedStores, ///< Draws and dispatches storing through such pointers
    WriteBoundUnknown, ///< Compute write bound unknown at the dispatch: the whole binding marked
    DirectWaitPusher,  ///< GPU-thread waits for direct GPU writes: DMA pusher command reads
    DirectWaitOther,   ///< GPU-thread waits for direct GPU writes: any other read
    DirectWrittenWhole, ///< Written direct bindings marked whole (no narrower written bound)
    DirectClampHost,   ///< Native storage binding cut where its host pages stop being consecutive
    Count,
};
inline constexpr u32 FirstGated = static_cast<u32>(Counter::Clamp64M);

inline constexpr std::array<const char*, static_cast<size_t>(Counter::Count)> names{
    "null_ssbo_gfx",    "null_ssbo_cs",     "null_ssbo_written", "null_ubo_gfx",
    "null_ubo_cs",      "layout_over_4g",   "untracked_shaders", "untracked_store_draws",
    "untracked_store_dispatches", "small_ssbo", "stale_ssbo", "write_bound_checked",
    "write_bound_overshoot",
    "skipped_draws", "pipeline_failed_draws", "pipeline_failed_dispatches", "graphics_rejected",
    "compute_grid_limit_drop", "descriptor_ring_full", "shared_mem_clamped_dispatch",
    "shared_spill_slot_alias_dispatch", "first_wg_unsplit_indirect", "first_wg_unsplit_axis",
    "topology_substituted_draw", "xfb_requested_unavailable", "shader_degraded",
    "query_payload_substituted", "query_report_unmapped", "query_op_unimpl", "cond_mode_unknown",
    "dma_method_dropped", "unbound_subchannel_methods_dropped", "parked_methods_lost",
    "sem_acquire_not_met", "sem_op_unsupported", "gpu_unmapped_read", "unmapped_dev_read",
    "unmapped_dev_read_bytes", "unmapped_dev_write", "unmapped_dev_write_bytes",
    "texture_top_mips_discarded", "sampler_reduction_lost", "unbacked_writes", "sparse_oom",
    "sparse_write_notification_missed", "ipc_auto_stub_calls", "ipc_invalid_session",
    "service_placeholder_open", "nv_ioctl_fake_success", "tsg_operation_fake_success",
    "gpu_event_without_producer", "eventfd_fake_success", "compute_rejected",
    "unbuilt_skip_phantom", "unbuilt_skip_phantom_reports", "unbuilt_skip_readback",
    "clamp_64m",       "clamp_8m",
    "clamp_contiguous", "null_ssbo_zero",   "ubo_not_enabled",   "untracked_routed",
    "untracked_routed_stores", "write_bound_unknown", "direct_wait_pusher", "direct_wait_other",
    "direct_written_whole", "direct_clamp_host",
};
static_assert(names.back() != nullptr, "a counter without a name");

/// Occurrences of each kind that log their details. small_ssbo and stale_ssbo count each pipeline
/// binding once (the pipeline keeps a reported bit), so they log more of them.
inline constexpr u64 DetailLines(size_t index) {
    return index == static_cast<size_t>(Counter::SmallSsbo) ||
                   index == static_cast<size_t>(Counter::StaleSsbo) ||
                   index == static_cast<size_t>(Counter::WriteBoundOvershoot) ||
                   index == static_cast<size_t>(Counter::WriteBoundUnknown)
               ? 64
               : 4;
}

inline const bool enabled = [] {
    const char* const value = std::getenv("EDEN_NX2_DIAG");
    return value && value[0] != '\0' && value[0] != '0';
}();

inline std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> counts{};
inline std::array<std::atomic<bool>, static_cast<size_t>(Counter::Count)> first_logged{};

/// Counts one occurrence. `detail` (returning std::string) is only called for the lines logged.
template <typename Detail>
inline void Note(Counter counter, Detail&& detail) {
    const size_t index = static_cast<size_t>(counter);
    if (index < FirstGated || enabled) {
        if (counts[index].fetch_add(1, std::memory_order_relaxed) < DetailLines(index)) {
            LOG_WARNING(HW_GPU, "nx2diag {}: {}", names[index], detail());
        }
        return;
    }
    if (!first_logged[index].load(std::memory_order_relaxed) &&
        !first_logged[index].exchange(true, std::memory_order_relaxed)) {
        LOG_WARNING(HW_GPU, "nx2diag {} (first; EDEN_NX2_DIAG=1 counts them): {}", names[index],
                    detail());
    }
}

/// Adds `amount` without a detail line (byte totals next to a call counter).
inline void Add(Counter counter, u64 amount) {
    counts[static_cast<size_t>(counter)].fetch_add(amount, std::memory_order_relaxed);
}

/// Per-identity counts of the keyed kinds: an open-addressed table per kind, claimed slot by slot
/// and never freed, so a repeat costs a hash, a few loads and an increment. Nothing waits: a full
/// table, or a probe reaching a slot another thread is still claiming, counts the total only.
inline constexpr size_t KeySlots = 128;
inline constexpr size_t LabelBytes = 48;
struct KeySlot {
    std::atomic<u8> state; ///< 0 free, 1 being claimed, 2 ready (key and label written)
    u64 key;
    std::atomic<u64> count;
    char label[LabelBytes];
};
inline std::array<std::array<KeySlot, KeySlots>, static_cast<size_t>(Counter::Count)> key_slots{};

/// The slot of `key` in `table`, claimed for it when new (`claimed` set; the caller writes
/// the label and publishes it), or null when the table is full or the probe meets a slot being
/// claimed.
inline KeySlot* FindKey(std::array<KeySlot, KeySlots>& table, u64 key, bool& claimed) {
    size_t pos = static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> 57) % KeySlots;
    for (size_t probe = 0; probe < KeySlots; ++probe, pos = (pos + 1) % KeySlots) {
        KeySlot& slot = table[pos];
        u8 state = slot.state.load(std::memory_order_acquire);
        if (state == 0) {
            if (slot.state.compare_exchange_strong(state, 1, std::memory_order_acquire)) {
                slot.key = key;
                claimed = true;
                return &slot;
            }
        }
        if (state == 1) {
            return nullptr;
        }
        if (slot.key == key) {
            return &slot;
        }
    }
    return nullptr;
}

/// Adds `amount` to a keyed kind and to its identity `key`. The first occurrence of each identity
/// logs `nx2diag <name> <label>[: <detail>]`; `label` (compact: no spaces, it also names the
/// identity in the summary) and `detail` (both returning std::string) are only called then.
template <typename Label, typename Detail>
inline void NoteKeyAmount(Counter counter, u64 key, u64 amount, Label&& label, Detail&& detail) {
    const size_t index = static_cast<size_t>(counter);
    counts[index].fetch_add(amount, std::memory_order_relaxed);
    bool claimed{};
    KeySlot* const slot = FindKey(key_slots[index], key, claimed);
    if (!slot) {
        return;
    }
    slot->count.fetch_add(amount, std::memory_order_relaxed);
    if (!claimed) [[likely]] {
        return;
    }
    // Published even if formatting throws (a claimed slot never stays claimed).
    std::string text;
    try {
        text = label();
    } catch (...) {
        text = "?";
    }
    const size_t length = (std::min)(text.size(), LabelBytes - 1);
    for (size_t i = 0; i < length; ++i) {
        const char c = text[i];
        slot->label[i] = c == ' ' || c == ',' || c == '=' || c == '{' || c == '}' ? '_' : c;
    }
    slot->label[length] = '\0';
    slot->state.store(2, std::memory_order_release);
    const std::string more = detail();
    if (more.empty()) {
        LOG_WARNING(HW_GPU, "nx2diag {} {}", names[index], slot->label);
    } else {
        LOG_WARNING(HW_GPU, "nx2diag {} {}: {}", names[index], slot->label, more);
    }
}

/// Counts one occurrence of identity `key` of a keyed kind (see NoteKeyAmount).
template <typename Label, typename Detail>
inline void NoteKey(Counter counter, u64 key, Label&& label, Detail&& detail) {
    NoteKeyAmount(counter, key, 1, std::forward<Label>(label), std::forward<Detail>(detail));
}

template <typename Label>
inline void NoteKey(Counter counter, u64 key, Label&& label) {
    NoteKeyAmount(counter, key, 1, std::forward<Label>(label), [] { return std::string{}; });
}

/// Dropped dispatches by program address, for LostCauses only (compute_rejected is not keyed).
inline std::array<KeySlot, KeySlots> lost_compute{};

inline void NoteLostCompute(u64 program) {
    bool claimed{};
    KeySlot* const slot = FindKey(lost_compute, program, claimed);
    if (!slot) {
        return;
    }
    slot->count.fetch_add(1, std::memory_order_relaxed);
    if (claimed) {
        *fmt::format_to_n(slot->label, LabelBytes - 1, "{:#x}", program).out = '\0';
        slot->state.store(2, std::memory_order_release);
    }
}

/// Dispatches lost for good so far.
inline u64 LostDispatches() {
    u64 total = 0;
    for (const Counter counter : {Counter::ComputeRejected, Counter::PipelineFailedDispatches,
                                  Counter::ComputeGridLimitDrop}) {
        total += counts[static_cast<size_t>(counter)].load(std::memory_order_relaxed);
    }
    return total;
}

/// The three most frequent causes of draws and dispatches lost since the last call, as
/// "cause:id=count,...". The keyed tables are bounded, so the counts may not add up to the
/// losses. One thread (the present path) calls it.
inline std::string LostCauses() {
    static std::array<std::array<u64, KeySlots>, 5> seen{};
    static u64 seen_grid{};
    std::vector<std::pair<u64, std::string>> causes;
    const auto collect = [&](size_t source, const std::array<KeySlot, KeySlots>& table,
                             std::string_view cause) {
        for (size_t i = 0; i < KeySlots; ++i) {
            if (table[i].state.load(std::memory_order_acquire) != 2) {
                continue;
            }
            const u64 count = table[i].count.load(std::memory_order_relaxed);
            const u64 lost = count - std::exchange(seen[source][i], count);
            const std::string_view label{table[i].label};
            // Skipped draws by reason: the first is no loss, the other two are in the tables of
            // the programs and pipelines at fault.
            if (lost == 0 || (cause == "other" && (label.starts_with("pipeline_compiling") ||
                                                   label == "pipeline_build_failed" ||
                                                   label == "no_pipeline"))) {
                continue;
            }
            causes.emplace_back(lost, label.starts_with("pipe:")
                                          ? fmt::format("pipeline:{}", label.substr(5))
                                          : fmt::format("{}:{}", cause, label));
        }
    };
    const auto table = [](Counter counter) -> const auto& {
        return key_slots[static_cast<size_t>(counter)];
    };
    collect(0, table(Counter::GraphicsRejected), "program");
    collect(1, table(Counter::PipelineFailedDraws), "pipeline");
    collect(2, table(Counter::PipelineFailedDispatches), "pipeline");
    collect(3, lost_compute, "compute");
    collect(4, table(Counter::SkippedDraws), "other");
    const u64 grid = counts[static_cast<size_t>(Counter::ComputeGridLimitDrop)].load(
        std::memory_order_relaxed);
    if (const u64 lost = grid - std::exchange(seen_grid, grid); lost != 0) {
        causes.emplace_back(lost, "other:compute_grid_limit_drop");
    }
    const size_t shown = (std::min)(causes.size(), size_t{3});
    std::partial_sort(causes.begin(), causes.begin() + shown, causes.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string text;
    for (size_t i = 0; i < shown; ++i) {
        text += fmt::format("{}{}={}", i ? "," : "", causes[i].second, causes[i].first);
    }
    return text;
}

/// Totals as of the last line. Atomic and trivially destructible: the exit report (from the
/// rasterizer's destructor) can race the present thread's last tick and outlive static destruction.
inline std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> reported{};

/// The present count of the last tick, for the summary line.
inline std::atomic<u64> last_frame{};

/// One summary line with the total of every nonzero counter and, for keyed kinds, the five most
/// frequent identities. Returns false (and logs nothing) when nothing changed since the last line.
inline bool Report(bool at_exit) {
    std::string line;
    bool changed{};
    std::vector<std::pair<u64, const char*>> top;
    for (size_t index = 0; index < counts.size(); ++index) {
        const u64 total = counts[index].load(std::memory_order_relaxed);
        if (total == 0) {
            continue;
        }
        const u64 before = reported[index].exchange(total, std::memory_order_relaxed);
        changed |= total != before;
        line += fmt::format(" {}={}", names[index], total);
        top.clear();
        for (const KeySlot& slot : key_slots[index]) {
            if (slot.state.load(std::memory_order_acquire) == 2) {
                top.emplace_back(slot.count.load(std::memory_order_relaxed), slot.label);
            }
        }
        if (top.empty()) {
            continue;
        }
        const size_t shown = (std::min)(top.size(), size_t{5});
        std::partial_sort(top.begin(), top.begin() + shown, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        line += '{';
        for (size_t i = 0; i < shown; ++i) {
            line += fmt::format("{}{}={}", i ? "," : "", top[i].second, top[i].first);
        }
        line += top.size() > shown ? ",...}" : "}";
    }
    if (!changed) {
        return false;
    }
    LOG_WARNING(HW_GPU, "nx2diag summary frame={}{}{}", last_frame.load(std::memory_order_relaxed),
                at_exit ? " exit=1" : "", line);
    return true;
}

/// Called once per present (`frame` = the present count) with the time the present path already
/// took: reports every EDEN_NX2_DIAG_SECONDS (default 10) while counts come in. One thread (the
/// present path) calls it.
inline void Tick(std::chrono::steady_clock::time_point now, u64 frame) {
    last_frame.store(frame, std::memory_order_relaxed);
    static const std::chrono::seconds period{[] {
        const char* const value = std::getenv("EDEN_NX2_DIAG_SECONDS");
        const long seconds = value ? std::strtol(value, nullptr, 10) : 0;
        return seconds > 0 ? seconds : 10L;
    }()};
    static std::chrono::steady_clock::time_point next = now + period;
    if (now < next) [[likely]] {
        return;
    }
    next = now + period;
    Report(false);
}

} // namespace VideoCommon::Nx2Diag
