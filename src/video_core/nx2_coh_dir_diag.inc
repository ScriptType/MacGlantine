// SPDX-License-Identifier: GPL-3.0-or-later
// Included within CohDir's private namespace. The boot checks also use a few of these sinks.
#ifdef NX2_COH_DIAG
constexpr bool Diagnostics = true;
#else
constexpr bool Diagnostics = false;
#endif

// The directory's counters since boot (the measurement window starts the frame counters at 0)
constexpr size_t TallyFirst = static_cast<size_t>(Nx2Perf::Counter::CohDirLog);
constexpr size_t TallyCount =
    static_cast<size_t>(Nx2Perf::Counter::CohDirFeedDropped) - TallyFirst + 1;
constexpr std::array<const char*, TallyCount> TallyNames{
    "log",        "seed_const",  "seed_image",    "seed_binding", "seed_demand",
    "moves",      "handover",    "handover_drop", "unknown",      "tie",
    "cap",        "ab_cpu",      "ab_delete",     "ab_unmap",     "ab_join",
    "ab_refresh", "direct_read", "direct_write",  "pred_fill",    "pred_r3",
    "pred_r2",    "miss",        "disagree",      "fault_fired",  "feed_dropped",
};
std::array<std::atomic<u64>, TallyCount> tallies{};

void Tally(Nx2Perf::Counter counter, u64 amount = 1) noexcept {
    Nx2Perf::Add(counter, amount);
    if (!Diagnostics)
        return;
    tallies[static_cast<size_t>(counter) - TallyFirst].fetch_add(amount, std::memory_order_relaxed);
}

bool selftest_running = false; // (boot, one thread)

enum class GatePath : u8 { KeepAll, Survivor, Marked, Collected, Other, Count };
struct GateCounts {
    std::atomic<u64> pass{}, skip{};
};
std::array<GateCounts, static_cast<size_t>(GatePath::Count)> gate_paths{};
std::atomic<u64> slot_linked{}, slot_unlinked{}, slot_transitions{};
void GateDecision(GatePath path, bool passed) noexcept {
    Nx2Perf::CountCohSite<Nx2Perf::CohSite::Gate>(passed);
    if constexpr (Diagnostics) {
        if (selftest_running) return;
        auto& counts = gate_paths[static_cast<size_t>(path)];
        (passed ? counts.pass : counts.skip).fetch_add(1, std::memory_order_relaxed);
    }
}
void LinkSlot(ImageSlot& slot) noexcept {
#ifndef NX2_COH_LEGACY_IMAGES
    if (!Diagnostics && !selftest_running) return;
#endif
    // Historical discovery telemetry. Only the legacy writer consults this bit.
    const bool linked = slot.linked.exchange(true, std::memory_order_seq_cst);
    if constexpr (Diagnostics) {
        if (!linked && !selftest_running) ++slot_transitions;
    }
}
void DumpPaths() {
    constexpr std::array names{"keep_all", "survivor", "marked", "collected", "other"};
    for (size_t i = 0; i < gate_paths.size(); ++i) {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR gate_path {} pass={} skip={}", names[i],
                 gate_paths[i].pass.load(), gate_paths[i].skip.load());
    }
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR slots linked={} unlinked={} transitions={}",
             slot_linked.load(), slot_unlinked.load(), slot_transitions.load());
#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR follower_overflow installs={} revocations={} publications={}",
             overflow_installs.load(), overflow_revocations.load(), overflow_publications.load());
#endif
}

/// What the feed could not take in (coh_dir_feed_dropped), by reason since boot.
enum class Drop : u8 {
    WriteUnregistered,    ///< an image write through a handle the feed does not know
    DeadUnregistered,     ///< ... an image's death
    HandOverUnregistered, ///< ... a hand-over's source
    Exception,            ///< an allocation failed inside an event
    Replicas,             ///< an entry's holder set was full
    Owed,                 ///< an entry's list of staged snapshots was full
    Raced,                ///< a seed's verdict was overtaken by stores every time it was formed
    Superseded,           ///< an image's superseded runs could not grow (its stamp is unknown)
    Announces,            ///< a thread's list of open announces was full (the mark stays)
    Binds,                ///< a thread's list of binds waiting for its reads was full
    Count,
};
constexpr std::array<const char*, static_cast<size_t>(Drop::Count)> DropNames{
    "write_unregistered",
    "dead_unregistered",
    "handover_unregistered",
    "exception",
    "replicas",
    "owed",
    "raced",
    "superseded",
    "announces",
    "binds",
};
std::array<std::atomic<u64>, static_cast<size_t>(Drop::Count)> drops{};

/// Tallies since boot that are no frame counters: reach (was a path walked at all), the
/// comparison's outcomes, the log audit.
enum class Extra : u8 {
    GuessedReads,      ///< reads of guessed size through the buffer copy that were fed
    GuessedEmpty,      ///< ... whose base lies in no image: they reach nothing
    DirectLooked,      ///< direct-window accesses the feed looked at
    UploadsMet,        ///< refreshes from guest memory that met an entry
    LandingsMet,       ///< landings that met an entry
    StagedMet,         ///< staged snapshots that met an entry
    AnnounceSet,       ///< announces that marked an entry
    AnnounceResolved,  ///< ... resolved by their store's publication or their section's end
    AnnounceEpoch,     ///< ... of a write epoch (not resolved: its writes are unseen)
    EpochStored,       ///< exact stores that took bytes under a write epoch's mark
    CopiesUnwritten,   ///< image copies out of a source that was never written (not fed)
    HandoverFar,       ///< copies outside the hull of all entries (not looked at)
    HandoverNoSource,  ///< copies whose source holds no entry over the bytes (nothing to hand)
    HandoverNoChange,  ///< ... whose hand-over would change no entry (the successor holds it)
    HandoverEffective, ///< ... that changed an entry (or would have: the fault class)
    HandoverFaulted,   ///< ... of them: skipped by the fault class
    HandoverUnwatched, ///< ... of them: more than the watch list keeps
    HeldEarly,         ///< an operation's held writes applied before its reads were fed
    HeldEarlyClear,    ///< a clear command's held writes applied by the next event (a clear
                       ///< has no reads: nothing was early)
    ReachLockHeld,     ///< guessed reads fed with the texture cache's lock held by the thread
    ReachLockNotHeld,  ///< ... without it (the texture cache's part of the reach was not asked)
    ReachImageHit,     ///< ... whose reach the texture cache's image gave
    ReachR1Hit,        ///< ... whose reach a recorded image gave
    AuditBinds,        ///< a bind's log append met its mint, same range and number
    AuditNoEmit,       ///< a bind's log append without a mint
    AuditNoLog,        ///< a bind's mint without a log append
    AuditDiffer,       ///< ... with another range or number
    CmpAgree,
    CmpAgreeGpu,
    CmpSettled,
    CmpAnnounced,
    CmpUnordered,
    CmpUnjudged,
    CmpMiss,
    CmpDisagreeKind,
    CmpDisagreeWriter,
    CmpDisagreeHolder,
    CmpDisagreeSettled,
    CmpSuppressedEpoch,
    CmpSuppressedStore,
    CmpSuppressedUnordered,
    CmpSkipped,
    // 2C-c step 1 (counted, nothing applied): what settlement would meet
    LandImage,            ///< image landings (a download's bytes written to guest memory)
    LandImageNoEntry,     ///< ... over bytes without an entry (they land as today)
    LandBuffer,           ///< buffer-copy landings
    LandBufferNoEntry,    ///< ... without an entry
    LandOverNewerRam,     ///< entry pieces a landing covers whose content guest memory holds
                          ///< from a newer store than the landing's snapshot
    LandOverNewerGpu,     ///< ... that another view wrote after the snapshot
    EpochPages,           ///< 4 KiB pages of unsettled GPU-owned entries a write epoch opened over
    MarkedPublished,      ///< marked host stores published at their section's end (fabric on)
    MarkedMeetsEntry,     ///< ... that met an entry
    MarkedMeetsUnsettled, ///< ... an unsettled GPU-owned one
    BlockPublished,       ///< block writes' ranges published at the block's end (fabric on)
    // 2C-c step 2 (point 1)
    CollectedPublished, ///< collected aliases published at their store section's end, exact
    AliasSpill,         ///< additional exact aliases, past eight on one store
    GatherUnminted,     ///< gathers of a collector's rounded chunk: nothing published
    AnnounceVoid,       ///< announces withdrawn at the end of a section that stored nothing
    // EDEN_NX2_COH_DIR_TRACE
    TracePresents,   ///< presents at which pages were armed
    TraceArmed,      ///< pages armed, summed over those presents
    TraceWriteFirst, ///< ... whose first access before the next present was a store
    TraceReadFirst,  ///< ... a read
    TraceUntouched,  ///< ... still armed at the next present
    WitnessParked,
    WitnessClear,
    WitnessClearIdle,
    WitnessReadOk,
    WitnessReadUnder,
    WitnessWriteUnder,
    WitnessOverflow,
    WitnessRoutedMaybe,
    WitnessUnobserved,
    WitnessUnobservedNoRow,
    WitnessUnobservedNotStorage,
    WitnessUnobservedNoCandidate,
    WitnessControlHit,
    WitnessControlIdle,
    WitnessControlMissed,
    WitnessSkippedClear,
    WitnessSkippedHit,
    WitnessSkippedNoVerdict,
    WitnessParkedPartial,
    WitnessRoutedRows,
    WitnessRows,
    CpuSplitBlocked, ///< an unsplittable CPU store invalidated a whole entry
    Count,
};
constexpr std::array<const char*, static_cast<size_t>(Extra::Count)> ExtraNames{
    "guessed_reads",
    "guessed_empty",
    "direct_looked",
    "uploads_met",
    "landings_met",
    "staged_met",
    "announce_set",
    "announce_resolved",
    "announce_epoch",
    "epoch_stored",
    "copies_unwritten",
    "handover_far",
    "handover_no_source",
    "handover_no_change",
    "handover_effective",
    "handover_faulted",
    "handover_unwatched",
    "held_early",
    "held_early_clear",
    "reach_lock_held",
    "reach_lock_not_held",
    "guessed_image_hit",
    "guessed_r1_hit",
    "audit_binds",
    "audit_no_emit",
    "audit_no_log",
    "audit_differ",
    "cmp_agree",
    "cmp_agree_gpu",
    "cmp_settled",
    "cmp_announced",
    "cmp_unordered",
    "cmp_unjudged",
    "cmp_miss",
    "cmp_disagree_kind",
    "cmp_disagree_writer",
    "cmp_disagree_holder",
    "cmp_disagree_settled",
    "cmp_suppressed_epoch",
    "cmp_suppressed_store",
    "cmp_suppressed_unordered",
    "cmp_skipped_unproven",
    "land_image",
    "land_image_no_entry",
    "land_buffer",
    "land_buffer_no_entry",
    "land_over_newer_ram",
    "land_over_newer_gpu",
    "epoch_pages",
    "marked_published",
    "marked_meets_entry",
    "marked_meets_unsettled",
    "block_published",
    "collected_published",
    "alias_spill",
    "gather_unminted",
    "announce_void",
    "trace_presents",
    "trace_armed",
    "trace_write_first",
    "trace_read_first",
    "trace_untouched",
    "witness_parked",
    "witness_clear",
    "witness_clear_idle",
    "witness_read_ok",
    "witness_read_under",
    "witness_write_under",
    "witness_overflow",
    "witness_routed_maybe",
    "witness_unobserved",
    "witness_unobserved_no_row",
    "witness_unobserved_not_storage",
    "witness_unobserved_no_candidate",
    "witness_control_hit",
    "witness_control_idle",
    "witness_control_missed",
    "witness_skipped_clear",
    "witness_skipped_hit",
    "witness_skipped_no_verdict",
    "witness_parked_partial",
    "witness_routed_rows",
    "witness_rows",
    "cpu_split_blocked",
};
std::array<std::atomic<u64>, static_cast<size_t>(Extra::Count)> extras{};

void Note(Extra what, u64 amount = 1) noexcept {
    if (!Diagnostics && !selftest_running)
        return;
    extras[static_cast<size_t>(what)].fetch_add(amount, std::memory_order_relaxed);
}

// The two feeds side by side (2C-c step 1): per event class what the census's note points
// fed and what the production points saw, by count and an order-free sum over the ranges.
enum class Flow : u8 {
    Announce,   ///< a CPU store announced
    Store,      ///< a guest-memory write published (one range)
    Stores,     ///< a flushed batch's stores (each range)
    Write,      ///< a write through the buffer copy or a direct window without a bind
    ImageWrite, ///< an accepted write into an image
    Epoch,      ///< a write epoch opened or closed (exists only with the fabric on)
#ifdef NX2_COH_DIAG
    Bind,       ///< accepted bind, including a retained lease, against its independent mint
#endif
    Count,
};
constexpr std::array<const char*, static_cast<size_t>(Flow::Count)> FlowNames{
    "announce", "store", "stores", "write", "image_write", "epoch",
#ifdef NX2_COH_DIAG
    "bind",
#endif
};
struct FlowTally {
    std::atomic<u64> fed{0};
    std::atomic<u64> fed_sum{0};
    std::atomic<u64> seen{0};
    std::atomic<u64> seen_sum{0};
    std::atomic<u64> fabric_only{0}; ///< of the seen: on a path the fabric off never takes
};
std::array<FlowTally, static_cast<size_t>(Flow::Count)> flows{};
constexpr u64 FlowWord(u64 begin, u64 end) noexcept {
    return (begin * 0x9E3779B97F4A7C15ULL) ^ (end * 0xC2B2AE3D27D4EB4FULL);
}
void Fed(Flow flow, u64 begin, u64 end) noexcept {
    if (!Diagnostics)
        return;
    FlowTally& tally = flows[static_cast<size_t>(flow)];
    tally.fed.fetch_add(1, std::memory_order_relaxed);
    tally.fed_sum.fetch_add(FlowWord(begin, end), std::memory_order_relaxed);
}
void Seen(Flow flow, u64 begin, u64 end, bool fabric_only) noexcept {
    if (!Diagnostics)
        return;
    FlowTally& tally = flows[static_cast<size_t>(flow)];
    tally.seen.fetch_add(1, std::memory_order_relaxed);
    tally.seen_sum.fetch_add(FlowWord(begin, end), std::memory_order_relaxed);
    if (fabric_only) {
        tally.fabric_only.fetch_add(1, std::memory_order_relaxed);
    }
}

void Dropped(Drop reason) noexcept {
    // An interrupted registration or batch scan cannot prove writer coverage.
    if (reason == Drop::Exception && Coh::Ingress::active) Coh::Ingress::Revoke();
    Tally(Nx2Perf::Counter::CohDirFeedDropped);
    drops[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

constexpr std::array<const char*, 7> KindNames{"none", "image", "buffer", "direct", "ram", "const", "unknown"};

// ---- EDEN_NX2_COH_DIR_FAULT

enum class Fault : u8 { None, Stamp, Seed, HandOver, Cut };
constexpr std::array<const char*, 5> FaultNames{"none", "stamp", "seed", "handover", "cut"};
struct FaultConfig {
    Fault cls = Fault::None;
    u64 every = 1;
};
const FaultConfig fault_config = [] {
    FaultConfig config;
    if (!Diagnostics)
        return config;
    const char* const value = std::getenv("EDEN_NX2_COH_DIR_FAULT");
    if (!on || value == nullptr) {
        return config;
    }
    const std::string_view text{value};
    const size_t colon = text.find(':');
    const std::string_view name = text.substr(0, colon);
    for (size_t i = 1; i < FaultNames.size(); ++i) {
        if (name == FaultNames[i]) {
            config.cls = static_cast<Fault>(i);
        }
    }
    if (colon != std::string_view::npos) {
        const std::string number{text.substr(colon + 1)};
        config.every = (std::max<u64>)(1, std::strtoull(number.c_str(), nullptr, 0));
    }
    return config;
}();
std::atomic<u64> fault_seen{0};
Fault fault_forced = Fault::None; // (the boot self-test, one thread)

/// An event of class `cls` is about to be applied: true when it is to be skipped.
bool FaultHit(Fault cls) noexcept {
    if (!Diagnostics && !selftest_running)
        return false;
    if (fault_forced == cls) {
        return true;
    }
    if (fault_config.cls != cls || selftest_running) [[likely]] {
        return false;
    }
    if ((fault_seen.fetch_add(1, std::memory_order_relaxed) + 1) % fault_config.every != 0) {
        return false;
    }
    Tally(Nx2Perf::Counter::CohDirFaultFired);
    return true;
}

/// A repair the directory predicts (under dir_mutex): counted; the first ones are logged with
/// the entry they come from and what asked (a read, or a write that inherits).
void Predict(Nx2Perf::Counter kind, const Entry& entry, View user, const char* by) {
    Tally(kind, entry.end - entry.begin);
    if (!Diagnostics)
        return;
    // (a few fills, which come every frame; the transfers at length)
    static std::array<u32, 3> logged{};
    const size_t which = kind == Nx2Perf::Counter::CohDirPredFill ? 0
                         : kind == Nx2Perf::Counter::CohDirPredR3 ? 1
                                                                  : 2;
    if (logged[which] < (which == 0 ? 4U : 40U) && !selftest_running) {
        ++logged[which];
        LOG_INFO(HW_GPU,
                 "EDEN_NX2_COH_DIR predicted ({} by a {} through {} {:#x}): [{:#x}, {:#x}) "
                 "writer {} {:#x} seq {}{} settled {} extent [{:#x}, {:#x})",
                 TallyNames[static_cast<size_t>(kind) - TallyFirst], by,
                 KindNames[static_cast<size_t>(user.kind)], user.Handle(), entry.begin, entry.end,
                 KindNames[static_cast<size_t>(entry.writer.kind)], entry.writer.Handle(),
                 entry.seq, entry.may ? " may" : "", entry.settled, entry.extent_begin,
                 entry.extent_end);
    }
}

struct AuditBind {
    u64 begin = 0;
    u64 limit = 0;
    u64 seq = 0;
    bool open = false;
};
thread_local AuditBind t_audit_bind;
std::atomic<s64> audit_open{0}; ///< binds logged and not minted yet, all threads (the dump)

// MintRange supplies an independent bind feed only in a live census with the
// fabric enabled. History verification and the hold observer are independent.
bool BindAuditAvailable() noexcept {
    return Diagnostics && CohCensus::on && Coh::mode != Coh::Mode::Off;
}

void AuditClose() noexcept {
    if (!Diagnostics)
        return;
    if (std::exchange(t_audit_bind.open, false)) {
        audit_open.fetch_sub(1, std::memory_order_relaxed);
        Note(Extra::AuditNoEmit);
    }
}
