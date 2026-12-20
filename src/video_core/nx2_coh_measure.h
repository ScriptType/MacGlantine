// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Measurement build only. In particular, never evaluate a diagnostic argument in a shipping TU.
#ifndef NX2_COH_MEASURE
#define COH_M(...)
#define COH_COUNT(...)
#define COH_SCOPE(...)
#define COH_EVENT(...)
#else
#include <array>
#include <cstddef>
#include "common/common_types.h"

namespace VideoCommon::CohMeasure {
// Single producer: a GPUBack thread records its own interval between scheduler ticks. Events
// are in execution order, NOT a total order over the guest, other hosts or unrelated locks.
#define COH_COLUMNS(X) \
    X(HeldBind) X(NowBind) X(HeldImage) X(NowImage) X(DrainedBind) X(DrainedImage) \
    X(ClockFast) X(ClockMiss) X(Late) X(HasCut) X(NewerCut) X(CutPieces) X(NewerRun) \
    X(MissNoConflict) X(Standalone) X(Append) X(CombinedRepeat) X(MapRepeat) X(MapSameSeq) \
    X(DrainCalls) X(DrainedSlots) X(TakeSame) X(TakeChange) X(ImageSame) X(ImageRepeat) \
    X(ImageLinked) X(ImageCoverage) X(ImageUnlinked) X(ImageWalk) X(ImageEntries) \
    X(ImageHit) X(BufferWalk) X(BufferEntries) X(BufferHit) X(Buffers) X(WithBuffer) \
    X(InlineCalls) X(InlineRuns) X(InlineBytes) X(InlinePages) X(InlineBusy) X(InlineFrozenGap) \
    X(InlineShortcut) X(ShortcutBytes) X(InlinePlanned) X(InlinePending) X(InlineSkipped) \
    X(JoinSpans) X(ProofInputs) X(ProofLookups) X(ProofPieces) X(ProofBytes) X(ProofHoles) \
    X(AliasHeldCheck) X(AliasOther) X(AliasHeld) X(AliasEdges) X(AliasPages) X(ObserverCalls) \
    X(DrainOther) X(DrainInline) X(DrainBatch) X(DrainGen) X(DrainImmediate) X(DrainClear) \
    X(DrainReads) X(DrainStore) X(DrainLife) X(DrainCopy) X(DrainLanding) X(DrainUpload) X(DrainRange)
#define COH_PATHS(X) \
    X(Arm) X(Bind) X(Flush) X(Publish) X(FastLog) X(SlowLog) X(Release) X(Modify) X(Guest) X(ImageSlot) X(Apply) \
    X(ImageDir) X(BufferDir) X(Inline) X(Register) X(Freeze) X(Stripe) X(Admit) X(Unlink) \
    X(Geometry) X(Join) X(Born) X(Dead) X(AliasLock) X(AliasCheck) X(HeldCheck) X(BorrowLock) \
    X(OtherLand) X(OtherStripe) X(Dry) X(Empty) X(Outer) X(Inner) X(Observer)
#define COH_EVENTS(X) \
    X(Arm) X(QueueBind) X(QueueImage) X(Drain) X(Publish) X(Clock) X(Cut) X(Log) X(Modify) X(Guest) \
    X(Apply) X(Take) X(Born) X(Dead) X(Unmap) X(Run) X(Page) X(Copy) X(Proof) X(Release)
#define COH_ENUM(name) name,
enum class Key : u64 { COH_COLUMNS(COH_ENUM) Count };
enum class Path : u64 { COH_PATHS(COH_ENUM) Count };
enum class Event : u64 { COH_EVENTS(COH_ENUM) Count };
#undef COH_ENUM

struct Reading { u64 instructions, cycles; };
struct Costs {
    u64 calls, sampled, children;
    Reading inclusive, nested;
};
struct Row {
    u64 first, last, mode, failures, drops;
    std::array<u64, static_cast<size_t>(Key::Count)> counts;
    std::array<Costs, static_cast<size_t>(Path::Count)> paths;
};
inline constexpr size_t TraceLimit = 262144;
struct Record {
    u64 frame, event, begin, end, seq, tag, flags;
};
struct Probe;
struct Local {
    Row row;
    Probe* top;
    u64 random;
    Record* trace;
    size_t used;
};
inline constinit thread_local Local local{};
inline void Count(Key key, u64 n = 1) noexcept {
    local.row.counts[static_cast<size_t>(key)] += n;
}
inline void Emit(Event event, u64 begin, u64 end, u64 seq, u64 tag = 0, u64 flags = 0) noexcept {
    if (!local.trace) return;
    if (local.used == TraceLimit) {
        ++local.row.drops;
        return;
    }
    local.trace[local.used++] = {local.row.first, static_cast<u64>(event), begin, end, seq, tag, flags};
}

// Select a root independently of its descendants. Within a selected root measure every
// nested probe, so subtracting immediate children exactly once gives disjoint intervals.
struct Probe {
    explicit Probe(Path path) noexcept;
    ~Probe();
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;
    Probe* parent;
    Costs* sums;
    Reading start;
    bool sampled;
};
} // namespace VideoCommon::CohMeasure
#define COH_M(...) __VA_ARGS__
#define COH_COUNT(key, ...) ::VideoCommon::CohMeasure::Count(::VideoCommon::CohMeasure::Key::key __VA_OPT__(,) __VA_ARGS__)
#define COH_SCOPE(path) ::VideoCommon::CohMeasure::Probe coh_measure_##path{::VideoCommon::CohMeasure::Path::path}
#define COH_EVENT(event, ...) ::VideoCommon::CohMeasure::Emit(::VideoCommon::CohMeasure::Event::event, __VA_ARGS__)
#endif
