// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <execinfo.h>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "core/guest_memory.h"
#include "video_core/cache_types.h"
#include "video_core/draw_prep.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/nx2_perf_counters.h"

namespace VideoCommon::Coh {

namespace {

/// One recorder, one outstanding FlushCaching span. Its mark lasts only until the
/// survivors are consumed or the classifier reports that none will be dispatched.
constinit thread_local const void* t_batch_emitted = nullptr;

/// The written storage binding ranges NoteConflictReach counted for the draw or dispatch being
/// set up (recording thread only).
struct ReachSeen {
    std::array<std::pair<u64, u64>, 32> keys{}; ///< address; size and kind
    u32 count = 0;
};
constinit thread_local ReachSeen t_reach_seen{};

/// The write epochs: four bits per 4 KiB page of the 2^36-byte device address space (8 MiB of
/// address space, touched only where an epoch opened). One word holds 16 pages, so a page's
/// state changes in one step against the other threads.
constexpr u64 EPOCH_PAGE_BITS = 12;
constexpr u64 EPOCH_PAGES = u64{1} << (36 - EPOCH_PAGE_BITS);
constexpr u64 EpochGuest = 1;   ///< open, left protection for a guest write: mints at the close
constexpr u64 EpochSuspect = 2; ///< open, nobody said why: closes without a mint
constexpr u64 EpochPending = 4; ///< its close waits for a revocation (CloseDeferred)
constexpr u64 EpochOpen = EpochGuest | EpochSuspect;
std::atomic<u64> g_epoch[EPOCH_PAGES / 16]{};

std::atomic<u64>& EpochWord(u64 page) noexcept {
    return g_epoch[page >> 4];
}
constexpr u32 EpochShift(u64 page) noexcept {
    return static_cast<u32>(page & 15) * 4;
}

/// Closes `page`'s epoch (with `pending`: only one whose close was queued and that did not
/// open again since). Returns the state it had, 0 when nothing was closed here.
u64 ClosePage(u64 page, bool pending) noexcept {
    std::atomic<u64>& word = EpochWord(page);
    const u32 shift = EpochShift(page);
    u64 old = word.load(std::memory_order_relaxed);
    while (true) {
        const u64 state = (old >> shift) & 15;
        if ((state & EpochOpen) == 0 || (pending && (state & EpochPending) == 0)) {
            return 0;
        }
        if (word.compare_exchange_weak(old, old & ~(u64{15} << shift),
                                       std::memory_order_relaxed)) {
            return state;
        }
    }
}

/// EDEN_NX2_COH_FAULT
struct FaultSpec {
    u8 cls = FaultNone;
    u32 every = 1;
};
const FaultSpec g_fault = [] {
    FaultSpec spec;
#ifndef NX2_COH_DIAG
    return spec;
#endif
    const char* const value = std::getenv("EDEN_NX2_COH_FAULT");
    if (value == nullptr || mode == Mode::Off) {
        return spec;
    }
    const std::string_view text{value};
    const size_t colon = text.find(':');
    const std::string_view name = text.substr(0, colon);
    constexpr std::array<std::string_view, FaultCount> names{
        "",       "section",       "edge",     "close_deferred", "draw",
        "draw_possible", "clear", "clear_partial", "dispatch",  "drawtexture",
        "copy",   "dma_upload",    "bind",     "dma",            "store",
        "inline", "report",        "block",    "mat",
    };
    for (u8 cls = 1; cls < FaultCount; ++cls) {
        if (names[cls] == name) {
            spec.cls = cls;
        }
    }
    if (colon != std::string_view::npos) {
        spec.every = (std::max)(1U, static_cast<u32>(std::strtoul(value + colon + 1, nullptr, 10)));
    }
    return spec;
}();
std::atomic<u32> g_fault_seen{};
/// The self-test runs on this thread: its signals are not the guest's (no census notes) and a
/// fault class drops every one.
constinit thread_local bool t_selftest = false;

bool FaultHit(u8 cls) noexcept {
    if (g_fault.cls != cls) [[likely]] {
        return false;
    }
    if (!t_selftest &&
        (g_fault_seen.fetch_add(1, std::memory_order_relaxed) + 1) % g_fault.every != 0) {
        return false;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohFaults);
    return true;
}

/// SetEmitClass
constinit thread_local u8 t_emit_class = FaultNone;
/// The mat fault class lets this thread's materialisation mint (EmitBindReach)
constinit thread_local bool t_mat_fault = false;
/// ProdState's bits 2 and 3 (set only on paths the fabric off never takes)
constinit thread_local u8 t_fabric_only = 0;

/// What StoreMarked noted for this thread's next StoreSection: one range per alias the store
/// is marked at (a page mapped at more device addresses than fit is counted,
/// coh_store_overflow: the remaining aliases are published as one conservative hull)
struct StoreNotes {
    u32 count = 0;
    std::array<std::pair<u64, u64>, 32> ranges{};
};
constinit thread_local StoreNotes t_store_notes{};
/// The sequence number of this thread's store section, for the marked stores it publishes: one
/// for the section, shared by its aliases (0: none taken yet). With the fabric off it is the
/// section's own (SectionMint); with it on every alias still takes its own tick (MintRange).
constinit thread_local u64 t_section_seq = 0;
/// The number of this thread's last CPU publication (CpuSeq; 0: the gather's, which mints none)
constinit thread_local u64 t_cpu_seq = 0;
/// Marked aliases past the notes of a section: their hull ({begin, end}; end 0: none),
/// published as one store at the section's end (coh_store_overflow)
constinit thread_local std::pair<u64, u64> t_store_hull{};
[[gnu::noinline]] void SectionMint() noexcept;
[[gnu::noinline]] void SectionCollected(bool stored) noexcept;
[[gnu::noinline]] void StoreOverflow(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void CpuMint(bool certain) noexcept;
[[gnu::noinline]] void BatchSeq() noexcept;
[[gnu::noinline]] void PublishMarked(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void ExactNoteRepair(u64 bytes) noexcept;

// EDEN_NX2_COH_R1 (counted only): a marked host store near a record, noted for its section's
// end (this thread's next one)
struct R1Marked {
    u32 count = 0;
    std::array<std::pair<u64, u64>, 8> ranges{};
};
constinit thread_local R1Marked t_r1_marked{};
[[gnu::noinline]] void R1NoteMarked(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void R1LogCutCallers() noexcept;
[[gnu::noinline]] void R1MarkedSectionEnd(bool stored) noexcept;

/// The closes this thread queued while it owed a revocation (Reprotect, CloseDeferred)
thread_local std::vector<std::pair<u64, u64>> t_deferred;

/// The block write open on this thread (BeginBlockWrite .. EndBlockWrite) and what its
/// invalidations announced
struct BlockWrite {
    u32 open = 0; ///< nesting depth
    bool copy_owed = false; ///< the other reference(s) are the back packets'
    /// The announced ranges, touching ones merged (a write over many pages announces each)
    std::vector<std::pair<u64, u64>> ranges;
    /// Without memory for another range: the hull of those that found no place (size 0: none)
    std::pair<u64, u64> spill{};
};
thread_local BlockWrite t_block;
constinit thread_local bool t_block_packet = false;

/// Unmap in progress on this thread (BeginRetire .. Retire): its device range
constinit thread_local std::pair<u64, u64> t_retiring{};

/// The audit of suspect opens (EDEN_NX2_COH_CENSUS): who made pages writable without a
/// hand-over funnel, by call stack
struct SuspectSite {
    u64 key = 0;
    u64 opens = 0;
    std::string stack;
};
std::mutex g_suspect_mutex;
std::array<SuspectSite, 48> g_suspect_sites{};
u64 g_suspect_unlisted = 0;

[[gnu::noinline]] void AuditSuspect() noexcept {
    std::array<void*, 12> frames{};
    const int count = backtrace(frames.data(), static_cast<int>(frames.size()));
    // Past EdgeOpen and this function: the tracker's and the cache's frames
    u64 key = 0xcbf29ce484222325ULL;
    for (int i = 2; i < count && i < 9; ++i) {
        key = (key ^ reinterpret_cast<u64>(frames[i])) * 0x100000001b3ULL;
    }
    key |= 1;
    std::scoped_lock lock{g_suspect_mutex};
    for (SuspectSite& site : g_suspect_sites) {
        if (site.key == key) {
            ++site.opens;
            return;
        }
        if (site.key == 0) {
            site.key = key;
            site.opens = 1;
            site.stack = Common::MemCensus::Backtrace(2, 7);
            return;
        }
    }
    ++g_suspect_unlisted;
}

/// With the fabric on: the thread that began the open operation (g_op is a plain object: a
/// bind reserved or an operation committed by another thread is counted, coh_op_foreign).
std::atomic<std::thread::id> g_op_thread{};
/// With the fabric on: g_op.open, for the thread that opened it (Tick).
constinit thread_local bool t_op_open = false;

/// The sequence number of an emit through `view`. An open operation's own emits (its binds,
/// its recorded writes, its clear) share the operation's (StampOp's, taken here the same
/// way). Guest memory's signals are the CPU's and always take their own, and so do copies,
/// DMA, inline writes and reports, whatever operation an early return left open.
/// Reached with the fabric on only. `t_op_open`: whether this thread has the operation open
/// (other threads emit through GPU views too, and must not read g_op).
/// (Inlined into EmitRange and EmitImage: it keeps the shape it had when their profiles were
/// taken: a plain thread-local test, the tests in their old order, no call to StampOp.)
u64 Tick(u8 view, u8 kind) noexcept {
    OpState& op = g_op;
    if (view == ViewRam || !t_op_open ||
        (kind != KindBind && kind != KindRecorded && kind != KindClear)) {
        return seq.fetch_add(1) + 1;
    }
    if (op.seq == 0) {
        if (op.reserved) ArmReservations();
        op.seq = seq.fetch_add(1) + 1;
        Nx2Perf::Add(Nx2Perf::Counter::CohOps);
    }
    return op.seq;
}

} // Anonymous namespace

u64 StampStandalone() noexcept {
    const u64 number = seq.fetch_add(1) + 1;
    g_op.stamp = number;
    return number;
}

namespace {
/// Checks the self-tests failed since boot (the measurement window starts the counters at 0
/// long after the boot self-tests ran: the tally is added again every frame)
std::atomic<u64> selftest_failed{0};
} // Anonymous namespace

void FlushOpCounters() noexcept {
    static u64 flushed_accepted = 0;
    static u64 flushed_reserved = 0;
    const u64 accepted = g_op.accepted.load(std::memory_order_relaxed);
    const u64 reserved = g_op.reserved_total.load(std::memory_order_relaxed);
    // (a self-test puts the tallies back: nothing to add then)
    Nx2Perf::Add(Nx2Perf::Counter::CohOps,
                 accepted > flushed_accepted ? accepted - flushed_accepted : 0);
    Nx2Perf::Add(Nx2Perf::Counter::CohReservations,
                 reserved > flushed_reserved ? reserved - flushed_reserved : 0);
    flushed_accepted = accepted;
    flushed_reserved = reserved;
    Nx2Perf::Add(Nx2Perf::Counter::CohSelftestFail,
                 selftest_failed.load(std::memory_order_relaxed));
}

void SelftestFailed(u64 count) noexcept {
    selftest_failed.fetch_add(count, std::memory_order_relaxed);
}

u64 AcceptStandalone() noexcept {
    return mode == Mode::Off ? seq.fetch_add(1) + 1 : 0;
}

void AcceptStandaloneIf(bool accepted) noexcept {
    if (accepted) {
        AcceptStandalone();
    }
}

namespace {
// The counters SelfTestCounters holds: R1's and the transaction's (one run of the enum), and
// the dropped binds
constexpr size_t SelfTestFirst = static_cast<size_t>(Nx2Perf::Counter::CohR1Records);
constexpr size_t SelfTestLast = static_cast<size_t>(Nx2Perf::Counter::CohReachRecordsOnly);
constexpr size_t SelfTestExtra = static_cast<size_t>(Nx2Perf::Counter::CohDroppedBinds);
static_assert(SelfTestLast - SelfTestFirst + 4 <= 48);
} // Anonymous namespace

SelfTestCounters::SelfTestCounters() noexcept {
    for (size_t i = SelfTestFirst; i <= SelfTestLast; ++i) {
        saved[i - SelfTestFirst] = Nx2Perf::counters.values[i].load(std::memory_order_relaxed);
    }
    saved[SelfTestLast - SelfTestFirst + 1] =
        Nx2Perf::counters.values[SelfTestExtra].load(std::memory_order_relaxed);
    saved[SelfTestLast - SelfTestFirst + 2] = g_op.accepted.load(std::memory_order_relaxed);
    saved[SelfTestLast - SelfTestFirst + 3] = g_op.reserved_total.load(std::memory_order_relaxed);
}

SelfTestCounters::~SelfTestCounters() {
    for (size_t i = SelfTestFirst; i <= SelfTestLast; ++i) {
        Nx2Perf::counters.values[i].store(saved[i - SelfTestFirst], std::memory_order_relaxed);
    }
    Nx2Perf::counters.values[SelfTestExtra].store(saved[SelfTestLast - SelfTestFirst + 1],
                                                  std::memory_order_relaxed);
    g_op.accepted.store(saved[SelfTestLast - SelfTestFirst + 2], std::memory_order_relaxed);
    g_op.reserved_total.store(saved[SelfTestLast - SelfTestFirst + 3], std::memory_order_relaxed);
}

void SetEmitClass(u8 fault_class) noexcept {
    t_emit_class = fault_class;
}

bool PageEpochOpen(u64 device_page) noexcept {
    return device_page < EPOCH_PAGES &&
           ((EpochWord(device_page).load(std::memory_order_relaxed) >> EpochShift(device_page)) &
            EpochOpen) != 0;
}

u8 ProdState() noexcept {
    return static_cast<u8>((t_selftest ? 1U : 0U) |
                           (t_materialising != 0 && !t_mat_fault ? 2U : 0U) | t_fabric_only);
}

namespace {
/// The mint itself (EmitRange's end)
u64 MintRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size, u64 publication = 0) noexcept {
    // The oracle observes the publication's own clock tick. A rounded gather emits
    // its coverage for the oracle, but is not another completed store.
    const u64 now = publication != 0 ? publication :
                    (kind == KindCpu && CohDir::on) ? 0 : Tick(view, kind);
    Nx2Perf::Add(Nx2Perf::Counter::CohMints);
    if (CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteEmit(view, certain, 0, device_addr, size, kind);
        if (kind == KindBind || view == ViewRam) CohDir::FeedRange(view, kind, certain, device_addr, size, now);
    }
    return now;
}
} // Anonymous namespace

u64 EmitRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size) noexcept {
    u64 standalone = 0, registration = 0;
    // EDEN_NX2_COH_R1: a newer write (an unprotect or reprotect writes nothing; a CPU store
    // cuts its pages)
    if (kind == KindCpu) {
        R1CpuTouch(device_addr, size, R1FunnelPublish);
        if (!t_materialising || t_mat_fault) {
            CpuMint(certain);
            standalone = t_cpu_seq;
        }
    } else if (kind == KindUnprotect) {
        R1NoteUnprotect(device_addr, size);
    } else if (kind != KindReprotect) {
        R1Cut(device_addr, size, true);
        if (!t_materialising || t_mat_fault) {
            if (CohDir::on && !t_selftest && size && view != ViewRam && view != ViewImage &&
                kind != KindBind) registration = CohDir::ArmWrite(device_addr, device_addr + size);
            standalone = mode == Mode::Off ? AcceptStandalone() : size ? Tick(view, kind) : 0;
        }
    }
    CohDir::ProdRange(view, kind, certain, device_addr, size, standalone, registration); // EDEN_NX2_COH_DIR, every mode
    if (mode == Mode::Off || size == 0) {
        return 0;
    }
    if (t_materialising != 0 && !t_mat_fault) {
        if (FaultHit(FaultMat)) [[unlikely]] {
            return MintRange(view, kind, certain, device_addr, size); // injected: it mints
        }
        Nx2Perf::Add(Nx2Perf::Counter::CohMaterialised);
        return 0;
    }
    if (g_fault.cls != FaultNone) [[unlikely]] {
        const u8 cls = kind == KindBind       ? FaultBind
                       : kind == KindDma      ? FaultDma
                       : kind == KindRecorded ? (t_emit_class != FaultNone ? t_emit_class
                                                                           : u8{FaultBind})
                       : kind == KindInline   ? FaultInline
                       : kind == KindReport   ? FaultReport
                       : kind == KindCpu && !certain ? FaultStore
                                                     : FaultNone;
        if (cls != FaultNone && FaultHit(cls)) {
            return 0;
        }
    }
    if (kind == KindUnprotect) {
        Nx2Perf::Add(Nx2Perf::Counter::CohUnprotects);
        if (CohCensus::on && !t_selftest) [[unlikely]] {
            CohCensus::NoteAnnounce(device_addr, size);
            CohDir::FeedAnnounce(device_addr, size, true); // EDEN_NX2_COH_DIR (a write epoch)
        }
        return 0;
    }
    return MintRange(view, kind, certain, device_addr, size, standalone);
}

u64 EmitImage(u8 kind, bool certain, u64 handle, u64 device_addr, u64 size,
              u64 stamp) noexcept {
    if (mode == Mode::Off || handle == 0) {
        return 0;
    }
    if (t_materialising != 0 && !FaultHit(FaultMat)) {
        Nx2Perf::Add(Nx2Perf::Counter::CohMaterialised);
        return 0;
    }
    if (g_fault.cls != FaultNone &&
        FaultHit(t_emit_class != FaultNone ? t_emit_class : u8{FaultCopy})) [[unlikely]] {
        return 0;
    }
    // A write of its own (KindDma) took its number before the write (StampStandalone): the
    // image's stamp carries the same one
    const u64 now = kind == KindDma && g_op.stamp != 0 ? g_op.stamp : Tick(ViewImage, kind);
    Nx2Perf::Add(Nx2Perf::Counter::CohMints);
    if (CohCensus::on) [[unlikely]] {
        // (a clear's command can follow its emit, in a later pass: the oracle matches it by
        // the guest operation that accepted it)
        CohCensus::NoteEmit(ViewImage, certain, handle, device_addr, size, kind);
    }
    return now;
}

void EmitReport(u64 device_addr, bool has_timestamp, bool mirror) noexcept {
    const bool diverted =
        mirror && Tegra::Nx2SemMirrorOn() && Tegra::Nx2MirrorShadow::Get().Diverts(device_addr);
    if (!diverted) {
        R1Cut(device_addr, has_timestamp ? 16 : 4, true); // EDEN_NX2_COH_R1: a GPU report write
        // (fabric off: its sequence number, unless the census is on: then EmitRange below is
        // reached and takes it, once. Here, not at the return below: this function keeps
        // its shape)
        AcceptStandaloneIf(!CohCensus::on);
    }
    if (mode == Mode::Off && !CohCensus::on) {
        return;
    }
    if (diverted) {
        return; // into the shadow table, not guest memory
    }
    const u64 size = has_timestamp ? 16 : 4;
    const bool direct = Nx2Direct::Pages::AnyIn(device_addr, size);
    if (CohCensus::on) [[unlikely]] {
        if (direct) {
            // The GPU writes it into the window (a recorded copy): a guest operation of its own
            // for the oracle, so two releases to one word are matched one by one
            CohCensus::NoteGuestOp(3);
        }
        CohCensus::NoteCpuStore(device_addr, size, CohCensus::StoreReport);
    }
    (void)EmitRange(direct ? ViewDirect : ViewRam, KindReport, true, device_addr, size);
}

namespace {
/// A bind's sequence number over its reach (the fabric is on). Not through EmitRange: that
/// cuts R1's records for every GPU-side kind, and a bind's cut is made by its funnel, the same
/// in every mode.
u64 MintBind(u8 view, u64 device_addr, u64 size) noexcept {
    if (size == 0) {
        return 0;
    }
    if (g_fault.cls != FaultNone && FaultHit(FaultBind)) [[unlikely]] {
        return 0;
    }
    return MintRange(view, KindBind, false, device_addr, size);
}

/// With the fabric on: `g_op` is used by the thread that began the operation.
void CheckOpThread() noexcept {
    if (g_op_thread.load(std::memory_order_relaxed) != std::this_thread::get_id()) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::CohOpForeign);
    }
}
} // Anonymous namespace

u64 EmitBindReach(u8 view, u64 device_addr, u64 size, u64 limit, bool guessed,
                  bool in_op) noexcept {
    // A bind of the operation being set up is reserved, in every mode: its cut and its
    // sequence number come at the commit, after all of the operation's preparation (a publish
    // that preparation causes must not outrank the write that consumes its bytes), and not at
    // all when the operation is dropped.
    const bool reserve = in_op && g_op.open;
    if (reserve && g_op.reserved < g_op.reservations.size()) {
        bool mint = !(mode == Mode::Off && t_materialising != 0);
        if (mode != Mode::Off) [[unlikely]] {
            CheckOpThread();
            if (t_materialising != 0 && !t_mat_fault && !FaultHit(FaultMat)) {
                // (a copy of bytes, no guest write; an injected fault lets it mint as if the
                // materialisation's guard were missing)
                Nx2Perf::Add(Nx2Perf::Counter::CohMaterialised);
                mint = false;
            }
        }
        g_op.reservations[g_op.reserved++] = {device_addr, size, limit, view, guessed, mint};
        // (coh_reservations, by FlushOpCounters)
        g_op.reserved_total.store(g_op.reserved_total.load(std::memory_order_relaxed) + 1,
                                  std::memory_order_relaxed);
        return 0;
    }
    if (reserve) [[unlikely]] {
        // Past the list: cut where it is made, over the reach its inherit ran over; no
        // sequence number (it would come before the operation is accepted). Counted
        Nx2Perf::Add(Nx2Perf::Counter::CohReserveOverflow);
        if (limit > device_addr) {
            R1Cut(device_addr, limit - device_addr, true);
        }
        return 0;
    }
    // A write of its own (a copy's or a DMA's destination marked written, a fill): accepted
    // where it is called. EDEN_NX2_COH_R1: it is newer (a guessed size by the reach rule)
    R1Cut(device_addr, size, true, guessed);
    if (guessed) {
        // (a write of its own holds the buffer cache's lock only: its reach goes by R1's
        // records, the texture cache is not asked)
        Nx2Perf::Add(Nx2Perf::Counter::CohReachRecordsOnly);
    }
    if (t_materialising == 0) {
        if (mode == Mode::Off && CohDir::on && size != 0 && !guessed) {
            const auto registration = CohDir::ArmWrite(device_addr, device_addr + size);
            const u64 number = seq.fetch_add(1) + 1;
            CohDir::Standalone(view, device_addr, size, number, registration);
        } else {
            AcceptStandalone(); // a fill is no guest write
        }
    }
    if (mode == Mode::Off || size == 0) {
        return 0;
    }
    bool injected = false;
    if (t_materialising != 0 && !t_mat_fault) {
        if (!FaultHit(FaultMat)) {
            Nx2Perf::Add(Nx2Perf::Counter::CohMaterialised); // (it is no write)
            return 0;
        }
        // Injected: as if the materialisation's guard were missing, the bind goes the way of
        // a guest write (its kind and reach class as below)
        injected = true;
    }
    if (guessed) {
        // Outside an operation: nothing can resolve it
        Nx2Perf::Add(Nx2Perf::Counter::CohSuspectOutsideOp);
        return 0;
    }
    // (standalone: its own tick, not a stale operation's; EmitRange's own materialisation
    // test must not roll the injected fault a second time)
    const bool was_fault = t_mat_fault;
    t_mat_fault = was_fault || injected;
    const u64 minted = EmitRange(view, KindDma, false, device_addr, size);
    t_mat_fault = was_fault;
    return minted;
}

void ArmReservations() noexcept {
    if (!CohDir::on || t_selftest) return;
    for (u32 i = 0; i < g_op.reserved; ++i) {
        auto& bind = g_op.reservations[i];
        if (bind.mint && bind.limit > bind.addr) {
#if !defined(NX2_COH_LEGACY_REACH) && !defined(NX2_COH_MEASURE)
            bind.registration = CohDir::Lease::Arm(bind.addr, bind.limit, bind.view == ViewDirect);
            if (!bind.registration)
#endif
                bind.registration = CohDir::ArmWrite(bind.addr, bind.limit);
            const u64 granules = ((bind.limit - 1) >> 16) - (bind.addr >> 16) + 1;
            Nx2Perf::CountCohSite<Nx2Perf::CohSite::Bind>(bind.guessed, granules);
            Nx2Perf::Add(Nx2Perf::Counter::CohBindArm);
            Nx2Perf::Add(Nx2Perf::Counter::CohBindGuess, bind.guessed);
            Nx2Perf::Add(Nx2Perf::Counter::CohBindGranules, granules);
        }
    }
}

std::span<const Reservation> TakeReservations() noexcept {
    OpState& op = g_op;
    const u32 count = std::exchange(op.reserved, 0U);
    return {op.reservations.data(), count};
}

void CommitReservation(const Reservation& reservation, bool mint, bool defer) noexcept {
    // The cut, in every mode, over the reach the inherit ran over. What it still finds no
    // inherit filled (a direct bind, a bind without a buffer copy)
    if (reservation.limit > reservation.addr) {
        const u64 cut = R1Cut(reservation.addr, reservation.limit - reservation.addr, true);
        if (cut != 0) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::CohR1CutUninherited, cut);
        }
    }
    // EDEN_NX2_COH_DIR: the write log, once per accepted bind and only where a sequence number
    // is minted for it: the operation may write, the bind is no materialisation and not
    // suspect. A bound write is a "may": the shader can write any part of its reach
    if (CohDir::on && mint && reservation.mint && reservation.limit > reservation.addr)
        [[unlikely]] {
        const CohDir::Kind own =
            reservation.view == ViewDirect ? CohDir::Kind::Direct : CohDir::Kind::BufCopy;
        Nx2Perf::CountCohSite<Nx2Perf::CohSite::Commit>();
        Nx2Perf::Add(Nx2Perf::Counter::CohBindCommit);
#ifndef NX2_COH_LEGACY_REACH
        if (reservation.registration & CohDir::Lease::Tag) {
#ifdef NX2_COH_DIAG
            CohHold::BindScope applying{g_op.seq};
#endif
            if (CohDir::Lease::Publish(reservation, g_op.seq, defer)) {
                CohDir::lease_fast.store(CohDir::lease_fast.load(std::memory_order_relaxed) + 1,
                                         std::memory_order_relaxed);
                // The independent mint below still runs in shadow/verify mode.
            } else {
                CohDir::Lease::Promote(reservation.addr, reservation.registration);
                CohDir::FeedBind(own, reservation.addr, reservation.limit, g_op.seq,
                                 reservation.registration, defer);
            }
        } else
#endif
        {
            CohDir::FeedBind(own, reservation.addr, reservation.limit, g_op.seq,
                             reservation.registration, defer);
        }
    } else if (reservation.registration) {
        CohDir::CancelWrite(reservation.registration);
    }
    if (mode == Mode::Off || !mint || !reservation.mint) {
        return;
    }
    if (!reservation.guessed) {
        (void)MintBind(reservation.view, reservation.addr, reservation.size);
        return;
    }
    // A guessed bind mints over the reach it was reserved with, the one its inherit and its
    // cut used; without one it is suspect (no other reach is looked up for the mint alone)
    if (reservation.limit <= reservation.addr) {
        Nx2Perf::Add(Nx2Perf::Counter::CohSuspectBinds);
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohPossibleBinds);
    (void)MintBind(reservation.view, reservation.addr,
                   (std::min)(reservation.size, reservation.limit - reservation.addr));
}

void Invalidate(u64 device_addr, u64 size) noexcept {
    // EDEN_NX2_COH_R1: a CPU write announced (store traps, host stores, bulk invalidations):
    // its pages' record bytes go (page-granular)
    R1CpuTouch(device_addr, size, R1FunnelAnnounce);
    CohDir::ProdAnnounce(device_addr, size); // EDEN_NX2_COH_DIR, every mode
    if (mode == Mode::Off || size == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohInvalidates);
    if (CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteAnnounce(device_addr, size);
    }
}

void OnCpuWrite(u64 device_addr, u64 size) noexcept {
    if (CohCensus::on) [[unlikely]] {
        CohCensus::NoteCpuStore(device_addr, size, CohCensus::StoreHost);
    }
    Invalidate(device_addr, size);
}

void StoreMarked(u64 device_addr, u64 size) noexcept {
    // EDEN_NX2_COH_R1, measurement only (the counters on): every marked store is looked at
    // again at its section's end, whatever the fabric mode
    if (Nx2Perf::enabled) [[unlikely]] {
        R1NoteMarked(device_addr, size);
    }
    // (2C-c: in every fabric mode; EDEN_NX2_COH_MARKED=0: only with the fabric on, as before)
    if (marked_noted == 0 || size == 0) {
        return;
    }
    // (the oracle tells marked from collected; an overflow is marked too: its publish is lost)
    if (CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteHostMarked(device_addr, size);
    }
    StoreNotes& notes = t_store_notes;
    if (notes.count == notes.ranges.size()) [[unlikely]] {
        StoreOverflow(device_addr, size); // (published with the section, as part of a hull)
        Nx2Perf::Add(Nx2Perf::Counter::CohStoreOverflow);
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohStoreMarked);
    notes.ranges[notes.count++] = {device_addr, size};
}

namespace {
/// The exact-store table (EDEN_NX2_EXACT_STORES), in shards by chunk: open-addressed (linear
/// probing, backward-shift deletion, no allocation), from a 64-byte chunk's device address to
/// the byte mask of the stores collected there that no gather took. Each shard has its leaf
/// lock: taken under the page lock (a store's section end, the landing, the transfer, the
/// gather's take), never around a wait.
/// A taken entry stays with nothing pending: every collector that collected the chunk gathers
/// it (one callback each, on the back thread with draw prep, where the collector is not
/// known), and the later ones find it and inline nothing. Such entries go when the shard needs
/// room; one gone too early makes a later collect of the chunk inline it whole (as before).
constexpr u64 ExactCores = 4;          // shards
constexpr u64 ExactSlotsBits = 15;     // 32 Ki slots a shard
constexpr u64 ExactSlots = u64{1} << ExactSlotsBits;
constexpr u64 ExactMaxUsed = ExactSlots * 3 / 4;
struct ExactSlot {
    u64 key = 0;  ///< chunk | 1 (0: empty)
    u64 mask = 0; ///< bytes pending: stored or repaired, not taken by a gather yet
    /// ... of them, the bytes a store that happened wrote (2C-c: the stored mask; mask without
    /// these is the repair mask: re-marks and maintenance, which publish and cancel nothing)
    u64 stored = 0;
};
struct ExactShard {
    std::mutex mutex;
    u64 used = 0;
    std::array<ExactSlot, ExactSlots> slots{};
};
std::array<ExactShard, ExactCores> g_exact;

constexpr u64 ExactHome(u64 chunk) noexcept {
    return ((chunk >> 6) * 0x9E3779B97F4A7C15ULL) >> (64 - ExactSlotsBits);
}

/// The slot holding `chunk`, or the empty slot that would take it
ExactSlot& ExactFind(ExactShard& shard, u64 chunk) noexcept {
    for (u64 i = ExactHome(chunk);; i = (i + 1) & (ExactSlots - 1)) {
        ExactSlot& slot = shard.slots[i];
        if (slot.key == 0 || slot.key == (chunk | 1)) {
            return slot;
        }
    }
}

/// Removes the entry in `slot` (backward-shift deletion keeps probe chains whole)
void ExactErase(ExactShard& shard, ExactSlot& slot) noexcept {
    u64 hole = static_cast<u64>(&slot - shard.slots.data());
    for (u64 i = (hole + 1) & (ExactSlots - 1);; i = (i + 1) & (ExactSlots - 1)) {
        ExactSlot& next = shard.slots[i];
        if (next.key == 0) {
            break;
        }
        const u64 home = ExactHome(next.key & ~u64{1});
        // Moves back when its home is not in (hole, i]
        if (((i - home) & (ExactSlots - 1)) >= ((i - hole) & (ExactSlots - 1))) {
            shard.slots[hole] = next;
            hole = i;
        }
    }
    shard.slots[hole] = {};
    --shard.used;
    exact_entries.fetch_sub(1, std::memory_order_relaxed);
}

/// The byte mask of [begin, end) inside the chunk at `chunk`
constexpr u64 ByteMask(u64 chunk, u64 begin, u64 end) noexcept {
    const u64 lo = (std::max)(begin, chunk) - chunk;
    const u64 hi = (std::min)(end, chunk + 64) - chunk;
    return hi - lo >= 64 ? ~u64{0} : ((u64{1} << (hi - lo)) - 1) << lo;
}

/// Records a store of collector `core` on [device_addr, device_addr + size): its bytes, or with
/// `bytes` false a marker only (a store that failed: nothing to inline)
ExactShard& ShardOf(u64 chunk) noexcept {
    return g_exact[(chunk >> 6) & (ExactCores - 1)];
}

void ExactInsert(u64 device_addr, u64 size, bool bytes, bool stored = true) noexcept {
    const u64 end = device_addr + size;
    for (u64 chunk = device_addr & ~u64{63}; chunk < end; chunk += 64) {
        ExactShard& shard = ShardOf(chunk);
        std::scoped_lock lock{shard.mutex};
        ExactSlot* slot = &ExactFind(shard, chunk);
        if (slot->key == 0 && shard.used >= ExactMaxUsed) {
            // Full: entries with nothing pending (taken, not gathered again) go first
            for (u64 i = 0; i < ExactSlots;) {
                if (shard.slots[i].key != 0 && shard.slots[i].mask == 0) {
                    ExactErase(shard, shard.slots[i]);
                } else {
                    ++i;
                }
            }
            slot = &ExactFind(shard, chunk);
        }
        ExactSlot& entry = *slot;
        if (entry.key == 0) {
            if (shard.used >= ExactMaxUsed) {
                // No room even for this store: from now on every chunk counts as unknown
                // (whole-chunk fallback everywhere, for good), so no later entry of this chunk
                // can stand for this store's bytes (counted, a gate counter)
                Nx2Perf::Add(Nx2Perf::Counter::CohExactFull);
                exact_degraded.store(true, std::memory_order_relaxed);
                continue;
            }
            entry.key = chunk | 1;
            entry.mask = 0;
            ++shard.used;
            exact_entries.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 mask = bytes ? ByteMask(chunk, device_addr, end) : 0;
        entry.mask |= mask;
        entry.stored |= stored ? mask : 0;
    }
}

/// A device unmap: every collector's entries in the range go
void ExactDrop(u64 device_addr, u64 size) noexcept {
    if (exact_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    const u64 begin = device_addr & ~u64{63};
    const u64 end = device_addr + size;
    if ((end - begin) / 64 > ExactSlots) {
        // A large range: scan the shards (an erase shifts entries back: look again)
        for (ExactShard& shard : g_exact) {
            std::scoped_lock lock{shard.mutex};
            for (u64 i = 0; i < ExactSlots && shard.used != 0;) {
                ExactSlot& slot = shard.slots[i];
                const u64 chunk = slot.key & ~u64{1};
                if (slot.key != 0 && chunk >= begin && chunk < end) {
                    ExactErase(shard, slot);
                } else {
                    ++i;
                }
            }
        }
        return;
    }
    for (u64 chunk = begin; chunk < end; chunk += 64) {
        ExactShard& shard = ShardOf(chunk);
        std::scoped_lock lock{shard.mutex};
        ExactSlot& slot = ExactFind(shard, chunk);
        if (slot.key != 0) {
            ExactErase(shard, slot);
        }
    }
}
} // Anonymous namespace

u64 ExactTake(u64 device_addr, u64 size, u64* masks, u64* stored) noexcept {
    const u64 begin = device_addr & ~u64{63};
    const u64 chunks = (device_addr + size - begin + 63) / 64;
    std::fill_n(masks, chunks, u64{0});
    if (exact_entries.load(std::memory_order_acquire) == 0) {
        return 0; // (under the page's store lock: every insert of this page is seen)
    }
    u64 present = 0;
    for (u64 i = 0; i < chunks; ++i) {
        const u64 chunk = begin + i * 64;
        ExactShard& shard = ShardOf(chunk);
        std::scoped_lock lock{shard.mutex};
        if (shard.used == 0) {
            continue;
        }
        ExactSlot& slot = ExactFind(shard, chunk);
        if (slot.key != 0) {
            // Taken: applied now; the entry stays with nothing pending (see above)
            present |= u64{1} << i;
            masks[i] = std::exchange(slot.mask, u64{0});
            if (stored) {
                stored[i] = slot.stored;
            }
            slot.stored = 0;
        }
    }
    if (exact_degraded.load(std::memory_order_relaxed)) {
        return 0; // (degraded: every chunk unknown; the caller inlines the chunks whole)
    }
    return present;
}

template <bool stored_only>
static u64 PeekFragments(u64 page, u64* masks, u64 which) noexcept {
    std::fill_n(masks, 64, u64{0});
    if (exact_entries.load(std::memory_order_acquire) == 0 ||
        exact_degraded.load(std::memory_order_relaxed)) {
        return 0; // (empty, read under the page's store lock; or degraded: every chunk unknown)
    }
    u64 present = 0;
    for (u64 bits = which; bits != 0; bits &= bits - 1) {
        const u64 i = static_cast<u64>(std::countr_zero(bits));
        const u64 chunk = page + i * 64;
        ExactShard& shard = ShardOf(chunk);
        std::scoped_lock lock{shard.mutex};
        if (shard.used == 0) {
            continue;
        }
        const ExactSlot& slot = ExactFind(shard, chunk);
        if (slot.key != 0) {
            masks[i] = stored_only ? slot.stored : slot.mask;
            present |= u64{1} << i;
            if constexpr (!stored_only) {
                ExactNoteRepair(slot.mask & ~slot.stored);
            }
        }
    }
    return present;
}

u64 ExactPeekPage(u64 page, u64* masks, u64 which) noexcept {
    return PeekFragments<false>(page, masks, which);
}

u64 ExactStoredPage(u64 page, u64* masks, u64 which) noexcept {
    return PeekFragments<true>(page, masks, which);
}

namespace {
// EDEN_NX2_COH_R1: the records (few: one per recent constant clear of a buffer-backed range)
struct R1Rec {
    u64 begin;
    u64 end;
    u32 pattern;
    u64 image_begin; ///< the clear's original extent (the reach rule, after fragmentation)
    u64 image_end;
};
std::mutex r1_mutex;
std::vector<R1Rec> r1_recs;
/// The installing interval (R1Reserve; under r1_mutex): what is left of the reserved bytes.
/// While it is open r1_recs holds a record of no bytes ({0, 0}) with the reservation's extent
/// as its image: it keeps r1_live and the hull, the CPU side's lock-free tests, on the
/// reservation, and no range test of a record finds it.
bool r1_reserving = false;
std::vector<std::pair<u64, u64>> r1_reserved;
[[gnu::noinline]] void R1ReserveCut(u64 begin, u64 end) noexcept;
[[gnu::noinline]] void R1InstallReserved(u64 begin, u64 end) noexcept;

// Under r1_mutex: [begin, end) leaves every record (split as needed); `pred` picks which.
template <typename Pred>
u64 R1Subtract(u64 begin, u64 end, Pred&& pred) {
    u64 cut = 0;
    std::vector<R1Rec> rest;
    for (auto it = r1_recs.begin(); it != r1_recs.end();) {
        if (it->end <= begin || end <= it->begin || !pred(*it)) {
            ++it;
            continue;
        }
        cut += (std::min)(it->end, end) - (std::max)(it->begin, begin);
        if (it->begin < begin) {
            rest.push_back({it->begin, begin, it->pattern, it->image_begin, it->image_end});
        }
        if (end < it->end) {
            rest.push_back({end, it->end, it->pattern, it->image_begin, it->image_end});
        }
        it = r1_recs.erase(it);
    }
    r1_recs.insert(r1_recs.end(), rest.begin(), rest.end());
    return cut;
}

// The records' hull (lock-free pre-check of the CPU-side calls; a record made meanwhile is a
// guest race between the store and the GPU clear)
std::atomic<u64> r1_hull_begin{~u64{0}};
std::atomic<u64> r1_hull_end{0};

// Exact lock-free negative test for accepted image writes. A concurrent change or a
// longer list takes the locked path; reservations carry no bytes to invalidate.
struct PublishedR1 { std::atomic<u64> begin{}, end{}; };
std::array<PublishedR1, 16> r1_images{};
std::atomic<u32> r1_revision{};
void R1Publish() {
    r1_revision.fetch_add(1);
    std::atomic_thread_fence(std::memory_order_release);
    size_t index = 0;
    for (const auto& rec : r1_recs) {
        if (index == r1_images.size()) break;
        r1_images[index].begin.store(rec.begin, std::memory_order_relaxed);
        r1_images[index++].end.store(rec.end, std::memory_order_relaxed);
    }
    u64 lo = ~u64{0};
    u64 hi = 0;
    for (const R1Rec& rec : r1_recs) {
        lo = (std::min)(lo, rec.image_begin);
        hi = (std::max)(hi, rec.image_end);
    }
    r1_hull_begin.store(lo, std::memory_order_relaxed);
    r1_hull_end.store(hi, std::memory_order_relaxed);
    r1_live.store(static_cast<u32>(r1_recs.size()), std::memory_order_release);
    r1_revision.fetch_add(1);
    r1_epoch.fetch_add(1, std::memory_order_release);
}

bool R1Unchanged(u32 version) noexcept {
    // Pair with the fence after the odd revision. A relaxed range read that
    // observed any replacement cannot validate against the old even revision.
    std::atomic_thread_fence(std::memory_order_acquire);
    return !(version & 1) && r1_revision.load() == version;
}

bool R1InHull(u64 begin, u64 end) {
    return begin < r1_hull_end.load(std::memory_order_relaxed) &&
           r1_hull_begin.load(std::memory_order_relaxed) < end;
}

constexpr u64 R1_PAGE = u64{1} << 12; // the buffer cache tracker's page (Core::DEVICE_PAGESIZE)
std::vector<R1PendingRun> r1_pending_pages;

// Under r1_mutex: the runs of whole pages [begin, end) no record holds a byte of, appended to
// `out` (`cpu`: given up by a CPU write).
void R1FreeRuns(u64 begin, u64 end, bool cpu, std::vector<R1PendingRun>& out) {
    std::vector<std::pair<u64, u64>> held;
    for (const R1Rec& rec : r1_recs) {
        const u64 lo = (std::max)(rec.begin & ~(R1_PAGE - 1), begin);
        const u64 hi = (std::min)((rec.end + R1_PAGE - 1) & ~(R1_PAGE - 1), end);
        if (lo < hi) {
            held.emplace_back(lo, hi);
        }
    }
    std::ranges::sort(held);
    u64 at = begin;
    for (const auto& [lo, hi] : held) {
        if (at < lo) {
            out.push_back({at, lo, cpu});
        }
        at = (std::max)(at, hi);
    }
    if (at < end) {
        out.push_back({at, end, cpu});
    }
}

// Under r1_mutex: the pages of [begin, end) with no record byte left owe no repair (`cpu`: given
// up by a CPU write), queued as runs.
void R1QueueFreePages(u64 begin, u64 end, bool cpu = false) {
    R1FreeRuns(begin & ~(R1_PAGE - 1), (end + R1_PAGE - 1) & ~(R1_PAGE - 1), cpu,
               r1_pending_pages);
    if (!r1_pending_pages.empty()) {
        r1_pending.store(true, std::memory_order_release);
    }
}
} // Anonymous namespace

void R1Record(u64 begin, u64 end, u32 pattern, u64 image_begin, u64 image_end, u64 stamp) noexcept {
    if (image_end <= image_begin) {
        image_begin = begin;
        image_end = end;
    }
    try {
        std::unique_lock lock{r1_mutex};
        const bool cut = r1_reserving && (r1_reserved.size() != 1 ||
            r1_reserved[0].first > begin || r1_reserved[0].second < end);
        R1Subtract(begin, end, [](const R1Rec&) { return true; });
        r1_recs.push_back({begin, end, pattern, (std::min)(image_begin, begin),
                           (std::max)(image_end, end)});
        R1InstallReserved(begin, end); // (2C-c: out of line, this function keeps its shape)
        Nx2Perf::Add(Nx2Perf::Counter::CohR1Records);
        R1Publish();
        if (!stamp) return;
        if (!cut) {
            lock.unlock();
            CohDir::FeedConst(begin, end, pattern, image_begin, image_end, stamp);
            return;
        }
        // A store during installation leaves holes. Never re-create an obligation
        // for them on the directory side of the same accepted clear.
        std::vector<std::pair<u64, u64>> surviving;
        for (const auto& rec : r1_recs) {
            if (rec.begin < end && begin < rec.end)
                surviving.emplace_back((std::max)(begin, rec.begin), (std::min)(end, rec.end));
        }
        lock.unlock();
        for (auto [lo, hi] : surviving)
            CohDir::FeedConst(lo, hi, pattern, image_begin, image_end, stamp);
        if (surviving.empty()) CohHold::ReleaseUnused(begin, end);
    } catch (...) {
    }
}

void R1Reserve(u64 begin, u64 end) noexcept {
    if (end <= begin) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        std::erase_if(r1_recs, [](const R1Rec& rec) { return rec.end == 0; });
        r1_reserved.assign(1, {begin, end});
        r1_reserving = true;
        r1_recs.push_back({0, 0, 0, begin, end});
        Nx2Perf::Add(Nx2Perf::Counter::CohR1Reserves);
        R1Publish();
    } catch (...) {
    }
}

void R1ReserveEnd() noexcept {
    try {
        std::scoped_lock lock{r1_mutex};
        if (!r1_reserving) {
            return; // (installed, or never reserved)
        }
        r1_reserving = false;
        r1_reserved.clear();
        std::erase_if(r1_recs, [](const R1Rec& rec) { return rec.end == 0; });
        R1Publish();
    } catch (...) {
        r1_reserving = false; // (nothing is installed from it)
    }
}

namespace {
// R1Record, under r1_mutex, after the record over [begin, end) is in: with a reservation open,
// the record keeps only what no CPU publication took since the reservation, which was made
// before the clear's number (StoresOver: those stores are newer than the clear). The
// reservation ends.
void R1InstallReserved(u64 begin, u64 end) noexcept {
    if (!r1_reserving) {
        return;
    }
    try {
        // (the remnants are in address order: one range, cut in place)
        std::vector<std::pair<u64, u64>> gaps;
        u64 at = begin;
        for (const auto& [lo, hi] : r1_reserved) {
            const u64 from = (std::max)(lo, begin);
            const u64 to = (std::min)(hi, end);
            if (from >= to) {
                continue;
            }
            if (at < from) {
                gaps.emplace_back(at, from);
            }
            at = to;
        }
        if (at < end) {
            gaps.emplace_back(at, end);
        }
        u64 rejected = 0;
        for (const auto& [lo, hi] : gaps) {
            rejected += R1Subtract(lo, hi, [](const R1Rec&) { return true; });
        }
        if (rejected != 0) {
            Nx2Perf::Add(Nx2Perf::Counter::CohR1StoresOver, rejected);
            R1QueueFreePages(begin, end, true); // (armed for the record, and without one now)
        }
    } catch (...) {
        // (no record rather than one over a store)
        std::erase_if(r1_recs,
                      [&](const R1Rec& rec) { return rec.begin < end && begin < rec.end; });
    }
    r1_reserving = false;
    r1_reserved.clear();
    std::erase_if(r1_recs, [](const R1Rec& rec) { return rec.end == 0; });
}

// Under r1_mutex, a CPU publication or an unmap over [begin, end): out of the reservation
void R1ReserveCut(u64 begin, u64 end) noexcept {
    if (!r1_reserving) [[likely]] {
        return;
    }
    try {
        std::vector<std::pair<u64, u64>> rest;
        for (const auto& [lo, hi] : r1_reserved) {
            if (hi <= begin || end <= lo) {
                rest.emplace_back(lo, hi);
                continue;
            }
            if (lo < begin) {
                rest.emplace_back(lo, begin);
            }
            if (end < hi) {
                rest.emplace_back(end, hi);
            }
        }
        r1_reserved = std::move(rest);
    } catch (...) {
        r1_reserved.clear(); // (nothing is installed)
    }
}
} // Anonymous namespace

u64 R1Cut(u64 device_addr, u64 size, bool gpu, bool guessed) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0) {
        return 0;
    }
    u64 cut = 0;
    try {
        std::scoped_lock lock{r1_mutex};
        const u64 begin = device_addr;
        u64 end = device_addr + size;
        if (guessed) {
            // A guessed size: only the fragments of the image whose original extent holds the
            // base, from the base to that image's end (plan reach classes)
            const auto holder = std::ranges::find_if(r1_recs, [&](const R1Rec& rec) {
                return rec.image_begin <= device_addr && device_addr < rec.image_end;
            });
            const u64 limit = holder != r1_recs.end() ? (std::min)(end, holder->image_end) : begin;
            u64 suspect = 0;
            for (const R1Rec& rec : r1_recs) {
                // the overlap past the cut (bound-only): kept
                const u64 lo = (std::max)(rec.begin, limit);
                const u64 hi = (std::min)(rec.end, end);
                suspect += hi > lo ? hi - lo : 0;
            }
            Nx2Perf::Add(Nx2Perf::Counter::CohR1Suspect, suspect);
            end = limit;
            if (end <= begin) {
                return 0;
            }
        }
        R1ReserveCut(begin, end);
        cut = R1Subtract(begin, end, [](const R1Rec&) { return true; });
        if (cut != 0) {
            Nx2Perf::Add(gpu ? Nx2Perf::Counter::CohR1GpuCut : Nx2Perf::Counter::CohR1UnmapCut,
                         cut);
            R1QueueFreePages(begin, end);
            R1Publish(); // (only a real change moves the epoch)
        }
    } catch (...) {
    }
    return cut;
}

namespace {
/// Under r1_mutex: the end of the reach of a guessed write bind over [device_addr, end): the
/// furthest end of a recorded image that holds `device_addr`, `device_addr` when none does.
u64 R1HolderLimit(u64 device_addr, u64 end) {
    u64 limit = device_addr;
    for (const R1Rec& rec : r1_recs) {
        if (rec.image_begin <= device_addr && device_addr < rec.image_end) {
            limit = (std::max)(limit, (std::min)(end, rec.image_end));
        }
    }
    return limit;
}

/// The texture cache's part of a guessed reach (not under r1_mutex: it calls out): the end of
/// the image that holds `device_addr`, clipped to `end`; `device_addr` when none does or the
/// query cannot answer here.
u64 ImageLimit(u64 device_addr, u64 end) noexcept {
    const ImageEndQuery query = image_end_query;
    const u64 image_end = query.fn != nullptr ? query.fn(query.self, device_addr) : 0;
    return image_end > device_addr ? (std::min)(end, image_end) : device_addr;
}
} // Anonymous namespace

u64 GuessedLimit(u64 device_addr, u64 size) noexcept {
    if (size == 0) {
        return device_addr;
    }
    return (std::max)(ImageLimit(device_addr, device_addr + size),
                      R1GuessedLimit(device_addr, size));
}

u64 GuessedReadLimit(u64 device_addr, u64 size, u8* source) noexcept {
    if (size == 0) {
        return device_addr;
    }
    const u64 end = device_addr + size;
    u64 limit = ImageLimit(device_addr, end); // (before r1_mutex: it calls out)
    u8 from = limit > device_addr ? 1 : 0;
    const ImageEndQuery query = image_end_query;
    if (query.held == nullptr || !query.held(query.self)) {
        from |= 4;
    }
    if (r1_live.load(std::memory_order_acquire) != 0) {
        try {
            std::scoped_lock lock{r1_mutex};
            const u64 recorded = R1HolderLimit(device_addr, end);
            from |= recorded > device_addr ? 2 : 0;
            limit = (std::max)(limit, recorded);
        } catch (...) {
        }
    }
    if (source != nullptr) {
        *source = from;
    }
    return limit;
}

u64 R1GuessedLimit(u64 device_addr, u64 size) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0) {
        return device_addr;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        const u64 end = device_addr + size;
        const u64 limit = R1HolderLimit(device_addr, end);
        u64 suspect = 0;
        for (const R1Rec& rec : r1_recs) {
            // the overlap past the reach (bound-only): kept
            const u64 lo = (std::max)(rec.begin, limit);
            const u64 hi = (std::min)(rec.end, end);
            suspect += hi > lo ? hi - lo : 0;
        }
        Nx2Perf::Add(Nx2Perf::Counter::CohR1Suspect, suspect);
        return limit;
    } catch (...) {
        return device_addr;
    }
}

namespace {
// Under r1_mutex: the CPU-side cuts by funnel {cuts, bytes}; the read-fault unprotects that met
// a record
std::array<std::array<u64, 3>, R1FunnelCount> r1_funnel_cuts{}; // {cuts, bytes, uncovered}
u32 r1_cut_logs = 0;
u64 r1_unprotect_owed = 0;
u64 r1_writeback_owed = 0;
u64 r1_marked_end_live = 0;
// Under r1_mutex
bool R1AnyRecordIn(u64 begin, u64 end) {
    for (const R1Rec& rec : r1_recs) {
        if (rec.begin < end && begin < rec.end) {
            return true;
        }
    }
    return false;
}
constexpr std::array<const char*, R1FunnelCount> R1FunnelNames{
    "other", "announce",     "publish",        "section_end",  "batch",
    "write_memory", "gc", "transfer_write", "transfer_read"};
} // Anonymous namespace

void R1CpuTouch(u64 device_addr, u64 size, u8 funnel) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0) {
        return;
    }
    const std::array<std::pair<u64, std::size_t>, 1> range{{{device_addr, size}}};
    R1CpuTouchBatch(range, funnel);
}

void R1NoteUnprotect(u64 device_addr, u64 size) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0 ||
        !R1InHull(device_addr, device_addr + size)) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        r1_unprotect_owed += R1AnyRecordIn(device_addr, device_addr + size);
    } catch (...) {
    }
}

namespace {
// After a cut's log line: who notified it, as return addresses (to be resolved against
// Coh::R1CpuTouchBatch's own address in the same line; the binary may be slid)
void R1LogCutCallers() noexcept {
    try {
        std::array<void*, 14> frames{};
        const int depth = backtrace(frames.data(), static_cast<int>(frames.size()));
        std::string callers;
        for (int f = 1; f < depth; ++f) {
            callers += fmt::format(" {:#x}", reinterpret_cast<uintptr_t>(frames[f]));
        }
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_R1 cut callers:{} (R1CpuTouchBatch at {:#x})",
                 callers,
                 reinterpret_cast<uintptr_t>(static_cast<void (*)(
                     std::span<const std::pair<u64, std::size_t>>, u8) noexcept>(
                     &R1CpuTouchBatch)));
    } catch (...) {
    }
}

// StoreMarked, with the counters on: every marked range, unfiltered (a record made between the
// announce and the section's end must be seen: the filter is at the end)
void R1NoteMarked(u64 device_addr, u64 size) noexcept {
    R1Marked& marked = t_r1_marked;
    if (size != 0 && marked.count < marked.ranges.size()) {
        marked.ranges[marked.count++] = {device_addr, size};
    }
}

// StoreSectionEnd, with the counters on, under the page lock: the marked stores of this section
// that happened and have a record live over their bytes now
void R1MarkedSectionEnd(bool stored) noexcept {
    R1Marked& marked = t_r1_marked;
    if (marked.count != 0 && stored && r1_live.load(std::memory_order_acquire) != 0) {
        try {
            std::scoped_lock lock{r1_mutex};
            for (u32 i = 0; i < marked.count; ++i) {
                r1_marked_end_live += R1AnyRecordIn(
                    marked.ranges[i].first, marked.ranges[i].first + marked.ranges[i].second);
            }
        } catch (...) {
        }
    }
    marked.count = 0;
}
} // Anonymous namespace

void R1NoteWriteBack(u64 device_addr, u64 size) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0 ||
        !R1InHull(device_addr, device_addr + size)) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        r1_writeback_owed += R1AnyRecordIn(device_addr, device_addr + size);
    } catch (...) {
    }
}

u64 R1FunnelCuts(u8 funnel) noexcept {
    std::scoped_lock lock{r1_mutex};
    return r1_funnel_cuts[(std::min<size_t>)(funnel, R1FunnelCount - 1)][0];
}

void R1LogCuts() noexcept {
    try {
        std::string line;
        u64 unprotects = 0;
        {
            std::scoped_lock lock{r1_mutex};
            for (size_t i = 0; i < r1_funnel_cuts.size(); ++i) {
                if (r1_funnel_cuts[i][0] != 0) {
                    line += fmt::format(" {}={}/{}/{}", R1FunnelNames[i], r1_funnel_cuts[i][0],
                                        r1_funnel_cuts[i][1], r1_funnel_cuts[i][2]);
                }
            }
            if (line.empty()) {
                line = " none";
            }
            unprotects = r1_unprotect_owed;
            line += fmt::format("; read-fault unprotects over a record: {}; image write-backs "
                                "over a record: {}; marked stores ending over a live record: {}",
                                unprotects, r1_writeback_owed, r1_marked_end_live);
        }
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_R1 CPU-side cuts by funnel (cuts / bytes / of those outside the "
                 "notified range):{}",
                 line);
    } catch (...) {
    }
}

void R1CpuTouchBatch(std::span<const std::pair<u64, std::size_t>> ranges, u8 funnel) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || ranges.empty()) {
        return;
    }
    // (`funnel` is settled at the first cut below, not here: most calls cut nothing)
    // (lock-free: most CPU accesses are nowhere near a record)
    bool near = false;
    for (const auto& [address, bytes] : ranges) {
        near |= bytes != 0 && R1InHull(address & ~(R1_PAGE - 1),
                                       (address + bytes + R1_PAGE - 1) & ~(R1_PAGE - 1));
    }
    if (!near) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        u64 cut = 0;
        u64 uncovered_total = 0;
        for (const auto& [address, bytes] : ranges) {
            if (bytes == 0) {
                continue;
            }
            // Whole pages: the CPU's bytes there are newer (or the page is the CPU's now)
            const u64 first = address & ~(R1_PAGE - 1);
            const u64 last = (address + bytes + R1_PAGE - 1) & ~(R1_PAGE - 1);
            R1ReserveCut(first, last); // (2C-c: a clear being installed loses these pages)
            // Measured (plan amendment 5): the record bytes on the touched pages that the write
            // itself does not cover. Those are the bytes whose constant the page-wide cut gives
            // up; 0 when the write covers the record's pages whole.
            u64 uncovered = 0;
            u64 rec_begin = ~u64{0};
            u64 rec_end = 0;
            for (const R1Rec& rec : r1_recs) {
                const u64 lo = (std::max)(rec.begin, first);
                const u64 hi = (std::min)(rec.end, last);
                if (lo >= hi) {
                    continue;
                }
                rec_begin = (std::min)(rec_begin, rec.begin);
                rec_end = (std::max)(rec_end, rec.end);
                const u64 stop = address + bytes;
                uncovered += (std::min)(hi, (std::max)(lo, address)) - lo;
                uncovered += hi - (std::max)(lo, (std::min)(hi, stop));
            }
            const u64 removed = R1Subtract(first, last, [](const R1Rec&) { return true; });
            if (removed != 0) {
                if (cut == 0 && Nx2Perf::enabled && t_r1_funnel != R1FunnelOther) {
                    // An ownership transfer cuts through BufferCache::WriteMemory first:
                    // counted as the transfer it is (measurement only)
                    funnel = t_r1_funnel;
                }
                cut += removed;
                uncovered_total += uncovered;
                R1QueueFreePages(first, last, true);
                if (funnel != R1FunnelOther && r1_cut_logs < 32) {
                    ++r1_cut_logs;
                    // (the range is what the funnel was told, not the bytes stored)
                    LOG_INFO(Render_Vulkan,
                             "EDEN_NX2_COH_R1 cut ({}): notified range {:#x}+{:#x} pages "
                             "{:#x}..{:#x} over record(s) {:#x}..{:#x}: {} record bytes cut, {} "
                             "of them outside the notified range ({})",
                             R1FunnelNames[(std::min<size_t>)(funnel, R1FunnelCount - 1)],
                             address, bytes, first, last, rec_begin, rec_end, removed, uncovered,
                             uncovered == 0 ? "the notification covers them whole"
                                            : "constant given up");
                    R1LogCutCallers(); // (out of line: this function keeps its shape)
                }
            }
        }
        Nx2Perf::Add(Nx2Perf::Counter::CohR1CpuCut, cut);
        if (cut != 0) {
            auto& tally = r1_funnel_cuts[(std::min<size_t>)(funnel, R1FunnelCount - 1)];
            ++tally[0];
            tally[1] += cut;
            tally[2] += uncovered_total;
            R1Publish();
        }
    } catch (...) {
    }
}

void R1NoteBypass(u64 device_addr, u64 size) noexcept {
    if (r1_live.load(std::memory_order_acquire) != 0 &&
        R1InHull(device_addr, device_addr + size) && R1Overlaps(device_addr, size)) {
        Nx2Perf::Add(Nx2Perf::Counter::CohR1BypassReads);
    }
}

void R1TakePending(std::vector<R1PendingRun>& out) noexcept {
    out.clear();
    if (!r1_pending.load(std::memory_order_acquire)) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        try {
            for (const R1PendingRun& run : r1_pending_pages) {
                R1FreeRuns(run.begin, run.end, run.cpu, out);
            }
        } catch (...) {
            out.clear(); // (all of it stays pending)
            return;
        }
        r1_pending_pages.clear(); // (keeps its capacity)
        r1_pending.store(false, std::memory_order_relaxed);
    } catch (...) {
    }
}

void R1Requeue(std::span<const R1PendingRun> runs) noexcept {
    if (runs.empty()) {
        return;
    }
    try {
        std::scoped_lock lock{r1_mutex};
        r1_pending_pages.insert(r1_pending_pages.end(), runs.begin(), runs.end());
        r1_pending.store(true, std::memory_order_release);
    } catch (...) {
    }
}

u32 R1Extents(std::pair<u64, u64>* out, u32 max, u64& epoch) noexcept {
    try {
        std::scoped_lock lock{r1_mutex};
        epoch = r1_epoch.load(std::memory_order_relaxed);
        if (r1_recs.size() <= max) {
            u32 count = 0;
            for (const R1Rec& rec : r1_recs) {
                out[count++] = {rec.begin, rec.end};
            }
            return count;
        }
        u64 lo = ~u64{0};
        u64 hi = 0;
        for (const R1Rec& rec : r1_recs) {
            lo = (std::min)(lo, rec.begin);
            hi = (std::max)(hi, rec.end);
        }
        out[0] = {lo, hi};
        return 1;
    } catch (...) {
        // (everything, until the next change)
        epoch = r1_epoch.load(std::memory_order_acquire);
        out[0] = {0, ~u64{0}};
        return max != 0 ? 1 : 0;
    }
}

void R1ListSelfTest() noexcept {
    if (!r1_on) {
        return;
    }
    static std::atomic<bool> ran{};
    if (ran.exchange(true)) {
        return;
    }
    // Synthetic pages at the end of the device address space (no mapping uses them)
    constexpr u64 Base = (u64{1} << 36) - 0x40000;
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    std::optional<SelfTestCounters> counters_held{std::in_place}; // (until the tally below)
    std::vector<R1PendingRun> pending;
    const auto take = [&] { // (the pages taken)
        R1TakePending(pending);
        u64 pages = 0;
        for (const R1PendingRun& run : pending) {
            pages += (run.end - run.begin) / R1_PAGE;
        }
        return pages;
    };
    // 1. Repeat clear before any sync: the first record is dropped by the second clear's image
    //    write (its pages queued free), the second records the same pages: none stays pending
    //    (the pages keep owing the repair) and the second constant is the one taken
    R1Record(Base, Base + 0x2000, 0x11111111);
    R1ImageModified(Base, 0x2000);
    R1Record(Base, Base + 0x2000, 0x22222222);
    check(take() == 0, "1: repeat clear keeps its pages");
    std::array<R1Piece, 4> pieces{};
    u32 count = R1Take(Base, 0x2000, false, pieces.data(), 4);
    check(count == 1 && pieces[0].pattern == 0x22222222 && pieces[0].begin == Base &&
              pieces[0].end == Base + 0x2000,
          "1: the second constant");
    // 2. A GPU write cut: its bytes leave, the page left empty is queued, the other is not
    R1Record(Base, Base + 0x2000, 0x33333333);
    R1Cut(Base, 0x1000, true);
    check(take() == 1 && pending[0].begin == Base, "2: cut page queued");
    check(R1Overlaps(Base + 0x1000, 0x1000) && !R1Overlaps(Base, 0x1000), "2: cut bytes");
    // 3. Reach rule: a guessed write based below the image cuts nothing; one based inside cuts
    //    from its base to the image's end only
    R1Cut(Base - 0x1000, 0x2800, true, true);
    check(R1Overlaps(Base + 0x1000, 0x1000), "3: bound-only overlap stays");
    R1Cut(Base + 0x1800, 0x10000, true, true);
    count = R1Take(Base, 0x4000, false, pieces.data(), 4);
    check(count == 1 && pieces[0].begin == Base + 0x1000 && pieces[0].end == Base + 0x1800,
          "3: cut from the base inside");
    // 4. A CPU write touching a recorded page: the whole page's bytes go (page-granular), the page
    //    is queued; a repeat clear of the page before the queue is taken keeps it owed
    R1Cut(Base, 0x40000, false);
    (void)take();
    R1Record(Base, Base + 0x2000, 0x44444444);
    R1CpuTouch(Base + 0x10, 4);
    check(take() == 1 && pending[0].cpu && pending[0].begin == Base, "4: CPU-cut page flagged");
    check(!R1Overlaps(Base, 0x1000) && R1Overlaps(Base + 0x1000, 0x1000), "4: page cut whole");
    R1Record(Base, Base + 0x1000, 0x55555555);
    check(take() == 0, "4: page recorded again stays owed");
    // 5. A batch of two stores on two pages: both pages cut, a third page kept
    R1Cut(Base, 0x40000, false);
    (void)take();
    R1Record(Base, Base + 0x3000, 0x66666666);
    const std::array<std::pair<u64, std::size_t>, 2> stores{{{Base, 4}, {Base + 0x1040, 4}}};
    R1CpuTouchBatch(stores);
    check(!R1Overlaps(Base, 0x2000) && R1Overlaps(Base + 0x2000, 0x1000) && take() == 2,
          "5: batch cuts its pages");
    // 6. A guessed SSBO at the image's base after an exact consumer took the prefix: the tail
    //    still repairs (the fragment keeps the image's extent)
    R1Record(Base, Base + 0x4000, 0x77777777);
    count = R1Take(Base, 0x1000, false, pieces.data(), 4);
    check(count == 1 && pieces[0].end == Base + 0x1000, "6: prefix taken");
    count = R1Take(Base, 0x10000, true, pieces.data(), 4);
    check(count == 1 && pieces[0].begin == Base + 0x1000 && pieces[0].end == Base + 0x4000,
          "6: guessed tail repaired");
    // 7. ... and a guessed write at the base cuts the tail the same way
    R1Record(Base, Base + 0x4000, 0x88888888);
    (void)R1Take(Base, 0x1000, false, pieces.data(), 4);
    R1Cut(Base, 0x10000, true, true);
    check(!R1Overlaps(Base, 0x4000), "7: guessed cut of the tail");
    // 7b. A collected store's section end cuts its pages (no announce for a repeated store)
    R1Cut(Base, 0x40000, false);
    (void)take();
    R1Record(Base, Base + 0x2000, 0x45454545);
    if (!CohCensus::on && mode == Mode::Off) {
        // (a real section end: with the census or the fabric on it would be noted as a store)
        const std::array<u64, 1> alias{Base + 0x1008};
        t_collect = {alias.data(), 1, 8, 0};
        std::mutex section_lock;
        section_lock.lock();
        const ImageExclusion suppress_images;
        const bool was_selftest = std::exchange(t_selftest, true); // (no store for the directory)
        StoreSectionEnd(section_lock, true);
        t_selftest = was_selftest;
        t_collect = {};
        ExactDrop(Base, 0x40000); // (its exact-store fragment)
        check(!R1Overlaps(Base + 0x1000, 0x1000) && R1Overlaps(Base, 0x1000),
              "7b: store section cut");
    }
    // 8. A report write cuts its bytes (with the fabric and census off too)
    R1Cut(Base, 0x40000, false);
    (void)take();
    R1Record(Base, Base + 0x1000, 0x99999999);
    EmitReport(Base + 0x20, true, false);
    check(!R1Overlaps(Base + 0x20, 16) && R1Overlaps(Base, 0x20) && R1Overlaps(Base + 0x30, 4),
          "8: report cut");
    // 9. More than one take's worth of pieces: drained by repeated takes
    R1Cut(Base, 0x40000, false);
    (void)take();
    R1Record(Base, Base + 0x10000, 0xAAAAAAAA);
    for (u64 hole = 1; hole < 10; ++hole) {
        R1Cut(Base + hole * 0x1000, 0x10, true); // 10 fragments
    }
    u32 total = 0;
    for (u32 got = 4; got == 4;) {
        got = R1Take(Base, 0x10000, false, pieces.data(), 4);
        total += got;
    }
    check(total == 10 && !R1Overlaps(Base, 0x10000), "9: drained");
    // 10. A bypass reader over a record is counted, the record unchanged
    (void)take();
    R1Record(Base, Base + 0x1000, 0xBBBBBBBB);
    R1NoteBypass(Base + 0x100, 0x10);
    check(R1Overlaps(Base, 0x1000), "10: bypass read changes nothing");
    R1Cut(Base, 0x40000, false);
    (void)take();
    // 11. The operation transaction (plan amendment 6): a write bind of an operation is only
    //     reserved; a dropped operation cancels (the next begin throws the reservation away)
    //     and the record is whole; a committed one cuts exactly its reach. The open
    //     operation, if any, is this thread's own at boot and is put back.
    if (g_op.reserved == 0) { // (at boot nothing is; the window's state is put back)
        const bool was_open = g_op.open;
        const u64 was_seq = g_op.seq;
        const u64 was_last = g_op.last;
        const auto bytes = [&] { // (the record bytes left in the two pages)
            u64 left = 0;
            for (u64 at = Base; at < Base + 0x2000; at += 0x100) {
                left += R1Overlaps(at, 0x100) ? 0x100 : 0;
            }
            return left;
        };
        R1Record(Base, Base + 0x2000, 0xCCCCCCCC);
        BeginOp();
        (void)EmitBindReach(ViewBuffer, Base + 0x100, 0x200, Base + 0x300, false, true);
        check(g_op.reserved == 1 && bytes() == 0x2000, "11: a bind is reserved, not cut");
        BeginOp(); // (the operation before was dropped)
        check(g_op.reserved == 0 && bytes() == 0x2000, "11: a dropped operation keeps the record");
        (void)EmitBindReach(ViewBuffer, Base + 0x100, 0x200, Base + 0x300, false, true);
        (void)EmitBindReach(ViewBuffer, Base + 0x1000, 0x800, Base + 0x1000, true, true); // suspect
        for (const Reservation& reservation : TakeReservations()) {
            CommitReservation(reservation, false);
        }
        CommitOp();
        check(bytes() == 0x2000 - 0x200 && !R1Overlaps(Base + 0x100, 0x200) &&
                  R1Overlaps(Base, 0x100) && R1Overlaps(Base + 0x300, 0x100) &&
                  R1Overlaps(Base + 0x1000, 0x800),
              "11: the commit cuts its reach and nothing of a suspect bind");
        g_op.open = was_open;
        g_op.seq = was_seq;
        g_op.last = was_last;
        R1Cut(Base, 0x40000, false);
        (void)take();
    }
    // 12. Amendment 5's sequence, in the fabric mode of this run (the default: off): a marked
    //     store is announced (its page's record goes), the GPU re-arms (a clear recorded
    //     since), the store happens, the page is marked again. The store's bytes are newer
    //     than the clear: the record must not survive the store's section end. A re-mark
    //     stores nothing and publishes nothing. Through the funnels' own functions
    //     (Invalidate, StoreMarked, StoreSectionEnd), on this thread, with a lock of its own.
    {
        const ImageExclusion suppress_images;
        const bool was_selftest = std::exchange(t_selftest, true); // (no guest's events)
        std::mutex section;
        R1Record(Base, Base + 0x1000, 0xD0D0D0D0);
        Invalidate(Base + 0x100, 0x10);
        check(!R1Overlaps(Base, 0x1000), "12: the announce cuts the page's record");
        StoreMarked(Base + 0x100, 0x10);
        R1Record(Base, Base + 0x1000, 0xE0E0E0E0); // (the re-arm, before the store)
        section.lock();
        StoreSectionEnd(section, true); // (the store happened; unlocks)
        // (EDEN_NX2_COH_MARKED=0 with the fabric off: the record survives, the fault this
        // closes; an injected section fault drops every publication, this one too)
        const bool publishes =
            (marked_publish || mode != Mode::Off) && g_fault.cls != FaultSection;
        check(R1Overlaps(Base, 0x1000) != publishes,
              "12: the store's section end cuts a record armed since its announce");
        R1Cut(Base, 0x1000, false);
        (void)take();
        R1Record(Base, Base + 0x1000, 0xF0F0F0F0);
        StoreMarked(Base + 0x100, 0x10); // (a re-mark: noted, and nothing is stored)
        section.lock();
        StoreSectionEnd(section, false);
        check(R1Overlaps(Base, 0x1000), "12: a re-mark that stores nothing publishes nothing");
        R1Cut(Base, 0x40000, false);
        (void)take();
        t_selftest = was_selftest;
    }
    // 13. The installing interval (2C-c point 2): a clear's bytes are reserved before its
    //     number; a CPU publication in between takes its pages out; the record is installed
    //     over the rest only. An older record on the store's page goes with the cut, as ever.
    R1Record(Base + 0x1000, Base + 0x2000, 0x13131313);
    R1Reserve(Base, Base + 0x3000);
    check(r1_live.load() == 2 && !R1Overlaps(Base, 0x1000) && !R1Overlaps(Base + 0x2000, 0x1000),
          "13: a reservation is no record");
    R1CpuTouch(Base + 0x1100, 8, R1FunnelSectionEnd); // (a store published after the reservation)
    R1ImageModified(Base, 0x3000);                    // (the clear's own image write)
    R1Record(Base, Base + 0x3000, 0x31313131, Base, Base + 0x3000);
    check(R1Overlaps(Base, 0x1000) && !R1Overlaps(Base + 0x1000, 0x1000) &&
              R1Overlaps(Base + 0x2000, 0x1000) && r1_live.load() == 2,
          "13: the record leaves out the page stored to since the reservation");
    R1ReserveEnd(); // (nothing left to end)
    check(r1_live.load() == 2, "13: ending an installed reservation changes nothing");
    R1Cut(Base, 0x40000, false);
    (void)take();
    // 14. A clear that is not recorded ends its reservation: nothing stays; and a
    //     reservation's own bytes are no candidates of a take
    R1Reserve(Base, Base + 0x2000);
    count = R1Peek(Base, 0x2000, false, pieces.data(), 4);
    check(count == 0 && R1Take(Base, 0x2000, false, pieces.data(), 4) == 0,
          "14: a reservation is not taken");
    R1ReserveEnd();
    check(r1_live.load() == 0 && !R1Overlaps(Base, 0x40000), "14: an ended reservation is gone");
    R1Record(Base, Base + 0x2000, 0x41414141); // (no reservation: installed whole, as before)
    count = R1Peek(Base + 0x800, 0x1000, false, pieces.data(), 4);
    check(count == 1 && pieces[0].begin == Base + 0x800 && pieces[0].end == Base + 0x1800 &&
              R1Overlaps(Base, 0x2000),
          "14: a peek names the take's pieces and takes none");
    R1Cut(Base, 0x40000, false);
    (void)take();
    // 15. A cut exposes the first piece just past a bounded peek. It must not be taken
    // under the vanished candidate's stripes; a fresh peek and take succeed.
    R1Record(Base, Base + 0x1000, 15);
    R1Record(Base + 0x2000, Base + 0x3000, 16);
    R1Piece locked{};
    check(R1Peek(Base, 0x3000, false, &locked, 1) == 1, "15: one candidate");
    R1Cut(locked.begin, locked.end - locked.begin, false);
    check(R1Take(Base, 0x3000, false, pieces.data(), 1, {&locked, 1}) == RetryTake &&
              R1Peek(Base, 0x3000, false, &locked, 1) == 1 &&
              R1Take(Base, 0x3000, false, pieces.data(), 1, {&locked, 1}) == 1,
          "15: revalidate before taking an exposed piece");
    (void)take();
    // 16. A reader saw an empty summary. Publish an overlapping record before
    // its final check: only the locked path may now decide there was no overlap.
    const u32 before = r1_revision.load();
    const bool empty = r1_live.load() == 0 && R1Unchanged(before);
    R1Record(Base, Base + 0x1000, 16);
    const bool retried = empty && !R1Unchanged(before) && !R1Unchanged(before + 1);
    R1ImageModified(Base, 1);
    check(retried && !R1Overlaps(Base, 1) && take() == 1, "16: reject a torn negative");
    LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_R1 revision_control retried={}", retried);
    check(r1_live.load() == 0, "list empty after");
    counters_held.reset();
    SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "EDEN_NX2_COH_R1 list self-test: {} failed ({})", failed, detail);
    } else {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_R1 list self-test: passed (cases 1-16)");
    }
}

void R1ImageModified(u64 device_addr, u64 size) noexcept {
    const u32 version = r1_revision.load();
    const u32 n = r1_live.load(std::memory_order_acquire);
    if (n <= r1_images.size() && !(version & 1)) {
        bool overlap = false;
        for (u32 i = 0; i < n && !overlap; ++i)
            overlap = device_addr < r1_images[i].end.load(std::memory_order_relaxed) &&
                      r1_images[i].begin.load(std::memory_order_relaxed) < device_addr + size;
        if (!overlap && R1Unchanged(version)) return;
    }
    std::scoped_lock lock{r1_mutex};
    const u64 end = device_addr + size;
    std::vector<std::pair<u64, u64>> dropped;
    std::erase_if(r1_recs, [&](const R1Rec& rec) {
        const bool drop = rec.begin < end && device_addr < rec.end;
        if (drop) {
            Nx2Perf::Add(Nx2Perf::Counter::CohR1DropWritten);
            dropped.emplace_back(rec.begin, rec.end);
        }
        return drop;
    });
    for (const auto& [begin, stop] : dropped) {
        R1QueueFreePages(begin, stop);
    }
    if (!dropped.empty()) {
        R1Publish();
    }
}

u32 R1Peek(u64 device_addr, u64 size, bool guessed, R1Piece* out, u32 max) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0) {
        return 0;
    }
    try {
        const u64 end = device_addr + size;
        std::scoped_lock lock{r1_mutex};
        u32 count = 0;
        for (const R1Rec& rec : r1_recs) {
            if (rec.end <= device_addr || end <= rec.begin ||
                (guessed && !(rec.image_begin <= device_addr && device_addr < rec.image_end))) {
                continue;
            }
            if (count < max) {
                out[count++] = {(std::max)(rec.begin, device_addr), (std::min)(rec.end, end),
                                rec.pattern};
            }
        }
        return count;
    } catch (...) {
        return 0;
    }
}

u32 R1Take(u64 device_addr, u64 size, bool guessed, R1Piece* out, u32 max,
           std::span<const R1Piece> locked) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0 || size == 0) {
        return 0;
    }
    try {
        // The binding's reach as a writer, before anything is taken: the pieces removed below
        // can be all that names the recorded image holding the base (the caller's binding:
        // BufferCache::R1Repair calls a repair guessed only for it). GuessedLimit's rule; the
        // texture cache's part is asked before r1_mutex is taken
        const u64 end = device_addr + size;
        const bool fix =
            guessed && !t_sync_reach.limit_valid && t_sync_reach.device_addr == device_addr;
        const u64 image_limit = fix ? ImageLimit(device_addr, end) : device_addr;
        std::scoped_lock lock{r1_mutex};
        if (fix) {
            R1Reach& reach = t_sync_reach;
            reach.limit = (std::max)(image_limit, R1HolderLimit(device_addr, end));
            reach.op_gen = g_op.gen;
            reach.limit_valid = true;
        }
        u32 count = 0;
        for (const R1Rec& rec : r1_recs) {
            if (rec.end <= device_addr || end <= rec.begin) {
                continue;
            }
            if (guessed && !(rec.image_begin <= device_addr && device_addr < rec.image_end)) {
                // A guessed size's bound-only overlap: suspect, no repair (plan reach classes;
                // a fragment keeps its image's original extent)
                Nx2Perf::Add(Nx2Perf::Counter::CohR1Suspect,
                             (std::min)(rec.end, end) - (std::max)(rec.begin, device_addr));
                continue;
            }
            if (count < max) {
                out[count++] = {(std::max)(rec.begin, device_addr), (std::min)(rec.end, end),
                                rec.pattern};
            }
        }
        if (!locked.empty()) {
            for (u32 i = 0; i < count; ++i) {
                if (!std::ranges::any_of(locked, [&](const R1Piece& piece) {
                        return piece.begin <= out[i].begin && piece.end >= out[i].end;
                    })) {
                    return RetryTake;
                }
            }
        }
        for (u32 i = 0; i < count; ++i) {
            const R1Piece piece = out[i];
            R1Subtract(piece.begin, piece.end, [&](const R1Rec& rec) {
                return rec.pattern == piece.pattern;
            });
        }
        if (count != 0) {
            R1Publish();
        }
        return count;
    } catch (...) {
        return 0;
    }
}

bool R1Overlaps(u64 device_addr, u64 size) noexcept {
    if (r1_live.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::scoped_lock lock{r1_mutex};
    const u64 end = device_addr + size;
    return std::ranges::any_of(r1_recs, [&](const R1Rec& rec) {
        return rec.begin < end && device_addr < rec.end;
    });
}

void ExactCount(u64 fallback_chunks, u64 spared_bytes, u64 saved_bytes, u64 check_fails) noexcept {
    Nx2Perf::Add(Nx2Perf::Counter::CohExactFallback, fallback_chunks);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSpared, spared_bytes);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSavedGather, saved_bytes);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactCheckFail, check_fails);
}

void StoreSectionEnd(std::mutex& mutex, bool stored) noexcept {
    if (std::exchange(t_host_access, 0) == 2) {
        stored = false; // a refused reservation: the write comes again
    }
    // EDEN_NX2_COH_R1: a collected store (whatever EDEN_NX2_EXACT_STORES): its pages, per alias
    // (a repeated store to a collector's cached page announces nothing: OnCPUWrite is skipped)
    if (stored && r1_live.load(std::memory_order_acquire) != 0) {
        for (u64 i = 0; i < t_collect.count; ++i) {
            R1CpuTouch(t_collect.addrs[i], t_collect.size, R1FunnelSectionEnd);
        }
    }
    // 2C-c: ... and its exact bytes are published now, under the page lock, per alias and at
    // the section's one number (the gather publishes nothing for its rounded chunks any more)
    SectionCollected(stored);
    // ... a marked store that happened: counted when a record is live over its bytes now (its
    // announce cut the page; a clear recorded since holds it again, with the store's bytes
    // newer than the clear in guest memory; before the publish below, which cuts)
    if (Nx2Perf::enabled) [[unlikely]] {
        R1MarkedSectionEnd(stored);
    }
    // EDEN_NX2_EXACT_STORES: the store's bytes, per alias it is collected at, are in guest
    // memory now and its collects done: the gather inlines exactly these. Under the page lock.
    if (exact_mode != ExactMode::Off) {
        const CollectNote note = std::exchange(t_collect, CollectNote{});
        const bool repair = std::exchange(t_collect_repair, false);
        // A store that happened, or a repair of bytes guest memory holds: a fragment. A store
        // that failed (nothing changed): a marker, so the gather inlines nothing there.
        const bool bytes = stored || repair;
        // (degraded: no entry is trusted any more; none added)
        const u64 inserts = exact_degraded.load(std::memory_order_relaxed) ? 0 : note.count;
        for (u64 i = 0; i < inserts; ++i) {
            ExactInsert(note.addrs[i], note.size, bytes, stored);
        }
        Nx2Perf::Add(bytes ? Nx2Perf::Counter::CohExactFragments
                           : Nx2Perf::Counter::CohExactUnstored,
                     note.count);
        if (note.count > 8) {
            CohDir::CollectedSpill(note.count - 8);
        }
    }
    // Under the page lock: a transfer or a landing sees the bytes and their version together
    StoreNotes& notes = t_store_notes;
    if (CohCensus::on) [[unlikely]] {
        CohCensus::HostSectionPublish(true); // (the oracle matches each store to its section)
    }
    for (u32 i = 0; i < notes.count; ++i) {
        if (!stored) {
            // (the directory's announce of it is withdrawn; first: the block keeps its shape)
            CohDir::ProdVoid(notes.ranges[i].first, notes.ranges[i].second);
            Nx2Perf::Add(Nx2Perf::Counter::CohStoreUnstored);
            if (CohCensus::on && !t_selftest) [[unlikely]] {
                // (the oracle noted a store when the caches were told: it did not happen)
                CohCensus::NoteCpuStore(notes.ranges[i].first, notes.ranges[i].second,
                                        CohCensus::StoreVoid);
            }
        } else if (!FaultHit(FaultSection)) {
            Nx2Perf::Add(Nx2Perf::Counter::CohStorePublishes);
            // (ProdState's bit 2: a marked store's publication. In every mode since 2C-c
            // step 2: with the fabric off it is the cut of a record armed since the announce,
            // and the directory's store)
            PublishMarked(notes.ranges[i].first, notes.ranges[i].second);
        }
    }
    notes.count = 0;
    t_section_seq = 0;
    t_store_hull = {};
    if (CohCensus::on) [[unlikely]] {
        CohCensus::HostSectionPublish(false);
    }
    mutex.unlock();
}

namespace {
// StoreSectionEnd, before a marked store's first publication: the section's number, under the
// page lock (a clear accepted before it has a smaller one, one accepted after it a larger one)
void SectionMint() noexcept {
    if (t_section_seq != 0) {
        return;
    }
    t_section_seq = seq.fetch_add(1) + 1;
    // Marked aliases past the notes: one store over their hull (it can hold bytes between
    // aliases that nobody stored: counted, a gate counter)
    const std::pair<u64, u64> hull = std::exchange(t_store_hull, {});
    if (hull.second > hull.first) [[unlikely]] {
        const u8 was = std::exchange(t_fabric_only, u8{4});
        (void)EmitRange(ViewRam, KindCpu, false, hull.first, hull.second - hull.first);
        t_fabric_only = was;
    }
}

// StoreMarked, no note left
void StoreOverflow(u64 device_addr, u64 size) noexcept {
    std::pair<u64, u64>& hull = t_store_hull;
    hull = hull.second == 0 ? std::pair<u64, u64>{device_addr, device_addr + size}
                            : std::pair<u64, u64>{(std::min)(hull.first, device_addr),
                                                  (std::max)(hull.second, device_addr + size)};
}

// StoreSectionEnd, every section: the collected aliases of a store that happened. A store that
// did not happen (a re-mark, maintenance, a failed exclusive, a refused reservation) publishes
// nothing; what it announced is withdrawn.
void SectionCollected(bool stored) noexcept {
    const CollectNote& note = t_collect;
    if (!CohDir::on || note.count == 0 || note.size == 0) {
        return;
    }
    if (!stored) {
        for (u64 i = 0; i < note.count; ++i) {
            CohDir::ProdVoid(note.addrs[i], note.size);
        }
        return;
    }
    SectionMint();
    for (u64 i = 0; i < note.count; ++i) {
        CohDir::ProdCollected(note.addrs[i], note.size, t_section_seq);
    }
}

// EmitRange, a CPU publication: its number. The gather's publication of a collector's rounded
// chunk (not certain, no tag) takes none: the store's section end published the exact bytes.
void CpuMint(bool certain) noexcept {
    if (!CohDir::on || (!certain && t_fabric_only == 0)) {
        t_cpu_seq = 0;
        return;
    }
    const u64 own = t_section_seq;
    t_cpu_seq = own != 0 ? own : seq.fetch_add(1) + 1;
}

// Keep the RMW result, not a later load of a clock shared with other CPUs.
void BatchSeq() noexcept {
    t_cpu_seq = seq.fetch_add(1) + 1;
    CohDir::PrepareStores();
}

// With neither consumer, the only effect of a publication is its R1 cut. No global tick.
void PublishMarked(u64 device_addr, u64 size) noexcept {
    if (!CohDir::on && mode == Mode::Off) {
        R1CpuTouch(device_addr, size, R1FunnelPublish);
        const auto hull = std::exchange(t_store_hull, {});
        if (hull.second > hull.first) {
            R1CpuTouch(hull.first, hull.second - hull.first, R1FunnelPublish);
        }
        return;
    }
    SectionMint();
    t_fabric_only = 4;
    (void)EmitRange(ViewRam, KindCpu, true, device_addr, size);
    t_fabric_only = 0;
}

// ExactPeekPage (a landing's or a transfer's look): pending bytes that only a repair holds
void ExactNoteRepair(u64 bytes) noexcept {
    if (bytes != 0) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::CohExactRepairPeeked,
                     static_cast<u64>(std::popcount(bytes)));
    }
}
} // Anonymous namespace

u64 CpuSeq() noexcept {
    return t_cpu_seq;
}

void EdgeOpen(u64 device_page) noexcept {
    if (mode == Mode::Off || device_page >= EPOCH_PAGES) {
        return;
    }
    if (FaultHit(FaultEdge)) [[unlikely]] {
        return;
    }
    const bool guest = t_edge_reason != 0;
    Nx2Perf::Add(guest ? Nx2Perf::Counter::CohEdgeOpens : Nx2Perf::Counter::CohEdgeSuspect);
    // Open, and no longer waiting for a queued close: the page is writable again
    std::atomic<u64>& word = EpochWord(device_page);
    const u32 shift = EpochShift(device_page);
    const u64 state = guest ? EpochGuest : EpochSuspect;
    u64 old = word.load(std::memory_order_relaxed);
    while (!word.compare_exchange_weak(
        old, (old & ~(u64{15} << shift)) | ((((old >> shift) & EpochGuest) | state) << shift),
        std::memory_order_relaxed)) {
    }
    if (!guest && CohCensus::on && !t_selftest) [[unlikely]] {
        AuditSuspect();
    }
}

namespace {
/// The epochs under the range close: a run of guest-driven ones is one mint. With `pending`
/// only those queued for it.
void ClosePages(u64 device_addr, u64 size, bool pending) noexcept {
    const u64 first = device_addr >> EPOCH_PAGE_BITS;
    const u64 last = (std::min)((device_addr + size - 1) >> EPOCH_PAGE_BITS, EPOCH_PAGES - 1);
    u64 run_begin = 0;
    u64 run_pages = 0;
    const u64 retire_first = t_retiring.first >> EPOCH_PAGE_BITS;
    const u64 retire_end = (t_retiring.second + (u64{1} << EPOCH_PAGE_BITS) - 1) >> EPOCH_PAGE_BITS;
    const auto flush = [&] {
        if (run_pages != 0) {
            Nx2Perf::Add(Nx2Perf::Counter::CohReprotects);
            (void)EmitRange(ViewRam, KindReprotect, false, run_begin << EPOCH_PAGE_BITS,
                            run_pages << EPOCH_PAGE_BITS);
            run_pages = 0;
        }
    };
    for (u64 page = first; page <= last; ++page) {
        if ((page & 15) == 0 && EpochWord(page).load(std::memory_order_relaxed) == 0) {
            flush();
            page += 15; // a word without epochs
            continue;
        }
        const u64 state = ClosePage(page, pending);
        if ((state & EpochGuest) != 0 && page >= retire_first && page < retire_end) {
            // The range is being unmapped (its invalidation tracked and untracked pages on
            // the way): nothing is published for a mapping that goes
            flush();
            Nx2Perf::Add(Nx2Perf::Counter::CohRetireCloses);
            continue;
        }
        if ((state & EpochGuest) == 0) {
            flush();
            if (state != 0) {
                Nx2Perf::Add(Nx2Perf::Counter::CohSuspectCloses);
            }
            continue;
        }
        if (run_pages == 0) {
            run_begin = page;
        }
        ++run_pages;
    }
    flush();
}
} // Anonymous namespace

void ReprotectRanges(std::span<const std::pair<u64, std::size_t>> ranges) noexcept {
    if (mode == Mode::Off) {
        return;
    }
    for (const auto& [addr, size] : ranges) {
        (void)Reprotect(addr, size);
    }
}

u8 EpochStateAt(u64 device_addr) noexcept {
    const u64 page = device_addr >> EPOCH_PAGE_BITS;
    return page < EPOCH_PAGES
               ? static_cast<u8>((EpochWord(page).load(std::memory_order_relaxed) >>
                                  EpochShift(page)) & 15)
               : u8{0};
}

u64 Reprotect(u64 device_addr, u64 size) noexcept {
    if (mode == Mode::Off || size == 0) {
        return 0;
    }
    if (t_materialising != 0) {
        return 0; // a publish here would be dropped: the epochs stay open for the next one
    }
    if (Common::Nx2Direct::t_kick_owed && !FaultHit(FaultCloseDeferred)) {
        // This thread took the pages' write access away and has not invalidated yet (the
        // scope's end does): a vCPU can still store through its TLB entry. The close waits
        // for that end. The pages are marked, so one that leaves protection again before
        // it stays open.
        const u64 first = device_addr >> EPOCH_PAGE_BITS;
        const u64 last = (std::min)((device_addr + size - 1) >> EPOCH_PAGE_BITS, EPOCH_PAGES - 1);
        bool any = false;
        for (u64 page = first; page <= last; ++page) {
            std::atomic<u64>& word = EpochWord(page);
            u64 old = word.load(std::memory_order_relaxed);
            if ((page & 15) == 0 && old == 0) {
                page += 15;
                continue;
            }
            const u32 shift = EpochShift(page);
            while (((old >> shift) & EpochOpen) != 0) {
                if (word.compare_exchange_weak(old, old | (EpochPending << shift),
                                               std::memory_order_relaxed)) {
                    any = true;
                    break;
                }
            }
        }
        if (any) {
            Nx2Perf::Add(Nx2Perf::Counter::CohCloseDeferred);
            try {
                t_deferred.emplace_back(device_addr, size);
            } catch (...) {
            }
        }
        return 0;
    }
    // Another thread may owe a revocation over these pages (it protected them, this thread
    // only counts them again): a vCPU can still store through its TLB entry until that
    // thread's kick, or the one Core::NoteTrackedAgain makes right after this call. In shadow
    // the close is not held back for it and makes no kick of its own (it would change what
    // the run does); it is counted. For Stage 2: the close belongs behind that kick.
    if (Common::Nx2Direct::g_kicks_owed.load(std::memory_order_acquire) >
        (Common::Nx2Direct::t_kick_owed ? 1U : 0U)) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::CohCloseCross);
    }
    ClosePages(device_addr, size, false);
    return seq.load(std::memory_order_relaxed);
}

void CloseDeferred() noexcept {
    if (mode == Mode::Off) {
        return;
    }
    auto& deferred = t_deferred;
    if (deferred.empty()) [[likely]] {
        return;
    }
    for (const auto& [addr, size] : deferred) {
        ClosePages(addr, size, true);
    }
    deferred.clear();
}

void NoteWritableTracked(bool forced) noexcept {
    if (mode == Mode::Off) {
        return;
    }
    Nx2Perf::Add(forced ? Nx2Perf::Counter::CohHvForced
                        : Nx2Perf::Counter::CohHvWritableTracked);
}

// A front write can finish before its invalidation packet or after it. Use one deferred
// reference for the copy and one for each queued packet: no pointer to front TLS escapes.
[[gnu::noinline]] static u8 TrackBlocks() noexcept {
    return mode != Mode::Off || CohDir::on || VideoCommon::t_prep_front != nullptr;
}

void NotifyInvalidation(u64 addr, u64 size, u32 which) noexcept {
    if (!std::exchange(t_block_packet, false)) {
        if (which == static_cast<u32>(CacheType::NoBufferCache)) {
            CohDir::LandMirror(addr, size); // DMA clear mirrored into the guest backing
        }
        CohCensus::NoteInvalidate(addr, size, which);
        EmitInvalidate(addr, size, which);
    }
}

bool QueueBlockPacket(u64 addr, u64 size, u32 which) noexcept {
    if (t_block.open == 0 || !addr || !size) {
        return false;
    }
    const bool first = !std::exchange(t_block.copy_owed, true);
    Core::Memory::DeferredBackingWrites().fetch_add(first ? 2 : 1, std::memory_order_acq_rel);
    NotifyInvalidation(addr, size, which);
    return true;
}

void ApplyingBlockPacket(bool block) noexcept {
    t_block_packet = block;
}

void AppliedBlockPacket(bool block) noexcept {
    t_block_packet = false;
    if (block) {
        Core::Memory::DeferredBackingWrites().fetch_sub(1, std::memory_order_acq_rel);
    }
}

[[gnu::noinline]] static void FinishBlockCopy() noexcept {
    if (std::exchange(t_block.copy_owed, false)) {
        Core::Memory::DeferredBackingWrites().fetch_sub(1, std::memory_order_acq_rel);
    }
}

void BeginBlockWrite() noexcept {
    if (TrackBlocks() == 0) {
        return;
    }
    if (VideoCommon::t_prep_front != nullptr) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::CohBlockFront);
    }
    ++t_block.open;
}

void CancelBlockWrite() noexcept {
    // Fault path: the block's invalidations were announced before the stores. Discard
    // the whole open batch rather than mint RAM credit for any missing fragment.
    if (TrackBlocks() != 0 && t_block.open != 0) {
        t_block.ranges.clear();
        t_block.spill = {};
        EndBlockWrite();
    }
}

void EndBlockWrite() noexcept {
    if (TrackBlocks() == 0) {
        return;
    }
    BlockWrite& block = t_block;
    if (block.open == 0 || --block.open != 0) {
        return;
    }
    // The copies are in guest memory. A queued packet no longer mints for the same bytes.
    for (const auto& [addr, size] : block.ranges) {
        if (FaultHit(FaultBlock)) [[unlikely]] {
            break;
        }
        t_fabric_only = 8;
        (void)EmitRange(ViewRam, KindCpu, true, addr, size);
        t_fabric_only = 0;
    }
    block.ranges.clear();
    FinishBlockCopy();
    if (const auto spill = std::exchange(block.spill, {}); spill.second != 0) {
        t_fabric_only = 8;
        (void)EmitRange(ViewRam, KindCpu, false, spill.first, spill.second);
        t_fabric_only = 0;
    }
}

void BeginRetire(u64 device_addr, u64 size) noexcept {
    CohHold::RetireRange(device_addr, size); // (while the pages are mapped: retirement)
    if (mode != Mode::Off) {
        t_retiring = {device_addr, device_addr + size};
    }
}

void Retire(u64 device_addr, u64 size) noexcept {
    t_retiring = {};
    R1Cut(device_addr, size, false); // EDEN_NX2_COH_R1: the mapping goes
    CohDir::ProdUnmap(device_addr, size); // EDEN_NX2_COH_DIR, every mode
    if (exact_mode != ExactMode::Off) {
        ExactDrop(device_addr, size); // (the mapping goes: its fragments are no store of the next)
    }
    if (CohCensus::on) [[unlikely]] {
        CohCensus::NoteCpuStore(device_addr, size, CohCensus::StoreUnmap);
    }
    if (mode == Mode::Off || size == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohRetires);
    // The mapping's write epochs go with it
    const u64 first = device_addr >> EPOCH_PAGE_BITS;
    const u64 last = (std::min)((device_addr + size - 1) >> EPOCH_PAGE_BITS, EPOCH_PAGES - 1);
    for (u64 page = first; page <= last; ++page) {
        std::atomic<u64>& word = EpochWord(page);
        if ((page & 15) == 0 && last - page >= 15) {
            if (word.load(std::memory_order_relaxed) != 0) {
                word.store(0, std::memory_order_relaxed);
            }
            page += 15;
        } else if (((word.load(std::memory_order_relaxed) >> EpochShift(page)) & 15) != 0) {
            word.fetch_and(~(u64{15} << EpochShift(page)), std::memory_order_relaxed);
        }
    }
}

u64 EmitTrap(u64 device_addr, u64 size) noexcept {
    const bool read_fault = t_read_fault == device_addr;
    t_read_fault = 0;
    if (read_fault) {
        return EmitRange(ViewRam, KindUnprotect, false, device_addr, size);
    }
    Invalidate(device_addr, size);
    return 0;
}

u64 EmitInvalidate(u64 device_addr, u64 size, u32 which) noexcept {
    // Without the buffer cache: a mirror. Every cache but the query cache: a query result's
    // landing (the legacy query cache's; the report is the guest write). With the retire bit:
    // an unmap (Retire says it).
    if ((which & static_cast<u32>(CacheType::BufferCache)) == 0 ||
        (which & static_cast<u32>(CacheType::Retire)) != 0 ||
        which == static_cast<u32>(CacheType::NoQueryCache)) {
        return 0;
    }
    if (BlockWrite& block = t_block; block.open != 0) {
        // Tegra::MemoryManager's block write on this thread: the copy follows, and
        // EndBlockWrite publishes it. Every fragment is kept (one that touches the last is
        // merged into it); without memory for another it joins one spill range that grows to
        // hold it (counted; published at the end too, as not certain: it covers bytes between
        // the fragments that were not written).
        if (!block.ranges.empty() &&
            block.ranges.back().first + block.ranges.back().second == device_addr) {
            block.ranges.back().second += size;
        } else {
            try {
                block.ranges.emplace_back(device_addr, size);
            } catch (...) {
                // (published at the end like the others, as one range that holds them all)
                Nx2Perf::Add(Nx2Perf::Counter::CohBlockOverflow);
                const bool first = block.spill.second == 0;
                const u64 begin = first ? device_addr : (std::min)(block.spill.first, device_addr);
                const u64 end = first ? device_addr + size
                                      : (std::max)(block.spill.first + block.spill.second,
                                                   device_addr + size);
                block.spill = {begin, end - begin};
            }
        }
        Invalidate(device_addr, size);
        return 0;
    }
    // The caller's bytes are in guest memory (its copy came first)
    return EmitRange(ViewRam, KindCpu, true, device_addr, size);
}

void BeginOpSlow() noexcept {
    OpState& op = g_op;
    if (op.reserved != 0) [[unlikely]] {
        // The operation before was dropped: it cancels (nothing it bound was cut or minted)
        for (u32 i = 0; i < op.reserved; ++i)
            if (op.reservations[i].registration) CohDir::CancelWrite(op.reservations[i].registration);
        Nx2Perf::Add(Nx2Perf::Counter::CohDroppedBinds, op.reserved);
    }
    op.open = true;
    ++op.gen;
    op.seq = 0;
    op.reserved = 0;
    if (mode != Mode::Off) [[unlikely]] {
        t_op_open = true;
        t_reach_seen.count = 0;
        g_op_thread.store(std::this_thread::get_id(), std::memory_order_relaxed);
    }
}

void CommitOpSlow() noexcept {
    OpState& op = g_op;
    if (op.reserved != 0) [[unlikely]] {
        for (u32 i = 0; i < op.reserved; ++i)
            if (op.reservations[i].registration) CohDir::CancelWrite(op.reservations[i].registration);
        Nx2Perf::Add(Nx2Perf::Counter::CohDroppedBinds, op.reserved); // (never resolved)
    }
    if (op.seq != 0) {
        op.last = op.seq;
    }
    op.open = false;
    op.seq = 0;
    op.reserved = 0;
    if (mode != Mode::Off) [[unlikely]] {
        CheckOpThread();
        t_op_open = false;
        t_emit_class = FaultNone;
    }
}

void DiscardOp() noexcept {
    OpState& op = g_op;
    if (op.reserved != 0) [[unlikely]] {
        for (u32 i = 0; i < op.reserved; ++i)
            if (op.reservations[i].registration) CohDir::CancelWrite(op.reservations[i].registration);
        Nx2Perf::Add(Nx2Perf::Counter::CohDroppedBinds, op.reserved); // given up
    }
    op.open = false;
    op.seq = 0;
    op.reserved = 0;
    if (mode != Mode::Off) [[unlikely]] {
        t_op_open = false;
        t_emit_class = FaultNone;
    }
}

void NoteConflictReach(u64 device_addr, u64 size, bool certain, u64 suspect_bytes) noexcept {
    if (mode == Mode::Off) {
        return;
    }
    // Once per range and operation
    ReachSeen& seen_now = t_reach_seen;
    const std::pair<u64, u64> op_key{device_addr, (size << 1) | (certain ? 1 : 0)};
    const auto op_end = seen_now.keys.begin() + seen_now.count;
    if (std::find(seen_now.keys.begin(), op_end, op_key) != op_end) {
        return;
    }
    if (seen_now.count < seen_now.keys.size()) {
        seen_now.keys[seen_now.count++] = op_key;
    }
    // No more than the binding holds (images over the same bytes count once each)
    Nx2Perf::Add(certain ? Nx2Perf::Counter::CohLinks : Nx2Perf::Counter::CohSuspectBytes,
                 certain ? 1 : (std::min)(suspect_bytes, size));
    // The first ranges of each kind (recording thread only: the conflict question is asked
    // while a draw or dispatch is set up)
    static std::array<std::array<u64, 16>, 2> seen{};
    static std::array<u32, 2> logged{};
    auto& list = seen[certain ? 1 : 0];
    u32& count = logged[certain ? 1 : 0];
    if (count < list.size() && std::find(list.begin(), list.begin() + count, device_addr) ==
                                   list.begin() + count) {
        list[count++] = device_addr;
        LOG_INFO(Render_Vulkan,
                 "coh: written storage binding {:#x}+{:#x} over GPU-modified images: {}",
                 device_addr, size,
                 certain ? std::string{"its base lies in one (a link)"}
                         : fmt::format("only its guessed bound reaches them ({} bytes, suspect)",
                                       (std::min)(suspect_bytes, size)));
    }
}

BatchEmission EmitStores(std::span<const std::pair<u64, std::size_t>> ranges) noexcept {
    // EDEN_NX2_COH_R1: the flushed batch's stores cut their pages (one call per batch)
    R1CpuTouchBatch(ranges, R1FunnelBatch);
    // Keep the mint even without an observer. Neither compaction nor a concurrent
    // publisher advancing the shared clock can restamp a translated occurrence.
    BatchSeq();
    t_batch_emitted = ranges.data();
    const u64 now = t_cpu_seq;
    if (mode == Mode::Off || ranges.empty()) {
        return {now, &t_batch_emitted};
    }
    if (FaultHit(FaultStore)) [[unlikely]] {
        return {now, &t_batch_emitted};
    }
    Nx2Perf::Add(Nx2Perf::Counter::CohMints, ranges.size());
    if (CohCensus::on) [[unlikely]] {
        CohCensus::NoteEmits(ranges);
        CohDir::FeedStores(ranges, now); // EDEN_NX2_COH_DIR
    }
    return {now, &t_batch_emitted};
}

void EmitStoresKept(std::span<const std::pair<u64, std::size_t>> ranges) noexcept {
    // (the survivors stay in the batch's storage)
    const bool emitted = t_batch_emitted == ranges.data();
    t_batch_emitted = nullptr;
    if (!emitted) {
        (void)EmitStores(ranges);
        CohDir::ProdStores(ranges);
        t_batch_emitted = nullptr;
    }
}

void ExactSelfTest() noexcept {
    if (exact_mode == ExactMode::Off) {
        return;
    }
    static std::atomic<bool> ran{};
    if (ran.exchange(true)) {
        return;
    }
    // Synthetic chunks at the end of the device address space (no mapping uses them)
    constexpr u64 Base = (u64{1} << 36) - 0x10000;
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    // 1. GPU bytes 32-47 and a CPU store at 0-3 in one chunk: the gather inlines bytes 0-3
    //    only; the GPU's 32-47 stay in the buffer copy
    {
        std::array<u8, 64> buffer{};
        std::array<u8, 64> guest{};
        for (u32 i = 32; i < 48; ++i) {
            buffer[i] = static_cast<u8>(0xA0 + i); // the GPU's bytes (guest memory never got them)
        }
        for (u32 i = 0; i < 4; ++i) {
            guest[i] = static_cast<u8>(0x10 + i); // the CPU's store
        }
        ExactInsert(Base, 4, true);
        std::array<u64, 1> masks{};
        const u64 found = ExactTake(Base, 64, masks.data());
        check(found == 1 && masks[0] == 0xF, "1: fragment mask");
        for (u32 i = 0; i < 64; ++i) {
            if (((masks[0] >> i) & 1) != 0) {
                buffer[i] = guest[i];
            }
        }
        bool ok = true;
        for (u32 i = 0; i < 64; ++i) {
            const u8 want = i < 4 ? static_cast<u8>(0x10 + i)
                            : i >= 32 && i < 48 ? static_cast<u8>(0xA0 + i)
                                                : u8{0};
            ok &= buffer[i] == want;
        }
        check(ok, "1: merged bytes");
        const u64 again = ExactTake(Base, 64, masks.data());
        check(again == 1 && masks[0] == 0, "1: taken once");
        ExactDrop(Base, 64);
    }
    // 2. A stale fence arrival: a landing whose snapshot predates a later CPU store to the
    //    same bytes writes the GPU bytes around the store's fragment, not over it
    {
        std::array<u8, 64> guest{};
        std::array<u8, 64> landing{};
        for (u32 i = 0; i < 64; ++i) {
            landing[i] = static_cast<u8>(0xC0 + i); // the download's snapshot (older than the store)
        }
        guest[8] = 0x55; // the CPU's store at 8-9, collected after the snapshot
        guest[9] = 0x66;
        ExactInsert(Base + 0x4000 + 8, 2, true);
        std::array<u64, 64> masks{};
        const bool any = ExactPeekPage(Base + 0x4000, masks.data()) == 1;
        ForEachByteRun(~masks[0], [&](u32 first, u32 count) {
            std::memcpy(guest.data() + first, landing.data() + first, count);
        });
        bool ok = any && masks[0] == 0x300;
        for (u32 i = 0; i < 64; ++i) {
            ok &= guest[i] == (i == 8 ? 0x55 : i == 9 ? 0x66 : static_cast<u8>(0xC0 + i));
        }
        check(ok, "2: stale landing kept the store");
        std::array<u64, 1> taken{};
        ExactDrop(Base + 0x4000, 64);
    }
    // 3. An overlapping DMA: a landing over two chunks, one CPU store across their border
    {
        std::array<u8, 128> guest{};
        std::array<u8, 128> landing{};
        for (u32 i = 0; i < 128; ++i) {
            landing[i] = static_cast<u8>(i);
        }
        for (u32 i = 60; i < 68; ++i) {
            guest[i] = 0xEE; // the CPU's 8-byte store at 60-67
        }
        ExactInsert(Base + 0x5000 + 60, 8, true);
        std::array<u64, 64> masks{};
        (void)ExactPeekPage(Base + 0x5000, masks.data());
        for (u32 c = 0; c < 2; ++c) {
            ForEachByteRun(~masks[c], [&](u32 first, u32 count) {
                std::memcpy(guest.data() + c * 64 + first, landing.data() + c * 64 + first,
                            count);
            });
        }
        bool ok = masks[0] == (u64{0xF} << 60) && masks[1] == 0xF;
        for (u32 i = 0; i < 128; ++i) {
            ok &= guest[i] == (i >= 60 && i < 68 ? 0xEE : static_cast<u8>(i));
        }
        check(ok, "3: landing across two chunks kept the store");
        std::array<u64, 2> taken{};
        ExactDrop(Base + 0x5000, 128);
    }
    // 4. A remap: the unmap retires the range's fragments, the next mapping inherits none
    {
        ExactInsert(Base + 0x1000 + 8, 8, true);
        ExactDrop(Base + 0x1000, 0x1000);
        std::array<u64, 1> masks{};
        check(ExactTake(Base + 0x1000, 64, masks.data()) == 0, "4: retired");
    }
    // 5. An alias: one store collected at two device addresses gives each its fragment
    {
        const std::array<u64, 2> aliases{Base + 0x2000 + 16, Base + 0x3000 + 16};
        for (const u64 alias : aliases) {
            ExactInsert(alias, 2, true);
        }
        std::array<u64, 1> masks{};
        const bool first = ExactTake(Base + 0x2000, 64, masks.data()) == 1 && masks[0] == 0x30000;
        const bool second = ExactTake(Base + 0x3000, 64, masks.data()) == 1 && masks[0] == 0x30000;
        check(first && second, "5: one fragment per alias");
        ExactDrop(Base + 0x2000, 0x2000);
    }
    // 6. A failed store leaves a marker (nothing to inline); a taken entry stays with nothing
    //    pending, so another collector's collect of the same store inlines nothing more
    {
        ExactInsert(Base + 0x6000 + 4, 4, false);
        std::array<u64, 1> masks{};
        const bool marker = ExactTake(Base + 0x6000, 64, masks.data()) == 1 && masks[0] == 0;
        ExactInsert(Base + 0x7000 + 16, 4, true);
        const bool first = ExactTake(Base + 0x7000, 64, masks.data()) == 1 && masks[0] == 0xF0000;
        const bool again = ExactTake(Base + 0x7000, 64, masks.data()) == 1 && masks[0] == 0;
        check(marker && first && again, "6: marker, taken once per store");
        ExactDrop(Base + 0x6000, 0x2000);
    }
    // The landing rule (LandBytes) over a download's owed bytes: the scenes never land around
    // a fragment, so these cases are its only run. `land` models WriteBackDownload's chunk.
    const auto land = [&](u64 chunk, u64 owed, const std::array<u8, 64>& download,
                          std::array<u8, 64>& guest) {
        std::array<u64, 64> masks{};
        const u64 present = ExactPeekPage(chunk & ~u64{0xFFF}, masks.data());
        const u64 index = (chunk & 0xFFF) / 64;
        const u64 write = LandBytes(((present >> index) & 1) != 0, masks[index], owed);
        ForEachByteRun(write, [&](u32 first, u32 count) {
            std::memcpy(guest.data() + first, download.data() + first, count);
        });
    };
    std::array<u8, 64> download{};
    for (u32 i = 0; i < 64; ++i) {
        download[i] = static_cast<u8>(0xC0 + i); // the download's snapshot (older than S1, S2)
    }
    // 7. S1 gathered, S2 pending, a stale download arrives: S1 and S2 stay, the GPU bytes
    //    outside both land. S1's gather took its bytes out of the download (ClearDownload).
    {
        const u64 chunk = Base + 0x8000;
        std::array<u8, 64> guest{};
        guest[0] = 0x11; // S1 at 0-1, gathered
        guest[1] = 0x12;
        ExactInsert(chunk, 2, true);
        std::array<u64, 1> masks{};
        (void)ExactTake(chunk, 64, masks.data());
        const u64 owed = ~u64{0} & ~u64{0x3}; // the gather's inline: S1's bytes no longer owed
        guest[8] = 0x21; // S2 at 8-9, pending
        guest[9] = 0x22;
        ExactInsert(chunk + 8, 2, true);
        land(chunk, owed, download, guest);
        bool ok = true;
        for (u32 i = 0; i < 64; ++i) {
            const u8 want = i == 0 ? 0x11 : i == 1 ? 0x12 : i == 8 ? 0x21 : i == 9 ? 0x22
                                                                     : static_cast<u8>(0xC0 + i);
            ok &= guest[i] == want;
        }
        check(ok, "7: S1 gathered + S2 pending + stale landing");
        ExactDrop(chunk, 64);
    }
    // 8. An entry with nothing pending (its stores applied) and an owed GPU byte: landed
    {
        const u64 chunk = Base + 0x9000;
        std::array<u8, 64> guest{};
        ExactInsert(chunk + 4, 4, true);
        std::array<u64, 1> masks{};
        (void)ExactTake(chunk, 64, masks.data());
        land(chunk, u64{1} << 40, download, guest);
        check(guest[40] == 0xC0 + 40 && guest[4] == 0, "8: present-zero lands the owed byte");
        ExactDrop(chunk, 64);
    }
    // 9. A failed exclusive store (a marker) and an owed GPU byte: landed
    {
        const u64 chunk = Base + 0xA000;
        std::array<u8, 64> guest{};
        ExactInsert(chunk + 4, 4, false);
        land(chunk, (u64{1} << 4) | (u64{1} << 50), download, guest);
        check(guest[4] == 0xC0 + 4 && guest[50] == 0xC0 + 50, "9: marker lands the owed bytes");
        ExactDrop(chunk, 64);
    }
    // 10. No entry (unknown): nothing lands, the chunk keeps the CPU's bytes
    {
        const u64 chunk = Base + 0xB000;
        std::array<u8, 64> guest{};
        ExactInsert(Base + 0xB800, 4, true); // (another chunk of the page has one)
        land(chunk, ~u64{0}, download, guest);
        check(std::ranges::all_of(guest, [](u8 v) { return v == 0; }), "10: absent lands nothing");
        ExactDrop(Base + 0xB000, 0x1000);
    }
    SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "EDEN_NX2_EXACT_STORES self-test: {} failed ({})", failed, detail);
    } else {
        LOG_INFO(HW_GPU, "EDEN_NX2_EXACT_STORES self-test: passed (cases 1-10)");
    }
}

void SelfTest() noexcept {
    if (mode == Mode::Off || (!CohCensus::on && g_fault.cls == FaultNone)) {
        return;
    }
    static std::atomic<bool> ran{};
    if (ran.exchange(true)) {
        return; // once a process
    }
    namespace Direct = Common::Nx2Direct;
    // Pages no mapping uses: the last of the device address space
    constexpr u64 HostPage = EPOCH_PAGES - 2;
    constexpr u64 NativePage = EPOCH_PAGES - 4;
    constexpr u64 SuspectPage = EPOCH_PAGES - 6;
    constexpr u64 PageSize = u64{1} << EPOCH_PAGE_BITS;
    const auto state_of = [](u64 page) {
        return (EpochWord(page).load(std::memory_order_relaxed) >> EpochShift(page)) & 15;
    };
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    // Also covers the joined helper thread created inside this test.
    const ImageExclusion suppress_images;
    t_selftest = true;
    try {
        // Host store: announced, then held before its page lock while a reader closes the
        // page and reads it under that lock (the injected delay between OnCPUWrite and the
        // store).
        {
            const u64 addr = (HostPage << EPOCH_PAGE_BITS) + 0x40;
            std::mutex page_lock;
            std::atomic<u32> stage{0};
            u64 ram = 1;
            u64 reader_seq = 0;
            u64 reader_value = 0;
            const u64 before = seq.load(std::memory_order_relaxed);
            std::thread reader{[&] {
                t_selftest = true;
                while (stage.load(std::memory_order_acquire) != 1) {
                    std::this_thread::yield();
                }
                {
                    std::scoped_lock lock{page_lock};
                    reader_seq = Reprotect(HostPage << EPOCH_PAGE_BITS, PageSize);
                    reader_value = ram;
                }
                stage.store(2, std::memory_order_release);
            }};
            Invalidate(addr, 8);
            StoreMarked(addr, 8);
            stage.store(1, std::memory_order_release);
            while (stage.load(std::memory_order_acquire) != 2) {
                std::this_thread::yield();
            }
            {
                StoreSection section{page_lock};
                ram = 2;
            }
            reader.join();
            const u64 after = seq.load(std::memory_order_relaxed);
            check(reader_value == 1, "host: the reader saw the store");
            check(after - before == 1, "host: not exactly one publish");
            check(reader_seq < after, "host: the reader ranks at or above the store");
            // A store that did not happen publishes nothing
            StoreMarked(addr, 8);
            {
                StoreSection section{page_lock};
                section.stored = false;
            }
            check(seq.load(std::memory_order_relaxed) == after, "host: a failed store published");
        }
        // Native store: a guest-driven epoch, re-protected while this thread owes the
        // revocation (batched invalidation).
        {
            const u64 addr = NativePage << EPOCH_PAGE_BITS;
            ++t_edge_reason;
            EdgeOpen(NativePage);
            --t_edge_reason;
            check((state_of(NativePage) & EpochGuest) != 0, "native: no epoch at the edge");
            const bool owed = std::exchange(Direct::t_kick_owed, true);
            const u64 before = seq.load(std::memory_order_relaxed);
            const u64 queued = Reprotect(addr, PageSize);
            check(queued == 0 && seq.load(std::memory_order_relaxed) == before,
                  "native: minted before the revocation");
            Direct::t_kick_owed = owed;
            CloseDeferred();
            check(seq.load(std::memory_order_relaxed) == before + 1,
                  "native: not exactly one mint at the deferred close");
            check(state_of(NativePage) == 0, "native: the epoch stayed open");
            // Writable again before the queued close: it stays open, the next close mints
            ++t_edge_reason;
            EdgeOpen(NativePage);
            Direct::t_kick_owed = true;
            (void)Reprotect(addr, PageSize);
            EdgeOpen(NativePage);
            --t_edge_reason;
            Direct::t_kick_owed = owed;
            const u64 reopened = seq.load(std::memory_order_relaxed);
            CloseDeferred();
            check(seq.load(std::memory_order_relaxed) == reopened &&
                      (state_of(NativePage) & EpochGuest) != 0,
                  "native: a reopened page was closed");
            const u64 closed = Reprotect(addr, PageSize);
            check(closed == reopened + 1 && state_of(NativePage) == 0,
                  "native: the reopened page's close");
        }
        // A block write over 17 separate fragments and 3 touching ones: nothing is minted
        // before its end, then one mint for each range
        {
            const u64 base = (SuspectPage - 64) << EPOCH_PAGE_BITS;
            const u64 before = seq.load(std::memory_order_relaxed);
            BeginBlockWrite();
            for (u64 i = 0; i < 17; ++i) {
                (void)EmitInvalidate(base + i * 2 * PageSize, 16, static_cast<u32>(CacheType::All));
            }
            for (u64 i = 0; i < 3; ++i) {
                (void)EmitInvalidate(base + 40 * PageSize + i * PageSize, PageSize,
                                     static_cast<u32>(CacheType::All));
            }
            check(seq.load(std::memory_order_relaxed) == before, "block: minted before the copy");
            EndBlockWrite();
            check(seq.load(std::memory_order_relaxed) == before + 18,
                  "block: not one mint for each range after the copy");
        }
        // A close under a range that is being unmapped mints nothing
        {
            const u64 addr = NativePage << EPOCH_PAGE_BITS;
            ++t_edge_reason;
            EdgeOpen(NativePage);
            --t_edge_reason;
            const u64 before = seq.load(std::memory_order_relaxed);
            BeginRetire(addr, PageSize);
            (void)Reprotect(addr, PageSize);
            Retire(addr, PageSize);
            check(seq.load(std::memory_order_relaxed) == before && state_of(NativePage) == 0,
                  "retire: a close under an unmap minted");
        }
        // A suspect epoch closes without a mint
        {
            const u64 before = seq.load(std::memory_order_relaxed);
            const u32 reason = std::exchange(t_edge_reason, 0);
            EdgeOpen(SuspectPage);
            t_edge_reason = reason;
            check((state_of(SuspectPage) & EpochSuspect) != 0, "suspect: no epoch at the edge");
            (void)Reprotect(SuspectPage << EPOCH_PAGE_BITS, PageSize);
            check(seq.load(std::memory_order_relaxed) == before && state_of(SuspectPage) == 0,
                  "suspect: minted or stayed open");
        }
    } catch (...) {
        ++failed;
        detail += " (exception)";
    }
    t_selftest = false;
    for (const u64 page : {HostPage, NativePage, SuspectPage}) {
        EpochWord(page).fetch_and(~(u64{15} << EpochShift(page)), std::memory_order_relaxed);
    }
    t_deferred.clear();
    const char* const fault = g_fault.cls == FaultSection          ? "section"
                              : g_fault.cls == FaultEdge           ? "edge"
                              : g_fault.cls == FaultCloseDeferred  ? "close_deferred"
                              : g_fault.cls != FaultNone           ? "other"
                                                                   : "";
    if (failed != 0) {
        SelftestFailed(failed);
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH self-test: {} checks failed (fault \"{}\"): {}",
                  failed, fault, detail);
    } else {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH self-test: passed (fault \"{}\")", fault);
    }
    CohCensus::WriteLine(fmt::format(R"({{"t":"selftest","failed":{},"fault":"{}","what":"{}"}})",
                                     failed, fault, detail));
}

void WriteAudit() noexcept {
    if (mode == Mode::Off || !CohCensus::on) {
        return;
    }
    try {
        std::scoped_lock lock{g_suspect_mutex};
        for (const SuspectSite& site : g_suspect_sites) {
            if (site.key == 0) {
                break;
            }
            CohCensus::WriteLine(fmt::format(R"({{"t":"edge","opens":{},"bt":"{}"}})", site.opens,
                                             site.stack));
        }
        if (g_suspect_unlisted != 0) {
            CohCensus::WriteLine(
                fmt::format(R"x({{"t":"edge","opens":{},"bt":"(more callers)"}})x",
                            g_suspect_unlisted));
        }
    } catch (...) {
    }
}

} // namespace VideoCommon::Coh
