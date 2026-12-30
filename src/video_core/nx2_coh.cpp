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
#include "video_core/nx2_book_door.h"
#include "video_core/cache_types.h"
#include "video_core/draw_prep.h"
#include "video_core/nx2_coh_store.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/texture_cache/image_pages.h"

namespace VideoCommon::Coh {

namespace {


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
        "inline", "report",        "mat",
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
/// ProdState's bit 2 (set only on paths the fabric off never takes)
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
[[gnu::noinline]] void SectionMint() noexcept;
[[gnu::noinline]] void SectionCollected(bool stored) noexcept;
[[gnu::noinline]] void CpuMint(bool certain) noexcept;
[[gnu::noinline]] void BatchSeq() noexcept;
[[gnu::noinline]] void PublishMarked(u64 device_addr, u64 size, bool physical) noexcept;
[[gnu::noinline]] void ExactNoteRepair(u64 bytes) noexcept;

/// Deferred revocation is exercised only by the epoch self-test.
constinit thread_local bool t_test_kick_owed{};
thread_local std::vector<std::pair<u64, u64>> t_deferred;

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
                    kind == KindCpu ? 0 : Tick(view, kind);
    Nx2Perf::Add(Nx2Perf::Counter::CohMints);
    if (CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteEmit(view, certain, 0, device_addr, size, kind);
    }
    return now;
}
} // Anonymous namespace

u64 EmitRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size) noexcept {
    u64 standalone = 0;
    if (kind == KindCpu) {
        if (!t_materialising || t_mat_fault) {
            CpuMint(certain);
            standalone = t_cpu_seq;
        }
    } else if (kind != KindUnprotect && kind != KindReprotect) {
        if (!t_materialising || t_mat_fault) {
            standalone = mode == Mode::Off ? AcceptStandalone() : size ? Tick(view, kind) : 0;
        }
    }
    // A CPU section already published the backing once; aliases below
    // remain independent census witnesses, not new book stores.
    if (kind != KindCpu || !(t_fabric_only & 8)) BookDoor::Emitted(view, kind, certain, device_addr, size, standalone);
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

u64 EmitReport(u64 device_addr, bool has_timestamp) noexcept {
    // With the census on, EmitRange below takes the number instead.
    const u64 number = CohCensus::on ? 0 : AcceptStandalone();
    // The book hears of it here, whether or not the fabric is on; below its emit would be told as a store or a window's write.
    if (!t_selftest) CohBook::Feed::ReportBegins(device_addr, device_addr + (has_timestamp ? 16 : 4));
    const CohBook::Feed::ReportTelling told{device_addr, has_timestamp ? 16U : 4U};
    if (mode == Mode::Off && !CohCensus::on) {
        return number;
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
    const u64 emitted = EmitRange(direct ? ViewDirect : ViewRam, KindReport, true, device_addr, size);
    return CohCensus::on ? 0 : emitted;
}

namespace {
/// A bind's sequence number over its reach (the fabric is on).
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
        g_op.reservations[g_op.reserved - 1].book = CohBook::Feed::Now();
        // (coh_reservations, by FlushOpCounters)
        g_op.reserved_total.store(g_op.reserved_total.load(std::memory_order_relaxed) + 1,
                                  std::memory_order_relaxed);
        return 0;
    }
    if (reserve) [[unlikely]] {
        // No sequence number before the operation is accepted.
        Nx2Perf::Add(Nx2Perf::Counter::CohReserveOverflow);
        CohBook::Feed::BindOverflow();
        return 0;
    }
    // A write of its own (a copy's or a DMA's destination marked written, a fill): accepted
    // where it is called.
    if (guessed) {
        Nx2Perf::Add(Nx2Perf::Counter::CohReachRecordsOnly);
    }
    if (t_materialising == 0) {
        // (EmitRange below tells it only with the fabric on. A guess is told as one: it may have written all of its reach)
        const u64 number = mode == Mode::Off || guessed ? seq.fetch_add(1) + 1 : 0;
        if (number != 0) BookDoor::Emitted(view, KindDma, false, device_addr, size, number);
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

std::span<const Reservation> TakeReservations() noexcept {
    OpState& op = g_op;
    const u32 count = std::exchange(op.reserved, 0U);
    return {op.reservations.data(), count};
}

std::span<const Reservation> Reserved() noexcept {
    return {g_op.reservations.data(), g_op.reserved};
}

void CommitReservation(const Reservation& reservation, bool mint, bool /*defer*/) noexcept {
    // A guessed bind is announced up to the end of the image under it only. The shader can write behind that, and the book
    // is told what cannot be ruled out.
    const CohBook::Feed::Resolves told{reservation.book, reservation.view == ViewDirect, reservation.addr, reservation.addr + reservation.size, mint && reservation.mint};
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
        // (the book goes by the place in the backing, and all addresses of one store are one place. Their hull is not)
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
/// The texture cache's part of a guessed reach: the end of
/// the image that holds `device_addr`, clipped to `end`; `device_addr` when none does or the
/// query cannot answer here.
u64 ImageLimit(u64 device_addr, u64 end) noexcept {
    const ImageEndQuery query = image_end_query;
    const u64 image_end = query.fn != nullptr ? query.fn(query.self, device_addr) : 0;
    return image_end > device_addr ? (std::min)(end, image_end) : device_addr;
}
} // Anonymous namespace

u64 GuessedReadLimit(u64 device_addr, u64 size, u8* source) noexcept {
    if (size == 0) {
        return device_addr;
    }
    const u64 end = device_addr + size;
    u64 limit = ImageLimit(device_addr, end);
    u8 from = limit > device_addr ? 1 : 0;
    const ImageEndQuery query = image_end_query;
    if (query.held == nullptr || !query.held(query.self)) {
        from |= 4;
    }
    if (source != nullptr) {
        *source = from;
    }
    return limit;
}

void ExactCount(u64 fallback_chunks, u64 spared_bytes, u64 saved_bytes, u64 check_fails) noexcept {
    Nx2Perf::Add(Nx2Perf::Counter::CohExactFallback, fallback_chunks);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSpared, spared_bytes);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactSavedGather, saved_bytes);
    Nx2Perf::Add(Nx2Perf::Counter::CohExactCheckFail, check_fails);
}

StoreNumber::StoreNumber() noexcept {
    t_section_seq = seq.fetch_add(1) + 1;
}

StoreNumber::StoreNumber(u64 published) noexcept {
    t_section_seq = published;
    t_fabric_only |= 8; // these alias notifications do not write a second time
}

void PublishBlock(const u8* host, u64 size, u64 device, u64& number) noexcept {
    if (!host || !size || StoreExcluded() || !BookDoor::Active()) return;
    if (!number) number = seq.fetch_add(1) + 1;
    t_cpu_seq = number;
    BookDoor::StoredPhysical(host, size, device, number);
}

u64 PublishRow(const u8* page, u64 device, std::span<const StoreShort::Block> stores) noexcept {
    const u64 first = seq.fetch_add(stores.size()) + 1;
    t_cpu_seq = first + stores.size() - 1;
    BookDoor::StoredRow(page, device, stores, first);
    return first;
}

StoreNumber::~StoreNumber() {
    t_fabric_only &= ~u8{8};
    t_section_seq = 0;
}

void PublishPhysical(const u8* host, u64 size, bool stored) noexcept {
    if (!stored || !size || t_host_access == 2 || (ProdState() & 3) || !BookDoor::Active()) return;
    SectionMint();
    t_cpu_seq = t_section_seq;
    const u64 device = t_store_notes.count ? t_store_notes.ranges[0].first : t_collect.count ? t_collect.addrs[0] : 0;
    BookDoor::StoredPhysical(host, size, device, t_section_seq);
}

void StoreSectionEnd(std::mutex& mutex, bool stored, StoreCut* /*cut*/) noexcept {
    if (std::exchange(t_host_access, 0) == 2) {
        stored = false; // a refused reservation: the write comes again
    }
    // 2C-c: ... and its exact bytes are published now, under the page lock, per alias and at
    // the section's one number (the gather publishes nothing for its rounded chunks any more)
    const bool physical = t_section_seq != 0;
    if (!physical) SectionCollected(stored);
    // EDEN_NX2_EXACT_STORES: the store's bytes, per alias it is collected at, are in guest
    // memory now and its collects done: the gather inlines exactly these. Under the page lock.
    if (exact_mode != ExactMode::Off) {
        const CollectNote note = std::exchange(t_collect, CollectNote{});
        const bool repair = std::exchange(t_collect_repair, false);
        // A store that happened, or a repair of bytes guest memory holds: a fragment. A store
        // that failed (nothing changed): a marker, so the gather inlines nothing there.
        const bool bytes = stored || repair;
        Nx2Perf::Add(bytes ? Nx2Perf::Counter::CohExactFragments
                           : Nx2Perf::Counter::CohExactUnstored,
                     note.count);
    }
    // Under the page lock: a transfer or a landing sees the bytes and their version together
    StoreNotes& notes = t_store_notes;
    if (CohCensus::on) [[unlikely]] {
        CohCensus::HostSectionPublish(true); // (the oracle matches each store to its section)
    }
    for (u32 i = 0; i < notes.count; ++i) {
        if (!stored) {
            // (the census withdraws the announcement; first: the block keeps its shape)
            Nx2Perf::Add(Nx2Perf::Counter::CohStoreUnstored);
            if (CohCensus::on && !t_selftest) [[unlikely]] {
                // (the oracle noted a store when the caches were told: it did not happen)
                CohCensus::NoteCpuStore(notes.ranges[i].first, notes.ranges[i].second,
                                        CohCensus::StoreVoid);
            }
        } else if (!FaultHit(FaultSection)) {
            Nx2Perf::Add(Nx2Perf::Counter::CohStorePublishes);
            PublishMarked(notes.ranges[i].first, notes.ranges[i].second, physical);
        }
    }
    notes.count = 0;
    t_section_seq = 0;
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
}

// StoreSectionEnd, every section: the collected aliases of a store that happened. A store that
// did not happen (a re-mark, maintenance, a failed exclusive, a refused reservation) publishes
// nothing; what it announced is withdrawn.
void SectionCollected(bool stored) noexcept {
    const CollectNote& note = t_collect;
    if (note.count == 0 || note.size == 0) {
        return;
    }
    if (!stored) {
        return;
    }
    SectionMint();
    for (u64 i = 0; i < note.count; ++i) {
        BookDoor::Stored(note.addrs[i], note.addrs[i] + note.size, t_section_seq);
    }
}

// EmitRange, a CPU publication: its number. The gather's publication of a collector's rounded
// chunk (not certain, no tag) takes none: the store's section end published the exact bytes.
void CpuMint(bool certain) noexcept {
    if ((!certain && t_fabric_only == 0) || ((t_fabric_only & 8) && !t_section_seq)) {
        t_cpu_seq = 0;
        return;
    }
    const u64 own = t_section_seq;
    t_cpu_seq = own != 0 ? own : seq.fetch_add(1) + 1;
}

// Keep the RMW result, not a later load of a clock shared with other CPUs.
void BatchSeq() noexcept {
    t_cpu_seq = seq.fetch_add(1) + 1;
}

void PublishMarked(u64 device_addr, u64 size, bool physical) noexcept {
    SectionMint();
    t_fabric_only = physical ? 4 | 8 : 4; // bit 3: the backing was published before its aliases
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
    CohBook::Feed::Opened(device_page);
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
    if (guest && CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteEpoch(device_page, 1, true); // (before: no close of it is noted earlier)
    }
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
            if (CohCensus::on && !t_selftest) [[unlikely]] {
                CohCensus::NoteEpoch(run_begin, run_pages, false); // (after its publish)
            }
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
    if (t_test_kick_owed && !FaultHit(FaultCloseDeferred)) {
        // Simulate a revocation still in flight. A page reopened before it ends stays open.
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

void NotifyInvalidation(u64 addr, u64 size, u32 which) noexcept {
    CohCensus::NoteInvalidate(addr, size, which);
    EmitInvalidate(addr, size, which);
}

void BeginRetire(u64 device_addr, u64 size) noexcept {
    if (mode != Mode::Off) {
        t_retiring = {device_addr, device_addr + size};
    }
}

void Retire(u64 device_addr, u64 size) noexcept {
    t_retiring = {};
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
    if (CohCensus::on && !t_selftest) [[unlikely]] {
        CohCensus::NoteEpoch(first, last - first + 1, false);
    }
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
    // The caller's bytes are in guest memory (its copy came first)
    return EmitRange(ViewRam, KindCpu, true, device_addr, size);
}

void BeginOpSlow() noexcept {
    OpState& op = g_op;
    if (op.reserved != 0) [[unlikely]] {
        // The operation before was dropped: it cancels (nothing it bound was cut or minted)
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
            const bool owed = std::exchange(t_test_kick_owed, true);
            const u64 before = seq.load(std::memory_order_relaxed);
            const u64 queued = Reprotect(addr, PageSize);
            check(queued == 0 && seq.load(std::memory_order_relaxed) == before,
                  "native: minted before the revocation");
            t_test_kick_owed = owed;
            CloseDeferred();
            check(seq.load(std::memory_order_relaxed) == before + 1,
                  "native: not exactly one mint at the deferred close");
            check(state_of(NativePage) == 0, "native: the epoch stayed open");
            // Writable again before the queued close: it stays open, the next close mints
            ++t_edge_reason;
            EdgeOpen(NativePage);
            t_test_kick_owed = true;
            (void)Reprotect(addr, PageSize);
            EdgeOpen(NativePage);
            --t_edge_reason;
            t_test_kick_owed = owed;
            const u64 reopened = seq.load(std::memory_order_relaxed);
            CloseDeferred();
            check(seq.load(std::memory_order_relaxed) == reopened &&
                      (state_of(NativePage) & EpochGuest) != 0,
                  "native: a reopened page was closed");
            const u64 closed = Reprotect(addr, PageSize);
            check(closed == reopened + 1 && state_of(NativePage) == 0,
                  "native: the reopened page's close");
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
