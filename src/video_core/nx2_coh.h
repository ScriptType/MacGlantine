// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string_view>
#include <utility>

#include "common/common_types.h"

// The coherence fabric (plans/coh-plan-2026-12-14.md): one clock and one emit funnel for every
// view of guest memory. A guest write through a view mints a sequence number and is emitted
// once; the other views learn of it by pushed stale marks and are repaired when they are next
// used. Data never moves at an emit.
//
// EDEN_NX2_COH=off|shadow|verify (default off; Stage 1 of the plan):
//   shadow  the write funnels mint and emit, counted on the frame line (coh_mints), and the
//           direct conflict question is classified by reach (coh_links: the binding's base
//           lies in a GPU-modified image; coh_suspect_bytes: only its guessed bound reaches
//           one); nothing else changes.
//   verify  as shadow (the checks of later increments hang here).
// With EDEN_NX2_COH_CENSUS (nx2_coh_census.h) every emit is also handed to the oracle, which
// reports a guest write it saw that no emit announced ("me": missing emit) and an emit that
// came with a materialisation and no guest write ("xe": extra emit).
//
// The emit sites (only guest operations mint; uploads, downloads, write-backs, alias copies
// and mirrors never do):
//   guest memory   query reports, when they are recorded (QueryCacheBase::CounterReport);
//                  the CPU's stores where their bytes become readable (the signals below:
//                  the page-lock section of a host store, the gather, the close of a
//                  write epoch); the guest writes of a FlushCaching batch (inline writes
//                  that take that path among them); inline writes uploaded in place or
//                  written into a direct window; InvalidateRegion when it tells of a
//                  CPU-side write (not of a mirror), after the copy
//   buffer copy    BufferCache::MarkWrittenBuffer (bound for writing: maybe), DMA copy and clear
//   direct window  a draw's or dispatch's direct written ranges, DMA copies and clears into
//                  direct pages, the indirect dimensions copy, an image copied to guest memory
//   image          only at the commit of an accepted guest operation (plan, amendment 3:
//                  cache the computation, never the notification): the first statement of
//                  CommitDrawWrites (the slots the draw writes and its written storage
//                  images, before the memo that skips the cache's own bookkeeping),
//                  CommitClearWrites (the cleared targets; a deferred clear's later recording
//                  sends nothing), CommitDispatchWrites and the indirect dispatch; a copy's
//                  or blit's destination at that operation. Binding an image for writing
//                  sends nothing.
// Not mints:
//   a materialisation (Materialising below): the clear alias fill, which goes through
//           MarkWrittenBuffer (counted: coh_materialised)
//   a CPU read fault's invalidation (KindUnprotect, t_read_fault): the flush has landed.
//           Nothing was written: no tick (counted: coh_unprotects). Where its pages lose
//           their protection a write epoch opens like for any hand-over (EdgeOpen): guest
//           memory may change unseen there until the epoch closes
//   a landing: InvalidateRegion from a query result written into guest memory (the report
//           minted when it was recorded), or from a mirror (above)
// An emit is a notify: it never locks, waits, records or repairs.
// The hooks are calls to out-of-line noexcept functions placed before existing code: the
// hooked functions keep their shape (PGO).
namespace VideoCommon::Coh {

enum class Mode : u8 { Off, Shadow, Verify };

inline const Mode mode = [] {
    const char* const value = std::getenv("EDEN_NX2_COH");
    if (value == nullptr) {
        return Mode::Off;
    }
    const std::string_view text{value};
    return text == "shadow" ? Mode::Shadow : text == "verify" ? Mode::Verify : Mode::Off;
}();

/// The content clock: one tick per emitted guest write. (It takes over the texture cache's
/// modification tick when the stale marks are applied; in shadow mode it only counts.)
alignas(128) inline std::atomic<u64> seq{};

enum View : u8 { ViewRam, ViewDirect, ViewBuffer, ViewImage };
enum Kind : u8 {
    KindCpu,
    KindInline,
    KindBind,
    KindRecorded,
    KindDma,
    KindUnprotect,
    KindReport,
    KindReprotect,
    KindClear, ///< an accepted clear: it may be recorded later, with the next pass
};

/// Set before RasterizerInterface::OnCacheInvalidation is called for a CPU read fault
/// (GPU::ReadAndInvalidate): its guest memory emit is an unprotect, not a write. EmitTrap
/// takes it (a store before the call only: code after the call would give the hot callers a
/// new block).
/// It holds the call's address (0: none), so a call that returns before EmitTrap (no address
/// or size) leaves nothing a later call for another address could take.
inline constinit thread_local u64 t_read_fault = 0;
/// Materialisations in progress on this thread: an emit reached inside one mints nothing.
inline constinit thread_local u32 t_materialising = 0;

// A zero count proves THIS thread needs neither TLS exclusion. The increment
// precedes the local state change; decrement follows its restoration. A scope
// on another thread can only send us through the original exact TLS check.
inline constinit std::atomic<u32> image_exclusions{};
struct ImageExclusion {
    ImageExclusion() noexcept { image_exclusions.fetch_add(1, std::memory_order_relaxed); }
    ~ImageExclusion() { image_exclusions.fetch_sub(1, std::memory_order_relaxed); }
    ImageExclusion(const ImageExclusion&) = delete;
    ImageExclusion& operator=(const ImageExclusion&) = delete;
};

/// A materialisation that goes through a minting funnel (not for hot functions: a local with
/// a destructor changes their shape).
struct Materialising : private ImageExclusion {
    Materialising() noexcept {
        ++t_materialising;
    }
    ~Materialising() {
        --t_materialising;
    }
    Materialising(const Materialising&) = delete;
    Materialising& operator=(const Materialising&) = delete;
};

/// A guest write through guest memory, a direct window or a buffer copy over
/// [device_addr, device_addr + size). `certain`: it happens and covers the range (else: it may).
/// Returns its sequence number (0: nothing minted).
[[gnu::noinline]] u64 EmitRange(u8 view, u8 kind, bool certain, u64 device_addr,
                                u64 size) noexcept;
/// A guest write through the image with host handle `handle` over its guest range. `stamp`:
/// the image's stamp of this write (ImageBase::coh_stamp; for EDEN_NX2_COH_DIR).
[[gnu::noinline]] u64 EmitImage(u8 kind, bool certain, u64 handle, u64 device_addr, u64 size,
                                u64 stamp) noexcept;
// Reach classes of a write (plan, round 2), replacing "partial or maybe":
//   proven overwrite   the write covers the range without gaps: mint, nothing to inherit
//   bounded            a proven reach or an exact size: inherit, then mint
//   possible           a guessed size whose base lies in a linked image: inherit up to the
//                      image's end, mint only there
//   suspect            a guessed size that only overlaps by its bound: no inherit, no mint,
//                      counted. The owner before stays current.
enum Reach : u8 { ReachOverwrite, ReachBounded, ReachPossible, ReachSuspect };

// The operation transaction (plan amendment 6, ruling 3). It runs in every mode, whatever
// EDEN_NX2_COH says: a draw, dispatch or clear opens a window (BeginOp); its write binds are
// reserved, not acted on; the commit hook of an accepted operation takes one sequence number
// (StampOp), cuts R1's records over each reservation's reach and, with the fabric on, mints
// over the same reach (CommitReservation); CommitOp closes. An operation that is dropped is
// never committed: the next BeginOp (or DiscardOp) throws its reservations away, and nothing
// it bound was cut. One reach serves the inherit (BufferCache::CohBindWritten's repair, before
// the reservation), the cut and the mint.

/// A bind reserved in the open operation. `limit`: the end of its reach, decided where the
/// bind was marked written, before its inherit ran over [addr, limit): addr + size for an
/// exact or bounded size; for a guessed one the end of the recorded image that holds the base,
/// or `addr` when none does (suspect: nothing inherited, nothing cut). `mint`: false for a
/// bind made inside a materialisation (cut like any, no sequence number).
struct Reservation {
    u64 addr;
    u64 size;
    u64 limit;
    u8 view;
    bool guessed;
    bool mint;
    u64 registration{};
};
/// The operation open on the thread that prepares guest operations. A plain object, on its own
/// cache line: only that thread opens, reserves and commits (a thread-local read is a call
/// here). No other thread reads it: EmitBindReach tests `in_op` first, and the fabric's Tick
/// goes by a thread-local copy of `open`.
struct alignas(64) OpState {
    bool open = false;
    u32 reserved = 0;
    u32 gen = 0;  ///< counts the operations begun (a reach fixed in one is not another's)
    u64 seq = 0;  ///< the open operation's sequence number, 0 until it is accepted
    u64 last = 0; ///< the last committed operation's
    /// The number an image write takes as its stamp now (TextureCache::CohImageWrite): the
    /// accepted operation's (StampOp), or that of a write of its own (StampStandalone, called
    /// right before it).
    u64 stamp = 0;
    /// Accepted operations and reserved binds so far, for the frame counters coh_ops and
    /// coh_reservations (FlushOpCounters adds what is new once per frame). Written by the
    /// operation thread with a plain load and store, read by whoever flushes: atomics for
    /// that read, never a read-modify-write.
    std::atomic<u64> accepted{0};
    std::atomic<u64> reserved_total{0};
    std::array<Reservation, 64> reservations{};
};
inline constinit OpState g_op{};

/// A write bind with its reach (BufferCache::CohBindWritten: storage and texel buffers bound
/// for writing, transform feedback, a shadow writer's cache copy, a direct window; also a
/// copy's or a DMA's destination marked written). `view`: ViewBuffer or ViewDirect.
/// `in_op`: a bind of the draw or dispatch being set up: reserved (at most 64). A bind past
/// the 64 is cut where it is made, over its reach, and not minted (coh_reserve_overflow).
/// Anything else is a write of its own, accepted where it is called: its records are cut at
/// once (with the guessed flag's reach rule), it takes a sequence number in every mode, and
/// with the fabric on it mints at once (a guessed one is suspect).
[[gnu::noinline]] u64 EmitBindReach(u8 view, u64 device_addr, u64 size, u64 limit, bool guessed,
                                    bool in_op) noexcept;
/// The open operation's reservations, taken (none are left reserved). What an operation still
/// holds when the next begins was never committed (coh_dropped_binds).
[[nodiscard, gnu::noinline]] std::span<const Reservation> TakeReservations() noexcept;
/// Resolves one at the commit hook. The cut over [addr, limit) in every mode (bytes it still
/// finds were not inherited: coh_r1_cut_uninherited). `mint` (the operation was accepted as
/// one that may write), with the fabric on: the sequence number over the same reach, and
/// nothing for a guessed bind without one (suspect). No other reach is looked up here.
[[gnu::noinline]] void CommitReservation(const Reservation& reservation, bool mint, bool defer = true) noexcept;
/// The open operation is accepted: its one sequence number (taken once; the emits of the
/// operation share it, and its image writes take it as their stamp).
void ArmReservations() noexcept;
inline u64 StampOp() noexcept {
    OpState& op = g_op;
    if (op.seq == 0) {
        if (op.reserved) ArmReservations();
        op.seq = seq.fetch_add(1) + 1;
        // (coh_ops, by FlushOpCounters: no counter add per operation)
        op.accepted.store(op.accepted.load(std::memory_order_relaxed) + 1,
                          std::memory_order_relaxed);
    }
    op.stamp = op.seq;
    return op.seq;
}
/// An image write of its own (a copy, a blit, a DMA upload, a draw-texture) is accepted: its
/// number, taken before the write so that the image's stamp and, with the fabric on, its emit
/// carry this one number. In every mode. On the operation thread, right before
/// TextureCache::CohImageWrite(..., KindDma).
[[gnu::noinline]] u64 StampStandalone() noexcept;
/// Once per frame: what g_op counted since the last call goes to the frame counters; the
/// self-tests' failures since boot are added every frame (coh_selftest_fail: not 0 in any
/// frame line = a self-test failed, whenever it ran).
void FlushOpCounters() noexcept;
/// A self-test's failed checks (boot or later).
void SelftestFailed(u64 count) noexcept;
/// A write of its own was accepted outside the transaction (a DMA copy or clear, an inline
/// write uploaded in place, a flushed batch of guest-memory stores, a report, a destination
/// marked written, a blit, a draw-texture, a DMA upload): with the fabric off its sequence
/// number is taken here (with it on, its emit takes one).
[[gnu::noinline]] u64 AcceptStandalone() noexcept;
/// ... when `accepted` (for callers that must not gain a branch).
[[gnu::noinline]] void AcceptStandaloneIf(bool accepted) noexcept;

// The CPU's signals (plan, round 2 and amendment 4). A store is announced before its bytes are
// in guest memory and published where the bytes become readable, which is a different event
// for each class of writer, each with a point that already serialises it:
//   Invalidate  before the store. No sequence number: a draw recorded between the notification
//               and the store must not be outranked by bytes it could not see.
//   Publish     the bytes are in guest memory: mints.
//     host store, not collected   when the page lock that the store ran under is released
//                 (StoreSection, Core::Memory's MarkAndStore): exact and certain, one per
//                 device alias, and only when the store happened (a failed exclusive store, a
//                 refused reservation and a mark without a store publish nothing). The lock
//                 is the one transfers and landings take, so bytes and version change
//                 together for them.
//     host store, collected       at the gather (OnCachedWrite) and with the FlushCaching
//                 batch.
//     native store                unseen: a write epoch is open on a page from the moment its
//                 cached count reaches 0 (EdgeOpen, the one place pages become writable to
//                 the guest) until it is protected again and the revocation is in effect
//                 (Reprotect; with batched invalidation at the scope's end, CloseDeferred).
//                 The close mints once for the pages, extent unproven, when the page left
//                 protection for a guest write (a hand-over funnel was running:
//                 t_edge_reason). Without one (an eviction, a join, a remap, a dropped
//                 shader) the epoch is suspect: it closes without a mint, counted
//                 (coh_edge_suspect), and the audit lists who opened it.
//     block write, GPU thread     after its copies (EndBlockWrite); the invalidation before
//                 each only announces.
//   Unprotect   a CPU read fault: no sequence number (its pages reach the edge through the
//               caches like any hand-over).
// For Stage 2: an open epoch is the pending state. Guest memory under one is readable for a
// repair only through its close, and the view repaired takes the sequence number Reprotect
// returns (after the close's mints, before the read): a store the reader missed is published
// later and so always ranks above it.
// Not covered, by design of the legacy paths (counted or listed, never minted):
//   - a host write through the plain path into an unprotected page that is in flight when the
//     page's epoch closes (no handshake there);
//   - unsafe and raw-pointer writers (Memory::WriteBlockUnsafe, scoped spans, kernel and
//     service copies);
//   - a collected store's ninth and later device aliases, collected before the store;
//   - a page made writable to the guest while its count is above 0: the deferred unprotect of
//     a store fault (until its queued invalidation is applied) and the fault handler's forced
//     unprotect (coh_hv_writable_tracked).

/// Before a CPU store that is collected and gathered later (RasterizerVulkan::OnCPUWrite), and
/// at the store trap funnels.
[[gnu::noinline]] void Invalidate(u64 device_addr, u64 size) noexcept;
/// RasterizerVulkan::OnCPUWrite: the census's store note and Invalidate in one call (the
/// store path pays one call with everything off).
[[gnu::noinline]] void OnCpuWrite(u64 device_addr, u64 size) noexcept;
/// RasterizerVulkan::OnCPUWrite, the store is not collected: noted for the StoreSection this
/// thread opens next (at most 8, one per device alias; past that coh_store_overflow).
[[gnu::noinline]] void StoreMarked(u64 device_addr, u64 size) noexcept;

/// Core::Memory's RasterizerHostWrite: the reservation's answer for the store its section
/// runs (2: refused, nothing is stored and the write is tried again). StoreSectionEnd takes it.
inline constinit thread_local int t_host_access = 0;
/// EDEN_NX2_EXACT_STORES=off|on|verify (plan Stage 2A; default on since gate 6;
/// independent of EDEN_NX2_COH). A guest CPU store collected for a later gather (the caches
/// hold GPU-written bytes on its page) used to be known only by its 64-byte chunk: the gather
/// inlined the whole chunk from guest memory over the buffer copy, and GPU bytes in the chunk
/// the CPU did not store were lost. With it on, the store's exact bytes are kept in a table
/// (chunk -> byte mask) from its section's end to its gather, which inlines only those bytes.
/// verify: on, plus byte checks of every merge and counters.
enum class ExactMode : u8 { Off, On, Verify };
/// EDEN_NX2_COH_MARKED (read once; default on, "0" or "off": as before 2C-c step 2): a host
/// store that is not collected (the caches marked its pages) is noted for its section and
/// published at the section's end, under the page lock, in every fabric mode. Without it only
/// the fabric's shadow modes publish marked stores; with the fabric off a marked store then has
/// its announce's cut alone, which comes before the store.
inline const bool marked_publish = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_MARKED");
    return value == nullptr ||
           (std::string_view{value} != "0" && std::string_view{value} != "off");
}();
/// EDEN_NX2_COH_R1_EXCL (read once; default on, "0" or "off": as before 2C-c step 2): the
/// exclusion of takes and installations (point 2). A take of a recorded constant runs under
/// the store locks of its candidates' pages (BufferCache::R1TakeLocked), and a clear that may
/// be recorded reserves its bytes before it is accepted (R1Reserve), so the record leaves out
/// what a CPU store published since.
inline const bool r1_excl = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_R1_EXCL");
    return value == nullptr ||
           (std::string_view{value} != "0" && std::string_view{value} != "off");
}();
/// StoreMarked's one test, in the form its profile has (a byte compared with 0, as the fabric
/// mode was): 0 when a marked store is not noted
inline const u8 marked_noted = mode != Mode::Off || marked_publish ? 1 : 0;

inline const ExactMode exact_mode = [] {
    const char* const value = std::getenv("EDEN_NX2_EXACT_STORES");
    if (value == nullptr) {
        return ExactMode::On;
    }
    const std::string_view text{value};
    return text == "off" || text == "0" ? ExactMode::Off
           : text == "verify"           ? ExactMode::Verify
                                        : ExactMode::On;
}();
/// EDEN_NX2_COH_R1=on|off (plan Stage 2B R1, design-R1.md; default on, off or 0 turns it off;
/// independent of EDEN_NX2_COH). A clear of a render target to a constant reaches the image only;
/// a buffer copy over the same guest bytes keeps older bytes. With it on, an accepted full clear
/// of a gap-free image whose value is a byte pattern of period <= 4 is recorded once the clear's
/// own image update is made (R1Record, RasterizerVulkan::ConstantClear), and filled into the
/// buffer copy by its first GPU consumer (R1Take, BufferCache::R1Repair). GPU-side only
/// (design-R1.md section 13): GPU buffer writes cut exactly (R1Cut), accepted image writes drop
/// (R1ImageModified), a CPU write cuts its whole pages (R1CpuTouch), an unmap cuts.
inline const bool r1_on = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_R1");
    return value == nullptr || (std::string_view{value} != "off" && std::string_view{value} != "0");
}();
/// EDEN_NX2_COH_XFER (plan Stage 2C; off by default). Step 1 has no trigger: on, the transfer
/// passes are built and their byte self-tests run at the first channel (the span legs, the
/// buffer-to-buffer block-linear pass, the image transfers); unset, "0" or "off", nothing of
/// 2C runs or is built.
inline const bool xfer_on = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_XFER");
    return value != nullptr && std::string_view{value} != "off" && std::string_view{value} != "0";
}();
/// Records held (the hooks' one-load answer when there are none).
inline std::atomic<u32> r1_live{0};
/// A constant over [begin, end) of the buffer copy, `pattern` the u32 a fill repeats.
struct R1Piece {
    u64 begin;
    u64 end;
    u32 pattern;
};
/// Records the constant of an accepted clear over [begin, end) (after the clear's own image
/// update); it replaces older records there.
/// `image_begin`, `image_end`: the cleared image's own bounds (the record is trimmed to whole
/// pages), the extent the reach rule tests a guessed base against; none given: the record's.
[[gnu::noinline]] void R1Record(u64 begin, u64 end, u32 pattern, u64 image_begin = 0,
                                u64 image_end = 0, u64 stamp = 0) noexcept;
/// 2C-c point 2, the installing interval: before a clear that may be recorded is accepted
/// (before its sequence number), its image's bytes are reserved. From then on every CPU
/// publication over them (an announce, a store's section end, a flushed batch, an unmap) takes
/// its pages out of the reservation, as it would cut a record. R1Record then installs only
/// what is left: a store published after the clear was accepted is newer than the clear and
/// keeps its bytes (coh_r1_stores_over). R1ReserveEnd ends the interval (after R1Record, or
/// when the clear is not recorded). One at a time (the thread that records clears).
[[gnu::noinline]] void R1Reserve(u64 begin, u64 end) noexcept;
[[gnu::noinline]] void R1ReserveEnd() noexcept;
/// A GPU write (`gpu`) or an unmap newer than the constant over [device_addr, device_addr + size):
/// its bytes leave the records (coh_r1_gpu_cut / coh_r1_unmap_cut). `guessed` (a write bind of a
/// guessed size, plan reach classes): only a record that holds `device_addr` loses bytes, from
/// there; a bound-only overlap stays.
/// Returns the record bytes cut.
[[gnu::noinline]] u64 R1Cut(u64 device_addr, u64 size, bool gpu, bool guessed = false) noexcept;
/// R1's part of the reach of a write bind of a guessed size (plan reach classes): the end of
/// the recorded image that holds `device_addr` (the furthest, clipped to the bind), or
/// `device_addr` when none does. Record bytes of the bind past it stay (coh_r1_suspect).
[[gnu::noinline]] u64 R1GuessedLimit(u64 device_addr, u64 size) noexcept;
/// The texture cache's part: the end of the image that holds an address in one piece, 0 when
/// none does. Set once by the rasterizer. It answers only on a thread that holds the texture
/// cache's lock (the binds of a draw or dispatch being set up hold both cache locks); asked
/// without it, it answers 0 and the reach goes by the records alone
/// (coh_reach_records_only).
struct ImageEndQuery {
    u64 (*fn)(void* self, u64 device_addr) noexcept = nullptr;
    void* self = nullptr;
    /// Whether this thread holds the texture cache's lock (the query answers only then)
    bool (*held)(void* self) noexcept = nullptr;
};
inline constinit ImageEndQuery image_end_query{};
/// The one reach of a write bind of a guessed size, decided once per bind, before its first
/// repair, and used for its inherit, its cut and its mint in every mode: the furthest of R1's
/// part and the texture cache's part, clipped to the bind; `device_addr` when neither has an
/// image that holds the base (suspect).
[[gnu::noinline]] u64 GuessedLimit(u64 device_addr, u64 size) noexcept;
/// The same reach for a read of a guessed size (the one rule, its read form): to the end of
/// the furthest image that holds `device_addr` (a recorded one, or one the texture cache has
/// there), clipped to the descriptor (`size`); `device_addr` when no image holds the base.
/// It counts nothing: the write form above also counts the record bytes of the bind past its
/// reach as suspect. Used by the ownership directory for the reads it is fed
/// (EDEN_NX2_COH_DIR), so the shadow judges a guessed read by the rule production writes by.
/// `source` (optional): bit 0: the texture cache's image gave a reach, bit 1: a recorded image
/// did, bit 2: the texture cache could not be asked (its lock is not held by this thread).
[[gnu::noinline]] u64 GuessedReadLimit(u64 device_addr, u64 size,
                                       u8* source = nullptr) noexcept;
/// The cuts the CPU-side funnel `funnel` made so far (the boot self-tests).
[[nodiscard]] u64 R1FunnelCuts(u8 funnel) noexcept;
/// An accepted image write (TextureCache::CohImageWrite: draws, clears, dispatches, DMA and
/// copies into an image) over [device_addr, device_addr + size): records it meets go whole.
[[gnu::noinline]] void R1ImageModified(u64 device_addr, u64 size) noexcept;
/// A CPU write (or a CPU read the page goes to the CPU for) touching [device_addr, device_addr +
/// size): every record byte on the pages it touches leaves the records (page-granular,
/// conservative: R1 is GPU-side only, design-R1.md section 13), and the pages go on the pending
/// list (no repair owed). Such a page then behaves exactly as without R1.
/// `funnel`: who cut (the cuts and their bytes are tallied by funnel: R1LogCuts).
enum R1Funnel : u8 {
    R1FunnelOther,
    R1FunnelAnnounce,      ///< Coh::Invalidate: before a store, store traps, bulk invalidations
    R1FunnelPublish,       ///< a store's bytes are in guest memory (EmitRange KindCpu)
    R1FunnelSectionEnd,    ///< a collected store, at its section's end
    R1FunnelBatch,         ///< the flushed batch (EmitStores)
    R1FunnelWriteMemory,   ///< BufferCache::WriteMemory, the hand-over funnel
    R1FunnelGc,            ///< a buffer deleted (R1CpuCut)
    R1FunnelTransferWrite, ///< an ownership transfer for a CPU write
    R1FunnelTransferRead,  ///< ... for a CPU read
    R1FunnelCount,
};
/// Set by an ownership transfer around its work (RasterizerVulkan::TryTransferGpuOwnership, with
/// the counters on): the cuts made meanwhile on this thread are tallied as the transfer's,
/// whatever funnel makes them.
inline constinit thread_local u8 t_r1_funnel = R1FunnelOther;
/// ... for a scope, when `active` (the caller passes Nx2Perf::enabled).
struct R1FunnelScope {
    R1FunnelScope(bool active_, u8 funnel) noexcept : active{active_} {
        if (active) {
            t_r1_funnel = funnel;
        }
    }
    ~R1FunnelScope() {
        if (active) {
            t_r1_funnel = R1FunnelOther;
        }
    }
    R1FunnelScope(const R1FunnelScope&) = delete;
    R1FunnelScope& operator=(const R1FunnelScope&) = delete;
    bool active;
};
[[gnu::noinline]] void R1CpuTouch(u64 device_addr, u64 size, u8 funnel = R1FunnelOther) noexcept;
/// ... a batch (the flushed stores of EmitStores), under one lock.
[[gnu::noinline]] void R1CpuTouchBatch(std::span<const std::pair<u64, std::size_t>> ranges,
                                       u8 funnel = R1FunnelOther) noexcept;
/// A CPU read fault's unprotect over [device_addr, device_addr + size) (after its flush): counted
/// when a record still holds bytes there (the read sees guest memory without them).
[[gnu::noinline]] void R1NoteUnprotect(u64 device_addr, u64 size) noexcept;
/// TextureCache::WriteBackImage, before an image's bytes go into guest memory over
/// [device_addr, device_addr + size): counted when a record holds bytes there (the cleared
/// image's own write-back is how the constant reaches guest memory today).
[[gnu::noinline]] void R1NoteWriteBack(u64 device_addr, u64 size) noexcept;
/// One log line: the CPU-side cuts by funnel (cuts / bytes / record bytes the write itself did
/// not cover; the first 32 cuts are logged one by one), the read-fault unprotects and the
/// image write-backs over a record, and the marked (not collected) host stores whose section
/// ended with a record still live over their bytes (plan amendment 5: no cut there with
/// EDEN_NX2_COH off; the sequence "marked store, re-arm, store" observed).
void R1LogCuts() noexcept;
/// A consumer that reads guest memory directly (uniform streams, U8 widening, DMA sources,
/// downloads) over a record: counted (coh_r1_bypass_reads), not repaired (today's bytes).
[[gnu::noinline]] void R1NoteBypass(u64 device_addr, u64 size) noexcept;
/// Page runs that owe no repair any more (a final cut, drop or CPU touch): [begin, end), whole
/// pages. Taken under the buffer cache's lock (BufferCache::R1ApplyPending clears their coherence
/// word, one call per run).
struct R1PendingRun {
    u64 begin;
    u64 end;
    bool cpu; ///< given up by a CPU write: CPU-modified again (R1Arm tracked it), as without R1
};
inline std::atomic<bool> r1_pending{false};
/// Takes the pending runs. Pages a record holds again (a repeat clear, recorded after they were
/// queued) are left out (the runs split around them): they still owe their repair.
[[gnu::noinline]] void R1TakePending(std::vector<R1PendingRun>& out) noexcept;
/// Puts back pending runs R1ApplyPending could not apply (an allocation failure).
[[gnu::noinline]] void R1Requeue(std::span<const R1PendingRun> runs) noexcept;
/// Bumped by every real change of the record list (under its lock; a call that changed nothing
/// leaves it): a snapshot of the records'
/// extents taken at one value holds every record that exists while it stays the same.
inline std::atomic<u64> r1_epoch{0};
/// The live records' byte extents and the epoch they belong to (one lock): at most `max`; more
/// records come back as their hull (one extent). Records are only made under the buffer cache's
/// lock, so the caller's snapshot, kept while the epoch stays, is a superset of the records.
[[gnu::noinline]] u32 R1Extents(std::pair<u64, u64>* out, u32 max, u64& epoch) noexcept;
/// Buffer caches alive: the extents snapshot (BufferCache::R1MayHold) assumes one, the only one
/// that makes records.
inline std::atomic<u32> r1_buffer_caches{0};
/// The boot self-test of the record list (R1 on): repeat clear before a sync, cut, reach rule,
/// drop; on synthetic addresses, before any record exists. Failures: coh_selftest_fail.
[[gnu::noinline]] void R1ListSelfTest() noexcept;
/// The first consumer: the records' bytes in [device_addr, device_addr + size) leave the records
/// into `out` (at most `max` pieces; the rest stays: call again while it returns `max`).
/// `guessed`: the consumer's size is a guess (plan reach classes): only fragments of the image
/// whose original extent holds `device_addr` repair (from there); the others the guess only
/// overlaps stay (counted coh_r1_suspect).
inline constexpr u32 RetryTake = ~u32{0};
[[gnu::noinline]] u32 R1Take(u64 device_addr, u64 size, bool guessed, R1Piece* out,
                             u32 max, std::span<const R1Piece> locked = {}) noexcept;
/// R1Take's pieces without taking them (no reach is fixed, nothing is counted): the candidates
/// whose pages' store locks the caller takes before the take itself (2C-c point 2,
/// BufferCache::R1TakeLocked). Under the record lock the take validates the fresh pieces
/// against those candidates, returning RetryTake without consuming any if a cut exposed more.
[[gnu::noinline]] u32 R1Peek(u64 device_addr, u64 size, bool guessed, R1Piece* out,
                             u32 max) noexcept;
/// Whether a record holds a byte of [device_addr, device_addr + size).
[[gnu::noinline]] bool R1Overlaps(u64 device_addr, u64 size) noexcept;
/// The storage binding sites (plan reach classes): the binding being synced and whether its
/// size is a guess (SizeSource Guess8M/Guess64M). A repair over another range is exact.
/// `limit` (with `limit_valid`): the end of a guessed binding's reach as a writer
/// (GuessedLimit's rule), taken by R1Take before it removes the first piece: that repair can
/// consume the very record whose image holds the base, after which the reach could not be
/// found again (BufferCache::CohBindWritten uses it for the inherit, the cut and the mint).
/// `op_gen`: the operation it was fixed in (g_op.gen). It serves a buffer-copy bind at that
/// address in that operation, once; a binding that takes another route (a multi-range one, a
/// direct window) does not assign this struct, so nothing else may be taken from it.
struct R1Reach {
    u64 device_addr;
    u64 size;
    bool guessed;
    bool limit_valid;
    u32 op_gen;
    u64 limit;
};
/// The boot self-tests of R1 and of the transaction move their frame counters (records, cuts,
/// reservations, dropped binds ...): this puts those counters back when it goes, so the tests
/// stay out of a run's numbers. They run before any guest operation, on the thread that
/// counts them.
class SelfTestCounters {
public:
    SelfTestCounters() noexcept;
    ~SelfTestCounters();
    SelfTestCounters(const SelfTestCounters&) = delete;
    SelfTestCounters& operator=(const SelfTestCounters&) = delete;

private:
    std::array<u64, 48> saved{};
};
inline constinit thread_local R1Reach t_sync_reach{};

/// Core::Memory's MarkAndStore, plain stores before its StoreSection: the core whose collector
/// takes its collects, the device addresses its store is collected at (after the store, one per
/// alias) and the store's size. StoreSectionEnd takes them.
struct CollectNote {
    const u64* addrs = nullptr;
    u64 count = 0;
    u64 size = 0;
    u64 core = 0;
};
inline constinit thread_local CollectNote t_collect{};
/// Set before a section that stores nothing but marks bytes guest memory already holds
/// (Core::Memory's MarkAgainIfTracked after a store, the dc cvac / civac cache operations): its
/// collects are those bytes (a fragment), unlike a store that failed (nothing changed: a marker
/// that inlines nothing).
inline constinit thread_local bool t_collect_repair = false;
/// The gather's range was inlined exactly (BufferCache::CachedWriteExact); else the caches
/// applied it otherwise and OnCachedWrite consumes its entries (CachedWriteConsumeRest).
inline constinit thread_local bool t_gather_inlined = false;
/// The exact-store table's entries (a count; the gather's shortcut reads it under the page's
/// store lock, which orders it after every insert of that page).
inline std::atomic<u64> exact_entries{0};
/// A store's bytes could not be recorded (the table had no room):
/// from then on, for the rest of the process, every chunk counts as unknown, inlined, landed and
/// transferred whole as before (coh_exact_full / coh_exact_overflow, gate counters). Never
/// cleared: an empty table does not mean that no collected store went unrecorded (one not
/// gathered yet would pass for exact under a later store's entry).
inline std::atomic<bool> exact_degraded{false};
/// The table: 64-byte chunk -> byte mask of the stores collected there and no gather took yet
/// (0: nothing pending: only failed stores, or taken already).
/// The gather (under the page's store lock): takes the entries for the chunks
/// of [device_addr, device_addr + size) (at most 64 chunks): `masks[i]` the bytes to inline for
/// chunk i, bit i of the result set where an entry was found. A chunk with no entry has no
/// fragment (inlined whole); one with an entry and nothing pending is inlined not at all.
/// Taken bytes leave the entry with nothing pending (the gather's callbacks for the other
/// collectors of the chunk find it); such entries go when the table needs room.
[[gnu::noinline]] u64 ExactTake(u64 device_addr, u64 size, u64* masks, u64* stored = nullptr) noexcept;
/// The bytes a landing writes in one collected chunk: of the download's bytes there (`range`),
/// all but the pending fragment's; none in a chunk with no entry (unknown: the CPU's bytes stay
/// whole). Bytes a gather applied are no longer in any outstanding download (its inline's
/// ClearDownload), so a stale download never lands over them.
[[nodiscard]] constexpr u64 LandBytes(bool present, u64 pending, u64 range) noexcept {
    return present ? range & ~pending : 0;
}
/// The landing and the ownership transfer (under the page's store lock): the pending bytes of
/// the 64 chunks of the 4 KiB page `page`, left in the table, and the chunks with an entry (bit
/// i). An entry with nothing pending: every store there was applied (or failed): no CPU bytes
/// owed. No entry: unknown (the whole chunk keeps the CPU's bytes, as before).
/// Only the chunks in `which` are looked at (the others: no entry, nothing pending).
[[gnu::noinline]] u64 ExactPeekPage(u64 page, u64* masks, u64 which = ~u64{0}) noexcept;
/// As ExactPeekPage but exclude repairs: a cache re-mark never overrules a landing.
[[gnu::noinline]] u64 ExactStoredPage(u64 page, u64* masks, u64 which) noexcept;
/// Calls `f(first, count)` for each run of set bits of `mask` (bytes of a chunk).
template <typename F>
void ForEachByteRun(u64 mask, F&& f) {
    while (mask != 0) {
        const u32 first = static_cast<u32>(std::countr_zero(mask));
        const u32 count = static_cast<u32>(std::countr_one(mask >> first));
        f(first, count);
        if (first + count >= 64) {
            break;
        }
        mask &= ~(((u64{1} << count) - 1) << first);
    }
}
/// Counts what a gather did with chunks it found no fragment for, the bytes the exact path left
/// to the GPU (an upper bound: bytes the chunk path overwrote), with verify the GPU bytes it kept
/// that differed from guest memory (the chunk path's real loss), and failed checks.
[[gnu::noinline]] void ExactCount(u64 fallback_chunks, u64 spared_bytes, u64 saved_bytes,
                                  u64 check_fails) noexcept;
/// The boot self-test of the exact-store tables and merge (cases 1-5 of the plan).
[[gnu::noinline]] void ExactSelfTest() noexcept;

/// The end of a StoreSection: publishes what StoreMarked noted on this thread since the last
/// one, when `stored`, and unlocks the page lock.
[[gnu::noinline]] void StoreSectionEnd(std::mutex& mutex, bool stored) noexcept;
/// The number of this thread's last CPU publication (EmitRange with KindCpu, EmitStores): a
/// store section's one number for all its aliases, else the publication's own. 0: the gather's
/// publication of a collector's rounded chunk, which has none (2C-c point 1).
[[gnu::noinline]] u64 CpuSeq() noexcept;
/// The page lock of a host store into rasterizer-cached memory (Core::Memory's MarkAndStore,
/// in place of its scoped lock). Inline and without state in memory, so the function keeps
/// its shape (PGO): the lock call is the same, the unlock call becomes StoreSectionEnd.
class StoreSection {
public:
    [[gnu::always_inline]] explicit StoreSection(std::mutex& mutex_) : mutex{mutex_} {
        mutex.lock();
    }
    [[gnu::always_inline]] ~StoreSection() {
        StoreSectionEnd(mutex, stored);
    }
    StoreSection(const StoreSection&) = delete;
    StoreSection& operator=(const StoreSection&) = delete;

    /// The store ran and changed guest memory (a store that can fail reports its outcome
    /// here).
    bool stored = true;

private:
    std::mutex& mutex;
};

/// Hand-over funnels running on this thread (BufferCache::WriteMemory, TextureCache::
/// WriteMemory, ShaderCache::InvalidatePagesInRegion: the caches give pages up for a guest
/// write). Plain stores at their entry and exit. A page whose count reaches 0 meanwhile opens a guest-driven epoch.
inline constinit thread_local u32 t_edge_reason = 0;
/// DeviceMemoryManager::UpdatePagesCachedCountNoLock: the cached count of device page
/// `device_page` reached 0, before the page loses its protection.
[[gnu::noinline]] void EdgeOpen(u64 device_page) noexcept;
/// DeviceMemoryManager::UpdatePagesCachedCount / UpdatePagesCachedBatch, after the pages are
/// tracked again (a positive delta) and protected: the open epochs under the range close (a
/// guest-driven one mints, one mint a run of pages). After the protection, so a store that
/// races it traps. While this thread owes the revocation (KickDeferScope) the close is
/// queued for CloseDeferred. Returns the sequence number a view repaired from these pages
/// takes (0: the close is queued).
[[gnu::noinline]] u64 Reprotect(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void ReprotectRanges(
    std::span<const std::pair<u64, std::size_t>> ranges) noexcept;
/// Hv::Vm's scope-end hook (g_kick_owed), after the revocation this thread owed is in effect:
/// the closes Reprotect queued meanwhile. A page that left protection again since stays open.
[[gnu::noinline]] void CloseDeferred() noexcept;
/// The hypervisor made a page writable to the guest while caches still count it: the
/// deferred unprotect of a store fault, or (`forced`) the fault handler's last resort. Counted
/// (coh_hv_writable_tracked); no epoch opens before the page reaches the edge.
[[gnu::noinline]] void NoteWritableTracked(bool forced) noexcept;
/// Tegra::MemoryManager::WriteBlockImpl, around its copies: the invalidation that precedes each
/// copy on this thread only announces (EmitInvalidate), and EndBlockWrite mints for them,
/// after the copies. A front packet applies cache effects only: publication stays with the
/// copy. Each half keeps the transfer exclusion until it is done, in either completion order.
/// Every fragment's range is kept until the end, however many (touching ones are merged).
[[gnu::noinline]] void BeginBlockWrite() noexcept;
[[gnu::noinline]] void EndBlockWrite() noexcept;
[[gnu::noinline]] void CancelBlockWrite() noexcept;
[[gnu::noinline]] bool QueueBlockPacket(u64 addr, u64 size, u32 which) noexcept;
[[gnu::noinline]] void ApplyingBlockPacket(bool block) noexcept;
[[gnu::noinline]] void AppliedBlockPacket(bool block) noexcept;
[[gnu::noinline]] void NotifyInvalidation(u64 addr, u64 size, u32 which) noexcept;
/// DeviceMemoryManager::Unmap, before its invalidation: the device range is being unmapped on
/// this thread. The invalidation can track and untrack pages on its way (a partial-write
/// image restoring its pages): an epoch that closes under the range meanwhile mints nothing
/// (coh_retire_closes). Retire ends it.
[[gnu::noinline]] void BeginRetire(u64 device_addr, u64 size) noexcept;
/// DeviceMemoryManager::Unmap, after its invalidation: the device range goes. A retire:
/// nothing is minted (the invalidation carries CacheType::Retire and mints nothing either);
/// the write epochs of its pages close, those the invalidation opened among them. Counted
/// (coh_retires).
[[gnu::noinline]] void Retire(u64 device_addr, u64 size) noexcept;
/// Diagnostics (the census's publish check): the write epoch state of the page holding
/// `device_addr` now: bit 0 open for a guest write, bit 1 open without a reason, bit 2 its
/// close waits for a revocation (0: closed).
[[gnu::noinline]] u8 EpochStateAt(u64 device_addr) noexcept;
/// EDEN_NX2_COH_FAULT=<class>[:<n>] (diagnostic; shadow or verify): every n-th signal of the
/// class is dropped (n defaults to 1), so that the checks can be shown to catch it.
///   section         a StoreSection's publish
///   edge            an EdgeOpen
///   close_deferred  the wait for the revocation: the close mints at once
///   draw, draw_possible, clear, clear_partial, dispatch, drawtexture
///                   the image emits of that operation's commit (a draw's and a dispatch's
///                   direct written ranges with them)
///   copy, dma_upload  a copy's or blit's destination image, a DMA upload into an image
///   bind, dma       a written buffer binding's emit; a DMA copy's or clear's range
///   store, inline, report, block
///                   guest memory: a gathered or batched store, an inline write, a query
///                   report, a block write's publish
///   mat             the other way: a materialisation mints (an extra emit)
/// The boot self-test (SelfTest) drops every one of the first three.
enum Fault : u8 {
    FaultNone,
    FaultSection,
    FaultEdge,
    FaultCloseDeferred,
    FaultDraw,
    FaultDrawPossible,
    FaultClear,
    FaultClearPartial,
    FaultDispatch,
    FaultDrawTexture,
    FaultCopy,
    FaultDmaUpload,
    FaultBind,
    FaultDma,
    FaultStore,
    FaultInline,
    FaultReport,
    FaultBlock,
    FaultMat,
    FaultCount,
};
/// The class of the image emits that follow on this thread (the rasterizer's commit
/// functions; CommitOp ends it). Without one an image emit is a copy's.
void SetEmitClass(u8 fault_class) noexcept;

/// EDEN_NX2_COH_DIR, the production feed (CohDir::Prod*): what the calling thread is inside.
/// Bit 0: the fabric's boot self-test (its events are no guest's). Bit 1: a materialisation
/// (its writes mint nothing). Bit 2: a marked host store's publication at its section's end;
/// bit 3: a block write's publication at its end: both happen only with the fabric on today.
[[nodiscard]] u8 ProdState() noexcept;
/// A write epoch is open over the 4 KiB device page (the page is unprotected: guest stores to
/// it are not heard). Only with the fabric on.
[[nodiscard]] bool PageEpochOpen(u64 device_page) noexcept;
/// RasterizerVulkan's constructor, with EDEN_NX2_COH_CENSUS or a fault class set: the publish
/// rules above on pages no mapping uses (the last of the device address space).
///   host    a store announced and held before its page lock, a reader that closes and reads
///           under that lock meanwhile: the reader's sequence number is below the store's
///           publish, and there is exactly one publish
///   native  a guest-driven epoch whose re-protect comes while this thread owes the
///           revocation: nothing is minted before CloseDeferred, exactly one mint there; a
///           page that left protection again meanwhile stays open; a suspect epoch closes
///           without a mint
/// Logged, and written to the census ("selftest"); failed checks count as
/// coh_selftest_fail.
void SelfTest() noexcept;
/// The audit at the end (the census's file): the suspect opens by caller ("edge") and the
/// publish counters ("audit").
void WriteAudit() noexcept;
/// QueryCacheBase::CounterReport: a query report into guest memory (4 bytes, or 16 with its
/// timestamp), minted when it is recorded; its value landing later is a materialisation. Also
/// the oracle's note of it (EDEN_NX2_COH_CENSUS, whatever the fabric's mode).
/// `mirror`: the emulator's copy of a semaphore release into the queue region's first page
/// (QueryPropertiesFlags::Nx2Mirror). Where that word has direct releases of its own the copy
/// goes to a table and never reaches guest memory (Nx2MirrorShadow::Diverts): nothing is
/// minted or noted. Else it changes guest memory like any report. The route is the direct
/// window when the word lies on direct pages (the value is written there on the GPU
/// timeline), else guest memory.
[[gnu::noinline]] void EmitReport(u64 device_addr, bool has_timestamp, bool mirror) noexcept;
/// RasterizerVulkan::OnCacheInvalidation: a CPU store trap (Invalidate), or with t_read_fault
/// (which it clears) a read fault's unprotect.
[[gnu::noinline]] u64 EmitTrap(u64 device_addr, u64 size) noexcept;
/// RasterizerVulkan::InvalidateRegion: a CPU-side write of guest memory when the buffer cache
/// is told (`which` has CacheType::BufferCache), else a mirror of bytes a GPU copy already
/// holds (the DMA copy's and clear's guest memory copies), which mints nothing. The caller's
/// copy is in guest memory already (DeviceMemoryManager::WriteBlock, a scoped HLE write), or
/// inside BeginBlockWrite .. EndBlockWrite this is the announcement of a block write whose
/// copy follows (EndBlockWrite mints).
[[gnu::noinline]] u64 EmitInvalidate(u64 device_addr, u64 size, u32 which) noexcept;
/// The reach policy, in shadow: a written storage binding over GPU-modified images (the direct
/// conflict question, which today answers yes for any overlap). `certain`: the binding's base
/// lies in such an image, so its writes reach image-owned bytes (a link: counted as coh_links).
/// Otherwise only its guessed bound reaches `suspect_bytes` of images (coh_suspect_bytes): no
/// transfer is owed for those. Counted once per binding range and draw or dispatch (the
/// question is asked again when the binding settles and from memos); the first of each kind
/// per range is logged.
[[gnu::noinline]] void NoteConflictReach(u64 device_addr, u64 size, bool certain,
                                         u64 suspect_bytes) noexcept;
/// A guest operation begins (a draw, a dispatch, a clear), in every mode: the window opens,
/// and what the operation before left reserved is thrown away (it was dropped). Its emits
/// through a GPU view (buffer copy, direct window, image) share one sequence number (StampOp,
/// coh_ops); guest memory's signals keep their own. NoteConflictReach counts its ranges anew.
[[gnu::noinline]] void BeginOpSlow() noexcept;
inline void BeginOp() noexcept {
    if (mode != Mode::Off || g_op.reserved) [[unlikely]] return BeginOpSlow();
    g_op.open = true;
    ++g_op.gen;
    g_op.seq = 0;
}
/// The operation's commit hook is through (its reservations are resolved, its image emits
/// out): the window closes. Emits from here on take their own sequence numbers until the next
/// BeginOp.
[[gnu::noinline]] void CommitOpSlow() noexcept;
inline void CommitOp() noexcept {
    if (mode != Mode::Off || g_op.reserved) [[unlikely]] return CommitOpSlow();
    if (g_op.seq) g_op.last = g_op.seq;
    g_op.open = false;
    g_op.seq = 0;
}
/// A write of its own starts (a copy, a blit, a DMA): whatever operation an early return left
/// open is given up, its reservations with it. No sequence number.
[[gnu::noinline]] void DiscardOp() noexcept;
/// The guest writes of a FlushCaching batch, every one (RasterizerVulkan::
/// DropNoOpInvalidations gets them before it drops those no cache holds anything under: that
/// coherence interest is independent of the legacy drop). One tick per batch.
struct BatchEmission {
    u64 seq;
    // Borrowed only for this synchronous classifier on the emitting thread. The
    // TLS slot is already resolved at the mint; omitted batches need just a store.
    const void** mark;
    void Dropped() const noexcept { *mark = nullptr; }
};
[[gnu::noinline]] BatchEmission EmitStores(
    std::span<const std::pair<u64, std::size_t>> ranges) noexcept;
/// The batch's survivors (RasterizerVulkan::InnerInvalidation): emitted here only when the
/// batch did not pass DropNoOpInvalidations on this thread (the flush diagnostics).
[[gnu::noinline]] void EmitStoresKept(
    std::span<const std::pair<u64, std::size_t>> ranges) noexcept;

} // namespace VideoCommon::Coh
