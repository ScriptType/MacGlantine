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
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh_book_feed.h"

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
//                  write epoch); the stores of the command stream, each page under its
//                  stripe (MemoryManager::WriteBlock); InvalidateRegion when it tells of a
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
namespace VideoCommon {
struct ImagePages;
}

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
/// It starts at 1: the first write is number 2 (ImageStamp keeps the packed values below for itself).
alignas(128) inline std::atomic<u64> seq{1};

/// Last accepted image write (number and may bit), or a whole load from memory.
/// Used by image diagnostics; the book decides ownership.
class ImageStamp {
public:
    constexpr ImageStamp() noexcept = default;
    /// An accepted write, number and class bit packed as emits carry them (seq * 2 + may).
    [[nodiscard]] static constexpr ImageStamp OfWrite(u64 packed) noexcept {
        return packed >= FirstWrite ? ImageStamp{packed} : ImageStamp{};
    }
    [[nodiscard]] static constexpr ImageStamp InMemory() noexcept {
        return ImageStamp{1};
    }
    [[nodiscard]] constexpr bool IsInMemory() const noexcept {
        return *this == InMemory() || (value & Memory) != 0;
    }
    /// An accepted write, not just a load.
    [[nodiscard]] constexpr bool HasNumber() const noexcept {
        return value >= FirstWrite && (value & Memory) == 0;
    }
    [[nodiscard]] constexpr u64 Number() const noexcept {
        return value >= FirstWrite ? (value & ~Memory) >> 1 : 0;
    }
    [[nodiscard]] constexpr bool May() const noexcept {
        return HasNumber() && (value & 1) != 0;
    }
    [[nodiscard]] constexpr u64 Packed() const noexcept {
        return value;
    }
    constexpr bool operator==(const ImageStamp&) const noexcept = default;

private:
    static constexpr u64 FirstWrite = 4; ///< Packed: number 2 (seq)
    static constexpr u64 Memory = u64{1} << 62; ///< Of a byte in a record, never of an image's own word
    explicit constexpr ImageStamp(u64 packed) noexcept : value{packed} {}
    u64 value{};
};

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
/// the image's stamp of this write (ImageBase::coh_stamp).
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
// (StampOp) and resolves the reservations (CommitReservation); CommitOp closes. A dropped
// operation is never committed: the next BeginOp (or DiscardOp) discards its reservations.

/// A bind reserved in the open operation. `limit` is the end of its reach. A guessed
/// binding counts with its whole range. Materialisations never mint.
struct Reservation {
    u64 addr;
    u64 size;
    u64 limit;
    u8 view;
    bool guessed;
    bool mint;
    CohBook::Feed::Bound book{};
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
/// for writing, transform feedback, a direct window; also a
/// copy's or a DMA's destination marked written). `view`: ViewBuffer or ViewDirect.
/// `in_op`: a bind of the draw or dispatch being set up: reserved (at most 64).
/// Beyond the limit BindOverflow reports it and no number is minted. Other writes are
/// accepted at the call site.
[[gnu::noinline]] u64 EmitBindReach(u8 view, u64 device_addr, u64 size, u64 limit, bool guessed,
                                    bool in_op) noexcept;
/// The open operation's reservations, taken (none are left reserved). What an operation still
/// holds when the next begins was never committed (coh_dropped_binds).
[[nodiscard, gnu::noinline]] std::span<const Reservation> TakeReservations() noexcept;
/// ... looked at, they stay reserved.
[[nodiscard]] std::span<const Reservation> Reserved() noexcept;
/// Resolves one at the commit hook. `mint` says the operation was accepted as one that may write.
[[gnu::noinline]] void CommitReservation(const Reservation& reservation, bool mint, bool defer = true) noexcept;
/// The open operation is accepted: its one sequence number (taken once; the emits of the
/// operation share it, and its image writes take it as their stamp).
inline u64 StampOp() noexcept {
    OpState& op = g_op;
    if (op.seq == 0) {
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
//     host store, collected       at the gather (OnCachedWrite).
//     native store                unseen: a write epoch is open on a page from the moment its
//                 cached count reaches 0 (EdgeOpen, the one place pages become writable to
//                 the guest) until it is protected again and the revocation is in effect
//                 (Reprotect).
//                 The close mints once for the pages, extent unproven, when the page left
//                 protection for a guest write (a hand-over funnel was running:
//                 t_edge_reason). Without one (an eviction, a join, a remap, a dropped
//                 shader) the epoch is suspect: it closes without a mint, counted
//                 (coh_edge_suspect), and the audit lists who opened it.
//     block write, command stream   after its bytes: StoreScope takes one number (StoreNumber)
//                 and tells with it.
//   Unprotect   a CPU read fault: no sequence number (its pages reach the edge through the
//               caches like any hand-over).
// For Stage 2: an open epoch is the pending state. Guest memory under one is readable for a
// repair only through its close, and the view repaired takes the sequence number Reprotect
// returns (after the close's mints, before the read): a store the reader missed is published
// later and so always ranks above it.
// Not covered, by design of the legacy paths (counted or listed, never minted):
//   - a host write through the plain path into an unprotected page that is in flight when the
//     page's epoch closes (no handshake there);
//   - raw-pointer writers (scoped spans, kernel and service copies);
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
/// EDEN_NX2_COH_XFER (off by default): at the first channel the layout code the checks of the
/// mover rest on (SwizzleImageToSpan) and the 3D BCn unswizzle pass are tested.
inline const bool xfer_on = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_XFER");
    return value != nullptr && std::string_view{value} != "off" && std::string_view{value} != "0";
}();
/// The texture cache's part: the end of the image that holds an address in one piece, 0 when
/// none does. Set once by the rasterizer. It answers only on a thread that holds the texture
/// cache's lock (the binds of a draw or dispatch being set up hold both cache locks); asked
/// without it, it answers 0.
struct ImageEndQuery {
    u64 (*fn)(void* self, u64 device_addr) noexcept = nullptr;
    void* self = nullptr;
    /// Whether this thread holds the texture cache's lock (the query answers only then)
    bool (*held)(void* self) noexcept = nullptr;
};
inline constinit ImageEndQuery image_end_query{};
/// A guessed read reaches the end of the image holding its base, clipped to the bind.
/// Optional source: bit 0 means the texture cache gave a reach;
/// bit 2 means the cache could not be asked (its lock is not held by this thread).
[[gnu::noinline]] u64 GuessedReadLimit(u64 device_addr, u64 size,
                                       u8* source = nullptr) noexcept;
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

/// Before a CPU store, remember the generation so MarkAgainIfTracked can repeat the mark if a cache read in between.
class StoreCut {
public:
    /// `tracked_`: Core::g_pages_tracked_generation
    explicit StoreCut(const std::atomic<u64>& tracked_) noexcept
        : tracked{tracked_}, generation{tracked_.load(std::memory_order_relaxed)} {}
    StoreCut(const StoreCut&) = delete;
    StoreCut& operator=(const StoreCut&) = delete;

    /// After the store: whether a cache took pages as clean since. Pairs with NoteTrackedAgain's
    /// fence: the store is in the cache's read, or the bump is seen here. Acquire: a bump seen
    /// comes with the page types set before it.
    [[nodiscard]] bool TrackedAgain() const noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return tracked.load(std::memory_order_acquire) != generation;
    }

private:
    const std::atomic<u64>& tracked;
    const u64 generation;
};
/// After a successful physical CPU store, still under StoreSection's stripe.
void PublishPhysical(const u8* host, u64 size, bool stored) noexcept;
/// One successful fragment of a recorder store. All fragments share the same number.
void PublishBlock(const u8* host, u64 size, u64 device, u64& number) noexcept;
/// Stores of the recorder that follow each other in one page (StoreShort::OnePage), their bytes and a full fence done: each has its own number, in order.
/// The caller has asked StoreExcluded and BookDoor::Active for all of them. Returns the first number.
u64 PublishRow(const u8* page, u64 device, std::span<const StoreShort::Block> stores) noexcept;
/// The end of a StoreSection: publishes what StoreMarked noted on this thread since the last
/// one, when `stored`, and unlocks the page lock.
[[gnu::noinline]] void StoreSectionEnd(std::mutex& mutex, bool stored,
                                       StoreCut* cut = nullptr) noexcept;
/// The number of this thread's last CPU publication (EmitRange with KindCpu): a
/// store section's one number for all its aliases, else the publication's own. 0: the gather's
/// publication of a collector's rounded chunk, which has none (2C-c point 1).
[[gnu::noinline]] u64 CpuSeq() noexcept;
/// While alive: what this thread publishes for guest memory shares one number, taken here. For the
/// telling of one store over several device ranges, after its bytes are in guest memory.
class StoreNumber {
public:
    StoreNumber() noexcept;
    explicit StoreNumber(u64 published) noexcept; // original number for the census of its aliases
    ~StoreNumber();
    StoreNumber(const StoreNumber&) = delete;
    StoreNumber& operator=(const StoreNumber&) = delete;
};
/// The page lock of a host store into rasterizer-cached memory (Core::Memory's MarkAndStore,
/// in place of its scoped lock). Inline and without state in memory, so the function keeps
/// its shape (PGO): the lock call is the same, the unlock call becomes StoreSectionEnd.
class StoreSection {
public:
    /// `cut_`: null for a section that stores nothing (a second telling, maintenance)
    [[gnu::always_inline]] explicit StoreSection(std::mutex& mutex_, StoreCut* cut_ = nullptr)
        : mutex{mutex_}, cut{cut_} {
        mutex.lock();
    }
    [[gnu::always_inline]] ~StoreSection() {
        StoreSectionEnd(mutex, stored, cut);
    }
    StoreSection(const StoreSection&) = delete;
    StoreSection& operator=(const StoreSection&) = delete;

    /// The store ran and changed guest memory (a store that can fail reports its outcome
    /// here).
    bool stored = true;

private:
    std::mutex& mutex;
    StoreCut* cut;
};

/// Hand-over funnels running on this thread (BufferCache::WriteMemory, TextureCache::
/// WriteMemory, ShaderCache::InvalidatePagesInRegion: the caches give pages up for a guest
/// write). Plain stores at their entry and exit. A page whose count reaches 0 meanwhile opens a guest-driven epoch.
inline constinit thread_local u32 t_edge_reason = 0;
/// DeviceMemoryManager::UpdatePagesCachedCountNoLock: the cached count of device page
/// `device_page` reached 0, before the page loses its protection.
[[gnu::noinline]] void EdgeOpen(u64 device_page) noexcept;
/// DeviceMemoryManager::UpdatePagesCachedCount, after the pages are
/// tracked again (a positive delta) and protected: the open epochs under the range close (a
/// guest-driven one mints, one mint a run of pages). After the protection, so a store that
/// races it traps. Returns the sequence number a view repaired from these pages takes
/// (0: no close, or queued in the deferred-close self-test).
[[gnu::noinline]] u64 Reprotect(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void ReprotectRanges(
    std::span<const std::pair<u64, std::size_t>> ranges) noexcept;
/// Self-test of a deferred close: a page that left protection again stays open.
[[gnu::noinline]] void CloseDeferred() noexcept;
/// The hypervisor made a page writable to the guest while caches still count it: the
/// deferred unprotect of a store fault, or (`forced`) the fault handler's last resort. Counted
/// (coh_hv_writable_tracked); no epoch opens before the page reaches the edge.
[[gnu::noinline]] void NoteWritableTracked(bool forced) noexcept;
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
///   store, inline, report
///                   guest memory: a gathered or batched store, an inline write, a query
///                   report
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
    FaultMat,
    FaultCount,
};
/// The class of the image emits that follow on this thread (the rasterizer's commit
/// functions; CommitOp ends it). Without one an image emit is a copy's.
void SetEmitClass(u8 fault_class) noexcept;

/// What the calling thread is inside.
/// Bit 0: the fabric's boot self-test (its events are no guest's). Bit 1: a materialisation
/// (its writes mint nothing). Bit 2: a marked host store's publication at its section's end;
/// it happens only with the fabric on today.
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
/// The route is the direct window when the word lies on direct pages (the value is written
/// there on the GPU timeline), else guest memory.
/// Returns its number (0: none, or the census is active).
[[gnu::noinline]] u64 EmitReport(u64 device_addr, bool has_timestamp) noexcept;
/// RasterizerVulkan::OnCacheInvalidation: a CPU store trap (Invalidate), or with t_read_fault
/// (which it clears) a read fault's unprotect.
[[gnu::noinline]] u64 EmitTrap(u64 device_addr, u64 size) noexcept;
/// RasterizerVulkan::InvalidateRegion: a CPU-side write of guest memory when the buffer cache
/// is told (`which` has CacheType::BufferCache), else a mirror of bytes a GPU copy already
/// holds (the DMA copy's and clear's guest memory copies), which mints nothing. The caller's
/// copy is in guest memory already (a block write, a scoped HLE write).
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
    CohBook::Feed::OperationAccepted();
    if (mode != Mode::Off || g_op.reserved) [[unlikely]] return CommitOpSlow();
    if (g_op.seq) g_op.last = g_op.seq;
    g_op.open = false;
    g_op.seq = 0;
}
/// A write of its own starts (a copy, a blit, a DMA): whatever operation an early return left
/// open is given up, its reservations with it. No sequence number.
[[gnu::noinline]] void DiscardOp() noexcept;
} // namespace VideoCommon::Coh
