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

// The coherence fabric: one clock and one emit funnel for every
// view of guest memory. A guest write through a view mints a sequence number and is emitted
// once; the other views learn of it by pushed stale marks and are repaired when they are next
// used. Data never moves at an emit.
//
// The emit sites (only guest operations mint; uploads, downloads, write-backs, alias copies
// and mirrors never do):
//   guest memory   query reports, when they are recorded (QueryCacheBase::CounterReport);
//                  the CPU's stores under the page lock (StoreSectionEnd); the stores of the
//                  command stream, each page under its stripe (MemoryManager::WriteBlock);
//                  InvalidateRegion when it tells of a
//                  CPU-side write (not of a mirror), after the copy
//   buffer copy    BufferCache::MarkWrittenBuffer (bound for writing: maybe), DMA copy and clear
//   direct window  a draw's or dispatch's direct written ranges, DMA copies and clears into
//                  direct pages, the indirect dimensions copy, an image copied to guest memory
//   image          only at the commit of an accepted guest operation (the rule:
//                  cache the computation, never the notification): the first statement of
//                  CommitDrawWrites (the slots the draw writes and its written storage
//                  images, before the memo that skips the cache's own bookkeeping),
//                  CommitClearWrites (the cleared targets; a deferred clear's later recording
//                  sends nothing), CommitDispatchWrites and the indirect dispatch; a copy's
//                  or blit's destination at that operation. Binding an image for writing
//                  sends nothing.
// Not mints:
//   a materialisation (Materialising below): the clear alias fill, which goes through
//           MarkWrittenBuffer
//   a CPU read fault's invalidation (KindUnprotect, t_read_fault): the flush has landed.
//           Nothing was written: no tick. EdgeOpen tells the book when a page opens.
//   a landing: InvalidateRegion from a query result written into guest memory (the report
//           minted when it was recorded), or from a mirror (above)
// An emit is a notify: it never locks, waits, records or repairs.
// The hooks are calls to out-of-line noexcept functions placed before existing code: the
// hooked functions keep their shape (PGO).
namespace VideoCommon {
struct ImagePages;
}

namespace VideoCommon::Coh {

/// The content clock: one tick per accepted guest write. An image keeps the number of its
/// last one as its stamp (StampOp).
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
/// The book receives the number; the legacy return value is zero.
[[gnu::noinline]] u64 EmitRange(u8 view, u8 kind, bool certain, u64 device_addr,
                                u64 size) noexcept;
// A draw, dispatch or clear opens a window (BeginOp); its write binds are
// reserved, not acted on; the commit hook of an accepted operation takes one sequence number
// (StampOp) and resolves the reservations (CommitReservation); CommitOp closes. A dropped
// operation is never committed: the next BeginOp (or DiscardOp) discards its reservations.

/// A bind reserved in the open operation. Materialisations never mint.
struct Reservation {
    u64 addr;
    u64 size;
    u8 view;
    bool mint;
    CohBook::Feed::Bound book{};
};
/// The operation open on the thread that prepares guest operations. A plain object, on its own
/// cache line: only that thread opens, reserves and commits (a thread-local read is a call
/// here). EmitBindReach tests `in_op` before reading the open operation.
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
    std::array<Reservation, 64> reservations{};
};
inline constinit OpState g_op{};

/// A write bind with its reach (BufferCache::CohBindWritten: storage and texel buffers bound
/// for writing, transform feedback, a direct window; also a
/// copy's or a DMA's destination marked written). `view`: ViewBuffer or ViewDirect.
/// `in_op`: a bind of the draw or dispatch being set up: reserved (at most 64).
/// Beyond the limit BindOverflow reports it and no number is minted. Other writes are
/// accepted at the call site.
[[gnu::noinline]] u64 EmitBindReach(u8 view, u64 device_addr, u64 size, bool in_op) noexcept;
/// The open operation's reservations, taken (none are left reserved). What an operation still
/// holds when the next begins was never committed.
[[nodiscard, gnu::noinline]] std::span<const Reservation> TakeReservations() noexcept;
/// ... looked at, they stay reserved.
[[nodiscard]] std::span<const Reservation> Reserved() noexcept;
/// Resolves one at the commit hook. `mint` says the operation was accepted as one that may write.
[[gnu::noinline]] void CommitReservation(const Reservation& reservation, bool mint) noexcept;
/// The open operation is accepted: its one sequence number (taken once; the emits of the
/// operation share it, and its image writes take it as their stamp).
inline u64 StampOp() noexcept {
    OpState& op = g_op;
    if (op.seq == 0) {
        op.seq = seq.fetch_add(1) + 1;
    }
    op.stamp = op.seq;
    return op.seq;
}
/// An image write of its own (a copy, a blit, a DMA upload, a draw-texture) is accepted: its
/// number, taken before TextureCache::CohImageWrite on the operation thread.
[[gnu::noinline]] u64 StampStandalone() noexcept;
/// Add failures since boot to every frame, even if the counters were reset.
void FlushOpCounters() noexcept;
/// A self-test's failed checks (boot or later).
void SelftestFailed(u64 count) noexcept;
/// A write of its own was accepted outside the transaction (a DMA copy or clear, an inline
/// write uploaded in place, a flushed batch of guest-memory stores, a report, a destination
/// marked written, a blit, a draw-texture, a DMA upload): take its number here.
[[gnu::noinline]] u64 AcceptStandalone() noexcept;

// Host stores publish under their page lock, only if the store happened. A failed
// exclusive, a refused reservation or a mark without a store publishes nothing.
// Command-stream stores share one number across device aliases (StoreNumber).

/// RasterizerVulkan::OnCPUWrite, the store is not collected: noted for the StoreSection this
/// thread opens next (one range per device alias).
[[gnu::noinline]] void StoreMarked(u64 device_addr, u64 size) noexcept;

/// Core::Memory's RasterizerHostWrite: the reservation's answer for the store its section
/// runs (2: refused, nothing is stored and the write is tried again). StoreSectionEnd takes it.
inline constinit thread_local int t_host_access = 0;
#ifdef NX2_COH_DIAG
/// EDEN_NX2_COH_XFER (off by default): at the first channel the layout code the checks of the
/// mover rest on (SwizzleImageToSpan) and the 3D BCn unswizzle pass are tested.
inline const bool xfer_on = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_XFER");
    return value != nullptr && std::string_view{value} != "off" && std::string_view{value} != "0";
}();
#endif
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
/// (Core::Memory's MarkAgainIfTracked after a store, the dc cvac / civac cache operations), and
/// cleared with t_collect at its end. Nobody reads it today.
inline constinit thread_local bool t_collect_repair = false;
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
/// While alive: what this thread publishes for guest memory shares one number, taken here. For the
/// telling of one store over several device ranges, after its bytes are in guest memory.
class StoreNumber {
public:
    StoreNumber() noexcept;
    explicit StoreNumber(u64 published) noexcept;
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

/// DeviceMemoryManager::UpdatePagesCachedCountNoLock: the cached count of device page
/// `device_page` reached 0, before the page loses its protection.
[[gnu::noinline]] void EdgeOpen(u64 device_page) noexcept;
[[gnu::noinline]] void NotifyInvalidation(u64 addr, u64 size, u32 which) noexcept;
/// What the calling thread is inside.
/// Bit 0: the fabric's boot self-test (its events are no guest's). Bit 1: a materialisation
/// Bit 2: publication at section end. Bit 3: the backing has already been published.
[[nodiscard]] u8 ProdState() noexcept;
/// Once per DIAG boot: a reader before a marked store, its one publication, and a failed store.
/// EDEN_NX2_COH_FAULT=section drops the test publication to exercise the failure path.
/// Failed checks are logged and count as coh_selftest_fail.
void SelfTest() noexcept;
/// QueryCacheBase::CounterReport: a query report into guest memory (4 bytes, or 16 with its
/// timestamp), minted when it is recorded; its value landing later is a materialisation.
/// Returns the sequence number assigned to the report.
[[gnu::noinline]] u64 EmitReport(u64 device_addr, bool has_timestamp) noexcept;
/// A CPU read fault consumes t_read_fault and reports an unprotect, not a store.
[[gnu::noinline]] u64 EmitTrap(u64 device_addr, u64 size) noexcept;
/// RasterizerVulkan::InvalidateRegion: a CPU-side write of guest memory when the buffer cache
/// is told (`which` has CacheType::BufferCache), else a mirror of bytes a GPU copy already
/// holds (the DMA copy's and clear's guest memory copies), which mints nothing. The caller's
/// copy is in guest memory already (a block write, a scoped HLE write).
[[gnu::noinline]] u64 EmitInvalidate(u64 device_addr, u64 size, u32 which) noexcept;
/// Begin a guest operation. Discard any reservations left by a dropped operation.
inline void BeginOp() noexcept {
    g_op.open = true;
    ++g_op.gen;
    g_op.seq = 0;
    g_op.reserved = 0;
}
/// The operation's commit hook is through (its reservations are resolved, its image emits
/// out): the window closes. Emits from here on take their own sequence numbers until the next
/// BeginOp.
inline void CommitOp() noexcept {
    CohBook::Feed::OperationAccepted();
    if (g_op.seq) g_op.last = g_op.seq;
    g_op.open = false;
    g_op.seq = 0;
    g_op.reserved = 0;
}
/// A write of its own starts (a copy, a blit, a DMA): whatever operation an early return left
/// open is given up, its reservations with it. No sequence number.
[[gnu::noinline]] void DiscardOp() noexcept;
} // namespace VideoCommon::Coh
