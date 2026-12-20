// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>
#include <span>
#include <utility>
#include <cstdlib>
#include <string_view>
#include <thread>

#include "common/common_types.h"
#include "video_core/nx2_coh.h"

// EDEN_NX2_COH_SETTLE (on by default); SETTLE=0 with EDEN_NX2_COH_DIR=shadow for prediction: the
// ownership directory. For the byte ranges of guest memory that more than one view holds (an
// image, a buffer copy, a direct window, guest memory itself, a recorded constant) it says which
// view wrote the newest content, with which sequence number, and which views hold that content.
//
// In shadow it is kept up to date and it predicts; nothing it says is applied: no landing is
// cancelled or added, no CPU mark cleared, no view marked stale, no range demoted. R1 keeps
// acting through its own record list. The predictions are counted (coh_dir_*) and, with
// EDEN_NX2_COH_CENSUS, compared with the oracle.
//
// Two structures:
//   the write log   the last accepted writes through a buffer copy or a direct window, with
//                   their exact reach and sequence number. A view that appears later over the
//                   same bytes is ordered against it (an image carries its own stamp:
//                   ImageBase::coh_stamp).
//   the entries     sparse, over exact byte ranges, sorted, coalescing, capped.
// The entries and current-write index have separate locks, never nested with
// each other. The terminal image-edge leaf may nest under either of them,
// the view table, or hold membership; it never acquires any of those locks.
namespace Tegra { class MemoryManager; }
namespace VideoCommon::Preserve { struct Access; }

namespace VideoCommon::DepCensus {
struct Access;
struct Capture;
} // namespace VideoCommon::DepCensus

namespace VideoCommon {
struct BufferCopy;
struct ImageInfo;
struct ImageCopy;
} // namespace VideoCommon

namespace VideoCommon::CohDir {

inline const bool settle = [] {
    const char* value = std::getenv("EDEN_NX2_COH_SETTLE");
    return !value || std::string_view{value} != "0";
}();
inline const bool on = settle || [] {
    const char* const value = std::getenv("EDEN_NX2_COH_DIR");
    return value != nullptr && std::string_view{value} == "shadow";
}();

enum class Kind : u8 { None, Image, BufCopy, Direct, Ram, Const, Unknown };

// Single recorder (like g_op.accepted); shutdown reads without an RMW on each write.
// Apple Silicon cache lines are 128 bytes; keep these writes off the queue's line.
alignas(128) inline constinit std::atomic<u64> image_fast{};
alignas(128) inline constinit std::atomic<u64> lease_fast{};
namespace Lease {
// Shared with image followers even when the retained reach path is rolled back.
alignas(128) inline constinit std::atomic<size_t> queued{};
}
struct ImageLinks;
struct ImageSlot;
#ifndef NX2_COH_LEGACY_IMAGES
void ImageHoldRange(u64 begin, u64 end, bool add) noexcept;
void ImageObligationChanged(u64 begin, u64 end) noexcept;
bool PullImages(const ImageSlot& slot) noexcept;
#endif
// The texture-cache lock pins this pointer through acceptance. Deferred records
// pin a separate incarnation, never the address of a recyclable view node.
struct ImageSlot {
    u64 birth{};
    bool coverage_only{}; // published once before returning the cache-owned pointer
#ifdef NX2_COH_LEGACY_IMAGES
    std::atomic<u64> stamp{};
#else
    struct Committed {
        // High bits: committed stamp (sequence and may); low bits: shared
        // arm, exceptional fallback and protected directory follower.
        static constexpr u64 Armed = 1, Busy = 2, Follower = 4;
        std::atomic<u64> word{};
        u64 load(std::memory_order order = std::memory_order_seq_cst) const noexcept {
            return word.load(order) >> 3;
        }
        void store(u64 value, std::memory_order = std::memory_order_seq_cst) noexcept {
            auto old = word.load();
            while (!word.compare_exchange_weak(old, (value << 3) | (old & Busy))) {}
        }
    } stamp;
    ImageLinks* links{};
    u64 begin{}, end{};
    std::atomic<bool> has_inputs{};
    // Only the owning cache can use this form. Its whole mapped extent is
    // immutable until the slot is cleared, including across handle scaling.
    [[nodiscard, gnu::always_inline]] bool PublishWhole(u64 value) noexcept {
        auto old = stamp.word.load();
        if ((old & Committed::Busy) || (old >> 3) > value ||
            // A held may-write through a peer can invalidate our sole-writer proof.
            // Its application must see the old stamp, including during a nested drain.
            ((old & Committed::Follower) && ((((old >> 3) ^ value) & 1) || Lease::queued.load())))
            return false;
        // Even a same-value assignment consumes the arm. Readers never store a
        // generation without checking the arm again under graph exclusion.
        if (!stamp.word.compare_exchange_strong(old, (value << 3) | (old & Committed::Follower)))
            return false;
        if (old & Committed::Follower) ImageObligationChanged(begin, end);
        return true;
    }
    [[nodiscard]] bool Publish(u64 lo, u64 hi, u64 value) noexcept {
        return lo == begin && hi == end && !coverage_only && PublishWhole(value);
    }
#endif
    std::atomic<bool> linked{}; // historical diagnostic transition, not membership
};

// Only FillImageViews consumes these input generations. Exact directory and copy
// reads peek at their own stamp/proof instead. A second shortcut consumer must
// store its own observed generations; it must never share this acknowledgement.
// A failed validation requires the ordinary prepare, never an invented
// ownership transfer. The non-owning pointer is pinned by the texture cache.
inline bool PullImage(const ImageSlot* slot) noexcept {
#ifndef NX2_COH_LEGACY_IMAGES
    return !slot || !slot->has_inputs.load() || PullImages(*slot);
#else
    return true;
#endif
}

/// A view by identity. Image: the host image's handle, in two halves (a handle is one image
/// while it lives; its death takes it out of every entry before the handle can be given to
/// another). Const: the pattern as id. BufCopy, Ram and Direct: 0, 0: one of each per address
/// (a buffer that joins others takes their bytes with it: the copy of an address lives on).
struct View {
    Kind kind = Kind::None;
    u32 id = 0;
    u32 incarnation = 0;
    bool operator==(const View&) const = default;
    [[nodiscard]] static constexpr View Of(Kind kind, u64 handle) noexcept {
        return {kind, static_cast<u32>(handle), static_cast<u32>(handle >> 32)};
    }
    [[nodiscard]] constexpr u64 Handle() const noexcept {
        return u64{id} | (u64{incarnation} << 32);
    }
};
inline constexpr View UnknownView{Kind::Unknown, 0, 0};
inline constexpr View RamView{Kind::Ram, 0, 0};
inline constexpr View BufView{Kind::BufCopy, 0, 0};

struct Entry {
    u64 begin = 0;
    u64 end = 0;
    /// Sequence number of the accepted write that made the newest content of these bytes.
    u64 seq = 0;
    View writer{};
    /// The reach class of that write: it may not have happened, or may not cover the bytes.
    bool may = false;
    /// A CPU write was announced over the bytes (a store trap, an invalidation, a write epoch)
    /// and no store was published for them yet: guest memory may hold newer bytes. Nothing is
    /// predicted from such an entry; the next write that takes it clears the mark. Bit 0: a
    /// store's announce (resolved by that store's publication); bit 1: a write epoch's (its
    /// writes are unseen: nothing resolves it but a later write).
    u8 announced = 0;
    /// One operation wrote the bytes through two views (the same sequence number): who has
    /// them is not known. Nothing is predicted from such an entry; the next newer write
    /// clears the mark. (The entry stays, so the same write's first-demand seed cannot make
    /// an ordered one of it again.)
    bool unordered = false;
    /// An unsplittable CPU store: RAM is a sequence barrier, not a holder of the whole span.
    /// No landing or repair until a proven overwrite or retirement.
    bool blocked = false;
    bool needs_repair = false; ///< a may-write inherited content only by predicted repair
    bool upload = false; ///< landed image bytes not copied into a registered buffer yet
    bool r1_filled = false;    ///< an actual R1 fill (not a prediction) copied this constant
    /// The views that hold that content over all of [begin, end); none when blocked.
    std::array<View, 4> replicas{};
    /// Per replica: it holds the content only because a repair was predicted for it (shadow:
    /// no repair runs; the comparison with the oracle must not take it for a real holder).
    std::array<bool, 4> predicted{};
    u8 replica_count = 0;
    /// The sequence number of the content guest memory holds for these bytes.
    u64 settled = 0;
    /// Staged snapshots of these bytes that have not landed, by the id the feed gave each
    /// staged range (a landing takes out its own snapshot's id, a retired batch its ranges').
    std::array<u64, 4> owed{};
    u8 owed_count = 0;
    /// The guest range of the image the entry belongs to (the reach rule).
    u64 extent_begin = 0;
    u64 extent_end = 0;

    [[nodiscard]] bool Holds(const View& view) const noexcept;
    /// 0: not a holder; 1: a holder; 2: a holder by a predicted repair only.
    [[nodiscard]] u8 HoldState(const View& view) const noexcept;
    /// Adds `view` as a replica (false: no room, counted by the caller). `by_prediction`: only
    /// because a repair was predicted; a later real hold clears that.
    bool AddReplica(const View& view, bool by_prediction = false) noexcept;
    void DropReplica(const View& view) noexcept;
    /// Equal but for the range (two such neighbours are one entry).
    [[nodiscard]] bool SameAs(const Entry& other) const noexcept;
};

// ---- The write log (its own leaf lock; any thread may append or look up)

/// An accepted write through `view` (BufCopy or Direct) over [begin, limit) with its sequence
/// number. `may`: its reach is a bound, not a proven overwrite. Appended once per write and
/// only where a sequence number is minted for it: accepted, no materialisation, not suspect.
void LogWrite(Kind view, u64 begin, u64 limit, u64 seq, bool may) noexcept;
/// History of [begin, end) ends here: a lookup that meets this record answers "voided".
/// `guest`: a CPU store superseded the bytes (the answer's kind is Ram: guest memory has them
/// from `seq`); else the range was unmapped or the buffer copy is lost (kind None: the buffer
/// side holds nothing, which says nothing about an image over the bytes).
void LogVoid(u64 begin, u64 end, u64 seq, bool guest) noexcept;
struct LogAnswer {
    u64 seq = 0; ///< 0: no record overlaps
    bool may = false;
    bool voided = false;
    /// The view the write went through (BufCopy or Direct); of a void: Ram or None
    Kind kind = Kind::None;
};
/// The newest record that overlaps [begin, end).
[[nodiscard]] LogAnswer LogNewest(u64 begin, u64 end) noexcept;
/// The largest sequence number the ring has dropped: what the log does not hold is older than
/// or equal to this.
[[nodiscard]] u64 LogFloor() noexcept;

/// The order of an image against the buffer-side writes over [begin, end), when both hold data
/// guest memory lacks. `image_stamp`: ImageBase::coh_stamp.
enum class Verdict : u8 {
    Image,     ///< the image's last write is newer than every logged write there
    BufCopy,   ///< a logged proven write is newer than the image's
    Unordered, ///< one operation wrote both, or the newest of the two is a "may"
    Unknown,   ///< both lie below the log's floor, or the history was voided
};
[[nodiscard]] Verdict Order(u64 image_stamp, u64 begin, u64 end) noexcept;

// ---- The entries (the leaf lock is taken inside each call)

/// Makes `proto` the entry of the parts of [proto.begin, proto.end) that have none. Returns the
/// bytes seeded (0 at the cap: counted, coh_dir_cap).
u64 Seed(const Entry& proto) noexcept;
/// Applies `change` to every entry piece inside [begin, end) (entries are split at the range's
/// edges first, equal neighbours joined after). Returns the bytes changed.
u64 Modify(u64 begin, u64 end, void (*change)(Entry&, void*), void* context) noexcept;
/// Removes [begin, end) from the entries. Returns the bytes removed.
u64 Cut(u64 begin, u64 end) noexcept;
/// Copies of the entry pieces inside [begin, end), clipped to it, in address order.
[[nodiscard]] u32 Collect(u64 begin, u64 end, Entry* out, u32 max) noexcept;
[[nodiscard]] u32 Count() noexcept;

/// When an entry is seeded: a second view is born over the bytes (coh_dir_seed_image), a
/// write lands under a second view (coh_dir_seed_demand), a read finds a link no birth and no
/// write seeded (coh_dir_seed_binding: the production preflight's case; with the census feed
/// it should stay 0).
enum class SeedAt : u8 { Birth, Write, Read };

// ---- Events (shadow: they change the entries and count; nothing else follows from them)
// Each takes the leaf lock inside and calls nothing. `seq`: the sequence number of the accepted
// operation or write. Ranges are device addresses.

/// A constant was recorded for `image` over [begin, end) (Coh::R1Record): the entry's writer
/// is the constant, the image holds it.
void ConstRecorded(u64 begin, u64 end, u32 pattern, u64 image, u64 extent_begin, u64 extent_end,
                   u64 seq) noexcept;
/// An accepted write into `image` over its guest range, with its stamp
/// (ImageBase::coh_stamp). Entries there get the image as writer (a "may" write through an
/// image that does not hold the content first needs it: a predicted buffer copy -> image
/// transfer). `second_view`: a buffer copy or a direct window is registered over the bytes: the
/// parts without an entry get one (first demand).
void ImageWritten(u64 image, u64 begin, u64 end, u64 stamp, bool second_view) noexcept;
/// An accepted write through the buffer copy `buffer` (or a direct window, `buffer` 0) over
/// [begin, limit). Entries there get it as writer; a "may" write over content it does not hold
/// first needs it (a predicted constant fill or image -> buffer copy transfer). It makes no
/// entry where none is: a link is seeded by SeedLink.
void BufferWritten(Kind view, u64 buffer, u64 begin, u64 limit, u64 seq, bool may) noexcept;
/// A link forms: `image` (stamp as given) and a buffer copy both hold data guest memory lacks
/// over [begin, end), and no entry says who wrote last. The order rule decides; unordered and
/// unknown make no entry (counted). Returns the verdict.
Verdict SeedLink(u64 image, u64 buffer, u64 begin, u64 end, u64 stamp, u64 extent_begin,
                 u64 extent_end, SeedAt at) noexcept;
/// One-sided links: only `owner` holds data guest memory lacks over [begin, end), since the
/// write with `seq`. The parts without an entry get one.
void SeedOwner(View owner, u64 begin, u64 end, u64 seq, bool may, u64 extent_begin,
               u64 extent_end, SeedAt at) noexcept;
/// A CPU store is published over [begin, end): the bytes are guest memory's at `seq`; staged
/// snapshots stay owed. GPU-owned content that had not been settled is counted as abandoned.
void CpuStored(u64 begin, u64 end, u64 seq) noexcept;
/// A CPU write was announced over [begin, end) and no store is published for it yet: the
/// GPU-owned entries there are marked (Entry::announced; `epoch`: a write epoch opened or
/// closed, else a store's announce). An announce alone certifies nothing. True: a mark was set.
bool Announced(u64 begin, u64 end, bool epoch) noexcept;
/// The store announces over [begin, end) are resolved (the store was published): their mark
/// goes. A write epoch's mark stays. What the store took is guest memory's already.
void Unannounced(u64 begin, u64 end) noexcept;
/// A snapshot of the bytes `view` holds over [begin, end) was recorded (an async download is
/// staged; `image`: the image's handle, 0 for the buffer copy). `version`: every write up to
/// that number is in it. `snapshot`: its id. The entries that view wrote there (a constant its
/// image holds included) owe that snapshot until it lands or is retired.
void Staged(Kind view, u64 image, u64 begin, u64 end, u64 version, u64 snapshot) noexcept;
/// A snapshot of [begin, end) taken from `view` at `version` landed in guest memory.
/// `snapshot`: the staged one it is (its id is no longer owed, whatever the entry's writer is
/// now), 0 for a synchronous download (it was never owed, and nothing else's owed id goes).
/// An entry that view wrote at or below the version (or a constant that image holds) is
/// settled at its number: guest memory holds the content (a buffer copy that landed stops
/// being named as a holder: its own CPU marks track it again). An entry written again after
/// the snapshot is not settled by it.
void Landed(Kind view, u64 image, u64 begin, u64 end, u64 version, u64 snapshot) noexcept;
/// The staged snapshot `snapshot` over [begin, end) will not land (its batch was retired): it
/// is no longer owed. Nothing is settled.
void Retired(u64 begin, u64 end, u64 snapshot) noexcept;
/// `view` was refreshed from guest memory over [begin, end): it holds what guest memory holds.
/// Where guest memory has the entry's content it becomes a replica. Where it does not and the
/// view is the writer, it has just overwritten its own unsettled bytes: counted as abandoned,
/// the entry goes to guest memory at what was settled.
void Uploaded(View view, u64 begin, u64 end, bool equal = false) noexcept;
/// `view` is gone (an image deleted or unmapped, a buffer unregistered or collected) over
/// [begin, end): it leaves the replicas; an entry it wrote and nobody else holds is given up,
/// counted by `why`: Deleted, Unmapped, or Converted (its bytes went into a successor by a
/// copy that converts or resolves: coh_dir_ab_join).
enum class Gone : u8 { Deleted, Unmapped, Converted };
void ViewGone(View view, u64 begin, u64 end, Gone why) noexcept;
/// A copy carried the bytes of image `from` to image `to` over [begin, end) as they are.
/// `whole`: it is proven to cover all of `to` there: `to` holds what `from` held. Else `to`
/// may hold it: it becomes the writer of the entries `from` wrote, as a "may", at the same
/// number. `from_stays`: an alias that lives on (it keeps its place); else `from` is about to
/// go.
void HandedOver(u64 from, u64 to, u64 begin, u64 end, bool whole,
                bool from_stays) noexcept;
/// A direct window read or wrote [begin, end): the pages of entries there would have left
/// direct use (ruling 6). Counted, by read or write. Returns the bytes of entries met.
u64 DirectTouched(u64 begin, u64 end, bool write) noexcept;
/// What a use of `view` over [begin, end) would need before it, by the entries: bytes of a
/// constant to fill, of an image to transfer into the buffer copy, of the buffer copy to
/// transfer into the image. Counted (coh_dir_pred_*); the view then holds the content (the
/// repair would have made it a replica).
struct Need {
    u64 fill = 0;
    u64 r3 = 0;
    u64 r2 = 0;
};
Need Used(View view, u64 begin, u64 end) noexcept;

// ---- The feed (2C-b, shadow): where the events come from. The image writes, the mints and
// the stores come from the fabric's emits where it tells the census (so the fabric and the
// census are on: without them the directory is incomplete); births, deaths, landings and
// refreshes from the census's note points; binds, constants and hand-overs from hooks of the
// directory's own. The feed keeps the live images and buffers by address (its own lock, never
// held together with the entries' lock) and seeds an entry where a link forms (a second view
// is born over bytes a first one wrote) and at the first demand (a write under a second view).

/// A buffer of the buffer cache over [begin, end) is registered / gone. One that dies under
/// another live buffer was joined: its bytes live on; else the copy is lost.
void FeedBufferBorn(u64 handle, u64 begin, u64 end) noexcept;
void FeedBufferDead(u64 handle) noexcept;
/// A registered image over [begin, end) with the stamp it has (inherited from the images it
/// replaces); `scattered`: its bytes are not one device range: not fed, its writes and its
/// death are not counted as dropped / its second host image (the same image) / unregistered.
void FeedImageBorn(u64 handle, u64 begin, u64 end, u64 stamp, bool scattered) noexcept;
void FeedImageAlias(u64 handle, u64 other) noexcept;
void FeedImageDead(u64 handle) noexcept;
/// The fabric emitted an accepted write into the image (Coh::EmitImage), with its stamp.
/// `clear`: a clear command's (an operation without reads).
void FeedImageWrite(u64 handle, u64 begin, u64 end, u64 stamp, bool clear) noexcept;
/// The fabric minted `seq` for a write through `view` (Coh::View) of `kind` (Coh::Kind) over
/// [device_addr, device_addr + size): guest memory's views make the bytes guest memory's; a
/// buffer copy's or direct window's write of its own is logged and takes the entries. A bind
/// is fed at its commit (FeedBind).
void FeedRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size, u64 seq,
               u64 registration = 0) noexcept;
/// An accepted bind was committed over its reach (after its log record).
u64 ArmWrite(u64 begin, u64 end) noexcept;
void CancelWrite(u64 registration) noexcept;
#ifndef NX2_COH_LEGACY_REACH
// Single-recorder fast lane. The positive map node owns the SC interest;
// the cell below is its mutable payload until the log leaf closes it. No
// cache or map pointer is ever dereferenced on this path.
namespace Lease {
constexpr u64 Tag = u64{1} << 63;
constexpr u64 Pin = 1, Dirty = 2, Direct = 4;
constexpr size_t Count = 16384;
struct Cell {
    std::atomic<u64> word{}, begin{}, end{}, token{};
};
inline constinit std::array<Cell, Count> cells{};
inline constinit u64 generation{}; // only the reservation owner creates pins
inline constinit std::atomic<size_t> active{};
#if !defined(NX2_COH_LEGACY_INLINE) && !defined(NX2_COH_MEASURE)
#define NX2_COH_FUSED_INLINE 1
// Low bits are ordinary participants. An inline copy reserves only zero;
// enrolling first prevents another reservation while waiting for this one.
template <class T>
inline constexpr T CopyBit = T{1} << (sizeof(T) * 8 - 1);
#ifdef NX2_COH_DIAG
template <class T>
inline void CheckParticipant(T value) noexcept {
    if (!value || (value & CopyBit<T>)) std::abort();
}
#endif
template <class T>
inline void Enroll(std::atomic<T>& count) noexcept {
#ifdef NX2_COH_DIAG
    const T before = count.fetch_add(1);
    if ((before & (CopyBit<T> - 1)) == CopyBit<T> - 1) std::abort();
    if (before & CopyBit<T>) [[unlikely]] {
#else
    if (count.fetch_add(1) & CopyBit<T>) [[unlikely]] {
#endif
        while (count.load() & CopyBit<T>) {
#if defined(__aarch64__)
            asm volatile("isb" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
    }
#ifdef NX2_COH_DIAG
    CheckParticipant(count.load());
#endif
}
#endif
inline constinit std::atomic<bool> tickets{};
inline constinit std::atomic<u64> low{~u64{0}}, high{}, store_generation{};
struct Watch {
    std::atomic<u32> images{}, occupied{}, tickets{};
};
extern Watch watch[];
extern std::atomic<u64> written[];
#ifdef NX2_COH_DIAG
std::mutex& HistoryMutex() noexcept;
void Record(Kind kind, u64 begin, u64 end, u64 seq) noexcept;
#endif
void Promote(u64 begin, u64 id) noexcept;
void Finish(Kind kind, u64 begin, u64 end, u64 seq, u64 gen) noexcept;
void Pulse(u64 begin, u64 end) noexcept;
inline size_t Index(u64 begin) {
    return ((begin >> 2) * 0x9e3779b97f4a7c15ULL) >> 50;
}
inline bool TicketNear(u64 begin, u64 end) {
    if (!tickets.load()) return false;
    for (u64 g = begin >> 16; g <= (end - 1) >> 16; ++g)
        if (watch[g].tickets.load()) return true;
    return false;
}
inline bool Release(u64 id) {
    auto& cell = cells[id & (Count - 1)];
    auto old = cell.word.load();
    if (!(old & Pin) || cell.token.load() != id ||
        !cell.word.compare_exchange_strong(old, old & ~Pin)) return false;
#if defined(NX2_COH_DIAG) && defined(NX2_COH_FUSED_INLINE)
    CheckParticipant(active.fetch_sub(1));
#else
    active.fetch_sub(1);
#endif
    return true;
}
[[gnu::always_inline]] inline u64 Arm(u64 begin, u64 end, bool direct) {
    const auto index = Index(begin);
    auto& cell = cells[index];
    auto old = cell.word.load();
    if (!old || (old & Pin) || bool(old & Direct) != direct ||
        cell.begin.load() != begin || cell.end.load() != end) return 0;
#ifdef NX2_COH_FUSED_INLINE
    Enroll(active);
#endif
    const u64 id = Tag | (++generation << 14) | index;
    cell.token.store(id);
#ifndef NX2_COH_FUSED_INLINE
    active.fetch_add(1);
#endif
    if (!cell.word.compare_exchange_strong(old, old | Pin)) {
#if defined(NX2_COH_DIAG) && defined(NX2_COH_FUSED_INLINE)
        CheckParticipant(active.fetch_sub(1));
#else
        active.fetch_sub(1);
#endif
        return 0;
    }
    // Recheck identity after pinning: an intervening replacement can have
    // the same numeric version. A close after the pin transfers this token.
    if (cell.begin.load() != begin || cell.end.load() != end) {
        CancelWrite(id);
        return 0;
    }
    for (u64 g = begin >> 16; g <= (end - 1) >> 16; ++g) {
        if (watch[g].images.load()) {
            Promote(begin, id);
            break;
        }
    }
    return id;
}
[[gnu::always_inline]] inline bool Publish(const Coh::Reservation& r, u64 seq, bool defer) {
    const u64 id = r.registration;
    auto& cell = cells[id & (Count - 1)];
    auto old = cell.word.load();
    if (defer || queued.load() || TicketNear(r.addr, r.limit) || !(old & Pin) ||
        cell.token.load() != id || (old >> 3) > seq) return false;
    const auto gen = store_generation.load();
    // A repeated set still commits the newest value. A dirty payload needs
    // no second invalidation: every demand closes and samples the same word.
    const auto value = (seq << 3) | (old & Direct) | Dirty | Pin;
    {
#ifdef NX2_COH_DIAG
        // A concurrent close/query must not observe the CAS before its oracle row.
        std::scoped_lock history{HistoryMutex()};
#endif
        if (!cell.word.compare_exchange_strong(old, value)) return false;
#ifdef NX2_COH_DIAG
        Record((value & Direct) ? Kind::Direct : Kind::BufCopy, r.addr, r.limit, seq);
#endif
    }
    bool exact = false;
    for (u64 g = r.addr >> 16; g <= (r.limit - 1) >> 16; ++g) {
        if (!(value & Direct)) {
            auto& word = written[g >> 6];
            const u64 bit = u64{1} << (g & 63);
            if (!(word.load() & bit)) word.fetch_or(bit);
        }
        exact |= watch[g].images.load() || watch[g].occupied.load();
    }
    if (exact) {
        Finish((value & Direct) ? Kind::Direct : Kind::BufCopy, r.addr, r.limit, seq, gen);
    } else if (r.addr < high.load(std::memory_order_relaxed) &&
               low.load(std::memory_order_relaxed) < r.limit) {
        Pulse(r.addr, r.limit);
    }
    if (!Release(id)) CancelWrite(id); // a cold closer now owns the pin
    return true;
}
} // namespace Lease
#endif

void FeedBind(Kind view, u64 begin, u64 limit, u64 seq, u64 registration,
              bool defer = true) noexcept;
void Standalone(u8 view, u64 begin, u64 size, u64 seq, u64 registration) noexcept;
/// A batch of published guest stores; the last one's number is `last_seq`, one each.
void FeedStores(std::span<const std::pair<u64, std::size_t>> ranges, u64 last_seq) noexcept;
/// A constant was recorded for the image over [extent_begin, extent_end) by the clear `seq`.
void FeedConst(u64 begin, u64 end, u32 pattern, u64 extent_begin, u64 extent_end,
               u64 seq) noexcept;
/// The mapping of [device_addr, device_addr + size) goes.
void FeedUnmap(u64 device_addr, u64 size) noexcept;
/// A copy between two images of the texture cache (a join's, an alias's), as
/// TextureCache::CohInheritStamp sees it, before it decides: raw fields, so the caller needs
/// no test. A copy that converts or resolves hands nothing over (coh_dir_handover_drop; the
/// source's entries are a join's loss when it goes); one proven whole makes the successor a
/// holder; a partial one a "may" writer.
#if !defined(NX2_COH_LEGACY_JOINS) && !defined(NX2_COH_LEGACY_IMAGES) && !defined(NX2_COH_MEASURE)
#define NX2_COH_LAZY_JOINS 1
#endif
struct CopyNote {
    u64 from;
    u64 from_begin;
    u64 from_end;
    u64 from_stamp;
    u64 to;
    u64 to_begin;
    u64 to_end;
    u32 from_format;
    u32 to_format;
    u32 from_samples;
    u32 to_samples;
    u32 from_levels;
    u32 to_levels;
    u32 from_layers;
    u32 to_layers;
    bool from_astc;
    bool to_astc;
    bool scattered_destination{};
    const ImageSlot* source_slot{};
    u64 source_birth{};
    std::span<const std::pair<u64, u64>> spans{}; // explicit spans (controls and eager rollback)
#ifdef NX2_COH_LAZY_JOINS
    // Borrowed only for FeedCopy. Any retained recipe takes its own copies.
    const ImageInfo* info{};
    const ImageCopy* descriptors{};
    size_t count{};
    bool block_units{};
    s32 trim{};
#endif
};
u64 FeedCopy(const CopyNote& note) noexcept;

/// An async download's stages. Staged: a copy out of `view`'s bytes over [begin, end) was
/// recorded into the batch being collected (`image`: the image's handle, 0 for the buffer
/// copy; its version: the sequence number now). Commit: that batch is queued (also an empty
/// one, where the cache queues one). Pop: the cache starts landing its oldest queued batch.
/// Retire: that batch is done (what it staged and did not land is no longer owed). Landing:
/// bytes of `view` reached guest memory over [begin, end): between Pop and Retire the oldest
/// batch's, where it staged them from this view (its version); else a synchronous download
/// (the version is now).
enum class Path : u8 { BufferPop, BufferSync, ImagePop, ImageSync, Collector, Transfer, Dma, Mirror, Inline, Count };
struct Snapshot;
// Keep reference-count cleanup branches out of PGO-hashed cache functions.
struct Ticket {
    Ticket() noexcept;
    explicit Ticket(std::shared_ptr<Snapshot> snapshot) noexcept;
    Ticket(const Ticket&) noexcept;
    Ticket(Ticket&&) noexcept;
    Ticket& operator=(const Ticket&) noexcept;
    Ticket& operator=(Ticket&&) noexcept;
    ~Ticket();
    explicit operator bool() const noexcept { return bool(state); }
    Snapshot* operator->() const noexcept { return state.get(); }
    Snapshot& operator*() const noexcept { return *state; }
private:
    std::shared_ptr<Snapshot> state;
};

// A synchronous buffer readback can wait once for multiple disjoint copies.
class BufferTickets {
public:
    BufferTickets(u64 base, std::span<const BufferCopy> copies) noexcept;
    ~BufferTickets();
    const Ticket& operator[](const BufferCopy& copy) const noexcept;
private:
    const BufferCopy* first;
    std::vector<Ticket> tickets;
};
/// Frozen at recording, retained by the actual download, including while its source retires.
[[nodiscard]] Ticket CaptureTicket(Path path, u64 image, u64 begin, u64 end) noexcept;
[[nodiscard]] u64 QueuePresent() noexcept;
[[nodiscard]] Ticket FeedStaged(Kind view, u64 image, u64 begin, u64 end, u64 queued = 0) noexcept;
void CancelBufferTickets(u64 begin, u64 end) noexcept;
void AbandonTickets(u64 page) noexcept;
void Filled(u64 begin, u64 end, u32 pattern) noexcept;
/// Runs are clipped to the actual destination (no pitch padding).
/// The transfer and buffer paths already hold the stripe. Others acquire it here.
// Returns bytes actually landed in live mode. With the switch off callers still do the write.
/// The ticket's bytes are in Maxwell GOB order (Coh::Ingress): its landing marks nothing.
void MarkTicketMaxwell(const Ticket& ticket) noexcept;
u64 LandGuest(const Ticket& ticket, u64 begin, u64 end, bool locked = false,
              const u8* data = nullptr) noexcept;
// Only exact later CPU/GPU writes can discharge missing preservation bytes.
[[nodiscard]] bool LandPreserved(const Ticket& ticket, u64 birth, u64 begin, u64 end,
                                  const u8* data, const Preserve::Access* access = nullptr) noexcept;
bool FinishImage(const Ticket& ticket, bool mapped) noexcept;
void ReserveClear(u64 begin, u64 end) noexcept;
void EndClear() noexcept;
bool OwesPage(u64 page) noexcept;
bool OwesRange(u64 begin, u64 end) noexcept;
// Next contiguous run of pages that can be released under the hold transition lock.
bool Releasable(u64& begin, u64& end) noexcept;
struct UploadRun { u64 begin, end; };
std::vector<UploadRun> CurrentCpuMarks(u64 image, u64 begin, u64 end);
inline std::atomic<bool> uploads_pending{};
// One bit per device page. Set on credit, cleared only after all of that page's
// exact obligations are gone, under dir_mutex. False positives merely consult the map.
inline std::atomic<u64> upload_words[1U << 18]{};
inline bool HasUpload(u64 begin, u64 size) noexcept {
    if (!uploads_pending.load(std::memory_order_acquire) || !size) return false;
    const u64 last = (begin + size - 1) >> 12;
    if (last >= (1U << 24)) return true;
    for (u64 page = begin >> 12; page <= last; page = (page | 63) + 1) {
        const u64 mask = (~u64{0} << (page & 63)) &
                         (~u64{0} >> (63 - ((std::min)(page | 63, last) & 63)));
        if (upload_words[page >> 6].load(std::memory_order_acquire) & mask) return true;
    }
    return false;
}
void TakeUploads(u64 begin, u64 end, std::vector<UploadRun>& runs);
bool TransferLive(u64 begin, u64 size, u64* differ, const u8* seen, const u8* gpu,
                  u8* guest, u8* predicted) noexcept;
struct DiscardSample;
std::shared_ptr<DiscardSample> SampleDiscard(u64 handle, u64 begin, u64 end, bool buffer = false);
void ResolveDiscard(const std::shared_ptr<DiscardSample>& sample, std::vector<u8> bytes,
                    std::vector<u8> mask);
// A real backing read. For uploads, inspect the bytes copied, not a second read of RAM.
void WitnessRead(u64 begin, u64 size, const u8* copied = nullptr) noexcept;
u64 LandInline(Tegra::MemoryManager& memory, u64 gpu, u64 size, const u8* data) noexcept;
void LandMirror(u64 begin, u64 size) noexcept;
void LandTransfer(u64 begin, u64 size, const u64* differ, const u64* changed,
                  const u8* predicted) noexcept;
void NoteTransfer(u64 begin, u64 size, const u8* predicted) noexcept;
void NoteSpan(u64 bytes, bool equal) noexcept;
void SetChunks(void (*chunks)(void*, u64, u64&), void* context,
               bool (*try_empty)(void*, u64)) noexcept;
void FeedStageCommit(Kind view) noexcept;
void FeedStagePop(Kind view) noexcept;
void FeedStageRetire(Kind view) noexcept;
void FeedLanding(Kind view, u64 image, u64 begin, u64 end) noexcept;
/// The fabric announced a CPU write over the range (no store published yet). `epoch`: a write
/// epoch opened (its writes are unseen: nothing resolves the mark but a later GPU write); else
/// a store's, resolved by that store's publication over its pages, on whichever thread it
/// comes (a collected store is published by the gather).
void FeedAnnounce(u64 device_addr, u64 size, bool epoch) noexcept;
/// The image's bytes over [begin, end) were uploaded from guest memory (the whole image, the
/// pages of a partial refresh, one layer): there it holds what guest memory holds, and stops
/// being a holder of content guest memory lacks. / ... over these ranges, offsets from
/// `image_begin`. (Not fed: sparse-layer and written-sparse uploads, async decodes and
/// unswizzles, a zero clear instead of an upload.)
void FeedImageUpload(u64 handle, u64 begin, u64 end) noexcept;
void FeedImageUploads(u64 handle, u64 image_begin,
                      std::span<const std::pair<u64, u64>> ranges) noexcept;
/// ... over these layers, each `layer_stride` guest bytes (the stride whole: a trimmed array's
/// top levels are claimed too, which only costs a predicted repair).
void FeedImageLayerUploads(u64 handle, u64 image_begin, u64 layer_stride,
                           std::span<const u32> layers) noexcept;
/// The buffer at `buffer_addr` uploads guest memory over these copies' destinations.
void FeedBufferUpload(u64 buffer_addr, std::span<const BufferCopy> copies) noexcept;
/// The device memory's page walk (device address -> host pointer, null where unmapped), for
/// the direct windows' accesses, which the capture names by host address. Set once.
void SetMemory(const u8* (*pointer)(void*, u64), void* context) noexcept;

/// Recording thread: a draw's or dispatch's descriptor accesses (the census's capture, taken
/// when it is attached to the command). Each read through a buffer copy or an image runs the
/// link rule over the views of the other kind it meets (a first read seeds), then counts the
/// repair it would need (Used). Writes are fed where they are accepted. What the directory
/// says of each read's bytes then is left in the capture (Capture::dir) for the census's
/// worker, which holds it against the oracle when it replays the read (NoteCompared).
void FeedAccesses(DepCensus::Capture& capture) noexcept;

/// The census's worker compared the oracle's newest writer of a cell a captured read met with
/// the directory's piece for it (design-2Cb section 6a).
enum class Compared : u8 {
    Agree,           ///< guest memory wrote last, and the directory names no GPU writer
    AgreeGpu,        ///< a GPU view wrote last; the entry names it, and the holders match
    Settled,         ///< a GPU writer and no GPU entry, and guest memory holds the content
    Announced,       ///< they differ, and the entry is marked announced (counts as a
                     ///< disagreement: coh_dir_disagree)
    Unordered,       ///< they differ, and the entry is marked unordered (coh_dir_disagree)
    Unjudged,        ///< a GPU writer guest memory lacks, read through a view the feed did not
                     ///< know (coh_dir_disagree)
    Miss,            ///< a GPU writer guest memory lacks, and no entry (coh_dir_miss)
    DisagreeKind,    ///< another kind of writer than the oracle's (coh_dir_disagree, all four)
    DisagreeWriter,  ///< the same kind, another image
    DisagreeHolder,  ///< the read's view: a holder by the directory, stale by the oracle, or the
                     ///< other way round
    DisagreeSettled, ///< guest memory holds the content by one of the two only
    SuppressedEpoch, ///< a stale view a repair serves, and the entry's write-epoch mark alone
                     ///< withholds the prediction (the CPU may have written the bytes unseen;
                     ///< counted on its own, no disagreement: the settlement before an epoch
                     ///< ends this state)
    SuppressedStore, ///< ... a store's announce withholds it (coh_dir_disagree: the store's
                     ///< publication should have resolved the mark or taken the bytes)
    SuppressedUnordered, ///< ... the unordered mark does (coh_dir_disagree)
    Skipped,         ///< not compared: a read the oracle itself holds as of unproven extent
    Count,
};
void NoteCompared(Compared outcome) noexcept;
/// The census's worker replays a captured read through the image `image` over device bytes
/// [begin, end); `handovers`: the capture's count (Capture::dir_handovers). `outcome`: what
/// the comparison made of it; Compared::Count: read, not judged. Held against the hand-overs
/// that took effect (or were skipped by the fault class) before the read: each one is then
/// read through its successor and judged, read only, or never read (the dump).
void NoteSuccessorRead(u64 image, u64 begin, u64 end, u32 handovers, Compared outcome) noexcept;

// EDEN_NX2_COH_WITNESS (design-witness.md): the renderer binds a witness row per operation.
// Its hook is called at the end of FeedAccesses with the capture (the candidates are in it):
// it writes them into the row and names the row in the capture (Capture::witness_id).
using WitnessHook = void (*)(DepCensus::Capture&) noexcept;
void SetWitnessHook(WitnessHook hook) noexcept;
/// A witness hook is set (the census's worker parks the cells it leaves unchecked).
[[nodiscard]] bool WitnessOn() noexcept;
/// What became of a cell of a guessed access that lies past the image the base lies in.
enum class Witness : u8 {
    Parked,     ///< kept until the operation's row is read
    Clear,      ///< no load, store or atomic of the operation met its candidate interval
    ClearIdle,  ///< ... of them: the operation did not access the binding at all
    ReadOk,     ///< a load did, and the view read held the newest content (or guest memory
                ///< did: an upload's business)
    ReadUnder,  ///< a load did, of a GPU writer's bytes neither the view nor guest memory
                ///< held: a read past the reach rule (an executed conflict)
    WriteUnder, ///< a store or atomic did: a write past the reach rule (an executed conflict)
    Overflow,   ///< a hit in the slot that holds the hull of several candidates: not resolved
    RoutedMaybe, ///< no marked interval, but the envelope of the binding's routed accesses
                 ///< meets the candidate: not resolved
    Unobserved, ///< no row for the operation, or no candidate interval over the cell
    UnobservedNoRow,       ///< ... of them: the operation's capture named no row
    UnobservedNotStorage,  ///< ... the access is no storage buffer binding of a known stage
    UnobservedNoCandidate, ///< ... no candidate interval of the access lies over the cell
    // Per row and binding with a control interval (the image the base lies in):
    ControlHit,    ///< a load or store of the operation met it: the marks work
    ControlIdle,   ///< none did, and the operation loaded and stored nothing through the binding
    ControlMissed, ///< none did although the binding was loaded from or stored to: accesses
                   ///< outside the base's image only, or marks that do not work
    // Of the cells the comparison counted as skipped (Compared::Skipped, once per cell and
    // write): what the witness said of that read. The rest of them had no row back at
    // shutdown (the dump: witness_skipped_pending).
    SkippedClear,     ///< clear: the read did not touch the cell
    SkippedHit,       ///< a load or store did, and it was judged (ReadOk, ReadUnder, WriteUnder)
    SkippedNoVerdict, ///< not parked (unobserved), an overflow, or a routed envelope's maybe
    ParkedPartial, ///< parked cells whose bytes no candidate interval covers whole (it only
                   ///< meets them: a misplaced candidate window)
    RoutedRows, ///< rows in which a routed access widened an envelope
    Rows,       ///< rows read back and handed to the worker
    Count,
};
void NoteWitness(Witness what) noexcept;

// The production feed (2C-c step 1): the same events from the funnels themselves, at points
// every fabric mode reaches. While the census feeds the directory (CohCensus::on) these only
// count what they see; without it they feed. Both sides are tallied per event class, by count
// and an order-free sum over the ranges; the dump lists them and how many classes differ
// (feed_diff). Each returns at once with the directory off.
[[gnu::noinline]] void ProdAnnounce(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void ProdRange(u8 view, u8 kind, bool certain, u64 device_addr,
                                 u64 size, u64 standalone, u64 registration = 0) noexcept;
void PrepareStores() noexcept;
#ifdef NX2_COH_MEASURE
void SignalFrame(u64 frame, bool complete=true) noexcept;
void SignalBufferMark(bool modified) noexcept;
void SignalHoldRange(u64 begin, u64 end, bool add, bool initialized) noexcept;
void SignalHoldDirty(u64 begin, u64 end, const std::atomic<u64>& generation, u64 before,
                     std::span<const std::pair<u64,u64>> marked) noexcept;
void SignalSkipped(u64 addr, u64 size) noexcept;
#endif
#ifdef NX2_COH_DIAG
void VerifySkipped(u64 begin, u64 size, bool batch = true) noexcept;
#endif
[[gnu::noinline]] void ProdStores(std::span<const std::pair<u64, std::size_t>> ranges,
                                  bool classified = false, u64 batch_seq = 0) noexcept;
[[gnu::noinline]] void ProdImageWrite(ImageSlot* slot, u64 handle, u64 device_addr, u64 size, u64 stamp,
                                      bool clear, bool defer = true) noexcept;
#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
void RecordImage(ImageSlot& slot, u64 stamp) noexcept;
#endif
// Inline at the cache site; preserve all materialisation/self-test exclusions.
// Direct dispatch can still observe its own pre-commit reads. It takes the
// deferred route even when the image is otherwise scalar.
[[nodiscard, gnu::always_inline]] inline bool PublishImage(ImageSlot* slot, u64 stamp,
                                                            bool defer) noexcept {
#if !defined(NX2_COH_LEGACY_IMAGES) && !defined(NX2_COH_MEASURE)
    if (defer || !slot || !(stamp >> 1) || Coh::image_exclusions.load(std::memory_order_relaxed) ||
        !slot->PublishWhole(stamp)) return false;
    image_fast.store(image_fast.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
    RecordImage(*slot, stamp);
#endif
    return true;
#else
    return false;
#endif
}
[[gnu::noinline]] void ProdUnmap(u64 device_addr, u64 size) noexcept;
/// A store section's end (2C-c point 1), under the page lock: a collected alias of a store that
/// happened, its exact bytes at the section's number ...
[[gnu::noinline]] void ProdCollected(u64 device_addr, u64 size, u64 seq) noexcept;
[[gnu::noinline]] void CollectedSpill(u64 extra) noexcept;
/// ... and an alias, marked or collected, of a section that stored nothing (a re-mark,
/// maintenance, a failed exclusive, a refused reservation): its announce is withdrawn.
[[gnu::noinline]] void ProdVoid(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void ProdBufferBorn(u64 handle, u64 device_addr, u64 size,
                                      bool host_only) noexcept;
[[gnu::noinline]] void ProdBufferDead(u64 handle) noexcept;
[[gnu::noinline]] ImageSlot* ProdImageBorn(u64 handle, u64 begin, u64 end, u64 stamp,
                                     bool scattered, u64 prefix = 0) noexcept;
[[gnu::noinline]] void ProdImageAlias(u64 handle, u64 other) noexcept;
[[gnu::noinline]] void ProdImageDead(u64 handle) noexcept;
[[gnu::noinline]] void ProdBufferLanding(u64 device_addr, u64 size) noexcept;

// EDEN_NX2_COH_DIR_TRACE=1 (with the census and the fabric on; diagnostic, functional runs):
// the stores nobody hears. At every present the pages that lie under an unsettled GPU-owned
// entry while a write epoch is open over them are armed with the hypervisor's first-access
// trace (as EDEN_NX2_PROV's read census arms pages): the page's next guest access faults
// once and is counted as a read or a write. Per present and page: a lower bound on the stores
// that "trapped while unsettled" would add (trace_* in the totals).
[[nodiscard]] bool TraceWanted() noexcept;
/// The core's hook (arms the pages on the rasterizer thread at discard and at present).
void SetTraceHook(void (*hook)(void*), void* context) noexcept;
void TraceNow() noexcept;
void TraceConfirmed(u64 begin, u64 end) noexcept;
void TraceConsumed(u64 page) noexcept;
void TracePresent() noexcept;
/// The device page runs to arm now (at most `max_pages` pages).
void TracePages(std::vector<std::pair<u64, u64>>& runs, u64 max_pages) noexcept;
/// The hook's bookkeeping: pages still armed when the next present came (never accessed),
/// pages armed now; and the fault handler's: an armed page's first access.
void NoteTraceUntouched(u64 pages) noexcept;
void NoteTraceArmed(u64 pages) noexcept;
void NoteTracedAccess(bool write) noexcept;

/// The counters since boot and the entries, to the log (the renderer's shutdown).
void Dump() noexcept;

// EDEN_NX2_COH_DIR_FAULT=<class>[:<n>] (with the directory and the census; diagnostic): every
// n-th event of the class is skipped (n: 1 unless given), to show that the comparison with the
// oracle catches it. stamp: an image write is not fed. seed: an entry is not made where a link
// forms or at the first demand. handover: a copy that would change an entry hands nothing over
// (copies whose source holds no entry there are no events of the class). cut: a published CPU
// store does not take its bytes. Counted: coh_dir_fault_fired. The boot self-test forces each class
// once and checks that the entries then lack what the event would have done.

/// Boot self-test of the log, the order rule, the entry structure and the events, on synthetic
/// addresses; leaves everything empty. Only with the switch on. Failures: coh_selftest_fail
/// and a log line.
void SelfTest() noexcept;

} // namespace VideoCommon::CohDir
