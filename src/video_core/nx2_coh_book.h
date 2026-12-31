// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <functional>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#ifdef __APPLE__
#include <pthread.h>
#endif
#include <span>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/smart_ptr/intrusive_ptr.hpp>

#include "common/common_types.h"
#include "video_core/nx2_coh_book_table.h"

/// The book: who has the newest bytes of each stretch of guest memory. Names like W1, K2 or 3.7e are its rules, from its design text
/// (RULES-BOOK) and a TLA+ model of it; neither is part of this source. It is the one owner of three facts: who holds the
/// newest bytes, which saves under way are newer than memory. It knows no cache, moves no
/// byte, waits for nothing and calls nobody: whoever asks gets a plan and carries it out.
///
/// An address is a place in the memory backing (an offset), never a device address.
/// Its lock is a leaf. It decides in every build. "Step 3" below: a book that only watches (`decides` false), as in the self-tests of a diagnosis build.
#ifdef __APPLE__
#include <arm_acle.h>
#include <os/lock.h>
#endif

namespace VideoCommon::CohBook {
/// A list for the length of one call, in memory that an earlier one left on this thread: the recorder asks the same small questions for each binding.
/// At most Spares of a type stay on a thread, none larger than Most. Nested ones each get their own. It is empty at first; never keep a reference to it.
template <class T>
class Lent : public std::vector<T> {
    static constexpr size_t Spares = 8, Most = 64 << 10;
    struct Shelf {
        std::array<std::vector<T>, Spares> lists;
        size_t count{};
    };
    static Shelf& Here() noexcept {
        static thread_local Shelf shelf;
        return shelf;
    }

public:
    Lent() noexcept {
        if (Shelf& shelf = Here(); shelf.count != 0) std::vector<T>::swap(shelf.lists[--shelf.count]);
    }
    ~Lent() {
        this->clear();
        if (Shelf& shelf = Here(); this->capacity() != 0 && this->capacity() * sizeof(T) <= Most && shelf.count < Spares) std::vector<T>::swap(shelf.lists[shelf.count++]);
    }
    Lent(const Lent&) = delete;
    Lent& operator=(const Lent&) = delete;
};

#ifdef NX2_COH_DIAG
inline constexpr bool Counting = true;
using Tally = std::atomic<u64>;
#else
/// The normal build with the book counts nothing: what only the log reads is written the same way in both forms, and is nothing here.
/// What a rule reads (Counts::walked, folds, lost_bytes; the lock's waiters) is no Tally.
inline constexpr bool Counting = false;
// Do not return a made-up value from updates. A limit or decision based on
// one (e.g. counter++ < 32) must compile only where the counter is real.
struct Tally {
    constexpr Tally(u64 = 0) noexcept {}
    constexpr void operator++() noexcept {}
    constexpr void operator++(int) noexcept {}
    constexpr void operator+=(u64) noexcept {}
    constexpr void operator-=(u64) noexcept {}
    constexpr void operator=(u64) noexcept {}
    constexpr operator u64() const noexcept { return 0; }
    constexpr u64 load(std::memory_order = std::memory_order_relaxed) const noexcept { return 0; }
    constexpr void store(u64, std::memory_order = std::memory_order_relaxed) noexcept {}
    constexpr void fetch_add(u64, std::memory_order = std::memory_order_relaxed) noexcept {}
};
#endif

/// An entry (image, buffer copy, shader, query result) or a save under way. Never used again. 0: memory.
using Name = u64;
/// Name and edge: an entry that shows a place twice has two edges there. `hold` contains these.
using Key = u64;
constexpr Name Memory = 0;
/// In `hold`, alone: nobody the book can name has the newest bytes. It comes from step 3: that lets the
/// last holder go, or the chip wrote through a view that lacked the bytes before. Never memory instead: a page would open, and
/// the next one to load would count as clean. It ends with the next store (W1) or sure write (W2) there.
constexpr Name Lost = ~u64{0xff};

enum class Kind : u8 { Memory, Image, Buffer, Shader, Query, Save, Lost, Count };

struct Range {
    u64 lo{}, hi{};
};
/// A part of an entry's place. The entry's owner keeps them and gives them with every call; the book keeps only how many bytes
/// they are together. Two parts over the same bytes have different edges, and a part keeps its edge as long as it stays.
struct Part {
    u64 lo{}, hi{};
    u32 edge{};
    bool operator==(const Part&) const = default;
};
using Reach = std::span<const Part>;
/// Edges for the parts from `first_new` on, which have none yet.
void GiveEdges(std::span<Part> parts, size_t first_new = 0);

/// One pending copy into a buffer. Feed resolves the report's original place and
/// the destination edge. The book fills `mask` (bit per byte) and `held` (diagnosis).
struct ReportCopy {
    u64 device, handle;
    Name report;
    u32 size;
    u32 mask{};
    u64 place{};
    Key target{};
    Name save{};
    bool held{};
};

/// Bytes of `from` go to `to`, at the same places.
struct Move {
    Key from{}, to{};
    u64 lo{}, hi{};
    Key refused{}; ///< F: the mute sole holder; `from` is the fallback, not today's newest
};
/// What one accepted operation wrote through one view, in the order of writing.
struct Output {
    Name view{};
    Reach reach;
    bool covers{}; ///< Surely all of the reach (W2), else W3
    bool guessed{};
};

// A repeated physical place can be written through two distinct edges of
// one output. Only a single key can skip both the before-image and W4.
inline bool SeveralKeys(std::span<const Output> outputs) noexcept {
    if (outputs.size() != 1) return !outputs.empty();
    const Reach reach = outputs.front().reach;
    for (const Part& p : reach) if (p.edge != reach.front().edge) return true;
    return false;
}

/// W4 in one step of the book: which outputs still held a piece at the acceptance. Its room is taken before the book's lock, none under it.
struct MergeMembers {
    static constexpr size_t Most = 4096;
    struct Member {
        Key key{};
        u64 lo{}, hi{};
    };
    MergeMembers() { all.reserve(Most); }
    void Add(Key key, u64 lo, u64 hi) noexcept {
        if (all.size() == all.capacity()) overflow = true;
        else all.push_back({key, lo, hi});
    }
    std::vector<Member> all; ///< By place, of one place in the order of writing
    bool overflow{};
};

/// A few keys side by side. The order says nothing in `hold`; in `due` the oldest is first.
struct Keys {
    static constexpr u32 Room = 6;
    // A seventh simultaneous reader cannot evict a busy key: only then it spills,
    // never at the expense of another holder or a save. (Step 3 leaves him out.)
    boost::container::small_vector<Key, 3> key{Key{0}}; ///< (three lie in the stretch itself, so with its node it is just one line: Table)
    u32 count{};
    [[nodiscard]] bool Has(Key k) const noexcept;
    void Drop(Key k) noexcept;
    bool operator==(const Keys&) const noexcept;
    [[nodiscard]] const Key* begin() const noexcept { return key.data(); }
    [[nodiscard]] const Key* end() const noexcept { return key.data() + count; }
};
/// O9: one ordered list. Only a stretch with more than Inline live saves spills.
struct Dues {
    static constexpr size_t Inline = 6;
    boost::container::small_vector<Key, 1> key;
    [[nodiscard]] bool Has(Key k) const noexcept;
    void Drop(Key k);
    bool operator==(const Dues& other) const { return key == other.key; }
    [[nodiscard]] auto begin() const noexcept { return key.begin(); }
    [[nodiscard]] auto end() const noexcept { return key.end(); }
    [[nodiscard]] auto size() const noexcept { return key.size(); }
};
struct Motif;
void intrusive_ptr_add_ref(Motif*) noexcept;
void intrusive_ptr_release(Motif*) noexcept;
/// The longest range that says one thing; its first byte is the map's key.
struct Stretch {
    u64 end{};
    Keys hold; ///< Whose bytes are the newest. Never empty
    Dues due;  ///< Saves under way that are newer than memory
    /// None: every byte of it says hold and due. Else it is a band: byte x says what the run at (x - band->phase) mod pitch says, gaps (memory alone) included, and
    /// hold and due here are empty. Shared (Motif::uses), so a cut at any byte only copies the pointer.
    boost::intrusive_ptr<Motif> band;
    [[nodiscard]] bool Same(const Stretch&) const noexcept;
};

/// One period of a band. The runs lie side by side from 0 to `pitch`; `end` is inside the period.
struct Motif {
    static constexpr size_t Most = 64;
    u64 pitch{}, phase{};
    std::vector<Stretch> runs;
    u32 uses{}; ///< Changed in place only where one entry alone has it. Under the book's lock only: nobody outside it ever holds a band
};
inline void intrusive_ptr_add_ref(Motif* m) noexcept { ++m->uses; }
inline void intrusive_ptr_release(Motif* m) noexcept {
    if (--m->uses == 0) delete m;
}
/// The bytes [from, to) of every period, for sums: Bytes(a, b) of them lie in [a, b).
struct Every {
    u64 phase{}, pitch{}, from{}, to{};
    [[nodiscard]] u64 Before(u64 x) const noexcept {
        const u64 y = x + pitch - phase, in = y % pitch;
        return y / pitch * (to - from) + (in <= from ? 0 : in >= to ? to - from : in - from);
    }
    [[nodiscard]] u64 Bytes(u64 a, u64 b) const noexcept { return Before(b) - Before(a); }
};

/// What a snapshot of memory's bytes [begin, end) rests on: where the buffer copy lacked them. The others the copy has as well, so each store there is told, and
/// raises the book's numbers (`gained`). Only `lacked` has to be compared before the snapshot is bound again. Belongs to the snapshot's slot; the numbers are the book's.
/// Rules 3.9b. It rests on W1, every store is told, and on this: who makes one waits first for the window writes accepted in its range, and
/// no new device address is mapped to this memory while such a write is under way.
struct SnapshotProof {
    Name name{}; ///< 0: there is none
    u64 placement{}, sum{};
    std::vector<std::pair<u64, u64>> blocks; ///< Of each part, inclusive
    std::vector<std::pair<u32, u32>> lacked; ///< Offsets from `begin`, rising
};

struct Counts {
    u64 takes, clean, moves, moved_bytes; // T
    u64 guessed_shader, guessed_shader_bytes, spill_holders, max_holders, blocked_save, blocked_guess, blocked_image, blocked_buffer, blocked_other;
    u64 guessed_skipped, unknown_value, merge_before, merge_after, refused_gone, refused_writer, instead_changed, instead_by_one, instead_by_one_bytes, refused_output_bytes, report_due, open_reports; // 4b
    u64 stores, unheard, writes, sure, alone, left, left_bytes; // W1 (unheard: by a page's mark alone), W3, W2; written without the book; W3 where the view held nothing
    u64 both, both_left, unmerged_bytes; // W4; step 3: nobody merged, so nobody has all of it
    u64 saves, landings, overtaken, overtaken_bytes, seventh_save, seventh_holder, all_busy, no_room; // S, L, O (all_busy: T could not enter v, as F)
    u64 opened, refused_open, given_away; // P, M
    u64 ghosts, ended, left_behind; // G; left_behind: it went and was still named somewhere (its owner forgot a part)
    u64 lost, lost_bytes, untaken_bytes; // step 3: the last newest bytes were destroyed; written through a view that lacked them
    u64 against, against_bytes; // a copy brought older bytes
    u64 thinned, thinned_bytes, repeated, most, walked, longest, longest_lo, longest_hi, over_crowded;
    u64 longest_hold, breaths; // stretches in one hold of the lock; how often a walk let others in between
    u64 hold_max_ns, holds_over_100us; // real acquisitions, not checkpoints inside a hold; of one in 256
    u64 room_passes, room_joined, room_lost_bytes; // the limit acted
    u32 longest_event; // what the caller called it (t_event)
    u64 kept_shader, kept_report; // by a planted fault: strikes that did not reach one
    u64 bands, rows_joined, rows_split;
    u64 due_most, due_extra_bytes, due_image_bytes, due_buffer_bytes, due_report_bytes;
    u64 inks_reused, mixed_named, mixed_taken, mixed_folded, mixed_written;
#ifdef NX2_COH_DIAG
    u64 notes_none, notes_none_pushed; // notes "nothing owed" set; ... over another view's mark or note
    u64 held_passed; // stretches a Take left as they were, without a copy
    u64 passed, pass_stored, pass_looked, pass_wrong; // named pages a Take passed over by their mark; marked, but a store had come; of the passed one in PassLook looked at; ... and it lacked a byte
    u64 lacks_more, lacks_less, lacks_blocks, lacks_elsewhere; // changes of `lacking`, by stretch; the blocks they lay over; memory lost a byte on another thread than the one that asks MayWindow: 0 expected (diagnosis)
#endif
    u64 inked, looked_again, masks, folds, no_mask_room; // stores that left a bit and took no lock; ... and whose page changed meanwhile; pages that got a holder's name; ... and lost it again; no room for bits
};

/// Whoever calls says what it is, for the longest walk.
inline constinit thread_local u32 t_event = 0;

class View;
class BoundProofs;
class Book {
public:
#ifdef NX2_COH_DIAG
    static inline std::atomic<u64> any_loss{}; ///< Counted only: losses of all views
#endif
private:
    friend class View;
    friend class BoundProofs;
public:
    /// `pages`: of the backing, for the marks that let a store pass (Stored). 0: without marks.
    explicit Book(u64 pages = 0, u32 page_bits = 12);
    ~Book();
    /// A mark table failed to allocate in the nonthrowing memory callback. Refuse GPU startup.
    [[nodiscard]] u64 MissingMarkBytes() const noexcept;
    Book(const Book&) = delete;
    Book& operator=(const Book&) = delete;

    /// E: it holds nothing yet. `size`: the bytes of all its parts.
    [[nodiscard]] Name Enter(Kind kind, u64 size);
    /// M: it leaves `lost` and has `size` bytes from here on. What it holds alone there is saved before (SoleIn), else it is lost.
    void MovePlace(Name v, Reach lost, u64 size);

    /// Borrowed from a stable slot until the full name changes (EndName). No handle or mapping lookup at a use.
    [[nodiscard]] View Borrow(Name v) const noexcept;
    /// Rules 3.7l. Rises at each step that changes who holds a byte of v and does not leave v alone on it: under the lock (Account), where v fetches
    /// what a store left (Share), and behind the bit of a store without the lock (losses).
    [[nodiscard]] u64 PartNumber(Name v) const noexcept;
    /// ... and with every byte v loses besides: one that it held through two edges was never its alone by PartNumber (all three only rise).
    [[nodiscard]] u64 LossNumber(Name v) const noexcept;
    /// By the recorder, behind an acceptance: is v the only holder of the reach, with no clear open and no save due there? Then a write into this part
    /// tells the book nothing new as long as the number stays (View::Sole). [a, b): device bytes of a buffer copy; or b = 0, a: part of an image (PartOf).
    bool KeepSole(Name v, u64 version, u64 a, u64 b, Reach reach);
    /// The same for less: does v hold every byte of the reach, whoever else does? Stands as long as v loses none (View::Holds). A target that is bound but not
    /// written stays shared, and every draw would walk all of it again.
    bool KeepHolds(Name v, u64 version, u64 a, u64 b, Reach reach);
    void ForgetHolds(Name v) noexcept; ///< The check found one wrong: none of v stands any more
    /// ENTRY publishes its buffer placement version in Set. Only a reach resolved under that version may be kept.
    void Placed(Name v, u64 version) noexcept;
    /// Under the buffer cache lock. The parts must be the exact device interval in this placement, without holes.
    struct MarkLoss {
        u64 trimmed{}; ///< Losses took only their own bytes out of the kept ranges (Trim)
        u64 full{};    ///< A copy had MostKept ranges: all of them went
        u64 changed{}, once{}, ranges{}, same{}; ///< Replacements after losses; one loss; ranges discarded then; this reach still marked
    };
    /// The number has risen since the ranges were kept: only the bytes that were lost go, if every loss since says where it was, and the rest is kept under the number read
    /// first. Else nothing is done here, and the next KeepMarked begins anew. `at(lo, hi, gone)`: gone(begin, end) for each device interval that shows these places.
    template <class At>
    void Trim(Name v, u64 version, At&& at, MarkLoss* count = nullptr) {
        Entry* const e = Find(v);
        if (!e || e->kept.name != v || e->kept.placement != version || e->kept.ranges.empty()) return;
        auto& kept = e->kept;
        const u64 losses = e->losses.load(std::memory_order_seq_cst); // BEFORE the words: a loss behind it is looked for the next time
        if (losses == kept.losses || losses - kept.losses > Entry::Words) return;
        std::array<Range, Entry::Words> gone;
        size_t all = 0;
        for (u64 n = kept.losses + 1; n <= losses; ++n) {
            const u64 word = e->where[n % Entry::Words].load(std::memory_order_seq_cst);
            if ((word ^ n) & Entry::NumberMask || !(word >> 24 & Entry::LengthMask)) return; // (not written yet, or it cannot say where)
            const u64 lo = word >> 36 << Entry::StepBits;
            gone[all++] = {lo, lo + ((word >> 24 & Entry::LengthMask) << Entry::StepBits)};
        }
        for (size_t i = 0; i < all; ++i) {
            at(gone[i].lo, gone[i].hi, [&](u64 begin, u64 end) {
                auto& ranges = kept.ranges;
                auto it = std::ranges::upper_bound(ranges, begin, {}, &Range::hi); // (the first that ends behind it)
                if (it != ranges.end() && it->lo < begin && it->hi > end) {
                    const u64 rest = std::exchange(it->hi, begin);
                    ranges.insert(std::next(it), {end, rest});
                    return;
                }
                if (it != ranges.end() && it->lo < begin) it->hi = begin, ++it;
                const auto first = it;
                while (it != ranges.end() && it->hi <= end) ++it;
                if (it != ranges.end() && it->lo < end) it->lo = end;
                ranges.erase(first, it);
            });
        }
        kept.losses = losses;
        if (count) ++count->trimmed;
    }
    [[nodiscard]] bool KeepMarked(Name v, u64 version, u64 begin, u64 end, Reach reach, MarkLoss* count = nullptr, bool looks = false);

    /// Quick way 1, for a drawing: v is the only holder of all of its place, so its write changes nothing. One word, no lease.
    [[nodiscard]] bool Alone(Name v) const noexcept;
    /// Quick way 2, before a Take: nothing to bring. The caller has the pages' lease, and none is opening.
    /// Both are looked at and accepted in one hold of both cache locks (order 4).
    [[nodiscard]] bool Clean(Name v) const noexcept;
    /// Quick way 3, `stale` by page (K2): v needs no Take there, for it holds every byte of these pages through this edge, and no
    /// clear is open on them. Without the lock. The parts of a reach where that is not said are put into `rest`, in whole pages where they can be.
    void Unmarked(Name v, Reach reach, std::vector<Part>& rest) const;
    /// The parts of a reach where memory may have bytes that v lacks: neither v's own mark is there, nor the note that nothing is owed. Only for who
    /// fetches memory's bytes and nothing else: the note does not say that v has them. Without the lock. Returns whether a note was used.
    bool Owed(Name v, Reach reach, std::vector<Part>& rest) const;
    /// For the check: pages of the reach that have v's note although memory holds a byte there that v lacks. (0; a store that is just
    /// taking the note back can show up once: ask again)
    [[nodiscard]] u64 OwedAllTheSame(Name v, Reach reach) const;
    /// The same for one part, k's: whether all of its pages say so.
    [[nodiscard]] bool AllMarked(Key k, u64 lo, u64 hi) const noexcept;
    /// ... said for the pages of the reach that v's place covers wholly, where it is so. By the recorder, after a Take.
    void MarkPages(Name v, Reach reach);
    /// In a page's one slot, beside a key: "of what this view lacks here memory has nothing". MarkPages sets it, first
    /// said, then looked. It is taken back in one place, Account: after any change that leaves memory (or the view itself) among the holders of a
    /// byte there, whoever's it is; and by a store that leaves bits. Never equal to a key, so no reader of the marks takes it for "has all of it".
    static constexpr Key NothingOwed = u64{1} << 63;
    /// T: what v lacks in the reach, and it holds that from here on: the bytes are read after this. v and its sources are not
    /// forgotten until EndOperation. Returns the bytes v could not be entered for (no room, F): it lacks them still.
    /// @pre The pages are closed.
    // 3.7c: once the store bits have been taken, unwinding a half-built plan
    // cannot reconstruct them. No exception may escape this transition.
    u64 Take(Name v, Reach reach, std::vector<Move>& plan, bool memory_only = false) noexcept;
#ifndef NX2_COH_DIAG
    static constexpr bool decides = true;
#else
    bool decides{}; ///< The book of a session (nx2_book_door.h), not that of a self-test: where the last holder goes memory holds (M, G). Set once, before anybody asks
#endif
    void Value(Name report, Name save);
    void Provisional(Name save, u64 lo, u64 hi);
    /// Before the first Take of an operation: all of its views at once, clean or not. None of them is forgotten until EndOperation.
    void JoinOperation(std::span<const Name> views);
    /// Whether v has every byte there (memory or others may have them too). For the short way (3.8a) asked behind JoinOperation.
    [[nodiscard]] bool HoldsAll(Name v, Reach reach) const noexcept;
    /// Rules 3.8b. Whether memory has a byte there that v lacks: a read that is only guessed would get these (T), and no others. Else `elsewhere`: how many bytes only
    /// others have.
    [[nodiscard]] bool MemoryAhead(Name v, Reach reach, u64& elsewhere) const noexcept;
    void EndOperation() noexcept;
    /// F: a planned move was not made.
    void Refused(const Move& move) noexcept;
    /// F, at the acceptance: the writer lacked these bytes because nobody could bring them. Where one of `were`, all of whom
    /// were refused, still has them, the writer is the only holder from here on (3.7x). Where none has nothing changes: something newer came, or all of
    /// them were saves that have landed. Returns the bytes.
    u64 Instead(const Keys& were, Key writer, u64 lo, u64 hi);

    /// W1: memory has the newest bytes. Under the stripe in which they were written. Where nobody else has or had anything on
    /// the pages it looks at one word and takes no lock, and where only one view has the page it leaves its bits there (see `words`).
    void Stored(u64 lo, u64 hi);
    /// W2: v covers the reach for sure, a drawing, a copy or a query result (Q: with Save after it).
    void Covered(Name v, Reach reach);
    /// W3: v may have written there: only where it holds the bytes.
    void Written(Name v, Reach reach);
    /// W2, W3 and W4 for all outputs of one operation: where several lie over each other it goes by who held the bytes BEFORE
    /// the operation. `merged`: each was taken before, and the last one got what only the others were given: it holds.
    /// Not `merged` (step 3): nobody took or merged anything. A write into bytes its view lacks, or of two views, leaves nobody.
    /// `members`: whose writes the merge behind the work has to put together, looked up in the very step that makes the last one the holder.
    /// `ends`: the operation is over with it (EndOperation), in the same hold. Returns whether that was done: a quiet one takes no lock.
    bool Accepted(std::span<const Output> outputs, bool merged, MergeMembers* members = nullptr, bool ends = false);
    /// S: a save of what v has and memory lacks, in `where` (the save's ticket keeps that). 0: there is nothing to save. A
    /// stretch with more than six saves spills without forgetting one. `beside`: also where another save has the bytes already (step 3).
    [[nodiscard]] Name Save(Name v, Reach reach, std::vector<Range>& where, bool beside = false);
    /// Q: a new query result covers the reach and is saved at once. Its name; `save`, `where` as from Save. ... and it ends, with its save.
    [[nodiscard]] Name Report(Reach reach, boost::container::small_vector<Range, 1>& where, Name& save);
    u64 ReportEnds(Name report, Reach reach, Name save, std::span<const Range> where); ///< Returns what its save still owed, as EndSave
    void ReportCopies(std::span<ReportCopy> copies) const noexcept;
    /// L: where its bytes go into memory, in [lo, hi). Under the stripe, up to Landed.
    void Landing(Name save, u64 lo, u64 hi, std::vector<Range>& where) const;
    void Landed(Name save, u64 lo, u64 hi);
    /// The save of a view ends that has no texel in these places, nor has any other (3.7e): nothing was brought there, and memory keeps its own. Only where no other save owes anything.
    /// For how many bytes memory is named now.
    u64 LandedWithout(Name save, std::span<const Range> places);
    /// Whether nothing of it is awaited any more: it can end.
    [[nodiscard]] bool Done(Name save) const noexcept;
    /// It ends. What only it held and never landed is lost.
    /// Returns the bytes it still owes: nobody landed them, and no newer store took them. 0 expected of whoever says that it has landed.
    u64 EndSave(Name save, std::span<const Range> where);

    /// P: whether memory has everything there, and nothing is on its way.
    [[nodiscard]] bool MayOpen(u64 lo, u64 hi) const noexcept;
    /// A window of memory itself, under the cache locks. Only a zero word or a zero of `lacking` can skip the look.
    /// For the RECORDER alone: the blocks are read one after the other without the lock. Nobody but the recorder takes a byte from memory, so while
    /// it asks they can only fall, and at the last one all of them are 0 together. Another thread would need the lock.
    /// `copy`: the first byte that blocks it has an unsaved buffer holder.
    [[nodiscard]] bool MayWindow(u64 lo, u64 hi, bool* copy = nullptr) const noexcept;
    /// The first half of that question: whether no block of the range lacks anything. No lock, no walk. False says nothing.
    [[nodiscard]] bool NothingLacks(u64 lo, u64 hi) const noexcept;
    /// The same within ONE block: one number, read once, so the yes was true at that moment for any thread, as behind the lock. Over several blocks: false.
    [[nodiscard]] bool BlockHasAll(u64 lo, u64 hi) const noexcept {
        return lo < hi && lo >> page_bits >> BlockBits == (hi - 1) >> page_bits >> BlockBits && NothingLacks(lo, hi);
    }
    /// L for a report: in one hold and without copies, which bytes of [lo, hi) (at most 16) still wait for `save`, and whether all of them only for newer ones.
    [[nodiscard]] u32 Permits(Name save, u64 lo, u64 hi, bool& newer) const noexcept;
    /// Blocks whose number is not the sum of their stretches. 0 expected.
    [[nodiscard]] u64 LackingWrong() const;
#ifdef NX2_COH_DIAG
    /// How often MayWindow was answered by the number, by Bare, by the walk with a yes and with a no.
    [[nodiscard]] std::array<u64, 4> WindowWays() const noexcept { return {by_number.load(), by_bare.load(), walk_yes.load(), walk_no.load()}; }
    /// The same question by the stretches alone; `steps`: how many it passed.
    [[nodiscard]] bool WindowByWalk(u64 lo, u64 hi, u64& steps) const noexcept;
#endif
    /// All of it in memory, no save in flight, and v lacks at least one byte.
    [[nodiscard]] bool StandsIn(Name v, Reach reach) const noexcept;
    /// Whether memory has the newest of every byte, and no clear is open there / whether a view of this kind has a byte memory lacks. Pages whose
    /// word is 0 are memory's alone (3.7i, A) and need no lock; `by_word`: all of them were. Only the others are looked at, in one hold.
    [[nodiscard]] bool MemoryHas(u64 lo, u64 hi, bool& by_word) const noexcept;
    [[nodiscard]] bool LackedBy(Kind kind, u64 lo, u64 hi, bool& by_word) const noexcept;
    /// ... whether memory lacks a byte that a buffer copy has, or that only saves have (`saves_only`: only the latter): its view has left, whichever kind it was.
    [[nodiscard]] bool OwedByCopy(u64 lo, u64 hi, bool saves_only = false) const noexcept;
    /// X: where v has bytes that memory lacks (`unsaved`: and no save has them either, and no clear is open), by part of the reach and rising in each. In one hold, no copies:
    /// `each` runs under the lock.
    void OnlyIn(Name v, Reach reach, bool unsaved, const std::function<void(size_t part, u64 lo, u64 hi)>& each) const noexcept;
    /// ... and if so, everybody else is struck in the same step. Under the stripe, after the last lease is given back.
    // B*: force_save models a save and returns the original decision. With keep_reports it is instead
    // F after a failed save: count bytes returned to memory, never pass a real save.
    [[nodiscard]] bool Open(u64 lo, u64 hi, u64* force_save = nullptr, bool keep_reports = false);
    /// A report and its save are the only non-memory keys allowed after P.
    [[nodiscard]] bool IsReport(Key key) const noexcept;
    /// Lost is no holder (Watch). Keep those earlier losses separate from a real breach of P.
    [[nodiscard]] u64 HeldAfterOpen(u64 lo, u64 hi, u64& already_lost) const;
    /// G: the ranges only v has, or where its clear is open. Empty: it can go.
    void SoleIn(Name v, Reach reach, std::vector<Range>& out) const;
    /// It is gone. What only it had is lost. `all`: its whole place.
    void Leave(Name v, Reach all);
    /// M: the backing was given away: a new place, with memory alone. No save of before may land there.
    void GivenAway(u64 lo, u64 hi);
    /// Between two operations: if the book has outgrown its limit, it forgets (O) until it is well below. What nobody else has cannot be forgotten and may keep it above:
    /// then it walks over all again only once the table has grown by a quarter, or a quarter of it can go. The stretches before and after; none: it did not walk.
    std::pair<size_t, size_t> KeepRoom(bool discard = false);

    /// What the program really did: bytes went from `from` (0: memory) to `to` (0: memory). `to` has what `from` had. A
    /// view that brings its newest bytes to memory (W1b) makes every save under way older than memory. `from` with its edge: a view
    /// that shows the place twice has the newest bytes at one of them only.
    void Copied(Key from, Name to, const Part& at);

    /// The ranges of the reach where v has not the newest bytes, at most `max`; their bytes, all of them. `nobodys`: how many of
    /// these nobody has.
    u64 Lacking(Name v, Reach reach, std::vector<Range>& out, size_t max, u64* nobodys = nullptr) const;
    /// For a load of all of the reach from memory, in one walk: does memory have something v lacks (`memory`); has v something memory lacks
    /// (`own`); is v without anything, or a clear open (`lacks`)? It ends where the first two are both said.
    struct Load {
        bool memory{}, own{}, lacks{};
#ifdef NX2_COH_DIAG
        enum class Fall { None, Changed, Landing, Moved } fall{};
        bool kept{};
#endif
    };
    [[nodiscard]] Load Loading(Name v, Reach reach) const;
    /// 3.8r: recorder under the texture cache lock, ALL mapped parts at this version.
    /// A negative answer speaks only of memory, not of what other views have.
    [[nodiscard]] Load KeepLoad(Name v, u64 version, Reach reach);
    /// ... and behind it: memory has something for v, but only where v alone has bytes too, so no load may come. That stands until memory gains a byte there or v loses one.
    void KeepLater(Name v, u64 version) noexcept;
    /// Fills the proof: what v lacks of the reach, and the numbers this was found under. As long as Stands says so v has lost none of the other bytes: whoever read
    /// those from memory behind this call would read the same ones there again. `version`: of v's place, taken together with `reach`.
    void Prove(Name v, u64 version, Reach reach, SnapshotProof& proof) const;
    [[nodiscard]] bool Stands(const SnapshotProof& proof, Name v, u64 version) const noexcept; ///< Without the lock
    /// For a view that a walk has just found to lack nothing: if it holds all of its place by the sums, `stale` goes off, and the store bits are looked at behind that in the
    /// same hold, as after a sure write. Else every use would walk it again for good. The walk is only the reason to ask. Whether it is clean now.
    bool LacksNothing(Name v) noexcept;

    // Step 3 only: what the rules before the book did and its own do not.
    /// v got the newest bytes, by a way its caller proves (a recorded constant filled in).
    void Joined(Name v, const Part& at);
    /// Other bytes went into v there, and nobody can say which.
    u64 Overwritten(Name v, Reach reach); ///< Bytes that lost their last holder here.
    /// The chip wrote, or may have written, into memory itself. `sure`: it covers.
    /// Whether memory had all of it before, and nothing was owed: a window is written only there.
    bool WindowWritten(u64 lo, u64 hi, bool sure);
    /// A page is open to the game although the book says no. Returns the bytes that are lost by it.
    u64 ForcedOpen(u64 lo, u64 hi);
    /// The page is open to the game: what memory has, only memory has from now on. How many bytes had another holder.
    u64 StrikeOpen(u64 lo, u64 hi);

    struct Piece {
        u64 lo{}, hi{};
        Stretch what;
    };
    /// At most `max` stretches of a range, clipped.
    void Look(u64 lo, u64 hi, std::vector<Piece>& out, size_t max) const;
    [[nodiscard]] Counts Read() const noexcept;
    /// X: bytes neither memory nor a save has. An upper bound until the store bits of memory are folded in.
    [[nodiscard]] u64 Unsafe() const noexcept;
    /// Changes whenever something begins or ends that can make a view a holder. The same number before and after a store was told, and
    /// nobody Entering: nobody came in between.
    [[nodiscard]] u64 Entries() const noexcept {
        return entries.load(std::memory_order_seq_cst);
    }
    [[nodiscard]] static constexpr bool Entering(u64 entries) noexcept { return (entries & (EntryOver - 1)) != 0; }
    /// Whether a store there would take the lock.
    [[nodiscard]] bool Marked(u64 lo, u64 hi) const noexcept;
    /// Nobody but memory stands on the page of the backing at `at`, by its mark: a store into it has nobody to strike. Asked behind its bytes and a full
    /// fence. The same word that Stored asks for a store within one page.
    [[nodiscard]] bool Unheard(u64 at) const noexcept {
        return words && at >> page_bits < pages && words[at >> page_bits].load(std::memory_order_seq_cst) == NoStretch;
    }
    /// Whoever keeps a page closed for those who stand on it wants to know when the last one has gone. True: somebody stands there (a view, a
    /// save, a clear), and the book will say once when one of them goes (Emptied). False: nobody does; what is Lost needs no closed page.
    [[nodiscard]] bool Watch(u64 page);
    /// The watched pages from which somebody went since, each once. Whether it was the last one Watch says.
    [[nodiscard]] std::vector<u64> Emptied();
    /// Bytes nobody has (Lost), now.
    [[nodiscard]] u64 Nobodys() const noexcept;
    [[nodiscard]] u64 Bytes() const noexcept;
    [[nodiscard]] size_t Stretches() const noexcept;
    /// Every stretch, sum, flag and mark against each other. For tests: it walks everything.
    [[nodiscard]] bool Sound() const;

    [[nodiscard]] static constexpr bool IsSave(Key k) noexcept { return (k & 0xff) == SaveEdge; }
    [[nodiscard]] static constexpr Name NameOf(Key k) noexcept { return IsSave(k) ? k : k & ~u64{0xff}; }
    [[nodiscard]] static constexpr u32 EdgeOf(Key k) noexcept { return static_cast<u32>(k & 0xff); }
    [[nodiscard]] Kind KindOf(Name v) const noexcept;

    /// Stretches walked in one use: behind so many, everybody is forgotten where memory has the bytes, and they join. (Tests set it low.)
    size_t crowded = 1024;
    /// Stretches between checks for a waiter (a store). Every rule may be cut there: the
    /// callers' cache locks keep all but stores, landings and openings out, and those are as if they came before or after.
    u64 longest_hold = 256;
    /// What the stretches may take. Beyond it KeepRoom forgets.
    u64 limit = u64{64} << 20;
    /// KeepRoom's own, under the lock: the stretches after its last walk (0: none yet); where it reads on for what can go, and what it has found since the start of this round.
    size_t room_after{}, room_idle{};
    u64 room_at{};
    /// Planted faults (B1's tests and EDEN_NX2_BOOK_PLANT). Each breaks one sentence of the rules.
    enum class Plant : u8 { None, LandNewest, WriteAnywhere, StoreLeavesDue, OlderStays, ForgetBusy, NoEdge, SaveNoDue, OneOfBoth, StoreDeaf, ShaderDeaf, QueryDeaf, BothDeaf, MarkLate, InkDeaf, InkOnce, AloneFirst, BitsFirst, NameClears, CoverUnfolded, StaleLate, PartClears, ShareQuiet, AskBits, BitsOnly, FoldMemoryOnly, W3Wipes, MarkLooksFirst, MarkBeforeBits, MarkStays, MarkPart, SureNoLook, SureBlind, BlockStays, BlockFirst, BlockLooksFirst, BlockPassed, PassBlind, Count };
#ifdef NX2_COH_DIAG
    std::atomic<Plant> plant{};
#else
    struct {
        constexpr Plant load(std::memory_order = std::memory_order_relaxed) const noexcept { return Plant::None; }
        constexpr void operator=(Plant) noexcept {}
    } plant;
#endif

    static constexpr u64 SaveEdge = 0xff;

private:
    static constexpr u32 IndexBits = 20;

    /// Never freed and never moved: a flag may be read without the lock while its owner leaves.
    /// Whoever takes something from the entry says so in the flags, in one place (Renew); a store that leaves bits does it itself.
    /// The good news has two places: a Take of all of its place says "not stale", an acceptance says "alone", and after a sure write "not stale" (SayAlone).
    struct Entry {
        std::atomic<Name> name{};
        std::atomic<bool> stale{}; ///< Not: it holds all of its place, and no clear is open there
        std::atomic<bool> alone{}; ///< Only holder of all of its place, and no clear is open there
        std::atomic<u64> losses{}, placement{}, parted{};
        std::atomic<u64> gone{}; ///< Rises where v loses a byte under the lock (Account) and `losses` does not say so: no buffer. `losses` + this: every loss of any view
        Kind kind{};
        bool report{}, known{};
        bool busy{};  ///< In an operation under way: not forgotten
        bool marked{}; ///< It has or had pages of its own (all_of)
        u64 size{};   ///< Bytes of its place, every part counted
        std::atomic<u64> held{}; ///< ... where it is in `hold`. Written under the lock; View::Newest reads it without
        u64 sole{};   ///< ... and nobody else is
        u64 owed{};   ///< Of a save: bytes where it is in `due`
        /// It wrote this part last, through this edge, and nothing came or went there since: writing it again changes nothing.
        Part written{};
        // The hull is only for invalidation. A fragmented repeat has to match every part,
        // never just the two ends. Account and MovePlace revoke the proof together with written.
        std::vector<Part> written_parts;
        std::vector<u32> chunks; ///< Where pages have its name (`words`)
        u32 pages{};             ///< ... how many

        // Queries and their saves need none of the buffer loss history or recorder proofs below.
        /// Where the last losses were, each in one word: its first place and its length in steps of 64 bytes, rounded outwards, and the low bits of its number. Length 0: it cannot say.
        static constexpr u64 Words = 16, StepBits = 6, NumberMask = (u64{1} << 24) - 1, LengthMask = (u64{1} << 12) - 1;
        std::array<std::atomic<u64>, Words> where{};
        /// By any thread, behind the bits, flags and marks: the number, then the word. Atomics only.
        void Lost(u64 lo, u64 hi) noexcept {
            const u64 n = losses.fetch_add(1, std::memory_order_seq_cst) + 1, first = lo >> StepBits, steps = ((hi - 1) >> StepBits) - first + 1;
            const bool says = lo < hi && steps <= LengthMask && first < u64{1} << 28;
            where[n % Words].store((says ? first << 36 | steps << 24 : 0) | (n & NumberMask), std::memory_order_seq_cst);
        }
        // Recorder only, under the buffer cache lock. Never read or reset by a store, unmap or slot recycler.
        struct {
            Name name{};
            u64 placement{}, losses{};
            std::vector<Range> ranges; ///< Disjoint device intervals in increasing order, at most MostKept
        } kept;
        static constexpr size_t MostKept = 512;
        // Recorder only, as kept. Keep the block list across misses until the placement changes.
        struct {
            Name name{};
            u64 placement{}, sum{};
            const std::atomic<u64>* gains{}; ///< Non-null only for a negative answer
            u64 losses{};                    ///< LossNumber before the look
            bool later{};                    ///< Not "memory has nothing for it", but KeepLater
            std::vector<std::pair<u64, u64>> blocks; ///< Inclusive, sorted, disjoint
#ifdef NX2_COH_DIAG
            u64 landings{};
#endif
            u64 Sum(const std::atomic<u64>* counters) const noexcept {
                u64 total = 0;
                for (const auto& [first, last] : blocks)
                    for (u64 b = first; b <= last; ++b) total += counters[b].load(std::memory_order_acquire);
                return total;
            }
        } no_load;
        struct Sole {
            u64 a{}, b{}, number{};
            mutable u64 used{}; ///< The later, the higher (Parts::uses)
        };
        struct Parts {
            static constexpr size_t Most = 16; ///< Beyond it one whose number has moved goes, else the one unused for longest
            Name name{};
            u64 placement{};
            std::vector<Sole> parts; ///< Each with the number read before its look
            mutable u64 uses{};
            void Keep(Name v, u64 version, u64 a, u64 b, u64 number);
            [[nodiscard]] bool Stands(Name v, u64 version, u64 a, u64 b, u64 number) const noexcept;
        } soles, holds; ///< As `kept`: the recorder's alone. By PartNumber; by `gone` + `losses`
        mutable struct {
            u64 stamp{};
            size_t at{};
        } bound; ///< Where BoundProofs has it, for the operation `stamp`. The recorder's too
    };
    struct Held; ///< One hold of the lock after the other
    struct Enters; ///< A rule that can make a view a holder (Entries)
    [[nodiscard]] Entry* Find(Name v) const noexcept;
    [[nodiscard]] Name NewName(Kind kind, u64 size);
    void EndName(Entry& e) noexcept;
    using Iter = Table<Stretch>::iterator;
    static constexpr u64 RowPages = 4; ///< A row of the last blocks of a target, or of a linear image: 16 KB at most
    Iter WriteOut(Iter it);
    bool JoinLeft(Iter& it);
    void OneState(Iter it, u64 hi);
    struct Rows { u64 lo{}, width{}, pitch{}, count{}; };
    [[nodiscard]] bool Unname(Held& held, const Rows& rows, bool names);
    [[nodiscard]] bool AnyName(u64 lo, u64 hi) const noexcept;
    void Assemble(u64 lo, u64 hi, u64 pitch);
    template <class F> bool OverMotif(Held& held, Iter& it, u64 at, u64& end, const Rows* rows, F&& change);
    Iter Cut(u64 at);
    Iter Divide(Iter it, u64 at);
    template <class F> u64 Change(u64 lo, u64 hi, u64& left, F&& change);
    template <class F> bool ChangeOne(Held& held, u64 lo, u64 hi, F&& change);
    template <class F> u64 Over(Iter& it, u64 at, u64 hi, u64& left, F&& change);
    template <class F> size_t RowByRow(Held& held, Name v, Reach rows, F&& change, bool names);
    template <class F> size_t WalkRows(Held& held, Name v, Reach rows, F&& change, bool names = false);
    template <class F> void Walk(Held& held, u64 lo, u64 hi, F&& change);
    template <class F> void WalkParts(Held& held, Name v, Reach reach, F&& change);
    template <class F> void Visit(u64 lo, u64 hi, F&& look) const;
    template <class F> void VisitParts(Name v, Reach reach, F&& look) const;
    void Account(const Stretch* was, const Stretch& now, u64 lo, u64 hi, const Every* every = nullptr) noexcept;
    void Renew(Entry& e, bool took) noexcept;
    void SayAlone(Name v, bool sure) noexcept;
    void Mark(u64 lo, u64 hi) noexcept;
    void Unmark(u64 lo, u64 hi) noexcept;
    void OnlyHolder(Stretch& s, Key k) noexcept;
    [[nodiscard]] bool ReportKey(Key k) const noexcept;
    bool AddHolder(Stretch& s, Key k) noexcept;
    template <class Ranges>
    void AddSave(Stretch& s, Name save, Kind of, u64 a, u64 b, Ranges& where);
    void DropHolder(Stretch& s, Key k, u64 bytes) noexcept;
    void HolderGoes(Stretch& s, Key k, u64 bytes) noexcept;
    void StoredIn(Stretch& s) noexcept;
    bool Bare(u64 lo, u64 hi) const noexcept;
    bool AllInMemory(u64 lo, u64 hi, bool* copy = nullptr) const noexcept;
    void Busy(Name v);
    void NobodyBusy() noexcept; ///< Under the lock
    void Thin(const Held& held, Stretch& s, u64 bytes);
    void CoverParts(Held& held, Name v, Reach reach);
    Name SaveParts(Held& held, Name v, Reach reach, std::vector<Range>& where, bool beside);
    u64 EndSaveParts(Held& held, Name save, std::span<const Range> where);
    void LeaveParts(Held& held, Name v, Reach all);
    void WriteParts(Held& held, Name v, Reach reach, bool taken);
    void Together(Held& held, std::span<const Output> outputs, bool merged, std::vector<Range>& where, MergeMembers* members);
    bool LandIn(Stretch& s, Name save, u64 bytes) noexcept;
    void LoseRoom(Held& held, u64 enough);
    [[nodiscard]] u64 Room() const noexcept;

    // The words and bits of pages (nx2_coh_book_mask.inc)
    struct Ink;
    [[nodiscard]] static constexpr u32 WordOf(Key k) noexcept { return static_cast<u32>(k & ((u64{1} << (IndexBits + 8)) - 1)); }
    [[nodiscard]] Ink* InkOf(u64 page) const noexcept;
    void SetWord(u64 page, u32 word) noexcept;
    [[nodiscard]] bool LeaveBits(u32 word, u64 page, u64 lo, u64 hi) noexcept;
    void ClearBits(u64 lo, u64 hi) noexcept;
    [[nodiscard]] Key PageOwner(u64 page) const noexcept;
    [[nodiscard]] u64 FetchedHoles(const Entry& e) const;
    [[nodiscard]] Key Candidate(u64 page, bool& mixed) const noexcept;
    bool WriteMixed(Key k, u64 first, u64 last, bool sure);
    template <class F> void TakeBits(u64 page, F&& each, bool mixed = false) noexcept;
    static constexpr u64 PassLook = 64;
    [[nodiscard]] bool PassesOver(Key k, u64 page) noexcept;
    template <class F> void TakeAll(u64 first, u64 last, F&& each, bool fetched) noexcept;
    enum class Has : u8 { Alone, NotAlone, Not }; ///< What the bits say of the one a page names
    [[nodiscard]] Has InkRun(u64 at, u64& end) const noexcept;
    /// Whether the bits say of every byte that memory has it: a store left it, or who the page names has fetched it.
    [[nodiscard]] bool InkCovers(u64 lo, u64 hi) const noexcept;
    [[nodiscard]] bool OnlyMemory(u64 lo, u64 hi);
    void Share(u64 page, u64 lo, u64 hi) noexcept;
    void ClearShared(u64 first, u64 last, bool after_w3 = false) noexcept;
    [[nodiscard]] bool AnyInk(const Entry& e, bool shared_too = true) const noexcept;
    void Fold(u64 page);
    static constexpr u64 FoldWork = 64; ///< Stop between pages, not halfway through converting one page.
    u64 FoldSome(u64 lo, u64 hi);
    template <class Own, class Rest> void Split(Key k, u64 lo, u64 hi, Own&& own, Rest&& rest);
    void NamePages(Key k, u64 lo, u64 hi);
    [[nodiscard]] bool WordsSound() const;
    [[nodiscard]] u64 LackingSums() const; ///< LackingWrong, under the lock

    struct Mutex {
        std::atomic<u32> waiters{};
        using Clock = std::chrono::steady_clock;
        Clock::time_point since;
        u64 hold_max_ns{}, holds_over_100us{};
        std::atomic<u32> held{}; ///< Written under the lock. One hold of 256 is timed: the clock cost more than most holds do
#ifdef __APPLE__
        /// Whoever is awake takes it, and a waiter stays awake as long as the holder runs. A hold lasts about a microsecond, waking a thread five to
        /// ten: handing the lock to a sleeping one (the fair-share mutex of before) put everybody to sleep behind it. The system knows the holder
        /// and lends him the priority of those who wait: the fence thread and the landing run below the game's cores. Nobody has a right to be
        /// next, so a walk that lets others in between steps aside for them (StepAside). Measured on the host.
        static constexpr std::chrono::microseconds AsideFor{3};
        alignas(128) os_unfair_lock native = OS_UNFAIR_LOCK_INIT;
        alignas(128) char apart{};
#else
        std::mutex native;
#endif
        void lock() {
            ++waiters;
#ifdef __APPLE__
            os_unfair_lock_lock_with_flags(&native, OS_UNFAIR_LOCK_FLAG_ADAPTIVE_SPIN);
#else
            native.lock();
#endif
            const u32 now = held.load(std::memory_order_relaxed) + 1;
            held.store(now, std::memory_order_relaxed);
            if (Counting && (now & 255) == 0) since = Clock::now();
            --waiters;
        }
        void unlock() {
            if (Counting && (held.load(std::memory_order_relaxed) & 255) == 0) {
                const auto ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count());
                if (ns > hold_max_ns) hold_max_ns = ns;
                holds_over_100us += ns >= 100000;
            }
#ifdef __APPLE__
            os_unfair_lock_unlock(&native);
#else
            native.unlock();
#endif
        }
        /// Between two holds of one walk, without the lock: until one of those who wait has had it, at most AsideFor.
        void StepAside() const {
#ifdef __APPLE__
            const u32 mine = held.load(std::memory_order_relaxed);
            for (const auto end = Clock::now() + AsideFor; waiters.load(std::memory_order_relaxed) != 0 && held.load(std::memory_order_relaxed) == mine && Clock::now() < end;) __builtin_arm_isb(0xF);
#else
            std::this_thread::yield();
#endif
        }
    };
    mutable Mutex mutex;
    Table<Stretch> stretches; ///< What is not in it is memory's alone
    static constexpr size_t Chunk = 1024;
    std::array<std::atomic<Entry*>, (size_t{1} << IndexBits) / Chunk> chunks{};
    u32 made{1}; ///< Entries ever made; 0 is memory's
    std::deque<u32> free; ///< The one that has been free for longest is taken first: what somebody else has just given back is still in his core's cache
    std::vector<Name> busy;
    u64 births{};
    /// One for each page of the backing. NoStretch: none lies on it. A store writes its bytes, then reads the word; a Take
    /// writes the word, then reads the bytes. With a full fence between on both sides one of them sees the other: either the Take
    /// reads the store's bytes, or the store sees the word and strikes. So a store on a page without a stretch needs no lock.
    /// WordOf(k): k is the only view on this page, no save is due and no clear open. Memory may hold any part. Stored bits:
    /// those are memory's again. The stretch still names k for them: whoever reads or changes the page goes by the bits too
    /// (Visit, Fold). A second bit says that k has fetched them since: then both have them, until k is written. A store there needs
    /// no lock either. Else the stretches say it, under the lock; Hot: a store came there.
    static constexpr u32 NoStretch = 0, Stretches_ = 1, Hot = 2, Named = 256; ///< (from Named on: a name)
    std::unique_ptr<std::atomic<u32>[]> words;
    /// Number of words other than NoStretch in each BlockPages. Writers under the book lock,
    /// before the first nonzero word and after the return to zero. A zero proves a bare block.
    std::unique_ptr<std::atomic<u8>[]> nonempty;
    /// By block of BlockPages pages: how many bytes memory does not have for good (Lacks: it does not hold them, a save is due or a clear open there). The
    /// sum of what the stretches say, kept by Account alone, in the same hold of the lock. A bit of a named page is not in it: that can only give memory
    /// a byte, so it may be too high, never too low. 0 in every block of a range: memory has all of it (MayWindow), without the lock.
    std::unique_ptr<std::atomic<u32>[]> lacking;
    /// By block of BlockPages pages: how often memory came to have a byte there that some view may lack. Only ever rising, so equal sums mean equal numbers.
    std::unique_ptr<std::atomic<u64>[]> gained;
    [[nodiscard]] u64 Gains(const SnapshotProof& proof) const noexcept;
#ifdef NX2_COH_DIAG
    std::unique_ptr<std::atomic<u64>[]> landings; ///< ... of these by a save that landed, for the count of answers that fell
#endif
#ifdef NX2_COH_DIAG
    mutable std::atomic<u64> by_number{}, by_bare{}, walk_yes{}, walk_no{}; ///< What answered MayWindow
    mutable std::atomic<pthread_t> asker{}; ///< Who asked MayWindow last: the recorder. What its yes without the lock rests on is counted in Account
#endif
    std::unique_ptr<std::atomic<Ink*>[]> inks; ///< The bits, for every InkPages pages; made when needed, never freed before the book
    /// By page: the key that holds all of it; 0 says nothing. Derived from `hold` and the bits. Set under the lock by
    /// MarkPages, first the word and then the look; cleared by whoever takes a byte from the key (Account), by a store that leaves its bit
    /// (LeaveBits, after the bits). Fetched bits go only where the stretches name the key instead (W2, W3, Fold). It may be 0 too often, never a key too
    /// often: Take rests on it (PassesOver).
    std::atomic<bool> notes{}; ///< Some page had the note NothingOwed since the start
    std::unique_ptr<std::atomic<Key>[], decltype(&std::free)> all_of{nullptr, &std::free};
    /// By block of BlockPages pages, one bit a page. Under the book lock only. A set bit means the page may carry NothingOwed;
    /// only MarkPages can install it, while a store without the lock can only clear it.
    /// Account checks all_of itself and discards stale bits, never the other way round.
    std::unique_ptr<u64[]> note_pages;
    void ForgetPages(Key k, u64 lo, u64 hi) noexcept;
    /// By block of BlockPages pages: the key all of its page marks name; 0 says nothing. Derived from `all_of` alone, so that a binding
    /// of many megabytes is not asked page by page. Set by the walk that found the whole block marked (MarkedUntil), first the word and then
    /// the look; cleared by whoever changes a page mark, behind it, also where the page mark was gone already (somebody else
    /// may stand between his two writes). It may be 0 too often, never a key too often.
    static constexpr u64 BlockBits = 6, BlockPages = u64{1} << BlockBits;
    std::unique_ptr<std::atomic<Key>[], decltype(&std::free)> block_of{nullptr, &std::free};
    void ForgetBlock(u64 page) noexcept;
    void ForgetNotes(Name v, Reach reach) noexcept;
    /// The first page from `page` on that does not carry k's mark, or `last`.
    [[nodiscard]] u64 MarkedUntil(Key k, u64 page, u64 last) const noexcept;
    /// Under one hold, look(stretch) for what lies on the pages of [lo, hi) whose word is not 0, until it says false. No such page: no lock, true.
    template <class F> bool VisitHeld(u64 lo, u64 hi, F&& look) const;
    [[nodiscard]] bool AllMarked(Name v, Reach reach) const noexcept;
    std::unique_ptr<bool[]> watched; ///< Pages of which it is to be said when somebody goes (Watch). Under the lock
    u64 watching{};                  ///< ... how many
    std::vector<u64> emptied;
    std::unique_ptr<std::atomic<u16>[]> hot;   ///< ... how many of these pages are Hot. Under the lock
    static constexpr u64 InkPages = 64;
    static constexpr u32 MostInks = 512; ///< 32 MiB. Beyond it stores take the lock
    std::array<Ink*, MostInks> spare{}; ///< Retired after the last page folds. Reused only without a writer.
    u32 inks_made{}, idle{};
    const u64 pages;
    const u32 page_bits;
    static constexpr u64 EntryOver = 1 << 16;
    std::atomic<u64> entries{}; ///< How many are over, above how many are under way
    u64 unsaved{}, nobodys{};
    mutable Counts counts{};
    mutable Tally quick{}, unheard{}, inked{}, looked_again{}; ///< Writes and stores that needed no look into the book
};

/// A slot lives as long as its book. EndName revokes every borrow before the slot can be reused.
class View {
public:
    View() = default;
    [[nodiscard]] bool Live() const noexcept {
        return slot && slot->name.load(std::memory_order_acquire) == name;
    }
    [[nodiscard]] bool Clean() const noexcept {
        return Live() && !slot->stale.load(std::memory_order_acquire);
    }
    /// How many of its bytes are the newest, whoever else has them too: the sum Account keeps at each change, no row is looked at. A store that has only
    /// left its bit is not in it yet, so it may be too high; too low only by bytes memory has as well (FetchedHoles). All bits set: it lacks nothing, or nobody can say.
    [[nodiscard]] u64 Newest() const noexcept {
        return Live() && !Clean() ? slot->held.load(std::memory_order_relaxed) : ~u64{0};
    }
    [[nodiscard]] bool Alone() const noexcept {
        return Live() && slot->alone.load(std::memory_order_acquire);
    }
    /// A recorder copy of the mapping, not of its marks. A store need not invalidate it.
    [[nodiscard]] bool At(Name v, u64 version) const noexcept {
        return name == v && Live() && version == slot->placement.load(std::memory_order_acquire);
    }
    /// Under the texture cache lock. Only for a refresh or guess, never a real Take.
    [[nodiscard]] bool NoLoad() const noexcept {
        if (!Live()) return false;
        const auto& proof = slot->no_load;
        return proof.gains && !proof.later && proof.name == name && proof.placement == slot->placement.load(std::memory_order_acquire) &&
               proof.sum == proof.Sum(proof.gains);
    }
    /// Book::KeepLater still stands.
    [[nodiscard]] bool LoadLater() const noexcept {
        if (!Live()) return false;
        const auto& proof = slot->no_load;
        return proof.gains && proof.later && proof.name == name && proof.placement == slot->placement.load(std::memory_order_acquire) &&
               proof.losses == slot->parted.load() + slot->losses.load() + slot->gone.load() && proof.sum == proof.Sum(proof.gains);
    }
    /// K2 only: the view still holds these bytes. Its own writes may have changed them.
    [[nodiscard]] bool Kept(u64 begin, u64 end) const noexcept;
    /// Rules 3.7l: still the only holder of the part, by the number alone. No lock, nothing of the book is looked at.
    [[nodiscard]] bool Sole(u64 a, u64 b) const noexcept;
    /// ... still has every byte of the part (Book::KeepHolds). Others may have them too.
    [[nodiscard]] bool Holds(u64 a, u64 b) const noexcept;

private:
    friend class Book;
    friend class BoundProofs;
    View(Name v, const Book::Entry* e) : name{v}, slot{e} {}
    [[nodiscard]] bool KeptAt(u64 begin, u64 end, u64 placement, u64 losses) const noexcept;
    Name name{};
    const Book::Entry* slot{};
};

/// Rules 3.7h, the door without a walk. What the operation under way has bound of buffer copies: each different view once, with the placement and
/// the number of losses read BEFORE its bind proved the range. The door compares these once, behind the last Take. It says nothing of who holds a byte: a copy of the
/// book's own words, for this one operation, the recorder's alone. Whatever was not proved this way (a use nobody proved, a second range of a view under another
/// number, no walk over the vertex buffers) makes the door go the full way.
class BoundProofs {
public:
    enum class Door : u8 { Stands, NoBinds, Unproved, Moved, Placed, Count };
    /// Buffer::MarkUsage: a copy is used, whoever says so and why. Each one needs its Bound (`used`) or NotRead.
    void Used(u64 stamp) noexcept {
        Open(stamp);
        ++uses;
    }
    /// The bind asks before it uses the copy: is every byte of [begin, end) there, by the marks or by a kept range? Then the view stands here with what was read BEFORE.
    [[nodiscard]] bool Marked(u64 stamp, const View& view, u64 begin, u64 end);
    /// Its bind is through. `used`: it has just noted a use (Used); else it is a vertex buffer that stays bound.
    void Bound(u64 stamp, const View& view, u64 begin, u64 end, bool used) {
        if (used) ++settled;
        else Open(stamp);
        if (begin >= end || (last == view.name && last_begin <= begin && end <= last_end)) return;
        unproved |= !Marked(stamp, view, begin, end);
    }
    /// A use of which the door asks nothing: there is no copy, or the program never loads from it (P).
    void NotRead(u64 stamp) noexcept {
        Open(stamp);
        ++settled;
    }
    /// Every enabled vertex buffer has come by.
    void VerticesDone(u64 stamp) noexcept {
        Open(stamp);
        vertices = true;
    }
    [[nodiscard]] Door Ask(u64 stamp, bool draw) const noexcept;
    [[nodiscard]] size_t Views() const noexcept { return views.size(); }

private:
    struct Proof {
        View view;
        u64 placement{}, number{};
    };
    void Open(u64 stamp) noexcept {
        if (now == stamp) return;
        now = stamp;
        views.clear();
        last = last_begin = last_end = 0;
        uses = settled = 0;
        unproved = moved = vertices = false;
    }
    std::vector<Proof> views;
    Name last{}; ///< The view Marked has just said yes to, and of which range: Bound need not ask again
    u64 last_begin{}, last_end{}, now{}, uses{}, settled{};
    bool unproved{}, moved{}, vertices{};
};
inline BoundProofs bound_proofs;

/// On synthetic places. The number of checks that failed.
[[nodiscard]] u32 SelfTest(u32& checked);

} // namespace VideoCommon::CohBook

