// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/nx2_coh_book.h"
#include "video_core/nx2_coh_apart.h"

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <bit>
#include <cstdlib>
#include <optional>
#include <thread>
#include <utility>

namespace VideoCommon::CohBook {

bool Keys::Has(Key k) const noexcept {
    return std::find(begin(), end(), k) != end();
}
void Keys::Drop(Key k) noexcept {
    const auto last = std::remove(key.begin(), key.begin() + count, k);
    count = static_cast<u32>(last - key.begin());
}
bool Keys::operator==(const Keys& other) const noexcept {
    return std::equal(begin(), end(), other.begin(), other.end());
}
bool Dues::Has(Key k) const noexcept {
    return std::find(begin(), end(), k) != end();
}
void Dues::Drop(Key k) {
    if (const auto it = std::find(key.begin(), key.end(), k); it != key.end()) key.erase(it);
}
bool Stretch::Same(const Stretch& o) const noexcept {
    return !band && !o.band && hold == o.hold && due == o.due;
}

namespace {
/// What nobody but memory has, into a new stretch.
void FillOfMemory(Stretch& s, u64 end) {
    s.end = end;
    s.hold.count = 1; // (key 0 is memory)
}
Stretch OfMemory(u64 end) {
    Stretch s;
    FillOfMemory(s, end);
    return s;
}
bool IsPlain(const Stretch& s) {
    return !s.band && s.due.size() == 0 && s.hold.count == 1 && s.hold.key[0] == Memory;
}
u64 In(const Stretch& s, u64 at) {
    return (at + s.band->pitch - s.band->phase) % s.band->pitch;
}
const Stretch& RunAt(const Motif& m, u64 in) {
    for (const Stretch& run : m.runs) if (in < run.end) return run;
    return m.runs.back();
}
const Stretch& StateAt(const Stretch& s, u64 at) {
    return s.band ? RunAt(*s.band, In(s, at)) : s;
}
/// each(a, b, what it says) for the pieces of [lo, hi), which lies in the entry, until it says false.
template <class F>
bool Pieces(const Stretch& s, u64 lo, u64 hi, F&& each) {
    if (!s.band) return each(lo, hi, s);
    const auto& runs = s.band->runs;
    u64 in = In(s, lo);
    size_t n = 0;
    while (in >= runs[n].end) ++n;
    for (u64 at = lo; at < hi;) {
        const u64 stop = (std::min)(hi, at + runs[n].end - in);
        if (!each(at, stop, runs[n])) return false;
        at = stop, in = runs[n].end;
        if (++n == runs.size()) n = 0, in = 0;
    }
    return true;
}
/// The same for one period at most: enough to ask whether any byte says something.
template <class F>
bool Kinds(const Stretch& s, u64 lo, u64 hi, F&& each) {
    return Pieces(s, lo, s.band ? (std::min)(hi, lo + s.band->pitch) : hi, each);
}
/// `hold` is kept by number, so that equal ones look equal.
void Put(Keys& keys, Key k) {
    if (keys.count >= keys.key.size()) keys.key.resize(keys.count + 1);
    const auto at = std::lower_bound(keys.key.begin(), keys.key.begin() + keys.count, k);
    std::copy_backward(at, keys.key.begin() + keys.count, keys.key.begin() + keys.count + 1);
    *at = k;
    ++keys.count;
}
/// Memory does not have it for good (AllInMemory's test).
bool Lacks(const Stretch& s) {
    return !s.hold.Has(Memory) || s.due.size() != 0;
}
bool IsLost(const Stretch& s) {
    return s.hold.key[0] == Lost;
}
void LoseAll(Stretch& s) {
    s.hold.count = 1;
    s.hold.key[0] = Lost;
}
} // namespace

void GiveEdges(std::span<Part> parts, size_t first_new) {
    // By address and apart, as nearly always: then all is one edge.
    bool apart = true;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i >= first_new) parts[i].edge = 0;
        apart &= i == 0 || parts[i - 1].hi <= parts[i].lo;
    }
    if (apart) return;
    for (size_t i = first_new; i < parts.size(); ++i) {
        std::vector<bool> taken(Book::SaveEdge);
        for (size_t j = 0; j < i; ++j) {
            if (parts[j].lo < parts[i].hi && parts[i].lo < parts[j].hi) taken[parts[j].edge] = true;
        }
        const auto edge = std::ranges::find(taken, false); // (nobody shows a place 255 times)
        parts[i].edge = static_cast<u32>((std::min)(edge - taken.begin(), std::ptrdiff_t{Book::SaveEdge - 1}));
    }
}

/// Check at each work boundary. A walk alone keeps the lock; a waiting store gets a turn.
struct Book::Held {
    explicit Held(Book& book_) : book{book_}, lock{book_.mutex}, left{book_.longest_hold} {}
    ~Held() {
        book.counts.over_crowded += steps > book.crowded;
        book.counts.longest_hold = (std::max)(book.counts.longest_hold, steps - at_lock);
        if (steps <= book.counts.longest) return;
        book.counts.longest = steps;
        book.counts.longest_lo = lo;
        book.counts.longest_hi = hi;
        book.counts.longest_event = t_event;
    }
    void Breathe(u64 ink_work = 0) {
        work += ink_work;
        if (left && work < FoldWork) return;
        work = 0;
        left = book.longest_hold;
        if (!book.mutex.waiters.load()) return;
        book.counts.longest_hold = (std::max)(book.counts.longest_hold, steps - at_lock);
        at_lock = steps;
        ++book.counts.breaths;
        ++breaths;
        lock.unlock();
        book.mutex.StepAside();
        // A large plan belongs only to its caller. Grow it between holds so a store never
        // queues behind the copy of the preceding tens of thousands of moves.
        if (plan && plan->size() >= 2048 && plan->capacity() - plan->size() < 2048) plan->reserve(2 * plan->capacity());
        lock.lock();
    }
    Book& book;
    std::unique_lock<Mutex> lock;
    std::vector<Move>* plan{};
    /// Rows are counted when they are over: Thin asks what came before the row.
    void Row(u64 now) {
        if (now == row) return;
        steps += std::exchange(in_row, 0);
        row = now;
    }
    u64 row{}, in_row{}, asked{};
    u64 left, steps{}, at_lock{}, breaths{}, lo{}, hi{}, work{};
};

/// The bits of InkPages pages, one for each byte: set by stores without the lock; `shared`, by who fetched them, under it.
struct Book::Enters {
    explicit Enters(Book& book_) noexcept : book{book_} { book.entries += 1; }
    ~Enters() { book.entries += EntryOver - 1; }
    Book& book;
};

struct Book::Ink {
    std::atomic<u32> writers{}; ///< A store pins the table before checking its address. No waiting on either side.
    std::array<std::atomic<u64>, InkPages / 64> dirty{}; ///< Pages that have some
    std::atomic<u32> named{};                            ///< Pages with a name. Written under the lock
    std::array<std::atomic<u64>, InkPages> which{}; ///< ... which 64 bytes of the page
    std::array<std::atomic<u64>, InkPages * 64> bits{};
    std::array<u64, InkPages / 64> shared_pages{};
    std::array<u64, InkPages> shared_which{};
    std::array<u64, InkPages * 64> shared{};
    u64 mixed{}; ///< Pages named over more than one raw state; conservative until the page folds.

    // One publication order. A set shared bit never makes an unpublished store visible.
    // Only the book consumes. If a producer races the exchange, it either left bits for this
    // consumer or publishes the page again and rechecks the word and table.
    u64 Published(u64 in, bool take = false) noexcept {
        const u64 mask = u64{1} << in;
        if (!(dirty[0].load() & mask)) return 0;
        if (!take) return which[in].load();
        dirty[0].fetch_and(~mask);
        return which[in].exchange(0);
    }
};

Book::Book(u64 pages_, u32 page_bits_)
    : words{pages_ ? std::make_unique<std::atomic<u32>[]>(pages_) : nullptr}, inks{pages_ ? std::make_unique<std::atomic<Ink*>[]>(pages_ / InkPages + 1) : nullptr},
      watched{pages_ ? std::make_unique<bool[]>(pages_) : nullptr}, hot{pages_ ? std::make_unique<std::atomic<u16>[]>(pages_ / InkPages + 1) : nullptr}, pages{pages_}, page_bits{page_bits_} {
    static_assert(BlockPages == 64);
    if (pages_) note_pages = std::make_unique<u64[]>(pages_ / BlockPages + 1);
    if (pages_) nonempty = std::make_unique<std::atomic<u8>[]>(pages_ / BlockPages + 1);
    if (pages_) lacking = std::make_unique<std::atomic<u32>[]>(pages_ / BlockPages + 1);
    if (pages_) gained = std::make_unique<std::atomic<u64>[]>(pages_ / BlockPages + 1);
#ifdef NX2_COH_DIAG
    if (pages_) landings = std::make_unique<std::atomic<u64>[]>(pages_ / BlockPages + 1);
#endif
    if (pages_) all_of.reset(static_cast<std::atomic<Key>*>(std::calloc(pages_, sizeof(std::atomic<Key>)))); // (zero pages of the system: used only where buffer copies lie)
    if (pages_) block_of.reset(static_cast<std::atomic<Key>*>(std::calloc(pages_ / BlockPages + 1, sizeof(std::atomic<Key>))));
    if (!block_of) all_of.reset(); // the fast path needs both; never expose half of it
}
u64 Book::MissingMarkBytes() const noexcept {
    if (!pages) return 0;
    if (!block_of) return (pages / BlockPages + 1) * sizeof(std::atomic<Key>);
    return all_of ? 0 : pages * sizeof(std::atomic<Key>);
}
Book::~Book() {
    for (u64 i = 0; inks && i <= pages / InkPages; ++i) delete inks[i].load();
    for (u32 i = 0; i < idle; ++i) delete spare[i];
    for (auto& chunk : chunks) delete[] chunk.load();
}

Book::Entry* Book::Find(Name v) const noexcept {
    const size_t index = (v >> 8) & ((size_t{1} << IndexBits) - 1);
    Entry* const chunk = chunks[index / Chunk].load(std::memory_order_acquire);
    if (v == Memory || !chunk) return nullptr;
    Entry& e = chunk[index % Chunk];
    return e.name.load(std::memory_order_acquire) == NameOf(v) ? &e : nullptr;
}

Name Book::NewName(Kind kind, u64 size) {
    u32 index;
    if (!free.empty()) {
        index = free.front();
        free.pop_front();
        for (size_t i = 0; i < 2 && i < free.size(); ++i) { // a report takes two, and the next one comes microseconds later: by then they are here
            if (const Entry* const next = chunks[free[i] / Chunk].load(std::memory_order_relaxed)) {
                __builtin_prefetch(&next[free[i] % Chunk].name, 1);
                __builtin_prefetch(&next[free[i] % Chunk].size, 1);
            }
        }
    } else if (made < u32{1} << IndexBits) {
        index = made++;
    } else {
        ++counts.no_room;
        return Memory;
    }
    auto& chunk = chunks[index / Chunk];
    if (!chunk.load()) chunk.store(new Entry[Chunk], std::memory_order_release);
    Entry& e = chunk.load()[index % Chunk];
    const Name name = (++births << (IndexBits + 8)) | (u64{index} << 8) | (kind == Kind::Save ? SaveEdge : 0);
    e.kind = kind;
    e.known = e.marked = false; // (page marks carry the whole name: those of the slot's last view are nobody's)
    e.report = kind == Kind::Query;
    e.busy = false;
    e.size = size;
    e.held.store(0, std::memory_order_relaxed);
    e.sole = e.owed = 0;
    e.written = {};
    e.written_parts.clear();
    e.chunks.clear();
    e.pages = 0;
    e.stale = true;
    e.alone = false;
    e.name.store(name, std::memory_order_release);
    return name;
}

void Book::EndName(Entry& e) noexcept {
    const u32 index = static_cast<u32>((e.name.load() >> 8) & ((u64{1} << IndexBits) - 1));
    counts.left_behind += (e.held | e.owed) != 0;
    if (e.busy) std::erase(busy, e.name.load());
    for (const u32 chunk : std::exchange(e.chunks, {})) { // (its owner forgot a part)
        for (u64 page = u64{chunk} * InkPages; e.pages != 0 && page < (std::min)(pages, (u64{chunk} + 1) * InkPages); ++page) {
            if (words[page].load(std::memory_order_relaxed) >> 8 == index) Fold(page);
        }
    }
    e.name.store(0);
    e.alone = false;
    free.push_back(index);
}

/// The one place where an entry is told: `took`: bytes it had are gone, or a clear lies over them. It only takes away: the sums do
/// not know of a store that has just left its bits (see Take, SayAlone).
void Book::Renew(Entry& e, bool took) noexcept {
    if (took && !e.stale.load(std::memory_order_relaxed)) e.stale.store(true, std::memory_order_release);
    if (e.sole != e.size && e.alone.load(std::memory_order_relaxed)) e.alone.store(false, std::memory_order_release);
}
/// v's write is accepted: is it the only one now? Said first, then the bits are looked at: a store that left one before this either is
/// seen here, or takes "alone" back itself, after it. `sure` (W2): it may have given v the last bytes it lacked. No Take will come and say
/// so, for there is nothing to bring: so "not stale" is said here, in the same order. A fetched bit (memory has the byte too) does not matter to it.
void Book::SayAlone(Name v, bool sure) noexcept {
    Entry* const e = Find(v);
    if (!e || e->size == 0) return;
    const Plant fault = plant.load(std::memory_order_relaxed);
    const bool alone = e->sole == e->size && !e->alone.load(std::memory_order_relaxed);
    const bool clean = sure && e->stale.load(std::memory_order_relaxed) && (e->held == e->size || fault == Plant::SureBlind);
    if (!alone && !clean) return;
    if (clean) e->stale.store(false, std::memory_order_seq_cst);
    if (alone) e->alone.store(true, std::memory_order_seq_cst);
    if (clean && fault != Plant::SureNoLook && AnyInk(*e, false)) e->stale.store(true, std::memory_order_seq_cst);
    if (alone && fault != Plant::AloneFirst && AnyInk(*e)) e->alone.store(false, std::memory_order_seq_cst);
}
bool Book::LacksNothing(Name v) noexcept {
    Held held{*this};
    SayAlone(v, true);
    return Clean(v);
}

/// [lo, hi), memory's alone (`was` null) or of `was`, says `now` from here on.
void Book::Account(const Stretch* was, const Stretch& now, u64 lo, u64 hi, const Every* every) noexcept {
    const u64 bytes = every ? every->Bytes(lo, hi) : hi - lo;
    const auto touches = [&](u64 from, u64 to) { return !every || every->Bytes((std::max)(lo, from), (std::min)(hi, to)) != 0; }; // (one class of a band: only pages with a byte of it)
    if (notes.load(std::memory_order_relaxed)) { // the one place under the lock where the note NothingOwed ends
        const bool memory = now.hold.Has(Memory);
        const u64 first = lo >> page_bits, last = (std::min)(pages, ((hi - 1) >> page_bits) + 1);
        for (u64 base = first & ~(BlockPages - 1); base < last; base += BlockPages) {
            auto& word = note_pages[base / BlockPages];
            if (!word) continue;
            u64 bits = base < first ? word & (~u64{0} << (first - base)) : word;
            for (; bits; bits &= bits - 1) {
                const u64 page = base + std::countr_zero(bits);
                if (page >= last) break;
                const Key at = all_of[page].load(std::memory_order_relaxed);
                if (at & NothingOwed) {
                    if ((!memory && !now.hold.Has(at & ~NothingOwed)) || !touches(page << page_bits, (page + 1) << page_bits)) continue; // (the note stands, and its bit)
                    all_of[page].store(0, std::memory_order_seq_cst);
                }
                word &= ~(bits & -bits); // (also forget a candidate cleared by a store)
            }
        }
    }
    if (const bool more = Lacks(now); lacking && more != (was && Lacks(*was))) {
        const u64 block = BlockPages << page_bits;
        for (u64 at = lo; at < hi && at >> page_bits < pages;) {
            auto& sum = lacking[at / block];
            const u64 stop = (std::min)(hi, (at / block + 1) * block);
            const u32 part = static_cast<u32>(every ? every->Bytes(at, stop) : stop - at);
            sum.store(sum.load(std::memory_order_relaxed) + (more ? part : 0 - part), std::memory_order_seq_cst);
            at = stop;
#ifdef NX2_COH_DIAG
            ++counts.lacks_blocks;
#endif
        }
#ifdef NX2_COH_DIAG
        ++(more ? counts.lacks_more : counts.lacks_less);
        if (const pthread_t asks = asker.load(std::memory_order_relaxed); more && asks && !pthread_equal(asks, pthread_self())) ++counts.lacks_elsewhere;
#endif
    }
    if (watching != 0 && was && !IsLost(*was) && (IsLost(now) || IsPlain(now))) { // (somebody went, maybe the last one of the page: told once)
        for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi; ++page) {
            if (!watched[page] || !touches(page << page_bits, (page + 1) << page_bits)) continue;
            watched[page] = false;
            --watching;
            emptied.push_back(page);
        }
    }
    const auto lacks = [](const Stretch& s) { return !IsLost(s) && !s.hold.Has(Memory) && std::none_of(s.hold.begin(), s.hold.end(), IsSave); };
    const auto by = [bytes](bool now_, bool was_) { return (now_ ? bytes : 0) - (was_ ? bytes : 0); };
    nobodys += by(IsLost(now), was && IsLost(*was));
    unsaved += by(lacks(now), was && lacks(*was));
    const auto tell = [&](Key k, bool in_was, bool in_now) {
        Entry* const e = k == Memory || k == Lost ? nullptr : Find(NameOf(k));
        if (!e) return;
        e->held.store(e->held.load(std::memory_order_relaxed) + by(in_now, in_was), std::memory_order_relaxed);
        const bool was_alone = in_was && was->hold.count == 1, is_alone = in_now && now.hold.count == 1;
        e->sole += by(is_alone, was_alone);
        if (lo < e->written.hi && e->written.lo < hi) e->written = {};
        // 3.8a: a proof stands only on bytes where it was the only holder. A store's mark counts here too, when Fold works it into the stretch: every
        // change of a stretch has to come through this place.
        if (was_alone && !is_alone) ++e->parted;
        const bool loss = in_was && !in_now;
        if (loss && e->marked) {
            if (!every) ForgetPages(k, lo, hi);
            else for (u64 at = lo / every->pitch * every->pitch + every->phase % every->pitch; at < hi + every->pitch; at += every->pitch) { // (only pages with a byte of it)
                const u64 one = at >= every->pitch ? at - every->pitch : at;
                for (const u64 from : {one + every->from}) if (const u64 a = (std::max)(lo, from), z = (std::min)(hi, one + every->to); a < z) ForgetPages(k, a, z);
            }
        }
        Renew(*e, loss);
        // after the marks, also where this page had none
        if (loss && e->kind == Kind::Buffer) e->Lost(lo, hi);
        else if (loss) ++e->gone;
#ifdef NX2_COH_DIAG
        any_loss.fetch_add(loss, std::memory_order_relaxed);
#endif
    };
    for (const Key k : now.hold) tell(k, was && was->hold.Has(k), true);
    if (!was && now.due.size() == 0) return;
    if (was) {
        bool left = false;
#ifdef NX2_COH_DIAG
        bool landed = false;
#endif
        for (const Key k : was->hold) {
            if (!now.hold.Has(k)) {
                left = true;
#ifdef NX2_COH_DIAG
                landed |= IsSave(k);
#endif
                tell(k, true, false);
            }
        }
        // Keys are sorted, Memory is zero. A missing old stretch was memory alone.
        if (now.hold.key[0] == Memory && (left || was->hold.key[0] != Memory) && gained) {
            const u64 end = (std::min)(pages - 1, (hi - 1) >> page_bits) >> BlockBits;
            for (u64 b = (lo >> page_bits) >> BlockBits; b <= end; ++b) {
                if (!touches(b << BlockBits << page_bits, (b + 1) << BlockBits << page_bits)) continue;
                gained[b].fetch_add(1, std::memory_order_release);
#ifdef NX2_COH_DIAG
                if (landed) landings[b].fetch_add(1, std::memory_order_relaxed);
#endif
            }
        }
        if (was->due == now.due) return;
        for (const Key k : was->due) {
            if (Entry* const e = Find(k)) {
                e->owed -= bytes;
                if (e->report) counts.report_due -= bytes;
            }
        }
    }
    for (const Key k : now.due) {
        if (Entry* const e = Find(k)) {
            e->owed += bytes;
            if (e->report) counts.report_due += bytes;
        }
    }
}

void Book::Mark(u64 lo, u64 hi) noexcept {
    if (!words || plant.load(std::memory_order_relaxed) == Plant::MarkLate) return;
    bool any = false;
    for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi; ++page) {
        if (words[page].load(std::memory_order_relaxed)) continue;
        auto& count = nonempty[page / BlockPages];
        count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
        words[page].store(Stretches_, std::memory_order_relaxed);
        any = true;
    }
    if (any) std::atomic_thread_fence(std::memory_order_seq_cst); // (the caller reads the bytes after this)
}
/// Some stretch of [lo, hi) went: whose pages have none any more?
void Book::Unmark(u64 lo, u64 hi) noexcept {
    if (!words) return;
    u64 page = lo >> page_bits;
    const u64 stop = (std::min)(pages, (hi + (u64{1} << page_bits) - 1) >> page_bits);
    auto it = stretches.upper_bound(page << page_bits);
    if (it != stretches.begin()) --it;
    for (; page < stop; ++page) {
        while (it != stretches.end() && it->second.end <= page << page_bits) ++it;
        bool none = it == stretches.end() || it->first >= (page + 1) << page_bits;
        if (!none && it->second.band) [[unlikely]] { // (a band can lie over a page with a gap alone)
            const u64 from = page << page_bits, to = (page + 1) << page_bits;
            none = true;
            for (auto over = it; none && over != stretches.end() && over->first < to; ++over) none = Kinds(over->second, (std::max)(from, over->first), (std::min)(to, over->second.end), [](u64, u64, const Stretch& s) { return IsPlain(s); });
        }
        if (none) SetWord(page, NoStretch);
    }
}

/// A band becomes the plain stretches it stands for; what is memory's alone is left out. Returns the first of them, or what lies behind.
Book::Iter Book::WriteOut(Iter it) {
    const Stretch s = it->second;
    const u64 lo = it->first;
    const auto next = stretches.erase(it);
    auto first = next;
    Pieces(s, lo, s.end, [&](u64 a, u64 b, const Stretch& run) {
        if (IsPlain(run)) return true;
        const auto made_ = stretches.emplace_hint(next, a, run);
        made_->second.end = b;
        if (first == next) first = made_;
        ++counts.rows_split;
        return true;
    });
    return first;
}
/// Up to hi: a seam inside one state (a band ends there) is no stretch of its own.
void Book::OneState(Iter it, u64 hi) {
    for (auto next = std::next(it); next != stretches.end() && next->first == it->second.end && next->first < hi; next = std::next(it)) {
        if (next->second.band) {
            if (!it->second.Same(RunAt(*next->second.band, In(next->second, next->first)))) return;
            WriteOut(next);
            continue;
        }
        if (!it->second.Same(next->second)) return;
        it->second.end = next->second.end;
        stretches.erase(next);
    }
}
/// The entry goes into the one to the left, if one form says the same of every byte of both and of a hole between them.
bool Book::JoinLeft(Iter& it) {
    if (it == stretches.begin() || it == stretches.end()) return false;
    const auto left = std::prev(it);
    Stretch &a = left->second, &b = it->second;
    if (!a.band && !b.band) {
        if (a.end != it->first || !a.Same(b)) return false;
        a.end = b.end;
        stretches.erase(it);
        it = left;
        return true;
    }
    const Stretch& form = a.band ? a : b;
    const u64 pitch = form.band->pitch;
    if (it->first - a.end >= pitch || (a.band && b.band && a.band->pitch != b.band->pitch)) return false;
    if (a.band != b.band) {
        const auto reads = [&](const Stretch& other, u64 lo, u64 hi) { // the form says of [lo, hi) what `other` says
            return Kinds(other, lo, hi, [&](u64 x, u64 y, const Stretch& one) {
                return Kinds(form, x, y, [&](u64, u64, const Stretch& run) { return run.hold == one.hold && run.due == one.due; });
            });
        };
        if (a.band ? !reads(b, it->first, b.end) : !reads(a, left->first, a.end)) return false;
    }
    if (it->first != a.end && !Kinds(form, a.end, it->first, [](u64, u64, const Stretch& run) { return IsPlain(run); })) return false;
    // (no band over a page with a name: what is no band yet can lie on one, and so can the hole)
    for (u64 page = (a.band ? a.end : left->first) >> page_bits; words && page < pages && page << page_bits < (b.band ? it->first : b.end); ++page) if (words[page].load(std::memory_order_relaxed) >= Named) return false;
    if (!a.band) a.band = b.band, a.hold.count = 0, a.due.key.clear();
    a.end = b.end;
    stretches.erase(it);
    it = left;
    ++counts.rows_joined;
    return true;
}
/// Plain stretches that repeat become a band: the first period is the form, and the others join it.
void Book::Assemble(u64 lo, u64 hi, u64 pitch) {
    auto it = stretches.lower_bound(lo);
    for (u32 tries = 0; tries < 3 && it != stretches.end() && it->first + 4 * pitch <= hi; ++tries) {
        const u64 at = it->first;
        boost::intrusive_ptr<Motif> form{new Motif{.pitch = pitch, .phase = at % pitch}};
        const auto put = [&](const Stretch& s, u64 end) {
            form->runs.push_back(s);
            form->runs.back().end = end;
        };
        u64 done = 0;
        auto last = it;
        for (; last != stretches.end() && last->first < at + pitch && !last->second.band && form->runs.size() + 2 < Motif::Most; ++last) {
            if (last->first - at > done) put(OfMemory(0), last->first - at);
            done = (std::min)(pitch, last->second.end - at);
            put(last->second, done);
        }
        if (last != stretches.end() && last->first < at + pitch) return;
        if (done < pitch) put(OfMemory(0), pitch);
        if (form->runs.size() < 2) { // (one plain stretch over all of it)
            it = last;
            continue;
        }
        const Stretch band{.end = at + pitch, .band = form};
        u64 same = at; // how far the list says what the band says
        for (auto one = it; one != stretches.end() && same < at + 4 * pitch; ++one) {
            if (one->second.band || (one->first > same && !Kinds(band, same, one->first, [](u64, u64, const Stretch& run) { return IsPlain(run); })) || one->first - same >= pitch ||
                !Kinds(band, one->first, one->second.end, [&](u64, u64, const Stretch& run) { return run.hold == one->second.hold && run.due == one->second.due; })) break;
            same = one->second.end;
        }
        if (same < at + 3 * pitch) {
            it = last;
            continue;
        }
        Cut(at + pitch);
        for (last = it; last != stretches.end() && last->first < at + pitch;) last = stretches.erase(last);
        it = stretches.emplace_hint(last, at, band);
        ++counts.bands;
        for (auto next = std::next(it); next != stretches.end() && next->first < hi && JoinLeft(next); next = std::next(it)) it = next;
        it = std::next(it);
    }
}

/// Under the lock: a stretch begins at `at` if one lies over it. Returns the first that begins there or later.
Book::Iter Book::Cut(u64 at) {
    auto it = stretches.lower_bound(at);
    if (it == stretches.begin()) return it;
    const auto before = std::prev(it);
    if (before->second.end <= at) return it;
    return Divide(before, at);
}
/// One stretch becomes two at `at`, inside it. Returns the right one.
Book::Iter Book::Divide(Iter it, u64 at) {
    const Iter right = stretches.emplace_hint(std::next(it), at, it->second);
    it->second.end = at;
    return right;
}

/// Under the lock: change(lo, hi, stretch) for [lo, hi), also where only memory is, but for no more than `left` stretches.
/// It leaves `end` alone. Returns how far it came.
template <class F>
u64 Book::Change(u64 lo, u64 hi, u64& left, F&& change) {
    auto it = Cut(lo);
    u32 steps = 0; // (the other end mostly lies in the first few: only then no second search)
    for (auto over = it; over != stretches.end() && over->first <= hi; ++over) {
        if (++steps == 5) {
            Cut(hi);
            break;
        }
        if (over->first < hi && over->second.end > hi) Divide(over, hi);
    }
    const u64 before = left, at = Over(it, lo, hi, left, change);
    counts.walked += before - left;
    counts.most = (std::max<u64>)(counts.most, stretches.size());
    return at;
}
/// The steps of Change from `it` on, the first stretch that begins at `at` or behind it: none lies over `at` or `hi`. Leaves `it` where the walk ended, or
/// at the stretch that ends there.
template <class F>
u64 Book::Over(Iter& it, u64 at, u64 hi, u64& left, F&& change) {
    const u64 lo = at;
    [[maybe_unused]] u64 passed_to = ~u64{0}; ///< Where the last stretch ends that was passed (Asking)
    bool erased = false;
    const auto join = [&](Iter one, Iter other) { // the right one goes into the left one
        one->second.end = other->second.end;
        return stretches.erase(other);
    };
    for (; at < hi && left != 0; left -= left != 0) {
        bool there = it != stretches.end() && it->first == at;
        if (there && it->second.band) [[unlikely]] {
            if constexpr (requires { change.held; }) { // (a shaped change: it is asked once a run)
                u64 stop = it->second.end;
                if (OverMotif(*change.held, it, at, stop, nullptr, change)) {
                    left -= (std::min)(left, change.held->asked - 1);
                    if (it != stretches.end() && it->first == at) JoinLeft(it), ++it; // (else nobody but memory has it now)
                    at = stop;
                    continue;
                }
            }
            it = WriteOut(it);
            there = it != stretches.end() && it->first == at;
        }
        if (there && it->second.end < hi) OneState(it, hi);
        const u64 end = there ? it->second.end : it != stretches.end() ? (std::min)(hi, it->first) : hi;
        if constexpr (requires { change.passes; }) {
            if (there && change.passes(end - at, it->second)) { // nothing to change: no copy, no comparison with itself, and it is never memory's alone
#ifdef NX2_COH_DIAG
                ++counts.held_passed;
#endif
                // The one before says the same only if it was changed or cut just now: between two that were passed OneState has asked.
                if (passed_to != at && it != stretches.begin()) if (const auto prior = std::prev(it); prior->second.end == at && prior->second.Same(it->second)) join(prior, it), it = prior;
                ++it;
                at = passed_to = end;
                continue;
            }
        }
        bool plain;
        if (there) { // changed where it lies: `change` knows nothing of the tree
            const Stretch was = it->second;
            Stretch& now = it->second;
            change(at, end, now);
            now.end = end;
            if (!now.Same(was)) Account(&was, now, at, end);
            if (plain = IsPlain(now); plain) it = stretches.erase(it), erased = true;
        } else {
            Stretch now = OfMemory(end);
            change(at, end, now);
            now.end = end;
            if (plain = IsPlain(now); !plain) {
                Account(nullptr, now, at, end);
                it = stretches.emplace_hint(it, at, std::move(now));
                Mark(at, end);
            }
        }
        if (!plain) {
            if (it != stretches.begin()) {
                const auto prior = std::prev(it);
                if (prior->second.end == at && prior->second.Same(it->second)) {
                    join(prior, it);
                    it = prior;
                }
            }
            ++it;
        }
        at = end;
    }
    if (it != stretches.end() && it != stretches.begin()) {
        const auto prior = std::prev(it);
        if (prior->second.end == it->first && prior->second.Same(it->second)) join(prior, it), it = prior;
    }
    if (erased) Unmark(lo, at);
    return at;
}

/// Walk for a place inside one page that is one stretch, or no stretch at all: found with one search and changed where it lies. Only for a change that puts a
/// name nobody else has among the holders: so it stays a stretch, and no neighbour says the same. False: it is something else, or the page has a name; nothing was done.
template <class F>
bool Book::ChangeOne(Held& held, u64 lo, u64 hi, F&& change) {
    const u64 page = lo >> page_bits;
    if (lo >= hi || (hi - 1) >> page_bits != page || (words && (page >= pages || words[page].load(std::memory_order_relaxed) >= Named))) return false;
    auto it = stretches.lower_bound(lo);
    const bool there = it != stretches.end() && it->first == lo;
    if (there ? it->second.end != hi || it->second.band : (it != stretches.end() && it->first < hi) || (it != stretches.begin() && std::prev(it)->second.end > lo)) return false;
    if (held.steps == 0) held.lo = lo;
    held.hi = hi;
    if (there) {
        const Stretch was = it->second;
        change(lo, hi, it->second);
        Account(&was, it->second, lo, hi);
    } else {
        it = stretches.Insert(it, lo);
        FillOfMemory(it->second, hi);
        change(lo, hi, it->second);
        Account(nullptr, it->second, lo, hi);
        Mark(lo, hi);
    }
    ++counts.walked;
    counts.most = (std::max<u64>)(counts.most, stretches.size());
    ++held.steps;
    --held.left;
    held.Breathe();
    return true;
}

/// A change that looks at the state alone, but for what it plans: asked once for a run of a band, its plan is repeated a period further.
template <class H, class F>
struct Shaped {
    H* held;
    F change;
    void operator()(u64 a, u64 b, Stretch& s) const { change(a, b, s); }
};
template <class H, class F>
Shaped(H*, F) -> Shaped<H, F>;
/// The same, for a change that mostly finds nothing to do: passes(bytes, stretch) says so beforehand, and then the change is not asked (Over).
template <class H, class F, class P>
struct Asking {
    H* held;
    F change;
    P passes;
    void operator()(u64 a, u64 b, Stretch& s) const { change(a, b, s); }
};
template <class H, class F, class P>
Asking(H*, F, P) -> Asking<H, F, P>;

/// change for the bytes of `rows` (none: all) in [at, end), which is one entry whole (`it`) or a hole before it. Every state there is asked once, and one form is
/// written back. The sums of a block change class by class, all in the direction of this one rule (a write takes from memory, a landing gives to it), so `lacking`
/// never passes a false 0 on the way. `end` comes down to where the walk has come over too many stretches, counted row by row: what lies behind is asked anew (Thin). Leaves `it` at the entry that begins at `at`, else as it was. False: the periods do not fit, too many runs, or bytes nobody has: nothing is done.
template <class F>
[[gnu::noinline]] bool Book::OverMotif(Held& held, Iter& it, u64 at, u64& end, const Rows* rows, F&& change) {
    const bool there = it != stretches.end() && it->first == at;
    const Stretch hole = there ? Stretch{} : OfMemory(end);
    const Stretch& s = there ? it->second : hole;
    const boost::intrusive_ptr<Motif> form = s.band;
    const u64 q = form ? form->pitch : 0, p = rows ? rows->pitch : q, pitch = (std::max)(p, q);
    if (pitch % p != 0 || (q && pitch % q != 0)) return false;
    const u64 phase = form ? form->phase : rows->lo % pitch, x0 = (at + pitch - phase) % pitch, turn = rows ? (phase % p + p - rows->lo % p) % p : 0, width = rows ? rows->width : p;
    struct Piece { u32 from, to; const Stretch* was; bool inside, changed; };
    std::array<Piece, Motif::Most> pieces;
    size_t count = 0, start = 0;
    for (u64 c = 0, n = 0, base = 0; c < pitch;) {
        const Stretch* const was = form ? &form->runs[n] : &s;
        const u64 rp = (c + turn) % p;
        const bool inside = rp < width;
        const u64 left = form ? base + was->end : pitch, stop = (std::min)({pitch, left, c + (inside ? width - rp : p - rp)});
        if (count == Motif::Most) return false;
        if (x0 >= c && x0 < stop) start = count;
        pieces[count++] = {static_cast<u32>(c), static_cast<u32>(stop), was, inside, false};
        c = stop;
        if (form && c == left && ++n == form->runs.size()) n = 0, base += q;
    }
    const auto first = [&](const Piece& one) { return one.from <= x0 && x0 < one.to ? at : at + (one.from > x0 ? one.from - x0 : pitch - x0 + one.from); };
    for (size_t i = 0; i < count; ++i) if (pieces[i].inside && IsLost(*pieces[i].was) && first(pieces[i]) < end) return false;
    const auto stretches_to = [&](u64 to) { // how many that are asked begin in [at, to)
        u64 n = 0;
        for (size_t i = 0; i < count; ++i) if (const u64 a = first(pieces[i]); pieces[i].inside && a < to) n += 1 + (to - 1 - a) / pitch;
        return n;
    };
    if (rows) {
        const u64 row = (at - rows->lo) / p;
        held.Row(row);
        u64 all = stretches_to(end);
        if (held.steps <= crowded && held.steps + held.in_row + all > crowded) { // (T62's place, to the row)
            u64 next = rows->lo + (row + 1) * p;
            const u64 before = held.steps + held.in_row + stretches_to((std::min)(next, end)), period = (std::max<u64>)(1, std::count_if(pieces.begin(), pieces.begin() + count, [](const Piece& one) { return one.inside; }));
            if (before <= crowded) next += (crowded - before) / period * pitch; // (whole periods at once)
            while (next < end && held.steps + held.in_row + stretches_to(next) <= crowded) next += p;
            if (next < end) {
                if (there) Divide(it, next);
                end = next, all = stretches_to(end);
            }
        }
        held.asked = all;
    } else {
        held.asked = stretches_to(end);
    }
    boost::container::small_vector<Stretch, 4> now;
    std::array<u8, Motif::Most> which;
    struct Say { u64 from, to; Move move; };
    boost::container::small_vector<Say, 4> says;
    bool emptied_ = false; ///< Some bytes are memory's alone now (Thin)
    const size_t planned = held.plan ? held.plan->size() : 0;
    for (size_t j = 0; j < count; ++j) {
        const size_t i = start + j < count ? start + j : start + j - count;
        Piece& one = pieces[i];
        const u64 a = first(one);
        if (!one.inside || a >= end) continue;
        const u64 b = (std::min)(end, a + (one.from <= x0 && x0 < one.to ? one.to - x0 : one.to - one.from));
        Stretch& to = now.emplace_back(*one.was);
        to.end = b;
        const size_t before = held.plan ? held.plan->size() : 0;
        change(a, b, to);
        if (held.plan && held.plan->size() != before) says.push_back({one.from, one.to, held.plan->back()}), counts.moved_bytes -= b - a, --counts.moves;
        if (to.Same(*one.was)) {
            now.pop_back();
            continue;
        }
        one.changed = true;
        emptied_ |= IsPlain(to) && !IsPlain(*one.was);
        which[i] = static_cast<u8>(now.size() - 1);
        const Every every{phase, pitch, one.from, one.to};
        Account(one.was, to, at, end, &every);
        if (IsPlain(*one.was)) for (u64 x = a, y = b; x < end; x = (x == a ? a + pitch - (one.from <= x0 && x0 < one.to ? x0 - one.from : 0) : x + pitch), y = (std::min)(end, x + one.to - one.from)) Mark(x, y);
    }
    if (!says.empty()) { // (by address, as if every row had been asked)
        auto& plan = *held.plan;
        size_t made_moves = planned;
        plan.resize(planned + says.size() * ((end - at) / pitch + 2)); // (at most)
        std::ranges::sort(says, {}, &Say::from);
        for (u64 z = at; z < end + x0; z += pitch) {
            if (z != at && z + pitch <= end + x0) { // (whole periods)
                for (const Say& say : says) {
                    Move& move = plan[made_moves++];
                    move.from = say.move.from, move.to = say.move.to, move.lo = z + say.from - x0, move.hi = z + say.to - x0;
                }
                continue;
            }
            for (const Say& say : says) {
                const u64 a = (std::max)(at + x0, z + say.from), b = (std::min)(end + x0, z + say.to);
                if (a >= b) continue;
                Move& move = plan[made_moves++];
                move = say.move;
                move.lo = a - x0, move.hi = b - x0;
            }
        }
        plan.resize(made_moves);
        counts.moves += made_moves - planned;
        for (const Say& say : says) counts.moved_bytes += Every{phase, pitch, say.from, say.to}.Bytes(at, end);
    }
    if (rows) { // the last row may go on in the next entry
        const u64 last = (end - 1 - rows->lo) / p, from = rows->lo + last * p, before = from > at ? stretches_to(from) : 0;
        if (from > at) held.in_row += before, held.Row(last);
        held.in_row += held.asked - before;
    }
    if (now.empty()) return true;
    if (there && form && it->second.band == form && form->uses == 2 && count == form->runs.size() && pitch == q) { // (its alone, and no new cut: in place)
        bool joins = false;
        for (size_t i = 0; i < count; ++i) if (pieces[i].changed) {
            const u64 to = form->runs[i].end;
            form->runs[i] = now[which[i]];
            form->runs[i].end = to;
        }
        for (size_t i = 1; i < count; ++i) joins |= form->runs[i - 1].Same(form->runs[i]);
        if (!joins) {
            if (emptied_) Unmark(at, end);
            return true;
        }
        for (size_t i = 0; i < count; ++i) pieces[i].changed = false; // (`was` is the run itself)
    }
    boost::intrusive_ptr<Motif> made_{new Motif{.pitch = pitch, .phase = phase}};
    made_->runs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const Stretch& one = pieces[i].changed ? now[which[i]] : *pieces[i].was;
        if (made_->runs.empty() || !made_->runs.back().Same(one)) made_->runs.push_back(one);
        made_->runs.back().end = pieces[i].to;
    }
    Stretch next;
    if (made_->runs.size() == 1) next = std::move(made_->runs[0]);
    else next.band = made_, ++counts.bands;
    next.end = end;
    if (IsPlain(next)) {
        if (there) it = stretches.erase(it), Unmark(at, end);
        return true;
    }
    if (there) it->second = std::move(next);
    else it = stretches.emplace_hint(it, at, std::move(next));
    if (emptied_) Unmark(at, end);
    counts.most = (std::max<u64>)(counts.most, stretches.size());
    return true;
}
/// Walk for the rows of a target (parts of at most RowPages, in order): the rows and the list are gone through side by side, so no row is searched for.
/// Ends before a part that is none, or that lies on a page with a name (its bits are asked first, Split). change(lo, hi, stretch, key) as in WalkParts.
/// `names`: the pages a row covers wholly get their names behind it (NamePages), as behind Walk. Returns how many parts are done.
template <class F>
size_t Book::RowByRow(Held& held, Name v, Reach rows, F&& change, bool names) {
    const auto row = [&](const Part& p) {
        if (p.lo >= p.hi || p.hi - p.lo > RowPages << page_bits) return false;
        for (u64 page = p.lo >> page_bits; words && page < pages && page << page_bits < p.hi; ++page) if (words[page].load(std::memory_order_relaxed) >= Named) return false;
        return true;
    };
    if (rows.size() < 2 || !row(rows[0]) || !row(rows[1])) return 0;
    if (held.steps == 0) held.lo = rows[0].lo;
    Iter it;
    bool there = false; ///< `it` is the first stretch that ends at `last` or behind it
    u64 last = 0;
    for (size_t n = 0; n < rows.size(); ++n) {
        const Part& p = rows[n];
        if (!row(p)) return n;
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        const auto each = [&](u64 a, u64 b, Stretch& s) { change(a, b, s, k); };
        bool full = names && p.hi - p.lo >= u64{1} << page_bits;
        held.hi = p.hi;
        for (u64 at = p.lo; at < p.hi;) {
            if (there && at >= last) {
                for (u32 steps = 0; it != stretches.end() && it->second.end < at; ++it) if (++steps == 8) { // (far: searched for)
                    there = false;
                    break;
                }
            } else {
                there = false;
            }
            if (!there) {
                it = stretches.lower_bound(at);
                if (it != stretches.begin() && std::prev(it)->second.end >= at) --it;
                there = true;
            }
            if (at == p.lo && it != stretches.end() && it->second.end == at) ++it; // (only touches it)
            if (it != stretches.end() && it->first < at) { // it lies over the row's beginning, or touches it
                if (it->first < at) it = it->second.end > at ? Divide(it, at) : std::next(it);
            }
            for (auto over = it; over != stretches.end() && over->first <= p.hi; ++over) { // ... and none over its end
                if (over->second.end > p.hi && over->first < p.hi) Divide(over, p.hi);
            }
            const u64 before = held.left;
            at = Over(it, at, p.hi, held.left, each);
            counts.walked += before - held.left;
            counts.most = (std::max<u64>)(counts.most, stretches.size());
            held.steps += before - held.left;
            last = at;
            if (held.left != 0) continue;
            held.Breathe(); // (somebody may have come in between: the rest is looked for anew, and by the way that knows of names)
            there = false;
            if (at < p.hi) {
                Walk(held, at, p.hi, each);
                break;
            }
        }
        if (full) NamePages(k, p.lo, p.hi);
    }
    return rows.size();
}

/// How many parts from the first on are rows of one width, one pitch and one edge.
static size_t RowsOf(Reach rows, u64 width, u64 pitch) {
    const auto& first = rows.front();
    size_t i = 1;
#if defined(__aarch64__)
    // Flat Reach is still caller-owned. Verify every lo, hi and edge, never the
    // padding of Part. On a mismatch use the scalar scan to locate the first cut.
    static_assert(sizeof(Part) == 24 && offsetof(Part, hi) == 8 && offsetof(Part, edge) == 16);
    if (first.edge == 0 && rows.size() >= 16) {
        uint64x2_t lo{first.lo, first.lo + pitch}, hi{first.hi, first.hi + pitch};
        const uint64x2_t step = vdupq_n_u64(2 * pitch);
        uint64x2_t ends{}, edges{};
        const size_t even = rows.size() & ~size_t{1};
        // A single edge is encoded as zero. Check it with the same OR reduction
        // without xor; use the scalar scan for nonzero or mixed edges.
        const auto* cursor = reinterpret_cast<const uint64_t*>(rows.data());
#pragma clang loop unroll_count(8)
        for (size_t j = 0; j < even; j += 2, cursor += 6) {
            const auto part = vld3q_u64(cursor);
            ends = vorrq_u64(ends, vorrq_u64(veorq_u64(lo, part.val[0]), veorq_u64(hi, part.val[1])));
            edges = vorrq_u64(edges, part.val[2]);
            lo = vaddq_u64(lo, step);
            hi = vaddq_u64(hi, step);
        }
        if (!(ends[0] | ends[1] | static_cast<u32>(edges[0] | edges[1]))) i = even;
    }
#endif
    for (; i < rows.size(); ++i) {
        const auto& p = rows[i];
        if (p.lo != first.lo + pitch * i || p.hi - p.lo != width || p.edge != first.edge) break;
    }
    return i;
}
/// The names of pages under [lo, hi), also where only a gap lies, go into the stretches: no band lies over a page with a name. Not where stores come to many of
/// them (a bit costs a store less than the lock): false. Hot pages the rows cover wholly are not named then, and count anew.
bool Book::Unname(Held& held, const Rows& rows, bool names) {
    const u64 lo = rows.lo, hi = lo + (rows.count - 1) * rows.pitch + rows.width, most = rows.count / 4 + 1;
    const auto pages_of = [&](auto&& look) { // look(chunk, first page, last page)
        for (u64 chunk = (lo >> page_bits) / InkPages; words && chunk * InkPages < pages && chunk * InkPages << page_bits < hi; ++chunk)
            if (!look(chunk, (std::max)(chunk * InkPages, lo >> page_bits), (std::min)({pages, (chunk + 1) * InkPages, ((hi - 1) >> page_bits) + 1}))) return false;
        return true;
    };
    u64 stored = 0, hot_pages = 0;
    bool named = false;
    pages_of([&](u64 chunk, u64 first, u64 last) {
        const Ink* const ink = inks[chunk].load(std::memory_order_relaxed);
        const bool any = ink && ink->named.load(std::memory_order_relaxed) != 0, warm = names && hot[chunk].load(std::memory_order_relaxed) != 0;
        if (any || warm) for (u64 page = first; page < last; ++page) {
            const u32 word = words[page].load(std::memory_order_relaxed);
            hot_pages += word == Hot;
            if (word < Named) continue;
            named = true;
            stored += ink->dirty[0].load(std::memory_order_relaxed) >> (page % InkPages) & 1;
        }
        return true;
    });
    if (stored > most || (names && rows.width >= u64{1} << page_bits && hot_pages > most)) return false;
    if (named) for (u64 at = lo; at < hi;) {
        const u64 prior = counts.walked + counts.folds;
        at = FoldSome(at, hi);
        held.Breathe(counts.walked + counts.folds - prior);
    }
    if (hot_pages != 0) pages_of([&](u64 chunk, u64 first, u64 last) {
        for (u64 page = first; hot[chunk].load(std::memory_order_relaxed) != 0 && page < last; ++page) if (words[page].load(std::memory_order_relaxed) == Hot) SetWord(page, Stretches_);
        return true;
    });
    return !named || !AnyName(lo, hi); // (a pause may have let a store name one again)
}
bool Book::AnyName(u64 lo, u64 hi) const noexcept {
    for (u64 chunk = (lo >> page_bits) / InkPages; words && chunk * InkPages < pages && chunk * InkPages << page_bits < hi; ++chunk) {
        const Ink* const ink = inks[chunk].load(std::memory_order_relaxed);
        if (!ink || ink->named.load(std::memory_order_relaxed) == 0) continue;
        for (u64 page = (std::max)(chunk * InkPages, lo >> page_bits); page < (std::min)(pages, (chunk + 1) * InkPages) && page << page_bits < hi; ++page) if (words[page].load(std::memory_order_relaxed) >= Named) return true;
    }
    return false;
}
/// Rows with one width and one pitch: gone through entry by entry, not row by row (OverMotif). Where that does not fit, by rows. Returns how many parts are done.
template <class F>
[[gnu::noinline]] size_t Book::WalkRows(Held& held, Name v, Reach rows, F&& change, bool names) {
    const u64 pitch = rows.size() >= 3 && rows[1].lo > rows[0].lo ? rows[1].lo - rows[0].lo : 0, width = rows[0].hi - rows[0].lo;
    const size_t count = width != 0 && width < pitch && pitch < UINT32_MAX ? RowsOf(rows, width, pitch) : 1;
    if (count < 3) return RowByRow(held, v, rows, change, names);
    const u64 lo = rows[0].lo, hi = rows[count - 1].hi;
    const Rows shape{lo, width, pitch, count};
    if (!Unname(held, shape, names)) return RowByRow(held, v, rows.first(count), change, names);
    if (held.steps == 0) held.lo = lo;
    held.hi = hi;
    const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : rows[0].edge);
    const Shaped each{&held, [&](u64 a, u64 b, Stretch& s) { change(a, b, s, k); }};
    Cut(hi);
    auto it = Cut(lo);
    u32 flat = 0;
    for (u64 at = lo; at < hi;) {
        if (it != stretches.end() && it->first < at) it = Divide(it, at);
        const bool there = it != stretches.end() && it->first == at;
        u64 end = there ? it->second.end : it != stretches.end() ? (std::min)(hi, it->first) : hi, asked = 1;
        // A row that goes on in the next entry in the same state is one stretch, not two.
        const u64 seam = there && end < hi && end - lo > (end - lo) / pitch * pitch && (end - lo) % pitch < width && std::next(it) != stretches.end() && std::next(it)->first == end &&
            StateAt(it->second, end - 1).Same(StateAt(std::next(it)->second, end)) ? end : 0;
        if (((there && it->second.band) || end - at > pitch) && OverMotif(held, it, at, end, &shape, each)) {
            if (it != stretches.end() && it->first == at) JoinLeft(it), ++it;
            asked = held.asked;
            counts.walked += asked;
        } else if (there && it->second.band) {
            it = WriteOut(it);
            continue;
        } else {
            ++flat;
            asked = 0;
            u64 counted = 0;
            for (u64 row = lo + (at - lo) / pitch * pitch; row < end; row += pitch) {
                const u64 a = (std::max)(at, row), b = (std::min)(end, row + width);
                if (a >= b) continue;
                held.Row((row - lo) / pitch);
                while (it != stretches.end() && it->second.end <= a) ++it;
                if (it != stretches.end() && it->first < a) it = Divide(it, a);
                if (it != stretches.end() && it->first < b && it->second.end > b) Divide(it, b);
                for (u64 x = a; x < b;) {
                    u64 left = u64{1} << 32; // (a piece of a period: it is not left half done)
                    x = Over(it, x, b, left, each);
                    asked += (u64{1} << 32) - left;
                }
                held.in_row += asked - counted, counted = asked;
            }
            for (auto one = stretches.lower_bound(at); one != stretches.end() && one->first < end; ++one) JoinLeft(one), it = one;
            if (it != stretches.end() && it->first < end && it->second.end <= end) ++it;
            counts.walked += asked;
        }
        if (seam == end && held.in_row != 0) --held.in_row;
        held.left -= (std::min)(held.left, asked);
        at = end;
        if (held.left != 0) continue;
        held.Breathe(); // (somebody may have come in between: the rest is looked at anew)
        if (at >= hi) break;
        if (AnyName(at, hi)) {
            held.Row(~u64{0});
            const size_t next = (at - lo) / pitch;
            if (at < rows[next].hi) Walk(held, at, rows[next].hi, each);
            if (next + 1 < count) for (size_t n = next + 1; n < count; ++n) Walk(held, rows[n].lo, rows[n].hi, each);
            return count;
        }
        Cut(hi);
        it = Cut(at);
    }
    held.Row(~u64{0});
    if (it = stretches.lower_bound(hi); it != stretches.end()) JoinLeft(it);
    if (flat >= 8 && !AnyName(lo, hi)) Assemble(lo, hi, pitch); // (a store in one of the pauses may have named a page BEHIND the walk)
    return count;
}

#include "video_core/nx2_coh_book_mask.inc"

template <class F>
void Book::Walk(Held& held, u64 lo, u64 hi, F&& change) {
    if (held.steps == 0) held.lo = lo;
    held.hi = hi;
    while (lo < hi) {
        const u64 before = held.left;
        const u64 prior = counts.walked + counts.folds;
        const u64 end = inks_made == idle ? hi : FoldSome(lo, hi);
        const u64 folded = counts.walked + counts.folds - prior;
        lo = Change(lo, end, held.left, change);
        held.steps += before - held.left;
        held.Breathe(folded);
    }
}
/// change(lo, hi, stretch, key) for the parts of v.
template <class F>
void Book::WalkParts(Held& held, Name v, Reach reach, F&& change) {
    for (size_t n = 0; n < reach.size(); ++n) {
        if (n + 1 < reach.size()) if (n += RowByRow(held, v, reach.subspan(n), change, false); n == reach.size()) return;
        const Part& p = reach[n];
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        Walk(held, p.lo, p.hi, [&](u64 a, u64 b, Stretch& s) { change(a, b, s, k); });
    }
}

/// Under the lock. look(lo, hi, stretch) says whether to go on.
template <class F>
void Book::Visit(u64 lo, u64 hi, F&& look) const {
    auto it = stretches.lower_bound(lo);
    if (it != stretches.begin() && std::prev(it)->second.end > lo) --it;
    for (u64 at = lo; at < hi;) {
        const bool there = it != stretches.end() && it->first <= at;
        const u64 end = there ? (std::min)(hi, it->second.end) : it != stretches.end() ? (std::min)(hi, it->first) : hi;
        if (there && it->second.band) {
            if (!Pieces(it->second, at, end, look)) return;
            ++it;
            at = end;
            continue;
        }
        // On a mixed page a fetched bit can sit in a hole of the tree. Resolve it through
        // the page word even there. The stored bits still have precedence over fetched bits.
        for (u64 a = at, b = end; a < end; a = std::exchange(b, end)) {
            const Has has = InkRun(a, b);
            if (has == Has::NotAlone) {
                Stretch both = OfMemory(b);
                Put(both.hold, PageOwner(a >> page_bits));
                if (!look(a, b, both)) return;
            } else if (has == Has::Not || !there) {
                if (!look(a, b, OfMemory(b))) return;
            } else if (!look(a, b, it->second)) return; // borrow under the lock; a conditional with OfMemory would copy it
        }
        if (there) ++it;
        at = end;
    }
}
/// Without the lock: take it here, and check for a waiter every `longest_hold` stretches.
template <class F>
void Book::VisitParts(Name v, Reach reach, F&& look) const {
    bool on = true;
    std::unique_lock lock{mutex};
    u64 left = longest_hold;
    for (const Part& p : reach) {
        for (u64 at = p.lo; on && at < p.hi;) {
            if (left == 0) {
                if (mutex.waiters.load()) {
                    ++counts.breaths;
                    lock.unlock();
                    mutex.StepAside();
                    lock.lock();
                }
                left = longest_hold;
            }
            Visit(at, p.hi, [&](u64 a, u64 b, const Stretch& s) {
                at = b;
                on = look(a, b, s, v | p.edge);
                return on && --left != 0;
            });
        }
    }
}

void Book::Value(Name report, Name save) {
    std::scoped_lock lock{mutex};
    for (Name v : {report, save}) if (Entry* const e = Find(v)) e->known = true;
}
void Book::OnlyHolder(Stretch& s, Key k) noexcept {
    if (const Plant fault = plant.load(std::memory_order_relaxed); fault >= Plant::ShaderDeaf && fault <= Plant::BothDeaf) [[unlikely]] {
        for (const Key other : Keys{s.hold}) { // (one of that kind stays in `hold`)
            const Entry* const e = Find(NameOf(other));
            if (other == k) continue;
            const bool shader = e && e->kind == Kind::Shader && fault != Plant::QueryDeaf;
            const bool report = e && e->kind == Kind::Query && fault != Plant::ShaderDeaf;
            counts.kept_shader += shader;
            counts.kept_report += report;
            if (!shader && !report) s.hold.Drop(other);
        }
        if (!s.hold.Has(k) && s.hold.count < Keys::Room) Put(s.hold, k);
        return;
    }
    s.hold.count = 1;
    s.hold.key[0] = k;
}

void Book::Busy(Name v) {
    if (Entry* const e = Find(v); e && !e->busy) {
        e->busy = true;
        busy.push_back(e->name.load());
    }
}

/// False: no room, and nobody there may be forgotten; or nobody has the bytes.
bool Book::AddHolder(Stretch& s, Key k) noexcept {
    if (s.hold.Has(k)) return true;
    if (IsLost(s)) return false;
    if (s.hold.count >= Keys::Room) { // O: never memory, never one of an operation under way
        ++counts.seventh_holder;
        const Key* victim = nullptr;
        for (const Key& other : s.hold) {
            const Entry* const e = Find(NameOf(other));
            if (other == Memory || (e && e->busy && plant.load(std::memory_order_relaxed) != Plant::ForgetBusy)) continue;
            if (IsSave(other) && decides) continue; // (its bytes would land and nobody would be told that memory has them)
            if (!victim || IsSave(*victim)) victim = &other;
        }
        if (victim) {
            s.hold.Drop(Key{*victim});
        } else if (decides && s.hold.count < 4096) { // (seven views of one place in one operation: each has to have the bytes)
            ++counts.spill_holders;
            counts.max_holders = (std::max<u64>)(counts.max_holders, s.hold.count + 1);
        } else {
            ++counts.all_busy;
            return false;
        }
    }
    Put(s.hold, k);
    return true;
}

void Book::DropHolder(Stretch& s, Key k, u64 bytes) noexcept {
    if (!s.hold.Has(k)) return;
    s.hold.Drop(k);
    if (s.hold.count == 0) { // the newest bytes are gone
        ++counts.lost;
        counts.lost_bytes += bytes;
        LoseAll(s);
    }
}

/// M, G, Q: k is not there any more (its place or its view has gone, its save has ended). Where nobody is left memory holds from this step on,
/// though its bytes are older: a page nobody counts opens, the game stores there without telling, and these bytes have to be loaded later.
/// Counted as lost. The same where a copy of our own lies over the last holder and brought bytes that are not the newest (J).
void Book::HolderGoes(Stretch& s, Key k, u64 bytes) noexcept {
    DropHolder(s, k, bytes);
    if (decides && IsLost(s)) OnlyHolder(s, Memory);
}

Name Book::Enter(Kind kind, u64 size) {
    std::scoped_lock lock{mutex};
    return NewName(kind, size);
}

void Book::MovePlace(Name v, Reach lost, u64 size) {
    Held held{*this};
    Entry* const e = Find(v);
    if (!e) return;
    WalkParts(held, v, lost, [&](u64 a, u64 b, Stretch& s, Key k) { HolderGoes(s, k, b - a); });
    ForgetNotes(v, lost);
    e->size = size;
    e->written = {};
    Renew(*e, e->held != e->size || e->size == 0);
}

u64 Book::PartNumber(Name v) const noexcept {
    const Entry* const e = Find(v);
    return e ? e->parted.load() + e->losses.load() : 0;
}
u64 Book::LossNumber(Name v) const noexcept {
    const Entry* const e = Find(v);
    return e ? e->parted.load() + e->losses.load() + e->gone.load() : 0;
}
bool Book::KeepSole(Name v, u64 version, u64 a, u64 b, Reach reach) {
    Entry* const e = Find(v);
    if (!e || reach.empty() || version != e->placement.load(std::memory_order_acquire)) return false;
    const u64 number = PartNumber(v); // BEFORE the look (else a loss in between stays unseen)
    bool sole = true;
    VisitParts(v, reach, [&](u64, u64, const Stretch& s, Key k) { return sole = s.hold.count == 1 && s.hold.Has(k) && s.due.size() == 0; });
    if (!sole) return false;
    e->soles.Keep(v, version, a, b, number);
    return true;
}
bool Book::KeepHolds(Name v, u64 version, u64 a, u64 b, Reach reach) {
    Entry* const e = Find(v);
    if (!e || version != e->placement.load(std::memory_order_acquire)) return HoldsAll(v, reach);
    const u64 number = e->gone.load(std::memory_order_acquire) + e->losses.load(std::memory_order_acquire); // BEFORE the look, as in KeepSole
    if (!HoldsAll(v, reach)) return false;
    if (a || b) e->holds.Keep(v, version, a, b, number);
    return true;
}
void Book::Entry::Parts::Keep(Name v, u64 version, u64 a, u64 b, u64 number) {
    if (name != v || placement != version) {
        parts.clear();
        name = v;
        placement = version;
    }
    const auto it = std::ranges::find_if(parts, [&](const Sole& p) { return p.a == a && p.b == b; });
    if (it != parts.end()) {
        it->number = number, it->used = ++uses;
        return;
    }
    if (parts.size() >= Most) parts.erase(std::ranges::min_element(parts, {}, [&](const Sole& p) { return p.number != number ? 0 : p.used; }));
    parts.push_back({a, b, number, ++uses});
}
void Book::ForgetHolds(Name v) noexcept {
    if (Entry* const e = Find(v)) e->holds.parts.clear();
}
bool Book::Entry::Parts::Stands(Name v, u64 version, u64 a, u64 b, u64 number) const noexcept {
    if (name != v || placement != version) return false;
    const auto it = std::ranges::find_if(parts, [&](const Sole& p) { return p.number == number && (b ? p.b && p.a <= a && b <= p.b : p.a == a && !p.b); });
    if (it == parts.end()) return false;
    it->used = ++uses;
    return true;
}
bool View::Sole(u64 a, u64 b) const noexcept {
    if (!Live()) return false;
    return slot->soles.Stands(name, slot->placement.load(std::memory_order_acquire), a, b,
                              slot->parted.load(std::memory_order_acquire) + slot->losses.load(std::memory_order_acquire)); // (both only rise)
}
bool View::Holds(u64 a, u64 b) const noexcept {
    return Live() && slot->holds.Stands(name, slot->placement.load(std::memory_order_acquire), a, b,
                                        slot->gone.load(std::memory_order_acquire) + slot->losses.load(std::memory_order_acquire));
}
bool BoundProofs::Marked(u64 stamp, const View& view, u64 begin, u64 end) {
    Open(stamp);
    if (!view.Live()) return false;
    const Book::Entry& e = *view.slot;
    const u64 placement = e.placement.load(std::memory_order_acquire), losses = e.losses.load(std::memory_order_acquire);
    const u64 number = losses + e.gone.load(std::memory_order_acquire); // BEFORE the question
    if (e.stale.load(std::memory_order_acquire) && !view.KeptAt(begin, end, placement, losses)) return false;
    last = view.name, last_begin = begin, last_end = end;
    if (e.bound.stamp != stamp || e.bound.at >= views.size()) { // (another renderer counts its operations from 0 again)
        e.bound = {stamp, views.size()};
        views.push_back({view, placement, number});
        return true;
    }
    const Proof& first = views[e.bound.at]; // (a later proof never renews an earlier one)
    moved |= first.view.name != view.name || first.placement != placement || first.number != number;
    return true;
}
BoundProofs::Door BoundProofs::Ask(u64 stamp, bool draw) const noexcept {
    if (now != stamp || (draw && !vertices)) return Door::NoBinds;
    if (unproved || uses != settled) return Door::Unproved;
    if (moved) return Door::Moved;
    for (const Proof& p : views) {
        const Book::Entry& e = *p.view.slot;
        if (!p.view.Live() || e.placement.load(std::memory_order_acquire) != p.placement) return Door::Placed;
        if (e.losses.load(std::memory_order_acquire) + e.gone.load(std::memory_order_acquire) != p.number) return Door::Moved;
    }
    return Door::Stands;
}
View Book::Borrow(Name v) const noexcept {
    return {v, Find(v)};
}
void Book::Placed(Name v, u64 version) noexcept {
    if (Entry* const e = Find(v)) e->placement.store(version, std::memory_order_release);
}
bool View::Kept(u64 begin, u64 end) const noexcept {
    return Live() && KeptAt(begin, end, slot->placement.load(std::memory_order_acquire), slot->losses.load(std::memory_order_acquire));
}
bool View::KeptAt(u64 begin, u64 end, u64 placement, u64 losses) const noexcept {
    const auto& kept = slot->kept;
    if (begin >= end || kept.name != name || kept.placement != placement || kept.losses != losses) return false;
    const auto it = std::ranges::upper_bound(kept.ranges, begin, {}, &Range::lo);
    return it != kept.ranges.begin() && end <= std::prev(it)->hi;
}
bool Book::HoldsAll(Name v, Reach reach) const noexcept {
    bool all = true; // (a long range lets a waiting store in between: the number of losses was read before all of it)
    VisitParts(v, reach, [&](u64, u64, const Stretch& s, Key k) { return all = s.hold.Has(k); });
    return all;
}
bool Book::MemoryAhead(Name v, Reach reach, u64& elsewhere) const noexcept {
    bool ahead = false; // (a store's bit and a page without a mark are memory's alone: Visit says so)
    elsewhere = 0;
    VisitParts(v, reach, [&](u64 a, u64 b, const Stretch& s, Key k) {
        if (s.hold.Has(k)) return true;
        elsewhere += b - a;
        return !(ahead = s.hold.Has(Memory));
    });
    return ahead;
}
/// `looks`: where a mark is missing the bytes of the reach on those pages are asked, not those of the marked ones. A page is marked only if v holds all of it; the game writes the data of
/// the next draws beside those of this one, so such a page never is.
bool Book::KeepMarked(Name v, u64 version, u64 begin, u64 end, Reach reach, MarkLoss* count, bool looks) {
    Entry* const e = Find(v);
    if (!e || !version || version != e->placement.load(std::memory_order_acquire) || begin >= end || reach.empty()) return false;
    u64 left = end - begin;
    for (const Part& p : reach) {
        if (p.lo >= p.hi || p.hi - p.lo > left) return false;
        left -= p.hi - p.lo;
    }
    if (left) return false;
    const u64 losses = e->losses.load(std::memory_order_acquire); // BEFORE the first mark (else a loss in between stays unseen)
    auto& kept = e->kept;
    if (looks) {
        Lent<Part> rest;
        Unmarked(v, reach, rest);
        if (!rest.empty() && !HoldsAll(v, rest)) return false;
    } else if (!AllMarked(v, reach)) {
        return false;
    }
    if (kept.name != v || kept.placement != version || kept.losses != losses) {
        // Count only proofs replaced under the same name and mapping, not fresh or recycled slots.
        if (count && kept.name == v && kept.placement == version) {
            ++count->changed;
            if (losses - kept.losses == 1) {
                ++count->once;
                count->ranges += kept.ranges.size();
                const auto it = std::ranges::upper_bound(kept.ranges, begin, {}, &Range::lo);
                count->same += it != kept.ranges.begin() && end <= std::prev(it)->hi;
            }
        }
        kept.ranges.clear();
        kept.name = v;
        kept.placement = version;
        kept.losses = losses;
    }
    auto& ranges = kept.ranges;
    if (ranges.size() >= Entry::MostKept) { // (they outlive the losses beside them)
        ranges.clear();
        if (count) ++count->full;
    }
    auto first = std::ranges::lower_bound(ranges, begin, {}, &Range::hi);
    if (first == ranges.end() || first->lo > end) {
        ranges.insert(first, {begin, end});
    } else {
        auto last = std::ranges::upper_bound(first, ranges.end(), end, {}, &Range::lo);
        first->lo = (std::min)(begin, first->lo);
        first->hi = (std::max)(end, std::prev(last)->hi);
        ranges.erase(std::next(first), last);
    }
    return true;
}

Book::Load Book::KeepLoad(Name v, u64 version, Reach reach) {
    Entry* const e = Find(v);
    if (!gained || !e || !version || version != e->placement.load(std::memory_order_acquire))
        return Loading(v, reach);
    auto& proof = e->no_load;
    const bool moved = proof.name != v || proof.placement != version;
    if (moved) {
        // Usually one run, even for thousands of rows. Coalesce consecutive rows on
        // the way in, then sort and join any islands (including 10,12,11).
        auto& blocks = proof.blocks;
        blocks.clear();
        for (const Part& p : reach) {
            if (p.lo >= p.hi) continue;
            if (((p.hi - 1) >> page_bits) >= pages) {
                blocks.clear();
                break;
            }
            const u64 a = (p.lo >> page_bits) >> BlockBits;
            const u64 b = ((p.hi - 1) >> page_bits) >> BlockBits;
            if (!blocks.empty() && a <= blocks.back().second + 1 && b + 1 >= blocks.back().first) {
                blocks.back().first = (std::min)(blocks.back().first, a);
                blocks.back().second = (std::max)(blocks.back().second, b);
            } else {
                blocks.emplace_back(a, b);
            }
        }
        if (blocks.size() > 1) {
            std::ranges::sort(blocks);
            size_t count = 0;
            for (const auto& b : blocks) {
                if (count && b.first <= blocks[count - 1].second + 1)
                    blocks[count - 1].second = (std::max)(blocks[count - 1].second, b.second);
                else
                    blocks[count++] = b;
            }
            blocks.resize(count);
        }
    }
    const u64 before = proof.Sum(gained.get()), losses = LossNumber(v); // BEFORE the first look, even if VisitParts yields
#ifdef NX2_COH_DIAG
    const u64 landed = proof.Sum(landings.get());
#endif
    Load load = Loading(v, reach);
    const bool keep = !load.memory && !proof.blocks.empty(); // (also of one that lacks nothing: LacksNothing may refuse it all the same)
#ifdef NX2_COH_DIAG
    if (proof.gains && proof.name == v) {
        if (moved) load.fall = Load::Fall::Moved;
        else if (before != proof.sum) load.fall = landed != proof.landings ? Load::Fall::Landing : Load::Fall::Changed;
    }
    proof.landings = landed;
    load.kept = keep;
#endif
    proof.name = v;
    proof.placement = version;
    proof.sum = before;
    proof.gains = keep ? gained.get() : nullptr;
    proof.losses = losses;
    proof.later = false;
    return load;
}
void Book::KeepLater(Name v, u64 version) noexcept {
    Entry* const e = Find(v);
    if (!e || !gained || e->no_load.name != v || e->no_load.placement != version || e->no_load.blocks.empty()) return;
    e->no_load.gains = gained.get();
    e->no_load.later = true;
}

u64 Book::Gains(const SnapshotProof& proof) const noexcept {
    u64 sum = 0;
    for (const auto& [first, last] : proof.blocks) for (u64 b = first; b <= last; ++b) sum += gained[b].load(std::memory_order_acquire);
    return sum;
}
void Book::Prove(Name v, u64 version, Reach reach, SnapshotProof& proof) const {
    proof.name = 0;
    proof.blocks.clear();
    proof.lacked.clear();
    if (!gained || !version) return;
    for (const Part& p : reach) {
        if (p.lo >= p.hi || (p.hi - 1) >> page_bits >= pages) return;
        proof.blocks.emplace_back(p.lo >> page_bits >> BlockBits, (p.hi - 1) >> page_bits >> BlockBits);
    }
    proof.sum = Gains(proof); // BEFORE the walk: who takes a byte from v from here on is seen by it, or raises the sum
    u64 before = 0;
    for (const Part& p : reach) {
        VisitParts(v, {&p, 1}, [&](u64 a, u64 b, const Stretch& s, Key k) {
            if (s.hold.Has(k)) return true;
            const u32 lo = static_cast<u32>(before + (a - p.lo)), hi = static_cast<u32>(before + (b - p.lo));
            if (!proof.lacked.empty() && lo - proof.lacked.back().second < 256) proof.lacked.back().second = hi;
            else proof.lacked.emplace_back(lo, hi);
            return true;
        });
        before += p.hi - p.lo;
    }
    proof.name = v;
    proof.placement = version;
}
bool Book::Stands(const SnapshotProof& proof, Name v, u64 version) const noexcept {
    return proof.name != 0 && proof.name == v && proof.placement == version && Gains(proof) == proof.sum;
}

bool Book::Clean(Name v) const noexcept {
    const Entry* const e = Find(v);
    return e && !e->stale.load(std::memory_order_acquire);
}
/// Under the lock, in the step that takes the bytes from k.
void Book::ForgetPages(Key k, u64 lo, u64 hi) noexcept {
    if (!all_of || plant.load(std::memory_order_relaxed) == Plant::MarkStays) return;
    for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi; ++page) {
        if (all_of[page].load(std::memory_order_relaxed) == k) all_of[page].store(0, std::memory_order_seq_cst);
    }
    for (u32 i = 0; plant.load(std::memory_order_relaxed) == Plant::BlockPassed && i < 4; ++i) std::this_thread::yield(); // (held between its two steps)
    for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi; page = (page / BlockPages + 1) * BlockPages) ForgetBlock(page);
}
/// v has no place there any more
void Book::ForgetNotes(Name v, Reach reach) noexcept {
    if (!notes.load(std::memory_order_relaxed)) return;
    for (const Part& p : reach) ForgetPages((v | p.edge) | NothingOwed, p.lo, p.hi);
}
void Book::ForgetBlock(u64 page) noexcept {
    if (plant.load(std::memory_order_relaxed) == Plant::BlockStays) return;
    if (auto& block = block_of[page / BlockPages]; block.load(std::memory_order_seq_cst) != 0) block.store(0, std::memory_order_seq_cst);
}
u64 Book::MarkedUntil(Key k, u64 page, u64 last) const noexcept {
    const auto unmarked = [&](u64 from, u64 to, std::memory_order order) {
        while (from < to && all_of[from].load(order) == k) ++from;
        return from;
    };
    const u64 end = (std::min)(last, pages);
    while (page < end) {
        const u64 first = page / BlockPages * BlockPages, stop = (std::min)(end, first + BlockPages);
        auto& block = block_of[page / BlockPages];
        if (block.load(std::memory_order_acquire) != k) {
            if (const u64 at = unmarked(page, stop, std::memory_order_acquire); at < stop) return at;
            if (page == first && stop == first + BlockPages) { // (all of it, seen in one walk)
                const bool looks_first = plant.load(std::memory_order_relaxed) == Plant::BlockLooksFirst;
                for (u32 i = 0; looks_first && i < 4; ++i) std::this_thread::yield();
                block.store(k, std::memory_order_seq_cst); // first said, then looked: who clears a page mark meanwhile is seen here, or clears this too
                if (const u64 at = looks_first ? stop : unmarked(first, stop, std::memory_order_seq_cst); at < stop) {
                    block.store(0, std::memory_order_seq_cst);
                    return at;
                }
            }
        }
        page = stop;
    }
    return page;
}
bool Book::AllMarked(Key k, u64 lo, u64 hi) const noexcept {
    const u64 last = (hi + (u64{1} << page_bits) - 1) >> page_bits;
    return all_of && (lo >= hi || MarkedUntil(k, lo >> page_bits, last) >= last);
}
bool Book::AllMarked(Name v, Reach reach) const noexcept {
    return std::ranges::all_of(reach, [&](const Part& p) { return AllMarked(v | p.edge, p.lo, p.hi); });
}
void Book::Unmarked(Name v, Reach reach, std::vector<Part>& rest) const {
    rest.clear();
    if (const Entry* const e = Find(v); !all_of || !e || !e->marked) { // (none of its pages was ever marked, as with every image: nothing to search)
        for (const Part& p : reach) if (p.lo < p.hi) rest.push_back(p);
        return;
    }
    for (const Part& p : reach) {
        const Key k = v | p.edge;
        for (u64 at = p.lo; at < p.hi;) {
            if (all_of) at = (std::max)(at, MarkedUntil(k, at >> page_bits, (p.hi + (u64{1} << page_bits) - 1) >> page_bits) << page_bits);
            if (at >= p.hi) break;
            const u64 stop = (std::min)(p.hi, ((at >> page_bits) + 1) << page_bits);
            if (!rest.empty() && rest.back().hi == at && rest.back().edge == p.edge) rest.back().hi = stop;
            else rest.push_back({at, stop, p.edge});
            at = stop;
        }
    }
}
bool Book::Owed(Name v, Reach reach, std::vector<Part>& rest) const {
    if (!notes.load(std::memory_order_relaxed)) return Unmarked(v, reach, rest), false;
    rest.clear();
    bool noted = false;
    for (const Part& p : reach) {
        const Key k = v | p.edge;
        const u64 last = (std::min)(pages, (p.hi + (u64{1} << page_bits) - 1) >> page_bits);
        for (u64 at = p.lo; at < p.hi;) {
            const u64 from = MarkedUntil(k, at >> page_bits, last);
            u64 page = from;
            while (page < last && all_of[page].load(std::memory_order_acquire) == (k | NothingOwed)) ++page;
            noted |= page != from;
            at = (std::max)(at, page << page_bits);
            if (at >= p.hi) break;
            if (page != from) continue; // (a mark may follow)
            const u64 stop = (std::min)(p.hi, ((at >> page_bits) + 1) << page_bits);
            if (!rest.empty() && rest.back().hi == at && rest.back().edge == p.edge) rest.back().hi = stop;
            else rest.push_back({at, stop, p.edge});
            at = stop;
        }
    }
    return noted;
}
u64 Book::OwedAllTheSame(Name v, Reach reach) const {
    if (!notes.load(std::memory_order_relaxed)) return 0;
    std::scoped_lock lock{mutex};
    u64 wrong = 0;
    for (const Part& p : reach) {
        const Key k = v | p.edge;
        for (u64 page = p.lo >> page_bits; page < pages && page << page_bits < p.hi; ++page) {
            if (all_of[page].load(std::memory_order_seq_cst) != (k | NothingOwed)) continue;
            bool owed = false;
            Visit((std::max)(p.lo, page << page_bits), (std::min)(p.hi, (page + 1) << page_bits), [&](u64, u64, const Stretch& s) { return !(owed = s.hold.Has(Memory) && !s.hold.Has(k)); });
            wrong += owed && all_of[page].load(std::memory_order_seq_cst) == (k | NothingOwed);
        }
    }
    return wrong;
}
void Book::MarkPages(Name v, Reach reach) {
    if (!all_of) return;
    const bool looks_first = plant.load(std::memory_order_relaxed) == Plant::MarkLooksFirst, part = plant.load(std::memory_order_relaxed) == Plant::MarkPart;
    std::unique_lock lock{mutex, std::defer_lock};
    u32 held = 0;
    for (const Part& p : reach) {
        const Key k = v | p.edge;
        const u64 size = u64{1} << page_bits, last = (std::min)(pages, (part ? p.hi + size - 1 : p.hi) >> page_bits);
        for (u64 page = (part ? p.lo : p.lo + size - 1) >> page_bits; page < last; ++page) {
            if (all_of[page].load(std::memory_order_relaxed) == k) { // over what is marked by whole blocks and without the lock, as Unmarked
                if (lock) lock.unlock();
                page = MarkedUntil(k, page, last);
                if (page >= last) break;
            }
            if (all_of[page].load(std::memory_order_relaxed) == (k | NothingOwed)) { // (true until somebody takes it back, and then it is looked at again)
                if (lock) lock.unlock();
                continue;
            }
            if (lock && ++held == 64) lock.unlock(); // (a store that waits goes in between)
            if (!lock) {
                held = 0;
                lock.lock();
            }
            Entry* const e = Find(v);
            if (!e) return;
            const Key before = all_of[page].load(std::memory_order_relaxed);
            if (before == k || before == (k | NothingOwed)) continue;
            const auto owes = [&] { // whether memory has a byte there that v lacks: then neither the mark nor the note is true
                bool owed = false;
                Visit((std::max)(p.lo, page << page_bits), (std::min)(p.hi, (page + 1) << page_bits), [&](u64, u64, const Stretch& s) { return !(owed = s.hold.Has(Memory) && !s.hold.Has(k)); });
                return owed;
            };
            // Looked at before anything is said: a page beside which the game stores is asked for at each bind, and all of it would be taken back at once.
            // (Only the first and the last page of a part can have bytes that this bind did not ask for.)
            if (!looks_first && (page == p.lo >> page_bits || page + 1 == last) && owes()) {
                if (before != 0) {
                    all_of[page].store(0, std::memory_order_seq_cst);
                    ForgetBlock(page);
                }
                continue;
            }
            e->marked = true;
            if (!looks_first) all_of[page].store(k, std::memory_order_seq_cst); // first said, then looked: a store that is under way is seen here, or takes it back
            bool all = true;
            Visit((std::max)(p.lo, page << page_bits), (std::min)(p.hi, (page + 1) << page_bits), [&](u64, u64, const Stretch& s) { return all = s.hold.Has(k); });
            for (u32 i = 0; looks_first && i < 4; ++i) std::this_thread::yield();
            if (looks_first ? all : !all) all_of[page].store(all ? k : 0, std::memory_order_seq_cst);
            if (!all) { // the same order for the note: a store that leaves its bits meanwhile is seen here, or takes the note back
                notes.store(true, std::memory_order_relaxed);
                all_of[page].store(k | NothingOwed, std::memory_order_seq_cst);
                const bool owed = owes();
                if (owed) all_of[page].store(0, std::memory_order_seq_cst);
                else note_pages[page / BlockPages] |= u64{1} << (page % BlockPages);
#ifdef NX2_COH_DIAG
                counts.notes_none += !owed;
                counts.notes_none_pushed += !owed && before != 0 && NameOf(before & ~NothingOwed) != v;
#endif
            }
            if (before != 0 || !all) ForgetBlock(page);
        }
    }
}
bool Book::Alone(Name v) const noexcept {
    const Entry* const e = Find(v);
    if (!e || !e->alone.load(std::memory_order_acquire)) return false;
    quick.fetch_add(1, std::memory_order_relaxed);
    return true;
}

u64 Book::Take(Name v, Reach reach, std::vector<Move>& plan, bool memory_only) noexcept {
    const Enters enters{*this};
    Held held{*this};
    held.plan = &plan;
    plan.clear();
    Entry* const e = Find(v);
    if (!e) return 0;
    ++counts.takes;
    Busy(v);
    if (!e->stale.load(std::memory_order_relaxed)) {
        ++counts.clean;
        return 0;
    }
    if (e->marked && AllMarked(v, reach)) {
        ++counts.clean;
        return 0;
    }
    // Only who takes all of its place is not stale after it, and it says so first: whatever a store leaves behind the bits' taking
    // makes it stale again.
    u64 bytes = 0, without = 0;
    for (const Part& p : reach) bytes += p.hi - p.lo;
    const bool whole = (bytes == e->size || plant.load(std::memory_order_relaxed) == Plant::PartClears) && bytes != 0, late = plant.load(std::memory_order_relaxed) == Plant::StaleLate;
    if (whole && !late) e->stale.store(false, std::memory_order_seq_cst);
    const auto from_memory = [&](Key k, u64 a, u64 b) {
        if (!plan.empty() && plan.back().from == Memory && plan.back().to == k && plan.back().hi == a) plan.back().hi = b;
        else plan.push_back({Memory, k, a, b}), ++counts.moves;
        counts.moved_bytes += b - a;
    };
    const auto passes = [&](u64 bytes_, const Stretch& s, Key k) { // (the whole key: through another edge it lacks them)
        if (s.hold.Has(k)) return true;
        if (!memory_only || s.hold.Has(Memory)) return false;
        counts.guessed_skipped += bytes_;
        return true;
    };
    const auto each = [&](u64 a, u64 b, Stretch& s, Key k) {
        if (passes(b - a, s, k)) return;
        // Memory first, then a view, then a save (its bytes lie apart); v's own other edge only if nobody else has the
        // bytes: its move may be in this very plan, and be refused.
        const auto worth = [&](Key x) {
            return x == Memory ? 0 : NameOf(x) == v ? 3 : IsSave(x) ? 2 : 1;
        };
        const Key from = *std::min_element(s.hold.begin(), s.hold.end(), [&](Key x, Key y) { return worth(x) < worth(y); });
        Busy(NameOf(from));
        if (!AddHolder(s, k)) {
            without += b - a;
            return;
        }
        plan.push_back({from, k, a, b});
        ++counts.moves;
        counts.moved_bytes += b - a;
        Thin(held, s, b - a);
    };
    for (size_t n = 0; n < reach.size(); ++n) { // on a page that has its name the bits are what it lacks
        if (n + 1 < reach.size()) if (n += WalkRows(held, v, reach.subspan(n), each); n == reach.size()) break;
        const Part& p = reach[n];
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        Split(
            k, p.lo, p.hi, [&](u64 first, u64 last) {
                const size_t before = plan.size();
                TakeAll(first, last, [&](u64 a, u64 b) { from_memory(k, a, b); }, true);
                // Split retains no table across this pause and reads the next word afresh.
                held.Breathe((last - first + plan.size() - before) / 8 + 1);
            },
            [&](u64 lo, u64 hi) { Walk(held, lo, hi, Asking{&held, [&](u64 a, u64 b, Stretch& s) { each(a, b, s, k); }, [&](u64 n_, const Stretch& s) { return passes(n_, s, k); }}); });
    }
    if (whole && late) e->stale.store(false, std::memory_order_seq_cst);
    if (whole && bytes == e->size && (e->held != e->size && e->held + FetchedHoles(*e) != e->size)) {
        e->stale.store(true, std::memory_order_release);
    }
    return without;
}

/// O, on the way: the rest of a walk that has come over too many stretches forgets everybody but an operation under way where
/// memory has the bytes. That joins what stores have cut up.
void Book::Thin(const Held& held, Stretch& s, u64 bytes) {
    if (held.steps <= crowded || s.hold.count < 2 || !s.hold.Has(Memory)) return;
    ++counts.thinned;
    counts.thinned_bytes += bytes;
    for (const Key k : Keys{s.hold}) {
        const Entry* const e = Find(NameOf(k));
        if (k != Memory && !(e && e->busy)) s.hold.Drop(k);
    }
}

void Book::JoinOperation(std::span<const Name> views) {
    std::scoped_lock lock{mutex};
    for (const Name v : views) Busy(v);
}

void Book::NobodyBusy() noexcept {
    for (const Name v : busy) {
        if (Entry* const e = Find(v)) e->busy = false;
    }
    busy.clear();
}
void Book::EndOperation() noexcept {
    std::scoped_lock lock{mutex};
    NobodyBusy();
}

void Book::Refused(const Move& move) noexcept {
    Held held{*this};
    Walk(held, move.lo, move.hi, [&](u64 a, u64 b, Stretch& s) {
        if (s.hold.count > 1) DropHolder(s, move.to, b - a);
    });
}

u64 Book::Instead(const Keys& were, Key writer, u64 lo, u64 hi) {
    const Enters enters{*this};
    Held held{*this};
    u64 bytes = 0;
    if (!Find(NameOf(writer))) return 0;
    Walk(held, lo, hi, [&](u64 a, u64 b, Stretch& s) {
        // 3.7x (row F): every store and every write strikes all others, so if one of those who refused still holds, nothing newer has come. A save that
        // landed meanwhile or somebody who joined says nothing against it: these have the older bytes too.
        const bool same = s.hold == were, holds = std::any_of(were.begin(), were.end(), [&](Key k) { return s.hold.Has(k); });
        counts.instead_changed += !same;
        if (!holds) return;
        counts.instead_by_one += !same;
        counts.instead_by_one_bytes += same ? 0 : b - a;
        bytes += b - a;
        OnlyHolder(s, writer);
    });
    counts.refused_writer += bytes;
    return bytes;
}

void Book::StoredIn(Stretch& s) noexcept {
    OnlyHolder(s, Memory);
    if (plant.load(std::memory_order_relaxed) != Plant::StoreLeavesDue) s.due.key.clear();
}

bool Book::Bare(u64 lo, u64 hi) const noexcept {
    if (!words || lo >= hi || (hi - 1) >> page_bits >= pages) return false;
    // Marked is for stores: a named page can take a store bit without locking, but
    // it can still have a newer view. Visit resolves both kinds of mask bit.
    u64 page = lo >> page_bits;
    const u64 stop = ((hi - 1) >> page_bits) + 1;
    while (page + BlockPages <= stop) {
        if (page % BlockPages == 0 && !nonempty[page / BlockPages].load(std::memory_order_seq_cst)) {
            page += BlockPages;
        } else if (words[page++].load(std::memory_order_seq_cst) != NoStretch) {
            return false;
        }
    }
    for (; page < stop; ++page) {
        if (words[page].load(std::memory_order_seq_cst) != NoStretch) return false;
    }
    return true;
}

bool Book::MayWindow(u64 lo, u64 hi, bool* copy) const noexcept {
    if (copy) *copy = false;
    if (lo >= hi) return false;
#ifdef NX2_COH_DIAG
    asker.store(pthread_self(), std::memory_order_relaxed);
    if (NothingLacks(lo, hi)) return ++by_number, true;
    if (Bare(lo, hi)) return ++by_bare, true;
    std::scoped_lock lock{mutex};
    const bool all = AllInMemory(lo, hi, copy);
    ++(all ? walk_yes : walk_no);
    return all;
#else
    if (NothingLacks(lo, hi) || Bare(lo, hi)) return true;
    std::scoped_lock lock{mutex};
    return AllInMemory(lo, hi, copy);
#endif
}
bool Book::NothingLacks(u64 lo, u64 hi) const noexcept {
    if (!lacking || lo >= hi || (hi - 1) >> page_bits >= pages) return false;
    const u64 block = BlockPages << page_bits;
    for (u64 i = lo / block; i <= (hi - 1) / block; ++i) {
        if (lacking[i].load(std::memory_order_seq_cst) != 0) return false;
    }
    return true;
}
#ifdef NX2_COH_DIAG
bool Book::WindowByWalk(u64 lo, u64 hi, u64& steps) const noexcept {
    std::scoped_lock lock{mutex};
    auto it = stretches.lower_bound(lo);
    if (it != stretches.begin() && std::prev(it)->second.end > lo) --it;
    for (; it != stretches.end() && it->first < hi; ++it) ++steps;
    return AllInMemory(lo, hi);
}
#endif
u64 Book::LackingWrong() const {
    std::scoped_lock lock{mutex};
    return LackingSums();
}
u64 Book::LackingSums() const {
    if (!lacking) return 0;
    const u64 block = BlockPages << page_bits, blocks = pages / BlockPages + 1;
    std::vector<u32> sums(blocks);
    for (const auto& [lo, s] : stretches) { // (the table itself: Visit would go by the bits too)
        Pieces(s, lo, s.end, [&](u64 at, u64 stop, const Stretch& run) {
            for (; Lacks(run) && at < stop && at >> page_bits < pages;) {
                const u64 end = (std::min)(stop, (at / block + 1) * block);
                sums[at / block] += static_cast<u32>(end - at);
                at = end;
            }
            return true;
        });
    }
    u64 wrong = 0;
    for (u64 i = 0; i < blocks; ++i) wrong += sums[i] != lacking[i].load(std::memory_order_relaxed);
    return wrong;
}
bool Book::StandsIn(Name v, Reach reach) const noexcept {
    if (std::ranges::all_of(reach, [&](const Part& p) { return Bare(p.lo, p.hi); })) return !reach.empty();
    std::scoped_lock lock{mutex};
    // (two questions: the first is asked of megabytes and needs no walk over their bits; the second is over at the first byte that is lacking)
    if (!std::ranges::all_of(reach, [&](const Part& p) { return AllInMemory(p.lo, p.hi); })) return false;
    bool lacks = false;
    for (const Part& p : reach) {
        Visit(p.lo, p.hi, [&](u64, u64, const Stretch& s) { return !(lacks = !s.hold.Has(v | p.edge)); });
        if (lacks) return true;
    }
    return false;
}

template <class F>
bool Book::VisitHeld(u64 lo, u64 hi, F&& look) const {
    std::unique_lock lock{mutex, std::defer_lock};
    const auto plain = [&](u64 at) { return words && at >> page_bits < pages && words[at >> page_bits].load(std::memory_order_seq_cst) == NoStretch; };
    const auto next = [&](u64 at) { return (std::min)(hi, ((at >> page_bits) + 1) << page_bits); };
    for (bool on = true; lo < hi;) {
        if (plain(lo)) {
            lo = next(lo);
            continue;
        }
        const u64 from = lo;
        while (lo < hi && !plain(lo)) lo = next(lo);
        if (!lock.owns_lock()) lock.lock();
        Visit(from, lo, [&](u64, u64, const Stretch& s) { return on = look(s); });
        if (!on) break;
    }
    return !lock.owns_lock();
}
void Book::OnlyIn(Name v, Reach reach, bool unsaved, const std::function<void(size_t part, u64 lo, u64 hi)>& each) const noexcept {
    std::unique_lock lock{mutex, std::defer_lock};
    for (size_t i = 0; i < reach.size(); ++i) {
        const Part& p = reach[i];
        if (Bare(p.lo, p.hi)) continue; // (memory's alone)
        if (!lock.owns_lock()) lock.lock();
        Visit(p.lo, p.hi, [&](u64 a, u64 b, const Stretch& s) {
            if (s.hold.Has(v | p.edge) && !s.hold.Has(Memory) && !(unsaved && std::any_of(s.hold.begin(), s.hold.end(), IsSave))) each(i, a, b);
            return true;
        });
    }
}
bool Book::MemoryHas(u64 lo, u64 hi, bool& by_word) const noexcept {
    if (by_word = BlockHasAll(lo, hi); by_word) return true;
    bool has = true;
    by_word = VisitHeld(lo, hi, [&](const Stretch& s) { return has = s.hold.Has(Memory); });
    return has;
}
bool Book::OwedByCopy(u64 lo, u64 hi, bool saves_only) const noexcept {
    if (BlockHasAll(lo, hi)) return false;
    bool found = false;
    (void)VisitHeld(lo, hi, [&](const Stretch& s) {
        if (s.hold.Has(Memory)) return true;
        bool save = false, view = false, copy = false;
        for (const Key k : s.hold) {
            if (k == Lost) continue;
            if (IsSave(k)) {
                save = true;
                continue;
            }
            const Entry* const e = Find(NameOf(k));
            view |= e != nullptr;
            copy |= e && e->kind == Kind::Buffer;
        }
        found = (copy && !saves_only) || (save && !view);
        return !found;
    });
    return found;
}
bool Book::LackedBy(Kind kind, u64 lo, u64 hi, bool& by_word) const noexcept {
    if (by_word = BlockHasAll(lo, hi); by_word) return false;
    bool found = false;
    by_word = VisitHeld(lo, hi, [&](const Stretch& s) {
        found = !s.hold.Has(Memory) && std::any_of(s.hold.begin(), s.hold.end(), [&](Key k) {
            const Entry* const e = k == Lost || IsSave(k) ? nullptr : Find(NameOf(k));
            return e && e->kind == kind;
        });
        return !found;
    });
    return found;
}

bool Book::Marked(u64 lo, u64 hi) const noexcept {
    if (!words || lo >= hi || (hi - 1) >> page_bits >= pages) return true;
    if (lo >> page_bits == (hi - 1) >> page_bits) {
        const u32 word = words[lo >> page_bits].load(std::memory_order_relaxed);
        return word != NoStretch && word < Named;
    }
    u32 any = 0;
    for (u64 page = lo >> page_bits; page <= (hi - 1) >> page_bits; ++page) any |= words[page].load(std::memory_order_relaxed);
    return any != 0;
}

void Book::Stored(u64 lo, u64 hi) {
    if (plant.load(std::memory_order_relaxed) == Plant::StoreDeaf && (lo >> 6) % 37 == 0) return;
    std::atomic_thread_fence(std::memory_order_seq_cst); // (the bytes are written: see `marks`)
    const u64 page = lo >> page_bits;
    const bool one = words && lo < hi && page == (hi - 1) >> page_bits && page < pages;
    if (const u32 word = one ? words[page].load(std::memory_order_seq_cst) : 0; word >= Named) {
        if (LeaveBits(word, page, lo, hi)) return;
    } else if (one ? word == NoStretch : !Marked(lo, hi)) {
        unheard.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Room is recovered on the recorder between operations, never on a store.
    Held held{*this};
    ++counts.stores;
    Walk(held, lo, hi, [&](u64, u64, Stretch& s) { StoredIn(s); });
    if (words) ClearBits(lo, hi); // (its own, if the page lost its name while it left them)
    if (one && words[page].load(std::memory_order_relaxed) == Stretches_) {
        SetWord(page, Hot);
        // Only the first ordinary store tries. A failed page stays hot for its next acceptance.
        NamePages(Memory, page << page_bits, (page + 1) << page_bits);
    }
}

void Book::GivenAway(u64 lo, u64 hi) {
    Held held{*this};
    ++counts.given_away;
    Walk(held, lo, hi, [&](u64, u64, Stretch& s) { StoredIn(s); });
}

void Book::CoverParts(Held& held, Name v, Reach reach) {
    if (!Find(v)) return; // (gone meanwhile)
    ++counts.sure;
    const auto alone = [this](u64, u64, Stretch& s, Key k) {
        OnlyHolder(s, k);
    };
    const bool folds = plant.load(std::memory_order_relaxed) != Plant::CoverUnfolded;
    for (size_t n = 0; n < reach.size(); ++n) {
        if (folds && n + 1 < reach.size()) if (n += WalkRows(held, v, reach.subspan(n), alone, true); n == reach.size()) break;
        const Part& p = reach[n];
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        Split(
            k, p.lo, p.hi, [&](u64 first, u64 last) {
                TakeAll(first, last, [](u64, u64) {}, false);
                WriteMixed(k, first, last, true);
                ClearShared(first, last);
            },
            [&](u64 lo, u64 hi) {
                const auto cover = [&](u64, u64, Stretch& s) {
                    OnlyHolder(s, k);
                };
                if (u64 all = ~u64{0}; plant.load(std::memory_order_relaxed) == Plant::CoverUnfolded) Change(lo, hi, all, cover);
                else Walk(held, lo, hi, Shaped{&held, cover}); // (another one's pages are folded there first)
                NamePages(k, lo, hi);
            });
    }
}
void Book::Covered(Name v, Reach reach) {
    if (Alone(v) && Clean(v)) return; // (one word)
    const Enters enters{*this};
    Held held{*this};
    CoverParts(held, v, reach);
    SayAlone(v, true);
}

/// `taken`: v lacks a byte only because something newer came since its Take, and that stays. Not taken (step 3): the chip wrote
/// among bytes v never had, so what is newest there is partly in v and partly was somewhere else.
void Book::WriteParts(Held& held, Name v, Reach reach, bool taken) {
    ++counts.writes;
    Entry* const e = Find(v);
    if (!e) return;
    if (e->alone.load(std::memory_order_relaxed)) {
        ++counts.alone;
        return;
    }
    const Part one = reach.size() == 1 ? reach.front() : Part{};
    const bool repeated = e->written.lo < e->written.hi &&
        (e->written_parts.empty() ? one.lo < one.hi && e->written.edge == one.edge && e->written.lo <= one.lo && one.hi <= e->written.hi
                                  : std::ranges::equal(reach, e->written_parts));
    if (repeated && !AnyInk(*e)) {
        ++counts.repeated;
        return;
    }
    const bool anywhere = plant.load(std::memory_order_relaxed) == Plant::WriteAnywhere;
    const u64 breaths = held.breaths;
    bool everywhere = true;
    const auto each = [&](u64 a, u64 b, Stretch& s, Key k) {
        if (s.hold.Has(k) || anywhere) return OnlyHolder(s, k);
        ++counts.left;
        counts.left_bytes += b - a;
        everywhere = false;
        if (taken) Thin(held, s, b - a);
        if (taken || IsLost(s)) return;
        counts.untaken_bytes += b - a;
        OnlyHolder(s, Lost);
    };
    for (size_t n = 0; n < reach.size(); ++n) { // a page that has its name stays as it is: a byte with a bit was stored since its Take
        if (!anywhere && n + 1 < reach.size()) if (n += WalkRows(held, v, reach.subspan(n), each, true); n == reach.size()) break;
        const Part& p = reach[n];
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        if (anywhere) {
            Walk(held, p.lo, p.hi, [&](u64 a, u64 b, Stretch& s) { each(a, b, s, k); });
            continue;
        }
        const auto walk = [&](u64 lo, u64 hi) {
            Walk(held, lo, hi, Shaped{&held, [&](u64 a, u64 b, Stretch& s) { each(a, b, s, k); }});
            NamePages(k, lo, hi);
        };
        Split(
            k, p.lo, p.hi, [&](u64 first, u64 last) {
                const u64 lo = first << page_bits, hi = last << page_bits;
                bool lacks = false;
                for (u64 a = lo, b = hi; !taken && !lacks && a < hi; a = std::exchange(b, hi)) lacks = InkRun(a, b) == Has::Not;
                const u64 mixed = InkOf(first)->mixed >> (first % InkPages);
                if (lacks || (!taken && static_cast<u64>(std::countr_zero(mixed)) < last - first)) return walk(lo, hi); // step 3: may be Lost
                everywhere &= WriteMixed(k, first, last, false);
                ClearShared(first, last, true);
            }, walk);
    }
    // Not if somebody may have come in between; nor with bytes it never had: a store there does not tell v.
    if (held.breaths == breaths && everywhere) {
        e->written = one;
        e->written_parts.clear();
        if (reach.size() > 1) {
            e->written = {~u64{0}, 0};
            for (const Part& p : reach) {
                e->written.lo = (std::min)(e->written.lo, p.lo);
                e->written.hi = (std::max)(e->written.hi, p.hi);
            }
            e->written_parts.assign(reach.begin(), reach.end());
        }
    }
}
void Book::Written(Name v, Reach reach) {
    if (Alone(v)) return; // (one word)
    const Enters enters{*this};
    Held held{*this};
    WriteParts(held, v, reach, true);
    SayAlone(v, false);
}

/// W4: where outputs of different views lie over each other, all at once, by who holds the bytes now. `where`: those places.
void Book::Together(Held& held, std::span<const Output> outputs, bool merged, std::vector<Range>& where, MergeMembers* members) {
    struct Piece {
        u64 lo, hi;
        size_t output;
        Key key;
    };
    // A draw normally has a handful of disjoint targets. Do not sort hundreds of GOB
    // runs to prove what their enclosing ranges already prove. An overlap still goes
    // through the exact sweep below, including two views of the same memory.
    if (outputs.size() <= 16) {
        std::array<Range, 16> bounds;
        bool overlap = false;
        for (size_t i = 0; i < outputs.size() && !overlap; ++i) {
            Range r{~u64{0}, 0};
            for (const Part& p : outputs[i].reach) {
                overlap |= p.edge != outputs[i].reach.front().edge;
                r.lo = (std::min)(r.lo, p.lo);
                r.hi = (std::max)(r.hi, p.hi);
            }
            for (size_t j = 0; j < i; ++j) overlap |= bounds[j].lo < r.hi && r.lo < bounds[j].hi;
            bounds[i] = r;
        }
        if (!overlap) return;
    }
    std::vector<Piece> pieces;
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (!Find(outputs[i].view)) continue;
        for (const Part& p : outputs[i].reach) pieces.push_back({p.lo, p.hi, i, outputs[i].view | p.edge});
    }
    std::ranges::sort(pieces, {}, &Piece::lo);
    bool any = false;
    u64 reached = 0;
    for (const Piece& p : pieces) {
        any |= p.lo < reached;
        reached = (std::max)(reached, p.hi);
    }
    if (!any) return;
    std::vector<u64> cuts;
    for (const Piece& p : pieces) cuts.push_back(p.lo), cuts.push_back(p.hi);
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::vector<Piece> here;
    auto next = pieces.begin();
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        std::erase_if(here, [&](const Piece& p) { return p.hi <= cuts[i]; });
        for (; next != pieces.end() && next->lo == cuts[i]; ++next) here.push_back(*next);
        const auto other = [&](const Piece& p) { return p.key != here.front().key; };
        if (std::ranges::none_of(here, other)) continue; // (one view alone, or one bound twice)
        std::ranges::sort(here, [](const Piece& a, const Piece& b) {
            return a.output == b.output ? a.key < b.key : a.output < b.output;
        });
        const auto covers = std::find_if(here.rbegin(), here.rend(), [&](const Piece& p) { return outputs[p.output].covers; });
        const std::span<const Piece> after{covers.base(), here.end()}; // (those written after the last one that covers)
        Walk(held, cuts[i], cuts[i + 1], [&](u64 a, u64 b, Stretch& s) {
            ++counts.both;
            if (!after.empty() && !merged) { // each lacks what the others wrote
                counts.unmerged_bytes += b - a;
                return OnlyHolder(s, Lost);
            }
            if (members && !after.empty()) { // (one that surely covers has the bytes, whoever holds them)
                if (covers != here.rend()) members->Add(covers->key, a, b);
                for (const Piece& p : after) if (s.hold.Has(p.key)) members->Add(p.key, a, b);
            }
            const Piece* last = covers != here.rend() ? &*covers : nullptr;
            const bool first_one = plant.load(std::memory_order_relaxed) == Plant::OneOfBoth;
            for (const Piece& p : after) {
                if (s.hold.Has(p.key) && !(first_one && last)) last = &p;
            }
            if (!last) {
                counts.both_left += b - a;
                return;
            }
            OnlyHolder(s, last->key);
        });
        if (!where.empty() && where.back().hi == cuts[i]) where.back().hi = cuts[i + 1];
        else where.push_back({cuts[i], cuts[i + 1]});
    }
}

bool Book::Accepted(std::span<const Output> outputs, bool merged, MergeMembers* members, bool ends) {
    // One word for each. Two that are each the only holder of all of their place share no byte of it, and one that is shows none twice: nothing lies over
    // anything either (W4).
    if (!outputs.empty() && std::ranges::all_of(outputs, [&](const Output& o) { return Alone(o.view) && (!o.covers || Clean(o.view)); })) return false;
    // Asked of what is accepted here, not of what was taken; and before the lock, for it looks only at the outputs. "Apart" is what the sort in Together would find.
    const bool over = SeveralKeys(outputs) && !Apart(outputs).value_or(false);
    const Enters enters{*this};
    Held held{*this};
    std::vector<Range> done;
    if (over) Together(held, outputs, merged, done, members);
    std::vector<Part> rest;
    for (const Output& o : outputs) {
        Reach reach = o.reach;
        if (!done.empty()) {
            rest.clear();
            for (const Part& p : o.reach) {
                u64 at = p.lo;
                for (auto d = std::ranges::partition_point(done, [&](const Range& r) { return r.hi <= p.lo; }); d != done.end() && d->lo < p.hi; ++d) {
                    if (at < d->lo) rest.push_back({at, d->lo, p.edge});
                    at = d->hi;
                }
                if (at < p.hi) rest.push_back({at, p.hi, p.edge});
            }
            reach = rest;
        }
        if (reach.empty()) continue;
        if (o.covers) CoverParts(held, o.view, reach);
        else WriteParts(held, o.view, reach, merged);
    }
    for (const Output& o : outputs) SayAlone(o.view, o.covers);
    if (ends) NobodyBusy();
    return ends;
}

Name Book::Save(Name v, Reach reach, std::vector<Range>& where, bool beside) {
    const Enters enters{*this};
    Held held{*this};
    Busy(v);
    return SaveParts(held, v, reach, where, beside);
}
/// Q in one hold: E, W2 and S. Nobody can come in between, so nobody has to be busy.
Name Book::Report(Reach reach, boost::container::small_vector<Range, 1>& where, Name& save) {
    const Enters enters{*this};
    Held held{*this};
    u64 size = 0;
    for (const Part& p : reach) size += p.hi - p.lo;
    where.clear();
    save = Memory;
    const Name v = NewName(Kind::Query, size);
    if (!v) return v;
    save = NewName(Kind::Save, 0);
    if (save) Find(save)->report = true;
    ++counts.sure;
    // CoverParts and SaveParts in one walk: it covers (W2), and what it covers is saved (S). A page it has alone gets no name, the save would fold it at once.
    for (const Part& p : reach) {
        const Key k = v | (plant.load(std::memory_order_relaxed) == Plant::NoEdge ? 0 : p.edge);
        const auto change = [&](u64 a, u64 b, Stretch& s) {
            OnlyHolder(s, k);
            if (save) AddSave(s, save, Kind::Query, a, b, where);
        };
        if (!ChangeOne(held, p.lo, p.hi, change)) Walk(held, p.lo, p.hi, change);
    }
    SayAlone(v, true);
    if (save && where.empty()) {
        EndName(*Find(save));
        save = Memory;
    }
    counts.saves += save != Memory;
    return v;
}
// Q: an old result may still be due without holding its bytes. It must not be
// copied over a newer value the destination has already taken. No T or new holder.
void Book::ReportCopies(std::span<ReportCopy> copies) const noexcept {
    std::scoped_lock lock{mutex};
    for (ReportCopy& c : copies) {
        c.mask = 0;
        c.held = false;
        if (!c.target) continue;
        const Entry* const q = Find(c.report);
        const Entry* const save = Find(c.save);
        if (q && save && !q->stale.load(std::memory_order_acquire) && save->owed == q->size) {
            c.mask = (1U << c.size) - 1;
            continue;
        }
        Visit(c.place, c.place + c.size, [&](u64 lo, u64 hi, const Stretch& s) {
            if (q && save && s.hold.Has(c.report) && s.due.Has(c.save)) {
                c.mask |= ((1U << (hi - lo)) - 1) << (lo - c.place);
            } else if (s.hold.Has(c.target)) {
                c.held = true;
            }
            return true;
        });
    }
}

/// ... and its end: its save first, then the report itself.
u64 Book::ReportEnds(Name report, Reach reach, Name save, std::span<const Range> where) {
    Held held{*this};
    const u64 owed = save ? EndSaveParts(held, save, where) : 0;
    LeaveParts(held, report, reach);
    return owed;
}
/// The save of [a, b), whose newest bytes are not in memory, is under way.
template <class Ranges>
void Book::AddSave(Stretch& s, Name save, Kind of, u64 a, u64 b, Ranges& where) {
    if (!AddHolder(s, save)) return;
    if (plant.load(std::memory_order_relaxed) != Plant::SaveNoDue) {
        s.due.key.push_back(save);
        counts.due_most = (std::max<u64>)(counts.due_most, s.due.size());
        if (s.due.size() > Dues::Inline) {
            ++counts.seventh_save;
            counts.due_extra_bytes += b - a;
            (of == Kind::Image ? counts.due_image_bytes : of == Kind::Buffer ? counts.due_buffer_bytes : counts.due_report_bytes) += b - a;
        }
    }
    if (!where.empty() && where.back().hi == a) where.back().hi = b;
    else where.push_back({a, b});
}
Name Book::SaveParts(Held& held, Name v, Reach reach, std::vector<Range>& where, bool beside) {
    where.clear();
    const Entry* const source = Find(v);
    if (!source) return Memory;
    const Name save = NewName(Kind::Save, 0);
    if (!save) return Memory;
    if (source->kind == Kind::Query) Find(save)->report = true;
    WalkParts(held, v, reach, [&](u64 a, u64 b, Stretch& s, Key k) {
        if (!s.hold.Has(k) || s.hold.Has(Memory) || s.due.Has(save) ||
            (!beside && std::any_of(s.hold.begin(), s.hold.end(), IsSave))) return;
        AddSave(s, save, source->kind, a, b, where);
    });
    if (where.empty()) {
        EndName(*Find(save));
        return Memory;
    }
    ++counts.saves;
    return save;
}

void Book::Landing(Name save, u64 lo, u64 hi, std::vector<Range>& where) const {
    std::scoped_lock lock{mutex};
    where.clear();
    Visit(lo, hi, [&](u64 a, u64 b, const Stretch& s) {
        const bool newest = plant.load(std::memory_order_relaxed) != Plant::LandNewest || s.hold.Has(save);
        if (s.due.Has(save) && newest) where.push_back({a, b});
        return true;
    });
}

void Book::Provisional(Name save, u64 lo, u64 hi) {
    Held held{*this};
    Walk(held, lo, hi, [&](u64, u64, Stretch& s) {
        const auto own = std::find(s.due.begin(), s.due.end(), save);
        if (own != s.due.end()) s.due.key.erase(s.due.key.begin(), own);
    });
}

/// L in one stretch. False: the save has nothing to bring there.
bool Book::LandIn(Stretch& s, Name save, u64 bytes) noexcept {
    const auto own = std::find(s.due.begin(), s.due.end(), save);
    if (own == s.due.end()) return false;
    const auto at = own - s.due.begin();
    if (plant.load(std::memory_order_relaxed) == Plant::OlderStays) {
        s.due.Drop(save);
    } else {
        s.due.key.erase(s.due.key.begin(), s.due.key.begin() + at + 1);
    }
    if (s.hold.Has(save)) { // memory takes its place
        s.hold.Drop(save);
        if (!s.hold.Has(Memory)) Put(s.hold, Memory); // (another save of the same bytes was here first)
    } else {
        ++counts.overtaken;
        counts.overtaken_bytes += bytes;
    }
    return true;
}

void Book::Landed(Name save, u64 lo, u64 hi) {
    Held held{*this};
    ++counts.landings;
    Walk(held, lo, hi, [&](u64 a, u64 b, Stretch& s) { LandIn(s, save, b - a); });
}
u64 Book::LandedWithout(Name save, std::span<const Range> places) {
    Held held{*this};
    u64 named = 0;
    for (const Range& r : places) {
        Walk(held, r.lo, r.hi, [&](u64 a, u64 b, Stretch& s) {
            if (s.due.size() != 1) return;
            named += s.hold.Has(save) ? b - a : 0;
            LandIn(s, save, b - a);
        });
    }
    return named;
}
u32 Book::Permits(Name save, u64 lo, u64 hi, bool& newer) const noexcept {
    u32 mask = 0;
    bool any = false, all_newer = true;
    {
        std::scoped_lock lock{mutex};
        Visit(lo, hi, [&](u64 a, u64 b, const Stretch& s) {
            any = true;
            // A save name has the monotonically increasing birth above the slot.
            all_newer &= s.due.size() != 0 && s.due.key.back() > save;
            if (s.due.Has(save)) mask |= ((1U << (b - a)) - 1) << (a - lo);
            return true;
        });
    }
    newer = any && all_newer;
    return mask;
}
bool Book::Done(Name save) const noexcept {
    std::scoped_lock lock{mutex};
    const Entry* const e = Find(save);
    return !e || e->owed == 0;
}

u64 Book::EndSave(Name save, std::span<const Range> where) {
    Held held{*this};
    return EndSaveParts(held, save, where);
}
u64 Book::EndSaveParts(Held& held, Name save, std::span<const Range> where) {
    Entry* const e = Find(save);
    if (!e) return 0;
    const u64 owed = e->owed;
    for (const Range& r : where) {
        if ((e->held | e->owed) == 0) break; // (all landed: nothing names it any more)
        Walk(held, r.lo, r.hi, [&](u64 a, u64 b, Stretch& s) {
            s.due.Drop(save);
            if (s.hold.Has(save)) HolderGoes(s, save, b - a);
        });
    }
    EndName(*e);
    return owed;
}

bool Book::AllInMemory(u64 lo, u64 hi, bool* copy) const noexcept {
    // (Visit's answer, but asked at every draw of a range of megabytes: where nobody stands or memory is among the holders no bit can change it)
    auto it = stretches.lower_bound(lo);
    if (it != stretches.begin() && std::prev(it)->second.end > lo) --it;
    for (; it != stretches.end() && it->first < hi; ++it) {
        const Stretch& s = it->second;
        if (!s.band && s.hold.Has(Memory) && s.due.size() == 0) continue;
        const u64 a = (std::max)(lo, it->first), b = (std::min)(hi, s.end);
        if (s.band ? Kinds(s, a, b, [](u64, u64, const Stretch& run) { return !Lacks(run); }) : InkCovers(a, b)) continue; // (between two rows)
        if (copy && !s.hold.Has(Memory) && !std::any_of(s.hold.begin(), s.hold.end(), IsSave)) {
            *copy = std::any_of(s.hold.begin(), s.hold.end(), [&](Key k) {
                const Entry* const e = Find(NameOf(k));
                return e && e->kind == Kind::Buffer;
            });
        }
        return false;
    }
    return true;
}
/// A page: looked at and struck in one hold, however many stretches it has.
bool Book::ReportKey(Key key) const noexcept {
    const Entry* const e = Find(NameOf(key));
    return e && e->report;
}

bool Book::IsReport(Key key) const noexcept {
    std::scoped_lock lock{mutex};
    return ReportKey(key);
}

u64 Book::HeldAfterOpen(u64 lo, u64 hi, u64& already_lost) const {
    already_lost = 0;
    std::scoped_lock lock{mutex};
    u64 bytes = 0;
    Visit(lo, hi, [&](u64 a, u64 b, const Stretch& s) {
        const auto other = [&](Key k) { return k != Memory && k != Lost && !ReportKey(k); };
        if (std::any_of(s.hold.begin(), s.hold.end(), other) ||
            std::any_of(s.due.begin(), s.due.end(), other)) bytes += b - a;
        else if (IsLost(s)) already_lost += b - a;
        return true;
    });
    return bytes;
}

bool Book::Open(u64 lo, u64 hi, u64* force_save, bool keep_reports) {
    std::scoped_lock lock{mutex};
    while (lo < hi && FoldSome(lo, hi) < hi) {}
    if (keep_reports) {
        const auto report = [&](Key k) { return ReportKey(k); };
        bool may = true;
        Visit(lo, hi, [&](u64, u64, const Stretch& s) {
            if (!std::all_of(s.due.begin(), s.due.end(), report)) ++counts.blocked_save;
            else if (s.hold.Has(Memory) || std::any_of(s.hold.begin(), s.hold.end(), report)) return true;
            // F: after the recorder exhausted the real saves, there is nothing to wait for.
            // Still inspect the entire page: no real save may be passed.
            else if (force_save && std::none_of(s.hold.begin(), s.hold.end(), IsSave)) return true;
            else if (const Entry* e = Find(NameOf(s.hold.key[0])); e && e->kind == Kind::Image) ++counts.blocked_image;
            else if (e && e->kind == Kind::Buffer) ++counts.blocked_buffer;
            else ++counts.blocked_other;
            return may = false;
        });
        ++(may ? counts.opened : counts.refused_open);
        if (u64 all = ~u64{0}; may) Change(lo, hi, all, [&](u64 a, u64 b, Stretch& s) {
            if (force_save && !s.hold.Has(Memory) && std::none_of(s.hold.begin(), s.hold.end(), report)) {
                *force_save += b - a;
                OnlyHolder(s, Memory); // F, not a store: leave owed reports in due
            }
            counts.open_reports += s.due.size() != 0;
            for (const Key k : Keys{s.hold}) if (k != Memory && !report(k)) s.hold.Drop(k);
        });
        return may;
    }
    const bool may = AllInMemory(lo, hi);
    ++(may ? counts.opened : counts.refused_open);
    if (u64 all = ~u64{0}; may) Change(lo, hi, all, [&](u64, u64, Stretch& s) { StoredIn(s); });
    return may;
}

void Book::SoleIn(Name v, Reach reach, std::vector<Range>& out) const {
    out.clear();
    VisitParts(v, reach, [&](u64 a, u64 b, const Stretch& s, Key) {
        if (std::all_of(s.hold.begin(), s.hold.end(), [&](Key k) { return NameOf(k) == v; })) {
            if (!out.empty() && out.back().hi == a) out.back().hi = b;
            else out.push_back({a, b});
        }
        return true;
    });
}

void Book::Leave(Name v, Reach all) {
    Held held{*this};
    LeaveParts(held, v, all);
}
void Book::LeaveParts(Held& held, Name v, Reach all) {
    Entry* const e = Find(v);
    if (!e) return;
    ++counts.ended;
    for (const Part& p : all) {
        if (e->held == 0) break; // (nothing names it any more)
        WalkParts(held, v, {&p, 1}, [&](u64 a, u64 b, Stretch& s, Key k) {
            if (s.hold.Has(k)) HolderGoes(s, k, b - a); // (what was nobody's before may be what a view that stays shows)
        });
    }
    ForgetNotes(v, all);
    EndName(*e);
}

std::pair<size_t, size_t> Book::KeepRoom(bool discard) {
    Held held{*this};
    const u64 enough = limit - limit / 4;
    if (Room() <= limit) {
        if (Room() <= enough) room_after = room_idle = room_at = 0; // (another scene: the next time over the limit it walks at once. Not from just below: a walk can end there, and a few pieces would bring the next one)
        return {};
    }
    const auto busy_one = [&](Key k) {
        const Entry* const e = Find(NameOf(k));
        return e && e->busy;
    };
    if (room_after != 0 && stretches.size() < room_after + room_after / 4) {
        const auto can_go = [&](const Stretch& s) {
            return s.hold.count > 1 && std::any_of(s.hold.begin(), s.hold.end(), [&](Key k) { return k != Memory && (!IsSave(k) || s.hold.Has(Memory)) && !busy_one(k) && !ReportKey(k); });
        };
        constexpr u32 Some = 256; // (under the lock, once a picture: 330,000 pieces are read in 22 seconds)
        auto it = stretches.lower_bound(room_at);
        for (u32 i = 0; i < Some && it != stretches.end(); ++i, ++it) {
            const Stretch& s = it->second;
            room_idle += s.band ? std::any_of(s.band->runs.begin(), s.band->runs.end(), can_go) : can_go(s);
        }
        const bool walk = room_idle >= room_after / 4;
        room_at = it == stretches.end() ? 0 : it->first;
        if (room_at == 0) room_idle = 0;
        if (!walk) return {};
    }
    ++counts.room_passes;
    const size_t before = stretches.size();
    const auto all = [&](auto&& change) {
        if (!stretches.empty()) Walk(held, stretches.begin()->first, std::prev(stretches.end())->second.end, change);
    };
    // O: whoever is not needed where memory has the bytes; then all but one of several views.
    all([&](u64, u64, Stretch& s) {
        for (const Key k : Keys{s.hold}) {
            if (s.hold.Has(Memory) && k != Memory && !busy_one(k) && !ReportKey(k)) s.hold.Drop(k);
        }
    });
    if (Room() > enough) {
        all([&](u64, u64, Stretch& s) {
            for (const Key k : Keys{s.hold}) {
                if (s.hold.count > 1 && !IsSave(k) && k != Memory && !busy_one(k) && !ReportKey(k)) s.hold.Drop(k);
            }
        });
    }
    if (discard && Room() > enough) LoseRoom(held, enough); // observer only, never authoritative bytes
    counts.room_joined += before - (std::min)(before, stretches.size());
    room_after = stretches.size();
    room_idle = room_at = 0;
    return {before, room_after};
}

#include "video_core/nx2_coh_book_step3.inc"

} // namespace VideoCommon::CohBook

