// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The words and bits of pages: how a store tells the book without its lock where one view alone has the page (the page
// mask). Two stores into one page never run at once: each holds the page's stripe from its bytes
// until it is told (order 1). Everything here but LeaveBits runs under the book's lock.

Book::Ink* Book::InkOf(u64 page) const noexcept {
    return inks[page / InkPages].load(std::memory_order_acquire);
}

void Book::SetWord(u64 page, u32 word) noexcept {
    const u32 was = words[page].load(std::memory_order_relaxed);
    if (was == word) return;
    if ((was == Hot) != (word == Hot)) hot[page / InkPages].store(static_cast<u16>(hot[page / InkPages].load(std::memory_order_relaxed) + (word == Hot ? 1 : -1)), std::memory_order_relaxed);
    if ((was >= Named) != (word >= Named)) {
        InkOf(page)->named.fetch_add(word >= Named ? 1 : ~u32{0}, std::memory_order_relaxed);
        const u32 index = (was >= Named ? was : word) >> 8;
        chunks[index / Chunk].load()[index % Chunk].pages += word >= Named ? 1 : ~u32{0};
    }
    auto& count = nonempty[page / BlockPages];
    if (was == NoStretch) count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
    words[page].store(word, std::memory_order_seq_cst);
    if (word == NoStretch) count.store(count.load(std::memory_order_relaxed) - 1, std::memory_order_seq_cst);
}

/// A store, under its page's stripe and without the lock; its bytes are written. False: the page has another word meanwhile, so the
/// bits may have come too late: the ordinary way.
bool Book::LeaveBits(u32 word, u64 page, u64 lo, u64 hi) noexcept {
    const Plant fault = plant.load(std::memory_order_relaxed);
    if (fault == Plant::InkDeaf && (lo >> 2) % 61 == 0) return true;
    if (fault == Plant::NameClears) std::this_thread::yield(); // (else the page seldom gets its name again in between)
    // Ink storage lives as long as the book. Pin before checking the slot: either a recycler sees
    // the pin, or this store sees the detachment. Recheck both identities after publishing: the
    // same name can already be back on this page with another table.
    Ink* const table = InkOf(page);
    if (!table) return false;
    Ink& ink = *table;
    ++ink.writers;
    if (inks[page / InkPages].load() != table) {
        --ink.writers;
        return false;
    }
    const u64 first = (page % InkPages) * 64, start = page << page_bits;
    if (fault == Plant::MarkBeforeBits && all_of) {
        all_of[page].store(0, std::memory_order_seq_cst);
        ForgetBlock(page);
        for (u32 i = 0; i < 4; ++i) std::this_thread::yield();
    }
    u64 touched = 0;
    for (u64 at = lo - start; at < hi - start;) {
        touched |= u64{1} << at / 64;
        const u64 bit = at % 64, count = (std::min)(hi - start - at, 64 - bit);
        ink.bits[first + at / 64].fetch_or((count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit, std::memory_order_seq_cst);
        at += count;
    }
    for (u32 i = 0; fault == Plant::AskBits && i < 4; ++i) std::this_thread::yield(); // (held between its two steps)
    ink.which[page % InkPages].fetch_or(touched, std::memory_order_seq_cst); // (then what leads to them: who takes them comes the other way)
    if (auto& dirty = ink.dirty[page % InkPages / 64]; !(dirty.load(std::memory_order_seq_cst) >> page % 64 & 1)) dirty.fetch_or(u64{1} << page % 64, std::memory_order_seq_cst);
    gained[page >> BlockBits].fetch_add(1, std::memory_order_release); // behind the bits, on both ways out: memory has these bytes alone
    if (fault == Plant::NameClears) std::this_thread::yield();
    const bool changed = words[page].load() != word || inks[page / InkPages].load() != table;
    --ink.writers;
    if (changed && fault != Plant::InkOnce) {
        looked_again.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (u32 i = 0; fault == Plant::ShareQuiet && i < 4; ++i) std::this_thread::yield(); // (held between its two steps)
    Entry& e = chunks[(word >> 8) / Chunk].load(std::memory_order_acquire)[(word >> 8) % Chunk];
    e.alone.store(false, std::memory_order_seq_cst);
    e.stale.store(true, std::memory_order_seq_cst);
    for (u32 i = 0; fault == Plant::PassBlind && i < 4; ++i) std::this_thread::yield(); // (held between its two steps)
    if (fault != Plant::MarkBeforeBits && all_of) { // (behind the bits: whoever says it later sees them)
        for (u32 i = 0; fault == Plant::BlockPassed && i < 4; ++i) std::this_thread::yield();
        const bool marked = all_of[page].load(std::memory_order_seq_cst) != 0;
        if (fault == Plant::BlockFirst) ForgetBlock(page);
        for (u32 i = 0; fault == Plant::BlockFirst && i < 4; ++i) std::this_thread::yield();
        if (marked) all_of[page].store(0, std::memory_order_seq_cst);
        if (fault != Plant::BlockFirst && (marked || fault != Plant::BlockPassed)) ForgetBlock(page); // (behind the page mark, for the same reason)
    }
    e.Lost(lo, hi); // after the bits, flags and page mark; the name may already be gone, so touch only atomics
#ifdef NX2_COH_DIAG
    any_loss.fetch_add(1, std::memory_order_relaxed);
#endif
    inked.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void Book::ClearBits(u64 lo, u64 hi) noexcept {
    for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi; ++page) {
        Ink* const ink = InkOf(page);
        if (!ink || !(ink->dirty[page % InkPages / 64].load() >> page % 64 & 1)) continue;
        const u64 start = page << page_bits, end = (std::min)(hi, (page + 1) << page_bits) - start;
        for (u64 at = (std::max)(lo, start) - start; at < end;) {
            const u64 bit = at % 64, count = (std::min)(end - at, 64 - bit);
            ink->bits[(page % InkPages) * 64 + at / 64].fetch_and(~((count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit), std::memory_order_seq_cst);
            at += count;
        }
    }
}

// Page words contain an entry slot and edge. Under the book lock the slot cannot be reused.
Key Book::PageOwner(u64 page) const noexcept {
    const u32 word = words[page].load(std::memory_order_relaxed), index = word >> 8;
    return chunks[index / Chunk].load(std::memory_order_relaxed)[index % Chunk].name.load(std::memory_order_relaxed) | EdgeOf(word);
}

// A mixed Take can hold a byte through a fetched bit over a hole of the raw tree.
// This is only needed when the raw sum is short; never turn a stale flag off here.
u64 Book::FetchedHoles(const Entry& e) const {
    if (!e.pages) return 0;
    const Name v = e.name.load(std::memory_order_relaxed);
    u64 fetched = 0;
    for (const u32 chunk : e.chunks) {
        const Ink* const ink = inks[chunk].load(std::memory_order_relaxed);
        if (!ink) continue;
        for (u64 left = ink->mixed & ink->shared_pages[0]; left; left &= left - 1) {
            const u64 page = u64{chunk} * InkPages + static_cast<u64>(std::countr_zero(left));
            if (NameOf(PageOwner(page)) != v) continue;
            const u64 end = (page + 1) << page_bits;
            u64 at = page << page_bits;
            auto it = stretches.upper_bound(at);
            if (it != stretches.begin() && std::prev(it)->second.end > at) --it;
            while (at < end) {
                const u64 stop = it == stretches.end() ? end : (std::min)(it->first, end);
                for (u64 lo = at, hi = stop; lo < stop; lo = std::exchange(hi, stop)) {
                    if (InkRun(lo, hi) == Has::NotAlone) fetched += hi - lo;
                }
                if (stop == end) break;
                at = it->second.end;
                ++it;
            }
        }
    }
    return fetched;
}

/// The only non-memory holder, if any. Holes in the tree are memory alone. Inspect raw stretches,
/// not the masked view: a bit cannot make a second holder, debt or clear eligible.
Key Book::Candidate(u64 page, bool& mixed) const noexcept {
    const u64 lo = page << page_bits, hi = (page + 1) << page_bits;
    auto it = stretches.upper_bound(lo);
    if (it != stretches.begin() && std::prev(it)->second.end > lo) --it;
    Key k = Memory;
    mixed = false;
    for (; it != stretches.end() && it->first < hi; ++it) {
        const Stretch& s = it->second;
        if (s.band || s.due.size() || IsLost(s)) return Memory;
        mixed |= it->first > lo || s.end < hi || s.hold.count != 1;
        for (const Key x : s.hold) {
            if (x == Memory) continue;
            if (k && k != x) return Memory;
            k = x;
        }
    }
    return k;
}

/// each(lo, hi) for the bytes of the page with a bit; they have none after it.
template <class F>
void Book::TakeBits(u64 page, F&& each, bool mixed) noexcept {
    Ink* const ink = InkOf(page);
    const u64 start = page << page_bits, in = page % InkPages;
    const u64 stores = ink->Published(in, true);
    u64 which = stores;
    std::array<u64, 64> holes;
    if (mixed && plant.load(std::memory_order_relaxed) != Plant::BitsOnly) {
        ++counts.mixed_taken;
        holes.fill(0);
        // Missing raw bytes not fetched yet, unioned with the stores in address order.
        const Key k = PageOwner(page);
        Visit(start, (page + 1) << page_bits, [&](u64 lo, u64 hi, const Stretch& s) {
            if (s.hold.Has(k)) return true;
            for (u64 at = lo - start; at < hi - start;) {
                const u64 bit = at % 64, n = (std::min)(hi - start - at, 64 - bit);
                holes[at / 64] |= (n == 64 ? ~u64{0} : (u64{1} << n) - 1) << bit;
                which |= u64{1} << (at / 64);
                at += n;
            }
            return true;
        });
    } else {
        mixed = false;
    }
    if (!which) return;
    Range run;
    for (; which != 0; which &= which - 1) {
        const u64 i = static_cast<u64>(std::countr_zero(which));
        auto& bits = ink->bits[(page % InkPages) * 64 + i];
        const u64 taken = (stores >> i & 1) ? bits.exchange(0, std::memory_order_seq_cst) : 0;
        for (u64 left = mixed ? taken | holes[i] : taken; left != 0;) {
            const u32 from = static_cast<u32>(std::countr_zero(left)), count = static_cast<u32>(std::countr_one(left >> from));
            const u64 lo = start + i * 64 + from, hi = lo + count;
            if (run.hi != lo || run.lo == run.hi) {
                if (run.lo < run.hi) each(run.lo, run.hi);
                run.lo = lo;
            }
            run.hi = hi;
            left = from + count == 64 ? 0 : left >> (from + count) << (from + count);
        }
    }
    if (run.lo < run.hi) each(run.lo, run.hi);
}

/// Whether a Take by k has nothing to bring on a mixed page that names k. k's mark covers every byte of the page: k has it in the stretches, or has fetched it over
/// a hole there; who takes one from k under the lock takes the mark in the same hold. It does not cover a store without the lock, which leaves its bits first and
/// clears the mark last: between the two the mark still stands, so the store bit is asked after it. A store that comes later still says `stale` behind this Take.
/// Under the lock, both in one go and anew after each pause. The whole key: the word would also fit a view that had the slot before.
bool Book::PassesOver(Key k, u64 page) noexcept {
    if (!all_of || all_of[page].load(std::memory_order_seq_cst) != k) return false;
    const bool stored = InkOf(page)->dirty[0].load(std::memory_order_seq_cst) >> page % InkPages & 1;
#ifdef NX2_COH_DIAG
    counts.pass_stored += stored;
    if (stored && plant.load(std::memory_order_relaxed) != Plant::PassBlind) return false;
    if (counts.passed++ % PassLook == 0) { // against the stretches and the bits. (A store that came since the look above is no fault)
        bool lacks = false;
        Visit(page << page_bits, (page + 1) << page_bits, [&](u64, u64, const Stretch& s) { return !(lacks = !s.hold.Has(k)); });
        ++counts.pass_looked;
        counts.pass_wrong += lacks && (stored || !(InkOf(page)->dirty[0].load(std::memory_order_seq_cst) >> page % InkPages & 1));
    }
    return true;
#else
    return !stored;
#endif
}

/// The same for pages [first, last), all in one Ink and of one name. `fetched`: by the one they name.
template <class F>
void Book::TakeAll(u64 first, u64 last, F&& each, bool fetched) noexcept {
    const Ink& ink = *InkOf(first);
    const Key k = PageOwner(first);
    for (u64 page = first; page < last;) {
        const u64 left = (ink.dirty[0].load() | (fetched ? ink.mixed : 0)) >> page % 64;
        if (left == 0) {
            page = (page / 64 + 1) * 64;
            continue;
        }
        page += static_cast<u64>(std::countr_zero(left));
        if (page < last && !(fetched && PassesOver(k, page))) {
            TakeBits(page, [&](u64 lo, u64 hi) {
                if (fetched) Share(page, lo, hi);
                each(lo, hi);
            }, fetched && (ink.mixed >> (page % InkPages) & 1));
        }
        ++page;
    }
}

/// Who the page names has fetched the bytes: both have them, so it is not `alone`. Said here too: the store that left the bits may
/// not have come to that yet, and a drawing on the quick way would leave memory named for bytes that only the view has.
void Book::Share(u64 page, u64 lo, u64 hi) noexcept {
    Ink& ink = *InkOf(page);
    if (plant.load(std::memory_order_relaxed) != Plant::ShareQuiet) {
        const u32 index = words[page].load(std::memory_order_relaxed) >> 8;
        chunks[index / Chunk].load(std::memory_order_acquire)[index % Chunk].alone.store(false, std::memory_order_seq_cst);
        ++chunks[index / Chunk].load(std::memory_order_acquire)[index % Chunk].parted; // (3.7l)
    }
    const u64 in = page % InkPages, start = page << page_bits;
    for (u64 at = lo - start; at < hi - start;) {
        const u64 bit = at % 64, count = (std::min)(hi - start - at, 64 - bit);
        ink.shared[in * 64 + at / 64] |= (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
        ink.shared_which[in] |= u64{1} << at / 64;
        at += count;
    }
    ink.shared_pages[in / 64] |= u64{1} << in % 64;
}
// W3 changes only effective holders. A raw hole can have been fetched, a raw holder struck
// by a store. Neither a retained bit nor a store behind this look may be erased by the write.
bool Book::WriteMixed(Key k, u64 first, u64 last, bool sure) {
    bool everywhere = true;
    Ink& ink = *InkOf(first);
    for (u64 pages_left = ink.mixed >> (first % InkPages); pages_left; pages_left &= pages_left - 1) {
        const u64 page = first + static_cast<u64>(std::countr_zero(pages_left));
        if (page >= last) break;
        const u64 end = (page + 1) << page_bits;
        ++counts.mixed_written;
        bool whole = true;
        if (!sure && plant.load(std::memory_order_relaxed) == Plant::W3Wipes) TakeBits(page, [](u64, u64) {});
        for (u64 lo = page << page_bits, hi = end; lo < end; lo = std::exchange(hi, end)) {
            const Has has = sure ? Has::Alone : InkRun(lo, hi);
            if (has == Has::Not) {
                whole = false;
                continue;
            }
            u64 all = ~u64{0};
            Change(lo, hi, all, [&](u64, u64, Stretch& s) {
                if (sure || has == Has::NotAlone || s.hold.Has(k)) OnlyHolder(s, k);
                else whole = false;
            });
        }
        // Only a whole page can return to the simple representation. A hole that never
        // named k would not invalidate the repeated-write shortcut on a later store.
        if (whole) ink.mixed &= ~(u64{1} << (page % InkPages));
        else everywhere = false;
    }
    return everywhere;
}

/// W3 cannot clear a fetch under a pending store. If the writer pauses before
/// its second look, Fold must still add the view before striking it stale (3.7b).
/// W2 and Fold themselves consume every fetched bit as before.
void Book::ClearShared(u64 first, u64 last, bool after_w3) noexcept {
    Ink& ink = *InkOf(first);
    for (u64 page = first; page < last;) {
        const u64 in = page % InkPages, left = ink.shared_pages[in / 64] >> in % 64;
        if (left == 0) {
            page = (page / 64 + 1) * 64;
            continue;
        }
        page += static_cast<u64>(std::countr_zero(left));
        if (page >= last) return;
        const u64 own = page % InkPages;
        u64 kept = 0;
        for (u64 which = ink.shared_which[own]; which; which &= which - 1) {
            const u64 bit = static_cast<u64>(std::countr_zero(which)), index = own * 64 + bit;
            ink.shared[index] &= after_w3 ? ink.bits[index].load(std::memory_order_seq_cst) : 0;
            if (ink.shared[index]) kept |= u64{1} << bit;
        }
        ink.shared_which[own] = kept;
        if (!kept) ink.shared_pages[own / 64] &= ~(u64{1} << own % 64);
        ++page;
    }
}

/// What the one its page names has of the byte `at`; `end` comes down to where that changes.
bool Book::InkCovers(u64 lo, u64 hi) const noexcept {
    while (lo < hi) {
        const u64 page = lo >> page_bits, in = page % InkPages, stop = (std::min)(hi, (page + 1) << page_bits);
        if (stop - lo == u64{1} << page_bits && page < pages && words[page].load(std::memory_order_relaxed) >= Named) {
            // Page by page in one go, as InkRun reads them: a store's bit counts only where `which` leads to it, `shared` changes under the lock only.
            if (Ink* const ink = InkOf(page)) {
                u64 all = ~u64{0};
                for (u64 i = 0; i < 64; ++i) all &= ink->shared[in * 64 + i]; // (fetched whole: the ordinary case)
                const u64 published = all == ~u64{0} ? 0 : ink->Published(in);
                if (published) all = ~u64{0};
                for (u64 i = 0; published && i < 64 && all; ++i) all &= ink->shared[in * 64 + i] | (published >> i & 1 ? ink->bits[in * 64 + i].load(std::memory_order_acquire) : 0);
                if (all != ~u64{0}) return false;
                lo = stop;
                continue;
            }
        }
        u64 end = stop;
        if (InkRun(lo, end) == Has::Alone) return false;
        lo = end;
    }
    return true;
}
Book::Has Book::InkRun(u64 at, u64& end) const noexcept {
    std::optional<Has> run;
    for (u64 stop; words && at < end; at = (std::min)(stop, end)) {
        const u64 page = at >> page_bits, in = page % InkPages;
        if (page >= pages) break;
        Ink* const ink = InkOf(page);
        Has here = Has::Alone;
        if (!ink || ink->named.load(std::memory_order_relaxed) == 0) {
            stop = (page / InkPages + 1) * InkPages << page_bits;
        } else if (const u64 published = ink->Published(in);
                   words[page].load(std::memory_order_relaxed) < Named || (!published && !(ink->shared_pages[in / 64] >> in % 64 & 1))) {
            stop = (page + 1) << page_bits;
        } else {
            const u64 start = page << page_bits, in_page = at - start, first = in_page / 64;
            // Follow dirty -> which -> bits, just like TakeBits. A fetched byte opens only the shared side.
            const u64 led = plant.load(std::memory_order_relaxed) == Plant::AskBits ? ~u64{0} : published, open = led | ink->shared_which[in];
            const auto stored = [&](u64 i) { return led >> i & 1 ? ink->bits[in * 64 + i].load() : 0; };
            const u64 left = stored(first) >> in_page % 64, both = ink->shared[in * 64 + first] >> in_page % 64 & ~left;
            here = left & 1 ? Has::Not : both & 1 ? Has::NotAlone : Has::Alone;
            const auto run_of = [here](u64 left_, u64 both_) { return static_cast<u64>(here == Has::Not ? std::countr_one(left_) : here == Has::NotAlone ? std::countr_one(both_) : std::countr_zero(left_ | both_)); };
            stop = (std::min)(at + run_of(left, both), start + (first + 1) * 64);
            // ... and on through the page, by 64 bytes; where neither kind has a bit in one go
            for (u64 i = first + 1; i < 64 && stop == start + i * 64 && stop < end; ++i) {
                if (here == Has::Alone && !(open >> i & 1)) {
                    const u64 rest = open >> i;
                    stop = start + (rest ? i + static_cast<u64>(std::countr_zero(rest)) : 64) * 64;
                    i = (stop - start) / 64 - 1;
                    continue;
                }
                const u64 stores = stored(i);
                stop += run_of(stores, ink->shared[in * 64 + i] & ~stores);
            }
        }
        if (run && (*run != here || (here == Has::NotAlone && at == (page << page_bits)))) {
            end = at;
            break;
        }
        run = here;
    }
    return run.value_or(Has::Alone);
}

/// Whether a page with its name has a bit, of either kind; or only one that says it lacks the byte.
bool Book::AnyInk(const Entry& e, bool shared_too) const noexcept {
    if (e.pages == 0) return false;
    const u32 index = static_cast<u32>((e.name.load(std::memory_order_relaxed) >> 8) & ((u64{1} << IndexBits) - 1));
    for (const u32 chunk : e.chunks) {
        Ink* const table = inks[chunk].load(std::memory_order_relaxed);
        if (!table) continue;
        Ink& ink = *table;
        for (u64 i = 0; i < ink.dirty.size(); ++i) {
            const u64 published = ink.dirty[i].load(std::memory_order_seq_cst);
            for (u64 left = published | (shared_too ? ink.shared_pages[i] : 0); left != 0; left &= left - 1) {
                const u64 at = i * 64 + static_cast<u64>(std::countr_zero(left)), page = u64{chunk} * InkPages + at;
                const u32 word = words[page].load(std::memory_order_relaxed);
                if (word < Named || word >> 8 != index) continue;
                if (shared_too && ink.shared_which[at] != 0) return true;
                for (u64 which = ink.Published(at); which != 0; which &= which - 1) {
                    if (ink.bits[at * 64 + static_cast<u64>(std::countr_zero(which))].load(std::memory_order_seq_cst) != 0) return true;
                }
            }
        }
    }
    return false;
}

/// The page loses its name, and what stores left there goes into the stretches. The word first: a store that leaves its bits after
/// they were taken sees that and comes under the lock.
void Book::Fold(u64 page) {
    ++counts.folds;
    bool any = false;
    Ink& ink = *InkOf(page);
    const u64 in = page % InkPages, start = page << page_bits;
    const Key owner = PageOwner(page);
    if (ink.mixed & (u64{1} << in)) {
        ++counts.mixed_folded;
        ink.mixed &= ~(u64{1} << in);
    }
    const auto shared = [&] { // before the stores' own: those may lie over it
        for (u64 which = ink.shared_which[in]; which != 0; which &= which - 1) {
            const u64 i = static_cast<u64>(std::countr_zero(which));
            for (u64 left = ink.shared[in * 64 + i]; left != 0;) {
                const u64 from = static_cast<u64>(std::countr_zero(left)), count = static_cast<u64>(std::countr_one(left >> from)), lo = start + i * 64 + from;
                u64 all = ~u64{0};
                Change(lo, lo + count, all, [&](u64, u64, Stretch& s) {
                    AddHolder(s, Memory);
                    if (plant.load(std::memory_order_relaxed) != Plant::FoldMemoryOnly) AddHolder(s, owner);
                });
                left = from + count == 64 ? 0 : left >> (from + count) << (from + count);
            }
        }
        ClearShared(page, page + 1);
    };
    const auto strike = [&](u64 lo, u64 hi) {
        any = true;
        u64 all = ~u64{0};
        Change(lo, hi, all, [&](u64, u64, Stretch& s) { StoredIn(s); });
    };
    if (plant.load(std::memory_order_relaxed) == Plant::BitsFirst) {
        shared();
        TakeBits(page, strike);
        if (words[page].load(std::memory_order_relaxed) < Named) return;
        std::this_thread::yield();
        SetWord(page, Stretches_);
    } else {
        SetWord(page, Stretches_);
        shared();
        TakeBits(page, strike);
    }
    if (any && words[page].load(std::memory_order_relaxed) == Stretches_) SetWord(page, Hot);
    if (ink.named.load(std::memory_order_relaxed) == 0) {
        inks[page / InkPages].store(nullptr);
        spare[idle++] = &ink;
    }
}
/// Folds the named pages of [lo, hi) up to where it returns; behind that there may be more.
u64 Book::FoldSome(u64 lo, u64 hi) {
    const u64 prior = counts.walked + counts.folds;
    if (!words || lo >= hi) return hi;
    for (u64 page = lo >> page_bits; page < pages && page << page_bits < hi;) {
        const u64 stop = (page / InkPages + 1) * InkPages;
        const Ink* const ink = InkOf(page);
        if (!ink || ink->named.load(std::memory_order_relaxed) == 0) {
            page = stop;
            continue;
        }
        bool folded = false;
        for (; page < stop && page < pages && page << page_bits < hi; ++page) {
            if (words[page].load(std::memory_order_relaxed) < Named) continue;
            Fold(page);
            folded = true;
            if (counts.walked + counts.folds - prior >= FoldWork) return (std::min)(hi, (page + 1) << page_bits);
        }
        if (folded) return (std::min)(hi, page << page_bits);
    }
    return hi;
}

/// own(first, last) for the whole pages of [lo, hi) that have the name of k, rest(lo, hi) for what lies between them.
template <class Own, class Rest>
void Book::Split(Key k, u64 lo, u64 hi, Own&& own, Rest&& rest) {
    const u32 word = WordOf(k);
    if (inks_made == idle || Find(NameOf(k))->pages == 0) {
        rest(lo, hi);
        return;
    }
    const u64 last = words ? (std::min)(pages, hi >> page_bits) : 0;
    u64 from = lo;
    for (u64 page = (lo + (u64{1} << page_bits) - 1) >> page_bits; page < last;) {
        const u64 stop = (std::min)(last, (page / InkPages + 1) * InkPages);
        const Ink* const ink = InkOf(page);
        if (!ink || ink->named.load(std::memory_order_relaxed) == 0) {
            page = stop;
            continue;
        }
        for (; page < stop; ++page) {
            if (words[page].load(std::memory_order_relaxed) != word) continue;
            if (from < page << page_bits) {
                rest(from, page << page_bits);
                from = page << page_bits;
                if (words[page].load(std::memory_order_relaxed) != word) continue; // (folded while `rest` let others in between)
            }
            const u64 first = page;
            while (page + 1 < stop && words[page + 1].load(std::memory_order_relaxed) == word) ++page;
            own(first, page + 1);
            from = (page + 1) << page_bits;
        }
    }
    if (from < hi) rest(from, hi);
}

/// Called at acceptance or, with requested == Memory, by the first ordinary store.
void Book::NamePages(Key requested, u64 lo, u64 hi) {
    if (!words) return;
    const u64 last = (std::min)(pages, hi >> page_bits);
    for (u64 page = (lo + (u64{1} << page_bits) - 1) >> page_bits; page < last;) {
        const u64 chunk = page / InkPages, stop = (std::min)(last, (chunk + 1) * InkPages);
        if (hot[chunk].load(std::memory_order_relaxed) == 0) {
            page = stop;
            continue;
        }
        for (; page < stop; ++page) {
            if (const u32 word = words[page].load(std::memory_order_relaxed); word != Hot && word != Stretches_) continue;
            bool mixed;
            const Key k = Candidate(page, mixed);
            if (!k || (requested && requested != k)) continue;
            Entry* const e = Find(NameOf(k));
            if (!e || (e->kind != Kind::Buffer && e->kind != Kind::Image)) continue;
            if (!InkOf(page)) {
                Ink* fresh = nullptr;
                for (u32 n = idle; n != 0; --n) {
                    Ink& old = *spare[n - 1];
                    if (old.writers.load() != 0) continue;
                    // Fold took the shared bytes. Remove late publications from detached stores:
                    // they must retry under the lock, not tell an unrelated page.
                    for (u64 dirty = old.dirty[0].load(); dirty; dirty &= dirty - 1) {
                        const u64 p = static_cast<u64>(std::countr_zero(dirty));
                        for (u64 which = old.Published(p, true); which; which &= which - 1) {
                            old.bits[64 * p + static_cast<u64>(std::countr_zero(which))].store(0, std::memory_order_relaxed);
                        }
                    }
                    spare[n - 1] = spare[--idle];
                    fresh = &old;
                    ++counts.inks_reused;
                    break;
                }
                if (!fresh) {
                    if (inks_made >= MostInks) {
                        ++counts.no_mask_room;
                        return;
                    }
                    fresh = new Ink;
                    ++inks_made;
                }
                inks[chunk].store(fresh);
            }
            if (std::ranges::find(e->chunks, static_cast<u32>(chunk)) == e->chunks.end()) e->chunks.push_back(static_cast<u32>(chunk));
            if (plant.load(std::memory_order_relaxed) == Plant::NameClears) TakeBits(page, [](u64, u64) {});
            if (mixed) {
                InkOf(page)->mixed |= u64{1} << (page % InkPages);
                ++counts.mixed_named;
            }
            SetWord(page, WordOf(k));
            ++counts.masks;
        }
    }
}

/// For tests, with no store under way: a name stands only where its owner is the only view, and the counts agree.
bool Book::WordsSound() const {
    std::vector<u32> of(made);
    u32 allocated = idle;
    for (u64 chunk = 0; chunk <= pages / InkPages; ++chunk) {
        static_assert(InkPages == BlockPages);
        u32 named = 0, warm = 0, present = 0;
        for (u64 page = chunk * InkPages; page < (std::min)(pages, (chunk + 1) * InkPages); ++page) {
            const u32 word = words[page].load();
            present += word != NoStretch;
            if (all_of && (all_of[page].load() & NothingOwed) && !(note_pages[chunk] >> page % BlockPages & 1)) return false; // (a page with the note has its bit)
            warm += word == Hot;
            if (word < Named) continue;
            ++named;
            bool mixed;
            const Key k = Candidate(page, mixed);
            if (!k || WordOf(k) != word || (mixed && !(InkOf(page)->mixed >> (page % InkPages) & 1))) return false;
            if (word >> 8 >= made) return false;
            ++of[word >> 8];
        }
        const Ink* const ink = inks[chunk].load();
        allocated += ink != nullptr;
        for (u64 i = 0; ink && i < InkPages * 64; ++i) if (ink->shared[i] && !(ink->shared_which[i / 64] >> i % 64 & 1)) return false; // (InkRun passes over what it does not name)
        if (nonempty[chunk].load() != present) return false;
        if (hot[chunk].load() != warm || (ink ? ink->named.load() : 0) != named) return false;
    }
    if (allocated != inks_made) return false;
    for (u32 index = 1; index < made; ++index) {
        if (chunks[index / Chunk].load()[index % Chunk].pages != of[index]) return false;
    }
    return true;
}
