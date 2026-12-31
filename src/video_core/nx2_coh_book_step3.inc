// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Book operations including immediate handover to memory (W1b), queries and host checks.

void Book::Copied(Key from, Name to, const Part& at) {
    const Enters enters{*this};
    Held held{*this};
    const auto newest = [&](const Stretch& s) { // (from Lost: bytes nobody can name)
        return from != Lost && s.hold.Has(from);
    };
    if (to == Memory) {
        counts.landings += IsSave(from);
        Walk(held, at.lo, at.hi, [&](u64 a, u64 b, Stretch& s) {
            if (IsSave(from) && LandIn(s, from, b - a)) return;
            if (newest(s)) { // W1b: brought at once, so newer than every save under way
                if (s.hold.Has(Memory)) return;
                auto& due = s.due.key;
                due.erase(std::remove_if(due.begin(), due.end(), [&](Key k) { return !ReportKey(k); }), due.end());
                if (s.hold.count == Keys::Room) s.hold.Drop(Key{s.hold.key[Keys::Room - 1]});
                AddHolder(s, Memory);
            } else if (s.hold.Has(Memory)) {
                ++counts.against;
                counts.against_bytes += b - a;
                HolderGoes(s, Memory, b - a);
            }
        });
        return;
    }
    if (!Find(to)) return;
    if (u64 end = at.hi; from == Memory && words && at.lo < at.hi && at.lo >> page_bits < pages && words[at.lo >> page_bits].load(std::memory_order_relaxed) == WordOf(to | at.edge) &&
                         at.lo >> page_bits == (at.hi - 1) >> page_bits && InkRun(at.lo, end) == Has::Not && end == at.hi) {
        const u64 page = at.lo >> page_bits; // (it brings just what was stored: as Take does it)
        ClearBits(at.lo, at.hi);
        return Share(page, at.lo, at.hi);
    }
    WalkParts(held, to, {&at, 1}, [&](u64 a, u64 b, Stretch& s, Key k) {
        if (newest(s)) {
            AddHolder(s, k);
        } else if (s.hold.Has(k)) {
            ++counts.against;
            counts.against_bytes += b - a;
            HolderGoes(s, k, b - a);
        }
        Thin(held, s, b - a);
    });
}

void Book::Joined(Name v, const Part& at) {
    const Enters enters{*this};
    Held held{*this};
    if (Find(v)) WalkParts(held, v, {&at, 1}, [&](u64, u64, Stretch& s, Key k) { AddHolder(s, k); });
}

u64 Book::Overwritten(Name v, Reach reach) {
    Held held{*this};
    u64 lost = 0;
    if (Find(v)) WalkParts(held, v, reach, [&](u64 a, u64 b, Stretch& s, Key k) {
        const u64 before = counts.lost_bytes; // inside the lock, not across a breath
        if (s.hold.Has(k)) HolderGoes(s, k, b - a);
        lost += counts.lost_bytes - before;
    });
    return lost;
}

/// Whether nobody but memory has a byte there and no save is due: no stretch lies over it, and no page of it has a name (its bits could say more). Under the lock.
/// It may say no too often.
bool Book::OnlyMemory(u64 lo, u64 hi) {
    if (!words || lo >= hi || (hi - 1) >> page_bits >= pages) return false;
    for (u64 chunk = (lo >> page_bits) / InkPages; chunk <= ((hi - 1) >> page_bits) / InkPages; ++chunk) {
        const Ink* const ink = inks[chunk].load(std::memory_order_acquire);
        if (!ink || ink->named.load(std::memory_order_relaxed) == 0) continue;
        const u64 stop = (std::min)((chunk + 1) * InkPages, ((hi - 1) >> page_bits) + 1);
        for (u64 page = (std::max)(chunk * InkPages, lo >> page_bits); page < stop; ++page) if (words[page].load(std::memory_order_relaxed) >= Named) return false;
    }
    const auto it = stretches.lower_bound(lo);
    return (it == stretches.end() || it->first >= hi) && (it == stretches.begin() || std::prev(it)->second.end <= lo);
}
/// The chip wrote into memory. Where memory lacked the newest bytes nobody has them now, as with a view (WriteParts).
bool Book::WindowWritten(u64 lo, u64 hi, bool sure) {
    Held held{*this};
    // No stretch on any page of it: memory alone, and no save is due. Cheaper than the search, but only for a short range.
    if (((hi - lo) >> page_bits) <= BlockPages && Bare(lo, hi)) return true;
    if (OnlyMemory(lo, hi)) return true;
    bool all = true;
    Walk(held, lo, hi, [&](u64 a, u64 b, Stretch& s) {
        const bool had = s.hold.Has(Memory);
        all &= had && s.due.size() == 0;
        s.due.key.clear(); // (a save of before that still lands would bring older bytes)
        if (sure || had) {
            return OnlyHolder(s, Memory);
        }
        counts.untaken_bytes += IsLost(s) ? 0 : b - a;
        OnlyHolder(s, Lost);
    });
    return all;
}

u64 Book::ForcedOpen(u64 lo, u64 hi) {
    std::scoped_lock lock{mutex};
    u64 bytes = 0, all = ~u64{0};
    while (lo < hi && FoldSome(lo, hi) < hi) {}
    Change(lo, hi, all, [&](u64 a, u64 b, Stretch& s) {
        // Memory has not become newer by being open: where it lacked the newest bytes nobody has them now.
        const bool lacked = !s.hold.Has(Memory);
        if (lacked && !IsLost(s)) bytes += b - a;
        StoredIn(s);
        if (lacked) OnlyHolder(s, Lost);
    });
    counts.lost += bytes != 0;
    counts.lost_bytes += bytes;
    return bytes;
}

u64 Book::StrikeOpen(u64 lo, u64 hi) {
    Held held{*this};
    const auto shared = [](const Stretch& s) { return s.hold.count > 1 && s.hold.Has(Memory); };
    // Do not cut and rejoin a long stretch for every open page that cannot change. On a named
    // page fetched bits can put a second holder even in a gap: leave those to the folding walk.
    const u64 page = lo >> page_bits;
    if (lo < hi && page == ((hi - 1) >> page_bits) &&
        (!words || page >= pages || words[page].load(std::memory_order_relaxed) < Named)) {
        const auto next = stretches.upper_bound(lo);
        if (next == stretches.end() || next->first >= hi) {
            // No other stretch starts inside. Gaps (including those between packed rows) have only memory.
            if (next == stretches.begin() || std::prev(next)->second.end <= lo || (!std::prev(next)->second.band && !shared(std::prev(next)->second))) return 0;
        }
    }
    u64 bytes = 0;
    Walk(held, lo, hi, [&](u64 a, u64 b, Stretch& s) {
        if (!shared(s)) return;
        bytes += b - a;
        OnlyHolder(s, Memory);
    });
    return bytes;
}

/// The limit holds in step 3 also where nobody may be forgotten: whole regions are given up as Lost, the gaps between them
/// too, and join. (In a book that decides the caller asks for saves instead: then memory has the bytes.)
void Book::LoseRoom(Held& held, u64 enough) {
    for (u64 from = 0; Room() > enough;) {
        auto it = stretches.lower_bound(from);
        if (it == stretches.end()) return;
        const u64 lo = it->first;
        u64 hi = it->second.end;
        for (u32 i = 0; i < 4096 && it != stretches.end(); ++i, ++it) hi = it->second.end;
        Walk(held, lo, hi, [&](u64 a, u64 b, Stretch& s) {
            for (const Key k : s.hold) {
                if (const Entry* const e = Find(NameOf(k)); e && e->busy) return;
            }
            counts.room_lost_bytes += IsLost(s) ? 0 : b - a;
            LoseAll(s);
            s.due.key.clear();
        });
        from = hi;
    }
}

bool Book::Watch(u64 page) {
    std::scoped_lock lock{mutex};
    if (page >= pages || !words) return false;
    bool any = false;
    Visit(page << page_bits, (page + 1) << page_bits, [&](u64, u64, const Stretch& s) { return !(any = !IsLost(s) && !IsPlain(s)); });
    watching += u64{any} - u64{watched[page]};
    watched[page] = any;
    return any;
}

std::vector<u64> Book::Emptied() {
    std::scoped_lock lock{mutex};
    return std::exchange(emptied, {});
}

u64 Book::Lacking(Name v, Reach reach, std::vector<Range>& out, size_t max, u64* nobodys) const {
    out.clear();
    {
        const Entry* const e = Find(v);
        if (!e || !e->stale.load(std::memory_order_acquire)) return 0;
        // Only a byte total, all of the entry, and no store bits: this is exactly the
        // owner's sum. A partial write or a caller asking for ranges still needs the walk.
        if (!max && !nobodys) {
            std::scoped_lock lock{mutex};
            if (const Entry* current = Find(v); current && !current->pages) {
                u64 bytes = 0;
                for (const Part& p : reach) bytes += p.hi - p.lo;
                if (bytes == current->size) return bytes - current->held;
            }
        }
    }
    u64 bytes = 0;
    VisitParts(v, reach, [&](u64 a, u64 b, const Stretch& s, Key k) {
        if (s.hold.Has(k)) return true;
        bytes += b - a;
        if (nobodys && IsLost(s)) *nobodys += b - a;
        if (!out.empty() && out.back().hi == a) out.back().hi = b;
        else if (out.size() < max) out.push_back({a, b});
        return true;
    });
    return bytes;
}

Book::Load Book::Loading(Name v, Reach reach) const {
    Load load;
    VisitParts(v, reach, [&](u64, u64, const Stretch& s, Key k) {
        const bool has = s.hold.Has(k), memory = s.hold.Has(Memory);
        load.own |= has && !memory;
        load.memory |= !has && memory;
        load.lacks |= !has;
        return !(load.own && load.memory);
    });
    return load;
}

void Book::Look(u64 lo, u64 hi, std::vector<Piece>& out, size_t max) const {
    std::scoped_lock lock{mutex};
    out.clear();
    Visit(lo, hi, [&](u64 a, u64 b, const Stretch& s) {
        out.push_back({a, b, s});
        return out.size() < max;
    });
}

Kind Book::KindOf(Name v) const noexcept {
    std::scoped_lock lock{mutex}; // (a place of a name that ended may be somebody else's already)
    const Entry* const e = Find(v);
    return e ? e->kind : v == Memory ? Kind::Memory : v == Lost ? Kind::Lost : Kind::Count;
}

Counts Book::Read() const noexcept {
    std::scoped_lock lock{mutex};
    Counts now = counts;
    now.hold_max_ns = mutex.hold_max_ns;
    now.holds_over_100us = mutex.holds_over_100us;
    now.alone += quick.load(std::memory_order_relaxed);
    now.unheard = unheard.load(std::memory_order_relaxed);
    now.inked = inked.load(std::memory_order_relaxed);
    now.looked_again = looked_again.load(std::memory_order_relaxed);
    return now;
}

u64 Book::Unsafe() const noexcept {
    std::scoped_lock lock{mutex};
    return unsaved;
}
u64 Book::Nobodys() const noexcept {
    std::scoped_lock lock{mutex};
    return nobodys;
}

size_t Book::Stretches() const noexcept {
    std::scoped_lock lock{mutex};
    return stretches.size();
}

/// Under the lock: what the stretches take. (A tree node: three pointers, a colour and the pair, rounded up by the allocator.)
u64 Book::Room() const noexcept {
    return stretches.size() * 208; // (what one took as a node of a std::map: the limit acts at the same number of them. They take less now)
}
u64 Book::Bytes() const noexcept {
    std::scoped_lock lock{mutex};
    return Room() + (u64{made} + Chunk - 1) / Chunk * Chunk * sizeof(Entry) + pages * sizeof(u32) + inks_made * sizeof(Ink) + sizeof(*this);
}

bool Book::MayOpen(u64 lo, u64 hi) const noexcept {
    std::scoped_lock lock{mutex};
    return AllInMemory(lo, hi);
}

bool Book::Sound() const {
    std::scoped_lock lock{mutex};
    if (!stretches.Sound()) return false;
    struct Sums {
        u64 held, sole, owed;
        bool operator==(const Sums&) const = default;
    };
    std::map<Name, Sums> sums;
    u64 lacks = 0, lost = 0;
    const Stretch* left = nullptr;
    for (const auto& [at, whole] : stretches) {
        if (at >= whole.end || (!whole.band && IsPlain(whole)) || (left && (left->end > at || (left->end == at && left->Same(whole))))) return false;
        if (whole.band) {
            const Motif& form = *whole.band;
            if (form.runs.size() < 2 || form.runs.size() > Motif::Most || form.runs.back().end != form.pitch || whole.hold.count > 1 || whole.due.size()) return false;
            for (size_t i = 0; i < form.runs.size(); ++i) if (form.runs[i].band || form.runs[i].end <= (i ? form.runs[i - 1].end : 0)) return false;
            for (u64 page = at >> page_bits; page < pages && page << page_bits < whole.end; ++page) if (words[page].load() >= Named) return false;
        }
        const bool good = Pieces(whole, at, whole.end, [&](u64 from, u64 to, const Stretch& s) {
            if (whole.band && IsPlain(s)) return true;
            const u64 bytes = to - from;
            if (s.hold.count == 0 || !std::is_sorted(s.hold.begin(), s.hold.end())) return false;
            if (s.hold.Has(Lost) && s.hold.count != 1) return false;
            for (const Key k : s.hold) {
                if (k == Memory || k == Lost) continue;
                if (!Find(NameOf(k))) return false;
                Sums& sum = sums[NameOf(k)];
                sum.held += bytes;
                sum.sole += s.hold.count == 1 ? bytes : 0;
            }
            for (const Key k : s.due) {
                if (!IsSave(k) || !Find(k)) return false;
                sums[k].owed += bytes;
            }
            const bool safe = s.hold.Has(Memory) || std::any_of(s.hold.begin(), s.hold.end(), IsSave);
            lacks += safe || IsLost(s) ? 0 : bytes;
            lost += IsLost(s) ? bytes : 0;
            for (u64 page = from >> page_bits; page < pages && page << page_bits < to; ++page) if (!words[page].load()) return false;
            return true;
        });
        if (!good) return false;
        left = &whole;
    }
    if (LackingSums() != 0 || lacks != unsaved || lost != nobodys) return false;
    for (u64 page = 0; page < pages; ++page) { // (a mark without a stretch costs, it is not wrong; but none should stay)
        if (!words[page].load()) continue;
        bool any = false;
        Visit(page << page_bits, (page + 1) << page_bits, [&](u64, u64, const Stretch& s) { return !(any = !IsPlain(s)); });
        any |= words[page].load() >= Named; // (every byte can have been stored since)
        if (!any) return false;
    }
    for (u32 index = 1; index < made; ++index) {
        const Entry& e = chunks[index / Chunk].load()[index % Chunk];
        const Name name = e.name.load();
        if (!name) continue;
        const auto it = sums.find(name);
        const Sums sum = it == sums.end() ? Sums{} : it->second;
        if (sum != Sums{e.held, e.sole, e.owed}) return false;
        if (e.kind == Kind::Save) continue;
        if (!e.stale.load() && ((sum.held != e.size && sum.held + FetchedHoles(e) != e.size) || e.size == 0 || AnyInk(e, false))) return false;
        if (e.alone.load() && (sum.sole != e.size || e.size == 0 || AnyInk(e))) return false;
    }
    return !words || WordsSound();
}

} // namespace VideoCommon::CohBook

#include "video_core/nx2_coh_book_test.h"

namespace VideoCommon::CohBook {

#ifdef NX2_COH_DIAG
u32 SelfTest(u32& checked) {
    u32 failed = 0;
    const auto check = [&](bool good) {
        ++checked;
        failed += !good;
    };
    const auto one = [](u64 lo, u64 hi) { return std::array{Range{lo, hi}}; };
    std::vector<Move> plan;
    std::vector<Range> where;
    for (const auto plant : {Book::Plant::None, Book::Plant::LandNewest, Book::Plant::StoreLeavesDue, Book::Plant::WriteAnywhere,
                             Book::Plant::OlderStays, Book::Plant::OneOfBoth}) {
        // With a planted fault at least one line must fail, without none.
        const u32 before = failed, checks = checked;
        Placed b{8};
        b.plant = plant;
        const Name v = b.Enter(Kind::Image, one(0, 0x4000)), w = b.Enter(Kind::Buffer, one(0x1000, 0x3000));
        b.Take(v, {}, plan);
        check(plan.size() == 1 && plan[0].from == Memory && b.Clean(v) && b.MayOpen(0, 0x4000));
        b.Written(v, {});
        check(!b.MayOpen(0, 0x4000) && b.Unsafe() == 0x4000);
        const Name old = b.Save(v, {});
        b.Written(v, {}); // drawn again before it lands
        b.Landing(old, 0, 0x4000, where);
        check(where.size() == 1 && where[0].hi == 0x4000);
        const Name young = b.Save(v, {});
        b.Stored(0x1800, 0x1900);
        b.Landing(young, 0, 0x4000, where);
        check(where.size() == 2 && where[0].hi == 0x1800);
        b.Landed(young, 0, 0x4000);
        b.Landing(old, 0, 0x4000, where);
        check(where.empty() && b.MayOpen(0, 0x4000));
        b.EndSave(old);
        b.EndSave(young);
        check(!b.Clean(v));
        b.Written(v, {}); // v lacks the store's bytes: they stay memory's
        b.Take(v, {}, plan);
        check(plan.size() == 1 && plan[0].lo == 0x1800 && plan[0].hi == 0x1900 && plan[0].from == Memory);
        b.EndOperation();
        b.Written(v, {});
        b.Take(w, one(0x1000, 0x2000), plan); // T then W3: a newer store must still win.
        check(plan.size() == 1 && plan[0].from == v && plan[0].to == w);
        b.EndOperation();
        b.Written(w, one(0x1000, 0x2000));
        b.Stored(0x1400, 0x1500);
        b.Take(w, one(0x1000, 0x2000), plan);
        check(plan.size() == 1 && plan[0].from == Memory && plan[0].lo == 0x1400);
        b.EndOperation();
        b.Take(v, {}, plan);
        b.Take(w, {}, plan);
        b.EndOperation();
        b.WrittenBoth(v, w, true);
        b.SoleIn(w, {}, where);
        check(where.size() == 1 && where[0].lo == 0x1000 && where[0].hi == 0x3000);
        check(b.Sound());
        if (plant == Book::Plant::None) { // one of an operation's views leaves before it is accepted: it is not named again
            const Name gone = b.Enter(Kind::Image, one(0, 0x4000));
            const std::array all{Part{0, 0x4000}};
            b.Leave(gone);
            const std::array outputs{Output{v, all, false}, Output{gone, all, true}};
            b.Accepted(outputs, false);
            check(b.Sound() && b.Read().left_behind == 0);
        }
        if (plant != Book::Plant::None) {
            const bool found = failed != before;
            failed = before;
            checked = checks;
            check(found);
        }
    }
    // Faults that were once in the book. Each check failed before its cure.
    const Part low{0, 0x1000, 0}, high{0, 0x1000, 1};
    const std::array both{low, high};
    {
        Book b; // (repeat-edge) one place at two edges: a write through one, then through the other
        const Name v = b.Enter(Kind::Buffer, 0x2000);
        b.Copied(Memory, v, low);
        b.Copied(Memory, v, high);
        for (const Part& p : both) {
            const Output o{v, {&p, 1}, false};
            b.Accepted({&o, 1}, false);
        }
        check(b.Nobodys() == 0x1000 && b.Sound());
    }
    {
        Book b; // (copy-edge) a copy of the edge that was struck brings older bytes
        const Name v = b.Enter(Kind::Buffer, 0x2000), w = b.Enter(Kind::Buffer, 0x2000);
        b.Copied(Memory, v, low);
        b.Copied(Memory, v, high);
        b.Written(v, {&low, 1});
        b.Copied(v | 0, w, low);
        b.Copied(v | 1, w, high);
        check(b.Lacking(w, both, where, 4) == 0x1000 && !b.Clean(w) && b.Sound());
    }
    {
        Placed b; // (a window over a save under way: what lands later is older)
        const Name v = b.Enter(Kind::Image, one(0, 0x1000));
        b.Take(v, {}, plan);
        b.EndOperation();
        b.Written(v, {});
        const Name save = b.Save(v, {});
        b.WindowWritten(0, 0x1000, true);
        b.Landing(save, 0, 0x1000, where);
        check(where.empty() && b.MayOpen(0, 0x1000));
    }
    return failed;
}
#endif
