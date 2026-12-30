// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Rule 3.7e (RULES-BOOK.md, section 1): an image is entered for the bytes of its texels and no others. The book still names it for whole GOBs.
// This only COUNTS what that does: how many GOBs would have to be split, and how often a holder of such bytes is lost or not asked.
// Included by the feed. Nothing here changes the book. (PlacesBare and NobodyShows are also asked by a save, which owes such bytes to nobody: SaveEnds.)

namespace {
#define BOOK_TEXELS(X) \
    X(moved) X(moved_memory) X(moved_view) X(moved_nobody) X(struck) X(struck_memory) X(struck_view) X(struck_due) X(saved) X(saved_over_older) X(landed_over_older)
struct TexelCounts {
#define X(name) Tally name{};
    BOOK_TEXELS(X)
#undef X
} texel_counts;

/// func(lo, hi) for each run of bytes in [first, last) of the image that has a texel (`with`), or is in a GOB of it without being one's.
template <class F>
void TexelRuns(const Entry& e, u64 first, u64 last, bool with, F&& func) {
    constexpr u64 Gob = 0x200;
    u64 at = first;
    if (e.bare) {
        for (auto g = std::ranges::partition_point(*e.bare, [&](const Bare& b) { return b.at + Gob <= first; }); g != e.bare->end() && g->at < last; ++g) {
            if (with && at < g->at) func(at, g->at);
            const u64 stop = (std::min)(last, g->at + Gob);
            for (u64 lo = (std::max)(first, g->at); lo < stop;) {
                const bool texel = g->Texel(lo - g->at);
                const u64 hi = g->at + g->RunEnd(lo - g->at, stop - g->at);
                if (texel == with) func(lo, hi);
                lo = hi;
            }
            at = stop;
        }
    }
    if (with && at < last) func(at, last);
}
/// Under names_mutex: how many of the bytes [lo, hi) of the backing this holder has as texels.
u64 HasAsTexels(Key key, u64 lo, u64 hi) {
    const auto it = by_name.find(Book::NameOf(key));
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    if (!e || (e->what != What::Image && e->what != What::Buffer)) return 0;
    u64 end = hi, device = 0, bytes = 0;
    const u64 offset = OffsetAt(*e, key, lo, end, device);
    if (offset == Nowhere) return 0;
    TexelRuns(*e, offset, offset + (end - lo), true, [&](u64 a, u64 b) { bytes += b - a; });
    return bytes;
}
/// ... the most any view has there beside these two.
u64 OthersHave(const Book::Piece& p, Name one, Name two) {
    u64 most = 0;
    for (const Key k : p.what.hold) {
        if (k == Memory || k == Lost || Book::IsSave(k) || Book::NameOf(k) == one || Book::NameOf(k) == two) continue;
        most = (std::max)(most, HasAsTexels(k, p.lo, p.hi));
    }
    return most;
}

/// A move was made: the target has a texel, the source has none. Who else had these bytes?
void CountMoved(const OpRun& r) {
    if constexpr (!CohBook::Counting) return;
    if (r.from.kind != OpSide::Kind::Image) return;
    std::scoped_lock lock{names_mutex};
    const Entry* const from = Find(r.from.handle);
    const Entry* const to = Find(r.to.handle);
    if (!from || !from->bare || !to) return;
    std::vector<Book::Piece> pieces;
    TexelRuns(*from, r.from.offset, r.from.offset + r.size, false, [&](u64 lo, u64 hi) {
        const u64 into = r.to.offset + (lo - r.from.offset);
        TexelRuns(*to, into, into + (hi - lo), true, [&](u64 a, u64 b) {
            texel_counts.moved += b - a;
            The().Look(r.place + (a - r.to.offset), r.place + (b - r.to.offset), pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) {
                const u64 all = p.hi - p.lo, others = p.what.hold.Has(Memory) ? all : OthersHave(p, Book::NameOf(r.from.key), Book::NameOf(r.to.key));
                (p.what.hold.Has(Memory) ? texel_counts.moved_memory : texel_counts.moved_view) += others;
                texel_counts.moved_nobody += all - others;
            }
        });
    });
}

/// func(lo, hi) in places of the backing for the bytes without a texel in these places of the image. Under names_mutex.
template <class F>
void PlacesWithout(const Entry& e, std::span<const Part> places, F&& func) {
    if (!e.bare) return;
    for (const Part& p : places) {
        for (u64 at = p.lo; at < p.hi;) {
            u64 end = p.hi, device = 0;
            const u64 offset = OffsetAt(e, e.name | p.edge, at, end, device);
            if (offset == Nowhere) break;
            TexelRuns(e, offset, offset + (end - at), false, [&](u64 lo, u64 hi) { func(at + (lo - offset), at + (hi - offset)); });
            at = end;
        }
    }
}
/// The places in the device range [begin, end) of an image where it has no texel, ascending. Under names_mutex.
std::vector<Range> PlacesBare(const Entry& e, u64 begin, u64 end) {
    std::vector<Range> out;
    if (!e.bare) return out;
    for (auto at = FirstOver(e.shows, e.longest, begin); at != e.shows.end() && at->device < end; ++at) {
        const Shows& s = *at;
        const u64 lo = (std::max)(begin, s.device), hi = (std::min)(end, s.device + s.size);
        if (s.place == Nowhere || lo >= hi) continue;
        TexelRuns(e, s.offset + (lo - s.device), s.offset + (hi - s.device), false, [&](u64 a, u64 b) { out.push_back({s.place + (a - s.offset), s.place + (b - s.offset)}); });
    }
    std::ranges::sort(out, {}, &Range::lo);
    return out;
}
/// What of `bare` (places, ascending, of an image at [begin, end) on pages with no second address) no view but `self` shows with a texel, and no report lies on its page. Who shows it may
/// have been struck there by a view that had nothing (3.7e): its bytes are the good ones, though the book does not name it. Under names_mutex, held until the answer is used: nobody enters.
std::vector<Range> NobodyShows(std::vector<Range> bare, Name self, u64 begin, u64 end) {
    if (bare.empty()) return bare;
    std::erase_if(bare, [](const Range& r) { return report_on[r.lo / PageSize].load(std::memory_order_relaxed) != 0 || report_on[(r.hi - 1) / PageSize].load(std::memory_order_relaxed) != 0; });
    std::vector<Range> shown;
    if (bare.empty()) return bare;
    const auto ask = [&](const Spans::Key&, u64 handle) {
        const Entry& e = by_handle.at(handle);
        if (e.name == self) return;
        for (auto at = FirstOver(e.shows, e.longest, begin); at != e.shows.end() && at->device < end; ++at) {
            const Shows& s = *at;
            if (s.place == Nowhere || s.place >= bare.back().hi || s.place + s.size <= bare.front().lo) continue;
            const u64 lo = (std::max)(s.place, bare.front().lo), hi = (std::min)(s.place + s.size, bare.back().hi);
            TexelRuns(e, s.offset + (lo - s.place), s.offset + (hi - s.place), true, [&](u64 a, u64 b) { shown.push_back({s.place + (a - s.offset), s.place + (b - s.offset)}); });
        }
    };
    buffers.Over(begin, end, ask);
    image_spans.Over(begin, end, ask);
    if (shown.empty()) return bare;
    std::ranges::sort(shown, {}, &Range::lo);
    std::vector<Range> out;
    size_t from = 0; // (behind it nothing ends before the range asked for)
    for (const Range& r : bare) {
        while (from < shown.size() && shown[from].hi <= r.lo) ++from;
        u64 at = r.lo;
        for (size_t i = from; i < shown.size() && shown[i].lo < r.hi && at < r.hi; ++i) {
            if (shown[i].lo > at) out.push_back({at, shown[i].lo});
            at = (std::max)(at, shown[i].hi);
        }
        if (at < r.hi) out.push_back({at, r.hi});
    }
    return out;
}
/// Images are about to be written: whom do they strike in bytes they have no texel for?
void CountWritten(std::span<const Wait> writes) {
    if constexpr (!CohBook::Counting) return;
    std::vector<Book::Piece> pieces;
    for (const Wait& w : writes) {
        if (The().Alone(w.name)) continue;
        std::scoped_lock lock{names_mutex};
        const auto it = by_name.find(w.name);
        const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
        if (!e || e->what != What::Image) continue;
        PlacesWithout(*e, w.places, [&](u64 lo, u64 hi) {
            The().Look(lo, hi, pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) {
                const u64 all = p.hi - p.lo;
                if (p.what.due.size() != 0) texel_counts.struck_due += all;
                const u64 memory = p.what.hold.Has(Memory) ? all : 0, view = memory ? 0 : OthersHave(p, w.name, w.name);
                texel_counts.struck_memory += memory;
                texel_counts.struck_view += view;
                texel_counts.struck += memory + view;
            }
        });
    }
}
/// An image's save begins.
void CountSaved(Name image, std::span<const Part> places) {
    if constexpr (!CohBook::Counting) return;
    std::vector<Book::Piece> pieces;
    std::scoped_lock lock{names_mutex};
    const auto it = by_name.find(image);
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    if (!e || e->what != What::Image) return;
    PlacesWithout(*e, places, [&](u64 lo, u64 hi) {
        texel_counts.saved += hi - lo;
        The().Look(lo, hi, pieces, ~size_t{0});
        for (const Book::Piece& p : pieces) texel_counts.saved_over_older += p.what.due.size() > 1 ? p.hi - p.lo : 0;
    });
}
/// Its bytes [lo, hi), no texel's, are about to be booked as landed. An older save that owes them too is dropped by that.
void CountLanded(Name save, u64 lo, u64 hi) {
    if constexpr (!CohBook::Counting) return;
    std::vector<Book::Piece> pieces;
    The().Look(lo, hi, pieces, ~size_t{0});
    for (const Book::Piece& p : pieces) texel_counts.landed_over_older += p.what.due.size() > 1 && *p.what.due.begin() != save ? p.hi - p.lo : 0;
}

/// The GOBs that would have to be split just now: another entry shows them, or a save owes something there.
void ReportTexels() {
    if (!operating) return;
    struct Span {
        u64 lo, hi, most; ///< `most`: the largest end up to here
        const Entry* e;
    };
    u64 gobs = 0, image = 0, buffer = 0, other = 0, owed = 0, split = 0, images_with = 0;
    {
        std::scoped_lock lock{names_mutex};
        std::vector<Span> spans;
        for (const auto& [handle, e] : by_handle) for (const Shows& s : e.shows) if (s.place != Nowhere) spans.push_back({s.place, s.place + s.size, 0, &e});
        std::ranges::sort(spans, {}, &Span::lo);
        u64 most = 0;
        for (Span& s : spans) s.most = most = (std::max)(most, s.hi);
        std::vector<Book::Piece> pieces;
        std::vector<Part> at;
        for (const auto& [handle, e] : by_handle) {
            if (!e.bare) continue;
            ++images_with;
            for (const Bare& b : *e.bare) {
                at.clear();
                OfOffsets(e, b.at, b.at + 0x200, at);
                if (at.empty()) continue;
                ++gobs;
                bool by_image = false, by_buffer = false, by_other = false, by_save = false;
                for (const Part& p : at) {
                    for (auto s = std::ranges::lower_bound(spans, p.hi, {}, &Span::lo); s != spans.begin() && std::prev(s)->most > p.lo;) {
                        --s;
                        if (s->hi <= p.lo || s->e == &e) continue;
                        (s->e->what == What::Image ? by_image : s->e->what == What::Buffer ? by_buffer : by_other) = true;
                    }
                    The().Look(p.lo, p.hi, pieces, ~size_t{0});
                    for (const Book::Piece& q : pieces) by_save |= q.what.due.size() != 0;
                }
                image += by_image;
                buffer += by_buffer;
                other += by_other;
                owed += by_save;
                split += by_image || by_buffer || by_other || by_save;
            }
        }
    }
    const TexelCounts& c = texel_counts;
    LOG_INFO(HW_GPU, "coh_book texels {}: images={} GOBs with bytes of no texel={}; shown by another image={} a buffer copy={} others={}, a save owes there={}; to be split={}. Bytes: moved, the source had no texel={} (memory had them={} another view={} nobody={}); "
                     "written over by an image without a texel there={} (memory had them={} another view={}; a save owed them={}); saved without a texel={}, over an older save={}, which the landing dropped={}",
             gobs ? "COUNTED" : "NOT_EXERCISED", images_with, gobs, image, buffer, other, owed, split, c.moved.load(), c.moved_memory.load(), c.moved_view.load(), c.moved_nobody.load(),
             c.struck.load(), c.struck_memory.load(), c.struck_view.load(), c.struck_due.load(), c.saved.load(), c.saved_over_older.load(), c.landed_over_older.load());
}
} // Anonymous namespace
