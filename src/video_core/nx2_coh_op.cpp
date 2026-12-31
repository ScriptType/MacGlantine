// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/nx2_coh_op.h"
#include "video_core/nx2_coh_apart.h"

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>

namespace VideoCommon::CohBook {

void Operation::Take(Book& book, std::span<const Want> wants) noexcept {
    for (const bool writes : {false, true}) {
        for (const Want& want : wants) {
            if (want.writes != writes || want.reach.empty()) continue;
            ++counts.takes;
            // (every view is busy until the end, also one that needs nothing: a later Take must not have it forgotten)
            counts.nobody_bytes += book.Take(want.view, want.covers ? Reach{} : Reach{want.reach}, taken, want.guessed);
            counts.clean += !want.covers && taken.empty();
            for (const Move& move : taken) Add(book, move);
        }
    }
    Tidy();
}

void Operation::Widen(Book& book, Name v, std::span<const Part> all, u32 page_bits, const std::function<bool(const Part&)>& may) {
    WidenMemory(book, v, all, page_bits, plan, may, [&](const Part& more) {
        (void)book.Take(v, {&more, 1}, taken, true);
        for (const Move& move : taken) {
            ++counts.widened;
            counts.widened_bytes += move.hi - move.lo;
            Add(book, move);
        }
    });
    Tidy();
}

void Operation::WidenMemory(Book& book, Name v, std::span<const Part> all, u32 page_bits, const std::vector<Move>& plan,
                            const std::function<bool(const Part&)>& may, const std::function<void(const Part&)>& take) {
    Lent<Book::Piece> pieces;
    const size_t first = plan.size();
    const auto missing = [](const Book::Piece& p) {
        return p.what.hold.count == 1 && p.what.hold.Has(Memory) && p.what.due.size() == 0;
    };
    for (size_t i = 0; i < first; ++i) {
        const Move move = plan[i];
        if (move.lo >= move.hi || move.from != Memory || Book::NameOf(move.to) != v) continue; // (none left of it: Replace)
        const auto part = std::ranges::find_if(all, [&](const Part& p) { return p.edge == Book::EdgeOf(move.to) && p.lo <= move.lo && move.hi <= p.hi; });
        if (part == all.end()) continue;
        const u64 lo = (std::max)(part->lo, move.lo >> page_bits << page_bits), hi = (std::min)(part->hi, (((move.hi - 1) >> page_bits) + 1) << page_bits);
        if ((lo == move.lo && hi == move.hi) || !may({move.lo, move.hi, part->edge})) continue;
        // A move can span pages. Never take more than one page extra, both ends together.
        u64 left = (u64{1} << page_bits) - 1;
        const auto extend = [&](u64 a, u64 b) {
            const Part more{a, b, part->edge};
            if (a < b && may(more)) {
                take(more);
                left -= b - a;
            }
        };
        book.Look(lo, move.lo, pieces, 256);
        u64 from = move.lo;
        if (!pieces.empty() && pieces.back().hi == move.lo) {
            for (size_t n = pieces.size(); n-- > 0 && missing(pieces[n]);) from = pieces[n].lo;
        }
        extend(from, move.lo);
        book.Look(move.hi, hi, pieces, 256);
        u64 to = move.hi;
        for (size_t n = 0; n < pieces.size() && missing(pieces[n]); ++n) to = pieces[n].hi;
        extend(move.hi, (std::min)(to, move.hi + left));
    }
}

void Operation::Leave(Book& book, std::span<const Move> moves) {
    for (const Move& move : moves) {
        ++counts.left;
        counts.left_bytes += move.hi - move.lo;
        book.Refused(move);
    }
}

/// A view can be bound several times, and each Take asks the book anew. Where a store of the game came between two of them the view lacks bytes again
/// that the plan brings it already. All moves are carried out in one batch without an order between them: a byte that is written twice there may
/// end as the older one. So the plan brings each byte once, from whom the book named last. Pieces are cut in place: who goes through the plan
/// by number (WidenMemory) finds the others where they were; Tidy takes out what nothing is left of.
void Operation::Replace(const Move& move) {
    auto it = entered.upper_bound({move.to, move.lo});
    if (it != entered.begin() && std::prev(it)->first.first == move.to) --it;
    std::vector<std::pair<u64, Entered>> before;
    while (it != entered.end() && it->first.first == move.to && it->first.second < move.hi) {
        if (it->second.hi <= move.lo) {
            ++it;
            continue;
        }
        before.emplace_back(it->first.second, it->second);
        it = entered.erase(it);
    }
    if (before.empty()) return;
    for (const auto& [lo, was] : before) {
        if (lo < move.lo) entered[{move.to, lo}] = {move.lo, was.from};
        if (move.hi < was.hi) entered[{move.to, move.hi}] = {was.hi, was.from};
    }
    for (size_t i = 0, count = plan.size(); i < count; ++i) {
        const Move was = plan[i];
        if (was.to != move.to || was.lo >= move.hi || was.hi <= move.lo) continue;
        ++counts.replaced;
        counts.replaced_bytes += (std::min)(was.hi, move.hi) - (std::max)(was.lo, move.lo);
        plan[i].hi = (std::max)(was.lo, (std::min)(was.hi, move.lo)); // (what lies before it; nothing: empty)
        if (move.hi < was.hi) {
            Move rest = was;
            rest.lo = move.hi;
            plan.push_back(rest);
        }
    }
}
void Operation::Tidy() {
    std::erase_if(plan, [](const Move& m) { return m.lo >= m.hi; });
}

/// The book names whoever holds the bytes, also a view that was entered a moment ago and gets them in this very batch. MOVE
/// reads all sources as they were before it. So the first source is named instead, for each piece: it held them before.
void Operation::Add(Book& book, const Move& move) noexcept {
    Replace(move);
    const auto add = [&](Key from, u64 lo, u64 hi) {
        const Move now{from, move.to, lo, hi};
        plan.push_back(now);
        entered[{move.to, lo}] = {hi, from};
        ++counts.moves;
    };
    if (move.from == Memory) return add(Memory, move.lo, move.hi); // (never a target)
    u64 at = move.lo;
    auto it = entered.upper_bound({move.from, at});
    if (it != entered.begin() && std::prev(it)->first.first == move.from) --it;
    for (; it != entered.end() && it->first.first == move.from && it->first.second < move.hi; ++it) {
        const u64 lo = (std::max)(at, it->first.second), hi = (std::min)(move.hi, it->second.hi);
        if (lo >= hi) continue;
        const Key first = it->second.from; // (`add` may put into `entered`)
        if (at < lo) add(move.from, at, lo);
        ++counts.chained;
        add(first, lo, hi);
        at = hi;
    }
    if (at < move.hi) add(move.from, at, move.hi);
}

void Operation::Drop(Book& book, const Move& move) {
    // Asked before the view goes out: where a report is the newest nobody can bring it, and a write takes nothing from it (T, W3).
    const bool report = book.IsReport(move.from);
    ++(report ? counts.reports : counts.dropped);
    (report ? counts.report_bytes : counts.dropped_bytes) += move.hi - move.lo;
    book.Refused(move);
    if (report) return;
    std::vector<Book::Piece> pieces;
    book.Look(move.lo, move.hi, pieces, 256);
    for (const auto& p : pieces) unserved.push_back({move.to, p.lo, p.hi, p.what.hold});
}

std::vector<Operation::Overlap> Operation::Overlaps(std::span<const Output> outputs) {
    bool pieces = false;
    const auto apart = Apart(outputs, &pieces);
    ++(!apart ? looked.many_runs : !*apart ? looked.over : pieces ? looked.by_pieces : looked.by_ranges);
    if (apart.value_or(false)) return {}; // (nearly always: the targets of a draw have hundreds of rows, and none to sort)
    struct Edge {
        u64 at;
        bool begins;
        size_t output;
        Key key;
    };
    std::vector<Edge> edges;
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (const Part& p : outputs[i].reach) {
            edges.push_back({p.lo, true, i, outputs[i].view | p.edge});
            edges.push_back({p.hi, false, i, outputs[i].view | p.edge});
        }
    }
    std::ranges::sort(edges, [](const Edge& a, const Edge& b) { return std::tuple{a.at, a.begins} < std::tuple{b.at, b.begins}; });
    std::vector<Overlap> out;
    std::vector<std::pair<size_t, Key>> here;
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto one = std::pair{edges[i].output, edges[i].key};
        if (edges[i].begins) here.insert(std::ranges::upper_bound(here, one), one);
        else here.erase(std::ranges::find(here, one));
        if (i + 1 == edges.size() || edges[i + 1].at == edges[i].at) continue;
        // (one key several times is one place bound twice: the chip writes it once)
        const auto last_cover = std::find_if(here.rbegin(), here.rend(), [&](const auto& o) { return outputs[o.first].covers; });
        const auto from = last_cover == here.rend() ? here.begin() : std::prev(last_cover.base());
        if (std::all_of(from, here.end(), [&](const auto& o) { return o.second == from->second; })) continue;
        Overlap now{edges[i].at, edges[i + 1].at, {from, here.end()}};
        if (!out.empty() && out.back().hi == now.lo && out.back().by == now.by) out.back().hi = now.hi;
        else out.push_back(std::move(now));
    }
    return out;
}

bool Operation::Accept(Book& book, std::span<const Output> outputs, MergeMembers* members) {
    // (where a writer was refused its bytes are still settled below: until then nobody it names is forgotten)
    const bool ended = book.Accepted(outputs, true, members, unserved.empty());
    std::vector<Range> rest, left;
    for (size_t i = outputs.size(); i-- > 0;) { // (of several refused writers the last one: the first to be given the bytes keeps them)
        for (const Unserved& u : unserved) {
            // (memory never refuses: where it is among them only the room was short)
            if (outputs[i].view != Book::NameOf(u.to) || u.were.Has(Memory) || u.were.Has(Lost)) continue;
            for (const Part& p : outputs[i].reach) { // only what it wrote: what was wanted can be the whole image, and one layer of it drawn
                if (p.edge != Book::EdgeOf(u.to) || p.hi <= u.lo || u.hi <= p.lo) continue;
                rest.assign(1, {(std::max)(u.lo, p.lo), (std::min)(u.hi, p.hi)});
                // Where one that refused wrote itself in this operation it has the older bytes too: there it stays the holder (W4, one in M).
                for (const Output& other : outputs) {
                    for (const Part& q : other.reach) {
                        if (!u.were.Has(other.view | q.edge)) continue;
                        left.clear();
                        for (const Range& r : rest) {
                            const u64 lo = (std::max)(r.lo, q.lo), hi = (std::min)(r.hi, q.hi);
                            if (lo >= hi) {
                                left.push_back(r);
                                continue;
                            }
                            ++counts.rival;
                            counts.rival_bytes += hi - lo;
                            if (r.lo < lo) left.push_back({r.lo, lo});
                            if (hi < r.hi) left.push_back({hi, r.hi});
                        }
                        rest.swap(left);
                    }
                }
                for (const Range& r : rest) {
                    const u64 bytes = book.Instead(u.were, u.to, r.lo, r.hi);
                    counts.instead += bytes != 0;
                    counts.instead_bytes += bytes;
                }
            }
        }
    }
    return ended;
}

void Operation::Again(Book& book, std::span<const Move> refused) try {
    plan.clear();
    std::vector<Book::Piece> pieces;
    for (const Move& move : refused) {
        if (const std::pair pair{move.from, move.to}; std::ranges::find(tried, pair) == tried.end()) tried.push_back(pair);
    }
    for (const Move& move : refused) {
        for (u64 at = move.lo; at < move.hi;) {
            book.Look(at, move.hi, pieces, 64);
            if (pieces.empty()) break;
            for (const auto& p : pieces) {
                at = p.hi;
                const Move part{move.from, move.to, p.lo, p.hi};
                if (!p.what.hold.Has(move.to)) continue; // (a store came over it: nothing to bring any more)
                const Key* other = nullptr;
                for (const Key& k : p.what.hold) {
                    // Whoever was entered in this operation has them from one of the others, or not at all.
                    const auto it = entered.upper_bound({k, p.lo});
                    const bool now = it != entered.begin() && std::prev(it)->first.first == k && std::prev(it)->second.hi > p.lo;
                    if (now || k == move.to || std::ranges::find(tried, std::pair{k, move.to}) != tried.end()) continue;
                    if (!other || (Book::IsSave(*other) && !Book::IsSave(k))) other = &k;
                }
                if (!other) {
                    Drop(book, part);
                    continue;
                }
                ++counts.second;
                plan.push_back({*other, move.to, p.lo, p.hi});
            }
        }
    }
} catch (...) {
    // The first pass made everything except `refused`. A partial retry
    // list does not name every provisional target; the input still does.
    Abandon(book, refused);
    throw;
}

void Operation::Abandon(Book& book, std::span<const Move> moves) noexcept {
    for (const Move& move : moves) book.Refused(move);
    plan.clear();
    unserved.clear(); // (nobody refused: the operation goes the old way)
}

void Operation::End(Book& book, bool ended) noexcept {
    if (!ended) book.EndOperation();
    entered.clear();
    plan.clear();
    tried.clear();
    unserved.clear();
}

} // namespace VideoCommon::CohBook

