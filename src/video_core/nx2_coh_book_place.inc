// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Where an image is: only the bytes it can show (RULES-BOOK.md, "Place of an entry").

static void Place(u64 handle, const Range& gone, Unplaced why);
static void CountUnplaced(Name view, std::span<const Part> lost, Unplaced why) noexcept; ///< (nx2_coh_book_decide.inc)

/// The pieces of `list` that lie in `gobs` (by `lo`, none over another).
static std::vector<Piece> Clipped(const std::vector<Piece>& list, const std::vector<Texels>& gobs) {
    std::vector<Piece> out;
    for (const Piece& p : list) {
        const u64 end = p.offset + p.size;
        for (auto g = std::ranges::upper_bound(gobs, p.offset, {}, &Texels::hi); g != gobs.end() && g->lo < end; ++g) {
            const u64 lo = (std::max)(p.offset, g->lo), hi = (std::min)(end, g->hi);
            if (lo != p.offset && !out.empty() && out.back().offset + out.back().size == lo && out.back().device + out.back().size == p.device + (lo - p.offset)) out.back().size += hi - lo;
            else out.push_back({lo, p.device + (lo - p.offset), hi - lo});
        }
    }
    return out;
}

/// Places of the entry's own bytes [first, last).
static void OfOffsets(const Entry& e, u64 first, u64 last, std::vector<Part>& places) {
    auto s = e.rising ? std::ranges::partition_point(e.shows, [&](const Shows& o) { return o.offset + o.size <= first; }) : e.shows.begin();
    for (; s != e.shows.end(); ++s) {
        if (e.rising && s->offset >= last) break;
        const u64 a = (std::max)(first, s->offset), b = (std::min)(last, s->offset + s->size);
        if (a < b && s->place != Nowhere) places.push_back({s->place + (a - s->offset), s->place + (b - s->offset), s->edge});
    }
}

/// The parts of [lo, hi) that lie in `shown` (by place; an entry that shows a place twice has it twice there, told once).
static void Cut(const std::vector<Part>& shown, u64 lo, u64 hi, std::vector<Part>& out) {
    for (const Part& p : shown) {
        if (p.lo >= hi) break;
        const u64 a = (std::max)(lo, p.lo), b = (std::min)(hi, p.hi);
        if (a >= b) continue;
        out.push_back({a, b});
        lo = b;
    }
}

/// The places these levels and layers lie at. Kept with the entry for the parts asked for last: the door, the acceptance and a sampled read share one list. Slot and
/// format say nothing of a place, and the door does not know the slot: they are no part of the key.
static Rows RowsOf(Entry& e, Reaches part, bool write = true) {
    constexpr size_t Most = 12;
    part.slot = Reaches{}.slot;
    part.format = Reaches{}.format;
    if (!e.gobs || part.levels == 0) part = {}; // (all of it)
    const auto give = [write](const std::shared_ptr<const Entry::Resolved>& r) -> Rows {
        if (write && r->whole) {
            ++seen.writes_in_part;
            seen.written_whole_bytes += r->whole;
            seen.written_reached_bytes += r->reached;
        }
        return std::shared_ptr<const std::vector<Part>>{r, &r->parts};
    };
    for (auto it = e.resolved.begin(); it != e.resolved.end(); ++it) {
        if ((*it)->version != e.version || (*it)->view != part) continue;
        std::rotate(it, std::next(it), e.resolved.end()); // (used last)
        return give(e.resolved.back());
    }
    const auto inside = [&](const Texels& t) {
        return t.level >= part.level && t.level - part.level < part.levels &&
               (part.layers == -1 || (t.layer >= part.layer && t.layer - part.layer < part.layers));
    };
    Entry::Resolved now{e.version, part, {}, 0, 0};
    if (part.levels == 0 || std::ranges::all_of(*e.gobs, inside)) {
        now.parts = Places(e.shows);
    } else {
        Range run;
        for (const Texels& t : *e.gobs) {
            if (!inside(t)) continue;
            if (run.hi == t.lo) {
                run.hi = t.hi;
                continue;
            }
            if (run.lo < run.hi) OfOffsets(e, run.lo, run.hi, now.parts);
            run = {t.lo, t.hi};
        }
        if (run.lo < run.hi) OfOffsets(e, run.lo, run.hi, now.parts);
        if (now.parts.empty() && std::ranges::none_of(*e.gobs, inside)) ++seen.layout_invalid;
        now.whole = SizeOf(Places(e.shows));
        now.reached = SizeOf(now.parts);
    }
    if (e.resolved.size() >= Most) e.resolved.erase(e.resolved.begin());
    return give(e.resolved.emplace_back(std::make_shared<const Entry::Resolved>(std::move(now))));
}
/// Rules 3.8d. The places a sampled read of these levels and layers can reach.
static Rows ReadReach(Entry& e, const Reaches& part) {
    Rows rows = RowsOf(e, part, false);
    return rows.empty() ? RowsOf(e, {}, false) : rows; // (nobody can say where these levels lie)
}
/// Bytes [lo, hi) of the backing where the image has a GOB in which not every byte is a texel's.
static bool RestAt(const Entry& e, u64 lo, u64 hi) {
    if (!e.gobs) return false;
    for (const Shows& s : e.shows) {
        if (s.place == Nowhere || s.place >= hi || s.place + s.size <= lo) continue;
        const u64 first = (std::max)(lo, s.place) - s.place + s.offset, last = (std::min)(hi, s.place + s.size) - s.place + s.offset;
        for (auto g = std::ranges::upper_bound(*e.gobs, first, {}, &Texels::hi); g != e.gobs->end() && g->lo < last; ++g) {
            if (g->rest) return true;
        }
    }
    return false;
}
/// Does the store meet a GOB of the image that has padding in it? (Whether it meets the padding itself is not looked up.)
static bool OnRest(Name image, u64 lo, u64 hi) {
    std::scoped_lock lock{names_mutex};
    const auto it = by_name.find(image);
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    return e && RestAt(*e, lo, hi);
}
/// A buffer copy is written there: over such a GOB of an image? One of 64 is looked at.
static void WrittenOverRest(u64 begin, u64 end) {
    static thread_local u32 nr = 0;
    if (!Checks() || (++nr & 63) != 0 || begin >= end) return;
    ++seen.rest_writes_asked;
    std::scoped_lock lock{names_mutex};
    for (const auto& [order, handle] : images) {
        const Entry& e = by_handle.at(handle);
        if (!e.gobs || e.begin >= end || e.end <= begin) continue;
        for (const Part& p : Within(e, begin, end)) {
            if (!RestAt(e, p.lo, p.hi)) continue;
            ++seen.rest_writes;
            return;
        }
    }
}

bool WantsShows(u64 handle) noexcept {
    if (!running.load(std::memory_order_relaxed)) return false;
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    return e && e->what == What::Image && !e->gobs;
}

void ImageShows(u64 handle, std::vector<Texels> gobs, bool slice, std::vector<Bare> bare, s32 block) noexcept try {
    if (!running.load(std::memory_order_relaxed)) return;
    std::ranges::sort(gobs, {}, &Texels::lo);
    u64 left = 0, end = 0;
    for (const Texels& t : gobs) {
        if (t.lo < end || t.lo >= t.hi || t.level < 0 || t.layer < 0) {
            ++seen.layout_invalid;
            return;
        }
        if (end) left += t.lo - end;
        end = t.hi;
    }
    if (!end) {
        ++seen.layout_invalid;
        return;
    }
    ++seen.images_shown;
    seen.slices += slice;
    (slice ? seen.slice_gap_bytes : seen.padding_left_bytes) += left;
    for (const Texels& t : gobs) seen.rest_gob_bytes += t.rest ? t.hi - t.lo : 0;
    size_t parts = 0;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(handle);
        if (!e || e->what != What::Image) return;
        e->gobs = std::make_shared<const std::vector<Texels>>(std::move(gobs));
        e->block = block;
        std::ranges::sort(bare, {}, &Bare::at);
        if (!bare.empty()) e->bare = std::make_shared<const std::vector<Bare>>(std::move(bare));
    }
    Place(handle, {}, Unplaced::Listed);
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e) return;
    parts = e->shows.size();
    seen.place_parts += parts;
    seen.place_most.store((std::max<u64>)(seen.place_most.load(), parts));
    // Another image over a GOB of this one that has padding in it: are whole GOBs enough?
    if (!Checks() || std::ranges::none_of(*e->gobs, &Texels::rest)) return;
    for (const auto& [order, other] : images) {
        const Entry& o = by_handle.at(other);
        if (&o == e || !o.gobs || o.begin >= e->end || o.end <= e->begin) continue;
        for (const Texels& t : *e->gobs) {
            if (!t.rest) continue;
            std::vector<Part> at;
            OfOffsets(*e, t.lo, t.hi, at);
            for (const Part& p : at) {
                for (const Shows& s : o.shows) {
                    const u64 lo = (std::max)(p.lo, s.place), hi = (std::min)(p.hi, s.place + s.size);
                    // (where the other has padding in the same GOB they mostly are the same picture twice)
                    if (s.place != Nowhere && lo < hi && !RestAt(o, lo, hi)) seen.rest_image_bytes += hi - lo;
                }
            }
        }
    }
} catch (...) {
    ++seen.layout_invalid;
}
