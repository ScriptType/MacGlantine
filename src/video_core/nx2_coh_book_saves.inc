// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// A view leaves (RULES-BOOK.md, G): what it alone has is saved first. The save is the holder then, it can be a source of a move, and
// it lands page by page under the page's stripe, on a thread of its own: nobody waits for it. The memory pages it owes stay closed by a debt of the page
// gate (Common::PageGate). A debt keeps a forced opening from passing a pending save.
// Included by the feed.

namespace {
struct Saved {
    SaveLengths::Evidence lengths;
    Name name{};
    bool image{};
    u64 begin{};               ///< Of a buffer copy: the first byte that was saved, in its own bytes
    std::vector<Range> where;  ///< What it is for
    std::vector<Shows> shows;  ///< The view's list, as it left
    struct Owed {
        u64 page; ///< Of the backing
        Common::PageGate::Debt debt;
        bool over{}; ///< It ended alone (GiveUpSaves)
    };
    std::vector<Owed> debts; ///< One for each page, by page
    u64 bytes{};
};
struct Saves {
    /// The book lands saves in the game's memory.
    bool lands{BookDoor::decide};
    const size_t Most{BookDoor::decide ? size_t{1024} : size_t{64}};
    const u64 MostBytes{BookDoor::decide ? 1024ULL << 20 : 256ULL << 20};
    std::mutex mutex; ///< Over the list. The book's lock comes after it, a stripe never under it
    std::map<u64, Saved> list; ///< By serial
    ByChunk<u64> chunks;       ///< Of `list`, by the pages of its debts
    u64 serials{}, bytes{};
    Tally begun{}, landed{}, landed_bytes{}, overtaken_bytes{}, given_up{}, unsavable{}, unsavable_bytes{}, no_room{}, frees{}, index_compared{}, index_met{}, index_missed{}, not_tried{}, not_tried_wrong{}, kept{}, kept_often{}, never_asked{}, no_entry{}, unreadable{}, unreadable_bytes{}, no_texel{}, open_before{}, compared{}, compared_bytes{}, equal_bytes{}, page_open{}, sources{}, dropped{};
};
Saves saves;
OpSaver* saver = nullptr;

/// Under saves.mutex: where a byte of a save lies, in the bytes its view had.
bool SaveSide(Key key, u64 place, u64& end, OpSide& side) {
    for (const auto& [serial, s] : saves.list) {
        if (s.name != key) continue;
        for (const Shows& at : s.shows) {
            if (at.place == Nowhere || at.place > place || place >= at.place + at.size) continue;
            end = (std::min)(end, at.place + at.size);
            side = {OpSide::Kind::Save, serial, at.offset + (place - at.place) - s.begin, at.device + (place - at.place), key};
            return true;
        }
    }
    return false;
}
} // Anonymous namespace

void SetSaver(OpSaver* now) noexcept {
    saver = now;
}

void Leaving(u64 handle, void* image, bool readable, const OpCount& count, const OpOwe& owe) noexcept try {
    if (!operating || !saver || !running.load(std::memory_order_relaxed)) return;
    Saved now;
    std::vector<Part> all;
    Name view;
    std::pair<u64, u64> number; // (before the look: a change behind it is asked for again)
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return void(++saves.no_entry); // (it was forgotten before: what only it had is lost, and nobody would know)
        if (e->what == What::Shader) return;
        view = e->name;
        number = {The().LossNumber(view), e->version};
        all = Places(e->shows);
        now.image = e->what == What::Image;
        now.shows = e->shows;
        if (!now.image) for (Shows& s : now.shows) s.offset = s.device - e->begin;
    }
    std::vector<Range> sole;
    The().SoleIn(view, all, sole);
    if (sole.empty()) return;
    const auto not_saved = [handle](NotSaved why) {
        std::scoped_lock lock{names_mutex};
        if (Entry* const e = Find(handle)) e->not_saved = why;
    };
    u64 bytes = 0;
    for (const Range& r : sole) bytes += r.hi - r.lo;
    if (!readable || off_recorder) { // (deleted at once, or on a thread that cannot record)
        ++saves.unreadable;
        not_saved(NotSaved::Unreadable);
        saves.unreadable_bytes += bytes;
        return;
    }
    {
        std::scoped_lock lock{saves.mutex};
        if (saves.list.size() >= saves.Most || saves.bytes + bytes > saves.MostBytes) return void(++saves.no_room), not_saved(NotSaved::NoRoom);
    }
    // The saver first: closing and owing the pages of what it refuses anyway would be repeated at every try.
    bool for_good = false;
    if (const char* never = nullptr; now.image && !saver->MaySave(image, never, for_good)) {
        if (!never) return void(++saves.no_room), not_saved(NotSaved::NoRoom);
        ++saves.never_asked;
        bool named = false;
        {
            std::scoped_lock lock{names_mutex};
            if (Entry* const e = Find(handle)) {
                named = std::exchange(e->not_saved, NotSaved::Refused) == NotSaved::Refused;
                if (for_good) e->never_saved = number;
            }
        }
        if (named) return;
        ++saves.unsavable;
        saves.unsavable_bytes += bytes;
        LOG_INFO(HW_GPU, "coh_op leaving: image {:#x} at {:#x}+{:#x} alone has {} bytes and cannot be saved as it is: {}{} ({})", handle, now.shows.empty() ? 0 : now.shows.front().device,
                 std::accumulate(now.shows.begin(), now.shows.end(), u64{0}, [](u64 sum, const Shows& s) { return sum + s.size; }), bytes, never, for_good ? ", for good" : "", saver->KindOf(image));
        return;
    }
    // Where a page is open stores come unseen, and whatever the book says of it is not to be believed: nothing of it is saved. Asked before
    // this function's own counts close it.
    std::vector<Range> believed;
    for (const Range& r : sole) {
        for (const Shows& s : now.shows) {
            if (s.place == Nowhere) continue;
            const u64 stop = (std::min)(r.hi, s.place + s.size);
            for (u64 at = (std::max)(r.lo, s.place); at < stop;) {
                const u64 end = (std::min)(stop, (at / PageSize + 1) * PageSize);
                if (!page_closed(memory_context, at / PageSize, (s.device + (at - s.place)) / PageSize)) saves.open_before += end - at;
                else if (!believed.empty() && believed.back().hi == at) believed.back().hi = end;
                else believed.push_back({at, end});
                at = end;
            }
        }
    }
    sole = std::move(believed);
    if (sole.empty()) return not_saved(NotSaved::PageOpen);
    // The pages are closed and owed before the book is asked again: from here on every store there is told.
    std::vector<std::pair<u64, u64>> pages; // (of the backing, device)
    for (const Range& r : sole) {
        for (const Shows& s : now.shows) {
            if (s.place == Nowhere) continue;
            const u64 lo = (std::max)(r.lo, s.place), hi = (std::min)(r.hi, s.place + s.size);
            for (u64 at = lo; at < hi; at = (at & ~(PageSize - 1)) + PageSize) pages.emplace_back(at / PageSize, (s.device + (at - s.place)) / PageSize);
        }
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), pages.end());
    for (const auto& [page, device] : pages) {
        Common::PageGate::Debt debt;
        count(device * PageSize, PageSize, 1);
        owe(device * PageSize, PageSize, debt);
        count(device * PageSize, PageSize, -1); // (it stays closed: owed)
        if (!debt.HasAll()) return void(++saves.page_open), not_saved(NotSaved::PageMoved); // (the memory there is another one by now)
        now.debts.push_back({page, std::move(debt)});
    }
    std::erase_if(now.shows, [](const Shows& s) { return s.place == Nowhere; });
    // Only what nobody else has: these pages are owed. What another view has too stays that one's duty, and its own count keeps the page closed.
    std::vector<Part> alone;
    for (const Part& p : all) {
        for (const Range& r : sole) {
            if ((std::max)(p.lo, r.lo) < (std::min)(p.hi, r.hi)) alone.push_back({(std::max)(p.lo, r.lo), (std::min)(p.hi, r.hi), p.edge});
        }
    }
    now.name = The().Save(view, alone, now.where);
    The().EndOperation();
    if (!now.name) return; // (stores took it all meanwhile)
    if (now.image) CountSaved(view, alone);
    u64 lo = ~u64{0}, hi = 0;
    for (const Range& r : now.where) {
        now.bytes += r.hi - r.lo;
        for (const Shows& s : now.shows) {
            const u64 a = (std::max)(r.lo, s.place), b = (std::min)(r.hi, s.place + s.size);
            if (a < b) lo = (std::min)(lo, s.offset + (a - s.place)), hi = (std::max)(hi, s.offset + (b - s.place));
        }
    }
    if (!now.image) now.begin = lo &= ~u64{15};
    if (SaveLengths::on && !now.image && !now.shows.empty() && BookDoor::Active()) {
        const u64 base = now.shows.front().device - now.shows.front().offset;
        now.lengths = SaveLengths::Capture(base + lo, base + hi);
    }
    const u64 serial = ++saves.serials;
    if (!(now.image ? saver->SaveImage(image, serial) : saver->SaveBuffer(handle, lo, hi, serial))) {
        ++saves.unsavable;
        saves.unsavable_bytes += now.bytes;
        not_saved(NotSaved::Refused);
        The().EndSave(now.name, now.where);
        return;
    }
    ++saves.begun;
    std::scoped_lock lock{saves.mutex};
    saves.bytes += now.bytes;
    for (const Saved::Owed& o : now.debts) saves.chunks.Add(serial, o.page * PageSize, (o.page + 1) * PageSize);
    saves.list.emplace(serial, std::move(now));
} catch (...) {
    ++seen.sample_full;
}

/// What is still awaited of the save, against memory as it is, page by page under the stripe. Nothing is written and the book is told nothing:
/// memory does not have these bytes, and when the save ends nobody has them, as today. Others than memory's are what today's program loses here,
/// or what the game stored without anybody seeing it.
static void CompareSave(Name name, u64 begin, std::span<const Range> where, std::span<const Shows> shows, std::span<const u8> guest, std::span<const u8> mask) {
    std::vector<Range> awaited;
    bool any = false;
    for (const Range& r : where) {
        for (const Shows& s : shows) {
            const u64 stop = (std::min)(r.hi, s.place + s.size);
            for (u64 lo = (std::max)(r.lo, s.place); lo < stop;) {
                const u64 hi = (std::min)(stop, (lo / PageSize + 1) * PageSize), from = s.offset + (lo - s.place) - begin;
                const u64 at = std::exchange(lo, hi);
                if (from + (hi - at) > guest.size()) continue;
                const Stripes stripe{at, hi - at};
                if (!stripe) continue;
                The().Landing(name, at, hi, awaited);
                for (const Range& d : awaited) {
                    for (u64 i = d.lo; i < d.hi; ++i) {
                        const u64 k = from + (i - at);
                        if (!mask.empty() && mask[k] == 0) {
                            ++saves.no_texel;
                            continue;
                        }
                        any = true;
                        ++saves.compared_bytes;
                        saves.equal_bytes += guest[k] == backing[i];
                    }
                }
            }
        }
    }
    saves.compared += any;
}

// Save parts pair a backing range with its offset in the staging bytes. Group
// contiguous offsets before asking Landing: intervening guest stores can cut
// holes out of due, but neither a hole nor a remapping moves the exact tail.
using SavePart = std::pair<Range, u64>;
static void ForSaveRuns(std::span<const SavePart> parts, bool image, const SaveLengths::Evidence& lengths, auto&& each) {
    while (!parts.empty()) {
        size_t count = 0;
        const u64 start = parts.front().second;
        u64 end = start;
        do {
            const Range& r = parts[count++].first;
            end += r.hi - r.lo;
        } while (count < parts.size() && parts[count].second == end);
        const bool long_run = end - start > 256 * 1024;
        if (lengths) SaveLengths::Joined(*lengths, start, end, long_run);
        // 3.7t: a polled number earlier than this tail in a long buffer needs
        // the game's fence. Images have no such publication contract.
        const u64 exact = image ? end : long_run ? end - 4096 : start;
        for (const auto& [r, from] : parts.first(count)) {
            const u64 plain = std::clamp(exact, from, from + (r.hi - r.lo)) - from;
            each(r, from, r.lo + plain);
        }
        parts = parts.subspan(count);
    }
}

static std::vector<SavePart> SaveParts(std::vector<Shows>& shows, std::vector<Range>& where, u64 begin) {
    // Logical order, not the physical order of the pages in the backing.
    if (!std::ranges::is_sorted(shows, {}, &Shows::offset)) std::ranges::sort(shows, {}, &Shows::offset);
    if (!std::ranges::is_sorted(where, {}, &Range::lo)) std::ranges::sort(where, {}, &Range::lo);
    std::vector<SavePart> parts;
    for (const Shows& s : shows) {
        for (const Range& r : where) {
            const u64 lo = (std::max)(r.lo, s.place), hi = (std::min)(r.hi, s.place + s.size);
            if (lo < hi) parts.emplace_back(Range{lo, hi}, s.offset + (lo - s.place) - begin);
        }
    }
    return parts;
}

void LandSave(u64 serial, std::span<const u8> guest, std::span<const u8> mask, bool native) noexcept try {
    Name name;
    u64 begin;
    bool image;
    SaveLengths::Evidence lengths;
    std::vector<Range> where;
    std::vector<Shows> shows;
    {
        std::scoped_lock lock{saves.mutex};
        const auto it = saves.list.find(serial);
        if (it == saves.list.end()) return;
        name = it->second.name;
        image = it->second.image;
        lengths = it->second.lengths;
        begin = it->second.begin;
        where = it->second.where;
        shows = it->second.shows;
    }
    if (!saves.lands) return CompareSave(name, begin, where, shows, guest, mask);
    const u64 whole = std::accumulate(where.begin(), where.end(), u64{0}, [](u64 sum, const Range& r) { return sum + (r.hi - r.lo); });
    u64 came = 0;
    std::vector<Range> awaited;
    const auto parts = SaveParts(shows, where, begin);
    ForSaveRuns(parts, image, lengths, [&](Range part, u64 from, u64 exact_from) {
        const u64 lo = part.lo, hi = part.hi;
        if (from + (hi - lo) > guest.size()) return;
        // Through the one place where anything lands. A store on the page either comes before this hold of the stripe and is asked
        // for here, or comes after it.
        (void)BookLanding::LandBook(lo, hi, guest.data() + from, [&](u64 at, u64 end, const BookLanding::BookLand& land) {
            The().Landing(name, at, end, awaited);
            // This hold covers just one physical page. Its sticky bit and fence are due
            // before the first actual copy, never for a canceled or all-padding page.
            bool mark = native && Coh::Ingress::active;
            const auto copy = [&](u64 first, u64 stop) {
                if (mark) {
                    Coh::Ingress::MarkHost(backing + first, stop - first);
                    Coh::Ingress::Fence();
                    mark = false;
                }
                land(first, stop, exact_from);
            };
            for (const Range& d : awaited) {
                came += d.hi - d.lo;
                if (mask.empty()) {
                    copy(d.lo, d.hi);
                    continue;
                }
                const auto texel = [&](u64 place) { return mask[from + (place - lo)] != 0; };
                for (u64 i = d.lo; i < d.hi;) { // (where the view had no texel memory keeps its own)
                    u64 stop = i + 1;
                    while (stop < d.hi && texel(stop) == texel(i)) ++stop;
                    if (texel(i)) copy(i, stop);
                    else CountLanded(name, i, stop), saves.no_texel += stop - i; // (booked as landed all the same: memory is named for bytes the view had not)
                    i = stop;
                }
            }
            The().Landed(name, at, end);
            Trace(Event::Land, name, at, end);
        });
    });
    UboTags::guest_writebacks.fetch_add(1, std::memory_order_release); // (the uniform stream compares its slots again)
    saves.landed_bytes += came;
    saves.overtaken_bytes += whole - came;
    ++saves.landed;
} catch (...) {
    ++seen.sample_full;
}

bool SaveAwaited(u64 serial) noexcept {
    std::scoped_lock lock{saves.mutex};
    const auto it = saves.list.find(serial);
    return it != saves.list.end() && !The().Done(it->second.name);
}
void EndSave(u64 serial) noexcept {
    Saved gone;
    {
        std::scoped_lock lock{saves.mutex};
        const auto it = saves.list.find(serial);
        if (it == saves.list.end()) return;
        gone = std::move(it->second);
        for (const Saved::Owed& o : gone.debts) saves.chunks.Remove(serial, o.page * PageSize, (o.page + 1) * PageSize);
        saves.list.erase(it);
        saves.bytes -= gone.bytes;
    }
    if (!The().Done(gone.name)) ++saves.dropped;
    u64 bytes = 0, place = 0;
    std::vector<Range> due;
    if (Counting) for (const Range& r : gone.where) {
        The().Landing(gone.name, r.lo, r.hi, due);
        for (const Range& d : due) place = bytes ? place : d.lo, bytes += d.hi - d.lo;
    }
    if (Counting) CountEnd("leaving", gone.name, {bytes, place}, Unlanded::Leaving, 0);
    ended[2 + gone.image].Add(gone.bytes, The().EndSave(gone.name, gone.where));
} // (its debts end here)

/// The memory page is about to be opened by force, or belongs to somebody else from now on. Under its stripe: a landing that has begun on the page is over before.
static void GiveUpSaves(u64 page, bool given_away, bool ticket = false) {
    std::vector<Common::PageGate::Debt> debts;
    {
        std::scoped_lock lock{saves.mutex};
        for (const u64 serial : saves.chunks.In(page * PageSize, (page + 1) * PageSize)) {
            auto& owed = saves.list.at(serial).debts;
            const auto at = std::ranges::lower_bound(owed, page, {}, &Saved::Owed::page);
            if (at != owed.end() && at->page == page && !std::exchange(at->over, true)) debts.push_back(std::move(at->debt));
        }
    }
    if (debts.empty() && !ticket) return;
    ++saves.given_up;
    std::unique_lock<std::mutex> stripe;
    if (std::mutex* const one = stripe_of ? stripe_of(backing + page * PageSize) : nullptr) stripe = std::unique_lock{*one};
    if (given_away) The().GivenAway(page * PageSize, (page + 1) * PageSize);
    else (void)The().ForcedOpen(page * PageSize, (page + 1) * PageSize);
}
/// Between two maps of memory: every page of [place, place + size) that a save owes.
static void GiveUpSavesIn(u64 place, u64 size) {
    std::vector<u64> pages;
    size = (std::min)(size, backing_size - place);
#ifdef NX2_COH_DIAG
    const bool compares = saves.frees++ % 64 == 0;
    saves.index_compared += compares;
#endif
    {
        std::scoped_lock lock{saves.mutex};
        for (const u64 serial : saves.chunks.In(place, place + size)) {
            const auto& owed = saves.list.at(serial).debts;
            for (auto at = std::ranges::lower_bound(owed, place / PageSize, {}, &Saved::Owed::page); at != owed.end() && at->page * PageSize < place + size; ++at) {
                if (!at->over) pages.push_back(at->page);
            }
        }
#ifdef NX2_COH_DIAG
        // One free in 64: the same question by a search through all of them, in the same hold.
        if (compares) {
            std::vector<u64> all, named = pages;
            for (const auto& [serial, s] : saves.list) for (const Saved::Owed& o : s.debts) if (!o.over && o.page * PageSize < place + size && place < (o.page + 1) * PageSize) all.push_back(o.page);
            std::ranges::sort(all), std::ranges::sort(named);
            saves.index_missed += all != named;
        }
#endif
    }
    // A ticket can already be between Landing and the copy. Never take a stripe under
    // names_mutex. The same page cuts its leaving saves and its fence tickets together.
    if (BookDoor::decide) {
        std::scoped_lock lock{names_mutex};
        for (const void* const ticket : ticket_chunks.In(place, place + size)) {
            for (const auto& saved : tickets.at(ticket).where) for (const Range& r : saved) {
                const u64 end = (std::min)(place + size, r.hi);
                for (u64 page = (std::max)(place, r.lo) / PageSize; page * PageSize < end; ++page) pages.push_back(page);
            }
        }
#ifdef NX2_COH_DIAG
        if (compares) {
            auto near = ticket_chunks.In(place, place + size);
            std::ranges::sort(near);
            for (const auto& [ticket, t] : tickets) for (const auto& saved : t.where) for (const Range& r : saved) {
                if (r.lo < place + size && place < r.hi && !std::ranges::binary_search(near, ticket)) ++saves.index_missed;
            }
        }
#endif
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
#ifdef NX2_COH_DIAG
    saves.index_met += compares && !pages.empty();
#endif
    for (const u64 page : pages) GiveUpSaves(page, true, true);
}
void SavesGiveUp(u64 page) noexcept {
    if (operating) GiveUpSaves(page, false);
}
#ifdef NX2_COH_DIAG
std::string SavesOwing(u64 page) {
    std::string text;
    std::scoped_lock lock{saves.mutex};
    for (const auto& [serial, one] : saves.list) {
        for (const Saved::Owed& o : one.debts) if (o.page == page && !o.over) text += fmt::format(" {}", serial);
    }
    return text.empty() ? " none" : text;
}
#endif
static void ReportSaves() {
#ifdef NX2_COH_DIAG
    size_t open = 0;
    for (Shelf& shelf : shelves) {
        std::scoped_lock lock{shelf.mutex};
        for (const auto& [place, line] : shelf.reports) open += line.size();
    }
    LOG_INFO(HW_GPU, "coh_op growth: index of frees {}: frees={} compared={} of these met a save or ticket={} wrong={}; reports still open={} ended elsewhere than their address leads={}; images not tried again={} wrong={}",
             saves.index_missed ? "WRONG" : saves.index_met ? "RIGHT" : "NOT_EXERCISED", saves.frees.load(), saves.index_compared.load(), saves.index_met.load(), saves.index_missed.load(), open, decided.report_moved.load(), saves.not_tried.load(), saves.not_tried_wrong.load());
#endif
    LOG_INFO(HW_GPU, "coh_op leaving {}: saves={} landed={} bytes={} overtaken={}; used as a source={}; not saved: refused={},{} (asked again {} times, not tried again {} times, of these WRONG {}) no_room={} deleted at once={},{} page_open={}; NO_ENTRY={}; without a texel={}; compared={},{} of these as memory has them={}; page open before={}; pages given up={} ended_unlanded={} under way={}; kept for want of a save={}, again and again={}; frees={} compared={} times the index was wrong={}",
             saves.no_entry || saves.index_missed || saves.not_tried_wrong ? "WRONG" : saves.landed || saves.compared ? "RIGHT" : "NOT_EXERCISED", saves.begun.load(), saves.landed.load(), saves.landed_bytes.load(), saves.overtaken_bytes.load(), saves.sources.load(), saves.unsavable.load(), saves.unsavable_bytes.load(), saves.never_asked.load() - (std::min)(saves.never_asked.load(), saves.unsavable.load()), saves.not_tried.load(), saves.not_tried_wrong.load(),
             saves.no_room.load(), saves.unreadable.load(), saves.unreadable_bytes.load(), saves.page_open.load(), saves.no_entry.load(), saves.no_texel.load(), saves.compared.load(), saves.compared_bytes.load(), saves.equal_bytes.load(), saves.open_before.load(), saves.given_up.load(), saves.dropped.load(), saves.list.size(), saves.kept.load(), saves.kept_often.load(), saves.frees.load(), saves.index_compared.load(), saves.index_missed.load());
}
