// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The book decides (nx2_book_door.h): what the caches ask the book, and what they bring by their own ways when it says so. The letters
// below are its rules (nx2_coh_book.h). Included by the feed. Nothing here emits; no cache is called but through the page
// gate's count, which the renderer registers once (SetGate).

namespace {
/// Under names_mutex: the device ranges of these parts of an entry: by its rows, and within a row by the parts as they stand.
void DevicesFor(const Entry& e, std::span<const Part> parts, std::vector<std::pair<u64, u64>>& out) {
    if (e.shows.size() * parts.size() <= 200) { // (a buffer has a row or two: the plain way is cheaper up to about 14 by 14)
        for (const Shows& s : e.shows) {
            if (s.place == Nowhere) continue;
            for (const Part& p : parts) {
                const u64 lo = (std::max)(p.lo, s.place), hi = (std::min)(p.hi, s.place + s.size);
                if (p.edge == s.edge && lo < hi) out.emplace_back(s.device + (lo - s.place), s.device + (hi - s.place));
            }
        }
        return;
    }
    // An image has hundreds of rows and as many parts. By edge and place each row finds its own; they nearly always come so.
    const auto before = [&](u32 a, u32 b) { return std::tie(parts[a].edge, parts[a].lo) < std::tie(parts[b].edge, parts[b].lo); };
    Lent<u32> order;
    for (u32 i = 1; i < parts.size(); ++i) {
        if (!before(i, i - 1)) continue;
        order.resize(parts.size());
        std::iota(order.begin(), order.end(), u32{0});
        std::ranges::stable_sort(order, before);
        break;
    }
    const auto at = [&](size_t i) { return order.empty() ? static_cast<u32>(i) : order[i]; };
    // How far back a part can begin and still reach a row. Parts that lie over each other are all found.
    bool apart = true;
    u64 longest = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& p = parts[at(i)];
        longest = (std::max)(longest, p.hi - p.lo);
        apart &= i == 0 || parts[at(i - 1)].edge != p.edge || parts[at(i - 1)].hi <= p.lo;
    }
    Lent<u32> found;
    for (const Shows& s : e.shows) {
        if (s.place == Nowhere || s.size == 0) continue;
        const u64 stop = s.place + s.size, from = s.place > longest ? s.place - longest : 0;
        size_t lo = 0;
        for (size_t left = parts.size(); left != 0;) { // the first one that can reach the row
            const size_t half = left / 2;
            const Part& p = parts[at(lo + half)];
            const bool earlier = p.edge != s.edge ? p.edge < s.edge : apart ? p.hi <= s.place : p.lo < from;
            lo = earlier ? lo + half + 1 : lo;
            left = earlier ? left - half - 1 : half;
        }
        found.clear();
        for (; lo < parts.size(); ++lo) {
            const Part& p = parts[at(lo)];
            if (p.edge != s.edge || p.lo >= stop) break;
            if (p.hi > s.place && p.lo < p.hi) found.push_back(at(lo));
        }
        if (!order.empty()) std::ranges::sort(found);
        for (const u32 i : found) {
            const u64 first = (std::max)(parts[i].lo, s.place), last = (std::min)(parts[i].hi, stop);
            out.emplace_back(s.device + (first - s.place), s.device + (last - s.place));
        }
    }
}
/// O4: whoever is about to hold bytes there counts the pages first, whoever else keeps them closed.
bool CloseHeld(std::span<const std::pair<u64, u64>> ranges) {
    return gate_count && CloseFor(ranges, gate_count, true);
}
/// Where the page is open all the same (memory that stays open to the game for good) nobody holds a byte beside memory.
void StrikeWhereOpen(std::span<const std::pair<u64, u64>> ranges) {
    for (const auto& [lo, hi] : ranges) StrikeOpen(lo, hi, decided.holder_on_open_page);
}
/// The device ranges of these parts of a view, as it lies now
void RangesOf(Name name, std::span<const Part> parts, std::vector<std::pair<u64, u64>>& ranges) {
    std::scoped_lock lock{names_mutex};
    const auto it = by_name.find(name);
    if (const Entry* const e = it == by_name.end() ? nullptr : Find(it->second)) DevicesFor(*e, parts, ranges);
}
bool CloseView(Name name, std::span<const Part> parts) {
    if (!gate_count) return false;
    Lent<Part> rest;
    NotCounted(parts, rest);
    if (rest.empty()) return true;
    Lent<std::pair<u64, u64>> ranges;
    RangesOf(name, rest, ranges);
    return CloseHeld(ranges);
}
/// The same before a write is accepted, for the part [a, b) of a placement (Book::KeepSole). The recorder leaves the walk out where the last one ended with a count of
/// the gate on every page and none has gone since. It says nothing of who holds a byte; a page only somebody else keeps closed is never a reason.
void CloseWritten(Name name, std::span<const Part> parts, u64 version, u64 a, u64 b) {
    struct Walked {
        Name name{};
        u64 version{}, a{}, b{}, lost{};
    };
    static std::array<Walked, 64> walked; // (the recorder's alone, derived: `lost` is the gate's)
    const bool kept = (a || b) && (!b || SizeOf(parts) == b - a) && pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self());
    if (!kept) {
        ++decided.closings_other;
        (void)CloseView(name, parts);
        return;
    }
    Walked& last = walked[(static_cast<u64>(name) * 0x9E3779B97F4A7C15ULL ^ a * 0xff51afd7ed558ccdULL) >> 58];
    const u64 lost = gate.lost.load(std::memory_order_seq_cst); // before the walk: a count that goes during it spoils what is remembered
    const bool same = last.name == name && last.version == version && last.a == a && last.b == b;
    if (same && last.lost == lost) {
#ifdef NX2_COH_DIAG
        if ((++decided.closings_kept & 255) == 1 && answers_on.load(std::memory_order_relaxed)) { // (a page without a count is one GATE_LOST never sees)
            Lent<std::pair<u64, u64>> ranges;
            RangesOf(name, parts, ranges);
            if (const auto without = Uncounted(ranges, lost)) {
                ++decided.closings_looked;
                decided.closings_wrong += *without;
            }
        }
#endif
        return;
    }
    ++(same ? decided.closings_lost : decided.closings_new);
    last = {};
    if (CloseView(name, parts)) last = {name, version, a, b, lost};
}
/// look(lo, hi, stretch) for a device range.
template <class F>
void LookAt(u64 begin, u64 end, F&& look) {
    Lent<Book::Piece> pieces;
    ForPlaces(begin, end, [&](u64 device, u64 place, u64 size) {
        The().Look(place, place + size, pieces, ~size_t{0});
        for (const Book::Piece& p : pieces) look(device + (p.lo - place), p);
    });
}
/// The views of a Take outside an operation may be forgotten again. Within one they stay busy until its own end.
void EndTake() noexcept {
    if (!OperationUnderWay()) The().EndOperation();
}
OpObtains obtains_door;
bool IsReport(const Book::Piece& p);
} // Anonymous namespace

void SetObtains(OpObtains door) noexcept {
    obtains_door = std::move(door);
}
bool ObtainReads(u64 handle, u64 begin, u64 end, bool capture) noexcept try {
    if (!OpOn()) return false;
    Name name;
    std::vector<Part> reach;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || e->what != What::Buffer) return false;
        if (!capture && The().Clean(e->name)) return true;
        name = e->name;
        reach = Within(*e, begin, end);
    }
    std::vector<Range> lacks;
    u64 nobodys = 0;
    const u64 missing = The().Lacking(name, reach, lacks, 1, &nobodys);
    if (missing == nobodys) return !missing && SizeOf(reach) == end - begin; // (what memory had is there: nothing else is missing, or nobody has it)
    // (a report whose value is still to come: nobody can bring it, and today's program reads the older word too)
    std::vector<Book::Piece> pieces;
    bool others = false;
    for (const Part& p : reach) {
        The().Look(p.lo, p.hi, pieces, ~size_t{0});
        for (const Book::Piece& q : pieces) others |= !q.what.hold.Has(name | p.edge) && !q.what.hold.Has(Lost) && !IsReport(q);
    }
    if (!others) ++decided.obtain_only_reports;
    else if (operating->UnderWay()) ++decided.obtain_in_operation; // (what an operation reads is said at its own door)
    else if (!obtains_door || !obtains_door(OpView{.handle = handle, .begin = begin, .end = end})) ++decided.obtain_without_images;
    return false; // Even a successful repair must stay in front of this capture.
} catch (...) {
    ++seen.sample_full;
    return false;
}

void CountStorageTarget(bool proven) noexcept {
    ++(proven ? decided.storage_targets_proven : decided.storage_targets_open);
}
void CountMasked(bool list) noexcept {
    ++(list ? decided.targets_masked_long : decided.targets_masked);
}
void CountProgram(ProgramEvent event, u64 begin, u64 size) noexcept try {
#ifdef NX2_COH_DIAG
    // The first few of each failure show the actual holders. No lookup or log on a clean hit.
    const char* reason = nullptr;
    switch (event) {
    case ProgramEvent::Header: if (++decided.program_header <= 8) reason = "header before read"; break;
    case ProgramEvent::Mesh: if (++decided.program_mesh <= 8) reason = "mesh header"; break;
    case ProgramEvent::Missing: if (++decided.program_missing <= 8) reason = "memory after read"; break;
    case ProgramEvent::Before: if (++decided.program_before <= 8) reason = "not current before"; break;
    case ProgramEvent::Size: if (++decided.program_size <= 8) reason = "size"; break;
    case ProgramEvent::Hash: if (++decided.program_hash <= 8) reason = "hash"; break;
    case ProgramEvent::After: if (++decided.program_after <= 8) reason = "not current after"; break;
    case ProgramEvent::Register: if (++decided.program_register <= 8) reason = "registration"; break;
    case ProgramEvent::Fetched: ++decided.program_fetched; return;
    case ProgramEvent::PrepMesh: ++decided.prep_mesh_refused; return;
    case ProgramEvent::PrepBusy: ++decided.prep_program_busy; return;
    case ProgramEvent::PrepLate: ++decided.prep_program_late; return;
    case ProgramEvent::PrepMade: ++decided.prep_program_made; return;
    case ProgramEvent::Dropped: ++decided.program_thrown_away; return;
    case ProgramEvent::Kept: ++decided.program_kept; return;
    case ProgramEvent::KeptOther: ++decided.program_kept_other; return;
    case ProgramEvent::KeptHeld: decided.program_kept_held_bytes = begin; return;
    case ProgramEvent::GoneByPage: ++decided.program_gone_by_page; return;
    case ProgramEvent::GoneByStore: ++decided.program_gone_by_store; return;
    case ProgramEvent::GoneByBook: ++decided.program_gone_by_book; return;
    }
    if (!reason || !Running()) return;
    std::string holders;
    u64 place = Nowhere;
    LookAt(begin, begin + size, [&](u64, const Book::Piece& p) {
        if (place != Nowhere || p.what.hold.Has(Memory)) return;
        place = p.lo;
        for (const Key key : p.what.hold) {
            constexpr std::array kinds{"memory", "image", "buffer", "shader", "report", "save", "lost", "gone"};
            holders += fmt::format(" {}:{:#x}", kinds[static_cast<size_t>(The().KindOf(Book::NameOf(key)))], key);
        }
    });
    LOG_INFO(HW_GPU, "coh_book program {} at {:#x}+{} first missing={:#x} holders:{}", reason, begin, size, place,
             holders.empty() ? " memory or unmapped" : holders);
#endif
} catch (...) {
    ++seen.sample_full;
}

void ShortClear(u64 gpu, u32 width, u32 height, u32 area_width, u32 area_height) noexcept {
#ifdef NX2_COH_DIAG
    if (decided.clear_short++ < 32) {
        LOG_INFO(HW_GPU, "coh_book clear picture {}: target {:#x} is {}x{}, the framebuffer's area only {}x{}: told by its rectangle", pictures.load(std::memory_order_relaxed), gpu, width, height, area_width, area_height);
    }
#endif
}
void NewTarget(Target event) noexcept {
    ++(event == Target::Put ? decided.target_put : decided.target_cleared);
}
void CountCapture(Capture event) noexcept {
    switch (event) {
    case Capture::Group: ++decided.group_would_ask; break;
    case Capture::Hoisted: ++decided.capture_hoisted; break;
    case Capture::Slot: ++decided.capture_slot; break;
    case Capture::Lacking: ++decided.capture_lacking; break;
    case Capture::Pending: ++decided.capture_pending; break;
    case Capture::Checked: ++decided.capture_checked; break;
    case Capture::Wrong: ++decided.capture_wrong; break;
    }
}

static OpOwe ticket_owe;
void SetGate(OpCount count, OpOwe owe) noexcept {
    std::scoped_lock lock{gate.mutex};
    gate_count = std::move(count);
    ticket_owe = std::move(owe);
}

#ifdef NX2_COH_DIAG
/// The question of a window, counted. One in 64 is asked by the stretches as well: what the walk would have cost, and whether the number is right.
struct Windows {
    std::atomic<u64> asked{}, by_number{}, refused{}, looked{}, steps{}, wrong{}, neighbours{}, elsewhere{};
} windows;
static void CountWindow(u64 lo, u64 hi, bool may) noexcept {
    const u64 n = windows.asked.fetch_add(1, std::memory_order_relaxed);
    const bool number = The().NothingLacks(lo, hi);
    windows.by_number += number;
    windows.refused += !may;
    windows.elsewhere += operating && !pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self()); // (MayWindow is the recorder's)
    if (n % 64 != 0 || !answers_on.load(std::memory_order_relaxed)) return;
    u64 steps = 0;
    const bool walk = The().WindowByWalk(lo, hi, steps);
    ++windows.looked;
    windows.steps += steps;
    windows.neighbours += walk && !number; // (only bytes outside of the range lack, or a bit gives them)
    if (number && !walk && The().NothingLacks(lo, hi) && windows.wrong++ < 8) LOG_INFO(HW_GPU, "coh_book windows WRONG picture {}: {:#x}+{:#x}", pictures.load(), lo, hi - lo);
}
static std::atomic<u64> routes{}, routes_same{};
void CountRoute(bool same) noexcept {
    ++routes;
    routes_same += same;
}
/// Every 600 pictures, of these alone: what answered the question of a window. `routes`: storage slots that reached their window by the same way as last time.
static void ReportWays() {
    static std::array<u64, 6> before{};
    const auto ways = The().WindowWays();
    const std::array<u64, 6> all{ways[0], ways[1], ways[2], ways[3], routes.load(), routes_same.load()};
    std::array<double, 6> now;
    for (size_t i = 0; i < all.size(); ++i) now[i] = static_cast<double>(all[i] - std::exchange(before[i], all[i]));
    const double asked = now[0] + now[1] + now[2] + now[3], one = 100.0 / (std::max)(asked, 1.0);
    LOG_INFO(HW_GPU, "coh_book ways picture={}: questions a picture={:.1f}; by the number={:.1f} % by Bare={:.1f} % by the walk={:.1f} % (yes {:.1f} % no {:.1f} %); storage routes a picture={:.1f} the same as last time={:.1f} %",
             pictures.load(), asked / 600.0, now[0] * one, now[1] * one, (now[2] + now[3]) * one, now[2] * one, now[3] * one, now[4] / 600.0, 100.0 * now[5] / (std::max)(now[4], 1.0));
}
static void ReportWindows() {
    const u64 blocks = The().LackingWrong(), looked = (std::max<u64>)(windows.looked.load(), 1);
    const Counts c = The().Read();
    LOG_INFO(HW_GPU, "coh_book windows {}: asked={} by the number={} refused={}; asked both ways={} stretches a walk={:.1f} wrong={} above 0 for others={}; number up={} down={} in blocks={}, blocks with a wrong sum={}; asked by another thread={} lost by another thread={}",
             windows.wrong.load() || blocks || windows.elsewhere.load() || c.lacks_elsewhere ? "WRONG" : windows.by_number.load() && windows.refused.load() && c.lacks_more && c.lacks_less && windows.looked.load() ? "RIGHT" : "NOT_EXERCISED",
             windows.asked.load(), windows.by_number.load(), windows.refused.load(), windows.looked.load(), static_cast<double>(windows.steps.load()) / static_cast<double>(looked),
             windows.wrong.load(), windows.neighbours.load(), c.lacks_more, c.lacks_less, c.lacks_blocks, blocks, windows.elsewhere.load(), c.lacks_elsewhere);
}
#endif
bool MayWindow(u64 host, u64 size, bool* copy) noexcept {
    if (!Running() || !backing || !size) return false;
    const u64 place = host - reinterpret_cast<u64>(backing);
    if (place >= backing_size || size > backing_size - place) return false;
    const bool may = The().MayWindow(place, place + size, copy);
#ifdef NX2_COH_DIAG
    CountWindow(place, place + size, may);
#endif
    return may;
}

bool MemoryHas(u64 begin, u64 end) noexcept {
    bool has = true, by_word = true;
    ForPlaces(begin, end, [&](u64, u64 place, u64 size) {
        bool word = true;
        has = has && The().MemoryHas(place, place + size, word);
        by_word &= word;
    });
    decided.memory_asked.fetch_add(1, std::memory_order_relaxed);
    if (by_word) decided.memory_by_word.fetch_add(1, std::memory_order_relaxed);
    return has;
}
bool MemoryListed(u64 begin, u64 end, u64* who) noexcept {
    bool has = true;
    ForPlaces(begin, end, [&](u64, u64 place, u64 size) {
        bool word = true;
        has = has && The().MemoryHas(place, place + size, word);
    });
    if (!has && who) {
        LookAt(begin, end, [&](u64, const Book::Piece& p) {
            if (!p.what.hold.Has(Memory) && p.what.hold.count && !*who) *who = *p.what.hold.begin();
        });
    }
    return has;
}
bool BuffersOwe(u64 begin, u64 size) noexcept {
    bool owe = false;
    ForPlaces(begin, begin + size, [&](u64, u64 place, u64 bytes) { owe = owe || The().OwedByCopy(place, place + bytes); });
    return owe;
}
bool SavesOwe(u64 begin, u64 size) noexcept {
    bool owe = false;
    ForPlaces(begin, begin + size, [&](u64, u64 place, u64 bytes) { owe = owe || The().OwedByCopy(place, place + bytes, true); });
    return owe;
}
bool LackedBy(What what, u64 begin, u64 end) noexcept {
    bool found = false, by_word = true;
    ForPlaces(begin, end, [&](u64, u64 place, u64 size) {
        bool word = true;
        found = found || The().LackedBy(what == What::Image ? Kind::Image : Kind::Buffer, place, place + size, word);
        by_word &= word;
    });
    decided.lacked_asked.fetch_add(1, std::memory_order_relaxed);
    if (by_word) decided.lacked_by_word.fetch_add(1, std::memory_order_relaxed);
    return found;
}
bool HasWhatMemoryLacks(u64 handle, u64 begin, u64 end) noexcept {
    std::vector<Part> parts;
    Name name;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return false;
        name = e->name;
        parts = begin == end ? Places(e->shows) : Within(*e, begin, end);
    }
    std::vector<Book::Piece> pieces;
    for (const Part& part : parts) {
        The().Look(part.lo, part.hi, pieces, ~size_t{0});
        for (const Book::Piece& p : pieces) if (p.what.hold.Has(name | part.edge) && !p.what.hold.Has(Memory)) return true;
    }
    return false;
}
static bool PartlyNowhere(u64 handle) {
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e || std::ranges::any_of(e->shows, [](const Shows& s) { return s.place == Nowhere; })) return true;
    // (the list as it was told, not its texels: a hole, or no list at all)
    return std::accumulate(e->list.begin(), e->list.end(), u64{0}, [](u64 sum, const Piece& p) { return sum + p.size; }) < e->end - e->begin;
}
bool NoLoadBrings(u64 handle, bool drawn) noexcept {
    return (drawn && PartlyNowhere(handle)) || HasWhatMemoryLacks(handle);
}
#ifdef NX2_COH_DIAG
void CompareDrawn(bool drawn, bool brings_none) noexcept {
    ++decided.drawn_asked;
    decided.drawn_memory_has += drawn && !brings_none;
    decided.drawn_not_marked += !drawn && brings_none;
}
void WrittenBack(u64 handle) noexcept {
    ++decided.image_written_back;
    decided.image_written_back_nowhere += PartlyNowhere(handle);
}
#endif
void OnlyInBuffer(u64 handle, u64 begin, u64 end, const std::function<void(u64 device, u64 size)>& each, bool fence) noexcept {
    boost::container::small_vector<Part, 8> parts;
    boost::container::small_vector<u64, 8> devices; ///< Of each part, its first byte
    Name name;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return;
        name = e->name;
        for (auto s = FirstOver(e->shows, e->longest, begin); s != e->shows.end() && s->device < end; ++s) {
            const u64 lo = (std::max)(begin, s->device), hi = (std::min)(end, s->device + s->size);
            if (s->place == Nowhere || lo >= hi) continue;
            parts.push_back({s->place + (lo - s->device), s->place + (hi - s->device), s->edge});
            devices.push_back(lo);
        }
    }
    boost::container::small_vector<std::pair<u64, u64>, 16> found; // (told behind the lock)
    u64 from = 0, to = 0;
    const auto add = [&](u64 lo, u64 hi) {
        if (lo != to) {
            if (from < to) found.emplace_back(from, to);
            from = lo;
        }
        to = hi;
    };
    The().OnlyIn(name, {parts.data(), parts.size()}, fence, [&](size_t i, u64 lo, u64 hi) { add(devices[i] + (lo - parts[i].lo), devices[i] + (hi - parts[i].lo)); });
    if (from < to) found.emplace_back(from, to);
    for (const auto& [lo, hi] : found) each(lo, hi - lo);
}

// ---- T, for what memory has. The caller loads these bytes right after this, by the way it always did.
bool BufferMarked(u64 handle, u64 begin, u64 end) noexcept {
    if (const auto* const map = MapOf(handle)) {
        if (map->view.Clean() || map->view.Kept(begin, end) || KeptStill(*map, begin, end)) return true;
        boost::container::small_vector<Part, 2> parts;
        Within(*map, begin, end, parts);
        return The().KeepMarked(map->name, map->version, begin, end, {parts.data(), parts.size()}, &operating->mark_loss);
    }
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e || e->what != What::Buffer) return false;
    if (The().Clean(e->name) || The().Borrow(e->name).Kept(begin, end)) return true;
    // (what is found marked is kept: the door of the operation asks only for that, and a store anywhere in the copy has ended it)
    Lent<Part> reach;
    Within(*e, begin, end, reach);
    return The().KeepMarked(e->name, e->version, begin, end, reach, operating ? &operating->mark_loss : nullptr);
}
void BindingMarkedBefore() noexcept {
    ++decided.binds_by_mark;
    ++decided.binds_early;
}
bool BindingMarked(const View& view, u64 handle, u64 begin, u64 end, u64 stamp) noexcept {
    const bool marked = bound_proofs.Marked(stamp, view, begin, end) || BufferMarked(handle, begin, end); // (then UseBound asks again: by now the range is kept)
    decided.binds_by_mark += marked;
    decided.binds_early += marked;
    return marked;
}
void ReadAgreed(u64 handle, u64 begin, std::span<u8> to, std::vector<std::pair<u32, u32>>& agreed) noexcept {
    agreed.clear();
    Name name;
    std::vector<Part> parts;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || e->what != What::Buffer) return;
        name = e->name;
        parts = Within(*e, begin, begin + to.size());
    }
    std::vector<Book::Piece> pieces;
    u64 both = 0;
    ForPlaces(begin, begin + to.size(), [&](u64 device, u64 place, u64 size) {
        for (u64 at = 0, bytes; at < size; at += bytes) {
            const u64 here = place + at, first = device + at - begin;
            bytes = (std::min)(size - at, PageSize - here % PageSize);
            std::mutex* const stripe = stripe_of ? stripe_of(backing + here) : nullptr;
            if (!stripe) continue;
            const std::scoped_lock hold{*stripe};
            std::memcpy(to.data() + first, backing + here, bytes);
            for (const Part& part : parts) {
                const u64 lo = (std::max)(part.lo, here), hi = (std::min)(part.hi, here + bytes);
                if (lo >= hi) continue;
                The().Look(lo, hi, pieces, ~size_t{0});
                for (const Book::Piece& p : pieces) {
                    if (!p.what.hold.Has(Memory) || !p.what.hold.Has(name | part.edge)) continue;
                    const u32 a = static_cast<u32>(first + (p.lo - here)), b = static_cast<u32>(first + (p.hi - here));
                    if (!agreed.empty() && agreed.back().second == a) agreed.back().second = b;
                    else agreed.emplace_back(a, b);
                    both += b - a;
                }
            }
        }
    });
    decided.words_read_bytes += to.size(), decided.words_agreed_bytes += both;
}
bool SnapshotFromMemory(u64 handle, u64 begin, u64 end) noexcept {
    if (BufferMarked(handle, begin, end)) return false; // (the copy has all of it)
    if (const auto* const map = MapOf(handle)) {
        if (map->view.Clean()) return false;
        boost::container::small_vector<Part, 2> parts;
        Within(*map, begin, end, parts);
        return SizeOf({parts.data(), parts.size()}) == end - begin && The().StandsIn(map->name, {parts.data(), parts.size()});
    }
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e || e->what != What::Buffer || The().Clean(e->name)) return false;
    const auto reach = Within(*e, begin, end);
    return SizeOf(reach) == end - begin && The().StandsIn(e->name, reach);
}
void ProveSnapshot(u64 handle, u64 begin, u64 end, SnapshotProof& proof) noexcept {
    proof.name = 0;
    if (const auto* const map = MapOf(handle)) {
        boost::container::small_vector<Part, 2> parts;
        Within(*map, begin, end, parts);
        if (SizeOf({parts.data(), parts.size()}) == end - begin) The().Prove(map->name, map->version, {parts.data(), parts.size()}, proof);
        return;
    }
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e || e->what != What::Buffer) return;
    const auto reach = Within(*e, begin, end);
    if (SizeOf(reach) == end - begin) The().Prove(e->name, e->version, reach, proof);
}
bool SnapshotStands(const SnapshotProof& proof, u64 handle) noexcept {
    if (proof.name == 0) return false;
    if (const auto* const map = MapOf(handle)) return The().Stands(proof, map->name, map->version);
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    return e && The().Stands(proof, e->name, e->version);
}
bool SnapshotConflict(u64 handle, u64 begin, u64 end, u64 other, u64 lo, u64 hi) noexcept {
    std::scoped_lock lock{names_mutex};
    const Entry* const read = Find(handle);
    const Entry* const write = Find(other);
    if (!read || !write) return true;
    const auto a = Within(*read, begin, end), b = Within(*write, lo, hi);
    if (SizeOf(a) != end - begin || SizeOf(b) != hi - lo) return true;
    for (const Part& x : a) for (const Part& y : b) if (x.lo < y.hi && y.lo < x.hi) return true;
    return false;
}
void GeometryWay(bool has, bool window) noexcept {
    ++(has ? decided.geometry_copies : window ? decided.geometry_windows : decided.geometry_loads);
}
void GeometryBound() noexcept {
    ++decided.geometry_bound;
}
void CountStoreWay(StoreShort::Way way) noexcept {
    using enum StoreShort::Way;
    switch (way) {
    case Late: ++decided.store_told_late; [[fallthrough]];
    case Short: ++decided.store_short; break;
    case Pages: ++decided.store_full_pages; break;
    case Sparse: ++decided.store_full_sparse; break;
    case Memory: ++decided.store_full_memory; break;
    case Switch: ++decided.store_full_switch; break;
    case Query: ++decided.store_full_query; break;
    case Report: ++decided.store_full_report; break;
    case Program: ++decided.store_full_program; break;
    case Trap: ++decided.store_full_trap; break;
    default: ++decided.store_full_buffer;
    }
}
void CountStoreRow(size_t asked, size_t done, bool misplaced) noexcept {
    ++decided.store_rows;
    decided.store_rows_cut += done < asked;
    decided.store_rows_misplaced += misplaced;
    if (done > decided.store_rows_longest) decided.store_rows_longest = done;
}
void CountForeignStamp(bool on_row) noexcept {
    ++decided.stamps_foreign;
    decided.store_rows_foreign += on_row;
}
#ifdef NX2_COH_DIAG
void CountSnapshot(const SnapshotProof& proof, bool stands, bool same, u64 size) noexcept {
    ++(stands ? decided.snapshot_stood : decided.snapshot_fell);
    if (stands) for (const auto& [first, last] : proof.lacked) decided.snapshot_compared_bytes += last - first;
    if (!same) decided.snapshot_compared_bytes += size;
}
#endif
void BufferSnapshot() noexcept {
    ++decided.binding_snapshots;
}
void BufferUpload(bool binding, u64 before, u64 after) noexcept {
    ++(binding ? decided.binding_uploads : decided.carrier_uploads);
    if (!before) return;
    ++(binding ? decided.binding_in_pass : decided.carrier_in_pass);
    if (before != after) ++(binding ? decided.binding_pass_ended : decided.carrier_pass_ended);
}
void TakeMemory(u64 handle, u64 begin, u64 end, const std::function<void(u64 device, u64 size)>& load,
                const std::function<bool(u64 device, u64 size)>& unused) noexcept {
    Name name;
    u64 version;
    Lent<Part> reach, pages, whole; ///< whole: the pages the reach touches, as far as they are the copy's
    Lent<std::pair<u64, u64>> ranges;
    // BufferMarked's question; the parts it asks for are those of the walk. (`copy`: the handle is a buffer copy's; to anything else the answer is no)
    const auto marked = [&](const auto& rows, const View& view, bool copy) {
        if (view.Clean() || (copy && view.Kept(begin, end))) return true;
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(rows)>, Operating::Mapping>) {
            if (copy && KeptStill(rows, begin, end)) return true;
        }
        name = rows.name;
        version = rows.version;
        Within(rows, begin, end, reach);
        return copy && The().KeepMarked(name, version, begin, end, reach, operating ? &operating->mark_loss : nullptr);
    };
    const u64 from = begin & ~(PageSize - 1), to = (end + PageSize - 1) & ~(PageSize - 1);
    const auto* const map = MapOf(handle);
    if (map) {
        if (marked(*map, map->view, true)) return void(++decided.binds_by_mark);
    } else {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return;
        if (marked(*e, The().Borrow(e->name), e->what == What::Buffer)) return void(++decided.binds_by_mark);
        Within(*e, from, to, whole);
    }
    // Only pages that do not say by themselves that the copy has all of them are looked at; and those that turn out so say it from then on.
    // (a mark set since the question above is seen by the walk)
    Lent<Part> rest;
    if (const bool noted = The().Owed(name, reach, rest); rest.empty()) {
        if (!noted) return void(++decided.binds_by_mark);
#ifdef NX2_COH_DIAG
        if (Checks() && ++decided.binds_by_note % 64 == 1) { // the note against the bytes
            ++decided.notes_looked;
            u64 wrong = 0;
            for (u32 i = 0; i < 4 && (wrong = The().OwedAllTheSame(name, reach)) != 0; ++i) std::this_thread::yield(); // (a store may be on its way)
            if (wrong != 0 && decided.notes_wrong++ < 8) LOG_INFO(HW_GPU, "coh_book NOTE_WRONG picture {}: {:#x} [{:#x},{:#x}): memory has bytes for {} pages that are noted as owed nothing", pictures.load(std::memory_order_relaxed), name, begin, end, wrong);
        }
#endif
        return;
    }
    if (map) Within(*map, from, to, whole);
    const auto mark = [&] {
        The().MarkPages(name, whole);
        // (a page beside which the game stores is never marked: then the bytes of the reach are the proof, as at the door. Else each bind walks here again)
        if (const auto* const map = MapOf(handle)) (void)KeptStill(*map, begin, end); // (a store since: KeepMarked would begin anew)
        (void)The().KeepMarked(name, version, begin, end, reach, operating ? &operating->mark_loss : nullptr, true);
    };
    ++decided.binds_looked;
    // Over at the first byte it lacks. As in Lacking, a name that ended or a clean one needs no Take; the mark still looks for itself.
    if (const View view = The().Borrow(name); !view.Live() || view.Clean() || The().HoldsAll(name, rest)) return mark();
    CloseView(name, rest);
    Lent<Move> plan;
    (void)The().Take(name, rest, plan, true);
    if (unused && !plan.empty() && ((begin | end) & (PageSize - 1))) {
        {
            std::scoped_lock lock{names_mutex};
            if (const Entry* const e = Find(handle); e && e->name == name)
                Within(*e, begin & ~(PageSize - 1), (end + PageSize - 1) & ~(PageSize - 1), pages);
        }
        // Only the two edges of the requested range can have neighbours not already asked for.
        Lent<Move> ends, more;
        ends.push_back(plan.front());
        if (plan.size() > 1) ends.push_back(plan.back());
        Operation::WidenMemory(The(), name, pages, 12, ends, [&](const Part& p) {
            OpSide side{};
            u64 stop = p.hi;
            {
                std::scoped_lock lock{names_mutex};
                if (!SideOf(name | p.edge, p.lo, stop, side) || stop != p.hi) return false;
            }
            return PageClosed(side.device / PageSize, p.lo) && unused(side.device, p.hi - p.lo);
        }, [&](const Part& p) {
            (void)The().Take(name, {&p, 1}, more, true);
            for (const Move& m : more) {
                decided.binding_wider_bytes += m.hi - m.lo;
                if (m.to == plan.front().to && m.hi == plan.front().lo) plan.front().lo = m.lo;
                else if (m.to == plan.back().to && m.lo == plan.back().hi) plan.back().hi = m.hi;
                else plan.push_back(m);
            }
        });
    }
    {
        std::scoped_lock lock{names_mutex};
        for (const Move& m : plan) {
            for (u64 lo = m.lo; lo < m.hi;) {
                u64 stop = m.hi;
                OpSide side{};
                if (!SideOf(m.to, lo, stop, side)) break;
                ranges.emplace_back(side.device, side.device + (stop - lo));
                lo = stop;
            }
        }
    }
    EndTake();
    // (a store between the Take and its widening can name bytes twice. All of it is memory's: brought once)
    std::ranges::sort(ranges);
    size_t kept = 0;
    for (const auto& r : ranges) {
        if (kept != 0 && r.first < ranges[kept - 1].second) ranges[kept - 1].second = (std::max)(ranges[kept - 1].second, r.second);
        else ranges[kept++] = r;
    }
    ranges.resize(kept);
    for (const auto& [lo, hi] : ranges) {
        ++decided.buffer_loads;
        decided.buffer_load_bytes += hi - lo;
        load(lo, hi - lo);
    }
    StrikeWhereOpen(ranges);
    mark();
}

void ImageAsked() noexcept {
    ++decided.image_asked;
    decided.image_again += asks_again;
}
#ifdef NX2_COH_DIAG
void UsedNoLoad(u64 handle, const View& view) noexcept {
    if (++decided.answers_used % 64 != 1 || !Checks()) return;
    Name name;
    u64 begin, end;
    std::vector<Part> all;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || !view.At(e->name, e->version)) return;
        name = e->name;
        begin = e->begin;
        end = e->end;
        all = Places(e->shows);
    }
    ++decided.answers_looked;
    // A store may be between its bit and its raise. Retry without holding the mapping lock.
    for (u32 i = 0; i < 4; ++i) {
        if (!The().Loading(name, all).memory || !view.NoLoad()) return;
    }
    if (decided.answers_wrong++ < 8)
        LOG_INFO(HW_GPU, "coh_book ANSWER_WRONG picture {}: {:#x} [{:#x},{:#x}) lacks bytes that memory has", pictures.load(std::memory_order_relaxed), name, begin, end);
}
static void ReportWalked() {
    LOG_INFO(HW_GPU, "coh_book kept answers of layers {}: walks={}; no load may come yet={}, looked at={} wrong={}", decided.later_wrong ? "WRONG" : decided.layers_walked || decided.later_used ? "RIGHT" : "NOT_EXERCISED",
             decided.layers_walked.load(), decided.later_used.load(), decided.later_looked.load(), decided.later_wrong.load());
    LOG_INFO(HW_GPU, "coh_book kept answers {}: used={} fallen by a store or another change={} by a landing={} by a new place={}; walked={} of these kept={}; looked at={} wrong={}",
             decided.answers_wrong ? "WRONG" : decided.answers_looked ? "RIGHT" : "NOT_EXERCISED", decided.answers_used.load(), decided.answers_fell.load(), decided.answers_landed.load(), decided.answers_moved.load(),
             decided.image_walked.load(), decided.answers_kept.load(), decided.answers_looked.load(), decided.answers_wrong.load());
}
#endif
Loads LoadsImage(u64 handle, bool movable) noexcept {
    ImageAsked();
    Name name;
    u64 version;
    std::vector<Part> all;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || std::ranges::none_of(e->shows, [](const Shows& s) { return s.place != Nowhere; })) return ++decided.image_unknown, Loads::Unnamed;
        name = e->name;
        if (The().Clean(name)) return Loads::Nothing; // (nearly always: before the list of its rows is made)
        version = e->version; // (in the same hold as the list of its rows)
        all = Places(e->shows);
    }
    ++decided.image_walked;
    const Book::Load load = The().KeepLoad(name, version, all);
#ifdef NX2_COH_DIAG
    decided.answers_kept += load.kept;
    decided.answers_moved += load.fall == Book::Load::Fall::Moved;
    decided.answers_landed += load.fall == Book::Load::Fall::Landing;
    decided.answers_fell += load.fall == Book::Load::Fall::Changed;
#endif
    if (!load.lacks) { // (stale all the same: nobody but a Take of all of it or a sure write says that it is whole)
        ++decided.image_lacks_nothing;
        decided.image_clean_again += The().LacksNothing(name);
    }
    if (!load.memory) return Loads::Nothing;
    if (load.own) { // (a load of all of it would take what only it has. MOVE brings the rest at the door)
        ++(movable ? decided.image_later : decided.image_partial_refused);
        The().KeepLater(name, version);
        return Loads::Nothing;
    }
    CloseView(name, all);
    std::vector<Move> plan;
    (void)The().Take(name, all, plan, true);
    EndTake();
    ++decided.image_whole;
    TraceImage(ImageEvent::Loads, name, 0, all);
    decided.image_again_whole += asks_again;
    std::vector<std::pair<u64, u64>> ranges;
    {
        std::scoped_lock lock{names_mutex};
        if (const Entry* const e = Find(handle)) DevicesFor(*e, all, ranges);
    }
    StrikeWhereOpen(ranges);
    return Loads::Whole;
}

namespace {
struct Layer {
    bool own{}, lacks{}, news{}; ///< news: it lacks something that is not due already
    std::vector<Part> parts;
};
std::map<u64, Layer> LayersOf(Name name, const std::vector<Shows>& shows, u64 stride, const std::function<bool(u64 lo, u64 hi)>& due) {
    std::map<u64, Layer> layers;
    std::vector<Book::Piece> pieces;
    for (const Shows& s : shows) {
        if (s.place == Nowhere) continue;
        for (u64 at = 0; at < s.size;) {
            const u64 layer = (s.offset + at) / stride, stop = (std::min)(s.size, (layer + 1) * stride - s.offset);
            Layer& l = layers[layer];
            l.parts.push_back({s.place + at, s.place + stop, s.edge});
            The().Look(s.place + at, s.place + stop, pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) {
                const bool has = p.what.hold.Has(name | s.edge), memory = p.what.hold.Has(Memory);
                l.own |= has && !memory;
                l.lacks |= !has && memory;
                const u64 offset = s.offset + (p.lo - s.place);
                l.news |= !has && memory && !(due && due(offset, offset + (p.hi - p.lo)));
            }
            at = stop;
        }
    }
    return layers;
}
} // Anonymous namespace
#ifdef NX2_COH_DIAG
void UsedLater(u64 handle, u64 stride, const View& view) noexcept try {
    if (++decided.later_used % 64 != 1 || !Checks()) return;
    Name name;
    std::vector<Shows> shows;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || !view.At(e->name, e->version)) return;
        name = e->name;
        shows = e->shows;
    }
    ++decided.later_looked;
    for (u32 i = 0; i < 4; ++i) { // (as UsedNoLoad)
        const auto layers = LayersOf(name, shows, stride, {});
        if (std::ranges::none_of(layers, [](const auto& l) { return l.second.lacks && !l.second.own; }) || !view.LoadLater()) return;
    }
    if (decided.later_wrong++ < 8) LOG_INFO(HW_GPU, "coh_book LATER_WRONG picture {}: {:#x} has a layer that only lacks memory's bytes", pictures.load(std::memory_order_relaxed), name);
} catch (...) {
}
#endif
bool LoadsLayers(u64 handle, u64 stride, bool movable, const std::function<void(u64 lo, u64 hi)>& mark, const std::function<bool(u64 lo, u64 hi)>& due) noexcept {
    Name name;
    u64 version;
    std::vector<Shows> shows;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || The().Clean(e->name)) return false;
        name = e->name;
        version = e->version; // (in the same hold as its list)
        shows = e->shows;
    }
    // The answer is kept (as LoadsImage does): every draw that uses the image asks, and the walk is as long as the image.
    ++decided.layers_walked;
    const Book::Load load = The().KeepLoad(name, version, Places(shows));
    if (!load.lacks) decided.image_clean_again += The().LacksNothing(name);
    if (!load.memory) return false;
    const std::map<u64, Layer> layers = LayersOf(name, shows, stride, due);
    bool any = false, later = false;
    std::vector<Move> plan;
    for (const auto& [layer, l] : layers) {
        if (!l.lacks) continue;
        if (l.own) { // (as LoadsImage)
            ++(movable ? decided.image_later : decided.image_partial_refused);
            later = true;
            continue;
        }
        CloseView(name, l.parts);
        (void)The().Take(name, l.parts, plan, true);
        ++decided.image_layers;
        if (l.news) mark(layer * stride, (layer + 1) * stride);
        any = true;
    }
    EndTake();
    if (later) The().KeepLater(name, version);
    else if (any) decided.image_clean_again += The().LacksNothing(name);
    return any;
}

void WroteHeldLayers(u64 layers) noexcept {
    decided.image_held_layers_written += layers;
}
void LoadPutOff(u64 handle, std::span<const std::pair<u64, u64>> due) noexcept try {
    if (due.empty()) return void(++decided.image_put_off_shared);
    Name name;
    std::vector<Part> parts, without;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return;
        name = e->name;
        for (const auto& [lo, hi] : due) OfOffsets(*e, lo, hi, parts);
    }
    // Only where memory has them as well: what the image alone has was drawn there, and is no load.
    std::vector<Book::Piece> pieces;
    for (const Part& part : parts) {
        The().Look(part.lo, part.hi, pieces, ~size_t{0});
        for (const Book::Piece& p : pieces) {
            if (!p.what.hold.Has(Memory) || !p.what.hold.Has(name | part.edge)) continue;
            without.push_back({p.lo, p.hi, part.edge});
            decided.image_put_off_bytes += p.hi - p.lo;
        }
    }
    if (without.empty()) return;
    ++decided.image_put_off;
    The().Overwritten(name, without);
} catch (...) {
    ++seen.sample_full;
}

// ---- L
void SaveUnlanded(const void* ticket, Unlanded why) noexcept {
    std::scoped_lock lock{names_mutex};
    const auto it = tickets.find(ticket);
    if (it != tickets.end() && it->second.why < why) it->second.why = why;
}
bool PlantUnmapped(const void* ticket) noexcept {
    if (!save_due_plant) return false;
    {
        std::scoped_lock lock{save_end.mutex};
        if (save_end.saves[static_cast<size_t>(Unlanded::Planted)] || (save_end.planted && save_end.planted != ticket)) return false; // (caught: once is enough)
        save_end.tried += !std::exchange(save_end.planted, ticket);
    }
    SaveUnlanded(ticket, Unlanded::Planted);
    return true;
}
u64 LandTicket(const void* ticket, u64 begin, u64 end, const u8* data, bool keep_x8) noexcept try {
    struct Brings {
        Name save{};
        std::vector<SavePart> parts; ///< Places, and where their bytes stand in `data`
    };
    std::vector<Brings> from;
    SaveLengths::Evidence lengths;
    bool image;
    {
        std::scoped_lock lock{names_mutex};
        const auto it = tickets.find(ticket);
        if (it == tickets.end()) return 0;
        const Ticket& t = it->second;
        image = t.image;
        lengths = t.lengths;
        if (t.why == Unlanded::NeverAsked) it->second.why = Unlanded::LeftOut; // (what is due at the end was not brought by any call)
#ifdef NX2_COH_DIAG
        // Holes are those in the address route at recording, not in today's GPU mapping.
        if (image && t.why < Unlanded::NoMapping) {
            auto run = std::ranges::partition_point(t.route, [begin](const Shows& s) { return s.device + s.size <= begin; });
            u64 at = begin;
            for (; at < end && run != t.route.end() && run->device <= at; ++run) at = run->device + run->size;
            if (at < end) it->second.why = Unlanded::NoMapping;
        }
#endif
        for (size_t i = 0; i < t.saves.size(); ++i) {
            const u64 lo = (std::max)(begin, t.at[i].lo), hi = (std::min)(end, t.at[i].hi);
            if (lo >= hi || !t.saves[i].second) continue;
            Brings& b = from.emplace_back(t.saves[i].second);
            auto run = std::ranges::partition_point(t.route, [lo](const Shows& s) { return s.device + s.size <= lo; });
            for (; run != t.route.end() && run->device < hi; ++run) {
                const u64 device = (std::max)(lo, run->device);
                const u64 place = run->place + (device - run->device);
                const u64 stop = place + ((std::min)(hi, run->device + run->size) - device);
                std::vector<Part> parts;
                if (t.image) Cut(t.shown[i], place, stop, parts);
                else parts.push_back({place, stop});
                for (const Part& p : parts) {
                    for (u64 at = p.lo; at < p.hi;) {
                        const u64 next = (std::min)(p.hi, (at / PageSize + 1) * PageSize);
                        if (t.debts.Has(at / PageSize)) {
                            const u64 offset = device + (at - place) - begin;
                            if (!b.parts.empty() && b.parts.back().first.hi == at &&
                                b.parts.back().second + (at - b.parts.back().first.lo) == offset) b.parts.back().first.hi = next;
                            else b.parts.push_back({{at, next}, offset});
                        }
                        at = next;
                    }
                }
            }
        }
    }
    std::vector<Range> awaited;
    u64 whole = 0, came = 0;
    for (const Brings& b : from) {
        ForSaveRuns(b.parts, image, lengths, [&](Range r, u64 at, u64 exact_from) {
            whole += r.hi - r.lo;
            (void)BookLanding::LandBook(r.lo, r.hi, data + at, [&](u64 lo, u64 hi, const BookLanding::BookLand& land) {
                The().Landing(b.save, lo, hi, awaited);
                for (const Range& d : awaited) {
                    came += d.hi - d.lo;
                    land(d.lo, d.hi, exact_from);
                    if (SaveReads::on) SaveReads::Wrote(d.lo, begin + at + (d.lo - r.lo), d.hi - d.lo);
                }
                The().Landed(b.save, lo, hi);
                Trace(Event::Land, b.save, lo, hi);
            }, keep_x8);
        });
    }
    decided.landed += came != 0;
    decided.landed_bytes += came;
    decided.land_overtaken_bytes += whole - came;
    return end - begin;
} catch (...) {
    SaveUnlanded(ticket, Unlanded::Exception);
    ++seen.sample_full;
    return 0;
}

// ---- D, the mirror: it writes only what memory had at the source, and only where the copy's target still has it
bool CaptureMirror(u64 buffer, u64 begin, u64 end,
                   const std::function<bool(u64 device, u64 size)>& read,
                   std::vector<std::pair<u64, u64>>& mirrored) noexcept {
    bool ok = true;
    std::vector<Book::Piece> after;
    LookAt(begin, end, [&](u64 device, const Book::Piece& p) {
        if (!ok || !p.what.hold.Has(Memory)) return;
        const u64 size = p.hi - p.lo;
        if (!read(device, size)) {
            ok = false;
            return;
        }
        // A guest store during the wait or read leaves Memory current but
        // strikes the chip's source view. Never mirror its newer CPU bytes.
        Name name;
        std::vector<Part> parts;
        {
            std::scoped_lock lock{names_mutex};
            const Entry* const e = Find(buffer);
            if (!e || e->what != What::Buffer) return;
            name = e->name;
            parts = Within(*e, device, device + size);
        }
        if (SizeOf(parts) != size) return;
        for (const Part& part : parts) {
            // A guest store writes then tells under this stripe. Never wait for
            // it with a cache lock held: a busy page goes to the save list.
            for (u64 at = part.lo; at < part.hi;) {
                const u64 stop = (std::min)(part.hi, (at / PageSize + 1) * PageSize);
                const u64 lo = std::exchange(at, stop);
                {
                    const Stripes stripe{lo, stop - lo};
                    if (!stripe) continue;
                    The().Look(lo, stop, after, ~size_t{0});
                }
                for (const Book::Piece& piece : after) {
                    const auto& state = piece.what;
                    if (!state.hold.Has(Memory) || !state.hold.Has(name | part.edge)) continue;
                    const u64 offset = device - begin + (piece.lo - part.lo);
                    mirrored.emplace_back(offset, offset + (piece.hi - piece.lo));
                }
            }
            device += part.hi - part.lo;
        }
    });
    return ok;
}
bool BufferHolds(u64 handle, u64 begin, u64 end) noexcept {
    Name name;
    std::vector<Part> parts;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e || e->what != What::Buffer) return false;
        name = e->name;
        parts = Within(*e, begin, end);
    }
    return SizeOf(parts) == end - begin && The().HoldsAll(name, parts);
}
#ifdef NX2_COH_DIAG
bool PlantsDma(bool tell) noexcept {
    return Planted(tell ? Fault::DmaTell : Fault::DmaLease);
}
bool OnlyMemoryHas(u64 begin, u64 end) noexcept {
    bool only = true;
    LookAt(begin, end, [&](u64, const Book::Piece& p) { only = only && p.what.hold.count == 1 && p.what.hold.Has(Memory) && p.what.due.size() == 0; });
    return only;
}
#endif
void CopyOwes(u64 begin, u64 end) noexcept {
    ForPlaces(begin, end, [](u64 device, u64 place, u64 size) { SaveReads::Wrote(place, device, size); });
}
void MirrorLands(u64 buffer, u64 begin, u64 end, const u8* data) noexcept try {
    Name name;
    std::vector<Shows> shows;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(buffer);
        if (!e) return void(decided.mirror_left_bytes += end - begin);
        name = e->name;
        shows = e->shows;
    }
    std::vector<Book::Piece> pieces;
    for (const Shows& s : shows) {
        const u64 lo = (std::max)(begin, s.device), hi = (std::min)(end, s.device + s.size);
        if (s.place == Nowhere || lo >= hi) continue;
        const Key key = name | s.edge;
        (void)BookLanding::LandBook(s.place + (lo - s.device), s.place + (hi - s.device), data + (lo - begin), [&](u64 a, u64 b, const BookLanding::BookLand& land) {
            The().Look(a, b, pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) {
                if (!p.what.hold.Has(key) || p.what.hold.Has(Memory)) {
                    decided.mirror_left_bytes += p.hi - p.lo;
                    continue;
                }
                land(p.lo, p.hi, p.hi); // mirror, not a save
                if (SaveReads::on) SaveReads::Wrote(p.lo, s.device + (p.lo - s.place), p.hi - p.lo);
                The().Copied(key, Memory, {p.lo, p.hi});
                decided.mirrored_bytes += p.hi - p.lo;
            }
        });
    }
} catch (...) {
    ++seen.sample_full;
}

bool Running() noexcept {
    return running.load(std::memory_order_acquire) && operating != nullptr;
}
void StoredAt(u64 place, u64 size, u64 device) noexcept {
    if (!Running() || !size || place >= backing_size || size > backing_size - place || TellsReport(place, place + size)) return;
#ifdef NX2_COH_DIAG
    if (t_store_drill && t_store_drill->lose) [[unlikely]] return;
#endif
    if (!device) ++decided.stored_unmapped;
    if (device && GateCount(device / PageSize) && plants[static_cast<size_t>(Fault::OpStore)].on &&
        ViewsHave(place, place + size) && Planted(Fault::OpStore)) return;
    Trace(Event::Store, Memory, place, place + size);
    MeetsReport(place, place + size, seen.report_page_stores);
    SampleStore(place, place + size);
    if (!KeepsQuiet(place, size)) The().Stored(place, place + size);
}
bool RowUnheard(u64 page, [[maybe_unused]] u64 device, [[maybe_unused]] std::span<const StoreShort::Block> row) noexcept {
    if (!Running() || page >= backing_size) return true; // (as StoredAt)
#ifdef NX2_COH_DIAG
    const u64 entries = The().Entries();
    if (The().Unheard(page) && !Book::Entering(entries)) {
        ++decided.store_rows_unheard;
        for (const StoreShort::Block& b : row) {
            if (!Checks() || ++decided.store_rows_looked % 16 != 0) continue;
            const u64 at = page + (b.dest & (PageSize - 1));
            if (ViewsHave(at, at + b.size) != 0 && The().Entries() == entries && decided.store_rows_wrong++ < 8)
                LOG_INFO(HW_GPU, "coh_book STORE_ROW_WRONG: [{:#x},{:#x}) of the backing, device {:#x}, counted as unheard, and a view has it", at, at + b.size, device);
        }
    }
    return false;
#else
    return The().Unheard(page);
#endif
}
bool Current(u64 handle) noexcept {
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    return !e || The().Clean(e->name) || std::ranges::all_of(e->shows, [](const Shows& s) { return s.place == Nowhere; });
}
bool OnlyHere(u64 handle) noexcept {
    Name name;
    std::vector<Part> all;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return false;
        name = e->name;
        all = Places(e->shows);
    }
    std::vector<Range> sole;
    The().SoleIn(name, all, sole);
    return !sole.empty();
}
constexpr std::array unplaced_why{"nobody_asked", "unreadable", "no_room", "page_open", "page_moved", "refused"};
bool Overwritten(u64 handle, View view, u64 most) noexcept {
    if (!view.Live()) view = ViewOf(handle);
    return view.Newest() <= most && !PartlyNowhere(handle);
}
#ifdef NX2_COH_DIAG
/// Its places, or none.
static std::pair<Name, std::vector<Part>> AllOf(u64 handle) {
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e) return {};
    return {e->name, Places(e->shows)};
}
u64 NewestBytes(u64 handle) noexcept {
    const auto [name, parts] = AllOf(handle);
    if (parts.empty() || The().Clean(name) || PartlyNowhere(handle)) return ~u64{0};
    std::vector<Book::Piece> pieces;
    u64 bytes = 0;
    for (const Part& part : parts) {
        The().Look(part.lo, part.hi, pieces, ~size_t{0});
        for (const Book::Piece& p : pieces) bytes += p.what.hold.Has(name | part.edge) ? p.hi - p.lo : 0;
    }
    return bytes;
}
#endif
bool NeverSaved(u64 handle) noexcept {
    const auto unchanged = [handle] {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        return e && e->never_saved && *e->never_saved == std::pair{The().LossNumber(e->name), e->version};
    };
    if (!unchanged()) return false;
#ifdef NX2_COH_DIAG
    const u64 nth = saves.not_tried;
    // What a try would have looked for first. (61: not always the same one of a few; asked again: a store may have come between.)
    if (nth % 61 == 0 && !OnlyHere(handle) && unchanged()) ++saves.not_tried_wrong;
#endif
    ++saves.not_tried;
    return true;
}
bool KeptUnsaved(u64 handle) noexcept {
    if (!OnlyHere(handle)) return false;
#ifdef NX2_COH_DIAG
    ++saves.kept;
    u32 times = 0;
    NotSaved why{};
    {
        std::scoped_lock lock{names_mutex};
        if (Entry* const e = Find(handle)) times = ++e->kept, why = e->not_saved;
    }
    if (times == 8) ++saves.kept_often;
    if (times == 8 && saves.kept_often <= 8) {
        LOG_INFO(HW_GPU, "coh_op leaving: {:#x} stays for the 8th time, it alone has bytes and no save of them came about: {}", handle, unplaced_why[static_cast<size_t>(why)]);
    }
#endif
    return true;
}

// ---- P
namespace {
/// A report whose value is still to come: the query cache writes it, and asks nobody.
bool IsReport(const Book::Piece& p) {
    return std::any_of(p.what.hold.begin(), p.what.hold.end(), [](Key k) { return k != Memory && k != Lost && !Book::IsSave(k) && The().KindOf(Book::NameOf(k)) == Kind::Query; });
}
}
void Busy(WhyBusy why) noexcept {
    ++(why == WhyBusy::NotAllowed ? decided.busy_not_allowed : why == WhyBusy::InUse ? decided.busy_in_use : why == WhyBusy::Transfer ? decided.busy_transfer
       : why == WhyBusy::Held ? decided.busy_held : decided.busy_unmapped);
}
bool SavesOn(u64 begin, u64 end) noexcept {
    bool any = false;
    LookAt(begin, end, [&](u64, const Book::Piece& p) {
        for (const Key k : p.what.due) if (!The().IsReport(k)) any = true;
    });
    return any;
}
void ScreenFromMemory(bool brought) noexcept {
    ++decided.screen_from_memory;
    decided.screen_brought += brought;
    decided.screen_off_recorder += Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::Recorder;
}
void ReadWaited(u64 begin, u64 size, u64 us) noexcept {
#ifdef NX2_COH_DIAG
    const bool still = SavesOwe(begin, size);
    const u64 before = decided.read_waits_for_save++;
    decided.read_waits_us += us;
    if (us > decided.read_waits_longest_us) decided.read_waits_longest_us = us; // (the recorder alone)
    decided.read_saves_left += still;
    if (before < 8) LOG_INFO(HW_GPU, "coh_book read_wait #{}: {:#x}+{:#x} waited {} us for a view that has left{}, from {}", before, begin, size, us, still ? ", and bytes are still missing" : "", Common::MemCensus::Backtrace(2, 12));
#endif
}
void HeldElsewhere(What what, u64 begin, u64 size, const std::function<void(u64 device, u64 size)>& each) {
    if (!running.load(std::memory_order_relaxed)) return;
    boost::container::small_vector<std::pair<u64, u64>, 8> found;
    LookAt(begin, begin + size, [&](u64, const Book::Piece& p) {
        if (p.what.hold.Has(Memory)) return;
        for (const Key k : p.what.hold) {
            if (k == Lost || Book::IsSave(k)) continue;
            std::scoped_lock lock{names_mutex};
            const auto it = by_name.find(Book::NameOf(k));
            const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
            if (!e || e->what != what) continue;
            for (const Shows& s : e->shows) {
                if (s.place == Nowhere || s.edge != Book::EdgeOf(k)) continue;
                const u64 lo = (std::max)(p.lo, s.place), hi = (std::min)(p.hi, s.place + s.size);
                if (lo >= hi) continue;
                const u64 device = s.device + (lo - s.place);
                if (device < begin || device + (hi - lo) > begin + size) found.emplace_back(device, hi - lo);
            }
        }
    });
    for (const auto& [device, bytes] : found) {
        ++decided.read_elsewhere;
        decided.read_elsewhere_bytes += bytes;
        each(device, bytes);
    }
}
void ReadBeside(u64 begin, u64 end) noexcept {
    if constexpr (!CohBook::Counting) return;
    LookAt(begin, end, [&](u64, const Book::Piece& p) { decided.read_older_bytes += p.what.hold.Has(Memory) || p.what.hold.Has(Lost) || IsReport(p) ? 0 : p.hi - p.lo; });
}
void ForcedWaits(u64 begin, u64 end) noexcept {
    if constexpr (!CohBook::Counting) return;
    ++decided.forced_waits;
    std::vector<Name> seen_saves;
    LookAt(begin, end, [&](u64, const Book::Piece& p) {
        for (const Key k : p.what.due) {
            const auto ticket = [&] {
                std::scoped_lock lock{saves.mutex};
                return std::none_of(saves.list.begin(), saves.list.end(), [&](const auto& s) { return s.second.name == k; });
            }();
            if (ticket) continue; // (a download of a fence, as today)
            decided.forced_waits_leaving_bytes += p.hi - p.lo;
            if (std::ranges::find(seen_saves, k) == seen_saves.end()) seen_saves.push_back(k);
        }
    });
    static std::atomic<u32> logged{};
    for (const Name k : seen_saves) {
        ++decided.forced_waits_leaving;
        if (logged++ < 32) LOG_INFO(HW_GPU, "coh_book decided: an opening of {:#x} waits for save {:#x} of a view that has left", begin, k);
    }
}
bool OpenPage(u64 device_page, bool force, bool striped, const std::function<const u8*(u64 handle, u64 device, u64 size)>& idle,
              u64* failed, const std::function<bool()>& before) noexcept try {
    const u64 place = PlaceOf(device_page * PageSize);
    if (place == Nowhere) return true;
    std::unique_lock<std::mutex> stripe;
    if (std::mutex* const one = striped || !stripe_of ? nullptr : stripe_of(backing + place)) stripe = std::unique_lock{*one};
    std::vector<Book::Piece> pieces;
    The().Look(place, place + PageSize, pieces, ~size_t{0});
    // Somebody has to hand bytes over: from here on no writer that bypasses the page's lock is under way. One may have come since the look.
    if (before && std::ranges::any_of(pieces, [](const Book::Piece& p) {
            return p.what.due.size() == 0 && !p.what.hold.Has(Memory) && !p.what.hold.Has(Lost) && !IsReport(p); })) {
        (void)before();
        ++decided.open_excluded;
        pieces.clear();
        The().Look(place, place + PageSize, pieces, ~size_t{0});
    }
    struct Hand {
        Key from{};
        Range at;
        const u8* bytes{};
    };
    std::vector<Hand> hands; // (all of them, or none)
    for (const Book::Piece& p : pieces) {
        if (p.what.hold.Has(Memory) && p.what.due.size() == 0) continue;
        // W1b must not make a release visible before its fence. A real save,
        // even beside a report, still keeps the page closed.
        for (const Key k : p.what.due) if (!The().IsReport(k)) return ++decided.open_refused_due, false;
        if (p.what.due.size() != 0 || IsReport(p)) continue;
        if (p.what.hold.Has(Memory) || p.what.hold.Has(Lost)) continue;
        bool image = false;
        const size_t before_it = hands.size();
        for (const Key k : p.what.hold) {
            if (Book::IsSave(k) || The().KindOf(Book::NameOf(k)) != Kind::Buffer) {
                image = true;
                continue;
            }
            u64 stop = p.hi;
            OpSide side{};
            {
                std::scoped_lock lock{names_mutex};
                if (!SideOf(k, p.lo, stop, side) || stop != p.hi) continue;
            }
            if (const u8* const bytes = idle(side.handle, side.device, p.hi - p.lo)) {
                hands.push_back({k, {p.lo, p.hi}, bytes});
                break;
            }
        }
        if (hands.size() == before_it && !force) return ++(image ? decided.open_refused_image : decided.open_refused_busy), false;
    }
    for (const Hand& h : hands) { // W1b
#ifdef NX2_COH_DIAG
        Common::Nx2Direct::g_watched.Host(backing + h.at.lo, h.at.hi - h.at.lo, Common::Nx2Direct::Watched::Landing);
#endif
        std::memcpy(Common::GuestBytes::Landing(backing + h.at.lo), h.bytes, h.at.hi - h.at.lo);
        The().Copied(h.from, Memory, {h.at.lo, h.at.hi});
        decided.open_handed_bytes += h.at.hi - h.at.lo;
    }
    Trace(Event::Open, Memory, place, place + PageSize);
    // A refused save cannot signal a fence. Only the recorder knows that saving was tried.
    if (!The().Open(place, place + PageSize, force ? failed : nullptr, true)) return ++decided.open_refused_due, false;
    if (force && failed && *failed) {
        ++decided.forced;
        decided.forced_lost_bytes += *failed;
    }
    ++decided.opened;
    stripe = {}; // (nobody stands there: the count goes back, and the page opens)
    std::scoped_lock lock{gate.mutex};
    if (gate_count) GateGiveUp(device_page, gate_count);
    return true;
} catch (...) {
    ++seen.sample_full;
    return false;
}

/// The bytes a view alone has where it is about to lose its place: they are nobody's from now on. By how, whose, why and on which thread.
namespace {
std::array<std::array<std::array<std::array<std::array<std::atomic<u64>, 2>, 2>, static_cast<size_t>(NotSaved::Count)>, 2>, static_cast<size_t>(Unplaced::Count)> unplaced{};
constexpr std::array unplaced_how{"unmapped", "other_memory", "own_list"};
std::atomic<u32> unplaced_lines{};
} // Anonymous namespace
static void CountUnplaced(Name view, std::span<const Part> lost, Unplaced how) noexcept try {
    if constexpr (!CohBook::Counting) return;
    if (quiet) return; // (the drill)
    std::vector<Range> sole;
    The().SoleIn(view, lost, sole);
    if (sole.empty()) return;
    u64 bytes = 0, handle = 0, begin = 0, end = 0;
    for (const Range& r : sole) bytes += r.hi - r.lo;
    NotSaved why{};
    bool image = false;
    {
        std::scoped_lock lock{names_mutex};
        const auto it = by_name.find(view);
        const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
        if (!e || e->what == What::Shader) return;
        why = e->not_saved;
        image = e->what == What::Image;
        handle = e->handle;
        begin = e->begin;
        end = e->end;
    }
    const bool recorder = pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self()) != 0;
    auto& [calls, sum] = unplaced[static_cast<size_t>(how)][image][static_cast<size_t>(why)][recorder];
    ++calls;
    sum += bytes;
    if (unplaced_lines++ < 24) {
        LOG_INFO(HW_GPU, "coh_book LOST_PLACE picture {}: {} {:#x} at [{:#x},{:#x}) alone had {} bytes, first [{:#x},{:#x}); {}, {}, {} thread", pictures.load(std::memory_order_relaxed), image ? "image" : "buffer", handle,
                 begin, end, bytes, sole.front().lo, sole.front().hi, unplaced_how[static_cast<size_t>(how)], unplaced_why[static_cast<size_t>(why)], recorder ? "recorder" : "another");
    }
} catch (...) {
    ++seen.sample_full;
}
static void ReportUnplaced() {
    std::string text;
    u64 all = 0;
    for (size_t how = 0; how < unplaced.size(); ++how) for (size_t image = 0; image < 2; ++image) for (size_t why = 0; why < unplaced_why.size(); ++why) for (size_t recorder = 0; recorder < 2; ++recorder) {
        const auto& [calls, sum] = unplaced[how][image][why][recorder];
        if (calls == 0) continue;
        all += sum;
        text += fmt::format(" {}.{}.{}.{}={},{}", image ? "image" : "buffer", unplaced_how[how], unplaced_why[why], recorder ? "recorder" : "another_thread", calls.load(), sum.load());
    }
    LOG_INFO(HW_GPU, "coh_book lost with their place {}: bytes={};{}", all ? "LOOK" : "RIGHT", all, all ? text : " none");
}

static void ReportDecided() {
#ifdef NX2_COH_DIAG
    ReportWindows();
    ReportOthers();
#endif
    std::string text;
#define X(name) text += std::string{" "} + #name + "=" + std::to_string(decided.name.load());
    BOOK_DECIDED(X)
#undef X
    // Upper bound: all real ends here, including ones the old policy might also have needed. No old-side decision.
    text += " pass_ended_extra_upper=" + std::to_string(decided.binding_pass_ended.load() + decided.carrier_pass_ended.load());
    ReportUnplaced();
#ifdef NX2_COH_DIAG
    ReportWalked();
    LOG_INFO(HW_GPU, "coh_book store rows {}: rows={} ended early={} longest={} nobody stands there={} looked at={} wrong={} misplaced={}; stamps by another thread={} on the page of a row={}",
             decided.store_rows_wrong || decided.store_rows_misplaced || decided.store_rows_foreign ? "WRONG" : decided.store_rows ? "RIGHT" : "NOT_EXERCISED", decided.store_rows.load(), decided.store_rows_cut.load(),
             decided.store_rows_longest.load(), decided.store_rows_unheard.load(), decided.store_rows_looked.load(), decided.store_rows_wrong.load(), decided.store_rows_misplaced.load(), decided.stamps_foreign.load(), decided.store_rows_foreign.load());
    LOG_INFO(HW_GPU, "coh_book nothing owed {}: binds answered by the note={} pages noted={} over another view's={}; looked at={} wrong={}",
             decided.notes_wrong ? "WRONG" : decided.notes_looked ? "RIGHT" : "NOT_EXERCISED", decided.binds_by_note.load(), The().Read().notes_none, The().Read().notes_none_pushed, decided.notes_looked.load(), decided.notes_wrong.load());
#endif
    LOG_INFO(HW_GPU, "coh_book decided {}:{}", decided.read_saves_left || decided.opened_unasked_bytes || decided.forced_lost_bytes || decided.image_partial_refused || decided.capture_wrong || decided.program_thrown_away || decided.clean_wrong || decided.quiet_alone_wrong || The().Nobodys() || The().Read().lost_bytes ? "LOOK" : "RIGHT", text);
}
