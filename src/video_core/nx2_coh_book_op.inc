// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


// State of the operation being recorded. Included by the book feed.
static std::atomic<pthread_t> recorder_thread{}; ///< Who asks for operations (OpWanted)
#ifdef NX2_COH_DIAG
namespace {
bool OnRecorder() noexcept { return pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self()) != 0; }
} // Anonymous namespace
void CountedMutex::lock() {
    if (OnRecorder()) {
        takes.fetch_add(1, std::memory_order_relaxed);
        if (native.try_lock()) return;
        waits.fetch_add(1, std::memory_order_relaxed);
    }
    native.lock();
}
#endif
struct Operating {
    Operation now;
    bool open{};                        ///< Taken, not accepted yet
    bool silent{};                      ///< K2/K1 held after every binding Take: no Join, no End
    std::array<u64, static_cast<size_t>(LongWay::Count)> door{};
    /// ONEANSWER: where a buffer copy lies, read once and used from the bind to the acceptance (MapOf). Derived from its Entry, and the recorder's alone. It
    /// counts only while the book's slot has the same name and the same placement. It never says who holds a byte: that is `kept` and `soles`, by their numbers.
    struct Mapping {
        u64 handle{};
        View view;
        Name name{};
        u64 version{}, longest{}, begin{}, end{};
        bool twice{};
        std::vector<Shows> shows;
    } mappings[4096];
    u64 map_stood{}, map_first{}, map_other{}, map_gone{}, map_moved{}, map_looked{}, map_wrong{}; ///< It still counted; read (again), by reason; one in 256 compared
    std::array<u64, static_cast<size_t>(BoundProofs::Door::Count)> bound_doors{}; ///< Doors by what the comparison of the numbers said
    u64 bound_views{}, bound_walked{}, bound_wrong{}; ///< Different views compared; doors that stood and were walked all the same; ... and lacked something
    u64 bound_any_loss{}, bound_last_loss{}; ///< Doors since whose last one ANY view lost a byte: what one number for all would have cost
    Mapping& MapFor(u64 handle) { return mappings[(handle * 0x9E3779B97F4A7C15ULL) >> 52]; }
    Book::MarkLoss mark_loss;
    /// Rules 3.7l on trial (the numbers go out again): outputs that are not `alone`; ... let through by the number of their part; looks behind a long way, those that
    /// found the only holder, and what they cost.
    u64 part_asked{}, part_kept{}, part_looks{}, part_stands{}, part_sole{}, part_ns{};
    bool shared_now{};
    /// 3.8a, the short way: every output of the operation has what it writes, so nothing is taken. Its writes are told as those of a long one.
    bool brief{};
    bool window{};   ///< It writes through a window. No reason for the long way by itself: the write is told in any case (Written)
    u64 window_silent{}; ///< ... silent all the same
    u32 asks_hold{}; ///< Outputs that are neither alone nor proved: whether they hold their part is still to be asked
    std::vector<OpView> writes; ///< Of the first pass
    std::vector<Rows> brief_reaches; ///< Of `writes`; an Output only points to its places
    u64 brief_ways{}, brief_accepted{}, brief_held{}, brief_other{};
    u64 bound_only[2]{}; ///< Counted only: targets of accepted short ways that were an output at the door and told of no write behind it: colour, depth
    u64 holds_kept{}, holds_walked{}, holds_looked{}, holds_wrong{}; ///< Of brief_held: by the number, by a walk; of the first ones looked at all the same
    u8 brief_plant{}; ///< Host test only. 1: "holds" without looking; 2: nobody is busy
    u64 long_asked{}, long_kept{}, second_asked{}, second_kept{}, second_unmapped{};
    u32 gen{};                          ///< ... in this operation (Coh::OpState::gen). One that was dropped stays open here until the next is taken
    bool own{};                         ///< ... it is a copy of the game, outside the fabric's operations: whatever is written next is its target
    [[nodiscard]] bool UnderWay() const noexcept {
        return open && (own ? !Coh::g_op.open : Coh::g_op.open && gen == Coh::g_op.gen);
    }
    std::vector<Want> outputs;          ///< What it writes, in the order of writing. All of it was taken
    std::vector<OpMerge> merges;        ///< W4: kept in front of the work
    bool merge_ready{};                 ///< Nothing lies over each other, or it is kept
    bool merge_due{};                   ///< Accepted: to be put together behind it
    u64 all_alone{}, alone_looked{}, alone_wrong{}; ///< Operations whose outputs cannot lie over each other, by their flags alone; one in 256 looked at; ... and wrong (0 expected)
    u64 overlaps{}, overlap_bytes{}, merged{}, merge_refused{}, merge_uneven{}, merge_failed{}, merge_failed_bytes{};
    const bool all{BookDoor::decide};   ///< The book decides: no operation is left out, and none is given up for an open page
    u64 every{64}, asked{}, tries{};
    u64 untaken{}, thrown{}; ///< (decide) Accepted without having been taken; exceptions
    bool due{};
    Operation::Counts before{};
    std::array<std::array<Volume, 2>, 4> made{}; ///< From an OpSide::Kind, to an image or a buffer
    std::map<std::string_view, Volume> refused;
    std::map<std::string, Volume> layouts;
    Tally open_bytes{}; ///< Struck again: their page is open to the game
    /// The check of the operation under way: one target, and what the book said of it before (nothing: it is not checked).
    struct Look {
        Key view{};
        OpSide side{};
        std::vector<Part> reach;
        std::vector<std::pair<u32, Book::Piece>> before; ///< With the edge it was asked for
        std::vector<Move> made; ///< Moves into it, with the source that was used
        bool on{};
    } look;
    bool page_open{};
    u64 open_before{}, open_between{}; ///< No sample: a page was open before the look, or right before the recording
    std::optional<Fault> planted;
    std::vector<std::pair<u64, u64>> beside_memory; ///< Device ranges where views got bytes that memory lacks
    bool agreed{};                      ///< The look under way compares two that hold the same bytes, by the book: nothing was moved
    u64 idle{};                         ///< Operations with nothing to move
    std::array<u64, 4> agreed_looks{}, agreed_bytes{}; ///< By the other holder's kind
    u64 agreed_wrong{}, agreed_wrong_bytes{}, unsteady{}, unsteady_later{};
    std::array<std::array<Volume, static_cast<size_t>(Today::Count)>, static_cast<size_t>(Demand::Count) + 1> left_by{};
    u64 looks{}, look_wrong{}, look_wrong_bytes{}, look_differed{}, look_carried{}, look_raced{}, look_unnamed{}, look_two{}, look_no_room{}, look_nothing{}, look_unasked{}, look_given_up{}, look_form{};
    u64 permits{}, permit_struck{}, permit_busy{}, permit_untold{}, permit_gone{}, permit_landed{}, permit_gone_told{}; ///< Bytes asked again; ... struck meanwhile; ... their page was in use; ... changed and nobody was told; ... the source is no holder any more (both 0 expected)
    std::vector<Move> left;             ///< Of the batch: not made, and nobody else is asked (WouldEndPass)
    bool ends_pass{};                   ///< This one ended a pass (counted once)
    std::array<Volume, 4> uploads{};    ///< Memory's bytes into buffers, by way (upload_ways)
    u64 upload_differed{};
    u64 batches{}, most_batches{};
    std::array<std::array<Volume, 2>, static_cast<size_t>(Demand::Count)> demand{}; ///< Bindings of buffers, by kind: elsewhere, to the copy
    std::map<std::string_view, u64> uncovered; ///< Outputs that are not proved, by reason
    std::vector<std::pair<u64, const char*>> answers; ///< Of the operation `answers_of`, by view
    u32 answers_of{~u32{0}};
    u64 covered{}, parts_covered{}, proven{}, uncertain_ops{};
    bool uncertain{}; ///< The one about to be accepted may not run
    u64 part_kept_read{}; ///< ... by the number alone
    u64 part_quiet{}, part_long{}, part_looked{}, part_wrong{}, whole_outputs{}; ///< Sampled parts of stale images: held, or the long way; looked at, wrong (0 expected). Outputs of one part that asked for all of the image
    u64 guess_quiet{}, guess_long{}, guess_elsewhere{}; ///< Stale images in a table: nothing for them, or the long way; bytes of this operation that others have
    u64 guessed_newer{}, guessed_newer_noted{}, noted_guesses{}, copies{}, guesses{}, guesses_named{}, spared{};
    u64 samples{}, empty{}, unknown_view{}, ended_pass{}, not_held{}, coarse{}, ns{}, most_ns{}, most_moves{}, accepted{}, accepted_unserved{};
    u64 reach_equal{}, reach_full{};
};
namespace {
constexpr u64 MostTries = 8; ///< Operations looked at in a row before the next is left alone: what nobody has, nobody can bring

/// Under names_mutex: the bytes of an entry at a place, through one of its edges, in one piece.
u64 OffsetAt(const Entry& e, Key key, u64 place, u64& end, u64& device) {
    for (const Shows& s : e.shows) {
        if (s.place == Nowhere || s.edge != Book::EdgeOf(key) || s.place > place || place >= s.place + s.size) continue;
        end = (std::min)(end, s.place + s.size);
        device = s.device + (place - s.place);
        return e.what == What::Buffer ? device - e.begin : s.offset + (place - s.place);
    }
    return Nowhere;
}
/// Under names_mutex. False: nobody can say where the bytes are.
bool SideOf(Key key, u64 place, u64& end, OpSide& side) {
    if (key == Memory) {
        side = {OpSide::Kind::Memory, 0, place, 0};
        return true;
    }
    if (Book::IsSave(key)) {
        std::scoped_lock lock{saves.mutex};
        return SaveSide(key, place, end, side); // (one of the operation's own; those of the old rules have no rows we know)
    }
    const auto it = by_name.find(Book::NameOf(key));
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    if (!e || (e->what != What::Image && e->what != What::Buffer)) return false; // (a save, a report)
    side.kind = e->what == What::Image ? OpSide::Kind::Image : OpSide::Kind::Buffer;
    side.key = key;
    side.handle = e->handle;
    side.offset = OffsetAt(*e, key, place, end, side.device);
    return side.offset != Nowhere;
}
/// Planted: another view that shows the bytes too, but older ones.
bool OlderSource(OpRun& run) {
    std::scoped_lock lock{names_mutex};
    for (const auto& [handle, e] : by_handle) {
        if (e.what == What::Shader || e.name == Book::NameOf(run.to.key)) continue;
        for (const Shows& s : e.shows) {
            if (s.place == Nowhere || s.place > run.place || run.place + run.size > s.place + s.size) continue;
            const Part at{run.place, run.place + run.size, s.edge};
            if (LackingBytes(e.name, {&at, 1}) != run.size) continue;
            u64 end = at.hi;
            return SideOf(e.name | s.edge, run.place, end, run.from) && end == at.hi;
        }
    }
    return false;
}
/// One batch. Returns the parts that were not made.
std::vector<Move> CarryOut(std::span<const Move> plan, OpCarrier& carrier) {
    std::vector<Move> no;
    std::vector<OpRun> runs;
    std::vector<const Move*> of;
    const auto refuse = [&](const char* why, const Move& m, u64 lo, u64 hi) {
        operating->refused[why].Add(hi - lo);
        if (The().KindOf(Book::NameOf(m.to)) == Kind::Image) TraceImage(ImageEvent::Refused, Book::NameOf(m.to), Book::NameOf(m.from), lo, hi, hi - lo);
        (why == NoMemory ? operating->left : no).push_back({m.from, m.to, lo, hi});
    };
    {
        std::scoped_lock lock{names_mutex};
        for (const Move& m : plan) {
            for (u64 lo = m.lo; lo < m.hi;) {
                OpRun run{};
                u64 end = m.hi;
                if (!SideOf(m.to, lo, end, run.to) || !SideOf(m.from, lo, end, run.from)) {
                    refuse(Book::IsSave(m.from) ? "save" : The().KindOf(Book::NameOf(m.from)) == Kind::Query ? "report" : "nowhere", m, lo, m.hi);
                    break;
                }
                run.place = lo;
                run.size = end - lo;
                runs.push_back(run);
                of.push_back(&m);
                lo = end;
            }
        }
    }
    if (runs.empty()) return no;
    std::vector<const char*> why(runs.size(), nullptr);
    Operating::Look& look = operating->look;
    if (look.on && !operating->planted) {
        std::vector<size_t> own;
        for (size_t i = 0; i < runs.size(); ++i) if (Book::NameOf(runs[i].to.key) == look.view) own.push_back(i);
        if (own.size() > 2 && Planted(Fault::OpMove)) { // an interior one is left out, and all counts stay as if it had been made
            const size_t left_out = own[own.size() / 2];
            const OpRun kept = runs[left_out];
            runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(left_out));
            std::vector<const char*> fewer(runs.size(), nullptr);
            operating->planted = Fault::OpMove;
            (void)carrier.Carry(runs, fewer);
            runs.insert(runs.begin() + static_cast<std::ptrdiff_t>(left_out), kept);
            fewer.insert(fewer.begin() + static_cast<std::ptrdiff_t>(left_out), nullptr);
            why = std::move(fewer);
        } else if (!own.empty() && Planted(Fault::OpSource)) {
            for (const size_t i : own) {
                OpRun older = runs[i];
                if (!OlderSource(older)) continue;
                runs[i] = older;
                operating->planted = Fault::OpSource;
                break;
            }
            if (!operating->planted) --plants[static_cast<size_t>(Fault::OpSource)].planted; // (there is none)
        }
    }
    const OpCarried done = operating->planted == Fault::OpMove ? OpCarried{} : carrier.Carry(runs, why); // (no lock of the feed is held: it asks the caches)
    if (done.page_open) {
        operating->page_open = true;
        for (size_t i = 0; i < runs.size(); ++i) no.push_back({of[i]->from, of[i]->to, runs[i].place, runs[i].place + runs[i].size});
        return no;
    }
    operating->ended_pass += done.ended_pass && !std::exchange(operating->ends_pass, done.ended_pass || operating->ends_pass);
    for (size_t way = 0; way < done.uploads.size(); ++way) {
        operating->uploads[way].calls += done.uploads[way].first;
        operating->uploads[way].bytes += done.uploads[way].second;
    }
    operating->upload_differed += done.upload_differed;
    operating->not_held += done.not_held;
    operating->coarse += done.coarse;
    operating->batches += done.batches;
    operating->most_batches = (std::max)(operating->most_batches, done.batches);
    std::vector<OpRun> made; // (a run that was made in part is several here)
    std::vector<size_t> made_of;
    for (size_t i = 0; i < runs.size(); ++i) {
        const OpRun& r = runs[i];
        if (why[i] == WouldEndPass) {
            operating->refused[why[i]].Add(r.size);
            operating->left.push_back({of[i]->from, of[i]->to, r.place, r.place + r.size});
        } else if (why[i]) refuse(why[i], *of[i], r.place, r.place + r.size);
        else {
            u64 at = 0;
            const auto add = [&](u64 end) {
                if (at >= end) return;
                OpRun part = r;
                part.place += at;
                part.from.offset += at;
                part.from.device += at;
                part.to.offset += at;
                part.to.device += at;
                part.size = end - at;
                made.push_back(part);
                made_of.push_back(i);
            };
            for (const OpCarried::Part& p : done.parts) { // (in the order of the run)
                if (p.run != i) continue;
                add(p.from);
                refuse(p.why, *of[i], r.place + p.from, r.place + p.from + p.size);
                at = p.from + p.size;
            }
            add(r.size);
        }
    }
    for (size_t n = 0; n < made.size(); ++n) {
        const OpRun& r = made[n];
        const size_t i = made_of[n];
        {
            operating->made[static_cast<size_t>(r.from.kind)][r.to.kind == OpSide::Kind::Buffer].Add(r.size);
            saves.sources += r.from.kind == OpSide::Kind::Save;
            CountMoved(r);
            if (r.to.kind == OpSide::Kind::Image) TraceImage(ImageEvent::Fetched, Book::NameOf(r.to.key), Book::NameOf(r.from.key), r.place, r.place + r.size, r.size);
            if (r.from.kind != OpSide::Kind::Memory) operating->beside_memory.emplace_back(r.to.device, r.to.device + r.size);
            if (look.on && Book::NameOf(r.to.key) == look.view) look.made.push_back({of[i]->from, r.to.key, r.place, r.place + r.size});
        }
    }
    return no;
}
/// All places of a view, as the feed knows them now.
std::vector<Part> PlacesOf(Name view) {
    std::scoped_lock lock{names_mutex};
    const auto it = by_name.find(view);
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    return e ? Places(e->shows) : std::vector<Part>{};
}
/// The device ranges where planned moves go to
void DevicesOf(std::span<const Move> plan, std::vector<std::pair<u64, u64>>& out) {
    std::scoped_lock lock{names_mutex};
    for (const Move& m : plan) {
        for (u64 lo = m.lo; lo < m.hi;) {
            u64 end = m.hi;
            OpSide side{};
            if (!SideOf(m.to, lo, end, side)) break;
            out.emplace_back(side.device, side.device + (end - lo));
            lo = end;
        }
    }
}
#ifdef NX2_COH_DIAG
constexpr u64 NotedOneIn = 16;
/// The count "only guessed to be read, and newer than memory" goes on where the note answers the guess: what of `reach` is not in `asked`, looked at once in
/// NotedOneIn times. Bytes that v lacks and memory has not.
static void CountNotedGuess(Name v, std::span<const Part> reach, std::span<const Part> asked) {
    if (operating->noted_guesses++ % NotedOneIn != 0) return;
    std::vector<Book::Piece> pieces;
    const auto elsewhere = [&](std::span<const Part> parts) {
        u64 bytes = 0;
        for (const Part& part : parts) {
            The().Look(part.lo, part.hi, pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) bytes += p.what.hold.count == 0 || p.what.hold.Has(v | part.edge) || p.what.hold.Has(Memory) ? 0 : p.hi - p.lo;
        }
        return bytes;
    };
    std::vector<Part> all;
    The().Unmarked(v, reach, all);
    operating->guessed_newer_noted += (elsewhere(all) - elsewhere(asked)) * NotedOneIn;
}
#endif
/// What a view lacks and somebody has: its device ranges and the pages of the backing. False: nothing.
bool LacksWhere(const Want& w, std::vector<std::pair<u64, u64>>& device, std::vector<u64>& pages) {
    Lent<Range> lacks;
    Lent<Part> rest; // (what is marked by page needs no look)
    u64 nobodys = 0;
    // A guess gets only memory's bytes: where the note says that memory has nothing for it, nothing of it is lacking. A real read never asks the note.
    if (w.guessed) {
        [[maybe_unused]] const bool noted = The().Owed(w.view, w.reach, rest);
#ifdef NX2_COH_DIAG
        if (noted) CountNotedGuess(w.view, w.reach, rest);
#endif
    } else The().Unmarked(w.view, w.reach, rest);
    if (rest.empty() || The().Lacking(w.view, rest, lacks, ~size_t{0}, &nobodys) == nobodys) return false;
    if (w.guessed) { // (only what memory has)
        Lent<Range> memorys;
        Lent<Book::Piece> pieces;
        for (const Range& r : lacks) {
            The().Look(r.lo, r.hi, pieces, ~size_t{0});
            for (const Book::Piece& p : pieces) {
                if (p.what.hold.Has(Memory)) memorys.push_back({p.lo, p.hi});
                else operating->guessed_newer += p.hi - p.lo;
            }
        }
        lacks.swap(memorys);
        if (lacks.empty()) return false;
    }
    std::ranges::sort(lacks, {}, &Range::lo);
    for (const Range& r : lacks) {
        for (u64 page = r.lo / PageSize; page * PageSize < r.hi; ++page) if (pages.empty() || pages.back() != page) pages.push_back(page);
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    std::scoped_lock lock{names_mutex};
    const auto it = by_name.find(w.view);
    const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
    if (!e) return false;
    for (const Shows& s : e->shows) {
        if (s.place == Nowhere) continue;
        for (auto r = std::ranges::partition_point(lacks, [&](const Range& q) { return q.hi <= s.place; }); r != lacks.end() && r->lo < s.place + s.size; ++r) {
            const u64 lo = (std::max)(r->lo, s.place), hi = (std::min)(r->hi, s.place + s.size);
            device.emplace_back(s.device + (lo - s.place), s.device + (hi - s.place));
        }
    }
    return true;
}
/// The check's first picture of a view these moves go into: of a buffer copy the part they reach, and a page around it; of an image its layers.
bool BeforeMoves(OpCarrier& carrier, const OpSide& target, std::span<const Move> plan) {
    u64 begin = ~u64{0}, end = 0;
    {
        std::scoped_lock lock{names_mutex};
        for (const Move& m : plan) {
            u64 stop = m.hi;
            OpSide side{};
            if (Book::NameOf(m.to) != Book::NameOf(target.key) || !SideOf(m.to, m.lo, stop, side)) continue;
            begin = (std::min)(begin, side.offset);
            end = (std::max)(end, side.offset + (stop - m.lo));
        }
        if (target.kind == OpSide::Kind::Buffer) {
            begin = begin / PageSize * PageSize;
            begin -= (std::min)(begin, PageSize);
            end = (end / PageSize + 2) * PageSize;
        }
    }
    return carrier.Before(target, begin, end);
}
/// Memory's bytes come into buffer copies page by page, as today's uploads bring them.
void WidenBuffers(std::span<const Want> wants, OpCarrier& carrier) {
    std::vector<Name> done;
    for (const Want& w : wants) {
        if (w.covers || The().KindOf(w.view) != Kind::Buffer || std::ranges::find(done, w.view) != done.end()) continue;
        done.push_back(w.view);
        operating->now.Widen(The(), w.view, PlacesOf(w.view), 12, [&](const Part& p) {
            std::unique_lock lock{names_mutex};
            OpSide side{};
            u64 end = p.hi;
            const bool there = SideOf(w.view | p.edge, p.lo, end, side) && end == p.hi;
            lock.unlock();
            return there && PageClosed(side.device / PageSize, p.lo) && carrier.Unused(side, p.hi - p.lo);
        });
    }
}
/// What stood before the Take in the view that is looked at. It has to be asked now: afterwards the book names whoever was entered.
void LookBefore(std::span<const Want> wants) {
    Operating::Look& look = operating->look;
    look = {};
    operating->planted.reset();
    if (!Checks()) return; // (nothing was looked at: no copy is made before the moves, nor after them)
    std::vector<const Want*> may;
    for (const Want& w : wants) if (!w.covers && !The().Clean(w.view)) may.push_back(&w);
    if (may.empty()) return;
    look.view = may[operating->samples % may.size()]->view;
    // Every use of it: one buffer copy is often bound several times in an operation, by other ranges (vertices here, storage there), and what
    // comes into any of them has to be accounted for. Each byte once.
    for (const Want& w : wants) if (w.view == look.view) look.reach.insert(look.reach.end(), w.reach.begin(), w.reach.end());
    std::ranges::sort(look.reach, {}, [](const Part& p) { return std::tuple{p.edge, p.lo}; });
    std::vector<Part> once;
    for (const Part& p : look.reach) {
        if (!once.empty() && once.back().edge == p.edge && p.lo <= once.back().hi) once.back().hi = (std::max)(once.back().hi, p.hi);
        else once.push_back(p);
    }
    look.reach = std::move(once);
    // (a buffer copy takes along what lies beside it on the page: Operation::Widen)
    if (const std::vector<Part> all = The().KindOf(look.view) == Kind::Buffer ? PlacesOf(look.view) : std::vector<Part>{}; !all.empty()) {
        for (size_t i = 0; i < look.reach.size(); ++i) {
            Part& p = look.reach[i];
            const auto in = std::ranges::find_if(all, [&](const Part& a) { return a.edge == p.edge && a.lo <= p.lo && p.hi <= a.hi; });
            if (in == all.end()) continue;
            const bool after = i > 0 && look.reach[i - 1].edge == p.edge, before = i + 1 < look.reach.size() && look.reach[i + 1].edge == p.edge;
            p.lo = (std::max)({p.lo / PageSize * PageSize, in->lo, after ? look.reach[i - 1].hi : 0});
            p.hi = (std::min)({(p.hi + PageSize - 1) / PageSize * PageSize, in->hi, before ? look.reach[i + 1].lo : ~u64{0}});
        }
    }
    std::vector<Book::Piece> pieces;
    for (const Part& p : look.reach) {
        The().Look(p.lo, p.hi, pieces, 4096);
        for (const Book::Piece& piece : pieces) look.before.emplace_back(p.edge, piece);
        if (look.before.size() > 4096 || pieces.empty() || pieces.back().hi != p.hi) return void(look.before.clear());
    }
}
/// The check's second half. For each byte that came into the view: who had it before, by the book, and not by the plan. Where two had
/// it the one the plan did not take is asked.
void LookAfter(OpCarrier& carrier) {
    Operating& o = *operating;
    Operating::Look& look = o.look;
    if (!std::exchange(look.on, false)) return;
    if (look.made.empty()) return void(++o.look_nothing);
    std::vector<OpRun> expected;
    std::vector<Book::Piece> now;
    for (const Move& m : look.made) {
        The().Look(m.lo, m.hi, now, 4096);
        if (now.empty() || now.back().hi != m.hi || !std::ranges::all_of(now, [&](const auto& p) { return p.what.hold.Has(m.to); })) return void(++o.look_raced);
        u64 known = 0;
        for (const auto& [edge, p] : look.before) {
            const u64 lo = (std::max)(p.lo, m.lo), hi = (std::min)(p.hi, m.hi);
            if (edge != Book::EdgeOf(m.to) || lo >= hi) continue;
            known += hi - lo;
            std::scoped_lock lock{names_mutex};
            for (u64 at = lo; at < hi;) {
                OpRun run{};
                u64 end = hi;
                bool found = SideOf(m.to, at, end, run.to), other = false;
                if (found) {
                    found = false;
                    for (const bool take_plans : {false, true}) {
                        for (const Key k : p.what.hold) {
                            u64 stop = end;
                            if (found || (k == m.from) != take_plans || Book::NameOf(k) == Book::NameOf(m.to) || Book::IsSave(k) || !SideOf(k, at, stop, run.from)) continue;
                            found = true;
                            other = !take_plans;
                            end = stop;
                        }
                    }
                }
                if (!found) return void(++o.look_unnamed);
                o.look_two += other;
                run.place = at;
                if (other && run.from.kind == OpSide::Kind::Image) {
                    // It may have no texel for some of these bytes (beside the last one of a row of a small level): there the one the plan took
                    // is asked. The later run of the two counts wherever both have one.
                    OpRun plans{.to = run.to, .place = at};
                    if (Book::IsSave(m.from) || !SideOf(m.from, at, end, plans.from)) return void(++o.look_unnamed);
                    plans.size = end - at;
                    expected.push_back(plans);
                }
                run.size = end - at;
                expected.push_back(run);
                at = end;
            }
        }
        // (every byte that came must have been looked at before: else the check would call a right one wrong, or have nothing to ask)
        if (known != m.hi - m.lo) return void(++o.look_unasked);
    }
    o.look_given_up += !carrier.After(expected);
}
} // Anonymous namespace

/// A check of the book itself: two that it names for the same bytes have them alike. One view of the operation is copied, and another holder
/// of a piece of it. Nothing is moved and nothing is told. Now and then, of an operation that lacks nothing.
namespace {
void LookAgreed(std::span<const Want> wants, OpCarrier& carrier) {
    constexpr u64 Every = 16, Most = 64 << 10;
    Operating& o = *operating;
    if (!Checks() || ++o.idle % Every != 0 || !carrier.Idle()) return;
    std::vector<Book::Piece> pieces;
    std::optional<OpRun> best;
    std::vector<Part> parts;
    for (const Want& w : wants) if (!w.covers && !w.reach.empty()) parts.push_back(w.reach[o.idle / Every % w.reach.size()]);
    size_t n = 0;
    for (const Want& w : wants) {
        if (w.covers || w.reach.empty()) continue;
        const Part& at = parts[n++];
        const Key own = w.view | at.edge;
        The().Look(at.lo, at.hi, pieces, 64);
        std::scoped_lock lock{names_mutex};
        for (const Book::Piece& p : pieces) {
            if (!p.what.hold.Has(own)) continue;
            for (const Key k : p.what.hold) {
                OpRun run{.place = p.lo};
                u64 end = (std::min)(p.hi, p.lo + Most);
                if (Book::NameOf(k) == w.view || Book::IsSave(k) || !SideOf(own, p.lo, end, run.to) || !SideOf(k, p.lo, end, run.from)) continue;
                run.size = end - p.lo;
                // (the kind that was looked at least)
                if (!best || o.agreed_looks[static_cast<size_t>(run.from.kind)] < o.agreed_looks[static_cast<size_t>(best->from.kind)]) best = run;
            }
        }
    }
    if (!best || !carrier.Before(best->to, best->to.offset, best->to.offset + best->size)) return;
    o.planted.reset();
    o.agreed = true;
    if (carrier.After({&*best, 1})) {
        ++o.agreed_looks[static_cast<size_t>(best->from.kind)];
        o.agreed_bytes[static_cast<size_t>(best->from.kind)] += best->size;
    }
    o.agreed = false;
}
} // Anonymous namespace

u32 OpPlanted() noexcept {
    if (operating && operating->agreed) return OpAgreed;
    return operating && operating->planted ? static_cast<u32>(*operating->planted) + 1 : 0;
}
bool OpReadMemory(const OpRun& run, u8* dest) noexcept {
    const Stripes stripes{run.place, run.size};
    if (!stripes) return false;
    std::memcpy(dest, backing + run.place, run.size);
    return StillSo(run.place, run.size, run.to.key, Memory, false);
}
/// What met a view's place last
static std::string HistoryOf(u64 handle) {
    std::vector<Part> all;
    {
        std::scoped_lock lock{names_mutex};
        if (const Entry* const e = Find(handle)) all = Places(e->shows);
    }
    if (all.empty()) return "gone";
    u64 lo = ~u64{0}, hi = 0;
    for (const Part& p : all) lo = (std::min)(lo, p.lo), hi = (std::max)(hi, p.hi);
    return fmt::format("[{:#x},{:#x}): {}", lo, hi, History(lo, hi));
}
void OpChecked(u32 planted, u64 wrong, u64 beside, u64 later, u64 differed, u64 carried, u64 target, const std::string& what, u64 first_place, u64 other_form) noexcept {
    if (!operating) return;
    Operating& o = *operating;
    o.look_form += other_form;
    if (planted == OpAgreed) {
        // (nothing was moved: what differs from before is wrong too)
        const u64 bytes = (std::max)(wrong - beside, differed);
        o.agreed_wrong += bytes != 0;
        o.agreed_wrong_bytes += bytes;
        // Bytes that were not compared with anybody, and are others in two pictures with nothing recorded between them: the view was still
        // being written. That says nothing of the book, but a move out of it would read it too early as well.
        o.unsteady += beside != 0;
        o.unsteady_later += later != 0;
        if ((bytes && o.agreed_wrong <= 12) || (beside && o.unsteady <= 12)) {
            LOG_INFO(HW_GPU, "coh_op {} picture {}: {} bytes compared, {} beside them, {} in a third picture; {}; {}", bytes ? "HOLDERS DIFFER" : "UNSTEADY",
                     pictures.load(std::memory_order_relaxed), bytes, beside, later, what, HistoryOf(target));
        }
        return;
    }
    if (planted) {
        if (wrong) Found(static_cast<Fault>(planted - 1));
        return;
    }
    ++o.looks;
    o.look_differed += differed;
    o.look_carried += carried;
    o.look_wrong += wrong != 0;
    o.look_wrong_bytes += wrong;
    if (wrong && o.look_wrong <= 12) LOG_INFO(HW_GPU, "coh_op WRONG picture {}: {} bytes, {} of them beside, of {}; {}", pictures.load(std::memory_order_relaxed), wrong, beside, what, HistoryOf(target));
    if (wrong && o.look_wrong <= 12 && first_place != Nowhere) LOG_INFO(HW_GPU, "coh_op images at the first of them, {:#x}: {}", first_place, ImageHistory(first_place, first_place + 1));
}

/// Under names_mutex: as far as the image's bytes from `offset` on, up to `end`, are of one level and one layer. An output is accepted for the
/// levels and layers it wrote; at the door it is a want with all of them.
u64 OneLayer(u64 handle, u64 offset, u64 end) {
    const Entry* const e = Find(handle);
    if (!e || !e->gobs) return end;
    auto g = std::ranges::upper_bound(*e->gobs, offset, {}, &Texels::hi);
    if (g == e->gobs->end() || g->lo > offset) return end;
    const s32 level = g->level, layer = g->layer;
    u64 at = g->hi;
    for (++g; at < end && g != e->gobs->end() && g->lo == at && g->level == level && g->layer == layer; ++g) at = g->hi;
    return (std::min)(at, end);
}

/// W4, in front of the work. Without it the operation is accepted as the old rules leave it: nobody has all of the bytes.
static void KeepForMerge(OpCarrier& carrier) {
    Operating& o = *operating;
    // Who is `alone` is the only holder of every byte it shows, so two of them show no byte in common, and none shows one twice: no W4. Asked after all
    // Takes. A store may strike one of them at any time, and that changes nothing here: what is used is that their places are apart, not who holds
    // them. Only the recorder says `alone`, and only it gives a view more place, never within an operation.
    const bool alone = std::ranges::all_of(o.outputs, [](const Want& w) { return The().Alone(w.view); });
    const bool looks = alone && ++o.all_alone % 256 == 0 && Checks();
    o.merge_ready = alone;
    if (alone && !looks) return;
    std::vector<Output> outputs;
    for (const Want& w : o.outputs) outputs.push_back({w.view, w.reach, w.covers});
    const auto overlaps = !SeveralKeys(outputs) ? std::vector<Operation::Overlap>{} : Operation::Overlaps(outputs);
    o.merge_ready = overlaps.empty();
    if (looks) ++o.alone_looked, o.alone_wrong += !o.merge_ready;
    if (o.merge_ready) return;
    o.merge_ready = false;
    std::vector<OpMerge> merges;
    std::vector<Book::Piece> pieces;
    for (const Operation::Overlap& w : overlaps) {
        ++o.overlaps;
        o.overlap_bytes += w.hi - w.lo;
        // M are the outputs that have the bytes. Who lacks them (nobody could serve it) takes no part, so a piece ends where M changes.
        for (u64 from = w.lo; from < w.hi;) {
            The().Look(from, w.hi, pieces, 4096);
            if (pieces.empty()) return void(++o.merge_refused);
            std::scoped_lock lock{names_mutex};
            for (size_t i = 0; i < pieces.size();) {
                // (one that is written whole was not brought, and takes part all the same)
                const auto takes = [&](const Book::Piece& p, const std::pair<size_t, Key>& by) { return o.outputs[by.first].covers || p.what.hold.Has(by.second); };
                std::vector<std::pair<size_t, Key>> have;
                for (const auto& by : w.by) if (takes(pieces[i], by)) have.push_back(by);
                u64 stop = pieces[i].hi;
                for (++i; i < pieces.size() && std::ranges::all_of(w.by, [&](const auto& by) { return takes(pieces[i], by) == (std::ranges::find(have, by) != have.end()); }); ++i) stop = pieces[i].hi;
                for (u64 at = std::exchange(from, stop); have.size() > 1 && at < stop;) {
                    OpMerge now{.place = at};
                    u64 end = stop;
                    bool good = true;
                    for (const auto& [output, key] : have) {
                        OpMerge::Output& one = now.outputs.emplace_back();
                        one.covers = o.outputs[output].covers;
                        good &= SideOf(key, at, end, one.side);
                        // (a piece over two layers of which one is written would have members of unlike size, and nobody would get the bytes)
                        if (good && one.side.kind == OpSide::Kind::Image) end = at + (OneLayer(one.side.handle, one.side.offset, one.side.offset + (end - at)) - one.side.offset);
                    }
                    if (!good) return void(++o.merge_refused);
                    now.size = end - at;
                    merges.push_back(std::move(now));
                    at = end;
                }
            }
        }
    }
    if (!merges.empty() && (merges.size() > 256 || !carrier.Keep(merges))) return void(++o.merge_refused);
    o.merges = std::move(merges);
    o.merge_ready = true;
}

namespace {
/// Who is called clean is asked no more, by nobody. One in so many is looked at all the same, byte for byte and not by the flag. A store that is
/// under way may have left its bit and not come to the flag yet, so what is lacking is asked again under its stripe.
bool SampleClean() {
    static u32 nr = 0; // (the recorder's)
    return ++nr % 256 == 0;
}
// An output may hold every byte but share it with another key, including memory. Check the actual pieces,
// not the sums from which the flag was made. EDEN_NX2_BOOK_PLANT=opalone:1 adds memory to both diagnostic
// snapshots only, never to the book or the decision. A missed stripe or a revoked flag is not a finding.
void LookAtAlone(const View& view, Key k, std::span<Book::Piece> pieces, u64 a = 0, u64 b = 0) {
    decided.quiet_alone_pieces += pieces.size();
    const auto shared = [k](const Book::Piece& p) { return p.what.hold.count > 1 && p.what.hold.Has(k); };
    const auto add_memory = [k](Book::Piece& p) {
        Keys& h = p.what.hold;
        if (h.count == 1 && h.Has(k)) {
            h.key = {Memory, k};
            h.count = 2;
        }
    };
    std::vector<Book::Piece> again;
    for (Book::Piece& p : pieces) {
        const bool plant = any_plant && p.what.hold.count == 1 && p.what.hold.Has(k) && Planted(Fault::OpAlone);
        if (plant) add_memory(p);
        if (!shared(p)) continue;
        const u64 hi = (std::min)(p.hi, (p.lo / PageSize + 1) * PageSize);
        const Stripes stripe{p.lo, hi - p.lo};
        if (stripe) {
            The().Look(p.lo, hi, again, ~size_t{0});
            if (plant) std::ranges::for_each(again, add_memory);
            if (std::ranges::any_of(again, shared) && (view.Alone() || view.Sole(a, b))) {
                if (plant) Found(Fault::OpAlone);
#ifdef NX2_COH_DIAG
                if (decided.quiet_alone_wrong++ < 8) LOG_INFO(HW_GPU, "coh_book QUIET_ALONE_WRONG picture {}: {:#x} shares [{:#x},{:#x})", pictures.load(), k, p.lo, hi);
#endif
                continue;
            }
        }
        ++decided.quiet_alone_raced;
    }
}
void LookAtClean(const Want& w, const View* view = nullptr, u64 begin = 0, u64 end = 0) {
    ++decided.clean_looked;
    std::vector<Book::Piece> pieces;
    const auto lacks = [](const Book::Piece& p, Key k) { return !p.what.hold.Has(k); };
    for (const Part& part : w.reach) {
        const Key k = w.view | part.edge;
        The().Look(part.lo, part.hi, pieces, ~size_t{0});
        if (view && w.writes) LookAtAlone(*view, k, pieces);
        const auto it = std::ranges::find_if(pieces, [&](const Book::Piece& p) { return lacks(p, k); });
        if (it == pieces.end()) continue;
        const u64 lo = it->lo, hi = (std::min)(it->hi, (lo / PageSize + 1) * PageSize);
        const Stripes stripe{lo, hi - lo};
        The().Look(lo, hi, pieces, ~size_t{0});
        if (!stripe || std::ranges::none_of(pieces, [&](const Book::Piece& p) { return lacks(p, k); }) || (!The().Clean(w.view) && !(view && view->Kept(begin, end)))) return void(++decided.clean_raced);
#ifdef NX2_COH_DIAG
        if (decided.clean_wrong++ < 8) LOG_INFO(HW_GPU, "coh_book CLEAN_WRONG picture {}: {:#x} is called clean and lacks [{:#x},{:#x})", pictures.load(std::memory_order_relaxed), w.view, lo, hi);
#endif
        return;
    }
}
/// ... and for a part that was let through by its number.
void LookAtPart(const OpView& v, const View& view, u64 a, u64 b) {
    ++decided.clean_looked;
    Rows reach;
    Name name;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(v.handle);
        if (!e) return;
        name = e->name;
        reach = b ? Rows{Within(*e, v.begin, v.end)} : RowsOf(*e, v.part, false);
    }
    std::vector<Book::Piece> pieces;
    for (const Part& p : reach) {
        The().Look(p.lo, p.hi, pieces, ~size_t{0});
        LookAtAlone(view, name | p.edge, pieces, a, b);
        if (std::ranges::any_of(pieces, [&](const Book::Piece& q) { return !q.what.hold.Has(name | p.edge); }) && view.Sole(a, b)) {
            const Stripes stripe{p.lo, (std::min)(p.hi - p.lo, PageSize)}; // (a store under way has left its bit and comes to the number next)
#ifdef NX2_COH_DIAG
            if (stripe && view.Sole(a, b) && decided.clean_wrong++ < 8) LOG_INFO(HW_GPU, "coh_book PART_WRONG picture {}: {:#x} is no holder in [{:#x},{:#x})", pictures.load(std::memory_order_relaxed), name, p.lo, p.hi);
#endif
        }
    }
}
} // Anonymous namespace

bool OpWanted() noexcept {
    if (!operating || !running.load(std::memory_order_relaxed)) return false;
    recorder_thread.store(pthread_self(), std::memory_order_relaxed);
    Operating& o = *operating;
    if (++o.asked % o.every == 0) o.due = true, o.tries = 0;
    if (!o.due && !o.all) return false;
    if (std::exchange(o.open, false) && !o.silent) o.now.End(The()); // dropped (N), even before a quiet look
    o.silent = o.brief = false;
    o.asks_hold = 0;
    o.window = false;
    o.writes.clear();
    o.guess_elsewhere = 0;
    o.ends_pass = false;
    o.left.clear();
    o.outputs.clear();
    o.merges.clear();
    o.merge_due = false;
    return true;
}

/// None: another thread asks, or nobody knows a buffer copy of that handle. Then as without it. `held`: the caller has names_mutex. Until the next call.
static const Operating::Mapping* MapOf(u64 handle, bool held = false) {
    if (!operating || !pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self())) return nullptr;
    Operating& o = *operating;
    auto& map = o.MapFor(handle);
    const bool mine = map.handle == handle, stands = mine && map.view.At(map.name, map.version);
    const bool look = stands && (++o.map_stood & 255) == 0 && answers_on.load(std::memory_order_relaxed);
    if (stands && !look) return &map;
    std::unique_lock lock{names_mutex, std::defer_lock};
    if (!held) lock.lock();
    const Entry* const e = Find(handle);
    if (look) {
        ++o.map_looked;
        const bool same = e && e->name == map.name && e->version == map.version && e->begin == map.begin && e->end == map.end && e->shows == map.shows;
        if (!same && map.view.At(map.name, map.version) && o.map_wrong++ < 8) LOG_INFO(HW_GPU, "coh_op MAP_WRONG picture {}: {:#x} lies elsewhere", pictures.load(std::memory_order_relaxed), map.name);
        if (same) return &map;
    }
    if (!e || e->what != What::Buffer) return nullptr;
    ++(!map.handle ? o.map_first : !mine ? o.map_other : !map.view.Live() ? o.map_gone : o.map_moved);
    map = {handle, The().Borrow(e->name), e->name, e->version, e->longest, e->begin, e->end, e->twice, e->shows};
    return &map;
}
static bool MappedPart(u64 handle, u64 begin, u64 end, BufferPart& part) {
    const auto* const map = MapOf(handle);
    if (!map) return false;
    const u64 lo = (std::max)(begin, map->begin), hi = (std::min)(end, map->end);
    part = {map->name, lo, hi, lo < hi ? Within(*map, lo, hi) : std::vector<Part>{}, map->version};
    return true;
}

/// Whether the range is still kept once the losses since have taken their own bytes (Book::Trim). A place that the copy shows twice goes at both addresses.
static bool KeptStill(const Operating::Mapping& map, u64 begin, u64 end) {
    The().Trim(map.name, map.version, [&](u64 lo, u64 hi, const auto& gone) {
        for (const Shows& s : map.shows) {
            if (s.place == Nowhere || s.place >= hi || s.place + s.size <= lo) continue;
            gone(s.device + ((std::max)(lo, s.place) - s.place), s.device + ((std::min)(hi, s.place + s.size) - s.place));
        }
    }, &operating->mark_loss);
    return map.view.Kept(begin, end);
}
// A loss anywhere revokes the first proof. Look only at the marks of this reach using the retained
// placement, and where one is missing at the bytes of the reach, in one short hold of the lock: far less than the long way does to find the same.
// KeepMarked takes the loss number before this second look and checks the length and version.
static bool MarkedAgain(const View& view, const OpView& v) {
    Operating& o = *operating;
    ++o.second_asked;
    const auto* const map = MapOf(v.handle);
    if (!map || map->twice || !view.At(map->name, map->version)) {
        ++o.second_unmapped;
        return false;
    }
    if (KeptStill(*map, v.begin, v.end)) {
        ++o.second_kept;
        return true;
    }
    boost::container::small_vector<Part, 2> parts;
    Within(*map, v.begin, v.end, parts);
    // (a hole in it: the parts are shorter than the range, and KeepMarked says no)
    if (!The().KeepMarked(map->name, map->version, v.begin, v.end, {parts.data(), parts.size()}, &o.mark_loss, true)) return false;
    ++o.second_kept;
    return true;
}

/// Rules 3.8b. A stale image that is only guessed to be read (an element of a table, which does not say what of it): the long way would bring what memory has,
/// and here it has nothing for it. The image stays stale, and the next draw asks again.
static bool GuessGetsNothing(const OpView& v, const View& view) {
    if (!v.guessed) return false;
    if (view.NoLoad()) {
#ifdef NX2_COH_DIAG
        UsedNoLoad(v.handle, view);
#endif
        ++operating->guess_quiet; // guess_elsewhere counts only the bytes actually walked
        return true;
    }
    Name name;
    Lent<Part> parts;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(v.handle);
        if (!e || e->what != What::Image) return false;
        name = e->name;
        for (const Shows& s : e->shows) if (s.place != Nowhere) parts.push_back({s.place, s.place + s.size, s.edge});
    }
    Operating& o = *operating;
    u64 elsewhere;
    const bool nothing = !The().MemoryAhead(name, parts, elsewhere);
    ++(nothing ? o.guess_quiet : o.guess_long);
    if (nothing) o.guess_elsewhere += elsewhere;
    return nothing;
}
/// For the checks: where the view lacks a byte of the reach although `says` still vouches for it, with no store of that page under way (it leaves its bit, then the number).
static std::optional<u64> LacksStill(Name name, std::span<const Part> reach, const auto& says) {
    std::vector<Book::Piece> pieces;
    for (const Part& part : reach) {
        The().Look(part.lo, part.hi, pieces, ~size_t{0});
        const auto it = std::ranges::find_if(pieces, [&](const Book::Piece& p) { return !p.what.hold.Has(name | part.edge); });
        if (it == pieces.end()) continue;
        const Stripes stripe{it->lo, (std::min)(it->hi, (it->lo / PageSize + 1) * PageSize) - it->lo}; // (a store under way has struck it since)
        return stripe && says() ? std::optional{it->lo} : std::nullopt;
    }
    return std::nullopt;
}
/// Rules 3.8d. A stale image of which only a part is sampled: it holds every byte of that part, so a Take would bring nothing. Kept by the number, as an output's part (3.8v).
static bool PartHeld(const View& view, const OpView& v) {
    if (v.guessed || PartOf(v.part) == 0) return false;
    const bool stands = view.Holds(PartOf(v.part), 0);
    operating->part_kept_read += stands;
    if (stands && (!Checks() || !SampleClean())) return true;
    Name name;
    u64 version;
    Rows reach;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(v.handle);
        if (!e || e->what != What::Image || !e->gobs) return false;
        name = e->name;
        version = e->version;
        reach = ReadReach(*e, v.part);
    }
    Operating& o = *operating;
    const bool held = The().KeepHolds(name, version, PartOf(v.part), 0, reach);
    if (stands && !held) o.part_wrong += LacksStill(name, reach, [&] { return view.Holds(PartOf(v.part), 0); }).has_value();
    ++(held ? o.part_quiet : o.part_long);
    if (!held || !Checks() || !SampleClean()) return held;
    ++o.part_looked;
    if (const auto at = LacksStill(name, reach, [&] { return The().HoldsAll(name, reach); }); at && o.part_wrong++ < 8)
        LOG_INFO(HW_GPU, "coh_op READ_PART_WRONG picture {}: {:#x} lacks {:#x}", pictures.load(std::memory_order_relaxed), name, *at);
    return true;
}
void OpGather::Add(const OpView& v, const View* view) {
    if (list) return list->push_back(v);
    if (why != LongWay::None) return;
    if (!view || !view->Live()) why = LongWay::Unknown;
    else if (v.writes && !view->Alone()) {
        // It is the only holder of the part it writes, and nothing has changed since that was looked at (3.7l). What the rest of it lacks does not matter.
        const u64 a = v.begin < v.end ? v.begin : PartOf(v.part), b = v.begin < v.end ? v.end : 0;
        ++operating->part_asked;
        operating->writes.push_back(v);
        if (!view->Sole(a, b)) ++operating->asks_hold; // (OpQuiet asks, if all the rest is quiet)
        else if (++operating->part_kept; Checks() && SampleClean()) LookAtPart(v, *view, a, b);
        return;
    }
    if (why != LongWay::None) return; // (nobody can name the view: there may be none)
    if (v.writes) operating->writes.push_back(v);
    // Every output could be a sure write. Even a kept buffer range does not clear a stale flag (3.7h).
    if (v.writes && !view->Clean()) why = LongWay::StaleAlone;
    else if (!v.writes && !view->Clean() && !view->Kept(v.begin, v.end) &&
             (v.begin == v.end ? !GuessGetsNothing(v, *view) && !PartHeld(*view, v) : !MarkedAgain(*view, v))) why = v.begin == v.end ? LongWay::Image : LongWay::Buffer;
    else if (Checks() && (v.writes || v.begin != v.end || view->Clean()) && SampleClean()) { // (not a guess or a part: the rest of the image may lack bytes)
        // Same byte check and stripe recheck as for a long Take. Never inspect a placement without its lock.
        Want w{};
        {
            std::scoped_lock lock{names_mutex};
            const Entry* const e = Find(v.handle);
            if (!e) return void(why = LongWay::Unknown);
            w.view = e->name;
            w.writes = v.writes;
            w.reach = v.begin == v.end ? Places(e->shows) : Within(*e, v.begin, v.end);
        }
        LookAtClean(w, view, v.begin, v.end);
    }
}

/// 3.8a. Reads are quiet, and outputs that are neither alone nor proved are there: does each hold every byte of the part it can write? A view may be read
/// too, as in the silent way: a quiet read lacks nothing, so there is still nothing to take. They are busy from
/// before the look until the acceptance, or until the operation is dropped (OpWanted of the next one): else another thread could forget one, and its
/// drawing would be lost. A store that comes in between strikes it, and W3 leaves memory the newest.
static LongWay HoldTheirParts() {
    Operating& o = *operating;
    auto& reaches = o.brief_reaches;
    reaches.clear();
    reaches.reserve(o.writes.size()); // (they do not move from here on)
    Lent<Output> outputs;
    Lent<Name> held;
    struct Ask {
        size_t output;
        u64 version, a, b; ///< As in Wait
    };
    Lent<Ask> ask;
    {
        std::scoped_lock lock{names_mutex};
        for (const OpView& v : o.writes) {
            const auto* const map = v.begin < v.end ? MapOf(v.handle, true) : nullptr;
            Entry* const e = map ? nullptr : Find(v.handle);
            if (!map && !e) return LongWay::Unknown;
            const Name name = map ? map->name : e->name;
            const bool range = v.begin < v.end;
            const auto& reach = reaches.emplace_back(map ? Rows{Within(*map, v.begin, v.end)} : range ? Rows{Within(*e, v.begin, v.end)} : RowsOf(*e, v.part, false));
            if (reach.empty()) continue;
            if (!The().Alone(name)) {
                const bool named = !range || SizeOf(reach) == v.end - v.begin; // (a hole in it: the interval says more than was looked at)
                ask.push_back({outputs.size(), map ? map->version : e->version, !named ? 0 : range ? v.begin : PartOf(v.part), named && range ? v.end : 0});
                held.push_back(name);
            }
            outputs.push_back({name, reach, false});
        }
    }
    if (outputs.size() > 1 && !Operation::Overlaps(outputs).empty()) return LongWay::Overlap;
    if (o.brief_plant != 2) The().JoinOperation(held);
    for (const Ask& q : ask) { // (behind JoinOperation: nobody can forget it any more)
        const Output& output = outputs[q.output];
        if (o.brief_plant == 1) continue;
        if (const View view = The().Borrow(output.view); (q.a || q.b) && view.At(output.view, q.version) && view.Holds(q.a, q.b)) {
            ++o.holds_kept;
            if (!Checks() || !SampleClean()) continue;
            ++o.holds_looked;
            const auto at = LacksStill(output.view, output.reach, [&] { return view.Holds(q.a, q.b); });
            if (!at) continue;
            if (o.holds_wrong++ < 8) LOG_INFO(HW_GPU, "coh_op HOLDS_WRONG picture {}: {:#x} lacks {:#x}", pictures.load(std::memory_order_relaxed), output.view, *at);
            The().ForgetHolds(output.view);
        } else if (++o.holds_walked; The().KeepHolds(output.view, q.version, q.a, q.b, output.reach)) {
            continue;
        }
        The().EndOperation();
        return LongWay::Lacks;
    }
    o.brief_held += ask.size(), o.brief_other += outputs.size() - ask.size();
    return LongWay::None;
}

#ifdef NX2_COH_DIAG
static void CountOther(std::span<const OpView> writes, bool clear);
#else
static void CountOther(std::span<const OpView>, bool) {}
#endif
void OpGather::Window() {
    operating->window = true;
}
bool OpQuiet(LongWay why) noexcept {
    Operating& o = *operating;
    if (!Coh::g_op.open || !waiting.empty()) why = LongWay::Other;
    // Rules 3.8c. Memory holds every byte of the window from the bind to the acceptance: a view that is alone or proved on what it writes cannot lie there. One that shares its
    // bytes with somebody can: it stays with the long way.
    if (why == LongWay::None && o.window && o.asks_hold != 0) why = LongWay::Other;
    const bool asks = why == LongWay::None && o.asks_hold != 0;
    if (asks) CountOther(o.writes, false), why = HoldTheirParts();
    ++o.door[static_cast<size_t>(why)];
    o.shared_now = asks; // (behind its write it may be the only holder again: KeepParts)
    if (why != LongWay::None) return false;
    o.guessed_newer += o.guess_elsewhere; // (the long way counts its own)
    o.gen = Coh::g_op.gen;
    o.open = true;
    o.brief = asks;
    o.silent = !asks;
    o.window_silent += o.window;
    o.brief_ways += asks;
    o.own = o.uncertain = o.due = false;
    return true;
}
bool OpBoundStands(u64 stamp, bool draw, bool& walk) noexcept {
    walk = false;
    if (!operating) return false;
    using Door = BoundProofs::Door;
    const Door door = bound_proofs.Ask(stamp, draw);
    if constexpr (Counting) {
        Operating& o = *operating;
        ++o.bound_doors[static_cast<size_t>(door)];
        o.bound_views += bound_proofs.Views();
#ifdef NX2_COH_DIAG
        const u64 all = Book::any_loss.load(std::memory_order_relaxed);
        o.bound_any_loss += std::exchange(o.bound_last_loss, all) != all;
#endif
        walk = door == Door::Stands && Checks() && o.bound_doors[0] % 256 == 1;
    }
    return door == Door::Stands || (door == Door::Moved && Planted(Fault::OpBound) && (walk = true));
}
bool OpBoundWalked(u64 stamp, bool draw, LongWay why) noexcept {
    Operating& o = *operating;
    ++o.bound_walked;
    if (why == LongWay::None) return false;
    // (a store of the game may have come between the two: then the number says so by now, or as soon as it is through)
    for (u32 i = 0; i < 64 && bound_proofs.Ask(stamp, draw) == BoundProofs::Door::Stands; ++i) std::this_thread::yield();
    if (bound_proofs.Ask(stamp, draw) != BoundProofs::Door::Stands) {
        Found(Fault::OpBound); // (or it is the planted one)
        return true;
    }
    if (o.bound_wrong++ < 8) LOG_INFO(HW_GPU, "coh_op BOUND_WRONG picture {}: every number stands, the walk says {}", pictures.load(std::memory_order_relaxed), static_cast<u32>(why));
    return true;
}
#ifdef NX2_COH_DIAG
/// The rows an image has in [lo, hi): the commonest length of a row with the commonest way to the next one. `pitch` 0: no two alike, it lies there in one piece.
struct Period {
    u64 at{}, row{}, pitch{};
    s32 block{};
};
static Period PeriodOf(std::span<const Part> parts, s32 block, u64 lo, u64 hi) {
    std::map<std::pair<u64, u64>, std::pair<u32, u64>> alike; // (row, pitch): how often, the first one's place
    Period p{.block = block};
    for (size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].hi <= lo || parts[i].lo >= hi) continue;
        if (!p.row) p.at = parts[i].lo, p.row = parts[i].hi - parts[i].lo;
        if (i + 1 < parts.size() && parts[i + 1].lo < hi && parts[i + 1].lo > parts[i].lo) {
            auto& [times, at] = alike[{parts[i + 1].hi - parts[i + 1].lo, parts[i + 1].lo - parts[i].lo}];
            if (times++ == 0) at = parts[i + 1].lo;
        }
    }
    const auto most = std::ranges::max_element(alike, {}, [](const auto& x) { return x.second.first; });
    if (most != alike.end() && most->second.first > 1) p.at = most->second.second, p.row = most->first.first, p.pitch = most->first.second;
    return p;
}
/// Whether two targets that take turns at one place say the same of every period there: what the book's list of bands stands or falls with.
struct Others {
    enum Who : u8 { OfMemory, OfSave, OfBuffer, OfImage, Nobody };
    enum Fit : u8 { OnePiece, Equal, Multiple, Shifted, Never };
    std::mutex mutex; ///< Over all of it: the report may come from another thread
    u64 asked[2]{}, looked[2]{}, who[2][5]{}, fits[2][5]{}, met[2]{}, most[2]{}, full{};
    std::map<std::array<u64, 7>, u64> pairs; ///< Row, pitch, block of the target and of the other image, Fit: how often
};
static Others others;
/// Who else has the bytes of a clear or a draw into a target that is not the only holder there: the first holder besides the target, by kind; and with
/// the first image among them both periods. One in 16, in the diagnosis form. `met`: the pieces of the list on the part it writes, a packed row as one of its own.
static void CountOther(std::span<const OpView> writes, bool clear) {
    {
        std::scoped_lock lock{others.mutex};
        if ((others.asked[clear]++ & 15) != 0) return;
    }
    Name name{};
    s32 block{};
    Rows reach;
    {
        std::scoped_lock lock{names_mutex};
        for (const OpView& v : writes) {
            Entry* const e = v.begin < v.end ? nullptr : Find(v.handle);
            if (!e || e->what != What::Image) continue;
            if (const View view = The().Borrow(e->name); view.Alone() || view.Sole(PartOf(v.part), 0)) continue;
            name = e->name, block = e->block;
            reach = RowsOf(*e, v.part, false);
            break;
        }
    }
    if (reach.empty()) return;
    std::vector<Book::Piece> pieces;
    u64 met = 0;
    std::optional<Key> first, image;
    for (const Part& p : reach) {
        The().Look(p.lo, p.hi, pieces, ~size_t{0});
        met += pieces.size();
        for (auto q = pieces.begin(); !image && q != pieces.end(); ++q) for (const Key k : q->what.hold) {
            if (Book::NameOf(k) == name && !Book::IsSave(k)) continue;
            if (!first) first = k;
            if (!image && k != Memory && !Book::IsSave(k) && The().KindOf(Book::NameOf(k)) == Kind::Image) image = k;
        }
    }
    const auto who = !first ? Others::Nobody : *first == Memory ? Others::OfMemory : Book::IsSave(*first) ? Others::OfSave : The().KindOf(Book::NameOf(*first)) == Kind::Image ? Others::OfImage : Others::OfBuffer;
    const auto [lo, hi] = std::pair{std::ranges::min(reach, {}, &Part::lo).lo, std::ranges::max(reach, {}, &Part::hi).hi};
    Period mine = PeriodOf(reach, block, lo, hi), its;
    if (image) {
        std::scoped_lock lock{names_mutex};
        const auto it = by_name.find(Book::NameOf(*image));
        if (Entry* const e = it == by_name.end() ? nullptr : Find(it->second)) its = PeriodOf(RowsOf(*e, {}, false), e->block, lo, hi);
    }
    std::scoped_lock lock{others.mutex};
    ++others.looked[clear], ++others.who[clear][who];
    others.met[clear] += met;
    others.most[clear] = (std::max)(others.most[clear], met);
    if (!its.row) return;
    const u64 less = (std::min)(mine.pitch, its.pitch), more = (std::max)(mine.pitch, its.pitch);
    const auto fit = less == 0 ? Others::OnePiece : more % less ? Others::Never : (mine.at > its.at ? mine.at - its.at : its.at - mine.at) % less ? Others::Shifted : more == less ? Others::Equal : Others::Multiple;
    ++others.fits[clear][fit];
    const std::array<u64, 7> pair{mine.row, mine.pitch, static_cast<u64>(mine.block + 1), its.row, its.pitch, static_cast<u64>(its.block + 1), fit};
    if (others.pairs.size() < 1024 || others.pairs.contains(pair)) ++others.pairs[pair];
    else ++others.full;
}
static void ReportOthers() {
    std::scoped_lock lock{others.mutex};
    static constexpr std::array Fits{"one_piece", "equal", "multiple", "shifted", "never"};
    std::string text;
    for (const u32 clear : {1u, 0u}) {
        const auto &w = others.who[clear], &f = others.fits[clear];
        const u64 n = others.looked[clear];
        text += fmt::format("{} asked={} looked={} memory={} save={} buffer={} image={} nobody={}; periods one_piece={} equal={} multiple={} shifted={} never={}; pieces a walk={:.1f} longest={}; ", clear ? "clears" : "draws", others.asked[clear], n,
                            w[0], w[1], w[2], w[3], w[4], f[0], f[1], f[2], f[3], f[4], n ? static_cast<double>(others.met[clear]) / static_cast<double>(n) : 0.0, others.most[clear]);
    }
    std::vector<std::pair<u64, std::array<u64, 7>>> pairs;
    for (const auto& [pair, times] : others.pairs) pairs.push_back({times, pair});
    std::ranges::sort(pairs, std::greater{});
    text += fmt::format("kinds of pairs={} left out={}; target row/pitch/block in GOBs over the other's:", pairs.size(), others.full);
    const auto gobs = [](u64 block) { return block ? u64{1} << (block - 1) : 0; };
    for (size_t i = 0; i < pairs.size() && i < 12; ++i) {
        const auto& p = pairs[i].second;
        text += fmt::format(" {}/{}/{} over {}/{}/{} {} x{},", p[0], p[1], gobs(p[2]), p[3], p[4], gobs(p[5]), Fits[p[6]], pairs[i].first);
    }
    LOG_INFO(HW_GPU, "coh_book other holder: {}", text);
}
#endif
void OpQuietClear(LongWay why) noexcept {
    Operating& o = *operating;
    // Not the short way (3.8a): its acceptance speaks for the whole part, a clear only for its rectangle.
    if (why == LongWay::None && o.asks_hold != 0) {
        why = LongWay::Shared;
        CountOther(o.writes, true);
    }
    if (o.writes.empty()) why = LongWay::Unknown;
    if (why == LongWay::None && OpQuiet(why)) return void(++decided.clears_quiet);
    ++(why == LongWay::Shared ? decided.clears_shared : why == LongWay::StaleAlone ? decided.clears_stale : decided.clears_other);
}
bool QuietUnderWay() noexcept {
    return BookDoor::decide && pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self()) &&
           operating && operating->silent && operating->UnderWay();
}

#ifdef NX2_COH_DIAG
/// Who wants the bytes of a report whose save is still due: nobody can bring them, so the reader sees what its copy has. Has the chip
/// copied the value into that very buffer before (ReportCopies; the book is not told)? Recorder only.
struct ReportReader {
    u64 times{}, copied{}, elsewhere{}, known{}, begin{}, end{}, device{}, size{};
};
static std::map<std::tuple<u8, bool, bool, u16, u64, u64>, ReportReader> report_readers;
static u64 report_readers_more = 0;
static u64 op_first = 0, op_fragment = 0;
void OpPrograms(u64 first, u64 fragment) noexcept {
    op_first = first, op_fragment = fragment;
}
static std::string TextOf(const decltype(report_readers)::value_type& r) {
    constexpr std::array kinds{"vertex", "index", "indirect", "uniform", "storage", "texel", "none"};
    const auto& [kind, writes, guessed, at, first, fragment] = r.first;
    const ReportReader& n = r.second;
    return fmt::format("{}{}{} stage {} binding {} programs {:016x} {:016x}: times={} the chip had copied the value into it={}, into another={}, value known to us={}; last [{:#x},{:#x}) report at +{:#x} size {}", writes ? "WRITES " : "",
                       kinds[kind], guessed ? " guessed" : "", at >> 8, at & 0xff, first, fragment, n.times, n.copied, n.elsewhere, n.known, n.begin, n.end, n.device - n.begin, n.size);
}
static void NameReportReaders(std::span<const OpView> views, std::span<const Move> refused) {
    for (const Move& m : refused) {
        if (The().KindOf(Book::NameOf(m.from)) != Kind::Query) continue;
        OpSide side{};
        u64 end = m.hi;
        Name copied = 0;
        bool known = false;
        {
            std::scoped_lock lock{names_mutex};
            if (!SideOf(m.to, m.lo, end, side)) continue;
            Shelf& shelf = ShelfOf(m.lo);
            const std::scoped_lock held{shelf.mutex};
            if (const auto it = shelf.reports.find(m.lo); it != shelf.reports.end()) {
                if (const Waiting* const w = it->second.Find(Book::NameOf(m.from), &Waiting::report)) copied = w->copied, known = w->id & 1;
            }
        }
        for (const OpView& v : views) {
            if (v.handle != side.handle || v.begin >= v.end || side.device < v.begin || side.device >= v.end) continue;
            const std::tuple key{static_cast<u8>(v.kind), v.writes, v.guessed, v.at, op_first, op_fragment};
            const bool fresh = !report_readers.contains(key);
            if (fresh && report_readers.size() == 16) {
                ++report_readers_more;
                continue;
            }
            ReportReader& r = report_readers[key];
            ++r.times;
            r.copied += copied == Book::NameOf(m.to);
            r.elsewhere += copied && copied != Book::NameOf(m.to);
            r.known += known;
            r.begin = v.begin, r.end = v.end, r.device = side.device, r.size = m.hi - m.lo;
            if (fresh) LOG_INFO(HW_GPU, "coh_op reads a report, picture {}: {}", pictures.load(std::memory_order_relaxed), TextOf(*report_readers.find(key)));
        }
    }
}
#endif

void Operate(std::span<const OpView> views, OpCarrier& carrier, bool own) noexcept try {
    if (!operating || !running.load(std::memory_order_relaxed)) return;
    Operating& o = *operating;
    const u64 start = Counting ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    Lent<Want> wants;
    Lent<u32> order;
    wants.reserve(views.size());
    order.reserve(views.size());
    {
        std::scoped_lock lock{names_mutex};
        for (const OpView& v : views) {
            const auto* const map = v.begin < v.end ? MapOf(v.handle, true) : nullptr;
            Entry* const e = map ? nullptr : Find(v.handle);
            if (!map && !e) {
                ++o.unknown_view;
                continue;
            }
            const Name name = map ? map->name : e->name;
            std::vector<Part> reach;
            o.whole_outputs += v.writes && !v.in_part && e && e->gobs && !e->gobs->empty() && (e->gobs->back().level | e->gobs->back().layer) != 0;
            const bool in_part = v.in_part && e && e->gobs; // (W2 on a part, 3.7q. Without the list of its GOBs Reached names all of it)
            if (map) {
                reach = Within(*map, v.begin, v.end);
            } else if (v.begin != v.end) {
                reach = Within(*e, v.begin, v.end);
            } else if (!v.writes && PartOf(v.part) != 0 && e->what == What::Image) {
                reach = ReadReach(*e, v.part).List();
            } else if (in_part) {
                reach = RowsOf(*e, v.part, false).List();
                ++o.parts_covered;
            } else {
                reach = e->what == What::Image ? RowsOf(*e, {}, false).List() : Places(e->shows);
            }
            // A binding may stay bound for many draws without TakeMemory. Prime its next look here.
            if (o.all && !v.writes && map && !map->twice && !map->view.Clean() && !map->view.Kept(v.begin, v.end)) {
                ++o.long_asked;
                o.long_kept += The().KeepMarked(name, map->version, v.begin, v.end, reach, &o.mark_loss);
            }
            // One view bound twice is one want, else its second Take would name bytes its first one brings.
            const auto same = std::ranges::find_if(wants, [&](const Want& w) { return w.view == name && w.writes == v.writes && w.guessed == v.guessed && w.reach == reach; });
            if (reach.empty() || same != wants.end()) continue;
            wants.push_back({name, std::move(reach), v.writes, v.covers && in_part == v.in_part, v.guessed});
            order.push_back(v.order);
        }
    }
    const bool clean = std::ranges::all_of(wants, [](const Want& w) { return The().Clean(w.view); });
    if (Checks()) {
        for (const Want& w : wants) if (The().Clean(w.view) && SampleClean()) LookAtClean(w);
    }
    if (clean && !o.all) return LookAgreed(wants, carrier);
    // An output that is written whole gets nothing, whatever it lacks, and is the holder at the acceptance (W2): the operation is taken for it.
    const bool proven = std::ranges::any_of(wants, [](const Want& w) { return w.covers && !The().Clean(w.view); });
    const auto take = [&] {
        Lent<size_t> writes;
        for (size_t i = 0; i < wants.size(); ++i) {
            if (wants[i].writes) writes.push_back(i);
        }
        std::ranges::stable_sort(writes, {}, [&](size_t i) { return order[i]; });
        for (const size_t i : writes) {
            o.outputs.push_back(std::move(wants[i]));
        }
        KeepForMerge(carrier);
        o.open = true;
        o.uncertain = false;
        o.gen = Coh::g_op.gen;
        o.own = own;
        o.due = false;
        o.proven += proven;
    };
    const auto join = [&] { // (in one hold: a lock for each view would meet the stores of the game at each of them)
        Lent<Name> views;
        views.reserve(wants.size());
        for (const Want& w : wants) views.push_back(w.view);
        The().JoinOperation(views);
    };
    // (nothing to bring. Taken all the same: at the acceptance a store that came meanwhile keeps its bytes, and outputs may lie over each other)
    const auto take_as_it_is = [&] {
        join();
        LookAgreed(wants, carrier);
        take();
    };
    if (clean) return take_as_it_is();
    // T 2: the pages of what they lack are closed first; where nothing is lacking nothing is read. (A store that comes between this and the Take
    // can make them lack more, on another page: that one is asked for before the recording, as all are.)
    const GateSettles settles{[&](u64 at, u64 size, s32 delta) { carrier.Count(at, size, delta); }};
    Lent<std::pair<u64, u64>> ranges; // (device)
    Lent<u64> pages;                  // (of the backing)
    bool lacking = false;
    for (const Want& w : wants) {
        if (w.covers || The().Clean(w.view)) continue;
        lacking |= LacksWhere(w, ranges, pages);
    }
    if (!lacking) { // (or nobody has it)
        if (proven) {
            join();
            return take();
        }
        ++o.empty;
        if (o.all) return take_as_it_is();
        LookAgreed(wants, carrier);
        if (++o.tries >= MostTries) o.due = false;
        return;
    }
    CloseFor(ranges, settles.count, o.all); // (nobody else counts a page when the book decides)
    if (!AskGate(pages, carrier) && !o.all) { // (the book decides: a page that is open all the same has only memory in the book. It is struck again below)
        ++o.open_before;
        return;
    }
    // Where a page is open all the same, a store of the game comes unseen: nobody may hold it beside memory.
    const auto strike_open = [&] {
        for (const auto& [lo, hi] : ranges) StrikeOpen(lo / PageSize * PageSize, (hi + PageSize - 1) / PageSize * PageSize, o.open_bytes);
    };
    // Every view is busy before the first Take, clean ones too: nobody forgets one of them for another's sake.
    join();
    LookBefore(wants);
    o.now.Take(The(), wants);
    WidenBuffers(wants, carrier);
    if (o.now.Plan().empty()) {
        if (proven || o.all) return strike_open(), take();
        ++o.empty;
        LookAgreed(wants, carrier);
        o.now.End(The());
        if (++o.tries >= MostTries) o.due = false;
        return;
    }
    o.most_moves = (std::max<u64>)(o.most_moves, o.now.Plan().size());
    if (Operating::Look& look = o.look; !look.before.empty()) {
        const auto into = std::ranges::find_if(o.now.Plan(), [&](const Move& m) { return Book::NameOf(m.to) == look.view; });
        if (into != o.now.Plan().end()) {
            std::unique_lock lock{names_mutex};
            u64 end = into->hi;
            const bool there = SideOf(into->to, into->lo, end, look.side);
            lock.unlock();
            look.on = there && BeforeMoves(carrier, look.side, o.now.Plan());
            o.look_no_room += !look.on;
        }
    }
    // (the holder a planned part comes from can be refused twice: then nobody else is left, and the third plan is empty)
    o.page_open = false;
    o.left.clear();
    for (std::vector<Move> no = CarryOut(o.now.Plan(), carrier); !no.empty(); no = CarryOut(o.now.Plan(), carrier)) {
        if (o.page_open) break;
#ifdef NX2_COH_DIAG
        NameReportReaders(views, no);
#endif
        o.now.Again(The(), no);
    }
    o.now.Leave(The(), o.left);
    if (o.page_open) { // (what an earlier batch brought stays valid)
        ++o.open_between;
        o.now.Abandon(The(), o.now.Plan());
        o.look.on = false;
        strike_open();
        o.now.End(The());
        o.beside_memory.clear();
        return;
    }
    o.now.Recorded(); // N: a later exception must not withdraw a completed repair
    LookAfter(carrier);
    if (!o.beside_memory.empty()) {
        CloseFor(o.beside_memory, settles.count, true);
        o.beside_memory.clear();
    }
    strike_open();
    take();
    ++o.samples;
    const u64 ns = Counting ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start : 0;
    o.ns += ns;
    o.most_ns = (std::max)(o.most_ns, ns);
} catch (...) {
    // What was planned and maybe not made goes out of the book again: the views lack it still, and the next operation asks for it.
    ++seen.sample_full;
    if (!operating) return;
    ++operating->thrown;
    // Rollback itself makes no copy of the plan: an allocation may have failed.
    operating->now.Abandon(The(), operating->now.Plan());
    operating->now.End(The());
    operating->open = false;
}

/// M, for each piece that was kept: who still held it when the last one became the holder. The pieces were cut where the holders differed
/// (KeepForMerge), and a store since then strikes all of them together: so what is left of a piece has the same members everywhere. Where
/// it has not, the piece is not merged (`uneven`, 0 expected).
static bool MembersOf(const MergeMembers& members) {
    Operating& o = *operating;
    if (members.overflow) {
        ++o.merge_refused;
        o.merges.clear();
        return false;
    }
    bool any = false;
    for (OpMerge& m : o.merges) {
        const auto of = [&](Key key) {
            u64 bytes = 0;
            for (const auto& member : members.all) {
                if (member.key == key && member.lo < m.place + m.size && m.place < member.hi) bytes += (std::min)(member.hi, m.place + m.size) - (std::max)(member.lo, m.place);
            }
            return bytes;
        };
        u64 left = 0;
        bool even = true;
        for (auto& output : m.outputs) {
            const u64 bytes = of(output.side.key);
            output.counts = bytes != 0;
            any |= bytes != 0;
            if (output.covers) continue; // (where a store struck the others it is the holder alone, and has its own bytes)
            even &= bytes == 0 || left == 0 || bytes == left;
            left = (std::max)(left, bytes);
        }
        if (!even) {
            ++o.merge_uneven;
            for (auto& output : m.outputs) output.counts = false;
        }
    }
    return any;
}
/// The operation under way is accepted. If it was taken with all of its outputs, the book hears it by the rules (W2, W3, W4, F), and
/// nothing is lost. False: nobody carried it out, the old rules' way.
/// Behind a long way that was long because an output is not `alone`: the next one into the same part may be quiet (3.7l).
static void KeepParts() {
    Operating& o = *operating;
    if (!pthread_equal(recorder_thread.load(std::memory_order_relaxed), pthread_self()) || !std::exchange(o.shared_now, false)) return;
    const u64 from = Counting ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    for (const Wait& w : waiting) {
        if ((!w.a && !w.b) || The().Alone(w.name)) continue;
        // The Takes have run for every target. Do not prove the same part sole again for the sake of a shared neighbour:
        // a Take can spoil Sole without spoiling Holds, so Sole is what is asked.
        if (const View view = The().Borrow(w.name); view.At(w.name, w.version) && view.Sole(w.a, w.b)) {
            ++o.part_stands;
            continue;
        }
        ++o.part_looks;
        o.part_sole += (!w.b || SizeOf(w.places) == w.b - w.a) && The().KeepSole(w.name, w.version, w.a, w.b, w.places);
    }
    if (Counting) o.part_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - from;
}
/// The short way's acceptance: W3 for each, and nobody is busy any more, in one hold. False: it is no short one.
static bool ShortAccepted(std::span<const Output> outputs) {
    if (!operating || !operating->brief || !operating->UnderWay()) return false;
    Operating& o = *operating;
    o.open = o.brief = false;
    ++o.accepted;
    ++o.brief_accepted;
    if constexpr (Counting) for (const OpView& v : o.writes) {
        if (v.order <= 1U << 20) continue; // (TextureCache::GatherForBook: the attachments come behind it)
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(v.handle);
        if (e && std::ranges::none_of(waiting, [&](const Wait& w) { return w.name == e->name; })) ++o.bound_only[v.part.format >= static_cast<u32>(VideoCore::Surface::PixelFormat::MaxColorFormat)];
    }
    o.now.End(The(), The().Accepted(outputs, true, nullptr, true));
    return true;
}
static bool OpAccepted(std::span<const Output> outputs) {
    if (!operating || !operating->UnderWay()) return false;
    Operating& o = *operating;
    o.open = false;
    ++o.accepted;
    // Each output has to be one that was taken, in the order of writing.
    std::vector<Output> sorted;
    std::vector<std::pair<size_t, const Output*>> found;
    bool proved = false;
    for (const Output& w : outputs) {
        const auto want = std::ranges::find_if(o.outputs, [&](const Want& t) {
            if (t.view != w.view) return false;
            if (std::ranges::equal(w.reach, t.reach)) {
                ++o.reach_equal;
                return true;
            }
            // Device or image offset order need not be physical order, even within one edge.
            ++o.reach_full;
            return std::ranges::all_of(w.reach, [&](const Part& p) {
                return std::ranges::any_of(t.reach, [&](const Part& q) { return q.edge == p.edge && q.lo <= p.lo && p.hi <= q.hi; });
            });
        });
        if (want == o.outputs.end()) break;
        found.emplace_back(want - o.outputs.begin(), &w);
        proved |= want->covers;
    }
    // (it was not brought because it would be written whole: if that is not certain any more, nobody can say what is in it)
    if (proved && o.uncertain) ++o.uncertain_ops;
    const bool good = !(proved && o.uncertain) && found.size() == outputs.size() && (o.merge_ready || Operation::Overlaps(outputs).empty());
    bool ended = false;
    if (good) {
        std::ranges::stable_sort(found, {}, &std::pair<size_t, const Output*>::first);
        for (const auto& [at, w] : found) {
            sorted.push_back(*w);
            sorted.back().covers |= o.outputs[at].covers;
        }
        std::optional<MergeMembers> members;
        if (!o.merges.empty()) members.emplace();
        ended = o.now.Accept(The(), sorted, members ? &*members : nullptr);
        o.merge_due = members && MembersOf(*members);
    }
    o.accepted_unserved += !good;
    o.now.End(The(), ended);
    return good;
}
static bool OperationUnderWay() noexcept {
    return operating && operating->UnderWay();
}
bool OpOn() noexcept {
    return operating != nullptr && running.load(std::memory_order_relaxed);
}
void ClearSpans(u64 handle, bool known, std::span<const std::pair<u64, u64>> spans) noexcept try {
    if (!OpOn()) return;
    std::scoped_lock lock{names_mutex};
    Entry* const e = Find(handle);
    if (!e) return;
    e->cleared.reset();
    if (known) e->cleared.emplace(spans.begin(), spans.end());
} catch (...) {
    ++seen.sample_full;
}
bool OpHasMerge() noexcept {
    return operating && operating->merge_due;
}
void OpRecorded(OpCarrier& carrier) noexcept try {
    if (!OpHasMerge()) return;
    Operating& o = *operating;
    o.merge_due = false;
    if (carrier.Merge(o.merges)) {
        ++o.merged;
        return;
    }
    // The last one could not be given what the others wrote. It holds since the acceptance and they are struck: so it stays, by name.
    ++o.merge_failed;
    for (const OpMerge& m : o.merges) o.merge_failed_bytes += m.size;
} catch (...) {
    ++seen.sample_full;
}

namespace { OpCopies copies_door; }
void SetCopies(OpCopies door) noexcept {
    copies_door = std::move(door);
}
void CopyReads(u64 handle, u64 begin, u64 end, u64 target, u64 target_begin, u64 target_end) noexcept {
    if (!OpOn() || !copies_door) return;
    ++operating->copies;
    const std::array views{OpView{.handle = handle, .begin = begin, .end = end}, OpView{.handle = target, .begin = target_begin, .end = target_end, .writes = true}};
    copies_door({views.data(), target ? size_t{2} : size_t{1}});
}
void OpDemand(Demand kind, bool bound, u64 size) noexcept {
    if constexpr (!CohBook::Counting) return;
    if (operating) operating->demand[static_cast<size_t>(kind)][bound].Add(size);
}
void OpLayout(std::string shapes, u64 size, u64 place) {
    if constexpr (!CohBook::Counting) return;
    if (!operating) return;
    auto& layouts = operating->layouts;
    if (layouts.size() >= 64 && !layouts.contains(shapes)) shapes = "other";
    auto& v = layouts[shapes];
    v.Add(size);
    if (v.calls == 1) LOG_INFO(HW_GPU, "coh_op layout first picture={} place={:#x} bytes={} {}", pictures.load(), place, size, shapes);
}
void OpCovered(u64 handle, const char* why) noexcept {
    if (!operating) return;
    if (operating->answers_of != Coh::g_op.gen) operating->answers.clear();
    operating->answers_of = Coh::g_op.gen;
    operating->answers.emplace_back(handle, why);
    if constexpr (!Counting) return;
    if (why) ++operating->uncovered[why];
    else ++operating->covered;
}
void OpLeft(Demand kind, Today today, u64 size) noexcept {
    if constexpr (!CohBook::Counting) return;
    if (operating) operating->left_by[static_cast<size_t>(kind)][static_cast<size_t>(today)].Add(size);
}
const char* OpCovers(u64 handle) noexcept {
    if (!operating || operating->answers_of != Coh::g_op.gen) return "not_asked";
    const auto it = std::ranges::find(operating->answers, handle, &std::pair<u64, const char*>::first);
    return it == operating->answers.end() ? "not_asked" : it->second;
}
void OpUncertain() noexcept {
    if (operating) operating->uncertain = true;
}
void OpNamed(bool guessed, bool word, u64 spared) noexcept {
    if constexpr (!CohBook::Counting) return;
    if (!operating) return;
    operating->guesses += guessed;
    operating->guesses_named += guessed && word;
    operating->spared += spared;
}
#ifdef NX2_COH_DIAG
/// The source of a move holds these bytes no more, but the target does: so nothing newer has come over them. A save that landed between the plan and the permit
/// (LandIn: memory takes its place) says so. Its buffer is freed on the recorder's thread only, never between plan and recording, but not only at the end of a
/// picture: BookSaves::Frame is also called by BookSaves::Finish (a read that waits for a save) and by BookSavesGoOn (a page opened by force). Everything else is named.
static bool SourceLanded(const OpRun& run, const Book::Piece& p) {
    Operating& o = *operating;
    if (Book::IsSave(run.from.key) && p.what.hold.Has(Memory)) {
        o.permit_landed += p.hi - p.lo;
        return true;
    }
    if (o.permit_gone_told++ < 16) {
        constexpr std::array kinds{"memory", "an image", "a buffer", "a save"};
        const auto kind = [&](const OpSide& side) { return static_cast<size_t>(side.kind) < kinds.size() ? kinds[static_cast<size_t>(side.kind)] : "?"; };
        std::string holders;
        for (const Key k : p.what.hold) holders += fmt::format(" {}#{:#x}", k == Memory ? "memory" : Book::IsSave(k) ? "save" : k == run.to.key ? "the target" : k == run.from.key ? "the source" : "view", k);
        const Kind now = Book::IsSave(run.from.key) ? Kind::Save : The().KindOf(Book::NameOf(run.from.key));
        LOG_INFO(HW_GPU, "coh_op SOURCE_GONE picture {}: [{:#x},{:#x}) of {} {:#x} at device {:#x} ({}), into {} {:#x} at device {:#x}; holders now:{} (saves due={}); what lay there: {}", pictures.load(std::memory_order_relaxed), p.lo, p.hi,
                 kind(run.from), run.from.handle, run.from.device, now == Kind::Count ? "its entry has ended" : now == Kind::Save ? "a save that has ended without landing here" : "its entry lives, the bytes were taken from it",
                 kind(run.to), run.to.handle, run.to.device, holders, p.what.due.size(), History(p.lo, p.hi));
    }
    return false;
}
#endif
void OpPermit(std::span<const OpStaged> runs) noexcept try {
    Operating& o = *operating;
    std::vector<Book::Piece> pieces;
    for (const auto& [run, bytes] : runs) {
        if (!bytes && !Checks()) continue; // (it comes from another view: nothing is brought up to date here, the look only feeds the counters)
        for (u64 lo = run.place, end = run.place + run.size; lo < end;) {
            const u64 hi = (std::min)(end, (lo / PageSize + 1) * PageSize);
            const u64 at = std::exchange(lo, hi), size = hi - at;
            o.permits += size;
            const Stripes stripe{at, size};
            if (!stripe) {
                o.permit_busy += size; // (a store or a landing is under way there: it tells the book itself)
                continue;
            }
            if (Counting) The().Look(at, hi, pieces, 256); // (it decides nothing: all of the piece is copied again below)
            for (const Book::Piece& p : pieces) {
                if (!p.what.hold.Has(run.to.key)) {
                    o.permit_struck += p.hi - p.lo;
                    continue;
                }
                if (!bytes) {
#ifdef NX2_COH_DIAG
                    if (!p.what.hold.Has(run.from.key) && !SourceLanded(run, p)) o.permit_gone += p.hi - p.lo;
#endif
                    continue;
                }
                const u8* const now = backing + p.lo;
                const u8* const old = bytes + (p.lo - run.place);
                for (u64 i = 0; i < p.hi - p.lo; ++i) o.permit_untold += now[i] != old[i];
            }
            if (bytes) std::memcpy(bytes + (at - run.place), backing + at, size);
        }
    }
} catch (...) {
    ++seen.sample_full;
}

const u8* OpMemory(u64 place) noexcept {
    return backing + place;
}

/// No lock: the failed renderer must have stopped using guest memory before it is detached.
static void ForgetPreparation() noexcept {
    active = nullptr;
    backing = nullptr;
    backing_size = 0;
    std::free(std::exchange(gate.device, nullptr));
    std::free(std::exchange(gate.since, nullptr));
    world.reset();
}

void PrepareStart() {
    if (started) throw std::runtime_error{"the central book starts once per process; start the app again for another game"};
    if (!world) MemoryTold(true); // host caller, or retry after a refused start
    if (const u64 bytes = world->MissingMarkBytes()) {
        world.reset(); // never published: the next attempt makes both tables anew
        throw std::runtime_error{fmt::format("central book: could not allocate {} bytes for page marks", bytes)};
    }
    if (gate.since) return; // the renderer already checked both before registering its hooks
    const u64 pages = Common::PageGate::g_pages;
    auto* const since = static_cast<std::atomic<u64>*>(std::calloc(GatePages, sizeof(u64)));
    if (!since) throw std::runtime_error{fmt::format("central book: could not allocate {} bytes for gate.since", GatePages * sizeof(u64))};
    auto* const device = static_cast<std::atomic<u32>*>(std::calloc(pages + 1, sizeof(u32)));
    if (!device) {
        std::free(since);
        throw std::runtime_error{fmt::format("central book: could not allocate {} bytes for gate.device", (pages + 1) * sizeof(u32))};
    }
    gate.since = since;
    gate.device = device;
    backing = Common::PageGate::g_backing;
    backing_size = pages * PageSize;
    active = world.get();
}

static void StartOperating() {
    operating = std::make_unique<Operating>();
    if (operating->all) operating->every = 1;
}

static void ReportOperating() {
    if (!operating) return;
    const Operating& o = *operating;
    const Operation::Counts& c = o.now.Read();
    constexpr std::array from{"memory", "image", "buffer", "save"};
    std::string made, refused, never;
    for (size_t i = 0; i < o.made.size(); ++i) {
        for (size_t j = 0; j < 2; ++j) {
            const std::string name = fmt::format("{}>{}", from[i], j ? "buffer" : "image");
            const Volume& v = o.made[i][j];
            if (v.calls) made += fmt::format(" {}={},{}", name, v.calls, v.bytes);
            else never += " " + name;
        }
    }
    for (const auto& [shapes, v] : o.layouts) {
        LOG_INFO(HW_GPU, "coh_op layout picture={} calls={} bytes={} {}", pictures.load(), v.calls, v.bytes, shapes);
    }
    for (const auto& [why, v] : o.refused) refused += fmt::format(" {}={},{}", why, v.calls, v.bytes);
    LOG_INFO(HW_GPU, "coh_op every={} asked={} samples={} nothing_to_move={} accepted={} unserved={} unknown_view={} ended_pass={} us={} most_us={} most_moves={} batches={} most_batches={}; takes={} clean={} moves={} chained={} second={} dropped={},{} nobody_bytes={} open_bytes={} not_held={} coarse={}",
             o.every, o.asked, o.samples, o.empty, o.accepted, o.accepted_unserved, o.unknown_view, o.ended_pass, o.ns / 1000, o.most_ns / 1000, o.most_moves, o.batches, o.most_batches, c.takes, c.clean, c.moves, c.chained, c.second,
             c.dropped, c.dropped_bytes, c.nobody_bytes, o.open_bytes.load(), o.not_held, o.coarse);
    LOG_INFO(HW_GPU, "coh_op bytes that came from nowhere {}: copies refused, and nobody else had them={} bytes={}", c.dropped ? "WRONG" : c.moves ? "RIGHT" : "NOT_EXERCISED", c.dropped, c.dropped_bytes);
    LOG_INFO(HW_GPU, "coh_op report still due {}: wanted and not brought, one use sees the older value={} bytes={}", c.reports ? "COUNTED" : "NOT_EXERCISED", c.reports, c.report_bytes);
#ifdef NX2_COH_DIAG
    for (const auto& r : report_readers) LOG_INFO(HW_GPU, "coh_op reads a report, in all: {}", TextOf(r));
    LOG_INFO(HW_GPU, "coh_op reads a report: {} kinds of readers, further ones not named={}", report_readers.size(), report_readers_more);
#endif
    LOG_INFO(HW_GPU, "coh_op made (calls,bytes):{}; refused:{}; NOT_EXERCISED:{}", made.empty() ? " none" : made, refused.empty() ? " none" : refused, never.empty() ? " none" : never);
    LOG_INFO(HW_GPU, "coh_op acceptance: reach_equal={} reach_full={}", o.reach_equal, o.reach_full);
    LOG_INFO(HW_GPU, "coh_op outputs over each other, answered by: enclosing ranges={} pieces side by side={}; sorted: something lies over={} too many runs={}",
             Operation::looked.by_ranges, Operation::looked.by_pieces, Operation::looked.over, Operation::looked.many_runs);
    if (o.all) {
        LOG_INFO(HW_GPU, "coh_op marked picture={} long_asked={} long_kept={} second_asked={} second_kept={} no_map={} trimmed={} full={} loss_reset={} one_loss={} one_ranges={} one_same={}",
                 pictures.load(), o.long_asked, o.long_kept, o.second_asked, o.second_kept, o.second_unmapped,
                 o.mark_loss.trimmed, o.mark_loss.full, o.mark_loss.changed, o.mark_loss.once, o.mark_loss.ranges, o.mark_loss.same);
        LOG_INFO(HW_GPU, "coh_op mapping {} picture={}: stood={}; read: first={} other_copy={} left={} moved={}; compared={} wrong={}",
                 o.map_wrong ? "WRONG" : o.map_looked ? "RIGHT" : "NOT_EXERCISED", pictures.load(), o.map_stood, o.map_first, o.map_other, o.map_gone,
                 o.map_moved, o.map_looked, o.map_wrong);
        LOG_INFO(HW_GPU, "coh_op bound {} picture={}: doors that stood={} no binds={} unproved={} moved={} placed={}; views={}; walked all the same={} WRONG={}; doors since whose last one anybody lost a byte={}",
                 o.bound_wrong ? "WRONG" : o.bound_walked ? "RIGHT" : "NOT_EXERCISED", pictures.load(), o.bound_doors[0], o.bound_doors[1], o.bound_doors[2], o.bound_doors[3], o.bound_doors[4],
                 o.bound_views, o.bound_walked, o.bound_wrong, o.bound_any_loss);
        LOG_INFO(HW_GPU, "coh_op sampled parts {} picture={}: by the number={} held={} long way={}; looked at={} WRONG={}; outputs of a part that asked for all of the image={}",
                 o.part_wrong ? "WRONG" : o.part_looked ? "RIGHT" : "NOT_EXERCISED", pictures.load(), o.part_kept_read, o.part_quiet, o.part_long, o.part_looked, o.part_wrong, o.whole_outputs);
        LOG_INFO(HW_GPU, "coh_op parts picture={} output_not_alone={} let_through={} still_proved={} looks={} only_holder={} look_us={}",
                 pictures.load(), o.part_asked, o.part_kept, o.part_stands, o.part_looks, o.part_sole, o.part_ns / 1000);
        const auto& [hits, unknown, image, buffer, shared, stale_alone, copy, other, lacks, overlap] = o.door;
        LOG_INFO(HW_GPU, "coh_op held parts {} picture={}: by the number={} walked={}; looked at={} WRONG={}; bound, but no write told: colour={} depth={}",
                 o.holds_wrong ? "WRONG" : o.holds_looked ? "RIGHT" : "NOT_EXERCISED", pictures.load(), o.holds_kept, o.holds_walked, o.holds_looked, o.holds_wrong,
                 o.bound_only[0], o.bound_only[1]);
        LOG_INFO(HW_GPU, "coh_op short picture={} short_ways={} accepted={}; outputs that hold their part={} alone or proved={}; long all the same: lacks={} overlap={}",
                 pictures.load(), o.brief_ways, o.brief_accepted, o.brief_held, o.brief_other, lacks, overlap);
        LOG_INFO(HW_GPU, "coh_op quiet picture={} hits={} all={} unknown={} stale_image={} unmarked_buffer={} shared={} stale_alone={} copy={} other={} silent_with_window={}",
                 pictures.load(), hits, o.asked, unknown, image, buffer, shared, stale_alone, copy, other, o.window_silent);
    }
    if (o.all) LOG_INFO(HW_GPU, "coh_op decides {}: operations={} accepted without being taken={} pages that stay open={} exceptions={}",
                        o.thrown || o.untaken ? "WRONG" : o.accepted ? "RIGHT" : "NOT_EXERCISED", o.asked, o.untaken, gate.stay_open, o.thrown);
    std::string ways;
    u64 uploads = 0;
    for (size_t way = 0; way < o.uploads.size(); ++way) {
        uploads += o.uploads[way].calls;
        ways += fmt::format(" {}={},{}", upload_ways[way], o.uploads[way].calls, o.uploads[way].bytes);
    }
    LOG_INFO(HW_GPU, "coh_op uploads {} (copies,bytes):{}; others before={}; taken along on the page={},{}; left, a pass would have ended={},{}; planned once more, the later one counts={},{}",
             uploads ? "RIGHT" : "NOT_EXERCISED", ways, o.upload_differed, c.widened, c.widened_bytes, o.refused.contains(WouldEndPass) ? o.refused.at(WouldEndPass).calls : 0, o.refused.contains(WouldEndPass) ? o.refused.at(WouldEndPass).bytes : 0, c.replaced, c.replaced_bytes);
    constexpr std::array kinds{"vertex", "index", "indirect", "uniform", "storage", "texel"};
    std::string demand;
    for (size_t i = 0; i < kinds.size(); ++i) demand += fmt::format(" {}={},{}", kinds[i], o.demand[i][1].calls, o.demand[i][0].calls);
    LOG_INFO(HW_GPU, "coh_op demand of buffers (bound to the copy, to a snapshot or a window):{}; copies of the game={}; only guessed to be read, and newer than memory={} (and where a note answered, one look in 16 times 16={}, answers={}) (images asked at the door: nothing for them={} long way={}); guessed sizes={}, ended by the game's word={}; bytes bound and not asked for={}", demand, o.copies, o.guessed_newer, o.guessed_newer_noted, o.noted_guesses, o.guess_quiet, o.guess_long, o.guesses, o.guesses_named, o.spared);
    std::string uncovered;
    for (const auto& [why, n] : o.uncovered) uncovered += fmt::format(" {}={}", why, n);
    std::string left;
    for (size_t i = 0; i < o.left_by.size(); ++i) {
        const auto& v = o.left_by[i];
        if (v[0].calls + v[1].calls + v[2].calls) left += fmt::format(" {}={},{}|{},{}|{},{}", i < kinds.size() ? kinds[i] : "written", v[0].calls, v[0].bytes, v[1].calls, v[1].bytes, v[2].calls, v[2].bytes);
    }
    LOG_INFO(HW_GPU, "coh_op left (copies,bytes; today's program: knows them older|the chip wrote there|takes the copy for current):{}", left.empty() ? " none" : left);
    LOG_INFO(HW_GPU, "coh_op covers {}: outputs written whole={}, one level of an image that has more={}, operations taken for one={}, not certain any more={}; not proved:{}",
             o.covered ? "RIGHT" : "NOT_EXERCISED", o.covered, o.parts_covered, o.proven, o.uncertain_ops, uncovered);
    LOG_INFO(HW_GPU, "coh_op permit {}: bytes asked again={} struck meanwhile={} page in use={}; UNTOLD={} SOURCE_GONE={} (a save that landed meanwhile, its bytes the same={})",
             o.permit_untold + o.permit_gone ? "WRONG" : !Checks() ? "CHECKS_OFF" : o.permits ? "RIGHT" : "NOT_EXERCISED", o.permits, o.permit_struck, o.permit_busy, o.permit_untold, o.permit_gone, o.permit_landed);
    LOG_INFO(HW_GPU, "coh_op check {}{}: looks={} wrong={} wrong_bytes={} new_bytes={} were_others={} by_another_holder={}; not looked at: raced={} unnamed={} no_room={} nothing_came={} unasked={} given_up={}; bytes that say the same number in another form={}",
             any_plant ? "PLANTED " : "", o.look_wrong ? "WRONG" : o.looks && o.look_differed ? "RIGHT" : "NOT_EXERCISED", o.looks, o.look_wrong, o.look_wrong_bytes, o.look_carried, o.look_differed, o.look_two,
             o.look_raced, o.look_unnamed, o.look_no_room, o.look_nothing, o.look_unasked, o.look_given_up, o.look_form);
    LOG_INFO(HW_GPU, "coh_op holders {} (looks,bytes): memory={},{} image={},{} buffer={},{}; wrong={},{}; views still being written={}, also in a third picture={}",
             o.agreed_wrong ? "WRONG" : o.agreed_looks[0] + o.agreed_looks[1] + o.agreed_looks[2] ? "RIGHT" : "NOT_EXERCISED", o.agreed_looks[0], o.agreed_bytes[0], o.agreed_looks[1], o.agreed_bytes[1],
             o.agreed_looks[2], o.agreed_bytes[2], o.agreed_wrong, o.agreed_wrong_bytes, o.unsteady, o.unsteady_later);
    LOG_INFO(HW_GPU, "coh_op merge {}: places={} bytes={} merged={} refused={} failed={},{} UNEVEN={}; a refused writer holds={},{}, not where who refused wrote too={},{}",
             o.merged ? "RIGHT" : "NOT_EXERCISED", o.overlaps, o.overlap_bytes, o.merged, o.merge_refused, o.merge_failed, o.merge_failed_bytes, o.merge_uneven, c.instead, c.instead_bytes, c.rival, c.rival_bytes);
    if (const Counts b = The().Read(); b.refused_writer || b.instead_changed) {
        LOG_INFO(HW_GPU, "coh_op refused writers settled: bytes={}; pieces whose holders had changed since the refusal={}, of these settled because one of them still held={},{}",
                 b.refused_writer, b.instead_changed, b.instead_by_one, b.instead_by_one_bytes);
    }
    LOG_INFO(HW_GPU, "coh_op outputs all alone {}: operations={}, looked at all the same={} WRONG={}",
             o.alone_wrong ? "WRONG" : o.alone_looked ? "RIGHT" : "NOT_EXERCISED", o.all_alone, o.alone_looked, o.alone_wrong);
    ReportSaves();
#ifdef NX2_COH_DIAG
    const auto& d = BookDropped::check;
    LOG_INFO(HW_GPU, "coh_op dropped {}: indirect records the front read itself={}, dropped (count 0)={} asked={} not_newest={} (memory no holder={}, the chip still writes={}); of those that draw, not_newest={}; plants found={} of {}; writes lost={} unread={}; ns each={}",
             d.not_newest + d.drawn_not_newest || d.plants_found != d.planted || d.lost ? "WRONG" : d.asked && d.planted ? "RIGHT" : "NOT_EXERCISED", d.clean.load(), d.dropped.load(), d.asked.load(),
             d.not_newest.load(), d.by_book.load(), d.by_chip.load(), d.drawn_not_newest.load(), d.plants_found.load(), d.planted.load(), d.lost.load(), d.unread.load(), d.timed_ns / (std::max<u64>)(1, d.timed));
#endif
#ifdef NX2_COH_DIAG
    const double each = double((std::max<u64>)(pictures.load(), 1));
    LOG_INFO(HW_GPU, "coh_op locks of the feed on the recorder, a picture: names taken={:.1f} found taken={:.2f}; parts of the report list taken={:.1f} found taken={:.2f}",
             double(names_mutex.takes.load()) / each, double(names_mutex.waits.load()) / each, double(shelf_takes.load()) / each, double(shelf_waits.load()) / each);
#endif
    ReportSaveEnds();
    LOG_INFO(HW_GPU, "coh_op gate {}: no sample for an open page: before the look={} before the recording={}; pages asked={} closed here={} counted beside others={} still open={}; given back: nobody left={} nobody came={} forced opening={} other memory={}; counted now={} most={}; stores there={} NOT HEARD={} raced={}; MOVED UNDER A RUN={}",
             gate.open || gate.moved_under || decided.closings_wrong || (gate_lost && !any_plant) ? "WRONG" : !Checks() ? "CHECKS_OFF" : gate.closed ? "RIGHT" : "NOT_EXERCISED", o.open_before, o.open_between, gate.asked, gate.closed, gate.own, gate.open, gate.back_struck, gate.back_unused, gate.back_forced, gate.back_moved, gate.now, gate.most, gate_stores.load(), gate_lost.load(), gate_raced.load(), gate.moved_under);
}
