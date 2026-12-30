// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The page gate of a sampled operation (RULES-BOOK.md, T 2 and O4): before a view reads memory its pages are closed to the game's stores,
// and they stay closed as long as anybody but memory stands there. Most are closed already, by the caches' own counts. This closes the rest,
// by the same count, once for a page of the backing.
// Who stands there the book says and nobody else: here is no list of names. When the last one has gone the book tells it once (Watch), and
// the count goes back at the next picture or operation; or at a forced opening, which strikes everybody.
// Included by the feed. It is changed under the texture cache's lock (the doors, the picture's end, a forced opening) and read by anybody.

namespace {
constexpr u64 GatePages = u64{1} << 24; ///< Device pages
struct BookGate {
    std::recursive_mutex mutex; ///< Over all of it, taken before the page gate's own and the book's lock
    std::atomic<u32>* device{}; ///< By page of the backing: the device page that carries the operation's one count, and 1. 0: none
    /// Raised before any count of `device` goes, in the same hold of the mutex. While it stands, a walk that found or took a count on every page would find them again.
    std::atomic<u64> lost{};
    std::atomic<u64>* since{};  ///< By device page: the clock at which the count came to stand there. 0: it has none
    std::mutex moved_mutex;
    std::vector<u64> moved;     ///< Counted device pages that lost their memory (told on any thread): the count goes back at the next chance
    std::atomic<bool> any_moved{};
    std::vector<u64> fresh;     ///< Closed in the operation under way: whether anybody came to stand there is asked at its end
    u64 now{}, most{};
    u64 own{}; ///< Closed already, and counted all the same
    u64 closed{}, back_struck{}, back_unused{}, back_forced{}, back_moved{}, asked{}, open{}; ///< open: still open after it was closed. Never
    u64 moved_under{}; ///< Unmapped between the look at a page and its count, and not told (GateMoves). 0 expected; not all of them are seen
    u64 stay_open{}; ///< (decide) Asked for, and open to the game for good
#ifdef NX2_COH_DIAG
    std::array<u64, GateSampleLimit> sample{}; // addresses only, no second count
    size_t sampled{};
    void Changed(u64 page) { sample[sampled++ % sample.size()] = page; }
#endif
};
BookGate gate;
OpCount gate_count; ///< Counts device pages (DeviceMemoryManager::UpdatePagesCachedCount). Any thread
OpAlias gate_alias;
/// Stores on pages that the operation counts: pages of them; a view had the bytes still when the book should have heard; somebody came in meanwhile, so nothing is said.
Tally gate_stores{}, gate_lost{}, gate_raced{};

bool PageClosed(u64 device_page, u64 place) {
    return page_closed(memory_context, place / PageSize, device_page);
}
/// Gives the count of a device page back. First it is said: from then on a store may come unseen.
void GiveBack(u64 device_page, u64& why, const OpCount& count) {
    gate.since[device_page].store(0, std::memory_order_seq_cst);
    --gate.now;
    ++why;
    count(device_page * PageSize, PageSize, -1);
#ifdef NX2_COH_DIAG
    gate.Changed(device_page);
#endif
}
/// The counts whose page has other memory by now
void GiveMovedBack(const OpCount& count) {
    if (!gate.any_moved.exchange(false)) return;
    std::vector<u64> pages;
    {
        std::scoped_lock lock{gate.moved_mutex};
        pages.swap(gate.moved);
    }
    for (const u64 page : pages) if (gate.since[page].load()) GiveBack(page, gate.back_moved, count);
}
/// Where nobody stands any more, by the book. Else it will tell.
void GiveBackUnlessWatched(u64 page, u64& why, const OpCount& count) {
    if (gate.device[page].load() == 0 || The().Watch(page)) return;
    gate.lost.fetch_add(1, std::memory_order_seq_cst);
    if (const u32 device = gate.device[page].exchange(0)) GiveBack(device - 1, why, count);
}

/// Closes the pages of these device ranges. `own`: also where somebody else keeps them closed already: a view has bytes there that memory
/// lacks, and must not lose them when the other one goes (O4).
/// True: this gate itself has a count on every page of them now.
bool CloseFor(std::span<const std::pair<u64, u64>> ranges, const OpCount& count, bool own = false) {
    std::scoped_lock lock{gate.mutex};
    bool all = true;
    // Pages next to each other are closed in one step: each is counted by itself, and the protection of all of them is changed in one call.
    constexpr u64 MostAtOnce = 64; // (the memory's own lock is held over them, and a page that is being unmapped meanwhile is not told: GateMoves)
    u64 first = 0, run = 0;
    std::array<u64, MostAtOnce> places; ///< Of the run's pages: where each lay when it was looked at
    const auto close = [&] {
        if (run == 0) return;
        count(first * PageSize, run * PageSize, 1); // (in force when it returns: the protection is changed under the same lock)
        const u64 since = (std::max<u64>)(1, Coh::seq.load(std::memory_order_seq_cst));
        for (u64 page = first; page < first + run; ++page) gate.since[page].store(since, std::memory_order_seq_cst);
#ifdef NX2_COH_DIAG
        gate.Changed(first);
#endif
        for (u64 i = 0; Checks() && i < run; ++i) gate.moved_under += PlaceOf((first + i) * PageSize) != places[i];
        run = 0;
    };
    SCOPE_EXIT {
        close(); // on every way out, under the same lock: before anybody reads these bytes, or remembers that the pages are counted
    };
    for (const auto& [begin, end] : ranges) {
        for (u64 page = begin / PageSize; page * PageSize < end; ++page) {
            const u64 place = PlaceOf(page * PageSize);
            if (place == Nowhere || page >= GatePages) {
                all = false;
                continue;
            }
            if (gate.device[place / PageSize].load() != 0) continue;
            if (gate.since[page].load() != 0) {
                // The count that stands here closed other memory, which the device page has lost: it would go at the next chance, whoever
                // stands on the new memory by then. It goes now, and the new memory gets one of its own.
                {
                    std::scoped_lock moved{gate.moved_mutex};
                    std::erase(gate.moved, page);
                    gate.since[page].store(0, std::memory_order_seq_cst);
                }
                --gate.now;
                ++gate.back_moved;
                count(page * PageSize, PageSize, -1); // (not under that lock: an unmapping asks for it with the mapping's own lock held)
#ifdef NX2_COH_DIAG
                gate.Changed(page);
#endif
            }
            const bool closed = PageClosed(page, place);
            if ((closed && !own) || (!closed && Planted(Fault::OpPage))) {
                all = false; // (somebody else keeps it closed: he can go)
                continue;
            }
            gate.fresh.push_back(place / PageSize);
            gate.device[place / PageSize].store(static_cast<u32>(page) + 1);
            ++(closed ? gate.own : gate.closed);
            gate.most = (std::max)(gate.most, ++gate.now);
            if (page != first + run || run == MostAtOnce) close();
            if (run == 0) first = page;
            places[run++] = place;
        }
    }
    return all;
}
/// The parts with a page on which this gate has no count yet. Closing the others would change nothing (CloseFor passes such a page). Asked by the places the caller
/// has in his hand: no row is looked up, and nothing is remembered.
void NotCounted(std::span<const Part> parts, std::vector<Part>& rest) {
    std::scoped_lock lock{gate.mutex}; // (every count comes and goes under it, and is in force when it is given back)
    u64 counted = ~u64{0}; // rows lie close together: the page of the last one is often the page of the next
    for (const Part& p : parts) {
        for (u64 page = p.lo / PageSize; page * PageSize < p.hi; ++page) {
            if (page == counted) continue;
            if (p.hi > backing_size || gate.device[page].load(std::memory_order_relaxed) == 0) {
                rest.push_back(p);
                break;
            }
            counted = page;
        }
    }
}
/// Pages of these device ranges on which this gate has no count now, while `lost` still stands. (One without memory needs none. None if a count has gone since the
/// question: another thread may unmap in between, and that is no fault.)
std::optional<u64> Uncounted(std::span<const std::pair<u64, u64>> ranges, u64 lost) {
    std::scoped_lock lock{gate.mutex};
    if (gate.lost.load(std::memory_order_seq_cst) != lost) return std::nullopt;
    u64 without = 0;
    for (const auto& [begin, end] : ranges) {
        for (u64 page = begin / PageSize; page * PageSize < end; ++page) {
            const u64 place = PlaceOf(page * PageSize);
            without += place != Nowhere && page < GatePages && gate.device[place / PageSize].load() == 0;
        }
    }
    return without;
}
/// Whether these pages of the backing are in force, asked of the memory itself and not of this gate.
/// False: one is open, so this operation is no sample. (With `decide` it goes on.)
bool AskGate(std::span<const u64> pages, OpCarrier& carrier) {
    gate.asked += pages.size();
    if (carrier.AllClosed(pages)) return true;
    if (BookDoor::decide) { // (memory whose pages stay open to the game for good: it is read at every use, and nobody holds it beside memory)
        for (const u64 page : pages) gate.stay_open += gate.device[page].load() == 0 || !PageClosed(gate.device[page].load() - 1, page * PageSize);
        return false;
    }
    // One this gate counts itself must not be open. One that others kept closed can have opened since: no fault, no sample.
    for (const u64 page : pages) {
        const u32 device = gate.device[page].load();
        gate.open += device != 0 && !PageClosed(device - 1, page * PageSize) && PlaceOf((device - 1) * PageSize) == page * PageSize;
    }
    if (plants[static_cast<size_t>(Fault::OpPage)].on) Found(Fault::OpPage);
    return false;
}
/// An operation is over: a page it closed stays so only if somebody stands there now.
struct GateSettles {
    explicit GateSettles(const OpCount& count_) : count{count_} {
        std::scoped_lock lock{gate.mutex};
        GiveMovedBack(count);
    }
    ~GateSettles() {
        std::scoped_lock lock{gate.mutex};
        for (const u64 page : gate.fresh) GiveBackUnlessWatched(page, gate.back_unused, count);
        gate.fresh.clear();
    }
    OpCount count;
};
/// Under mapping_guard, before the device list changes. No cache or stripe here.
void GateMoves(u64 begin, u64 end) {
    if (!gate.since) return;
    for (u64 page = begin / PageSize; page * PageSize < end && page < GatePages; ++page) {
        if (!gate.since[page].load()) continue;
        std::scoped_lock lock{gate.mutex};
        if (!gate.since[page].load()) continue;
        if (const u64 place = PlaceOf(page * PageSize); place != Nowhere) {
            u32 mine = static_cast<u32>(page) + 1;
            gate.lost.fetch_add(1, std::memory_order_seq_cst);
            if (gate.device[place / PageSize].compare_exchange_strong(mine, 0) && BookDoor::decide && gate_alias && gate_count) {
                // The old count still stands. Transfer protection before either the count or its mapping can go.
                const u64 other = gate_alias(place / PageSize, begin, end);
                if (other && other < GatePages && PlaceOf(other * PageSize) == place && The().Watch(place / PageSize)) {
                    const std::pair<u64, u64> range{other * PageSize, (other + 1) * PageSize};
                    CloseFor({&range, 1}, gate_count, true);
                }
            }
        }
        std::scoped_lock moved{gate.moved_mutex};
        gate.moved.push_back(page);
        gate.any_moved = true;
    }
}
} // Anonymous namespace

void SetAlias(OpAlias alias) noexcept {
    std::scoped_lock lock{gate.mutex};
    gate_alias = std::move(alias);
}

static bool OperationUnderWay() noexcept; ///< (nx2_coh_book_op.inc)
/// Once a picture: the pages the book has told of since.
void GateSweep(const OpCount& count) noexcept try {
    if (!operating) return;
    std::scoped_lock lock{gate.mutex};
    GiveMovedBack(count);
    if (!OperationUnderWay()) { // (what was closed outside an operation: whoever stands there is watched from now on)
        for (const u64 page : gate.fresh) GiveBackUnlessWatched(page, gate.back_unused, count);
        gate.fresh.clear();
    }
    for (const u64 page : The().Emptied()) GiveBackUnlessWatched(page, gate.back_struck, count);
} catch (...) {
    ++seen.sample_full;
}

/// The page is about to be opened by force: no count of the operation may keep it closed, or the store would wait for ever.
void GateGiveUp(u64 device_page, const OpCount& count) noexcept try {
    if (!operating || device_page >= GatePages) return;
    std::scoped_lock lock{gate.mutex};
    GiveMovedBack(count);
    const u64 place = PlaceOf(device_page * PageSize);
    gate.lost.fetch_add(1, std::memory_order_seq_cst);
    if (u32 mine = static_cast<u32>(device_page) + 1; place != Nowhere && gate.device[place / PageSize].compare_exchange_strong(mine, 0)) GiveBack(device_page, gate.back_forced, count);
} catch (...) {
    ++seen.sample_full;
}

u32 GateCount(u64 device_page) noexcept {
    return gate.since && device_page < GatePages && gate.since[device_page].load(std::memory_order_seq_cst) != 0 ? 1 : 0;
}
#ifdef NX2_COH_DIAG
bool SampleGateCounts(const std::function<void(u64, u32)>& inspect) {
    std::unique_lock lock{gate.mutex, std::try_to_lock};
    if (!lock) return false;
    const size_t n = (std::min)(std::exchange(gate.sampled, size_t{}), gate.sample.size());
    for (size_t i = 0; i < n; ++i) {
        const u64 page = gate.sample[i];
        inspect(page * PageSize, GateCount(page));
    }
    return true;
}
#endif

/// Whether the store's page was counted for the operation before the store got its number.
static bool OnGate(u64 device_page, u64 seq) noexcept {
    const u64 since = device_page < GatePages ? gate.since[device_page].load(std::memory_order_seq_cst) : 0;
    return since != 0 && since < seq;
}
GateWatch::GateWatch(u64 begin_, u64 end_, u64 seq_) noexcept : begin{begin_}, end{end_}, seq{seq_} {
    if (!gate.since || !running.load(std::memory_order_relaxed) || seq == 0 || !Checks()) return;
    for (u64 page = begin / PageSize; !on && page * PageSize < end; ++page) on = OnGate(page, seq);
    if (on) entries = The().Entries();
}
GateWatch::~GateWatch() {
    if (!on) return;
    for (u64 page = begin / PageSize; page * PageSize < end; ++page) {
        if (!OnGate(page, seq)) continue;
        const u64 lo = (std::max)(begin, page * PageSize), hi = (std::min)(end, (page + 1) * PageSize), place = PlaceOf(lo);
        if (place == Nowhere || TellsReport(place, place + (hi - lo))) continue;
        ++gate_stores;
        const u32 views = ViewsHave(place, place + (hi - lo));
        if (views == 0) continue;
        if (The().Entries() != entries || Book::Entering(entries)) {
            ++gate_raced;
            continue;
        }
        if (plants[static_cast<size_t>(Fault::OpStore)].on) Found(Fault::OpStore);
#ifdef NX2_COH_DIAG
        if (gate_lost++ < 16) LOG_INFO(HW_GPU, "coh_op GATE_LOST: the book did not hear of a store at {:#x}, bytes [{:#x},{:#x}) of the backing, number {}: {} views have them still", lo, place, place + (hi - lo), seq, views);
#endif
    }
}
GateHeard GateStores() noexcept {
    return {gate_stores.load(std::memory_order_relaxed), gate_lost.load(std::memory_order_relaxed), gate_raced.load(std::memory_order_relaxed)};
}
