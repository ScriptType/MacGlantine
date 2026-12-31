// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The comparison of the book with what the caches do ("the old rules" below: their own ways from before the book decided), and with the
// bytes. It asks, counts and prints; it changes nothing but by a planted fault.

namespace {
bool quiet = false; ///< The drill prints nothing

// ---- What happened at a place
enum class Event : u8 { Enter, LeaveSole, Store, Open, Window, Write, Cover, Clear, Load, CopyFrom, CopyTo, CopyUnnamed, Join, Fill, Save, SaveOlder, Land, Bring, Move, Given, Got };
constexpr std::array event_names{"enters", "leaves alone", "STORE", "page opened", "window write", "written", "covered", "cleared", "loads memory", "copied from",
                                 "copied to", "copied to (unnamed)", "joined into", "filled", "saved", "saved (not the newest)", "LANDED", "brought at once", "moved to", "GIVEN AWAY", "memory got something old"};
struct Happened {
    std::atomic<u64> lo{}, hi{}, name{};
    std::atomic<u32> picture{};
    std::atomic<Event> event{};
};
constexpr u64 MostEvents = u64{1} << 17; ///< The last ones; 5 MB
std::unique_ptr<Happened[]> events;
std::atomic<u64> next_event{};
void Trace(Event event, Name name, u64 lo, u64 hi) noexcept {
    if constexpr (!Counting) return;
    t_event = static_cast<u32>(event);
    if (!events) return;
    Happened& h = events[next_event.fetch_add(1, std::memory_order_relaxed) % MostEvents];
    h.lo.store(lo, std::memory_order_relaxed);
    h.hi.store(hi, std::memory_order_relaxed);
    h.name.store(name, std::memory_order_relaxed);
    h.picture.store(static_cast<u32>(pictures.load(std::memory_order_relaxed)), std::memory_order_relaxed);
    h.event.store(event, std::memory_order_relaxed);
}
std::string NameText(Name name) {
    constexpr std::array names{"memory", "image", "buffer", "program", "report", "save", "nobody", "gone"};
    if (name == Memory) return "memory";
    return std::string{names[static_cast<size_t>(The().KindOf(Book::NameOf(name)))]} + "#" + std::to_string(name >> 28);
}
/// What happened to images alone, in a list of its own: beside stores and buffer copies the list above holds less than a picture.
enum class ImageEvent : u8 { Enters, Leaves, Written, Covered, Cleared, ClearedPart, Fetched, Refused, Loads };
struct ImageHappened {
    std::atomic<u64> lo{}, hi{}, name{}, from{}, bytes{};
    std::atomic<u32> picture{}, operation{};
    std::atomic<ImageEvent> event{};
};
constexpr u64 MostImageEvents = u64{1} << 16;
std::unique_ptr<ImageHappened[]> image_events;
std::atomic<u64> next_image_event{};
/// `bytes`: how many of [lo, hi) it is about. `from`: whose bytes they are (0: memory's, or nobody's).
void TraceImage(ImageEvent event, Name name, Name from, u64 lo, u64 hi, u64 bytes) noexcept {
    if (!image_events) return;
    ImageHappened& h = image_events[next_image_event.fetch_add(1, std::memory_order_relaxed) % MostImageEvents];
    h.lo.store(lo, std::memory_order_relaxed);
    h.hi.store(hi, std::memory_order_relaxed);
    h.name.store(name, std::memory_order_relaxed);
    h.from.store(from, std::memory_order_relaxed);
    h.bytes.store(bytes, std::memory_order_relaxed);
    h.picture.store(static_cast<u32>(pictures.load(std::memory_order_relaxed)), std::memory_order_relaxed);
    h.operation.store(Coh::g_op.gen, std::memory_order_relaxed);
    h.event.store(event, std::memory_order_relaxed);
}
void TraceImage(ImageEvent event, Name name, Name from, std::span<const Part> places) noexcept {
    if constexpr (!CohBook::Counting) return;
    u64 lo = ~u64{0}, hi = 0, bytes = 0;
    for (const Part& p : places) lo = (std::min)(lo, p.lo), hi = (std::max)(hi, p.hi), bytes += p.hi - p.lo;
    if (bytes) TraceImage(event, name, from, lo, hi, bytes);
}
/// PICTURE/OPERATION who what: the last ones that met the place, the newest last.
std::string ImageHistory(u64 lo, u64 hi) {
    constexpr size_t Most = 32;
    constexpr std::array names{"enters", "leaves", "written", "covered", "cleared", "cleared in part", "gets it", "REFUSED", "loads memory"};
    std::vector<std::string> out;
    const u64 end = next_image_event.load();
    for (u64 i = end; image_events && i-- > 0 && end - i <= MostImageEvents && out.size() < Most;) {
        const ImageHappened& h = image_events[i % MostImageEvents];
        const u64 a = h.lo.load(), b = h.hi.load(), from = h.from.load();
        if (a >= hi || b <= lo) continue;
        out.push_back(fmt::format("{}/{} {} {}{}[{:#x},{:#x})={}", h.picture.load(), h.operation.load(), NameText(h.name.load()), names[static_cast<size_t>(h.event.load())], from ? " of " + NameText(from) : "", a, b, h.bytes.load()));
    }
    std::string text;
    for (auto it = out.rbegin(); it != out.rend(); ++it) text += (it == out.rbegin() ? "" : "; ") + *it;
    return text;
}

/// The last events that met the place, the newest last.
std::string History(u64 lo, u64 hi) {
    constexpr size_t Most = 14;
    std::vector<std::string> out;
    const u64 end = next_event.load();
    for (u64 i = end; events && i-- > 0 && end - i <= MostEvents && out.size() < Most;) {
        const Happened& h = events[i % MostEvents];
        const u64 a = h.lo.load(), b = h.hi.load();
        if (a >= hi || b <= lo) continue;
        out.push_back(fmt::format("{} {} {}[{:#x},{:#x})", h.picture.load(), h.name.load() ? NameText(h.name.load()) : std::string{}, event_names[static_cast<size_t>(h.event.load())], a, b));
    }
    std::string text;
    for (auto it = out.rbegin(); it != out.rend(); ++it) text += (it == out.rbegin() ? "" : "; ") + *it;
    return text;
}

/// Told apart by who was right: the book, the old rules, or nobody can say.
enum class Differs : u8 { LandedOverNewer, LandRefused, LoadedOlder, ImageOld, ShaderOld, WrongImage, WrongPair, WrongBuffer, WrongShader, WrongReport, WrongPlace, UsedOlder, BufferLoadedOlder, WrongHandover, Count };
constexpr size_t DiffersCount = static_cast<size_t>(Differs::Count);
constexpr std::array<const char*, DiffersCount> differs_names{
    "landed_over_newer", "land_refused", "loaded_older", "image_old", "shader_old",
    "WRONG_image", "WRONG_pair", "WRONG_buffer", "WRONG_shader", "WRONG_report", "WRONG_place", "used_older", "buffer_loaded_older", "WRONG_handover"};
std::array<std::atomic<u64>, DiffersCount> differs{}, differs_before{}; ///< All, and up to the last whole picture
std::array<std::atomic<u32>, DiffersCount> lines{};
constexpr u32 MostLines = 14;  ///< Of a kind: together at most 196 a boot
constexpr u32 MostCases = 4;   ///< ... of them with the history of the place
constexpr u32 FirstAt = 300;   ///< One line of each kind before this picture, the others after it (loading is no example)

/// Where, how much, and what both say. `bytes`: what proves it, if anything does.
void Differ(Differs kind, u64 place, u64 size, const char* old_reason, const std::string& bytes = {}) {
    const size_t k = static_cast<size_t>(kind);
    ++differs[k];
    if (quiet) return;
    const bool early = pictures.load(std::memory_order_relaxed) < FirstAt;
    if (lines[k].load(std::memory_order_relaxed) >= (early ? 1 : MostLines)) return;
    const u32 line = lines[k].fetch_add(1);
    std::vector<Book::Piece> pieces;
    The().Look(place, place + (std::max<u64>)(size, 1), pieces, 1);
    std::string who;
    if (!pieces.empty()) {
        const Stretch& s = pieces.front().what;
        for (const Key x : s.hold) who += " " + NameText(Book::NameOf(x));
        who += s.due.size() ? ", due " + std::to_string(s.due.size()) : "";
    }
    LOG_INFO(HW_GPU, "coh_book differs {} picture {} place {:#x}+{:#x}: old: {}; book: newest in{}{}{}", differs_names[k],
             pictures.load(std::memory_order_relaxed), place, size, old_reason, who, bytes.empty() ? "" : "; bytes ", bytes);
    if (line < MostCases) LOG_INFO(HW_GPU, "coh_book case {} {}: {}", differs_names[k], line, History(place, place + (std::max<u64>)(size, 1)));
    if (line < MostCases && (kind == Differs::WrongPair || kind == Differs::WrongImage)) LOG_INFO(HW_GPU, "coh_book images {} {}: {}", differs_names[k], line, ImageHistory(place, place + 1));
}
std::string Hex(const u8* bytes, u64 size) {
    std::string text;
    for (u64 i = 0; i < (std::min<u64>)(size, 16); ++i) text += fmt::format("{:02x}", bytes[i]);
    return text;
}
u64 LackingBytes(Name name, Reach reach) {
    thread_local std::vector<Range> none;
    return The().Lacking(name, reach, none, 0);
}

// ---- Time
enum class Work : u8 { Draw, Store, Use, BookStore, BookAccept, BookUse, Count };
struct alignas(128) Spent {
    std::atomic<u64> ns{}, calls{};
};
std::array<Spent, static_cast<size_t>(Work::Count)> spent{};
struct Timed {
    explicit Timed(Work work_) noexcept : work{work_}, start{Checks() ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0} {}
    ~Timed() {
        if (start == 0) return;
        Spent& s = spent[static_cast<size_t>(work)];
        s.ns.fetch_add(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start, std::memory_order_relaxed);
        s.calls.fetch_add(1, std::memory_order_relaxed);
    }
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;
    Work work;
    u64 start;
};

// ---- Planted faults
enum class Fault : u8 { Store, Unmade, Untold, NoDue, Place, Shader, Report, OpMove, OpSource, OpPage, OpStore, OpAlone, OpBound, DmaLease, DmaTell, Count };
constexpr std::array<std::string_view, static_cast<size_t>(Fault::Count)> fault_names{"store", "unmade", "untold", "nodue", "place", "shader", "report", "opmove", "opsource", "oppage", "opstore", "opalone", "opbound", "dmalease", "dmatell"};
struct Plants {
    std::atomic<u64> asked{}, planted{}, found{};
    bool on{};
};
std::array<Plants, static_cast<size_t>(Fault::Count)> plants{};
u64 plant_every = 64;
#ifdef NX2_COH_DIAG
bool any_plant = false;
#else
constexpr bool any_plant = false;
#endif
/// An image with a planted fault, and where: one of each at a time, looked at first.
struct PlantedImage {
    std::atomic<u64> handle{}, lo{}, hi{};
    void Set(u64 image, const Range& at) noexcept {
        lo.store(at.lo);
        hi.store(at.hi);
        handle.store(image);
    }
    [[nodiscard]] bool Is(const Look& look) noexcept {
        u64 image = look.sides[0].handle;
        return look.place < hi.load() && lo.load() < look.place + look.size && handle.compare_exchange_strong(image, 0);
    }
} untold_image, unmade_image;
/// The store nobody is told of: one at a time, where a view holds the bytes, at all addresses of the place.
struct UntoldStore {
    std::atomic<u64> lo{}, hi{}, picture{};
    [[nodiscard]] bool Meets(u64 a, u64 b) const noexcept {
        return a < hi.load() && lo.load() < b;
    }
} untold_store;
std::unordered_map<Name, bool> planted_saves; ///< Under names_mutex

[[nodiscard]] bool Planted(Fault fault) noexcept {
    if constexpr (!Counting) return false;
    Plants& p = plants[static_cast<size_t>(fault)];
    if (!p.on) return false;
    if (p.asked.fetch_add(1, std::memory_order_relaxed) % plant_every != plant_every - 1) return false;
    ++p.planted;
    return true;
}
void Found(Fault fault) noexcept {
    ++plants[static_cast<size_t>(fault)].found;
}
[[nodiscard]] Book::Plant LastingPlant() noexcept {
    const bool shaders = plants[static_cast<size_t>(Fault::Shader)].on, reports_ = plants[static_cast<size_t>(Fault::Report)].on;
    return shaders ? reports_ ? Book::Plant::BothDeaf : Book::Plant::ShaderDeaf : reports_ ? Book::Plant::QueryDeaf : Book::Plant::None;
}
void PlantedSave(Name save) {
    std::scoped_lock lock{names_mutex};
    if (planted_saves.size() < 1024) planted_saves[save] = true;
    else ++seen.sample_full;
}
#ifdef NX2_COH_DIAG
void ReadPlants() {
    const char* const value = std::getenv("EDEN_NX2_BOOK_PLANT");
    if (!value || !*value) return;
    std::string_view text{value};
    if (const size_t colon = text.find(':'); colon != text.npos) {
        plant_every = (std::max<u64>)(1, std::strtoull(value + colon + 1, nullptr, 10));
        text = text.substr(0, colon);
    }
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const std::string_view name = text.substr(0, comma);
        for (size_t i = 0; i < fault_names.size(); ++i) {
            if (name == fault_names[i] || name == "all") plants[i].on = any_plant = true;
        }
        text = comma == text.npos ? std::string_view{} : text.substr(comma + 1);
    }
}
#endif

/// Whether the store is not told: a new planted one, or the same at another address of its memory.
[[nodiscard]] bool KeepsQuiet(u64 place, u64 size) {
    if (!plants[static_cast<size_t>(Fault::Store)].on) return false;
    const u64 now = pictures.load(std::memory_order_relaxed);
    if (untold_store.hi.load() != 0 && now - untold_store.picture.load() < 600) {
        if (untold_store.lo.load() == place && untold_store.hi.load() == place + size && untold_store.picture.load() == now) return true;
        if (untold_store.Meets(place, place + size)) untold_store.hi.store(0); // (a later one is told: over)
        return false;
    }
    std::vector<Book::Piece> pieces;
    The().Look(place, place + size, pieces, 4);
    if (!std::ranges::any_of(pieces, [](const auto& p) {
            return p.what.hold.Has(Memory) && std::any_of(p.what.hold.begin(), p.what.hold.end(), [](Key k) { return The().KindOf(Book::NameOf(k)) == Kind::Image; });
        }) || !Planted(Fault::Store)) return false;
    untold_store.lo.store(place);
    untold_store.picture.store(now);
    untold_store.hi.store(place + size);
    return true;
}
void FoundStore(u64 place, u64 end) {
    if (untold_store.Meets(place, end)) {
        untold_store.hi.store(0);
        Found(Fault::Store);
    }
}

// ---- The questions
/// Under the stripe: memory's bytes of the page before anything lands on it.
thread_local std::array<u8, PageSize> before{};
thread_local u64 before_place = Nowhere;

/// The old rules brought bytes of `from` into memory (they are there now). Would the book?
static void ComparePieces(Key from, std::span<const Book::Piece> pieces) {
    const bool save = Book::IsSave(from);
    for (const auto& p : pieces) {
        const u64 bytes = p.hi - p.lo;
        const bool brings = save           ? p.what.due.Has(from)
                            : from == Lost ? false // (bytes that were not its owner's newest)
                                           : p.what.hold.Has(from);
        const u64 at = p.lo & (PageSize - 1);
        const bool known = before_place == (p.lo & ~(PageSize - 1)) && at + bytes <= PageSize;
        if (brings) {
            seen.land_agreed_bytes += bytes;
            if (!p.what.hold.Has(Memory)) continue;
            // Both are named, so what was in memory must be what came: whoever is brought is held against memory here.
            if (!known) {
                seen.handover_unknown_bytes += bytes;
                continue;
            }
            seen.handover_compared_bytes += bytes;
            if (std::memcmp(before.data() + at, backing + p.lo, bytes) == 0) continue;
            u64 other = 0, first = bytes;
            for (u64 i = 0; i < bytes; ++i) {
                if (before[at + i] != backing[p.lo + i] && other++ == 0) first = i;
            }
            ++seen.wrong_handover;
            seen.wrong_handover_bytes += other;
            FoundStore(p.lo + first, p.lo + first + 1);
            Differ(Differs::WrongHandover, p.lo + first, bytes - first, save ? "landed" : "brought", "memory " + Hex(before.data() + at + first, bytes - first) + " " + NameText(from) + " " + Hex(backing + p.lo + first, bytes - first));
            continue;
        }
        if (save) {
            std::scoped_lock lock{names_mutex};
            if (planted_saves.erase(from) != 0) Found(Fault::NoDue);
        }
        if (!p.what.hold.Has(Memory)) { // memory had older bytes already: nobody can say from here
            (p.what.hold.Has(Lost) ? seen.land_over_nobody_bytes : seen.land_over_older_bytes) += bytes;
            continue;
        }
        if (known && std::memcmp(before.data() + at, backing + p.lo, bytes) == 0) {
            seen.land_over_newer_same += bytes; // (the same bytes: no harm)
        } else {
            seen.land_over_newer_bytes += bytes;
            Differ(Differs::LandedOverNewer, p.lo, bytes, save ? "landed" : "brought", known ? "before " + Hex(before.data() + at, bytes) + " now " + Hex(backing + p.lo, bytes) : std::string{});
        }
    }
}
void LandingCompared(Key from, u64 place, u64 size) {
    if (!Checks()) return;
    std::vector<Book::Piece> pieces;
    const u64 end = place + size;
    while (place < end) {
        The().Look(place, end, pieces, 256);
        if (pieces.empty() || pieces.back().hi <= place) {
            ++seen.sample_full; // never credit a prefix
            return;
        }
        ComparePieces(from, pieces);
        place = pieces.back().hi;
    }
}
/// The end of every save: what the book still waits for from it is lost with it. 0 but for the planted one.
struct SaveEnd {
    std::mutex mutex;
    std::array<u64, 3> ends{}; ///< Images, buffers, leaving views
    std::array<u64, static_cast<size_t>(Unlanded::Count)> bytes{}, saves{};
    u64 no_texel{}, no_texel_saves{}; ///< Still due, but the saved image has no texel there (V138): another view shows them, so nobody names memory
    u64 tried{};
    const void* planted{}; ///< One at a time: the ticket that finds no mapping, until it ends
    std::string first;
    u32 shown{};
} save_end;
const bool save_due_plant = [] {
    const char* const value = std::getenv("EDEN_NX2_BOOK_SAVE_DUE");
    return value && std::string_view{value} == "plant";
}();
/// `no_texel`: what is due beside it without a texel of the image. Known, and no loss.
void CountEnd(std::string_view what, Name owner, std::pair<u64, u64> due, Unlanded why, u64 picture, u64 no_texel = 0) {
    static constexpr std::array names{"never_asked", "left_out", "no_mapping", "short", "exception", "planted", "leaving"};
    static_assert(names.size() == static_cast<size_t>(Unlanded::Count));
    std::scoped_lock lock{save_end.mutex};
    ++save_end.ends[what == "image" ? 0 : what == "buffer" ? 1 : 2];
    save_end.no_texel += no_texel;
    save_end.no_texel_saves += no_texel != 0;
    if (!due.first) return;
    const size_t i = static_cast<size_t>(why);
    save_end.bytes[i] += due.first;
    ++save_end.saves[i];
    if (save_end.shown == 6) return;
    ++save_end.shown;
    save_end.first += fmt::format(" [{} name={} place={:#x} bytes={} picture={}..{} {}]", what, owner, due.second, due.first, picture,
                                  Core::g_nx2_present_count.load(std::memory_order_relaxed), names[i]);
}
#ifdef NX2_COH_DIAG
void ForgetSaveEnds() { // (for the drill)
    std::scoped_lock lock{save_end.mutex};
    save_end.ends = {};
    save_end.bytes = save_end.saves = {};
    save_end.tried = save_end.shown = 0;
    save_end.no_texel = save_end.no_texel_saves = 0;
    save_end.planted = nullptr;
    save_end.first.clear();
}
#endif
void ReportSaveEnds() {
    std::scoped_lock lock{save_end.mutex};
    constexpr size_t planted = static_cast<size_t>(Unlanded::Planted);
    const auto of = [](Unlanded why) { return save_end.bytes[static_cast<size_t>(why)]; };
    u64 still = 0, saves = 0;
    for (size_t i = 0; i < save_end.bytes.size(); ++i) if (i != planted) still += save_end.bytes[i], saves += save_end.saves[i];
    LOG_INFO(HW_GPU, "coh_book save_ends {}: images={} buffers={} leaving={} still_due={} saves={} (never_asked={} left_out={} no_mapping={} short={} exception={} leaving={}); no_texel={} in {} saves; planted={} caught={};{}",
             still ? "WRONG" : save_end.tried && !save_end.saves[planted] ? "BLIND" : save_end.ends[0] + save_end.ends[1] ? "RIGHT" : "NOT_EXERCISED",
             save_end.ends[0], save_end.ends[1], save_end.ends[2], still, saves, of(Unlanded::NeverAsked), of(Unlanded::LeftOut), of(Unlanded::NoMapping), of(Unlanded::Short),
             of(Unlanded::Exception), of(Unlanded::Leaving), save_end.no_texel, save_end.no_texel_saves, save_end.tried, save_end.saves[planted], save_end.first);
}
/// The save ends. Where the book still waits for it, the old rules refused it. `bare`: places without a texel of its image, ascending; what is due there is
/// counted in `no_texel` and not in the answer.
std::pair<u64, u64> StillDue(Name save, std::span<const Range> where, bool planted, std::span<const Range> bare, u64& no_texel) {
    if (Counting) {
        std::scoped_lock lock{names_mutex};
        planted_saves.erase(save);
    }
    u64 bytes = 0, place = 0;
    std::vector<Range> due;
    for (const Range& r : where) {
        The().Landing(save, r.lo, r.hi, due);
        for (const Range& d : due) {
            u64 at = d.lo;
            const auto with = [&](u64 end) {
                if (at >= end) return;
                if (bytes == 0) place = at;
                bytes += end - at;
            };
            for (auto b = std::ranges::upper_bound(bare, d.lo, {}, &Range::hi); b != bare.end() && b->lo < d.hi; ++b) {
                with(b->lo);
                const u64 lo = (std::max)(at, b->lo), hi = (std::min)(d.hi, b->hi);
                if (lo < hi) no_texel += hi - lo, at = hi;
            }
            with(d.hi);
        }
    }
    if (!Counting || bytes == 0 || planted) return {bytes, place};
    seen.land_refused_bytes += bytes;
    Differ(Differs::LandRefused, place, bytes, "the save ended without landing there");
    return {bytes, place};
}
/// The old rules load the image from memory there. Did it lack that, and is memory the newest?
void LoadCompared(Name image, const std::vector<Part>& places) {
    if (!Checks()) return;
    std::vector<Book::Piece> pieces;
    for (const Part& r : places) {
        The().Look(r.lo, r.hi, pieces, 256);
        for (const auto& p : pieces) {
            const u64 bytes = p.hi - p.lo;
            if (!p.what.hold.Has(Memory)) {
                seen.load_older_bytes += bytes;
                if (p.what.hold.Has(image)) Differ(Differs::LoadedOlder, p.lo, bytes, "loaded over its own newer bytes");
            } else if (p.what.hold.Has(image)) {
                seen.load_needless_bytes += bytes;
            }
        }
    }
}
/// Whether memory and the entry are both named over all of it: only then does memory's code speak for the entry's.
bool BothNamed(const Entry& e) {
    std::vector<Range> lacks;
    const std::vector<Part> places = Places(e.shows);
    if (The().Lacking(e.name, places, lacks, 1) != 0) return false;
    std::vector<Book::Piece> pieces;
    for (const Part& s : places) {
        The().Look(s.lo, s.hi, pieces, 256);
        if (pieces.empty() || pieces.back().hi != s.hi || !std::ranges::all_of(pieces, [](const auto& p) { return p.what.hold.Has(Memory); })) return false;
    }
    return !places.empty();
}
/// A program goes because the old rules told it. The book has struck it, or its code is still the same.
void ShaderLeft(const Entry& e) {
    ++seen.shader_looks;
    if (CodeOf(e.shows) != e.code && BothNamed(e)) {
        ++seen.shader_wrong;
        Found(Fault::Shader);
        Differ(Differs::WrongShader, e.shows.front().place, e.shows.front().size, "told");
    }
    The().Leave(e.name, Places(e.shows));
}
} // Anonymous namespace

namespace {
constexpr size_t MostPending = 256;
std::vector<std::pair<Look, bool>> pending; ///< Under names_mutex: on their way to a fence, and whether one side was loaded meanwhile
std::atomic<size_t> pending_count{};
std::atomic<u64> next_look{}, serials{}, last_buffer{};

/// A later load of these bytes: an upload may be put ahead of the commands before it, so a look under way says nothing.
void Touch(Name name, const Range& r) {
    if (pending_count.load(std::memory_order_relaxed) == 0) return;
    std::scoped_lock lock{names_mutex};
    for (auto& [look, touched] : pending) {
        touched |= look.place < r.hi && r.lo < look.place + look.size && (Book::NameOf(look.sides[0].key) == name || Book::NameOf(look.sides[1].key) == name);
    }
}
/// The stripes of these places, if nobody has one of them now: a store writes and tells in one hold of its page's stripe, so
/// between the two its bytes and the book do not belong together. Never a wait: who asks may hold a cache's lock.
class Stripes {
public:
    Stripes(u64 place, u64 size) {
        if (!stripe_of) return;
        std::vector<std::mutex*> of;
        for (u64 page = place & ~(PageSize - 1); page < place + size; page += PageSize) of.push_back(stripe_of(backing + page));
        std::ranges::sort(of);
        of.erase(std::unique(of.begin(), of.end()), of.end()); // (pages can share one)
        for (std::mutex* const one : of) {
            if (!one) continue;
            locks.emplace_back(*one, std::try_to_lock);
            if (locks.back().owns_lock()) continue;
            free = false;
            locks.clear();
            break;
        }
    }
    explicit operator bool() const noexcept {
        return free;
    }

private:
    std::vector<std::unique_lock<std::mutex>> locks;
    bool free = true;
};
/// Whether the book says all over the look what it said.
bool StillSo(u64 place, u64 size, Key a, Key b, bool older) {
    std::vector<Book::Piece> pieces;
    The().Look(place, place + size, pieces, 64);
    return !pieces.empty() && pieces.back().hi == place + size && std::ranges::all_of(pieces, [&](const auto& p) {
        return p.what.hold.Has(a) != older && p.what.hold.Has(b);
    });
}
/// Under names_mutex: where the entry shows all of [place, place + size) in one piece, through an edge that is (or, `lacks`, is
/// not) in `hold` there: a place it shows twice can be newest at one of them only.
struct Run {
    u64 offset{}, device{};
    Key key{};
};
std::optional<Run> RunOf(const Entry& e, u64 place, u64 size, const Stretch& what, bool lacks) {
    for (const Shows& s : e.shows) {
        if (s.place == Nowhere || s.place > place || place + size > s.place + s.size) continue;
        const Key key = e.name | s.edge;
        if (what.hold.Has(key) == lacks) continue;
        return Run{(e.what == What::Buffer ? s.device - e.begin : s.offset) + (place - s.place), s.device + (place - s.place), key};
    }
    return std::nullopt;
}
/// Under names_mutex: one look at `e` in [lo, hi) of its places. `wanted`: 0 whatever is best, else that other view.
std::optional<Look> LookAt(const Entry& e, const Range& in, Name wanted, bool older) {
    if (in.lo == Nowhere) return {};
    std::vector<Book::Piece> pieces;
    The().Look(in.lo, in.hi, pieces, 256);
    std::optional<Look> best;
    // Another view where memory lacks the bytes is what the book is for; then memory. Now and then a buffer copy although memory
    // has them too: images and buffer copies meet nowhere else, the old rules pass their bytes on through memory.
    const bool copies = (serials.load(std::memory_order_relaxed) + in.lo / PageSize) % 2 == 0;
    for (const auto& p : pieces) {
        if (p.hi > backing_size || p.what.hold.Has(Lost)) continue; // (a planted wrong place is no memory)
        // Not always the beginning of a stretch, and whole 512 bytes where there are any.
        const u64 length = p.hi - p.lo, size = (std::min)(length, LookBytes);
        u64 lo = p.lo + (length > size ? (serials.load(std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL >> 20) % (length - size) : 0);
        if (length > size) lo = (std::max)(p.lo, lo & ~u64{511});
        const auto own = RunOf(e, lo, size, p.what, older);
        if (!own) continue;
        Look look{};
        look.sides[0] = {e.handle, own->offset, own->device, false, own->key};
        look.place = lo;
        look.size = size;
        look.older = older;
        bool found = false;
        for (const Key k : p.what.hold) {
            const Name name = Book::NameOf(k);
            const auto it = by_name.find(name);
            const Entry* const o = older || name == e.name || it == by_name.end() ? nullptr : Find(it->second);
            if (!o || (o->what != What::Image && o->what != What::Buffer) || (wanted && name != wanted)) continue;
            if (!wanted && p.what.hold.Has(Memory) && !(copies && o->what == What::Buffer)) continue;
            Stretch only = p.what; // (this very edge)
            only.hold.count = 1;
            only.hold.key[0] = k;
            const auto other = RunOf(*o, lo, size, only, false);
            if (!other) continue;
            look.sides[1] = {o->handle, other->offset, other->device, o->what == What::Buffer, k};
            found = true;
            break;
        }
        if (!found && (wanted || !p.what.hold.Has(Memory))) continue;
        const auto worth = [](const Look& l) { return std::pair{l.sides[1].handle != 0, l.size}; };
        if (!best || worth(*best) < worth(look)) best = look;
    }
    return best;
}
bool OverUntoldStore(const Entry& e) {
    return untold_store.hi.load() != 0 && std::ranges::any_of(e.shows, [](const Shows& s) { return untold_store.Meets(s.place, s.place + s.size); });
}
/// Under names_mutex. False: there is enough under way.
bool Send(Entry& e, Look& look) {
    if (pending.size() >= MostPending) {
        ++seen.sample_full;
        return false;
    }
    look.serial = ++serials;
    ++e.looks;
    pending.emplace_back(look, false);
    pending_count.store(pending.size());
    return true;
}
std::optional<std::pair<Look, bool>> TakePending(u64 serial) {
    std::scoped_lock lock{names_mutex};
    const auto it = std::ranges::find(pending, serial, [](const auto& p) { return p.first.serial; });
    if (it == pending.end()) return std::nullopt;
    const auto found = *it;
    pending.erase(it);
    pending_count.store(pending.size());
    return found;
}
/// Used images where memory has something newer for a texel; under names_mutex.
std::deque<std::pair<u64, Range>> suspects;
} // Anonymous namespace

std::vector<Look> WantLooks(size_t max) noexcept try {
    std::vector<Look> out;
    if (!running.load(std::memory_order_relaxed) || !Checks()) return out;
    std::scoped_lock lock{names_mutex};
    const auto look_at = [&](Entry& e, bool older) {
        // (of an image in many pieces: a few of them, others the next time)
        for (size_t i = 0; i < (std::min<size_t>)(e.shows.size(), 8); ++i) {
            const Shows& s = e.shows[(e.looks * 8 + i) % e.shows.size()];
            if (auto look = LookAt(e, {s.place, s.place + s.size}, Memory, older); look && Send(e, *look)) return out.push_back(*look), true;
        }
        return false;
    };
    // An image with a planted fault at once. Then one after the other, 48 images further at most.
    for (PlantedImage* const planted : {&untold_image, &unmade_image}) {
        Entry* const e = planted->handle.load() ? Find(planted->handle.load()) : nullptr;
        const auto look = e ? LookAt(*e, {planted->lo.load(), planted->hi.load()}, Memory, planted == &untold_image) : std::nullopt;
        if (Look now = look.value_or(Look{}); look && Send(*e, now)) out.push_back(now);
        else planted->handle.store(0); // (gone, or something newer came)
    }
    for (int i = 0; i < 2 && !suspects.empty(); ++i) { // (the others have their turn too)
        const auto [handle, place] = suspects.front();
        suspects.pop_front();
        Entry* const e = Find(handle);
        auto look = e ? LookAt(*e, place, Memory, true) : std::nullopt;
        if (!look) continue; // (loaded since)
        look->used = true;
        if (Send(*e, *look)) out.push_back(*look);
    }
    auto it = images.upper_bound(next_look.load());
    const u64 now = pictures.load(std::memory_order_relaxed);
    for (int i = 0; i < 48 && out.size() < max && !images.empty(); ++i, ++it) {
        if (it == images.end()) it = images.begin();
        Entry& e = by_handle.at(it->second);
        next_look.store(it->first);
        if (e.shows.empty()) continue;
        if (!look_at(e, false) && now % 4 == 0) (void)look_at(e, true);
    }
    if (untold_store.hi.load() != 0) {
        for (auto& [order, handle] : images) {
            if (Entry& e = by_handle.at(handle); OverUntoldStore(e)) {
                if (auto look = LookAt(e, {untold_store.lo.load(), untold_store.hi.load()}, Memory, false); look && Send(e, *look)) out.push_back(*look);
                break;
            }
        }
    }
    seen.looks_none += out.empty();
    return out;
} catch (...) {
    return {};
}

std::vector<Look> WantPair(u64 from, u64 to) noexcept try {
    std::vector<Look> out;
    if (!running.load(std::memory_order_relaxed) || !Checks()) return out;
    std::scoped_lock lock{names_mutex};
    Entry *const a = Find(from), *const b = Find(to);
    static u64 last = Nowhere; // (one a picture: it can end a render pass)
    const u64 now = pictures.load(std::memory_order_relaxed);
    if (!a || !b || a == b || last == now) return out;
    for (const Shows& s : b->shows) {
        auto look = LookAt(*b, {s.place, s.place + s.size}, a->name, false);
        if (!look || look->sides[1].handle == 0 || !Send(*b, *look)) continue;
        last = now;
        out.push_back(*look);
        break;
    }
    return out;
} catch (...) {
    return {};
}

bool BeginLook(const Look& look, std::span<u8> memory) noexcept {
    {
        const Stripes stripes{look.place, look.size};
        if (stripes) {
            std::memcpy(memory.data(), backing + look.place, look.size);
            if (StillSo(look.place, look.size, look.sides[0].key, look.sides[1].key, look.older)) return true;
        }
        ++(stripes ? seen.looks_lost_race : seen.looks_busy);
    }
    (void)TakePending(look.serial);
    return false;
}

/// Pairs of images between which a copy moves texels to other addresses, and images whose looks MOVE refuses: by first address.
/// Under names_mutex.
static std::map<std::pair<u64, u64>, u64> moved_pairs;
static std::map<std::tuple<std::string, u64, u64>, u64> refused_at;
static void NoteMoved(const Entry& from, const Entry& to) {
    if (const std::pair key{from.begin, to.begin}; moved_pairs.size() < MostMovedPairs || moved_pairs.contains(key)) ++moved_pairs[key];
    else ++seen.pair_detail_full;
}
static void ReportPairs() {
    std::string moved, refused;
    std::scoped_lock lock{names_mutex};
    std::vector<std::pair<u64, std::string>> most;
    const auto take = [&](std::string& out) {
        std::ranges::sort(most, std::greater{}, [](const auto& m) { return m.first; });
        for (size_t i = 0; i < (std::min<size_t>)(most.size(), 12); ++i) out += fmt::format(" {}={}", most[i].second, most[i].first);
        most.clear();
    };
    for (const auto& [key, times] : moved_pairs) most.emplace_back(times, fmt::format("{:#x}->{:#x}", key.first, key.second));
    take(moved);
    for (const auto& [key, times] : refused_at) most.emplace_back(times, fmt::format("{}:{:#x},{:#x}", std::get<0>(key), std::get<1>(key), std::get<2>(key)));
    take(refused);
    LOG_INFO(HW_GPU, "coh_book copies that move texels to other addresses (from->to=times):{}; looks refused (why:image,partner=times):{}", moved.empty() ? " none" : moved, refused.empty() ? " none" : refused);
}

void RefusedLook(const Look& look, const char* why) noexcept {
    (void)TakePending(look.serial);
    ++seen.looks_refused;
    std::scoped_lock lock{names_mutex};
    if (refused_looks.size() < 64 || refused_looks.contains(why)) ++refused_looks[why];
    else ++seen.sample_full;
    const auto first = [](const Look::Side& s) { const Entry* const e = s.handle ? Find(s.handle) : nullptr; return e ? e->begin : 0; };
    if (const std::tuple key{std::string{why}, first(look.sides[0]), first(look.sides[1])}; refused_at.size() < 1024 || refused_at.contains(key)) ++refused_at[key];
    else ++seen.sample_full;
    const std::string_view reason{why};
    if (Entry* const e = Find(look.sides[0].handle); e && (reason == "layout" || reason == "samples" || reason == "converted")) e->unsavable = true;
}

void EndLook(const Look& look, std::span<const u8> a, std::span<const u8> b, bool gaps, bool other_order, u64 moved, bool packed) noexcept {
    const auto state = TakePending(look.serial);
    if (!state || !running.load(std::memory_order_relaxed)) return;
    if (state->second) {
        ++seen.looks_touched;
        return;
    }
    const bool memory = look.sides[1].handle == 0;
    if (gaps && !memory) { // (their gaps lie apart: nothing to compare there. Of memory's bytes the gaps kept what they had)
        ++seen.looks_gaps;
        return;
    }
    // Where `b` has the byte: in the other order bits 5 and 6 of its offset change places. A partner behind the look says nothing.
    const auto at_b = [&](u64 i) {
        if (!other_order) return i;
        const u64 offset = look.sides[1].offset + i;
        return ((offset & ~u64{0x60}) | (offset & 0x20) << 1 | (offset & 0x40) >> 1) - look.sides[1].offset;
    };
    const auto word = [](std::span<const u8> bytes, u64 at) {
        u32 value;
        std::memcpy(&value, bytes.data() + (at & ~u64{3}), 4);
        return value;
    };
    u64 other = 0, first = 0, compared = 0, form = 0;
    for (u64 i = 0; i < look.size; ++i) {
        const u64 j = at_b(i);
        if (j >= look.size) continue;
        ++compared;
        if (a[i] == b[j]) continue;
        if (packed && VideoCommon::Move::SameNumbers(word(a, i), word(b, j))) ++form;
        else if (other++ == 0) first = i;
    }
    compared = (std::min)(compared, moved); // (where a view has no texel both sides are memory's own bytes)
    if (compared == 0) {
        ++seen.looks_empty;
        return;
    }
    const std::string bytes = other ? NameText(look.sides[0].key) + " " + Hex(a.data() + first, look.size - first) + " " + NameText(look.sides[1].key) + " " + Hex(b.data() + first, look.size - first) : std::string{};
    if (look.older && look.used) { // what `image_old` cannot say: whether the used bytes were really others
        ++seen.used_older;
        ++(other ? seen.used_older_differs : seen.used_older_equal);
        if (other) Differ(Differs::UsedOlder, look.place + first, other, "used with these bytes", bytes);
        return;
    }
    if (look.older) {
        ++seen.look_older;
        if (other == 0) {
            ++seen.older_equal; // (it has the bytes: a load nobody told of, or the same was written again)
            if (untold_image.Is(look)) Found(Fault::Untold);
        } else {
            ++seen.older_differs; // (the old rules leave an image with older bytes; whether it is used, `image_old` says)
        }
        return;
    }
    ++seen.looks;
    seen.look_other_order += other_order;
    {
        std::scoped_lock lock{names_mutex};
        if (Entry* const e = Find(look.sides[0].handle)) seen.look_images += !std::exchange(e->looked, true);
    }
    ++(memory ? seen.look_memory : look.sides[1].buffer ? seen.look_pair_buffer : seen.look_pair_image);
    seen.look_bytes += compared;
    seen.look_other_form += form;
    seen.look_nonzero += std::ranges::any_of(b, [](u8 x) { return x != 0; });
    if (other == 0) return;
    ++(memory ? seen.wrong_image : seen.wrong_pair);
    if (unmade_image.Is(look)) Found(Fault::Unmade);
    FoundStore(look.place + first, look.place + first + 1);
    Differ(memory ? Differs::WrongImage : Differs::WrongPair, look.place + first, other, "-", bytes);
}

/// The shaders' writes into buffer copies, the last ones; and what images lack because of them: by binding, program and image.
struct Writer {
    u64 lo{}, hi{}, begin{}, size{}, program{};
    bool guessed{};
};
static std::mutex taken_mutex; ///< Over all of this
static std::array<Writer, 4096> writers;
static u64 next_writer = 0;
struct Taken {
    u64 bytes{}, uses{}, pictures{}, last{Nowhere};
};
static std::map<std::tuple<u64, u64, u64, u64, bool>, Taken> taken; ///< Binding's address and size, program, image, guessed
static void NoteWriter(std::span<const Part> places, u64 begin, u64 end) {
    if (!Checks()) return;
    std::scoped_lock lock{taken_mutex};
    for (const Part& r : places) writers[next_writer++ % writers.size()] = {r.lo, r.hi, begin, end - begin, last_program, bound_now.guessed};
}
/// Under taken_mutex: the last one that met [lo, hi), or nobody.
static Writer LastWriter(u64 lo, u64 hi) {
    for (u64 back = 1; back <= (std::min<u64>)(next_writer, writers.size()); ++back) {
        const Writer& w = writers[(next_writer - back) % writers.size()];
        if (w.lo < hi && lo < w.hi) return w;
    }
    return {};
}
/// The old rules read memory into the buffer copy there. Has it something newer itself, by a shader's write?
static void BufferLoadCompared(Name buffer, const Range& r) {
    if (!Checks()) return;
    std::vector<Book::Piece> pieces;
    The().Look(r.lo, r.hi, pieces, 256);
    for (const auto& p : pieces) {
        const bool own = std::any_of(p.what.hold.begin(), p.what.hold.end(), [&](Key k) { return Book::NameOf(k) == buffer; });
        if (!own || p.what.hold.Has(Memory)) continue;
        seen.buffer_load_older_bytes += p.hi - p.lo;
        Writer by;
        {
            std::scoped_lock lock{taken_mutex};
            by = LastWriter(p.lo, p.hi);
        }
        if (by.size != 0 && !by.guessed) seen.buffer_load_older_sure += p.hi - p.lo;
        Differ(Differs::BufferLoadedOlder, p.lo, p.hi - p.lo, "memory read over its own newer bytes",
               fmt::format("written by {:#x}+{:#x} ({}; program {:#x})", by.begin, by.size, by.size == 0 ? "older than the list" : by.guessed ? "guessed" : "sure", by.program));
    }
}
/// What a store meets that a page's mark does not let pass: one of 16 is looked at.
static void SampleStore(u64 lo, u64 hi) {
    static thread_local u32 nr = 0;
    if (!Checks() || (++nr & 15) != 0 || !The().Marked(lo, hi)) return;
    ++seen.hits_sampled;
    std::vector<Book::Piece> pieces;
    The().Look(lo, hi, pieces, 1);
    if (pieces.empty()) return;
    const Stretch& s = pieces.front().what;
    const auto kind = [&](Kind wanted) { return std::any_of(s.hold.begin(), s.hold.end(), [&](Key k) { return The().KindOf(Book::NameOf(k)) == wanted; }); };
    if (kind(Kind::Buffer)) {
        ++seen.hits_buffer;
        std::scoped_lock lock{taken_mutex};
        seen.hits_buffer_guessed += LastWriter(lo, hi).guessed;
    } else if (kind(Kind::Image)) {
        ++seen.hits_image;
        for (const Key k : s.hold) seen.rest_stores += The().KindOf(Book::NameOf(k)) == Kind::Image && OnRest(Book::NameOf(k), lo, hi);
    } else if (s.hold.Has(Lost)) {
        ++seen.hits_nobody;
    } else {
        ++(s.hold.count == 1 && s.due.size() == 0 ? seen.hits_memorys : seen.hits_other);
    }
}
/// [lo, hi): an image lacks what a buffer copy has.
static void TakenFrom(u64 lo, u64 hi, u64 image) {
    std::scoped_lock lock{taken_mutex};
    const Writer by = LastWriter(lo, hi);
    const std::tuple key{by.begin, by.size, by.program, image, by.guessed};
    if (taken.size() >= 1024 && !taken.contains(key)) {
        ++seen.sample_full;
        return;
    }
    Taken& t = taken[key];
    t.bytes += hi - lo;
    ++t.uses;
    t.pictures += std::exchange(t.last, pictures.load()) != pictures.load();
}
[[maybe_unused]] static void ForgetTaken() {
    std::scoped_lock lock{taken_mutex};
    next_writer = 0;
    taken.clear();
}
static void ReportTaken(u64 count) {
    std::vector<std::pair<decltype(taken)::key_type, Taken>> most;
    {
        std::scoped_lock lock{taken_mutex};
        most.assign(taken.begin(), taken.end());
    }
    std::ranges::sort(most, std::greater{}, [](const auto& t) { return t.second.bytes; });
    for (size_t i = 0; i < (std::min<size_t>)(most.size(), 8); ++i) {
        const auto& [begin, size, program, image, guessed] = most[i].first;
        const Taken& t = most[i].second;
        LOG_INFO(HW_GPU, "coh_book taken from images by a shader's write {:#x}+{:#x} ({}; program {:#x}): image at {:#x}, {} bytes a picture over all, {} in each of its {} pictures, {} pieces",
                 begin, size, size == 0 ? "older than the list" : guessed ? "guessed" : "sure", program, image, t.bytes / count, t.bytes / t.pictures, t.pictures, t.uses);
    }
    std::string nowhere;
    {
        std::scoped_lock lock{names_mutex};
        size_t shown = 0;
        for (const auto& [at, times] : without_memory) {
            if (shown++ == 8) break;
            nowhere += fmt::format(" {:#x}={}", at, times);
        }
    }
    LOG_INFO(HW_GPU, "coh_book images written that have no memory (address=times):{}", nowhere.empty() ? " none" : nowhere);
}

void ImageTexels(u64 handle, std::vector<Texels> texels) noexcept try {
    std::ranges::sort(texels, {}, &Texels::lo); // (levels and layers come one after the other)
    std::scoped_lock lock{names_mutex};
    if (Entry* const e = Find(handle)) e->texels = std::make_shared<const std::vector<Texels>>(std::move(texels));
} catch (...) {
}

/// Memory has something newer in [lo, hi) of the places than the image that is used. By level, and what has no texel at all: the
/// place of an image is its whole range, also the padding under its last row and, of one slice of a volume, the other slices.
static void SortOld(u64 handle, const std::vector<Shows>& shows, const std::vector<Texels>& texels, u64 lo, u64 hi) {
    u64 all = 0;
    Range first{};
    for (const Shows& s : shows) {
        const u64 a = (std::max)(lo, s.place), b = (std::min)(hi, s.place + s.size);
        if (a >= b) continue;
        const u64 begin = a - s.place + s.offset, end = b - s.place + s.offset;
        for (auto t = std::ranges::upper_bound(texels, begin, {}, &Texels::hi); t != texels.end() && t->lo < end; ++t) {
            const u64 from = (std::max)(begin, t->lo), to = (std::min)(end, t->hi);
            if (from >= to) continue;
            (t->level == 0 ? seen.old_level0_bytes : seen.old_mips_bytes) += to - from;
            all += to - from;
            if (first.hi == 0) first = {from - s.offset + s.place, to - s.offset + s.place};
        }
    }
    seen.old_no_texel_bytes += (hi - lo) - (std::min)(all, hi - lo);
    if (all == 0) return;
    Differ(Differs::ImageOld, first.lo, first.hi - first.lo, "used without loading what memory has");
    std::scoped_lock lock{names_mutex};
    Entry* const e = Find(handle);
    if (!e || e->suspect_from > pictures.load()) return;
    if (suspects.size() >= 32) {
        ++seen.sample_full;
        return;
    }
    e->suspect_from = pictures.load() + 16;
    suspects.push_back({handle, first});
}

bool ImageUsed(u64 handle, bool by_layer) noexcept try {
    if (!running.load(std::memory_order_relaxed) || !Checks()) return false;
    const Timed timed{Work::Use};
    ++seen.uses;
    const u64 now = pictures.load(std::memory_order_relaxed);
    Name name;
    bool count;
    Shows first;
    std::vector<Shows> shows;
    std::shared_ptr<const std::vector<Texels>> texels;
    bool wants = false;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(handle);
        if (!e || e->shows.empty()) return false;
        name = e->name;
        first = e->shows[(now + e->looks) % e->shows.size()];
        count = e->lacked_at != now + 1;
        seen.images_used += !std::exchange(e->used, true);
        e->lacked_at = now + 1; // (counted once a picture)
        if (count) shows = e->shows, texels = e->texels, seen.used_by_range += !e->gobs;
    }
    if (!count) return false;
    ++seen.place_looks;
    if (PlaceOf(first.device) != first.place) {
        ++seen.place_wrong;
        Found(Fault::Place);
        Differ(Differs::WrongPlace, first.place, first.size, "at another place");
        return false;
    }
    std::vector<Range> lacks;
    u64 nobodys = 0;
    const auto parts = Places(shows);
    const u64 bytes = [&] {
        const Timed inner{Work::BookUse};
        return The().Lacking(name, parts, lacks, 64, &nobodys);
    }();
    if (by_layer) {
        seen.lacking_by_layer += bytes;
        return false;
    }
    seen.used_bytes += SizeOf(parts);
    seen.used_nobody_bytes += nobodys;
    if (bytes == 0) return false;
    ++seen.uses_lacking;
    seen.lacking_bytes += bytes;
    std::vector<Book::Piece> pieces;
    for (const Range& r : lacks) {
        The().Look(r.lo, r.hi, pieces, 16);
        for (const auto& p : pieces) {
            const u64 size = p.hi - p.lo;
            switch (The().KindOf(Book::NameOf(p.what.hold.key[0]))) {
            case Kind::Memory:
                seen.lacking_from_memory += size;
                wants |= !texels;
                if (!texels) seen.old_unsorted_bytes += size;
                else SortOld(handle, shows, *texels, p.lo, p.hi);
                break;
            case Kind::Image: seen.lacking_from_image += size; break;
            case Kind::Buffer:
                seen.lacking_from_buffer += size;
                TakenFrom(p.lo, p.hi, first.device);
                break;
            case Kind::Save: seen.lacking_from_save += size; break;
            case Kind::Lost: seen.lacking_from_nobody += size; break;
            default: seen.lacking_other += size; break;
            }
        }
    }
    // Said to be loaded, and it was not: where memory has other bytes than the image could have.
    const auto in_memory = std::ranges::find_if(lacks, [&](const Range& r) {
        The().Look(r.lo, r.hi, pieces, 1);
        return !pieces.empty() && pieces.front().what.hold.Has(Memory);
    });
    if (any_plant && in_memory != lacks.end() && unmade_image.handle.load() == 0 && Planted(Fault::Unmade)) {
        for (const Part& p : Places(shows)) {
            const u64 lo = (std::max)(p.lo, in_memory->lo), hi = (std::min)(p.hi, in_memory->hi);
            if (lo < hi) The().Copied(Memory, name, {lo, hi, p.edge});
        }
        unmade_image.Set(handle, *in_memory);
    }
    return wants;
} catch (...) {
    return false;
}

/// What differed: looked at once more, some pictures later.
struct Again {
    u64 device{}, size{}, picture{};
};
static std::vector<Again> second_looks; ///< The recording thread's
constexpr size_t MostSecondLooks = 8;
constexpr u64 SecondAfter = 4;

std::pair<u64, u64> WantBuffer() noexcept {
    if (!running.load(std::memory_order_relaxed) || !Checks()) return {};
    if (!second_looks.empty() && pictures.load() >= second_looks.front().picture + SecondAfter) return {second_looks.front().device, second_looks.front().size};
    std::scoped_lock lock{names_mutex};
    // One buffer after the other, at most 64 KiB of each.
    const auto next = buffers.After({last_buffer.load(std::memory_order_relaxed), ~u64{0}});
    if (!next) return {};
    last_buffer.store(next->first.first);
    const Entry& e = by_handle.at(next->second);
    std::vector<Book::Piece> pieces;
    for (const Shows& s : e.shows) {
        if (s.place == Nowhere) continue;
        The().Look(s.place, s.place + s.size, pieces, 64);
        for (const auto& p : pieces) {
            if (p.what.hold.Has(e.name | s.edge) && p.what.hold.Has(Memory)) return {s.device + (p.lo - s.place), (std::min<u64>)(p.hi - p.lo, 64 << 10)};
        }
    }
    return {};
}

void CompareBuffer(u64 begin, std::span<const u8> bytes) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const bool again = !second_looks.empty() && second_looks.front().device == begin && second_looks.front().size == bytes.size();
    if (again) second_looks.erase(second_looks.begin());
    const auto second = [&](const char* says) {
        if (again && !quiet) LOG_INFO(HW_GPU, "coh_book second look at the buffer copy {:#x}+{:#x} in picture {}: {}", begin, bytes.size(), pictures.load(), says);
    };
    for (const BufferPart& part : BuffersOver(begin, begin + bytes.size())) {
        if (part.places.size() != 1) continue;
        const Part r = part.places.front();
        const auto own = bytes.subspan(part.begin - begin, r.hi - r.lo);
        std::vector<u8> memory, copy;
        bool still = false;
        {
            const Stripes stripes{r.lo, r.hi - r.lo};
            if (!stripes) {
                ++seen.looks_busy;
                continue;
            }
            memory.assign(backing + r.lo, backing + r.hi);
            copy.assign(own.begin(), own.end());
            still = StillSo(r.lo, r.hi - r.lo, part.name | r.edge, Memory, false);
        }
        if (!still) {
            if (again) second("the book does not name both any more");
            else ++seen.looks_lost_race;
            continue;
        }
        ++seen.look_buffers;
        seen.look_bytes += copy.size();
        seen.look_nonzero += std::ranges::any_of(copy, [](u8 x) { return x != 0; });
        if (copy == memory) {
            second("the same now");
            continue;
        }
        second("still another");
        ++seen.wrong_buffer;
        const u64 at = static_cast<u64>(std::ranges::mismatch(copy, memory).in1 - copy.begin());
        FoundStore(r.lo + at, r.lo + at + 1);
        if (!again && second_looks.size() < MostSecondLooks) second_looks.push_back({begin, bytes.size(), pictures.load()});
        else if (!again) ++seen.sample_full;
        Differ(Differs::WrongBuffer, r.lo + at, copy.size() - at, "-", "buffer " + Hex(copy.data() + at, copy.size() - at) + " memory " + Hex(memory.data() + at, copy.size() - at) + (page_closed(memory_context, (r.lo + at) / PageSize, (part.begin + at) / PageSize) ? ", page closed" : ", page OPEN"));
    }
}

void BeforeLanding(u64 device_page) noexcept {
    if (!running.load(std::memory_order_relaxed) || !Checks()) return;
    before_place = PlaceOf(device_page * PageSize);
    if (before_place != Nowhere) std::memcpy(before.data(), backing + before_place, PageSize);
}

void Fence() noexcept {
    if (!running.load(std::memory_order_relaxed) || !Checks()) return;
    const u64 unsafe = The().Unsafe();
    ++seen.fences;
    seen.fence_unsaved_bytes += unsafe;
    seen.fence_unsaved_most.store((std::max)(seen.fence_unsaved_most.load(), unsafe));
}

/// All that must be zero, for the verdict and for the drill's scene without a fault alike.
[[nodiscard]] static u64 WrongSoFar() {
    return seen.bind_bad + seen.bind_overflow + seen.layout_invalid + seen.wrong_image + seen.wrong_pair + seen.wrong_buffer + seen.shader_wrong + seen.report_not_struck + seen.report_copy_overlap + seen.place_wrong + seen.wrong_handover;
}
static const char* Verdict(const Counts& c) {
    if (WrongSoFar() || c.left_behind) return "WRONG";
    if (!Checks()) return "CHECKS_OFF";
    if (c.room_lost_bytes) return "ROOM_LOST";
    if (c.no_room || c.no_mask_room || c.all_busy || seen.reports_forgotten ||
        seen.bind_hist_full || seen.twice_full || seen.nowhere_full || seen.pair_detail_full || seen.sample_full) return "CAPPED";
    if (seen.nowhere_unknown || seen.bound_nobody || seen.bound_gone) return "UNRESOLVED_OUTPUT";
    return seen.look_images >= 100 && seen.look_pair_image && seen.look_buffers ? "RIGHT" : "TOO_FEW_LOOKS";
}
static void Report(bool last) {
    Core::Memory::KernelStores::Report();
    if constexpr (!CohBook::Counting) return;
    const u64 count = (std::max<u64>)(pictures.load(), 1);
    const Counts c = The().Read();
    std::string text;
#define X(name) text += std::string{" "} + #name + "=" + std::to_string(seen.name.load());
    BOOK_SEEN(X)
#undef X
    LOG_INFO(HW_GPU, "coh_book pictures={}{}{}", count, last ? " end" : "", text);
    LOG_INFO(HW_GPU,
             "coh_book rules writes={} sure={} alone={} repeated={} left={} left_bytes={} stores={} unheard={} saves={} landings={} overtaken={} overtaken_bytes={} "
             "seventh_save={} seventh_holder={} all_busy={} spilled={} max_holders={} opened={} refused_open={} given_away={} left_behind={} no_room={}",
             c.writes, c.sure, c.alone, c.repeated, c.left, c.left_bytes, c.stores, c.unheard, c.saves, c.landings, c.overtaken, c.overtaken_bytes,
             c.seventh_save, c.seventh_holder, c.all_busy, c.spill_holders, c.max_holders, c.opened, c.refused_open, c.given_away, c.left_behind, c.no_room);
    LOG_INFO(HW_GPU, "coh_book repeated rows: bands={} nodes saved={} expanded={}", c.bands, c.rows_joined, c.rows_split);
    LOG_INFO(HW_GPU, "coh_book outstanding saves: peak={} spilled={} bytes={} image={} buffer={} report={}; allowed holder eviction={}",
             c.due_most, c.seventh_save, c.due_extra_bytes, c.due_image_bytes, c.due_buffer_bytes, c.due_report_bytes, c.seventh_holder - c.all_busy);
    LOG_INFO(HW_GPU, "coh_book mixed pages named={} takes={} folds={} writes={}", c.mixed_named, c.mixed_taken, c.mixed_folded, c.mixed_written);
    LOG_INFO(HW_GPU, "coh_book page masks: stores by a bit={} looked again={}; pages named={} folded={}; no room={} (fence_unsaved_* counts bytes that only a bit gives to memory as unsaved)", c.inked, c.looked_again, c.masks, c.folds, c.no_mask_room);
    LOG_INFO(HW_GPU,
             "coh_book nobody now={} lost={} lost_bytes={} untaken_bytes={} both={} unmerged_bytes={} against={} against_bytes={} room_lost_bytes={}; walks over_1024={} longest_hold={} "
             "breaths={} thinned={} thinned_bytes={} room_passes={} room_joined={} hold_max_ns={} holds_over_100us={} (one hold of 256 is timed)",
             The().Nobodys(), c.lost, c.lost_bytes, c.untaken_bytes, c.both, c.unmerged_bytes, c.against, c.against_bytes, c.room_lost_bytes, c.over_crowded, c.longest_hold,
             c.breaths, c.thinned, c.thinned_bytes, c.room_passes, c.room_joined, c.hold_max_ns, c.holds_over_100us);
    const auto of = [](Work work) -> const Spent& { return spent[static_cast<size_t>(work)]; };
    const auto each = [&](Work work) { return of(work).ns.load() / (std::max<u64>)(of(work).calls.load(), 1); };
    LOG_INFO(HW_GPU, "coh_book book only ns: store {} ({} samples, 1/63) accept {} ({} calls) use Lacking {} ({} calls); mask tables reused {}",
             each(Work::BookStore), of(Work::BookStore).calls.load(), each(Work::BookAccept), of(Work::BookAccept).calls.load(),
             each(Work::BookUse), of(Work::BookUse).calls.load(), c.inks_reused);
    LOG_INFO(HW_GPU, "coh_book cost ns: a draw {} a store {} a use {}; us a picture {:.1f}; stretches {} most {} longest walk {} ({} over {:#x}+{:#x}); bytes {} {}",
             each(Work::Draw), each(Work::Store), each(Work::Use),
             static_cast<double>(of(Work::Draw).ns.load() + of(Work::Store).ns.load() + of(Work::Use).ns.load()) / 1000.0 / static_cast<double>(count),
             The().Stretches(), c.most, c.longest, event_names[(std::min<size_t>)(c.longest_event, event_names.size() - 1)], c.longest_lo, c.longest_hi - c.longest_lo, The().Bytes(), The().Bytes() > The().limit ? "OVER THE LIMIT" : "within the limit");
    std::string kinds, last_picture, refused;
    for (size_t i = 0; i < DiffersCount; ++i) {
        const u64 all = differs[i].load(), whole = last ? differs_before[i].load() : all;
        kinds += std::string{" "} + differs_names[i] + "=" + std::to_string(whole);
        if (all != whole) last_picture += std::string{" "} + differs_names[i] + "=" + std::to_string(all - whole);
    }
    {
        std::scoped_lock lock{names_mutex};
        for (const auto& [why, times] : refused_looks) refused += " " + why + "=" + std::to_string(times);
    }
    LOG_INFO(HW_GPU, "coh_book differs:{}", kinds);
    ReportTaken(count);
    ReportBindings(count);
    if (SaveLengths::on) SaveLengths::Report(count);
    ReportTwice(count);
    ReportPairs();
    ReportOperating();
    ReportTexels();
    BookDoor::Report();
    ReportDecided();
    if (last) LOG_INFO(HW_GPU, "coh_book differs after the last picture (taking down):{}", last_picture.empty() ? " none" : last_picture);
    LOG_INFO(HW_GPU, "coh_book looks refused by MOVE:{}", refused.empty() ? " none" : refused);
    std::string ran;
    const auto check = [&](const char* name, u64 times) { ran += std::string{" "} + name + "=" + (times ? "EXERCISED" : "NOT_EXERCISED"); };
    check("image_memory", seen.look_memory);
    check("image_image", seen.look_pair_image);
    check("image_buffer", seen.look_pair_buffer);
    check("buffer_memory", seen.look_buffers);
    check("image_older", seen.look_older);
    check("landings", seen.land_agreed_bytes);
    check("overtaken", c.overtaken);
    check("places", seen.place_looks);
    check("shaders", seen.shader_looks);
    check("reports", seen.reports_landed);
    check("reports_dropped", seen.reports_dropped);
    check("written_twice", c.both);
    check("handover", seen.handover_compared_bytes);
    check("given_away", seen.given_away);
    check("masked_store", c.inked);
    check("mask_reuse", c.inks_reused);
    const auto share = [](u64 part, u64 all) { return all == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(all); };
    const u64 used = seen.used_bytes, lacks = seen.lacking_bytes, nobodys = seen.used_nobody_bytes;
    // RIGHT says: what the book names and what was looked at is right. How much that is stands beside it.
    LOG_INFO(HW_GPU, "coh_book verdict {}{}: of the bytes of used images it names their image as newest for {:.1f} %, nobody for {:.1f} %, others for {:.1f} %; looked at {} of {} used images, {} MB; handed over beside memory {} bytes;{}",
             any_plant ? "PLANTED " : "", Verdict(c),
             share(used - (std::min)(used, lacks), used), share(nobodys, used), share(lacks - (std::min)(lacks, nobodys), used), seen.look_images.load(), seen.images_used.load(),
             seen.look_bytes >> 20, seen.handover_compared_bytes.load(), ran);
    if (!any_plant) return;
    std::string faults;
    for (size_t i = 0; i < plants.size(); ++i) {
        if (!plants[i].on) continue;
        // (programs and reports are deaf all the time: planted at each strike that did not reach one)
        const u64 planted = i == static_cast<size_t>(Fault::Shader) ? c.kept_shader : i == static_cast<size_t>(Fault::Report) ? c.kept_report : plants[i].planted.load();
        faults += fmt::format(" {}={}/{}{}", fault_names[i], plants[i].found.load(), planted, plants[i].found ? "" : planted ? " NOT_FOUND" : " NOT_EXERCISED");
    }
    LOG_INFO(HW_GPU, "coh_book planted (found/planted):{}", faults);
}

void Frame() noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    for (size_t i = 0; i < DiffersCount; ++i) differs_before[i].store(differs[i].load());
    static bool told = false; // (once: no game that was measured came near it)
    if (const auto [before, after] = The().KeepRoom(false); before && !std::exchange(told, true)) {
        LOG_INFO(HW_GPU, "coh_book outgrew its {} MiB in picture {}: {} pieces, {} left after forgetting", The().limit >> 20, pictures.load(std::memory_order_relaxed), before, after);
    }
    if (SaveLengths::on) SaveLengths::FrameEnd(pictures.load(std::memory_order_relaxed) + 1);
    const u64 picture = pictures.fetch_add(1, std::memory_order_relaxed) + 1;
#ifdef NX2_COH_DIAG
    if (picture % 600 == 0) ReportWays();
#endif
    if (picture % 1800 == 0) Report(false);
}
