// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

namespace VideoCommon::CohBook::Feed {
struct Wait;
static thread_local bool off_recorder = false;
std::string_view CoverOption() noexcept {
    static const std::string option = [] {
        const char* const value = std::getenv("EDEN_NX2_BOOK");
        const std::string_view text{value ? value : ""};
        return std::string{text.find("+cover") != text.npos && (text.starts_with("paper") || text.starts_with("op")) ? text : std::string_view{}};
    }();
    return option;
}
namespace {

constexpr u64 PageSize = 4096;
constexpr u64 Nowhere = ~u64{0};

std::atomic<bool> running{};
/// EDEN_NX2_BOOK_CHECKS=0, with EDEN_NX2_BOOK=decide only and without planted faults: nothing is asked, compared or timed that only the log
/// reads. Whatever a rule, a repair or a count of lost bytes goes by does not ask this. The drill at the start always has them on.
/// =answers: off as well, but one in 256 answers that were carried on is worked out again (MapOf).
#ifdef NX2_COH_DIAG
std::atomic<bool> checks_on{true}, answers_on{true};
[[nodiscard]] bool Checks() noexcept {
    return checks_on.load(std::memory_order_relaxed);
}
#else
[[nodiscard]] constexpr bool Checks() noexcept { return false; }
constexpr struct {
    [[nodiscard]] constexpr bool load(std::memory_order) const noexcept { return false; }
} answers_on;
#endif
std::atomic<u64> pictures{};
const u8* (*pointer_of)(void*, u64) = nullptr;
bool (*page_closed)(void*, u64, u64) = nullptr;
std::mutex* (*stripe_of)(const u8*) = nullptr;
void* memory_context = nullptr;
const u8* backing = nullptr;
u64 backing_size = 0;
Book* active = nullptr; ///< The process's, or the drill's own
Book& The() noexcept {
    return *active;
}

/// How a view loses a part of its place: the device pages lose their memory, or have other memory; or its own list says so.
enum class Unplaced : u8 { Unmapped, Replaced, Listed, Count };
/// Why what it alone has there is not saved: nobody asked for it before; it could not be read from (deleted at once, or on a thread that cannot
/// record); no room; its page was open; its page has other memory; the saver refused it.
enum class NotSaved : u8 { NobodyAsked, Unreadable, NoRoom, PageOpen, PageMoved, Refused, Count };
/// Device bytes [device, device + size) lie at `place` of the backing, in one piece.
struct Shows {
    u64 device{}, place{}, size{};
    u64 offset{}; ///< In the entry
    u32 edge{};   ///< The book's: stays with this run as long as it lies here
    bool operator==(const Shows&) const = default;
};
/// Runs that go on in the address, the memory and the view's bytes are one, with one edge: a mapping that went and came back leaves no cuts. By device address.
void JoinRuns(std::vector<Shows>& shows) {
    const auto goes_on = [](const Shows& o, const Shows& s) {
        if (o.device + o.size != s.device || o.offset + o.size != s.offset) return false;
        return o.place == Nowhere ? s.place == Nowhere : o.place + o.size == s.place && o.edge == s.edge;
    };
    size_t kept = 0;
    u64 reached = 0, longest = 0;
    bool twice = false; // an address at two offsets: the run it goes on from need not be the last one
    for (size_t i = 0; i < shows.size(); ++i) {
        const Shows s = shows[i];
        twice |= s.device < reached;
        Shows* to = nullptr;
        for (size_t at = kept; at > 0 && !to; --at) {
            Shows& o = shows[at - 1];
            if (goes_on(o, s)) to = &o;
            else if (!twice || o.device + longest < s.device) break;
        }
        if (to) to->size += s.size;
        else to = &(shows[kept++] = s);
        longest = (std::max)(longest, to->size);
        reached = (std::max)(reached, s.device + s.size);
    }
    shows.resize(kept);
}
/// What the caches call an entry, and where it lies in device addresses. The name is the book's.
/// Places of a view: its own list, or one that is kept with its entry and never changes. Copying it costs no row.
class Rows {
public:
    Rows() = default;
    Rows(std::vector<Part> rows) : own{std::move(rows)} {}
    Rows(std::shared_ptr<const std::vector<Part>> rows) : kept{std::move(rows)} {}
    [[nodiscard]] const std::vector<Part>& List() const noexcept { return kept ? *kept : own; }
    operator std::span<const Part>() const noexcept { return List(); }
    [[nodiscard]] auto begin() const noexcept { return List().begin(); }
    [[nodiscard]] auto end() const noexcept { return List().end(); }
    [[nodiscard]] size_t size() const noexcept { return List().size(); }
    [[nodiscard]] bool empty() const noexcept { return List().empty(); }

private:
    std::vector<Part> own;
    std::shared_ptr<const std::vector<Part>> kept;
};
struct Entry {
    Name name{};
    u32 kept{}; ///< How often a collector left it for want of a save (KeptUnsaved)
    NotSaved not_saved{}; ///< What the last try to save its sole bytes ended with (Leaving)
    /// Its save is refused for its kind of image: LossNumber and `version`, read before that look. While both are the same it is still alone
    /// on these bytes and still refused (NeverSaved). Not for what can pass: no room, an open page, rescaled, some layers only.
    std::optional<std::pair<u64, u64>> never_saved;
    What what{};
    bool unsavable{}; ///< MOVE and a save refuse it: 3D, multisampled, converted (RefusedLook)
    u64 lacked_at{}; ///< The picture it was last counted as lacking
    u64 looks{};     ///< How often its bytes were asked for
    bool looked{};   ///< They came at least once
    bool used{};     ///< ... it was used at least once
    u64 code{}; ///< Of a shader: memory's bytes when it entered, as one number
    u64 handle{}, other{};
    u64 begin{}, end{}; ///< Its device range (of a list: its hull)
    u64 order{};        ///< The later one of two buffers over the same bytes is the one in use
    std::vector<Shows> shows;  ///< By device address: its list, also where it has no memory just now (Nowhere)
    std::vector<Range> spans;  ///< Of an image: what of it `image_spans` has (SetPlace)
    u64 longest{};             ///< ... the longest of them
    bool twice{};              ///< It has one device address at two offsets: who names an address does not say which
    bool rising{};             ///< ... and the offsets rise with the addresses
    std::vector<Piece> list;   ///< Where its bytes lie as it was told, whether they are texels or not and mapped or not
    std::optional<std::vector<std::pair<u64, u64>>> cleared; ///< ClearSpans, for the next clear. None: nobody knows them
    std::shared_ptr<const std::vector<Texels>> gobs; ///< ImageShows, by `lo`: only these it shows. None: all of `list`
    std::shared_ptr<const std::vector<Bare>> bare; ///< ... of these the ones marked `rest`, by `at`. None: it has none
    s32 block{-1}; ///< GOBs in the height of a block, log2, as its cache said it with ImageShows; -1: no blocks. Only counted (CountOther)
    // Derived only from this entry's current placement; Set is the sole writer of the mapping.
    struct Resolved {
        u64 version;
        Reaches view;
        std::vector<Part> parts;
        u64 whole, reached;
    };
    u64 version{};
    std::vector<std::shared_ptr<const Resolved>> resolved; ///< ... of the parts asked for last (RowsOf), the one unused for longest first
    void Set(std::vector<Shows> now) {
        ++version;
        The().Placed(name, version);
        resolved.clear();
        JoinRuns(now);
        shows = std::move(now);
        longest = 0;
        twice = false;
        rising = true;
        u64 reached = 0, offset = 0;
        for (const Shows& s : shows) {
            rising &= std::exchange(offset, s.offset + s.size) <= s.offset;
            twice |= s.device < reached;
            reached = (std::max)(reached, s.device + s.size);
            longest = (std::max)(longest, s.size);
        }
    }
    std::shared_ptr<const std::vector<Texels>> texels; ///< By `lo`, once the check asked for them
    u64 suspect_from{};        ///< Its older bytes are looked at again from this picture on
};
// Temporary 3.7t diagnosis only. Observations never decide what is saved or landed.
namespace SaveLengths {
#ifdef NX2_COH_DIAG
const bool on = [] {
    const char* const value = std::getenv("EDEN_NX2_BOOK_SAVE_LENGTHS");
    return value && std::string_view{value} == "1";
}();
#else
constexpr bool on = false;
#endif
struct Writer { u64 begin, end, program; };
struct Sample {
    u64 base{};
    std::vector<Writer> writers;
};
using Evidence = std::shared_ptr<const Sample>;
struct Hits {
    u64 bindings{}, windows{}, matched{}, in_long{}, in_prefix{}, farthest{}, example{};
};
constexpr std::array<u64, 4> sizes{5312, 23216, 5328, 23360};
// 23,216: the audit did not establish the tag offset. Report bounds, not a guess.
constexpr std::array<u64, 4> tags{0x14b0, 0, 0x14c0, 0x58e4};
std::mutex mutex;
std::map<u64, Writer> writers;
std::map<std::pair<u64, u64>, Hits> hits;
std::array<u64, 4> exact{};
u64 runs{}, large{}, longest{}, multiple{}, unidentified{};
u64 frame_large{}, frame_longest{};

// Each observed long span appears exactly once per batch. Bound the scratch
// table even if the guest rotates through new addresses every picture.
using Span = std::pair<u64, u64>;
std::map<Span, u64> spans;
u64 batch{};
void ReportSpans() {
    if (spans.empty()) return;
    std::vector<std::pair<u64, Span>> ranked;
    ranked.reserve(spans.size());
    for (const auto& [span, count] : spans) ranked.emplace_back(count, span);
    std::ranges::sort(ranked, std::greater{});
    ++batch;
    for (const auto& [count, span] : ranked) {
        LOG_INFO(HW_GPU, "coh_book lengths batch={} begin={:#x} end={:#x} count={}",
                 batch, span.first, span.second, count);
    }
    spans.clear();
}

void Binding(u64 begin, u64 end, u64 program, bool window) {
    std::scoped_lock lock{mutex};
    if (std::ranges::find(sizes, end - begin) != sizes.end()) {
        auto& h = hits[{end - begin, program}];
        ++h.bindings;
        h.windows += window;
    }
    // Last observed writer at this device address in this picture, not an
    // assertion that the game has no other buffers or has not reused it.
    if (window) writers.erase(begin);
    else writers.insert_or_assign(begin, Writer{begin, end, program});
}
Evidence Capture(u64 begin, u64 end) {
    auto sample = std::make_shared<Sample>();
    sample->base = begin;
    std::scoped_lock lock{mutex};
    for (auto it = writers.lower_bound(begin); it != writers.end() && it->first < end; ++it) {
        sample->writers.push_back(it->second);
    }
    return sample;
}
void Joined(const Sample& sample, u64 start, u64 end, bool big) {
    const u64 size = end - start;
    start += sample.base;
    end += sample.base;
    std::scoped_lock lock{mutex};
    ++runs;
    large += big;
    if (big) {
        ++spans[{start, end}];
        if (spans.size() == 4096) ReportSpans();
    }
    frame_large += big;
    longest = (std::max)(longest, size);
    frame_longest = (std::max)(frame_longest, size);
    for (size_t i = 0; i < sizes.size(); ++i) exact[i] += size == sizes[i];
    u64 contained = 0;
    auto it = std::ranges::lower_bound(sample.writers, start, {}, &Writer::begin);
    for (; it != sample.writers.end() && it->begin < end; ++it) {
        if (it->end > end) continue;
        ++contained;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (it->end - it->begin != sizes[i]) continue;
            auto& h = hits[{sizes[i], it->program}];
            ++h.matched;
            if (!big) continue;
            ++h.in_long;
            const u64 distance = end - (it->begin + tags[i]);
            h.in_prefix += distance > 4096;
            if (distance > h.farthest) {
                h.farthest = distance;
                h.example = it->begin;
            }
        }
    }
    multiple += big && contained > 1;
    unidentified += big && !contained;
}
void FrameEnd(u64 picture) {
    std::scoped_lock lock{mutex};
    writers.clear();
    LOG_INFO(HW_GPU, "coh_book lengths picture={} long={} longest={}", picture, frame_large, frame_longest);
    frame_large = frame_longest = 0;
}
void Report(u64 pictures) {
    std::scoped_lock lock{mutex};
    ReportSpans();
    LOG_INFO(HW_GPU, "coh_book lengths pictures={} runs={} long={} long/picture={:.3f} longest={} "
             "long_multiple={} long_unknown={} exact_5312={} exact_23216={} exact_5328={} exact_23360={}",
             pictures, runs, large, static_cast<double>(large) / pictures, longest, multiple, unidentified,
             exact[0], exact[1], exact[2], exact[3]);
    for (const auto& [key, h] : hits) {
        LOG_INFO(HW_GPU, "coh_book lengths candidate={} program={:#x} seen={} window={} contained={} "
                 "long={} prefix_or_possible={} tag_known={} farthest_or_upper={} example={:#x}",
                 key.first, key.second, h.bindings, h.windows, h.matched, h.in_long, h.in_prefix,
                 key.first != 23216, h.farthest, h.example);
    }
}
} // namespace SaveLengths
/// Which records have pages in a piece of the backing. Derived from the list beside it, changed only where that is, under its lock. A record can
/// stay in a chunk where it owes nothing any more: whoever finds it looks at its pages.
template <class Id>
class ByChunk {
public:
    void Add(Id id, u64 lo, u64 hi) {
        for (u64 chunk = lo >> Bits; lo < hi && chunk <= (hi - 1) >> Bits; ++chunk) {
            if (chunk >= ids.size()) ids.resize(chunk + 1);
            if (ids[chunk].empty() || ids[chunk].back() != id) ids[chunk].push_back(id); // (all ranges of one record come in one hold)
        }
    }
    void Remove(Id id, u64 lo, u64 hi) noexcept {
        for (u64 chunk = lo >> Bits; lo < hi && chunk <= (hi - 1) >> Bits && chunk < ids.size(); ++chunk) {
            if (const auto at = std::ranges::find(ids[chunk], id); at != ids[chunk].end()) *at = ids[chunk].back(), ids[chunk].pop_back();
        }
    }
    /// Each record once.
    [[nodiscard]] std::vector<Id> In(u64 lo, u64 hi) const {
        std::vector<Id> out;
        if (lo >= hi || lo >> Bits >= ids.size()) return out;
        if (lo >> Bits == (hi - 1) >> Bits) return ids[lo >> Bits]; // (one chunk names nobody twice)
        for (u64 chunk = lo >> Bits; lo < hi && chunk <= (hi - 1) >> Bits && chunk < ids.size(); ++chunk) out.insert(out.end(), ids[chunk].begin(), ids[chunk].end());
        std::ranges::sort(out);
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
    void Clear() noexcept {
        ids.clear();
    }

private:
    static constexpr u32 Bits = 18; ///< 256 KiB
    std::vector<std::vector<Id>> ids;
};
/// The debts of one ticket, one on each page of the backing until SaveEnds or B. A save lies on whole stretches of pages: kept and taken by those, not page by page.
class TicketDebts {
public:
    [[nodiscard]] bool Has(u64 page) const noexcept {
        const auto run = After(page);
        return run != runs.begin() && std::prev(run)->Has(page);
    }
    /// How many pages from `page` on, up to `end`, have one without a gap.
    [[nodiscard]] u64 Count(u64 page, u64 end) const noexcept {
        u64 at = page;
        for (auto next = After(page); at < end && next != runs.begin(); ++next) {
            const Run& run = *std::prev(next);
            if (!run.Has(at)) break;
            do ++at;
            while (at < end && run.Has(at));
            if (next == runs.end()) break;
        }
        return at - page;
    }
    /// `count` pages from `page` on, none of them here yet, at the device pages from `device` on. False, and nothing is kept: `debt` is not on this very memory everywhere.
    [[nodiscard]] bool Add(u64 page, u64 device, u64 count, Common::PageGate::Debt debt) {
        for (u64 i = 0; i < count; ++i) {
            if (!debt.Owes(device + i, backing + (page + i) * PageSize)) return false;
        }
        runs.insert(After(page), Run{page, device, std::move(debt)});
        return true;
    }
    /// B: the debts on [begin, end) end now.
    void Drop(u64 begin, u64 end) noexcept {
        for (Run& run : runs) {
            for (u64 page = (std::max)(begin, run.page); page < end && run.debt.Covers(run.device + (page - run.page)); ++page) run.debt.Drop(run.device + (page - run.page));
        }
    }

private:
    struct Run {
        u64 page{}, device{};
        Common::PageGate::Debt debt;
        [[nodiscard]] bool Has(u64 at) const noexcept { return debt.Has(device + (at - page)); }
    };
    [[nodiscard]] std::vector<Run>::const_iterator After(u64 page) const noexcept {
        return std::ranges::upper_bound(runs, page, {}, &Run::page);
    }
    std::vector<Run> runs; ///< Ascending, none over another
};
struct Ticket {
    SaveLengths::Evidence lengths;
    std::vector<Shows> route; ///< Device to backing at S. L never resolves the device address again.
    TicketDebts debts;
    std::vector<std::pair<Name, Name>> saves; ///< Whose, and the save (0: nothing to save)
    std::vector<Range> at;                    ///< The part of `saves`, in device addresses
    std::vector<std::vector<Range>> where;    ///< ... and the places the save is for
    std::vector<Range> bare;                  ///< ... of an image, the places where it has no texel, ascending: the write-back never asks for them
    std::vector<std::vector<Part>> shown;     ///< ... and all places of an image there, by place. Behind them it brings nothing
    bool image{};
    Unlanded why{}; ///< Told by whoever lands it (SaveUnlanded)
    u64 picture{};  ///< Of S
};
#ifdef NX2_COH_DIAG
/// How often the recorder takes it, and finds it taken. The normal build counts nothing and has the plain lock.
struct CountedMutex {
    std::mutex native;
    std::atomic<u64> takes{}, waits{};
    void lock();
    void unlock() { native.unlock(); }
    [[nodiscard]] bool try_lock() { return native.try_lock(); }
} names_mutex;
#else
std::mutex names_mutex;
#endif
std::unordered_map<u64, Entry> by_handle; ///< Also by a second handle: `other` leads to the first
std::unordered_map<u64, u64> second;
/// Who lies over a device range. By length, so that a long one is looked for from far back and the many short ones are not: none of a class is longer than its reach.
class Spans {
public:
    using Key = std::pair<u64, u64>; ///< (begin, order)
    void Add(const Range& at, u64 order, u64 handle) { classes[ClassOf(at)][{at.lo, order}] = {at.hi, handle}; }
    void Drop(const Range& at, u64 order) { classes[ClassOf(at)].erase({at.lo, order}); }
    void clear() { for (auto& c : classes) c.clear(); }
    /// each(key, handle), class by class.
    template <class F>
    void Over(u64 begin, u64 end, F&& each) const {
        for (size_t i = 0; i < Count; ++i) {
            const auto& c = classes[i];
            if (c.empty()) continue;
            const u64 reach = i + 1 < Count ? Reach(i) : begin;
            for (auto it = c.lower_bound({begin > reach ? begin - reach : 0, 0}); it != c.end() && it->first.first < end; ++it) {
                if (it->second.first > begin) each(it->first, it->second.second);
            }
        }
    }
    /// The next one behind `key` in the order of all, else the first. Only the check goes through them so. None: there is none.
    [[nodiscard]] std::optional<std::pair<Key, u64>> After(const Key& key) const {
        std::optional<std::pair<Key, u64>> next, first;
        const auto less = [](auto& best, const auto& c, auto it) { if (it != c.end() && (!best || it->first < best->first)) best = {it->first, it->second.second}; };
        for (const auto& c : classes) less(next, c, c.upper_bound(key)), less(first, c, c.begin());
        return next ? next : first;
    }

private:
    static constexpr size_t Count = 6; ///< Up to 64 KiB, 1, 16, 256 MiB, 4 GiB, and beyond (searched from the start: none is known)
    static constexpr u64 Reach(size_t i) noexcept { return u64{1} << (16 + 4 * i); }
    static size_t ClassOf(const Range& at) noexcept {
        size_t i = 0;
        while (i + 1 < Count && at.hi - at.lo > Reach(i)) ++i;
        return i;
    }
    std::array<std::map<Key, std::pair<u64, u64>>, Count> classes; ///< (end, handle)
};
Spans buffers;                              ///< Each once, with its whole range
Spans image_spans;                          ///< Images, by the stretches of their lists (SetPlace); a gap may be in one, so ask `shows` as well
std::map<u64, u64> images;                  ///< order: handle
std::unordered_map<Name, u64> by_name;      ///< handle
u64 orders{};

/// By how often. The first lines: what the rules do not have, or the old rules do otherwise.
#define BOOK_SEEN(X) \
    X(clears) X(ghosts) X(ghost_bytes) X(buffers_moved) X(still_closed) X(forced_open) \
    X(forced_open_bytes) X(forced_open_view) X(forced_open_report) X(forced_open_due) X(forced_open_nobody) X(window_over_newer) X(null_view_writes) X(images_nowhere) X(nowhere_unknown) X(nowhere_nameless) X(nowhere_unmapped) X(images_moved) X(copies_unnamed) X(copies_named) X(copies_moved) X(copy_same_bytes) X(copy_moved_bytes) \
    X(open_filled_bytes) X(open_landed_bytes) X(open_brought_bytes) X(written_asked) X(written_open_bytes) \
    X(images_shown) X(used_by_range) X(slices) X(slice_gap_bytes) X(padding_left_bytes) X(layout_invalid) X(place_parts) X(place_most) X(writes_in_part) X(written_whole_bytes) X(written_reached_bytes) X(landed_padding_bytes) \
    X(rest_gob_bytes) X(rest_image_bytes) X(rest_stores) X(rest_writes_asked) X(rest_writes) \
    X(reach_asked) X(reach_known) X(reach_no_program) X(reach_indirect) X(reach_word_unknown) X(reach_pointer) X(reach_waiting) X(reach_loose_outside) X(reach_failed) X(reach_ns) X(reach_most_ns) \
    X(reach_bindings) X(reach_bindings_open) X(reach_guess_bytes) X(reach_open_guess_bytes) X(reach_whole_bytes) X(reach_gap_bytes) X(reach_past_bound) \
    X(word_bindings) X(word_none) X(word_spared_bytes) X(word_short) \
    X(dma_copy) X(dma_copy_bytes) X(dma_clear) X(dma_clear_bytes) \
    X(bind_overflow) X(bind_bad) X(bind_hist_full) X(twice_full) X(nowhere_full) X(pair_detail_full) X(sample_full) \
    X(bound_writes) X(bound_nobody) X(bound_gone) X(bound_past_bytes) X(bound_sampled) X(bound_others) X(bound_others_bytes) X(bindings) X(bindings_guessed) X(both_known_bytes) X(both_guessed_bytes) \
    X(hits_sampled) X(hits_memorys) X(hits_buffer) X(hits_buffer_guessed) X(hits_image) X(hits_nobody) X(hits_other) X(report_page_stores) X(report_page_opens) X(report_page_meets) X(report_page_wait_us) X(report_page_most_us) X(report_page_most_pictures) \
    X(shader_uses) X(shader_looks) X(shader_stale_same) X(shader_old) X(shader_wrong) \
    X(report_copy_asked) X(report_copy_left) X(report_copy_partial) X(report_copy_held) X(report_copy_repeat) X(report_copy_no_target) X(report_copy_overlap) \
    X(reports) X(reports_landed) X(reports_dropped) X(reports_most) X(reports_extra) X(reports_forgotten) X(report_not_struck) X(reports_replayed) X(reports_unexpected) \
    X(land_agreed_bytes) X(land_over_newer_bytes) X(land_over_newer_same) X(land_over_nobody_bytes) X(handover_compared_bytes) X(handover_unknown_bytes) X(wrong_handover) X(wrong_handover_bytes) X(land_over_older_bytes) X(land_refused_bytes) \
    X(loads_open_bytes) X(load_needless_bytes) X(load_older_bytes) X(buffer_load_older_bytes) X(buffer_load_older_sure) X(uses) X(used_bytes) X(used_nobody_bytes) X(images_used) X(uses_lacking) X(lacking_bytes) X(lacking_by_layer) X(lacking_from_memory) X(lacking_from_image) \
    X(lacking_from_buffer) X(lacking_from_save) X(lacking_from_nobody) X(lacking_other) X(proof_open) X(proof_window) X(proof_unheld) X(proof_slice) X(write_lacking_proven) X(write_lacking_clear) X(write_lacking_other) X(write_lacking_shader) X(memory_got_bytes) X(given_away) X(operations) X(outputs) X(sole_unsavable_bytes) \
    X(fences) X(fence_unsaved_bytes) X(fence_unsaved_most) \
    X(looks) X(look_images) X(look_memory) X(look_pair_image) X(look_pair_buffer) X(look_nonzero) X(look_bytes) X(looks_lost_race) \
    X(looks_touched) X(looks_refused) X(looks_gaps) X(looks_none) X(looks_busy) X(looks_empty) X(look_other_form) X(look_buffers) X(wrong_image) X(wrong_pair) X(wrong_buffer) \
    X(look_other_order) X(look_older) X(older_equal) X(older_differs) X(used_older) X(used_older_equal) X(used_older_differs) \
    X(old_level0_bytes) X(old_mips_bytes) X(old_no_texel_bytes) X(old_unsorted_bytes) X(place_looks) X(place_wrong)
struct Seen {
#define X(name) Tally name{};
    BOOK_SEEN(X)
#undef X
} seen;
std::map<std::string, u64> refused_looks; ///< Why MOVE refused, by its own names; under names_mutex
std::unordered_map<const void*, Ticket> tickets;
ByChunk<const void*> ticket_chunks; ///< Of `tickets`, by `where`; under names_mutex too
void ForgetChunks(const void* ticket, const Ticket& t) noexcept {
    for (const auto& saved : t.where) for (const Range& r : saved) ticket_chunks.Remove(ticket, r.lo, r.hi);
}
/// For the one line at the end of a run, in every form: how many saves were taken out and how many of them came. A save that ends with something
/// still due was never landed, or not wholly: nothing else would report it. Fence saves of buffers and of images, then those of copies that left.
struct Ended {
    std::atomic<u64> saves{}, bytes{}, missing{}, missing_bytes{};
    void Add(u64 size, u64 owed) noexcept {
        saves.fetch_add(1, std::memory_order_relaxed);
        bytes.fetch_add(size, std::memory_order_relaxed);
        if (owed == 0) return;
        missing.fetch_add(1, std::memory_order_relaxed);
        missing_bytes.fetch_add(owed, std::memory_order_relaxed);
    }
};
std::array<Ended, 4> ended;
/// Reports without a value yet, by their first place, the oldest first: the entry and its save.
struct Waiting {
    Name report{}, save{};
    u64 end{}, page{}; ///< `page`: of the backing
    boost::container::small_vector<Part, 1> parts;
    boost::container::small_vector<Range, 1> where; ///< The save's
    u64 id{};                 ///< Who brings the value (ReportNamed)
    bool valued{};            ///< All of its value is in memory: set once, under its shelf's lock
#ifdef NX2_COH_DIAG
    Name copied{}; ///< The buffer copy the chip copies its value into (ReportCopies)
#endif
};
// Keep the newest report inline. Each older one needs just one node, not a
// deque block per place; removing any one leaves the order of the rest intact.
struct ReportLine {
    explicit ReportLine(std::pmr::memory_resource* nodes) : older{nodes} {}
    Waiting latest;
    std::pmr::list<Waiting> older;
    size_t size() const { return older.size() + 1; }
    Waiting& back() { return latest; }
    auto Older(u64 value, u64 Waiting::*field) {
        return std::find_if(older.rbegin(), older.rend(), [&](const Waiting& w) { return w.*field == value; });
    }
    Waiting* Find(u64 value, u64 Waiting::*field) {
        if (!value) return nullptr;
        if (latest.*field == value) return &latest;
        const auto it = Older(value, field);
        return it == older.rend() ? nullptr : &*it;
    }
};
/// The reports without a value, by the page of their first place: the recorder brings those of this picture while the fence thread ends those of the last one, and they
/// lie on other pages. Whoever waits for the lock stays awake: it is held for less time than waking takes. After names_mutex, before the book's.
#ifdef NX2_COH_DIAG
[[nodiscard]] bool OnRecorder() noexcept;
static std::atomic<u64> shelf_takes{}, shelf_waits{};
#endif
struct alignas(128) Shelf {
    struct {
#ifdef __APPLE__
        os_unfair_lock native = OS_UNFAIR_LOCK_INIT;
        void lock() noexcept {
#ifdef NX2_COH_DIAG
            if (OnRecorder()) {
                shelf_takes.fetch_add(1, std::memory_order_relaxed);
                if (os_unfair_lock_trylock(&native)) return;
                shelf_waits.fetch_add(1, std::memory_order_relaxed);
            }
#endif
            os_unfair_lock_lock_with_flags(&native, OS_UNFAIR_LOCK_FLAG_ADAPTIVE_SPIN);
        }
        void unlock() noexcept { os_unfair_lock_unlock(&native); }
#else
        std::mutex native;
        void lock() { native.lock(); }
        void unlock() { native.unlock(); }
#endif
    } mutex;
    std::pmr::unsynchronized_pool_resource nodes; ///< Of `reports` and its lines, under the same lock
    std::pmr::unordered_map<u64, ReportLine> reports{&nodes};
};
static std::array<Shelf, 64> shelves;
static Shelf& ShelfOf(u64 place) noexcept { return shelves[place / PageSize % shelves.size()]; }
constexpr size_t MostReports = 4096; ///< Per place; beyond it the verdict is CAPPED
thread_local Range telling_report{};      ///< Places of ReportTelling
thread_local u64 report_now = 0;           ///< ReportOf
thread_local u64 report_begun_at = 0;     ///< ... and its device address
thread_local u64 report_begun = Nowhere;   ///< Place of the report this thread accepted last, until it has its name
/// Rule P keeps a page with such a report closed. A store that meets it would have to wait: how often, and until the values are in.
std::unique_ptr<std::atomic<u32>[]> words_on; ///< Of these, the held words of "dones" (HeldReport)
std::unique_ptr<std::atomic<u32>[]> report_on; ///< By page of the backing: reports without a value
struct Met {
    std::chrono::steady_clock::time_point at;
    u64 picture{};
};
std::unordered_map<u64, Met> met_reports; ///< Page: the first store that met it; under names_mutex
std::map<u64, u64> without_memory;        ///< Images written that have none, by first address: how often; under names_mutex
thread_local Bound bound_now{};       ///< Into
thread_local bool resolving = false; ///< Resolves
thread_local u64 last_program = 0; ///< Device address of the program looked up last on this thread

#ifdef NX2_COH_DIAG
/// The model of the entrance has no two views that enter at once. Here they all enter on the thread of the first one.
struct {
    std::atomic<u64> all{}, elsewhere{}, again{};
    std::atomic<const void*> thread{};
} entrances;
#endif
/// Mappings that brought memory, counted once the device table has them (Remapped). Who looks up addresses does so before the lock: if one came
/// meanwhile its list may lack that part, and whoever told the change did not find it here yet. Then it looks once more (3.7p, a birth).
std::atomic<u64> births{}; ///< ... and unmappings, once the table has forgotten them
/// Device range that is told to go and that the table may still have: nobody takes it into its list (one at a time, the device manager rewrites
/// its table under one lock). Under names_mutex
Range going{};

u64 PlaceOf(u64 device) noexcept {
    const auto pointer = pointer_of; // (none before the renderer exists and after it is gone: then no device address leads anywhere)
    const u8* const host = pointer ? pointer(memory_context, device) : nullptr;
    if (!host || !backing) return Nowhere;
    const u64 place = static_cast<u64>(host - backing);
    return place < backing_size ? place : Nowhere;
}

/// each(device, place, size) for the mapped pieces of [begin, end).
template <class F>
void ForPlaces(u64 begin, u64 end, F&& each) {
    u64 from = 0, at = Nowhere, size = 0;
    for (u64 device = begin; device < end;) {
        const u64 stop = (std::min)(end, (device & ~(PageSize - 1)) + PageSize);
        const u64 place = PlaceOf(device);
        if (size != 0 && place == at + size) {
            size += stop - device;
        } else {
            if (size != 0) each(from, at, size);
            from = device;
            at = place;
            size = place == Nowhere ? 0 : stop - device;
        }
        device = stop;
    }
    if (size != 0) each(from, at, size);
}

/// By device address, each run of memory one; a run without memory has Nowhere as its place.
std::vector<Shows> Resolve(std::span<const Piece> pieces) {
    std::vector<Shows> out;
    for (const Piece& p : pieces) {
        for (u64 device = p.device; device < p.device + p.size;) {
            const u64 stop = (std::min)(p.device + p.size, (device & ~(PageSize - 1)) + PageSize), place = PlaceOf(device), offset = p.offset + (device - p.device);
            Shows* const last = device == p.device ? nullptr : &out.back();
            if (last && (place == Nowhere ? last->place == Nowhere : last->place != Nowhere && place == last->place + last->size)) last->size += stop - device;
            else out.push_back({device, place, stop - device, offset});
            device = stop;
        }
    }
    std::ranges::sort(out, {}, &Shows::device);
    return out;
}
/// The first run that can reach behind `device`: a list may name one address at two offsets, so the ends need not rise.
auto FirstOver(const std::vector<Shows>& shows, u64 longest, u64 device) {
    return std::ranges::partition_point(shows, [&](const Shows& o) { return o.device + longest <= device; });
}
u64 Longest(const std::vector<Shows>& shows) {
    u64 size = 0;
    for (const Shows& s : shows) size = (std::max)(size, s.size);
    return size;
}
/// Edges for the runs from `first_new` on.
void Number(std::vector<Shows>& shows, size_t first_new) {
    std::vector<CohBook::Part> parts;
    std::vector<size_t> of;
    size_t first = 0;
    for (size_t i = 0; i < shows.size(); ++i) {
        first = i == first_new ? parts.size() : first;
        if (shows[i].place == Nowhere) continue;
        parts.push_back({shows[i].place, shows[i].place + shows[i].size, shows[i].edge});
        of.push_back(i);
    }
    GiveEdges(parts, first_new >= shows.size() ? parts.size() : first);
    for (size_t i = 0; i < parts.size(); ++i) shows[of[i]].edge = parts[i].edge;
}
/// All of an entry's place, as the book wants it with every call.
std::vector<Part> Places(const std::vector<Shows>& shows) {
    std::vector<Part> out;
    for (const Shows& s : shows) {
        if (s.place != Nowhere) out.push_back({s.place, s.place + s.size, s.edge});
    }
    return out;
}
u64 SizeOf(std::span<const Part> parts) {
    u64 size = 0;
    for (const Part& p : parts) size += p.hi - p.lo;
    return size;
}
/// Memory's bytes there as one number.
u64 CodeOf(const std::vector<Shows>& shows) {
    u64 sum = 0;
    for (const Part& p : Places(shows)) sum = sum * 31 + Common::CityHash64(reinterpret_cast<const char*>(backing + p.lo), p.hi - p.lo);
    return sum;
}
/// The parts for the entry's bytes [begin, end) in device addresses. (`rows`: the entry, or the recorder's copy of its mapping)
template <class Out>
void Within(const auto& rows, u64 begin, u64 end, Out& out) {
    for (auto it = FirstOver(rows.shows, rows.longest, begin); it != rows.shows.end() && it->device < end; ++it) {
        if (it->place == Nowhere || it->device + it->size <= begin) continue;
        const u64 lo = (std::max)(begin, it->device) - it->device + it->place, hi = (std::min)(end, it->device + it->size) - it->device + it->place;
        if (!out.empty() && out.back().hi == lo && out.back().edge == it->edge) out.back().hi = hi;
        else out.push_back({lo, hi, it->edge});
    }
}
std::vector<Part> Within(const auto& rows, u64 begin, u64 end) {
    std::vector<Part> out;
    Within(rows, begin, end, out);
    return out;
}

/// Under names_mutex
Entry* Find(u64 handle) {
    if (const auto it = second.find(handle); it != second.end()) handle = it->second;
    const auto it = by_handle.find(handle);
    return it == by_handle.end() ? nullptr : &it->second;
}

struct BufferPart {
    Name name{};
    u64 begin{}, end{}; ///< Device
    std::vector<Part> places;
    u64 version{}; ///< The placement `places` were taken from
};
/// The buffer copies in use over [begin, end), each byte once.
std::vector<BufferPart> BuffersOver(u64 begin, u64 end) {
    std::vector<BufferPart> out;
    std::scoped_lock lock{names_mutex};
    Lent<const Entry*> over;
    buffers.Over(begin, end, [&](const Spans::Key&, u64 handle) { over.push_back(&by_handle.at(handle)); });
    std::ranges::sort(over, std::greater{}, &Entry::order);
    Lent<Range> left, rest;
    left.push_back({begin, end});
    for (const Entry* const e : over) {
        rest.clear();
        for (const Range& r : left) {
            const u64 lo = (std::max)(r.lo, e->begin), hi = (std::min)(r.hi, e->end);
            if (lo >= hi) {
                rest.push_back(r);
                continue;
            }
            out.push_back({e->name, lo, hi, Within(*e, lo, hi), e->version});
            if (r.lo < lo) rest.push_back({r.lo, lo});
            if (hi < r.hi) rest.push_back({hi, r.hi});
        }
        left.swap(rest);
        if (left.empty()) break;
    }
    return out;
}

/// The report whose value `id` brings; the youngest, a query's address can come again.
Waiting TakeReport(u64 place, u64 id) {
    if (!id) return {};
    Shelf& shelf = ShelfOf(place);
    std::scoped_lock lock{shelf.mutex};
    const auto it = shelf.reports.find(place);
    if (it == shelf.reports.end()) return {};
    auto& line = it->second;
    if (line.latest.id != id) {
        const auto at = line.Older(id, &Waiting::id);
        if (at == line.older.rend()) return {};
        Waiting w = std::move(*at);
        line.older.erase(std::prev(at.base()));
        return w;
    }
    Waiting w = std::move(line.latest);
    if (line.older.empty()) {
        shelf.reports.erase(it);
    } else {
        line.latest = std::move(line.older.back());
        line.older.pop_back();
    }
    return w;
}
void MeetsReport(u64 lo, u64 hi, Tally& count) {
    if (!Checks()) return;
    for (u64 page = lo / PageSize; page * PageSize < hi; ++page) {
        if (report_on[page].load(std::memory_order_relaxed) == 0) continue;
        ++count;
        std::scoped_lock lock{names_mutex};
        seen.report_page_meets += met_reports.try_emplace(page, Met{std::chrono::steady_clock::now(), pictures.load()}).second;
    }
}
/// Its value is in memory, or will never be: its page need not stay closed for it.
void HasValue(const Waiting& w) {
    if (w.id & 1) words_on[w.page].fetch_sub(1, std::memory_order_seq_cst);
    if (report_on[w.page].fetch_sub(1, std::memory_order_relaxed) == 1 && Checks()) { // (MeetsReport notes nothing without them)
        std::scoped_lock lock{names_mutex};
        if (const auto met = met_reports.find(w.page); met != met_reports.end()) {
            const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - met->second.at).count());
            seen.report_page_wait_us += us;
            seen.report_page_most_us.store((std::max)(seen.report_page_most_us.load(), us));
            seen.report_page_most_pictures.store((std::max)(seen.report_page_most_pictures.load(), pictures.load() - met->second.picture));
            met_reports.erase(met);
        }
    }
}
u64 EndReport(const Waiting& w) {
    if (!w.valued) HasValue(w);
    return The().ReportEnds(w.report, w.parts, w.save, w.where);
}

/// Under names_mutex. The one place an entry gets its runs. An image is found by the addresses of its list, with memory or without: another mapping changes nothing there.
void SetPlace(Entry& e, std::vector<Shows> now) {
    constexpr u64 Near = 64 << 10; // (gaps up to it are taken along: an image without its padding has very many pieces)
    e.Set(std::move(now));
    if (e.what != What::Image) return;
    std::vector<Range> spans;
    for (const Shows& s : e.shows) {
        if (!spans.empty() && s.device <= spans.back().hi + Near) spans.back().hi = (std::max)(spans.back().hi, s.device + s.size);
        else spans.push_back({s.device, s.device + s.size});
    }
    if (std::ranges::equal(spans, e.spans, [](const Range& a, const Range& b) { return a.lo == b.lo && a.hi == b.hi; })) return;
    for (const Range& r : e.spans) image_spans.Drop(r, e.order);
    for (const Range& r : spans) image_spans.Add(r, e.order, e.handle);
    e.spans = std::move(spans);
}
/// Under names_mutex
void Forget(u64 handle, Entry& e) {
    if (e.other) second.erase(e.other);
    if (e.what == What::Buffer) buffers.Drop({e.begin, e.end}, e.order);
    if (e.what == What::Image) images.erase(e.order);
    for (const Range& r : e.spans) image_spans.Drop(r, e.order);
    by_name.erase(e.name);
    by_handle.erase(handle);
}
} // Anonymous namespace

static bool OnRest(Name image, u64 lo, u64 hi);
static void ReportBindings(u64 count);
static void ReportTwice(u64 count);
static void StartOperating();
namespace { void GateMoves(u64 begin, u64 end); }
static void ReportOperating();
static void ReportDecided();
#ifdef NX2_COH_DIAG
static void ReportWays();
#endif
namespace { void ReportTexels(); }
#include "video_core/nx2_coh_book_check.inc"

[[maybe_unused]] static void RunDrill();
[[maybe_unused]] static void RunSelfTest();
constexpr u64 DrillPages = 16;

/// No view can enter before Start. A renderer may fail between PrepareStart and Start;
/// its unpublished session must not survive the memory it was prepared for.
static void ForgetPreparation() noexcept;
static std::unique_ptr<Book> world;
static bool started = false;
static void MemoryTold(bool there) noexcept {
    if (!Counting && !BookDoor::decide) return; // (the old rules decide: no book, no memory for one)
    if (!started && world) ForgetPreparation();
    if (!there) {
        running.store(false);
        backing_size = 0; // (no place is in it any more. The object stays: somebody may still be in it)
        return;
    }
    if (started) return; // the first session owns its book for the rest of the process
    world = std::make_unique<Book>(Common::PageGate::g_pages);
#ifdef NX2_COH_DIAG
    world->decides = BookDoor::decide;
#endif
    // Only a successful preflight publishes this book and backing (PrepareStart).
}
[[maybe_unused]] static const bool memory_tells = (Common::PageGate::g_memory_told = &MemoryTold, true);

void Start(const u8* (*pointer)(void*, u64), bool (*closed)(void*, u64, u64), std::mutex* (*stripe)(const u8*), void* context) {
    // Once per process: End leaves the names, the lists by handle, the reports and the operation of the session behind, and a book that goes on with
    // them would decide with old names. Every further game gets a fresh process. Without a book nobody would decide: so this session must not start.
    PrepareStart(); // also for host callers without a renderer
    pointer_of = pointer;
    page_closed = closed;
    memory_context = context;
    Book& book = *world;
    words_on = std::make_unique<std::atomic<u32>[]>((std::max<u64>)(Common::PageGate::g_pages, DrillPages));
    report_on = std::make_unique<std::atomic<u32>[]>((std::max<u64>)(Common::PageGate::g_pages, DrillPages)); // (a host test's world is smaller)
#ifdef NX2_COH_DIAG
    ReadPlants();
    RunSelfTest();
    RunDrill();
    if (const char* const value = std::getenv("EDEN_NX2_BOOK_CHECKS"); value && (std::string_view{value} == "0" || std::string_view{value} == "answers") && BookDoor::decide) {
        checks_on.store(any_plant);
        answers_on.store(any_plant || std::string_view{value} == "answers");
        LOG_INFO(HW_GPU, "coh_book checks {}", any_plant ? "stay on: faults are planted" : "OFF: the book decides and nobody looks whether it is right");
    }
    if (Checks()) {
        events = std::make_unique<Happened[]>(MostEvents);
        image_events = std::make_unique<ImageHappened[]>(MostImageEvents);
    }
#endif
    pointer_of = pointer;
    page_closed = closed;
    memory_context = context;
    backing = Common::PageGate::g_backing;
    backing_size = Common::PageGate::g_pages * PageSize;
    active = &book;
    stripe_of = stripe;
    book.plant = LastingPlant();
    StartOperating();
    LOG_INFO(HW_GPU, "The central book decides who has the newest bytes of guest memory");
    for (Ended& e : ended) e.saves = e.bytes = e.missing = e.missing_bytes = 0; // (without the self-tests)
#ifdef NX2_COH_DIAG
    entrances.all = entrances.elsewhere = entrances.again = 0;
    entrances.thread = nullptr;
#endif
    started = true;
    running.store(true);
}
#ifdef NX2_COH_DIAG
void Enters(const char* what, u64 handle) noexcept {
    static thread_local const char here{};
    const void* first = nullptr;
    entrances.all.fetch_add(1, std::memory_order_relaxed);
    if (entrances.thread.compare_exchange_strong(first, &here) || first == &here) return;
    if (entrances.elsewhere.fetch_add(1, std::memory_order_relaxed) < 8) LOG_WARNING(HW_GPU, "coh_births {} {:#x} enters on another thread than the first one", what, handle);
}
void EntersAgain() noexcept {
    entrances.again.fetch_add(1, std::memory_order_relaxed);
}
static void ReportEntrances() {
    const u64 all = entrances.all.load(), elsewhere = entrances.elsewhere.load(), again = entrances.again.load();
    LOG_INFO(HW_GPU, "coh_births entered={} on_another_thread={} again={} {}", all, elsewhere, again, elsewhere || again ? "WRONG" : all ? "RIGHT" : "NOT_EXERCISED");
}
#else
static void ReportEntrances() {}
#endif
/// At the end of a run, also in the normal build. "landed": all their bytes came to memory or were overtaken by a newer store.
static void ReportEnded() {
    u64 all = 0, missing = 0;
    std::string text;
    constexpr std::array names{"buffers", "images", "buffers that left", "images that left"};
    for (size_t i = 0; i < ended.size(); ++i) {
        const u64 saves = ended[i].saves.load(), bytes = ended[i].bytes.load(), less = ended[i].missing.load(), less_bytes = ended[i].missing_bytes.load();
        text += fmt::format("{} {} taken={} landed={} bytes={},{} missing={} missing_bytes={}", i ? ";" : "", names[i], saves, saves - less, bytes, bytes - less_bytes, less, less_bytes);
        all += saves;
        missing += less;
    }
    std::scoped_lock lock{names_mutex};
    LOG_INFO(HW_GPU, "coh_book saves_landed {}:{}; under way={}", missing ? "WRONG" : all ? "RIGHT" : "NOT_EXERCISED", text, tickets.size());
}

void End() noexcept {
    if (!running.exchange(false)) return;
    Report(true);
    ReportEnded();
    ReportEntrances();
    if (BookDoor::decide) {
        std::scoped_lock lock{names_mutex};
        tickets.clear(); // End any remaining physical debts before the page gate goes away.
        ticket_chunks.Clear();
    }
    pointer_of = nullptr; // (its device memory goes with the renderer)
}

static void Place(u64 handle, const Range& gone, Unplaced why);
/// Under names_mutex: what is going has no memory any more, whatever the table said.
static void WithoutGoing(std::vector<Shows>& shows) {
    if (going.lo >= going.hi) return;
    std::vector<Shows> out;
    for (const Shows& s : shows) {
        const u64 end = s.device + s.size, lo = (std::clamp)(going.lo, s.device, end), hi = (std::clamp)(going.hi, lo, end);
        const auto part = [&](u64 a, u64 b, bool here) {
            if (a < b) out.push_back({a, here && s.place != Nowhere ? s.place + (a - s.device) : Nowhere, b - a, s.offset + (a - s.device), s.edge});
        };
        part(s.device, lo, true);
        part(lo, hi, false);
        part(hi, end, true);
    }
    shows = std::move(out);
}
/// The check hears of a list.
static void ListedForCheck([[maybe_unused]] u64 handle, [[maybe_unused]] std::span<const Piece> pieces) {
#ifdef NX2_COH_DIAG
    using Places = std::vector<std::pair<u64, u64>>;
    auto told = std::make_shared<Places>();
    for (const Piece& p : pieces) told->emplace_back(p.device, p.device + p.size);
    EntryCheck::Listed(handle, told, [](const void* list, const EntryCheck::EachRange& fn) {
        for (const auto& [begin, end] : *static_cast<const Places*>(list)) fn(begin, end);
    });
#endif
}
void Entered(What what, u64 handle, u64 begin, u64 end, const PiecesOf& pieces) noexcept {
    if (!running.load(std::memory_order_relaxed) || !handle) return;
    // The check looks at host images and buffers only: of a program it sees nothing.
    const auto holder = what == What::Image ? EntryCheck::Holder::Image : EntryCheck::Holder::Buffer;
    if (what != What::Shader && EntryCheck::LeavesOut(holder, handle)) return;
    Enters(what == What::Image ? "image" : what == What::Buffer ? "buffer" : "program", handle);
    if (Knows(handle)) return EntersAgain();
    u64 born = births.load(std::memory_order_acquire);
    std::vector<Piece> list;
    if (pieces) pieces(list);
    else if (begin < end) list.push_back({0, begin, end - begin});
    std::vector<Shows> shows = Resolve(list);
    if (what == What::Image && !shows.empty() && Planted(Fault::Place)) {
        for (Shows& s : shows) s.place += s.place == Nowhere ? 0 : u64{1} << 40; // (as a second address nobody asks for)
    }
    Number(shows, 0);
    const std::vector<Part> places = Places(shows);
    const Name name = The().Enter(what == What::Image ? Kind::Image : what == What::Buffer ? Kind::Buffer : Kind::Shader, SizeOf(places));
    const u64 code = what == What::Shader && !BookDoor::Active() ? CodeOf(shows) : 0;
    bool leaves = false;
    {
        std::scoped_lock lock{names_mutex};
        leaves = std::ranges::any_of(list, [](const Piece& p) { return p.device < going.hi && going.lo < p.device + p.size; });
        Entry e;
        e.name = name;
        e.what = what;
        e.code = code;
        e.handle = handle;
        e.begin = begin;
        e.end = end;
        e.order = ++orders;
        e.list = list;
        SetPlace(e, std::move(shows));
        if (what == What::Image) images[e.order] = handle;
        by_name[name] = handle;
        by_handle[handle] = std::move(e);
        if (what == What::Buffer) buffers.Add({begin, end}, orders, handle);
    }
    if (what != What::Shader) EntryCheck::Entered(holder, handle, name, begin, end);
    if (what != What::Shader && pieces) ListedForCheck(handle, list);
    for (const Part& r : places) Trace(Event::Enter, name, r.lo, r.hi);
    if (what == What::Image) TraceImage(ImageEvent::Enters, name, 0, places);
    if (what == What::Shader && !BookDoor::Active()) { // (its code was read before this, under a page the shader cache counts from here on)
        for (const Part& r : places) The().Copied(Memory, name, r);
    }
    for (u64 now; leaves || (now = births.load(std::memory_order_acquire)) != born;) {
        born = births.load(std::memory_order_acquire);
        leaves = false;
        if (!pieces) {
            Place(handle, {}, Unplaced::Listed);
            continue;
        }
        list.clear();
        pieces(list);
        Listed(handle, list);
    }
}

#include "video_core/nx2_coh_book_place.inc"

/// Where the entry lies now: its list, without [gone.lo, gone.hi) of the device addresses, and of an image only where it has texels.
static void Place(u64 handle, const Range& gone, Unplaced why) {
    const u64 born = births.load(std::memory_order_acquire);
    std::vector<Piece> left, pieces;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const e = Find(handle);
        if (!e) return;
        pieces = e->gobs ? Clipped(e->list, *e->gobs) : e->list;
    }
    std::vector<Shows> none;
    for (const Piece& p : pieces) {
        const u64 end = p.device + p.size, cut = (std::clamp)(gone.lo, p.device, end), on = (std::clamp)(gone.hi, cut, end);
        if (cut == on) {
            left.push_back(p);
            continue;
        }
        if (p.device < cut) left.push_back({p.offset, p.device, cut - p.device});
        if (on < end) left.push_back({p.offset + (on - p.device), on, end - on});
    }
    if (gone.lo < gone.hi) { // (they stay in the list, without memory)
        for (const Piece& p : pieces) {
            const u64 lo = (std::max)(gone.lo, p.device), hi = (std::min)(gone.hi, p.device + p.size);
            if (lo < hi) none.push_back({lo, Nowhere, hi - lo, p.offset + (lo - p.device)});
        }
    }
    std::vector<Shows> now = Resolve(left);
    Name name;
    std::vector<Part> lost, places;
    u64 version = 0;
    bool moves = false;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(handle);
        if (!e) return;
        name = e->name;
        WithoutGoing(now);
        // What shows the same memory at the same device address stays, with its edge. The rest of the old list is lost, the rest
        // of the new one is new.
        std::vector<Shows> stays, added = std::move(none);
        for (const Shows& n : now) {
            u64 at = n.device;
            const u64 end = n.device + n.size;
            const auto rest = [&](u64 until) {
                if (at < until) added.push_back({at, n.place == Nowhere ? Nowhere : n.place + (at - n.device), until - at, n.offset + (at - n.device)});
            };
            if (n.place != Nowhere) {
                for (auto s = FirstOver(e->shows, e->longest, n.device); s != e->shows.end() && s->device < end; ++s) {
                    const u64 lo = (std::max)(at, s->device), hi = (std::min)(end, s->device + s->size);
                    if (lo >= hi || s->place == Nowhere || n.place - n.device != s->place - s->device || n.offset - n.device != s->offset - s->device) continue;
                    rest(lo);
                    stays.push_back({lo, n.place + (lo - n.device), hi - lo, n.offset + (lo - n.device), s->edge});
                    at = hi;
                }
            }
            rest(end);
        }
        std::ranges::sort(stays, {}, &Shows::device);
        const u64 longest = Longest(stays);
        for (const Shows& s : e->shows) {
            if (s.place == Nowhere) continue;
            u64 at = s.device;
            const u64 end = s.device + s.size;
            const auto gone_until = [&](u64 until) {
                if (at < until) lost.push_back({at - s.device + s.place, until - s.device + s.place, s.edge});
            };
            for (auto n = FirstOver(stays, longest, s.device); n != stays.end() && n->device < end; ++n) {
                if (n->device + n->size <= s.device || n->offset - n->device != s.offset - s.device) continue;
                gone_until(n->device);
                at = n->device + n->size;
            }
            gone_until(end);
        }
        moves = !lost.empty() || std::ranges::any_of(added, [](const Shows& s) { return s.place != Nowhere; });
        const size_t first_new = stays.size();
        stays.insert(stays.end(), added.begin(), added.end());
        Number(stays, first_new);
        std::ranges::sort(stays, {}, &Shows::device);
        SetPlace(*e, std::move(stays));
        places = Places(e->shows);
        version = e->version;
    }
    if (moves) {
        for (const Part& r : places) Trace(Event::Move, name, r.lo, r.hi);
        if (BookDoor::decide && !lost.empty()) CountUnplaced(name, lost, why);
        The().MovePlace(name, lost, SizeOf(places));
        std::scoped_lock lock{names_mutex}; // (another change came between the list and its size: the newest list has the last word)
        if (const Entry* const e = Find(handle); e && e->name == name && e->version != version) The().MovePlace(name, {}, SizeOf(Places(e->shows)));
    }
    if (births.load(std::memory_order_acquire) != born) Place(handle, gone, why);
}

void Listed(u64 handle, std::span<const Piece> pieces) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    ListedForCheck(handle, pieces);
    {
        std::scoped_lock lock{names_mutex};
        if (Entry* const e = Find(handle)) e->list.assign(pieces.begin(), pieces.end());
    }
    Place(handle, {}, Unplaced::Listed);
}

void AddedHandle(u64 handle, u64 other) noexcept {
    if (!running.load(std::memory_order_relaxed) || handle == other) return;
    Enters("second handle", other);
    EntryCheck::AddedHandle(handle, other);
    std::scoped_lock lock{names_mutex};
    const bool first = by_handle.contains(handle);
    if (!first && !by_handle.contains(other)) return;
    const u64 known = first ? handle : other, added = first ? other : handle;
    by_handle.at(known).other = added;
    second[added] = known;
}

View ViewOf(u64 handle) noexcept {
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    return e ? The().Borrow(e->name) : View{};
}

bool Knows(u64 handle) noexcept {
    std::scoped_lock lock{names_mutex};
    return Find(handle) != nullptr;
}

void Left(u64 handle) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    if (EntryCheck::Stays(handle)) return;
    EntryCheck::Left(handle);
    Name name;
    Entry left;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(handle);
        if (!e) return;
        name = e->name;
        left = *e;
        Forget(e->handle, *e);
    }
    if (left.what == What::Shader) {
        if (BookDoor::Active()) return The().Leave(left.name, Places(left.shows));
        return ShaderLeft(left);
    }
    const std::vector<Part> places = Places(left.shows);
    std::vector<Range> sole;
    The().SoleIn(name, places, sole);
    if (!sole.empty()) { // G: a ghost, if the book decided. The old rules let it go
        ++seen.ghosts;
        for (const Range& r : sole) seen.ghost_bytes += r.hi - r.lo;
        for (const Range& r : sole) Trace(Event::LeaveSole, name, r.lo, r.hi);
        if (left.what == What::Image) TraceImage(ImageEvent::Leaves, name, 0, places);
    }
    The().Leave(name, places);
}

void Remapped(u64 begin, u64 size, bool gone) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    if (!gone) births.fetch_add(1, std::memory_order_acq_rel); // (before the list is walked: who enters now sees it, or is found)
    // A copy stays where its device addresses are, an image too: its entrance hears of another list, not of other memory under
    // the same one.
    std::vector<u64> moved;
    {
        std::scoped_lock lock{names_mutex};
        going = gone ? Range{begin, begin + size} : Range{};
        // Of what goes only who has memory there: the others lose nothing (a mapping into a hole asks first for what it replaces).
        const auto concerned = [&](const Entry& e) {
            for (auto s = FirstOver(e.shows, e.longest, begin); s != e.shows.end() && s->device < begin + size; ++s) {
                if (s->device + s->size > begin && (!gone || s->place != Nowhere)) return true;
            }
            return false;
        };
        std::vector<std::pair<Spans::Key, u64>> found;
        const auto take = [&](const Spans& spans, bool image, Tally& count) {
            found.clear();
            // (an image by its order, once: it can have several stretches there)
            spans.Over(begin, begin + size, [&](const Spans::Key& key, u64 handle) { found.push_back({image ? Spans::Key{key.second, 0} : key, handle}); });
            std::ranges::sort(found);
            found.erase(std::unique(found.begin(), found.end()), found.end());
            const size_t before = moved.size();
            for (const auto& [key, handle] : found) if (concerned(by_handle.at(handle))) moved.push_back(handle);
            count += moved.size() - before;
        };
        take(buffers, false, seen.buffers_moved);
        take(image_spans, true, seen.images_moved);
    }
    if (gone) GateMoves(begin, begin + size);
    for (const u64 handle : moved) Place(handle, gone ? Range{begin, begin + size} : Range{}, gone ? Unplaced::Unmapped : Unplaced::Replaced);
}

void Unmapped() noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    births.fetch_add(1, std::memory_order_acq_rel); // (first: who looked up the old table and comes after the next line looks again)
    std::scoped_lock lock{names_mutex};
    going = {};
}

ReportTelling::ReportTelling(u64 begin, u64 size) noexcept : outer_lo{telling_report.lo}, outer_hi{telling_report.hi} {
    const u64 place = running.load(std::memory_order_relaxed) ? PlaceOf(begin) : Nowhere;
    if (place != Nowhere) telling_report = {place, place + size};
}
ReportTelling::~ReportTelling() {
    telling_report = {outer_lo, outer_hi};
}
/// Whether it is the report just accepted that is told there, not another store. By place: the same memory is told at each address.
static bool TellsReport(u64 lo, u64 hi) noexcept {
    return telling_report.lo <= lo && hi <= telling_report.hi;
}

/// How many views have bytes of the place, as the book says.
static u32 ViewsHave(u64 lo, u64 hi) noexcept try {
    std::vector<Book::Piece> pieces;
    The().Look(lo, hi, pieces, 256);
    u32 most = 0;
    for (const auto& p : pieces) {
        most = (std::max)(most, static_cast<u32>(std::count_if(p.what.hold.begin(), p.what.hold.end(), [](Key k) {
            const Kind kind = k == Memory || k == Lost || Book::IsSave(k) ? Kind::Query : The().KindOf(Book::NameOf(k));
            return kind == Kind::Image || kind == Kind::Buffer;
        })));
    }
    return most;
} catch (...) {
    ++seen.sample_full;
    return 0;
}

void Stored(u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const Timed timed{Work::Store};
    ForPlaces(begin, end, [](u64 device, u64 place, u64 size) {
        if (TellsReport(place, place + size)) return;
        if (GateCount(device / PageSize) && plants[static_cast<size_t>(Fault::OpStore)].on && ViewsHave(place, place + size) && Planted(Fault::OpStore)) return;
        Trace(Event::Store, Memory, place, place + size);
        MeetsReport(place, place + size, seen.report_page_stores);
        SampleStore(place, place + size);
        if (!KeepsQuiet(place, size)) {
            // Deliberately coprime to SampleStore's period. The outside clock includes the
            // feed, the inside clock only the book. Never charge the sample as a full run.
            static thread_local u32 sample = 0;
            if (Counting && ++sample == 63) {
                sample = 0;
                const Timed inner{Work::BookStore};
                The().Stored(place, place + size);
            } else {
                The().Stored(place, place + size);
            }
        }
    });
}

namespace {
/// EDEN_NX2_BOOK=decide (nx2_coh_book_decide.inc), by how often.
#define BOOK_DECIDED(X) \
    X(clears_told) X(clear_pieces) X(clear_short) X(target_put) X(target_cleared) X(geometry_copies) X(geometry_loads) X(geometry_windows) X(geometry_bound) X(store_short) X(store_told_late) X(store_full_pages) X(store_full_sparse) X(store_full_memory) X(store_full_switch) X(store_full_query) X(store_full_report) \
    X(store_full_program) X(store_full_trap) X(store_full_buffer) X(store_rows) X(store_rows_cut) X(store_rows_longest) X(store_rows_unheard) X(store_rows_looked) X(store_rows_wrong) X(store_rows_misplaced) X(store_rows_foreign) X(stamps_foreign) X(answers_used) X(answers_fell) X(answers_landed) X(answers_moved) X(answers_kept) X(answers_looked) X(answers_wrong) X(binds_by_note) X(notes_looked) X(notes_wrong) X(words_read_bytes) X(words_agreed_bytes) X(buffer_loads) X(buffer_load_bytes) X(memory_asked) X(memory_by_word) X(lacked_asked) X(lacked_by_word) X(binds_by_mark) X(binds_early) X(binds_looked) X(binding_uploads) X(binding_wider_bytes) X(binding_snapshots) X(snapshot_stood) X(snapshot_fell) X(snapshot_compared_bytes) X(carrier_uploads) \
    X(program_header) X(program_mesh) X(program_missing) X(program_before) X(program_size) X(program_hash) X(program_after) X(program_register) X(program_fetched) X(program_thrown_away) X(program_kept) X(program_kept_other) X(program_kept_held_bytes) X(program_gone_by_page) X(program_gone_by_store) X(program_gone_by_book) \
    X(group_would_ask) X(capture_hoisted) X(capture_slot) X(capture_lacking) X(capture_pending) X(capture_checked) X(capture_wrong) \
    X(binding_in_pass) X(binding_pass_ended) X(carrier_in_pass) X(carrier_pass_ended) X(image_whole) X(image_layers) X(layers_walked) X(later_used) X(later_looked) X(later_wrong) X(image_later) X(image_partial_refused) X(image_put_off) X(image_put_off_bytes) X(read_elsewhere) X(read_elsewhere_bytes) X(screen_from_memory) X(screen_brought) X(screen_off_recorder) X(read_waits_for_save) X(read_waits_us) X(read_waits_longest_us) X(read_saves_left) X(image_put_off_shared) X(image_held_layers_written) X(image_written_back) X(drawn_asked) X(drawn_memory_has) X(drawn_not_marked) X(image_written_back_nowhere) X(image_unknown) \
    X(image_asked) X(image_walked) X(image_lacks_nothing) X(image_clean_again) X(image_again) X(image_again_whole) X(clean_looked) X(clean_raced) X(clean_wrong) X(quiet_alone_pieces) X(quiet_alone_raced) X(quiet_alone_wrong) \
    X(prep_mesh_refused) X(prep_program_busy) X(prep_program_late) X(prep_program_made) X(closings_kept) X(closings_lost) X(closings_new) X(closings_other) X(closings_looked) X(closings_wrong) X(targets_masked) X(targets_masked_long) X(storage_targets_proven) X(storage_targets_open) X(clears_quiet) X(clears_shared) X(clears_stale) X(clears_other) X(opened) X(open_refused_image) X(open_refused_busy) X(busy_not_allowed) X(busy_in_use) X(busy_transfer) X(busy_held) X(busy_unmapped) X(open_refused_due) X(open_excluded) X(open_handed_bytes) X(forced) X(forced_lost_bytes) X(forced_report_bytes) X(forced_waits) X(forced_waits_leaving) X(forced_waits_leaving_bytes) X(open_refused_report) X(read_older_bytes) X(stored_unmapped) X(order_at_door) \
    X(opened_already_lost) X(opened_already_lost_bytes) X(copy_unnamed_lost_bytes) X(copy_without_lost_bytes) X(copy_shows_nothing_bytes) \
    X(opened_unasked) X(opened_unasked_bytes) X(landed) X(landed_bytes) X(land_overtaken_bytes) X(mirrored_bytes) X(mirror_left_bytes) \
    X(report_no_ticket) X(report_unfinished) X(report_moved) X(report_given_back) X(report_retold) X(report_superseded) X(written_closed) X(obtain_without_images) X(obtain_in_operation) X(obtain_only_reports) X(holder_on_open_page) \
    X(bare_named_bytes) X(bare_shown_bytes) X(bare_second_pages)
struct Decided {
#define X(name) Tally name{};
    BOOK_DECIDED(X)
#undef X
} decided;
} // Anonymous namespace

void Opened(u64 device_page) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const u64 place = PlaceOf(device_page * PageSize);
    if (place == Nowhere) return;
    if (page_closed(memory_context, place / PageSize, device_page)) {
        ++seen.still_closed; // (another reason keeps it closed: no store comes unseen)
        return;
    }
    Trace(Event::Open, Memory, place, place + PageSize);
    MeetsReport(place, place + PageSize, seen.report_page_opens);
    if (BookDoor::decide) { // P ran under the stripe before this notification. Observe, never strike here.
        if constexpr (!Counting) return;
        u64 lost;
        if (const u64 bytes = The().HeldAfterOpen(place, place + PageSize, lost)) {
            ++decided.opened_unasked;
            decided.opened_unasked_bytes += bytes;
        }
        if (lost) {
            ++decided.opened_already_lost;
            decided.opened_already_lost_bytes += lost;
        }
        return;
    }
    if (The().Open(place, place + PageSize)) return;
    ++decided.opened_unasked; // (with `decide`: by the rules everybody was struck before the count went)
    ++seen.forced_open;
    std::vector<Book::Piece> pieces;
    The().Look(place, place + PageSize, pieces, 256);
    // Why the book would not: a view has newer bytes, only a report's value is still to come, or a save could still land.
    const Book::Piece *view = nullptr, *report = nullptr, *nobody = nullptr;
    for (const auto& p : pieces) {
        if (p.what.hold.Has(Memory)) continue;
        if (p.what.hold.Has(Lost)) {
            nobody = &p;
            continue;
        }
        const bool waits = std::any_of(p.what.hold.begin(), p.what.hold.end(), [](Key k) { return The().KindOf(Book::NameOf(k)) == Kind::Query; });
        (waits ? report : view) = &p;
    }
    ++(view ? seen.forced_open_view : report ? seen.forced_open_report : nobody ? seen.forced_open_nobody : seen.forced_open_due);
    const auto& why = view ? *view : report ? *report : pieces.front();
    if (view || report || !nobody) Differ(view ? Differs::ForcedOpen : report ? Differs::ForcedOpenReport : Differs::ForcedOpenDue, why.lo, why.hi - why.lo, "opened the page");
    const u64 forced = The().ForcedOpen(place, place + PageSize);
    decided.opened_unasked_bytes += forced;
    seen.forced_open_bytes += forced;
}

/// The outputs of one operation come one by one, but the book has to judge them together: by who held the bytes before all of
/// them (W4). They wait here until the operation is accepted as a whole (Coh::CommitOp). Only its thread has any.
struct Wait {
    Name name{};
    Rows places;
    bool covers{}, unsavable{}, guessed{};
    Bound bound{};
    bool clear{}, copy{}, attachment{};
    u32 slot{8}, format{~0U}; ///< Reaches'
    u64 a{}, b{}, version{}; ///< Which part (Book::KeepSole), and the placement `places` were taken from. a = b = 0: it is not kept
};
static thread_local std::vector<Wait> waiting;
static thread_local u64 waiting_for = 0;      ///< The operation's number
static thread_local bool operates = false;    ///< This thread tells when an operation is over

#include "video_core/nx2_coh_book_reach.inc"
#include "video_core/nx2_coh_book_proofs.inc"
namespace { ///< (nx2_coh_book_decide.inc)
bool CloseView(Name name, std::span<const Part> parts);
void CloseWritten(Name name, std::span<const Part> parts, u64 version, u64 a, u64 b);
}
static void StrikeOpen(u64 begin, u64 end, Tally& bytes);
struct Operating;
static std::unique_ptr<Operating> operating;
namespace { ///< (nx2_coh_book_texels.inc)
void CountMoved(const OpRun& r);
void CountSaved(Name image, std::span<const Part> places);
void CountLanded(Name save, u64 lo, u64 hi);
std::vector<Range> PlacesBare(const Entry& e, u64 begin, u64 end);
std::vector<Range> NobodyShows(std::vector<Range> bare, Name self, u64 begin, u64 end);
}
#include "video_core/nx2_coh_book_gate.inc"
#include "video_core/nx2_coh_book_saves.inc"
#include "video_core/nx2_coh_book_op.inc"
#include "video_core/nx2_coh_book_texels.inc"
#include "video_core/nx2_coh_book_decide.inc"

void OperationAccepted() noexcept {
    operates = true;
    if (QuietUnderWay() && waiting.empty()) {
        ++operating->accepted;
        operating->open = operating->silent = false;
        return;
    }
    if (waiting.empty()) return;
    std::vector<Output> outputs;
    for (const Wait& w : waiting) outputs.push_back({w.name, w.places, w.covers});
    ++seen.operations;
    seen.outputs += outputs.size();
    if (waiting.size() > 1) SeeTwice(waiting);
    if (operating) CountWritten(waiting);
    if (!ShortAccepted(outputs) && !OpAccepted(outputs))
    {
        const Timed inner{Work::BookAccept};
        if (operating && BookDoor::decide) operating->untaken += std::ranges::any_of(outputs, [](const Output& w) { return !w.covers; });
        // (by the rules a write counts only where its view has the bytes: a store that came meanwhile stays the newest)
        The().Accepted(outputs, operating && BookDoor::decide);
    }
    if (operating && BookDoor::decide) KeepParts();
    if (Counting) for (const Wait& w : waiting) { // nobody can heal it, if it ends as the only holder
        if (!w.unsavable) continue;
        std::vector<Range> sole;
        The().SoleIn(w.name, w.places, sole);
        for (const Range& r : sole) seen.sole_unsavable_bytes += r.hi - r.lo;
    }
    waiting.clear();
}
static void Wrote(Wait&& output) {
    if (BookDoor::decide && !The().Alone(output.name)) {
        ++decided.written_closed;
        CloseWritten(output.name, output.places, output.version, output.a, output.b);
    }
    const bool open = operates && Coh::g_op.open;
    if (!waiting.empty() && (!open || waiting_for != Coh::g_op.stamp)) OperationAccepted();
    waiting_for = open ? Coh::g_op.stamp : 0;
    waiting.push_back(std::move(output));
    if (!open) {
        const bool was = operates;
        OperationAccepted(); // (a write of its own: whole as it is)
        operates = was;
    }
}

/// The reports accepted on these pages end: whoever brings a value later finds none and writes nothing (PermitReport). In one hold of the page's stripe with
/// the strike, as every landing looks and writes in one hold: it is over before, or it finds this.
static void EndReportsIn(u64 place, u64 size) {
    std::atomic_thread_fence(std::memory_order_seq_cst); // (ReportBegins)
    for (u64 page = place / PageSize; page * PageSize < place + size; ++page) {
        if (report_on[page].load(std::memory_order_seq_cst) == 0) continue;
        std::unique_lock<std::mutex> stripe;
        if (std::mutex* const one = stripe_of ? stripe_of(backing + page * PageSize) : nullptr) stripe = std::unique_lock{*one};
        The().GivenAway(page * PageSize, (page + 1) * PageSize);
        std::vector<Waiting> over;
        {
            Shelf& shelf = ShelfOf(page * PageSize);
            std::scoped_lock lock{shelf.mutex};
            for (auto it = shelf.reports.begin(); it != shelf.reports.end();) {
                if (it->first / PageSize != page) {
                    ++it;
                    continue;
                }
                for (Waiting& w : it->second.older) over.push_back(std::move(w));
                over.push_back(std::move(it->second.latest));
                it = shelf.reports.erase(it);
            }
        }
        for (const Waiting& w : over) EndReport(w);
        decided.report_given_back += over.size();
    }
}

void GivenAway(u64 place, u64 size) noexcept {
    if (!running.load(std::memory_order_relaxed) || size == 0 || place >= backing_size) return;
    ++seen.given_away;
    Trace(Event::Given, Memory, place, place + size);
    if (operating) GiveUpSavesIn(place, size); // (a landing under way on such a page ends first)
    if (operating && BookDoor::decide) EndReportsIn(place, (std::min)(size, backing_size - place));
    The().GivenAway(place, (std::min)(place + size, backing_size));
    if (operating && BookDoor::decide) {
        std::scoped_lock lock{names_mutex};
        for (const void* const ticket : ticket_chunks.In(place, (std::min)(place + size, backing_size))) {
            tickets.at(ticket).debts.Drop(place / PageSize, (place + size) / PageSize);
        }
    }
}

static FenceWrite fence_write;
void SetFenceWrite(FenceWrite queue) noexcept {
    fence_write = std::move(queue);
}

void Written(bool window, u64 begin, u64 end, bool may) noexcept {
    if (!running.load(std::memory_order_relaxed) || resolving) return;
    const Timed timed{Work::Draw};
    if (window) {
        ForPlaces(begin, end, [&](u64, u64 place, u64 size) {
            if (TellsReport(place, place + size)) return;
            Trace(Event::Window, Memory, place, place + size);
            seen.window_over_newer += !The().WindowWritten(place, place + size, !may);
        });
        return;
    }
    // After type, acceptance and reach were resolved, but also for a quiet
    // operation: it skips only the second announcement to the book.
    if (fence_write && begin < end) {
#ifdef NX2_COH_DIAG
        HeldWhy::saves |= u32{1} << (!bound_now.storage                    ? HeldWhy::SaveOther
                                     : bound_now.beside == Beside::Hot   ? HeldWhy::SaveHot
                                     : bound_now.beside == Beside::Alias ? HeldWhy::SaveAlias
                                                                         : HeldWhy::SaveOther);
#endif
        fence_write(begin, end - begin);
    }
    if (bound_now.buffer && bound_now.dma == Dma::None && QuietUnderWay()) return;
    for (const BufferPart& part : BoundTo(begin, end)) {
        if (part.places.empty()) continue;
        for (const Part& r : part.places) Trace(may ? Event::Write : Event::Cover, part.name, r.lo, r.hi);
        if (may && Checks()) seen.write_lacking_shader += LackingBytes(part.name, part.places);
        if (!bound_now.guessed) WrittenOverRest(part.begin, part.end);
        Wrote({.name = part.name, .places = part.places, .covers = !may, .guessed = bound_now.guessed, .bound = bound_now, .a = part.begin, .b = part.end, .version = part.version});
        if (may) NoteWriter(part.places, begin, end);
    }
#ifdef NX2_COH_DIAG
    // By the rules its page is closed before the chip may write there. A sample: is it?
    if (!Checks() || (++seen.written_asked & 15) != 0) return;
    ForPlaces(begin, end, [](u64 device, u64 place, u64 size) {
        for (u64 at = 0; at < size; at += PageSize) {
            if (!page_closed(memory_context, (place + at) / PageSize, (device + at) / PageSize)) seen.written_open_bytes += (std::min)(PageSize, size - at);
        }
    });
#endif
}

bool ProgramCurrent(u64 handle, bool taking, const View* view) noexcept {
    if (!Running()) return false;
    if (!taking && view && view->Clean() && view->Live()) {
        ++seen.shader_uses;
        return true;
    }
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e || e->what != What::Shader) return false;
    if (taking) {
        // Subscribe before reconstructing the program. T admits only bytes
        // that are actually in memory. A concurrent W1 makes it stale again.
        const auto all = Places(e->shows);
        if (all.empty() || SizeOf(all) != e->end - e->begin) return false;
        std::vector<Move> moves;
        (void)The().Take(e->name, all, moves, true);
        EndTake();
    }
    ++seen.shader_uses;
    return The().Clean(e->name);
}

void ShaderUsed(u64 program) noexcept {
    if (!running.load(std::memory_order_relaxed) || !Checks()) return;
    Entry e;
    {
        std::scoped_lock lock{names_mutex};
        const Entry* const found = Find(program);
        if (!found) return;
        e = *found;
    }
    last_program = e.begin;
    ++seen.shader_uses;
    std::vector<Range> lacks;
    const bool stale = The().Lacking(e.name, Places(e.shows), lacks, 1) != 0;
    if (!stale && (seen.shader_uses.load() & 15) != 0) return; // (a look at the code costs its bytes)
    ++seen.shader_looks;
    const bool same = CodeOf(e.shows) == e.code;
    if (stale) {
        ++(same ? seen.shader_stale_same : seen.shader_old);
        if (!same) Differ(Differs::ShaderOld, e.shows.front().place, e.shows.front().size, "used");
    } else if (!same && BothNamed(e)) { // (asked after the look: not stored in between)
        ++seen.shader_wrong;
        Found(Fault::Shader);
        Differ(Differs::WrongShader, e.shows.front().place, e.shows.front().size, "used");
    }
}

void ReportBegins(u64 begin, u64 end) noexcept {
    report_begun = Nowhere;
    if (!running.load(std::memory_order_relaxed)) return;
    Waiting now;
    auto& places = now.parts;
    ForPlaces(begin, end, [&](u64, u64 place, u64 size) { places.push_back({place, place + size}); });
    GiveEdges(places);
    if (places.empty()) return;
    const u64 first = places.front().lo;
    std::unique_lock<std::mutex> stripe;
    if (BookDoor::decide && operating) {
        if (places.size() != 1 || places.front().hi - first != end - begin ||
            first / PageSize != (places.front().hi - 1) / PageSize) return void(++decided.report_no_ticket);
        std::mutex* const lock = stripe_of ? stripe_of(backing + first) : nullptr;
        if (!lock) return void(++decided.report_no_ticket);
        stripe = std::unique_lock{*lock};
    }
    // Counted on its page, then asked again whether the address still leads there. Who unmaps and gives back does it the other way round (EndReportsIn): one sees
    // the other, or the page went before this packet.
    now.page = first / PageSize;
    report_on[now.page].fetch_add(1, std::memory_order_seq_cst);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (stripe.owns_lock() && PlaceOf(begin) != first) {
        report_on[now.page].fetch_sub(1, std::memory_order_relaxed);
        return void(++decided.report_no_ticket);
    }
    report_begun = first;
    report_begun_at = begin;
    ++seen.reports;
    now.report = The().Report(places, now.where, now.save); // Q: W2 and S at once
    now.end = end;
    Waiting oldest{};
    {
        Shelf& shelf = ShelfOf(first);
        std::scoped_lock lock{shelf.mutex};
        auto [it, fresh] = shelf.reports.try_emplace(first, &shelf.nodes);
        auto& line = it->second;
        if ((!BookDoor::decide || !operating) && line.size() == MostReports) {
            oldest = std::move(line.older.front());
            line.older.pop_front();
        }
        if (!fresh) line.older.push_back(std::move(line.latest));
        line.latest = std::move(now);
        if (line.size() > 64) ++seen.reports_extra;
        if (line.size() > seen.reports_most) seen.reports_most = line.size();
    }
    if (oldest.report) {
        ++seen.reports_forgotten;
        EndReport(oldest);
    }
}
ReportOf::ReportOf(u64 id) noexcept : outer{std::exchange(report_now, id)} {}
ReportOf::~ReportOf() {
    report_now = outer;
}

NamedReport ReportNamed(u64 begin, u64 id) noexcept {
    const u64 place = std::exchange(report_begun, Nowhere); // (its page can have been mapped away since: it lies where it began)
    if (!running.load(std::memory_order_relaxed) || place == Nowhere || begin != report_begun_at) return {};
    Shelf& shelf = ShelfOf(place);
    std::scoped_lock lock{shelf.mutex};
    const auto it = shelf.reports.find(place);
    if (it != shelf.reports.end() && it->second.back().id == 0) {
        Waiting& w = it->second.back();
        w.id = id;
        if (id & 1) words_on[w.page].fetch_add(1, std::memory_order_seq_cst);
        if (BookDoor::decide && operating && (id & 1)) The().Value(w.report, w.save);
        return {w.report, place};
    }
    // (given back between its beginning and here: a held word keeps its place, and finds no report there)
    return {0, id & 1 ? place : Nowhere};
}

void ReportCopies(std::span<ReportCopy> copies) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    for (ReportCopy& c : copies) c.place = PlaceOf(c.device);
    {
        std::scoped_lock lock{names_mutex};
        for (ReportCopy& c : copies) {
            c.target = c.save = 0;
            if (c.place == Nowhere || (c.size != 4 && c.size != 8)) continue;
            const Entry* const e = Find(c.handle);
            if (!e || e->what != What::Buffer) continue;
            for (auto s = FirstOver(e->shows, e->longest, c.device);
                 s != e->shows.end() && s->device <= c.device; ++s) {
                if (s->place != Nowhere && c.device + c.size <= s->device + s->size &&
                    s->place + (c.device - s->device) == c.place) {
                    c.target = e->name | s->edge;
                    break;
                }
            }
            // A query in decide was accepted on a single part. A remap cannot transfer
            // its permission to another place, nor can a new query at the same address.
            Shelf& shelf = ShelfOf(c.place);
            const std::scoped_lock held{shelf.mutex};
            const auto it = shelf.reports.find(c.place);
            if (it == shelf.reports.end()) continue;
            const Waiting* const w = it->second.Find(c.report, &Waiting::report);
            if (w && w->parts.size() == 1 && w->parts.front().lo == c.place &&
                w->parts.front().hi >= c.place + c.size) c.save = w->save;
        }
        The().ReportCopies(copies);
    }
#ifdef NX2_COH_DIAG
    seen.report_copy_asked += copies.size();
    for (const ReportCopy& c : copies) {
        if (!c.target) ++seen.report_copy_no_target;
        if (c.mask == (1U << c.size) - 1) {
            Shelf& shelf = ShelfOf(c.place);
            const std::scoped_lock lock{shelf.mutex};
            const auto it = shelf.reports.find(c.place);
            if (Waiting* const w = it == shelf.reports.end() ? nullptr : it->second.Find(c.report, &Waiting::report)) w->copied = Book::NameOf(c.target);
            continue;
        }
        ++seen.report_copy_left;
        if (c.mask) ++seen.report_copy_partial;
        if (c.held) ++seen.report_copy_held;
    }
#endif
}

void ReportCopyRepeat() noexcept {
    ++seen.report_copy_repeat;
}
void ReportCopyOverlap() noexcept {
    ++seen.report_copy_overlap;
    Found(Fault::Report);
}

u64 ReportTicket(const u8* target, u64 id, bool* gone) noexcept {
    if (!running.load(std::memory_order_relaxed)) return 0;
    const u64 place = reinterpret_cast<u64>(target) - reinterpret_cast<u64>(backing);
    Shelf& shelf = ShelfOf(place);
    std::scoped_lock lock{shelf.mutex};
    const auto it = shelf.reports.find(place);
    const Waiting* const at = it == shelf.reports.end() ? nullptr : it->second.Find(id, &Waiting::id);
    if (gone) *gone = !at && BookDoor::decide && operating; // (else the oldest of very many is forgotten: ReportBegins)
    return at ? at->save : 0;
}

ReportPermission PermitReport(const u8* target, u32 size, u64 id, bool provisional) noexcept {
    ReportPermission result{};
    if (!running.load(std::memory_order_relaxed)) return result;
    const u64 place = reinterpret_cast<u64>(target) - reinterpret_cast<u64>(backing);
    if (!id) id = report_now;
    if (place >= backing_size || size < 4 || size > 16 || size > backing_size - place) {
        ++decided.report_no_ticket;
        return result;
    }
    result.place = place;
    result.ticket = ReportTicket(target, id, &result.gone);
    if (!result.ticket) {
        if (!provisional) ++decided.report_no_ticket;
        return result;
    }
    result.mask = The().Permits(result.ticket, place, place + size, result.newer);
    return result;
}
void ReportPermission::Store(u8* target, const u8* bytes, u32 size) const noexcept {
    // High bytes first: the guest may use the low word as a semaphore.
    for (u32 n = size; n > 4; --n) if (mask & (1U << (n - 1))) target[n - 1] = bytes[n - 1];
    if ((mask & 15) == 15 && !(reinterpret_cast<u64>(target) & 3)) {
        u32 value;
        std::memcpy(&value, bytes, 4);
        std::atomic_ref{*reinterpret_cast<u32*>(target)}.store(value, std::memory_order_release);
    } else for (u32 n = 4; n; --n) if (mask & (1U << (n - 1))) target[n - 1] = bytes[n - 1];
}
void ReportPermission::Applied(bool provisional) const noexcept {
    for (u32 rest = mask; rest;) {
        const u32 lo = std::countr_zero(rest), count = std::countr_one(rest >> lo);
        if (provisional) The().Provisional(ticket, place + lo, place + lo + count);
        else The().Landed(ticket, place + lo, place + lo + count);
        rest &= ~(((1U << count) - 1) << lo);
    }
    if (!provisional && mask) ++seen.reports_landed;
}

void ReportPermission::Reduced(u32 told, u32 value) const noexcept {
    // Under the same backing stripe, outside HeldWords::mutex (3.7c, Q).
    if (mask == 15 && value == told) return Applied();
    if (newer) {
        // Only this one's debt ends. Its outer ReportOver will find nothing.
        if (const Waiting w = TakeReport(place, report_now); w.report) EndReport(w);
        ++decided.report_superseded;
        return;
    }
    ++decided.report_retold;
    Trace(Event::Store, Memory, place, place + sizeof(u32));
    The().Stored(place, place + sizeof(u32));
}

void ReportWritten(u64 begin, u64 end) noexcept {
    if (BookDoor::decide && operating) return void(++decided.report_no_ticket);
    if (!running.load(std::memory_order_relaxed)) return;
    const u64 place = PlaceOf(begin);
    if (place == Nowhere) return;
    Waiting w;
    {
        Shelf& shelf = ShelfOf(place);
        const std::scoped_lock lock{shelf.mutex};
        if (const auto it = shelf.reports.find(place); it != shelf.reports.end()) {
            if (const auto* at = it->second.Find(report_now, &Waiting::id)) w = *at;
        }
    }
    if (!w.report && report_now == 0) return Stored(begin, end); // (a release accepted before the book ran)
    // Bytes the report still owes land. Bytes that landed already, or that something newer struck, come again: no harm while
    // memory still has the report's own, else memory goes back.
    std::vector<Range> owes;
    if (w.save) The().Landing(w.save, place, place + (end - begin), owes);
    u64 bytes = 0;
    for (const Range& r : owes) bytes += r.hi - r.lo;
    for (const Range& r : owes) The().Copied(w.save, Memory, {r.lo, r.hi});
    if (bytes != end - begin) {
        ++(w.report ? seen.reports_replayed : seen.reports_unexpected);
        std::vector<Book::Piece> pieces;
        The().Look(place, place + (end - begin), pieces, 16);
        for (const auto& p : pieces) {
            const bool landed = std::ranges::any_of(owes, [&](const Range& r) { return r.lo <= p.lo && p.hi <= r.hi; });
            const bool its_own = w.report && std::any_of(p.what.hold.begin(), p.what.hold.end(), [&](Key k) { return Book::NameOf(k) == w.report; });
            if (!landed && !its_own) The().Copied(Lost, Memory, {p.lo, p.hi});
        }
    }
    {
        // Once, and only this very report: the recorder may have accepted another one here meanwhile, a store may have ended this.
        Shelf& shelf = ShelfOf(place);
        std::scoped_lock lock{shelf.mutex};
        const auto it = shelf.reports.find(place);
        if (it == shelf.reports.end()) return;
        auto* const at = it->second.Find(w.report, &Waiting::report);
        if (!at || at->valued || !The().Done(at->save)) return;
        at->valued = true;
    }
    ++seen.reports_landed;
    HasValue(w);
}

/// The report whose value `id` brings, where it was accepted: `begin` can lead elsewhere by now, or nowhere.
static Waiting TakeNamed(u64 begin, u64 id, u64 place) {
    if (place == Nowhere) return {}; // (it was none, or has no name)
    Waiting w = TakeReport(place, id);
    if constexpr (Counting) decided.report_moved += w.report != 0 && PlaceOf(begin) != place;
    return w;
}

void ReportOver(u64 begin, u64 id, u64 place) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    if (const Waiting w = TakeNamed(begin, id, place); w.report) {
        if (EndReport(w) != 0 && operating) ++decided.report_unfinished;
    }
}

void ReportDropped(u64 begin, u64 id, u64 place) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const Waiting w = TakeNamed(begin, id, place);
    if (!w.report) return;
    ++seen.reports_dropped;
    // The old rules say that something newer lies there: then the book has struck the report.
    std::vector<Range> lacks;
    if (Counting && The().Lacking(w.report, w.parts, lacks, 1) == 0) {
        ++seen.report_not_struck;
        Found(Fault::Report);
        Differ(Differs::WrongReport, PlaceOf(begin), 0, "dropped");
    }
    EndReport(w);
}


void ImageWritten(u64 handle, bool may, bool clear, Reaches reaches, bool null_view, bool copy, bool attachment) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const Timed timed{Work::Draw};
    if (null_view) { // the cache identifies its own null slot; never whitelist a handle value
        ++seen.null_view_writes;
        return;
    }
    if (!copy && QuietUnderWay()) return; // even for W2: any intervening store keeps its bit
    Name name;
    bool unsavable;
    u64 version;
    Rows places;
    {
        std::scoped_lock lock{names_mutex};
        Entry* const e = Find(handle);
        if (e) places = RowsOf(*e, reaches);
        if (places.empty()) {
            ++seen.images_nowhere;
            ++(!e ? seen.nowhere_unknown : e->shows.empty() ? seen.nowhere_nameless : seen.nowhere_unmapped);
            if (const u64 at = e ? e->begin : handle; without_memory.size() < 64 || without_memory.contains(at)) ++without_memory[at];
            else ++seen.nowhere_full;
            return;
        }
        name = e->name;
        unsavable = e->unsavable;
        version = e->version;
    }
    for (const Part& r : places) Trace(clear ? Event::Clear : may ? Event::Write : Event::Cover, name, r.lo, r.hi);
    TraceImage(clear ? ImageEvent::Cleared : may ? ImageEvent::Written : ImageEvent::Covered, name, 0, places);
    // What it lacks just now, by how far the write is known to cover it: what a fetch could skip.
    if (BookDoor::decide && operating && clear && may) { // C1: where its bytes are known it writes just these, for certain. Else its targets were taken before (W3)
        std::scoped_lock lock{names_mutex};
        if (Entry* const e = Find(handle); e && e->cleared) {
            std::vector<Part> cleared;
            const auto spans = std::exchange(e->cleared, std::nullopt);
            for (const auto& [lo, hi] : *spans) OfOffsets(*e, lo, hi, cleared);
            places = std::move(cleared);
            TraceImage(ImageEvent::ClearedPart, name, 0, places);
            if (places.empty()) return; // (it wrote no texel)
            may = false;
        }
    }
    const u64 lacking = Checks() ? LackingBytes(name, places) : 0; // (counted only)
    (!may ? seen.write_lacking_proven : clear ? seen.write_lacking_clear : seen.write_lacking_other) += lacking;
    seen.clears += clear;
    if (clear) ++decided.clears_told, decided.clear_pieces += places.size(); // (how many pieces a clear has that is not quiet)
    if (!may) {
        return Wrote({name, std::move(places), true, unsavable, false, {}, clear, copy, attachment, reaches.slot, reaches.format, clear || copy ? 0 : PartOf(reaches), 0, version});
    }
    // Unknown footprint: T brought what the image lacked before this W3.
    if (clear) return Wrote({name, std::move(places), false, unsavable, false, {}, true, false, attachment, reaches.slot});
    Wrote({name, std::move(places), false, unsavable, false, {}, false, copy, attachment, reaches.slot, reaches.format, copy ? 0 : PartOf(reaches), 0, version});
}

/// A page is open to the game: a native store comes unseen, so no copy may stand beside memory there, however it got its bytes
/// (a load asks before, LoadsMemory). [begin, end) in device addresses.
static void StrikeOpen(u64 begin, u64 end, Tally& bytes) {
    ForPlaces(begin, end, [&](u64 device, u64 place, u64 size) {
        for (u64 lo = place; lo < place + size;) {
            const u64 hi = (std::min)(place + size, (lo & ~(PageSize - 1)) + PageSize);
            if (!page_closed(memory_context, lo / PageSize, (device + (lo - place)) / PageSize)) bytes += The().StrikeOpen(lo, hi);
            lo = hi;
        }
    });
}

/// It reads memory from now on. Over a page that is open to the game it holds nothing: a native store comes unseen. (The program
/// leaves "direct" pages open for good; a copy over them is a shadow, read again at each use.)
static void LoadsMemory(Name name, const Part& r) {
    Touch(name, {r.lo, r.hi});
    Trace(Event::Load, name, r.lo, r.hi);
    std::vector<std::pair<Part, bool>> parts; // closed or not
    {
        std::scoped_lock lock{names_mutex};
        const auto it = by_name.find(name);
        const Entry* const e = it == by_name.end() ? nullptr : Find(it->second);
        if (!e) return;
        for (const Shows& s : e->shows) {
            if (s.place == Nowhere || s.edge != r.edge) continue;
            const u64 end = (std::min)(r.hi, s.place + s.size);
            for (u64 lo = (std::max)(r.lo, s.place); lo < end;) {
                const u64 hi = (std::min)(end, (lo & ~(PageSize - 1)) + PageSize);
                const bool closed = page_closed(memory_context, lo / PageSize, (s.device + (lo - s.place)) / PageSize);
                if (!parts.empty() && parts.back().first.hi == lo && parts.back().second == closed) parts.back().first.hi = hi;
                else parts.push_back({{lo, hi, r.edge}, closed});
                lo = hi;
            }
        }
    }
    for (const auto& [part, closed] : parts) {
        if (closed) {
            The().Copied(Memory, name, part);
            continue;
        }
        seen.loads_open_bytes += part.hi - part.lo;
        The().Overwritten(name, {&part, 1});
    }
}

/// The bytes [begin, end) in device addresses that both entries show: the source's key and the target's part, for each piece.
/// Both keep what lies at one device address in one place; what the source does not show there, or where an address does not say
/// which of two edges is meant, is `without`.
static void Both(const Entry& from, const Entry& to, u64 begin, u64 end, std::vector<std::pair<Key, Part>>& pairs, std::vector<Part>& without) {
    for (auto shown = FirstOver(to.shows, to.longest, begin); shown != to.shows.end() && shown->device < end; ++shown) {
        const Shows& t = *shown;
        const u64 hi = (std::min)(end, t.device + t.size);
        u64 at = (std::max)(begin, t.device);
        if (at >= hi || t.place == Nowhere) continue;
        const auto part = [&](u64 lo, u64 until) { return Part{t.place + (lo - t.device), t.place + (until - t.device), t.edge}; };
        // J: where the source shows no byte at all nothing was copied, and the target stays as it is. Else it has other bytes than the newest now.
        const auto unnamed = [&](u64 lo, u64 until) {
            if (!BookDoor::decide) return without.push_back(part(lo, until));
            for (auto s = FirstOver(from.shows, from.longest, lo); s != from.shows.end() && s->device < until; ++s) {
                const u64 begins = (std::max)(lo, s->device), ends = (std::min)(until, s->device + s->size);
                if (begins >= ends) continue;
                decided.copy_shows_nothing_bytes += begins - lo;
                without.push_back(part(begins, ends));
                lo = ends;
            }
            decided.copy_shows_nothing_bytes += until - lo;
        };
        for (auto s = FirstOver(from.shows, from.longest, at); !from.twice && !to.twice && s != from.shows.end() && s->device < hi; ++s) {
            const u64 lo = (std::max)(at, s->device), until = (std::min)(hi, s->device + s->size);
            if (lo >= until || s->place == Nowhere || s->place - s->device != t.place - t.device) continue;
            if (at < lo) unnamed(at, lo);
            pairs.emplace_back(from.name | s->edge, part(lo, until));
            at = until;
        }
        if (at < hi) unnamed(at, hi);
    }
}

/// The entry's name and the places of the image's bytes `ranges` (offsets from `image_begin` on).
static Name ImagePlaces(u64 handle, u64 image_begin, std::span<const std::pair<u64, u64>> ranges, std::vector<Part>& places) {
    std::scoped_lock lock{names_mutex};
    const Entry* const e = Find(handle);
    if (!e) return Memory;
    for (const auto& [lo, hi] : ranges) {
        OfOffsets(*e, image_begin + lo - e->begin, image_begin + hi - e->begin, places);
    }
    return e->name;
}

void ImageLoads(u64 handle, u64 image_begin, std::span<const std::pair<u64, u64>> ranges) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::vector<Part> places;
    const Name name = ImagePlaces(handle, image_begin, ranges, places);
    if (!name) return;
    LoadCompared(name, places);
    if (any_plant && !places.empty() && untold_image.handle.load() == 0 && Planted(Fault::Untold)) {
        untold_image.Set(handle, {places.front().lo, places.front().hi});
        The().Overwritten(name, places);
        return;
    }
    for (const Part& r : places) LoadsMemory(name, r);
}

void ImageLoadDropped(u64 handle, u64 image_begin, std::span<const std::pair<u64, u64>> ranges) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::vector<Part> places;
    const Name name = ImagePlaces(handle, image_begin, ranges, places);
    The().Overwritten(name, places);
}

void BufferLoads(u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    for (const BufferPart& part : BuffersOver(begin, end)) {
        for (const Part& r : part.places) {
            BufferLoadCompared(part.name, {r.lo, r.hi});
            LoadsMemory(part.name, r);
        }
    }
}

void ImageZeroed(u64 handle) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    Name name = Memory;
    std::vector<Part> places;
    {
        std::scoped_lock lock{names_mutex};
        if (const Entry* const e = Find(handle)) name = e->name, places = Places(e->shows);
    }
    if (name) The().Overwritten(name, places);
}

void ImageCopied(u64 from, u64 to, std::span<const std::pair<u64, u64>> ranges, std::span<const std::pair<u64, u64>> moved,
                 std::optional<std::pair<u64, u64>> gpu, bool converts) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    Name source = Memory, target;
    std::vector<std::pair<Key, Part>> pairs;
    std::vector<Part> without, all;
    {
        std::scoped_lock lock{names_mutex};
        const Entry *const a = Find(from), *const b = Find(to);
        if (!b) return;
        target = b->name;
        all = Places(b->shows);
        if (a) source = a->name;
        if (a && a != b) {
            // Project the existing runs into the coordinates of the copy, keeping every
            // physical place and edge. Both still requires a match on the backing.
            const auto project = [](const Entry& e, u64 base) {
                auto runs = e.shows;
                for (Shows& s : runs) s.device = base + s.offset;
                if (!e.rising) std::ranges::sort(runs, {}, &Shows::device);
                Entry view;
                view.Set(std::move(runs));
                view.name = e.name; // (only now: Set tells the book the placement of the entry it is given, and this one is none of its own)
                return view;
            };
            const Entry src = gpu ? project(*a, gpu->first) : Entry{};
            const Entry dst = gpu ? project(*b, gpu->second) : Entry{};
            for (const auto& [lo, hi] : ranges) Both(gpu ? src : *a, gpu ? dst : *b, lo, hi, pairs, without);
            if (converts) { // (written there, but nobody can name a byte of it)
                for (const auto& [key, p] : pairs) without.push_back(p);
                pairs.clear();
            }
            for (const auto& [lo, hi] : moved) { // (bytes of other places: nobody's newest here)
                const auto there = Within(gpu ? dst : *b, lo, hi);
                without.insert(without.end(), there.begin(), there.end());
                seen.copy_moved_bytes += SizeOf(there);
            }
            ++seen.copies_named;
            seen.copies_moved += !moved.empty();
            for (const auto& [lo, hi] : ranges) seen.copy_same_bytes += hi - lo;
            if (!moved.empty()) NoteMoved(*a, *b);
        }
    }
    if ((gpu || (BookDoor::decide && from != to)) && source && (!ranges.empty() || !moved.empty()) && pairs.empty() && without.empty())
        return; // the copied rectangle has no mapped texel in the target; or the source shows none there (J)
    if (!source || (pairs.empty() && without.empty())) {
        ++seen.copies_unnamed;
        Trace(Event::CopyUnnamed, target, 0, Nowhere);
        const u64 lost = The().Overwritten(target, all);
        if (lost && BookDoor::decide) decided.copy_unnamed_lost_bytes += lost;
        return;
    }
    if (BookDoor::decide) {
        std::vector<Part> to_hold;
        for (const auto& [key, p] : pairs) to_hold.push_back(p);
        CloseView(target, to_hold);
    }
    for (const auto& [key, p] : pairs) {
        Trace(Event::CopyFrom, source, p.lo, p.hi);
        Trace(Event::CopyTo, target, p.lo, p.hi);
        The().Copied(key, target, p);
    }
    const u64 lost = The().Overwritten(target, without);
    if (lost && BookDoor::decide) decided.copy_without_lost_bytes += lost;
}

void BufferJoined(u64 to, u64 from) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    Name target;
    std::vector<std::pair<Key, Part>> pairs;
    std::vector<Part> without;
    {
        std::scoped_lock lock{names_mutex};
        const Entry *const a = Find(from), *const b = Find(to);
        if (!a || !b) return;
        target = b->name;
        Both(*a, *b, a->begin, a->end, pairs, without);
    }
    if (BookDoor::decide) {
        std::vector<Part> to_hold;
        for (const auto& [key, p] : pairs) to_hold.push_back(p);
        CloseView(target, to_hold);
    }
    for (const auto& [key, r] : pairs) {
        Trace(Event::Join, target, r.lo, r.hi);
        The().Copied(key, target, r);
    }
    The().Overwritten(target, without);
}

void Filled(u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    for (const BufferPart& part : BuffersOver(begin, end)) {
        for (const Part& r : part.places) {
            Touch(part.name, {r.lo, r.hi});
            Trace(Event::Fill, part.name, r.lo, r.hi);
            The().Joined(part.name, r);
        }
    }
    StrikeOpen(begin, end, seen.open_filled_bytes);
}

void SaveBegins(const void* ticket, u64 image, u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    Ticket t;
    t.image = image != 0;
    t.picture = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    if (SaveLengths::on && !t.image && BookDoor::Active()) t.lengths = SaveLengths::Capture(begin, end);
    if (BookDoor::decide && operating) {
        ForPlaces(begin, end, [&](u64 device, u64 place, u64 size) { t.route.push_back({device, place, size}); });
    }
    std::vector<BufferPart> parts;
    if (image) {
        std::scoped_lock lock{names_mutex};
        if (const Entry* const e = Find(image)) {
            parts.push_back({e->name, begin, end, Within(*e, begin, end)});
            if (BookDoor::decide && operating) t.bare = PlacesBare(*e, begin, end);
        }
    } else {
        parts = BuffersOver(begin, end);
    }
    for (const BufferPart& part : parts) {
        const bool planted = Planted(Fault::NoDue);
        if (planted) The().plant = Book::Plant::SaveNoDue;
        std::vector<Range> where;
        const Name save = !part.places.empty() ? The().Save(part.name, part.places, where, true) : Memory;
        if (planted) The().plant = LastingPlant();
        for (const Part& r : part.places) Trace(save ? Event::Save : Event::SaveOlder, part.name, r.lo, r.hi);
        if (planted && save) PlantedSave(save);
        t.saves.emplace_back(part.name, save);
        t.at.push_back({part.begin, part.end});
        t.where.push_back(std::move(where));
        t.shown.emplace_back(image ? part.places : std::vector<Part>{});
        std::ranges::sort(t.shown.back(), {}, &Part::lo);
    }
    The().EndOperation();
    if (BookDoor::decide && operating) {
        // S under the caches: the view's count still protects these pages. TakeDebt uses
        // alias_guard. Use the actual counted alias, not necessarily this ticket's address.
        std::scoped_lock lock{gate.mutex};
        // A page with a second address: who shows it there is not looked for (SaveEnds), so nothing is said about it. An address that comes later changes nothing: who is drawn there strikes
        // this save, and memory is named only where the save still stands.
        std::erase_if(t.bare, [last = Nowhere, twice = false](const Range& r) mutable {
            if (const u64 page = r.lo / PageSize; std::exchange(last, page) != page) {
                const u32 counted = gate.device[page].load();
                twice = !gate_alias || counted == 0 || gate_alias(page, (counted - 1) * PageSize, counted * PageSize) != 0;
                decided.bare_second_pages += twice;
            }
            return twice;
        });
        constexpr u64 Most = 512;             // Each call holds alias_guard: no longer than a mapping does
        u64 first = 0, device = 0, count = 0; // Pages that lie side by side here and there: one call
        const auto take = [&] {
            const auto add = [&](u64 from, u64 pages) {
                Common::PageGate::Debt debt;
                ticket_owe((device + from) * PageSize, pages * PageSize, debt);
                return t.debts.Add(first + from, device + from, pages, std::move(debt));
            };
            if (count > 1 && !add(0, count)) {
                for (u64 i = 0; i < count; ++i) decided.holder_on_open_page += !add(i, 1); // Never land on an unprotected or replaced page.
            } else if (count == 1) {
                decided.holder_on_open_page += !add(0, 1);
            }
            count = 0;
        };
        for (const auto& saved : t.where) for (const Range& r : saved) {
            for (u64 page = r.lo / PageSize; page * PageSize < r.hi; ++page) {
                if (page - first < count) continue;
                const u32 counted = ticket_owe ? gate.device[page].load() : 0;
                if (count == Most || (count != 0 && (page != first + count || counted != device + count + 1))) take();
                if (t.debts.Has(page)) continue;
                if (counted == 0) {
                    ++decided.holder_on_open_page;
                    continue;
                }
                if (count == 0) first = page, device = counted - 1;
                ++count;
            }
        }
        take();
    }
    std::scoped_lock lock{names_mutex};
    if (const auto old = tickets.find(ticket); old != tickets.end()) ForgetChunks(ticket, old->second);
    for (const auto& saved : t.where) for (const Range& r : saved) ticket_chunks.Add(ticket, r.lo, r.hi);
    tickets[ticket] = std::move(t);
}

void Landed(const void* ticket, u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    struct Brings {
        Name name{};
        Range at;
        bool image{};
        std::vector<Part> shown;
    };
    boost::container::small_vector<Brings, 2> from;
    {
        std::scoped_lock lock{names_mutex};
        const auto it = tickets.find(ticket);
        if (it == tickets.end()) return;
        for (size_t i = 0; i < it->second.saves.size(); ++i) {
            const Range r{(std::max)(begin, it->second.at[i].lo), (std::min)(end, it->second.at[i].hi)};
            if (r.lo >= r.hi) continue;
            Brings& b = from.emplace_back(it->second.saves[i].second, r, it->second.image);
            ForPlaces(r.lo, r.hi, [&](u64, u64 place, u64 size) {
                if (b.image) Cut(it->second.shown[i], place, place + size, b.shown);
                else b.shown.push_back({place, place + size});
                seen.landed_padding_bytes += b.image ? size : 0;
            });
        }
    }
    for (const auto& [name, r, image, shown] : from) {
        if (image) seen.landed_padding_bytes -= SizeOf(shown);
        for (const Part& p : shown) {
            // (a save of bytes that were not its owner's newest has no name: memory gets bytes the book does not know)
            LandingCompared(name ? name : Lost, p.lo, p.hi - p.lo);
            Trace(Event::Land, name, p.lo, p.hi);
            The().Copied(name ? name : Lost, Memory, {p.lo, p.hi});
        }
    }
    StrikeOpen(begin, end, seen.open_landed_bytes);
}

void BufferBrought(u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    for (const BufferPart& part : BuffersOver(begin, end)) {
        for (const Part& r : part.places) {
            LandingCompared(part.name | r.edge, r.lo, r.hi - r.lo);
            Trace(Event::Bring, part.name, r.lo, r.hi);
            The().Copied(part.name | r.edge, Memory, {r.lo, r.hi});
        }
    }
    StrikeOpen(begin, end, seen.open_brought_bytes);
}

void MemoryGot(u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    ForPlaces(begin, end, [](u64, u64 place, u64 size) {
        seen.memory_got_bytes += size;
        Trace(Event::Got, Memory, place, place + size);
        The().Copied(Lost, Memory, {place, place + size});
    });
}

bool WordOnSavePage(u64 page) noexcept {
    return !Running() || page >= Common::PageGate::g_pages || words_on[page].load() != 0;
}
#ifdef NX2_COH_DIAG
bool DueOnBytes(u64 place, u32 size) noexcept {
    if (!Running() || size == 0 || size > 64 || place + size > backing_size) return true;
    for (u64 at = place; at < place + size; ++at) {
        bool due = false;
        (void)The().Permits(Memory, at, at + 1, due); // (of one byte: whether anything is due there)
        if (due) return true;
    }
    return false;
}
bool ReportOnPage(u64 page) noexcept {
    return Running() && page < Common::PageGate::g_pages && report_on[page].load() != 0;
}
#endif

bool SavePages(const void* ticket, std::vector<u64>& pages) {
    std::scoped_lock lock{names_mutex};
    const auto it = tickets.find(ticket);
    if (it == tickets.end()) return false;
    for (const auto& ranges : it->second.where) {
        for (const Range& r : ranges) {
            const u64 first = r.lo / PageSize, end = (r.hi + PageSize - 1) / PageSize;
            const u64 owed = it->second.debts.Count(first, end);
            for (u64 page = first; page < first + owed; ++page) pages.push_back(page);
            if (first + owed != end) return false;
        }
    }
    return true;
}

void SaveEnds(const void* ticket) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    Ticket t;
    {
        std::scoped_lock lock{names_mutex};
        const auto it = tickets.find(ticket);
        if (it == tickets.end()) return;
        ForgetChunks(ticket, it->second);
        t = std::move(it->second);
        tickets.erase(it);
    }
    for (size_t i = 0; i < t.saves.size(); ++i) {
        const Name save = t.saves[i].second;
        if (!save) continue;
        if (!t.bare.empty() && !The().Done(save)) { // (an image: this is its only save)
            const std::scoped_lock lock{names_mutex};
#ifdef NX2_COH_DIAG
            const auto bytes = [](const std::vector<Range>& all) { return std::accumulate(all.begin(), all.end(), u64{}, [](u64 sum, const Range& r) { return sum + (r.hi - r.lo); }); };
            const u64 asked = bytes(t.bare);
#endif
            const auto nobody = NobodyShows(std::move(t.bare), t.saves[i].first, t.at[i].lo, t.at[i].hi);
#ifdef NX2_COH_DIAG
            decided.bare_shown_bytes += asked - bytes(nobody); // (left as they are, on purpose: the split of 3.7e at the write would settle them)
#endif
            decided.bare_named_bytes += The().LandedWithout(save, nobody);
        }
        if (Counting) CountEnd(t.image ? "image" : "buffer", t.saves[i].first, StillDue(save, t.where[i], t.why == Unlanded::Planted), t.why, t.picture);
        u64 size = 0;
        for (const Range& r : t.where[i]) size += r.hi - r.lo;
        const u64 left = The().EndSave(save, t.where[i]);
        ended[t.image].Add(size, left);
#ifdef NX2_COH_DIAG
        if (left != 0) Common::EarlyDone::g_saves.landed_short.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    if (t.why == Unlanded::Planted) {
        std::scoped_lock lock{save_end.mutex};
        save_end.planted = nullptr; // (if it was overtaken, the next one is tried)
    }
}

#ifdef NX2_COH_DIAG
#include "video_core/nx2_coh_book_drill.inc"

static void RunDrill() {
    Drill();
}
#endif

/// The book's own test, at its own start: it runs with the old rules and with `decide`. A fixed number of steps on small books of its own, no wait.
static void RunSelfTest() {
    const auto from = std::chrono::steady_clock::now();
    u32 checks = 0;
    const u32 failed = SelfTest(checks);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - from).count();
    Coh::SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "coh_book self-test: {} failed of {} ({} us)", failed, checks, us);
    } else {
        LOG_INFO(HW_GPU, "coh_book self-test: passed ({} checks, {} us)", checks, us);
    }
}

} // namespace VideoCommon::CohBook::Feed
