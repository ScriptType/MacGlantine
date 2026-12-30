// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Which output, which reach: the buffer copy a shader really writes through, how far it is known to write, and where one
// operation writes a place twice.

Into::Into(const Bound& bound) noexcept : outer{std::exchange(bound_now, bound)} {}
Into::~Into() {
    bound_now = outer;
}
Bound Now() noexcept {
    return bound_now;
}

/// A shader's written storage binding, by program, stage and index; what it was the last time.
struct Binds {
    u64 times{}, size{}, most{}, address{}, whys{}, guessed{};
    u32 why{};
    bool window{};
};
static std::map<std::tuple<u64, u8, u8>, Binds> binds; ///< The operating thread's, but for the report
static std::mutex binds_mutex;                         ///< Over it and `twice`
constexpr size_t MostBinds = 4096;
static std::array<Tally, static_cast<size_t>(Beside::Count)> beside_bytes{};
static std::array<Tally, static_cast<size_t>(Beside::Count)> beside_bindings{};
static Tally window_bytes{}, window_bindings{}, output_pair_bytes{};

void ReachAsked(ReachState state, u64 ns) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    ++seen.reach_asked;
    seen.reach_ns += ns;
    if (seen.reach_most_ns.load() < ns) seen.reach_most_ns = ns;
    switch (state) {
    case ReachState::Known: ++seen.reach_known; break;
    case ReachState::NoProgram: ++seen.reach_no_program; break;
    case ReachState::Indirect: ++seen.reach_indirect; break;
    case ReachState::WordUnknown: ++seen.reach_word_unknown; break;
    case ReachState::PointerChanged: ++seen.reach_pointer; break;
    case ReachState::Waiting: ++seen.reach_waiting; break;
    case ReachState::LooseOutside: ++seen.reach_loose_outside; break;
    case ReachState::Failed: ++seen.reach_failed; break;
    }
}
/// One written compute binding: what the bound before said of it, and what the evaluation says now.
static void CountReach(const Bound& bound, u64 begin, u64 end) {
    const DispatchWrites& reached = bound.reached;
    if (!reached.known) {
        ++seen.reach_bindings_open;
        if (bound.guessed) seen.reach_open_guess_bytes += end - begin;
        return;
    }
    ++seen.reach_bindings;
    if (bound.guessed) seen.reach_guess_bytes += end - begin;
    u64 whole = 0;
    for (u8 i = 0; i < reached.count; ++i) whole += reached.pieces[i].hi - reached.pieces[i].lo;
    seen.reach_whole_bytes += whole;
    if (reached.gaps) seen.reach_gap_bytes += reached.hi - reached.lo - whole;
    // Two proofs of one write: the evaluation never says more than the bound.
    if (!bound.guessed && reached.hi > end) ++seen.reach_past_bound;
}
/// Where nothing else is known the size word is the end. This is trust in the game's own word, NOT a proof: bytes stored
/// behind a size that is too small are not told to anybody, and stay lost. `word_short`: it is shown to be wrong (must stay 0).
static u64 EndByWord(const Bound& bound, u64 begin, u64 end) {
    const DispatchWrites& reached = bound.reached;
    if (reached.known) {
        seen.word_short += bound.word_reach && reached.count && reached.pieces[reached.count - 1].hi > begin + bound.word_reach;
        return end;
    }
    if (!bound.guessed) return end;
    ++(bound.word_reach ? seen.word_bindings : seen.word_none);
    if (!bound.word_reach || begin + bound.word_reach >= end) return end;
    seen.word_spared_bytes += end - begin - bound.word_reach;
    return begin + bound.word_reach;
}
void BindOverflow() noexcept {
    if (running.load(std::memory_order_relaxed)) ++seen.bind_overflow;
}

Resolves::Resolves(const Bound& told, bool window, u64 begin, u64 end, bool accepted) noexcept {
    if (accepted && begin < end && running.load(std::memory_order_relaxed)) {
        Bound bound = told;
        if (bound.storage && bound.stage == 5) CountReach(bound, begin, end);
        if (bound.storage) end = EndByWord(bound, begin, end);
        if (bound.reached.known) {
            bound.guessed = false;
            bound.why = Proven;
        }
        if (bound.storage) {
            ++seen.bindings;
            if (BookDoor::Active()) {
                auto& n = window ? window_bindings : beside_bindings[static_cast<size_t>(bound.beside)];
                n.fetch_add(1, std::memory_order_relaxed);
            }
            seen.bindings_guessed += bound.guessed;
        }
        if (bound.storage && Checks()) {
            std::scoped_lock lock{binds_mutex};
            const std::tuple key{bound.program, bound.stage, bound.index};
            if (binds.size() < MostBinds || binds.contains(key)) {
                Binds& b = binds[key];
                ++b.times;
                b.guessed += bound.guessed;
                b.whys += b.times == 1 || b.why != bound.why;
                b.why = bound.why;
                b.size = end - begin;
                b.most = (std::max)(b.most, end - begin);
                b.address = begin;
                b.window = window;
            } else {
                ++seen.bind_hist_full;
            }
        }
        if (SaveLengths::on && bound.storage && BookDoor::Active() && begin < end) {
            SaveLengths::Binding(begin, end, bound.program, window);
        }
        const Into into{bound};
        const auto write = [&](u64 lo, u64 hi, bool may) {
            if (BookDoor::Active()) { // not the startup drill
                auto& bytes = window ? window_bytes : beside_bytes[static_cast<size_t>(bound.beside)];
                bytes.fetch_add(hi - lo, std::memory_order_relaxed);
            }
            Written(window, lo, hi, may);
        };
        if (bound.reached.known) bound.reached.ForEach(write);
        else write(begin, end, true);
    }
    resolving = true;
}
Resolves::~Resolves() {
    resolving = false;
}

/// The buffer copy the write goes through, if Into said which, else those in use there. Behind the end of the copy that was
/// bound nothing is written: the chip keeps within a binding, and a binding within its buffer.
static bool MappedPart(u64 handle, u64 begin, u64 end, BufferPart& part); ///< (nx2_coh_book_op.inc)
static std::vector<BufferPart> BoundTo(u64 begin, u64 end) {
    ++seen.bound_writes;
    if (bound_now.dma != Dma::None) {
        const bool copy = bound_now.dma == Dma::Copy;
        ++(copy ? seen.dma_copy : seen.dma_clear);
        (copy ? seen.dma_copy_bytes : seen.dma_clear_bytes) += end - begin;
    }
    if (bound_now.buffer == 0) {
        ++seen.bound_nobody;
        if (bound_now.storage) ++seen.bind_bad;
        return BuffersOver(begin, end);
    }
    BufferPart part;
    if (!MappedPart(bound_now.buffer, begin, end, part)) {
        std::scoped_lock lock{names_mutex};
        if (const Entry* const e = Find(bound_now.buffer); e && e->what == What::Buffer) {
            const u64 lo = (std::max)(begin, e->begin), hi = (std::min)(end, e->end);
            part = {e->name, lo, hi, lo < hi ? Within(*e, lo, hi) : std::vector<Part>{}, e->version};
        }
    }
    if (!part.name) { // (joined into another one since it was bound)
        ++seen.bound_gone;
        ++seen.bind_bad;
        return BuffersOver(begin, end);
    }
    if (part.begin >= part.end) ++seen.bind_bad;
    seen.bound_past_bytes += (end - begin) - (part.begin < part.end ? part.end - part.begin : 0);
    if (Checks() && (seen.bound_writes.load() & 15) == 0) { // whom the range alone would have named instead
        ++seen.bound_sampled;
        u64 others = 0;
        for (const BufferPart& p : BuffersOver(begin, end)) others += p.name != part.name ? p.end - p.begin : 0;
        seen.bound_others += others != 0;
        seen.bound_others_bytes += others;
    }
    return {std::move(part)};
}

/// Where outputs of one operation lie over each other through different views (W4).
struct Twice {
    u64 times{}, bytes{};
    std::string who;
};
static std::map<std::tuple<u64, u64, bool, bool, u64>, Twice> twice; ///< Under binds_mutex: by first places, guessed or not, and program
static void SeeTwice(const std::vector<Wait>& outputs) {
    const auto guarded = [](const Wait& w) {
        return w.bound.storage && (w.bound.beside == Beside::Output || w.bound.beside == Beside::Targets || w.bound.beside == Beside::Feedback);
    };
    const bool checks = Checks();
    if (!checks && !(BookDoor::Active() && std::ranges::any_of(outputs, guarded))) return;
    std::vector<Range> hulls;
    for (const Wait& w : outputs) {
        Range hull{Nowhere, 0};
        for (const Part& p : w.places) hull = {(std::min)(hull.lo, p.lo), (std::max)(hull.hi, p.hi)};
        hulls.push_back(hull);
    }
    for (size_t j = 1; j < outputs.size(); ++j) {
        for (size_t i = 0; i < j; ++i) {
            const Wait &a = outputs[i], &b = outputs[j];
            if (a.name == b.name || hulls[i].hi <= hulls[j].lo || hulls[j].hi <= hulls[i].lo) continue;
            const bool output = (guarded(a) && !b.bound.buffer) || (guarded(b) && !a.bound.buffer);
            if (!checks && !output) continue;
            u64 bytes = 0;
            for (const Part& p : a.places) {
                for (const Part& q : b.places) {
                    const u64 lo = (std::max)(p.lo, q.lo), hi = (std::min)(p.hi, q.hi);
                    bytes += lo < hi ? hi - lo : 0;
                }
            }
            if (bytes == 0) continue;
            if (output && BookDoor::Active()) output_pair_bytes.fetch_add(bytes, std::memory_order_relaxed);
            if (!checks) continue;
            (a.guessed != b.guessed ? seen.both_guessed_bytes : seen.both_known_bytes) += bytes;
            std::scoped_lock lock{binds_mutex};
            const std::tuple key{hulls[i].lo, hulls[j].lo, a.guessed, b.guessed, last_program};
            if (twice.size() >= 1024 && !twice.contains(key)) {
                ++seen.twice_full;
                continue;
            }
            Twice& t = twice[key];
            ++t.times;
            t.bytes += bytes;
            if (t.who.empty()) {
                const auto text = [&](const Wait& w, const Range& hull) { return fmt::format("{} [{:#x},{:#x}){}{}", NameText(w.name), hull.lo, hull.hi, w.covers ? " covers" : "", w.guessed ? " guessed" : ""); };
                t.who = text(a, hulls[i]) + " and " + text(b, hulls[j]);
            }
        }
    }
}

static std::string WhyText(u32 why) {
    switch (why) {
    case 0: return "the shader's translation does not say";
    case Shader::WRITE_BOUND_REJECT_CANDIDATES: return "a write picks its buffer at run time";
    case Shader::WRITE_BOUND_REJECT_LOADED: return "a write through a loaded pointer";
    case Shader::WRITE_BOUND_REJECT_UNTRACKED: return "global stores may go there";
    case Shader::WRITE_BOUND_REJECT_STAGE: return "joined vertex stages";
    case Shader::WRITE_BOUND_REJECT_SIZE: return "the bound grew too long";
    case Shader::WRITE_BOUND_REJECT_IMMEDIATE: return "an immediate that is no u32";
    case Shader::WRITE_BOUND_REJECT_LOOP: return "a value carried around a loop";
    case Proven: return "proven";
    case PointerChanged: return "the word its offsets start from is another one or not known";
    case WordUnknown: return "a word or count of the bound is not known";
    case Table: return "a pointer out of a table, no bound is looked for";
    default: break;
    }
    if (why < Shader::WRITE_BOUND_REJECT_SPECIAL) return fmt::format("the bound does not go through {}", Shader::IR::NameOf(static_cast<Shader::IR::Opcode>(why - 1)));
    return fmt::format("reason {:#x}", why);
}
/// Each written storage binding whose size is a guess and which nothing bounds; the most used first.
static void ReportBindings(u64 count) {
    if (BookDoor::decide) {
        constexpr std::array names{"other", "policy", "hot", "demoted", "mapping", "slice", "alias", "output", "book", "lease", "copy", "targets", "feedback"};
        static_assert(names.size() == beside_bytes.size());
        std::string reasons, bindings;
        u64 copies = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const u64 bytes = beside_bytes[i].load(std::memory_order_relaxed);
            copies += bytes;
            reasons += fmt::format(" {}={:.1f}", names[i], double(bytes) / double(count));
            bindings += fmt::format(" {}={:.2f}", names[i], double(beside_bindings[i].load()) / double(count));
        }
        LOG_INFO(HW_GPU, "coh_book windows pictures={} bytes/picture direct={:.1f} beside={:.1f}{}",
                 count, double(window_bytes.load()) / double(count), double(copies) / double(count), reasons);
        LOG_INFO(HW_GPU, "coh_book windows written storage bindings/picture direct={:.2f}{} image_pair_bytes/picture={:.1f}",
                 double(window_bindings.load()) / double(count), bindings, double(output_pair_bytes.load()) / double(count));
    }
    std::vector<std::pair<std::tuple<u64, u8, u8>, Binds>> open;
    size_t all = 0;
    {
        std::scoped_lock lock{binds_mutex};
        all = binds.size();
        for (const auto& b : binds) {
            if (b.second.guessed != 0) open.push_back(b);
        }
    }
    std::ranges::sort(open, std::greater{}, [](const auto& b) { return b.second.guessed; });
    LOG_INFO(HW_GPU, "coh_book written bindings: {} kinds, {} of them at some time without a bound; {:.1f} a picture, {:.1f} without", all, open.size(),
             static_cast<double>(seen.bindings) / static_cast<double>(count), static_cast<double>(seen.bindings_guessed) / static_cast<double>(count));
    for (size_t i = 0; i < open.size(); ++i) {
        const auto& [program, stage, index] = open[i].first;
        const Binds& b = open[i].second;
        LOG_INFO(HW_GPU, "coh_book unbounded {} shader {:016x} binding {}: {:.2f} a picture ({} of {} times), last {:#x}+{:#x} most {:#x}{}; {}{}", stage == 5 ? "compute" : fmt::format("stage {}", stage), program, index,
                 static_cast<double>(b.guessed) / static_cast<double>(count), b.guessed, b.times, b.address, b.size, b.most, b.window ? " window" : "", WhyText(b.why), b.whys > 1 ? fmt::format(" (the reason changed {} times)", b.whys - 1) : "");
    }
}
static void ReportTwice(u64 count) {
    std::vector<Twice> most;
    {
        std::scoped_lock lock{binds_mutex};
        for (const auto& [key, t] : twice) most.push_back(t);
    }
    std::ranges::sort(most, std::greater{}, &Twice::bytes);
    LOG_INFO(HW_GPU, "coh_book written twice by one operation: {} kinds, a picture {} bytes where one is guessed, {} bytes else", most.size(), seen.both_guessed_bytes / count, seen.both_known_bytes / count);
    for (size_t i = 0; i < (std::min<size_t>)(most.size(), 8); ++i) LOG_INFO(HW_GPU, "coh_book twice {:.2f} a picture, {} bytes each: {}", static_cast<double>(most[i].times) / static_cast<double>(count), most[i].bytes / most[i].times, most[i].who);
}
