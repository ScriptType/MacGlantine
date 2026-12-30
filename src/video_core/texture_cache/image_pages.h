// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"

namespace VideoCommon {

/// The guest memory of an image that is not one device range (formal-v3/scatter-page.tla): made once, before the image
/// is first counted, and never edited. A change of the mapping under a live image makes a new list (Remapped), which
/// shares with the old one all but what differs: it costs by what differs, not by the length, and whoever holds the old
/// list keeps it as it was.
/// What counts, finds or marks the image's pages goes by this list, never by first address plus size.
///
/// Memory the image uses at several offsets is counted and registered once: the cached count of a page is a u8.
struct ImagePages {
    static constexpr u64 PageBits = 12;
    /// A run that goes or comes costs in the trees about as much as this many when all are put in order anew.
    /// So a change is not dearer than that, and does not grow with the runs unless much of the list differs.
    static constexpr size_t RunsPerEdit = 32;

    struct Run {
        u64 offset; ///< In the image
        DAddr device;
        u64 size;

        [[nodiscard]] bool operator==(const Run&) const = default;
    };
    /// All runs on the same pages
    struct Span {
        DAddr device;
        u64 size;
        bool several; ///< The image uses these pages at more than one offset
    };
    using Cuts = boost::container::small_vector<u64, 16>; ///< Device pages, by page
    using Parts = std::vector<std::pair<u64, u64>>; ///< Ranges of image offsets, by offset

#ifdef NX2_COH_DIAG
    bool planted = false; ///< Of an image in one device range, cut up by ImagePagesDiag::Plant
#endif

    /// `runs`: offset, device address and size, by offset, none empty.
    [[nodiscard]] static std::shared_ptr<const ImagePages> Make(std::vector<Run> runs) {
        std::vector<Run> sorted = runs;
        std::ranges::sort(sorted, {}, PageAndOffset);
        if (const Cuts cuts = SplitRepeats(sorted); !cuts.empty()) [[unlikely]] {
            std::vector<Run> split;
            split.reserve(sorted.size());
            for (const Run& run : runs) {
                AddCut(split, run, cuts);
            }
            runs = std::move(split);
        }
        auto list = std::make_shared<ImagePages>();
        list->count = runs.size();
        list->by_offset.Build(runs);
        list->by_page.Build(sorted);
        list->SetAround();
        return list;
    }

    /// The parts of the offsets [begin, end) that lie on other memory than `mapped` (as for Make) says.
    [[nodiscard]] Parts Changed(u64 begin, u64 end, std::span<const Run> mapped) const {
        std::vector<Run> now;
        ForRuns(begin, end, [&now](u64 offset, DAddr device, u64 size) { Append(now, offset, device, size); });
        Parts parts;
        size_t left = 0;
        size_t right = 0;
        for (u64 at = begin; at < end;) {
            u64 stop = end;
            const auto device = [&](std::span<const Run> runs, size_t& index) {
                while (index < runs.size() && runs[index].offset + runs[index].size <= at) {
                    ++index;
                }
                if (index == runs.size()) {
                    return ~DAddr{};
                }
                const Run& run = runs[index];
                stop = (std::min)(stop, run.offset > at ? run.offset : run.offset + run.size);
                return run.offset > at ? ~DAddr{} : run.device + (at - run.offset);
            };
            const DAddr was = device(now, left);
            if (was != device(mapped, right)) {
                if (!parts.empty() && parts.back().second == at) {
                    parts.back().second = stop;
                } else {
                    parts.emplace_back(at, stop);
                }
            }
            at = stop;
        }
        return parts;
    }

    /// The list after the mapping of the offsets in `parts` became what `mapped` (as for Make) says there.
    [[nodiscard]] std::shared_ptr<const ImagePages> Remapped(const Parts& parts, std::span<const Run> mapped) const {
        if (size_t edits = count / RunsPerEdit; parts.size() * 16 <= edits) { // (a part mostly takes 2 to 8)
            auto next = std::make_shared<ImagePages>(*this);
#ifdef NX2_COH_DIAG
            next->planted = false;
#endif
            if (std::ranges::all_of(parts, [&](const auto& part) {
                    return next->Replace(part.first, part.second, mapped, edits);
                })) {
                next->SetAround();
                return next;
            }
        }
        std::vector<Run> runs; // a short list, or much of it differs: all of it anew
        runs.reserve(count + mapped.size() + 1);
        const auto add = [&runs](u64 offset, DAddr device, u64 size) { Append(runs, offset, device, size); };
        u64 at = 0;
        for (const auto& [begin, end] : parts) {
            ForRuns(at, begin, add);
            AppendMapped(mapped, begin, end, runs);
            at = end;
        }
        ForRuns(at, ~u64{0}, add);
        return Make(std::move(runs));
    }

    [[nodiscard]] bool Empty() const noexcept {
        return by_offset.Empty();
    }

    /// The run of the lowest offset in a list that is not empty
    [[nodiscard]] const Run& Front() const noexcept {
        return *by_offset.First([](const Run&) { return false; });
    }

    /// The range around the pages of a list that is not empty
    [[nodiscard]] std::pair<DAddr, DAddr> Around() const noexcept {
        return around;
    }

    /// The device address of an image offset, or none for a hole.
    [[nodiscard]] std::optional<DAddr> At(u64 offset) const noexcept {
        const Run* const run = by_offset.First([offset](const Run& x) { return x.offset + x.size <= offset; });
        return run != nullptr && run->offset <= offset ? std::optional{run->device + (offset - run->offset)}
                                                       : std::nullopt;
    }

    /// func(device address, bytes) for the memory of the image offsets [begin, end).
    template <typename Func>
    void ForRange(u64 begin, u64 end, Func&& func) const {
        ForRuns(begin, end, [&func](u64, DAddr device, u64 size) { func(device, size); });
    }

    /// ... func(offset, device address, bytes)
    template <typename Func>
    void ForRuns(u64 begin, u64 end, Func&& func) const {
        by_offset.From([begin](const Run& run) { return run.offset + run.size <= begin; }, [&](const Run& run) {
            if (run.offset >= end) {
                return false;
            }
            const u64 low = (std::max)(begin, run.offset) - run.offset;
            const u64 high = (std::min)(end, run.offset + run.size) - run.offset;
            func(run.offset + low, run.device + low, high - low);
            return true;
        });
    }

    /// func(span) for all of them, by address; no page is in two.
    template <typename Func>
    void ForAllSpans(Func&& func) const {
        ForSpansFrom(0, [&func](const Span& span) {
            func(span);
            return true;
        });
    }

    /// ... for the spans with a byte in [begin, end)
    template <typename Func>
    void ForSpans(DAddr begin, DAddr end, Func&& func) const {
        ForSpansFrom(begin >> PageBits, [&](const Span& span) {
            if (span.device >= end) {
                return false;
            }
            if (span.device + span.size > begin) {
                func(span);
            }
            return true;
        }, end);
    }

    [[nodiscard]] bool Touches(DAddr begin, DAddr end) const noexcept {
        bool touches = false;
        u64 page = 0;
        DAddr low = 0; // of the span so far
        DAddr high = 0;
        by_page.From([begin](const Run& run) { return EndPage(run) <= begin >> PageBits; }, [&](const Run& run) {
            const bool same = high != 0 && FirstPage(run) == page;
            page = FirstPage(run);
            low = same ? (std::min)(low, run.device) : run.device;
            high = same ? (std::max)(high, run.device + run.size) : run.device + run.size;
            touches = low < end && begin < high;
            return !touches && page << PageBits < end;
        });
        return touches;
    }

    /// func(begin, end) for each range of image offsets that lies on the bytes [begin, end) of `span`.
    template <typename Func>
    void ForOffsets(const Span& span, DAddr begin, DAddr end, Func&& func) const {
        ForPlaces(span.device >> PageBits, [&](const Run& run) {
            const DAddr low = (std::max)(begin, run.device);
            const DAddr high = (std::min)(end, run.device + run.size);
            if (low < high) {
                func(run.offset + (low - run.device), run.offset + (high - run.device));
            }
            return true;
        });
    }

private:
    /// Runs in the order of a key, as a search tree that is never edited: a change copies the nodes on the way to it.
    /// Its shape follows from hashes of the keys (a treap), so its depth stays near the logarithm of its size.
    ///
    /// The nodes of Build lie in one block, which every tree made from it by changes keeps: a pointer to such a node
    /// owns nothing. Only the nodes of changes are owned by whoever points to them.
    template <auto KeyOf>
    class Tree {
        struct Node;
        using Ref = std::shared_ptr<const Node>;
        struct Node {
            Run run;
            u64 rank;
            Ref left;
            Ref right;
        };

    public:
        [[nodiscard]] bool Empty() const noexcept {
            return !root;
        }
        /// The first run `before` does not hold for, the last one it holds for (it holds for the first ones only)
        template <typename Pred>
        [[nodiscard]] const Run* First(Pred&& before) const noexcept {
            const Run* found = nullptr;
            for (const Node* node = root.get(); node != nullptr;) {
                if (before(node->run)) {
                    node = node->right.get();
                } else {
                    found = &node->run;
                    node = node->left.get();
                }
            }
            return found;
        }
        template <typename Pred>
        [[nodiscard]] const Run* Last(Pred&& before) const noexcept {
            const Run* found = nullptr;
            for (const Node* node = root.get(); node != nullptr;) {
                if (before(node->run)) {
                    found = &node->run;
                    node = node->right.get();
                } else {
                    node = node->left.get();
                }
            }
            return found;
        }
        /// func(run) from First(before) on, until it returns false
        template <typename Pred, typename Func>
        void From(Pred&& before, Func&& func) const {
            if (!as_built) {
                Visit(root.get(), before, func);
                return;
            }
            for (auto node = std::ranges::partition_point(*block, before, &Node::run); // (they lie in order there)
                 node != block->end() && func(node->run); ++node) {
            }
        }
        /// `runs` in order: each new one goes to the right end, below the first of a higher rank.
        void Build(std::span<const Run> runs) {
            const auto in_block = [](const Node* node) { return Ref{Ref{}, node}; };
            const auto nodes = std::make_shared<std::vector<Node>>();
            nodes->reserve(runs.size());
            boost::container::small_vector<Node*, 64> right_edge; // from the root down
            for (const Run& run : runs) {
                Node& node = nodes->emplace_back(run, Rank(run), nullptr, nullptr);
                while (!right_edge.empty() && right_edge.back()->rank < node.rank) {
                    node.left = in_block(right_edge.back());
                    right_edge.pop_back();
                }
                if (!right_edge.empty()) {
                    right_edge.back()->right = in_block(&node);
                }
                right_edge.push_back(&node);
            }
            root = right_edge.empty() ? nullptr : in_block(right_edge.front());
            block = nodes;
            as_built = true;
        }
        void Insert(const Run& run) {
            as_built = false;
            auto [left, right] = Split(root, KeyOf(run));
            root = Merge(Merge(left, std::make_shared<Node>(run, Rank(run), nullptr, nullptr)), right);
        }
        void Erase(const Run& run) {
            as_built = false;
            root = Without(root, KeyOf(run));
        }

    private:
        [[nodiscard]] static u64 Rank(const Run& run) noexcept {
            const auto [high, low] = KeyOf(run);
            u64 x = high * 0x9e3779b97f4a7c15ULL + low;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
        template <typename Pred, typename Func>
        static bool Visit(const Node* node, Pred& before, Func& func) {
            if (node == nullptr) {
                return true;
            }
            if (!before(node->run) && (!Visit(node->left.get(), before, func) || !func(node->run))) {
                return false;
            }
            return Visit(node->right.get(), before, func);
        }
        [[nodiscard]] static Ref With(const Ref& node, Ref left, Ref right) {
            return std::make_shared<Node>(node->run, node->rank, std::move(left), std::move(right));
        }
        template <typename Key>
        [[nodiscard]] static std::pair<Ref, Ref> Split(const Ref& node, const Key& key) {
            if (!node) {
                return {};
            }
            if (KeyOf(node->run) < key) {
                auto [left, right] = Split(node->right, key);
                return {With(node, node->left, std::move(left)), std::move(right)};
            }
            auto [left, right] = Split(node->left, key);
            return {std::move(left), With(node, std::move(right), node->right)};
        }
        [[nodiscard]] static Ref Merge(const Ref& left, const Ref& right) {
            if (!left || !right) {
                return left ? left : right;
            }
            return left->rank >= right->rank ? With(left, left->left, Merge(left->right, right))
                                             : With(right, Merge(left, right->left), right->right);
        }
        template <typename Key>
        [[nodiscard]] static Ref Without(const Ref& node, const Key& key) {
            if (!node) {
                return nullptr;
            }
            const auto own = KeyOf(node->run);
            return own == key  ? Merge(node->left, node->right)
                   : own < key ? With(node, node->left, Without(node->right, key))
                               : With(node, Without(node->left, key), node->right);
        }

        std::shared_ptr<const std::vector<Node>> block;
        bool as_built = false; ///< No change since Build
        Ref root;
    };

    [[nodiscard]] static u64 FirstPage(const Run& run) noexcept {
        return run.device >> PageBits;
    }
    [[nodiscard]] static u64 EndPage(const Run& run) noexcept {
        return ((run.device + run.size - 1) >> PageBits) + 1;
    }
    [[nodiscard]] static std::pair<u64, u64> Offset(const Run& run) noexcept {
        return {run.offset, 0};
    }
    [[nodiscard]] static std::pair<u64, u64> PageAndOffset(const Run& run) noexcept {
        return {FirstPage(run), run.offset};
    }

    /// Adds a run behind the others, or to the last one where it goes on from it.
    static void Append(std::vector<Run>& to, u64 offset, DAddr device, u64 size) {
        if (!to.empty() && to.back().offset + to.back().size == offset && to.back().device + to.back().size == device) {
            to.back().size += size;
        } else {
            to.push_back({offset, device, size});
        }
    }
    /// The same, for the bytes of `run` at the offsets [begin, end)
    static void AppendPart(std::vector<Run>& to, const Run& run, u64 begin, u64 end) {
        const u64 low = (std::max)(begin, run.offset);
        const u64 high = (std::min)(end, run.offset + run.size);
        if (low < high) {
            Append(to, low, run.device + (low - run.offset), high - low);
        }
    }

    /// The same, for what `mapped` (as for Make) says about the offsets [begin, end)
    static void AppendMapped(std::span<const Run> mapped, u64 begin, u64 end, std::vector<Run>& to) {
        for (auto run = std::ranges::upper_bound(mapped, begin, {}, [](const Run& x) { return x.offset + x.size; });
             run != mapped.end() && run->offset < end; ++run) {
            AppendPart(to, *run, begin, end);
        }
    }

    /// Adds `run` cut at the starts of the pages `cuts`.
    static void AddCut(std::vector<Run>& to, Run run, const Cuts& cuts) {
        const DAddr end = run.device + run.size;
        for (auto cut = std::ranges::upper_bound(cuts, FirstPage(run)); cut != cuts.end() && (*cut << PageBits) < end;
             ++cut) {
            const u64 size = (*cut << PageBits) - run.device;
            to.push_back({run.offset, run.device, size});
            run = {run.offset + size, run.device + size, run.size - size};
        }
        to.push_back(run);
    }

    static void SortCuts(Cuts& cuts) {
        std::ranges::sort(cuts);
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    }

    /// Cuts the runs, which are and stay sorted by page and offset, so that two of them lie on the same pages or on
    /// none in common. Returns the pages where.
    [[nodiscard]] static Cuts SplitRepeats(std::vector<Run>& sorted) {
        Cuts cuts;
        std::vector<Run> split;
        for (size_t begin = 0; begin < sorted.size();) { // the runs [begin, end) hang together
            u64 end_page = EndPage(sorted[begin]);
            bool same = true;
            size_t end = begin + 1;
            for (; end < sorted.size() && FirstPage(sorted[end]) < end_page; ++end) {
                same = same && FirstPage(sorted[end]) == FirstPage(sorted[begin]) && EndPage(sorted[end]) == end_page;
                end_page = (std::max)(end_page, EndPage(sorted[end]));
            }
            const std::span<const Run> together{sorted.data() + begin, end - begin};
            if (!same) {
                if (cuts.empty()) {
                    split.assign(sorted.begin(), sorted.begin() + begin);
                }
                SplitTogether(split, together, cuts);
            } else if (!cuts.empty()) {
                split.insert(split.end(), together.begin(), together.end());
            }
            begin = end;
        }
        if (!cuts.empty()) {
            sorted = std::move(split);
        }
        return cuts;
    }

    /// ... for runs that hang together; adds them to `to` and the pages to `cuts`.
    static void SplitTogether(std::vector<Run>& to, std::span<const Run> together, Cuts& cuts) {
        Cuts own;
        for (const Run& run : together) {
            for (const u64 page : {FirstPage(run), EndPage(run)}) {
                if (own.size() < 2 || (own.back() != page && own[own.size() - 2] != page)) {
                    own.push_back(page);
                }
            }
        }
        SortCuts(own);
        // Sorted by counting how many start at each cut.
        const auto for_pieces = [&](auto&& func) {
            size_t first = 0;
            for (Run run : together) {
                while (own[first] < FirstPage(run)) {
                    ++first;
                }
                for (size_t cut = first; run.size != 0; ++cut) {
                    const u64 size = (std::min)(run.size, (own[cut + 1] << PageBits) - run.device);
                    func(cut, Run{run.offset, run.device, size});
                    run = {run.offset + size, run.device + size, run.size - size};
                }
            }
        };
        boost::container::small_vector<size_t, 17> ends(own.size() + 1);
        for_pieces([&ends](size_t cut, const Run&) { ++ends[cut + 1]; });
        for (size_t cut = 1; cut < ends.size(); ++cut) {
            ends[cut] += ends[cut - 1];
        }
        const size_t base = to.size();
        to.resize(base + ends.back());
        for_pieces([&](size_t cut, const Run& piece) { to[base + ends[cut]++] = piece; });
        auto begin = to.begin() + base;
        for (size_t cut = 0; cut + 1 < own.size(); ++cut) { // each is a few sorted parts behind each other
            const auto end = to.begin() + base + ends[cut];
            if (const auto middle = std::ranges::is_sorted_until(begin, end, {}, &Run::offset); middle != end) {
                std::ranges::sort(middle, end, {}, &Run::offset);
                std::ranges::inplace_merge(begin, middle, end, {}, &Run::offset);
            }
            begin = end;
        }
        cuts.insert(cuts.end(), own.begin(), own.end());
    }

    /// The run of the lowest offset on the device page, or on the next one the image has
    [[nodiscard]] const Run* Place(u64 page) const noexcept {
        return by_page.First([page](const Run& run) { return EndPage(run) <= page; });
    }
    /// func(run) for the runs that start on the page, by offset, until it returns false
    template <typename Func>
    void ForPlaces(u64 page, Func&& func) const {
        by_page.From([page](const Run& run) { return FirstPage(run) < page; },
                     [&](const Run& run) { return FirstPage(run) == page && func(run); });
    }
    /// func(span) from the one with `page` or the next on, until it returns false; none that starts at `end` or later
    template <typename Func>
    void ForSpansFrom(u64 page, Func&& func, DAddr end = ~DAddr{}) const {
        std::optional<Span> span;
        bool more = true;
        by_page.From([page](const Run& run) { return EndPage(run) <= page; }, [&](const Run& run) {
            if (span && (span->device >> PageBits) == FirstPage(run)) {
                const DAddr end = (std::max)(span->device + span->size, run.device + run.size);
                span->device = (std::min)(span->device, run.device);
                span->size = end - span->device;
                span->several = true;
                return true;
            }
            more = (!span || func(*span)) && FirstPage(run) << PageBits < end;
            span = Span{run.device, run.size, false};
            return more;
        });
        if (more && span) {
            func(*span);
        }
    }

    void SetAround() {
        if (!Empty()) {
            const Run* const first = by_page.First([](const Run&) { return false; });
            const Run* const last = by_page.Last([](const Run&) { return true; });
            around = {FirstPage(*first) << PageBits, EndPage(*last) << PageBits};
        }
    }

    void Enter(const Run& run) {
        by_offset.Insert(run);
        by_page.Insert(run);
        ++count;
    }
    void Leave(const Run& run) {
        by_offset.Erase(run);
        by_page.Erase(run);
        --count;
    }

    /// The offsets [begin, end) become `mapped`. The result is what Make gives for the whole: runs are cut where
    /// another one on the same pages starts or ends, and nowhere else. That can change only at the ends of the runs
    /// that go or come, so only there the others are looked at. (`begin` and `end` are where pages of the mapping meet,
    /// or an end of the image.) False, and the list is of no use any more: it takes more than `edits` runs that go or
    /// come.
    [[nodiscard]] bool Replace(u64 begin, u64 end, std::span<const Run> mapped, size_t& edits) {
        std::vector<Run> gone;
        by_offset.From([begin](const Run& run) { return run.offset + run.size <= begin; }, [&](const Run& run) {
            if (run.offset >= end || gone.size() > edits) {
                return false;
            }
            gone.push_back(run);
            return true;
        });
        if (gone.size() > edits) {
            return false;
        }
        std::vector<Run> come;
        for (const Run& run : gone) {
            AppendPart(come, run, 0, begin);
        }
        AppendMapped(mapped, begin, end, come);
        for (const Run& run : gone) {
            AppendPart(come, run, end, ~u64{0});
        }
        if (!Take(edits, gone.size() + come.size())) {
            return false;
        }
        Cuts ends;
        for (const std::vector<Run>* const list : {&gone, &come}) {
            for (const Run& run : *list) {
                ends.push_back(FirstPage(run));
                ends.push_back(EndPage(run));
            }
        }
        SortCuts(ends);
        for (const Run& run : gone) {
            Leave(run);
        }
        if (!std::ranges::all_of(ends, [&](u64 page) { return Cut(page, edits); })) {
            return false;
        }
        std::vector<Run> pieces;
        for (const Run& run : come) {
            Cuts cuts(std::ranges::lower_bound(ends, FirstPage(run)),
                                  std::ranges::upper_bound(ends, EndPage(run)));
            for (const Run* other = Place(FirstPage(run)); other != nullptr && FirstPage(*other) < EndPage(run);
                 other = Place(EndPage(*other))) {
                cuts.push_back(FirstPage(*other));
                cuts.push_back(EndPage(*other));
            }
            SortCuts(cuts);
            AddCut(pieces, run, cuts);
        }
        if (!Take(edits, pieces.size() - come.size())) {
            return false;
        }
        for (const Run& run : pieces) {
            Enter(run);
        }
        return std::ranges::all_of(ends, [&](u64 page) { return Join(page, edits); });
    }

    [[nodiscard]] static bool Take(size_t& edits, size_t wanted) noexcept {
        if (wanted > edits) {
            return false;
        }
        edits -= wanted;
        return true;
    }

    /// Cuts the runs that have the page and the one before it. (False: as for Replace)
    [[nodiscard]] bool Cut(u64 page, size_t& edits) {
        const Run* const first = Place(page);
        if (first == nullptr || FirstPage(*first) >= page) {
            return true;
        }
        std::vector<Run> runs;
        ForPlaces(FirstPage(*first), [&](const Run& run) {
            runs.push_back(run);
            return 3 * runs.size() <= edits;
        });
        if (!Take(edits, 3 * runs.size())) {
            return false;
        }
        for (const Run& run : runs) {
            const u64 size = (page << PageBits) - run.device;
            Leave(run);
            Enter({run.offset, run.device, size});
            Enter({run.offset + size, run.device + size, run.size - size});
        }
        return true;
    }

    /// Takes the cut before the page away if no run there really starts or ends at it. (False: as for Replace)
    [[nodiscard]] bool Join(u64 page, size_t& edits) {
        const Run* const before = by_page.Last([page](const Run& run) { return FirstPage(run) < page; });
        if (before == nullptr || EndPage(*before) != page) {
            return true;
        }
        std::vector<std::pair<Run, Run>> pairs;
        bool ends = false;
        ForPlaces(FirstPage(*before), [&](const Run& run) {
            const u64 offset = run.offset + run.size;
            const Run* const next = by_offset.First([offset](const Run& x) { return x.offset < offset; });
            ends = next == nullptr || next->offset != offset || next->device != run.device + run.size;
            if (!ends) {
                pairs.emplace_back(run, *next);
            }
            return !ends && 3 * pairs.size() <= edits;
        });
        if (ends) {
            return true;
        }
        if (3 * pairs.size() > edits) {
            return false;
        }
        size_t starts = 0;
        ForPlaces(page, [&](const Run&) { return ++starts <= pairs.size(); });
        if (starts != pairs.size()) {
            return true;
        }
        edits -= 3 * pairs.size();
        for (const auto& [left, right] : pairs) {
            Leave(left);
            Leave(right);
            Enter({left.offset, left.device, left.size + right.size});
        }
        return true;
    }

    Tree<Offset> by_offset;
    Tree<PageAndOffset> by_page;
    std::pair<DAddr, DAddr> around{};
    size_t count = 0; ///< Runs
};

} // namespace VideoCommon
