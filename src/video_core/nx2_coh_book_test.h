// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <array>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "video_core/nx2_coh_book.h"

namespace VideoCommon::CohBook {

/// For tests: a book, and the places of its entries, which in the program their owners keep. A reach is given as ranges by
/// address; an empty one is all of the entry.
struct Placed : Book {
    using Ranges = std::span<const Range>;
    explicit Placed(u64 pages = 0, u32 page_bits = 12) : Book{pages, page_bits} {}

    [[nodiscard]] Name Enter(Kind kind, Ranges place) {
        std::vector<Part> all = Sorted(place);
        const Name name = Book::Enter(kind, Size(all));
        std::scoped_lock lock{own};
        parts[name] = std::move(all);
        return name;
    }
    void MovePlace(Name v, Ranges lost, Ranges place) {
        const std::vector<Part> gone = Of(v, lost.empty() ? Ranges{&Nothing, 1} : lost);
        std::vector<Part> all = Sorted(place);
        Book::MovePlace(v, gone, Size(all));
        std::scoped_lock lock{own};
        parts[v] = std::move(all);
    }
    u64 Take(Name v, Ranges reach, std::vector<Move>& plan) { return Book::Take(v, Of(v, reach), plan); }
    void Covered(Name v, Ranges reach) { Book::Covered(v, Of(v, reach)); }
    void Written(Name v, Ranges reach) { Book::Written(v, Of(v, reach)); }
    void WrittenBoth(Name v, Name w, bool merged, bool w_covers = false) {
        const auto a = Of(v, {}), b = Of(w, {});
        const std::array outputs{Output{v, a, false}, Output{w, b, w_covers}};
        Book::Accepted(outputs, merged);
    }
    [[nodiscard]] Name Save(Name v, Ranges reach, bool beside = false) {
        std::vector<Range> where;
        const Name save = Book::Save(v, Of(v, reach), where, beside);
        std::scoped_lock lock{own};
        if (save) saves[save] = std::move(where);
        return save;
    }
    void EndSave(Name save) {
        std::vector<Range> where;
        {
            std::scoped_lock lock{own};
            const auto it = saves.find(save);
            if (it == saves.end()) return;
            where = std::move(it->second);
            saves.erase(it);
        }
        Book::EndSave(save, where);
    }
    void SoleIn(Name v, Ranges reach, std::vector<Range>& out) const { Book::SoleIn(v, Of(v, reach), out); }
    void Leave(Name v) {
        Book::Leave(v, Of(v, {}));
        std::scoped_lock lock{own};
        parts.erase(v);
    }
    void Copied(Name from, Name to, u64 lo, u64 hi) {
        if (to == Memory) return Book::Copied(from, to, {lo, hi, 0});
        const Range range{lo, hi};
        for (const Part& p : Of(to, {&range, 1})) Book::Copied(from, to, p); // (a source that shows the place once)
    }
    u64 Lacking(Name v, Ranges reach, std::vector<Range>& out, size_t max) const { return Book::Lacking(v, Of(v, reach), out, max); }
    void Overwritten(Name v, Ranges reach) { Book::Overwritten(v, Of(v, reach)); }
    void Joined(Name v, u64 lo, u64 hi) {
        const Range range{lo, hi};
        for (const Part& p : Of(v, {&range, 1})) Book::Joined(v, p);
    }

    [[nodiscard]] std::vector<Part> Of(Name v, Ranges reach) const {
        std::scoped_lock lock{own};
        if (const auto save = saves.find(v); save != saves.end()) return Sorted(save->second);
        const auto it = parts.find(v);
        if (it == parts.end() || reach.empty()) return it == parts.end() ? std::vector<Part>{} : it->second;
        std::vector<Part> out;
        for (const Range& r : reach) {
            for (const Part& p : it->second) {
                const u64 lo = (std::max)(p.lo, r.lo), hi = (std::min)(p.hi, r.hi);
                if (lo < hi) out.push_back({lo, hi, p.edge});
            }
        }
        return out;
    }

private:
    static constexpr Range Nothing{};
    static std::vector<Part> Sorted(Ranges place) {
        std::vector<Part> all;
        for (const Range& r : place) {
            if (r.lo < r.hi) all.push_back({r.lo, r.hi});
        }
        std::ranges::sort(all, [](const Part& a, const Part& b) { return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi; });
        GiveEdges(all);
        return all;
    }
    static u64 Size(const std::vector<Part>& all) {
        u64 size = 0;
        for (const Part& p : all) size += p.hi - p.lo;
        return size;
    }
    mutable std::mutex own;
    std::unordered_map<Name, std::vector<Part>> parts;
    std::unordered_map<Name, std::vector<Range>> saves;
};

} // namespace VideoCommon::CohBook

#endif
