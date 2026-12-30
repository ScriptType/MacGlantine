// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>

#include "video_core/nx2_coh_book.h"

namespace VideoCommon::CohBook {

/// Whether no two outputs, and no two edges of one, lie over each other anywhere: exact, without a sort. Nothing: too many runs, sort them.
/// `by_pieces`: what encloses them did not say it, they were gone through side by side.
/// Each reach is taken as runs that rise in the backing: a picture lies in one, or in a few where its memory is in pieces. What encloses two runs says nearly
/// always that they are apart. Where it does not (a small picture between the rows or the levels of a big one) both are gone through once, side by side.
[[nodiscard]] inline std::optional<bool> Apart(std::span<const Output> outputs, bool* by_pieces = nullptr) noexcept {
    struct Run {
        const Part *first, *last; ///< Both in it
        Key key;
    };
    std::array<Run, 64> runs;
    size_t count = 0;
    for (const Output& o : outputs) {
        if (o.reach.empty()) continue;
        const Part *const first = o.reach.data(), *const last = first + o.reach.size() - 1;
        u64 falls = 0, edges = 0; // (nearly always neither: asked without a branch a row)
        for (const Part* p = first; p != last; ++p) falls |= p[0].hi > p[1].lo, edges |= p[1].edge ^ first->edge;
        if (!(falls | edges)) {
            if (count == runs.size()) return std::nullopt;
            runs[count++] = {first, last, o.view | first->edge};
            continue;
        }
        const Part* prior = nullptr;
        for (const Part& p : o.reach) {
            if (prior && prior->edge == p.edge && prior->hi <= p.lo) {
                runs[count - 1].last = &p;
            } else {
                if (count == runs.size()) return std::nullopt;
                runs[count++] = {&p, &p, o.view | p.edge};
            }
            prior = &p;
        }
    }
    bool pieces = false;
    for (size_t i = 1; i < count; ++i) {
        for (size_t j = 0; j < i; ++j) {
            const Run &a = runs[i], &b = runs[j];
            if (a.key == b.key || a.last->hi <= b.first->lo || b.last->hi <= a.first->lo) continue; // (one key twice is one place bound twice)
            pieces = true;
            const auto from = [](const Run& r, u64 at) { return std::partition_point(r.first, r.last + 1, [at](const Part& p) { return p.hi <= at; }); };
            const Part *x = from(a, b.first->lo), *y = from(b, a.first->lo);
            while (x <= a.last && y <= b.last) {
                if (x->hi <= y->lo) ++x;
                else if (y->hi <= x->lo) ++y;
                else return false;
            }
        }
    }
    if (by_pieces) *by_pieces = pieces;
    return true;
}

} // namespace VideoCommon::CohBook
