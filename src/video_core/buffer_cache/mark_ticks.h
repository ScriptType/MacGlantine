// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <iterator>
#include <map>

#include "common/common_types.h"

namespace VideoCommon {

/// For each byte the GPU may still be writing: the newest tick such a write was noted at. Pieces that never overlap, so
/// a question costs one search and the pieces it touches, however many writes are under way (a list with a limit that
/// became one range over all of them made nearly every page look busy). Ticks are compared only through the
/// scheduler's RecordedTick (IsFree), never raw.
class MarkTicks {
public:
    /// [begin, end) is written at `tick`, no older than any before. `finished` gives the test whether a tick's work has
    /// run for good; it is asked for only when the finished pieces are dropped: each time their number has doubled.
    template <typename Finished>
    void Note(DAddr begin, DAddr end, u64 tick, Finished&& finished) {
        if (begin >= end) {
            return;
        }
        auto it = pieces.lower_bound(begin);
        if (it != pieces.end() && it->first == begin && it->second.end == end) [[likely]] {
            it->second.tick = tick;
            return;
        }
        if (it != pieces.begin()) {
            if (const auto before = std::prev(it); before->second.end > begin) {
                const Piece older = before->second;
                before->second.end = begin;
                if (older.end > end) {
                    it = pieces.emplace_hint(it, end, older);
                }
            }
        }
        while (it != pieces.end() && it->second.end <= end) {
            it = pieces.erase(it);
        }
        if (it != pieces.end() && it->first < end) { // what sticks out keeps its own tick
            const Piece older = it->second;
            it = pieces.emplace_hint(pieces.erase(it), end, older);
        }
        pieces.emplace_hint(it, begin, Piece{end, tick});
        if (pieces.size() >= look_at) {
            std::erase_if(pieces, [run = finished()](const auto& piece) { return run(piece.second.tick); });
            look_at = (std::max<size_t>)(64, 2 * pieces.size());
        }
    }

    /// `func(begin, end, tick)` for the pieces that touch [begin, end), until it returns true: then true.
    template <typename Func>
    bool Any(DAddr begin, DAddr end, Func&& func) const {
        auto it = pieces.upper_bound(begin);
        if (it != pieces.begin() && std::prev(it)->second.end > begin) {
            --it;
        }
        for (; it != pieces.end() && it->first < end; ++it) {
            if (func(it->first, it->second.end, it->second.tick)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] size_t Size() const noexcept {
        return pieces.size();
    }

private:
    struct Piece {
        DAddr end;
        u64 tick;
    };
    std::map<DAddr, Piece> pieces; ///< By their first byte
    size_t look_at = 64;
};

} // namespace VideoCommon
