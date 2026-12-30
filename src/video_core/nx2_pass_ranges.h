// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// Bytes [begin, end) of device memory.
struct PassRange {
    u64 begin;
    u64 end;
};

/// The guest memory the draws of the open render pass wrote and have bound for reading.
///
/// Draws of one pass are not ordered against each other. A draw whose geometry program writes
/// memory used to get a pass of its own from the driver (compute work ends the pass); folded into
/// the vertex stage (MESA_KK_GS_FOLD) it joins the open one, unless the bytes it writes meet
/// something there. Formal model: formal-v3/gs-extent.tla.
class PassRanges {
public:
    /// What a draw does. Writes are upper limits of the bytes written; reads may be too wide.
    struct Draw {
        std::span<const PassRange> writes;
        std::span<const PassRange> reads;
        /// Some of its writes have no known limit.
        bool writes_unknown{};
    };
    enum class Meets : u32 {
        Nothing,
        Written, ///< (w) it writes bytes an earlier draw writes
        Read,    ///< (r) it writes bytes an earlier draw has bound for reading
        Own,     ///< (o) it has bytes bound for reading that an earlier draw writes
        Unknown, ///< a write without a limit, its own or an earlier one, or a pass not seen whole
    };

    /// A pass began; its next draw is its first.
    void Begin() {
        for (size_t i = 0; i < count;) {
            Window& window = windows[order[i]];
            window.written.Clear();
            window.read.Clear();
            if (++window.idle > IDLE_PASSES) {
                Drop(i);
            } else {
                ++i;
            }
        }
        log.clear();
        any = false;
        everything = false;
    }

    /// Draws were or will be recorded into the pass that Add does not get.
    void MissedDraw() {
        any = true;
        everything = true;
    }

    /// Whether the pass must end before `draw`, whose geometry program writes memory.
    [[nodiscard]] Meets Check(const Draw& draw) {
        if (!any) {
            return Meets::Nothing;
        }
        if (everything || draw.writes_unknown) {
            return Meets::Unknown;
        }
        bool read = false;
        for (const PassRange& range : draw.writes) {
            if (range.begin >= range.end) {
                continue;
            }
            const Window& window = WindowOf(range);
            if (window.written.Meets(range)) {
                return Meets::Written;
            }
            read = read || window.read.Meets(range);
        }
        if (read) {
            return Meets::Read;
        }
        for (size_t i = 0; i < count; ++i) {
            const PassRange bounds = regions[i];
            if (!AnyIn(draw.reads, bounds)) [[likely]] {
                continue;
            }
            const Window& window = windows[order[i]];
            for (const PassRange& range : draw.reads) {
                const PassRange part = Clip(range, bounds);
                if (part.begin < part.end && window.written.Meets(part)) {
                    return Meets::Own;
                }
            }
        }
        return Meets::Nothing;
    }

    /// `draw` (any draw) is recorded into the pass.
    void Add(const Draw& draw) {
        any = true;
        everything |= draw.writes_unknown;
        if (everything) {
            return;
        }
        for (const PassRange& range : draw.writes) {
            if (range.begin < range.end) {
                WindowOf(range).written.Add(range);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            NoteReads(i, draw.reads);
        }
        log.insert(log.end(), draw.reads.begin(), draw.reads.end());
    }

private:
    /// The ranges of the pass inside one window: a list, and a bit per granule to skip the list.
    class Set {
    public:
        void Clear() {
            std::fill(bits.begin() + low, bits.begin() + high, 0);
            low = high = 0;
            list.clear();
            large.clear();
        }

        /// Clears, for a window of these bounds.
        void Place(const PassRange& window) {
            Clear();
            base = window.begin;
            shift = 6;
            while ((window.end - window.begin) >> (shift + 6) > MAX_WORDS) {
                ++shift;
            }
            bits.resize(((window.end - window.begin) >> (shift + 6)) + 1);
        }

        void Add(PassRange range) {
            if (((range.end - range.begin) >> shift) >= LARGE_BITS) {
                if (std::ranges::none_of(large, [&](const PassRange& other) {
                        return other.begin <= range.begin && range.end <= other.end;
                    })) {
                    large.push_back(range);
                }
                return;
            }
            list.push_back(range);
            const auto [first, last] = Bits(range);
            for (size_t word = first / 64; word <= last / 64; ++word) {
                bits[word] |= Mask(word, first, last);
            }
            low = low == high ? first / 64 : (std::min)(low, first / 64);
            high = (std::max)(high, last / 64 + 1);
        }

        void AppendTo(std::vector<PassRange>& out) const {
            out.insert(out.end(), list.begin(), list.end());
            out.insert(out.end(), large.begin(), large.end());
        }

        [[nodiscard]] bool Meets(const PassRange& range) const {
            const auto meets = [&](const PassRange& other) {
                return other.begin < range.end && range.begin < other.end;
            };
            if (!large.empty() && std::ranges::any_of(large, meets)) {
                return true;
            }
            if (list.empty()) {
                return false;
            }
            const auto [first, last] = Bits(range);
            for (size_t word = (std::max)(first / 64, low); word < (std::min)(last / 64 + 1, high);
                 ++word) {
                if ((bits[word] & Mask(word, first, last)) != 0) {
                    return std::ranges::any_of(list, meets);
                }
            }
            return false;
        }

    private:
        static constexpr u64 MAX_WORDS = 8192;
        static constexpr u64 LARGE_BITS = 1024;

        [[nodiscard]] std::pair<size_t, size_t> Bits(const PassRange& range) const {
            return {(range.begin - base) >> shift, (range.end - 1 - base) >> shift};
        }

        [[nodiscard]] static u64 Mask(size_t word, size_t first, size_t last) {
            u64 mask = ~u64{0};
            if (word == first / 64) {
                mask &= ~u64{0} << (first % 64);
            }
            if (word == last / 64) {
                mask &= ~u64{0} >> (63 - last % 64);
            }
            return mask;
        }

        std::vector<PassRange> list;
        std::vector<PassRange> large; ///< Too many granules for bits
        std::vector<u64> bits;
        size_t low{}, high{}; ///< Words that may be set
        u64 base{};
        u32 shift{6};
    };

    /// A region some draw writes in. Reads elsewhere can meet no write: they only go to `log`.
    struct Window {
        Set written;
        Set read; ///< Every read of the pass that meets the region
        u32 idle{};
    };

    static constexpr size_t WINDOWS = 8;
    static constexpr u64 STEP = 1ULL << 20;
    static constexpr u32 IDLE_PASSES = 1024;

    [[nodiscard]] static bool AnyIn(std::span<const PassRange> ranges, PassRange bounds) {
        bool hit = false;
        for (const PassRange& range : ranges) {
            hit |= (range.begin < bounds.end) & (bounds.begin < range.end);
        }
        return hit;
    }

    [[nodiscard]] static PassRange Clip(const PassRange& range, const PassRange& bounds) {
        return {(std::max)(range.begin, bounds.begin), (std::min)(range.end, bounds.end)};
    }

    void NoteReads(size_t i, std::span<const PassRange> reads) {
        const PassRange bounds = regions[i];
        if (!AnyIn(reads, bounds)) [[likely]] {
            return;
        }
        Window& window = windows[order[i]];
        for (const PassRange& range : reads) {
            const PassRange part = Clip(range, bounds);
            if (part.begin < part.end) {
                window.read.Add(part);
            }
        }
    }

    void Drop(size_t i) {
        --count;
        std::swap(order[i], order[count]);
        regions[i] = regions[count];
    }

    /// The window around a written range: the one there, grown to it, or a new one.
    Window& WindowOf(const PassRange& range) {
        for (size_t i = 0; i < count; ++i) {
            if (regions[i].begin <= range.begin && range.end <= regions[i].end) {
                windows[order[i]].idle = 0;
                return windows[order[i]];
            }
        }
        PassRange bounds{range.begin & ~(STEP - 1), (range.end + STEP - 1) & ~(STEP - 1)};
        size_t target = count;
        std::vector<PassRange> moved; // written so far in the windows that become this one
        const auto absorb = [&](size_t i) {
            bounds.begin = (std::min)(bounds.begin, regions[i].begin);
            bounds.end = (std::max)(bounds.end, regions[i].end);
            if (target == count) {
                target = i;
                windows[order[i]].written.AppendTo(moved);
                return;
            }
            // Two become one
            const Set& other = windows[order[i]].written;
            other.AppendTo(moved);
            Drop(i);
            if (target == count) {
                target = i;
            }
        };
        for (bool again = true; again;) {
            again = false;
            for (size_t i = 0; i < count; ++i) {
                if (i != target && regions[i].begin <= bounds.end &&
                    bounds.begin <= regions[i].end) {
                    absorb(i);
                    again = true;
                    break;
                }
            }
            if (!again && target == count && count == WINDOWS) {
                // None left: the nearest takes it
                const auto gap = [&](size_t i) {
                    return regions[i].begin >= bounds.end ? regions[i].begin - bounds.end
                                                          : bounds.begin - regions[i].end;
                };
                size_t nearest = 0;
                for (size_t i = 1; i < count; ++i) {
                    nearest = gap(i) < gap(nearest) ? i : nearest;
                }
                absorb(nearest);
                again = true;
            }
        }
        if (target == count) {
            ++count;
        }
        regions[target] = bounds;
        Window& window = windows[order[target]];
        window.idle = 0;
        window.written.Place(bounds);
        for (const PassRange& other : moved) {
            window.written.Add(other);
        }
        window.read.Place(bounds);
        NoteReads(target, log);
        return window;
    }

    std::array<Window, WINDOWS> windows;
    std::array<PassRange, WINDOWS> regions{}; ///< Of windows[order[i]], i < count
    std::array<u8, WINDOWS> order{0, 1, 2, 3, 4, 5, 6, 7};
    size_t count{};
    std::vector<PassRange> log; ///< Every read of the pass, for a window that grows
    bool any{};
    bool everything{};
};

} // namespace VideoCommon
