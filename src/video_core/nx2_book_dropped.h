// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>

#include "common/common_types.h"

/// Indirect draws whose words the front reads itself (their record answered clean) and that draw nothing, because their instance or
/// index count is 0: were these words the newest? Asked BEFORE they are read, and not of who said clean (DirectMemory::WritesQuiet):
/// the book must name memory as a holder, and no write of the chip into memory may be under way in the list kept here, which has every
/// call of DirectMemory::NoteGpuWrite. Only looks: no wait, no lock of a cache. Line "coh_op dropped".
namespace VideoCommon::BookDropped {

class Check {
public:
    static constexpr size_t Room = 4096;
    static constexpr u64 PlantEvery = 65536;
    /// The tick of a planted write: the chip never gets there.
    static constexpr u64 Never = ~u64{0} - 1;

    struct Found {
        bool pending{};
        u64 begin{}, end{}, tick{}, program{};
    };

    /// A write of the chip into memory, noted with the tick it is recorded in. Any thread.
    void Wrote(u64 begin, u64 end, u64 tick, u64 program) noexcept {
        const u64 at = head.fetch_add(1, std::memory_order_acq_rel);
        Slot& slot = slots[at % Room];
        slot.serial.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        slot.begin.store(begin, std::memory_order_relaxed);
        slot.end.store(end, std::memory_order_relaxed);
        slot.tick.store(tick, std::memory_order_relaxed);
        slot.program.store(program, std::memory_order_relaxed);
        slot.serial.store(at + 1, std::memory_order_release);
    }

    /// Whether a noted write over [begin, end) is not done yet. `under_way(tick)`: the scheduler's own answer. One thread (the front),
    /// which takes the new writes into a plain list of its own and lets go what is done at the old end.
    template <class F>
    [[nodiscard]] Found Look(u64 begin, u64 end, F&& under_way) noexcept {
        Take(under_way);
        while (first < count && (own_begin[first] >= own_end[first] || !under_way(own_tick[first]))) ++first;
        u64 over = 0;
        for (size_t i = first; i < count; ++i) over |= u64{own_begin[i] < end} & u64{begin < own_end[i]};
        if (over == 0) return {};
        for (size_t i = first; i < count; ++i) {
            if (own_begin[i] < end && begin < own_end[i] && under_way(own_tick[i])) {
                return {.pending = true, .begin = own_begin[i], .end = own_end[i], .tick = own_tick[i], .program = own_program[i]};
            }
        }
        return {};
    }

    /// Puts a write that never ends over the record, looks, and takes it away again.
    template <class F>
    void Plant(u64 begin, u64 end, F&& under_way) noexcept {
        Wrote(begin, end, Never, 0);
        planted.fetch_add(1, std::memory_order_relaxed);
        if (const Found found = Look(begin, end, under_way); found.pending) plants_found.fetch_add(1, std::memory_order_relaxed);
        for (size_t i = first; i < count; ++i) {
            if (own_tick[i] == Never) own_end[i] = own_begin[i];
        }
    }

    std::atomic<u64> clean{};       ///< Records that answered clean: the front reads them
    std::atomic<u64> dropped{};     ///< ... with an instance or index count of 0
    std::atomic<u64> asked{};       ///< ... for which both questions were asked
    std::atomic<u64> not_newest{};  ///< ... and one said no (0 expected)
    std::atomic<u64> by_book{};     ///< ... memory is no holder
    std::atomic<u64> by_chip{};     ///< ... a write is under way
    std::atomic<u64> drawn_not_newest{}; ///< The same of records that do draw (0 expected)
    std::atomic<u64> planted{}, plants_found{};
    std::atomic<u64> lost{};   ///< Writes that fell out of the list while they were perhaps under way
    std::atomic<u64> unread{}; ///< Slots that were being written
    std::atomic<u64> timed{}, timed_ns{};

    /// The scheduler, while there is one: whether the work noted at a tick is still under way.
    using UnderWay = bool (*)(void* scheduler, u64 tick);
    std::atomic<void*> scheduler{};
    std::atomic<UnderWay> under_way{};

private:
    struct Slot {
        std::atomic<u64> serial{}, begin{}, end{}, tick{}, program{};
    };
    template <class F>
    void Take(F&& under_way) noexcept {
        const u64 last = head.load(std::memory_order_acquire);
        if (taken == last) return;
        if (last - taken > Room) {
            // Ticks only grow: where the oldest one kept is done, the ones that fell out are too.
            if (under_way(slots[(last - Room) % Room].tick.load(std::memory_order_relaxed)))
                lost.fetch_add(last - Room - taken, std::memory_order_relaxed);
            taken = last - Room;
        }
        for (; taken < last; ++taken) {
            if (count == own_begin.size()) MakeRoom(under_way);
            const Slot& slot = slots[taken % Room];
            if (const u64 serial = slot.serial.load(std::memory_order_acquire); serial != taken + 1) {
                // A newer one is there, or comes: the list went round.
                if (serial > taken + 1 || head.load(std::memory_order_acquire) > taken + Room) return Take(under_way);
                unread.fetch_add(1, std::memory_order_relaxed);
                return; // still being written: it is not noted yet
            }
            own_begin[count] = slot.begin.load(std::memory_order_relaxed);
            own_end[count] = slot.end.load(std::memory_order_relaxed);
            own_tick[count] = slot.tick.load(std::memory_order_relaxed);
            own_program[count] = slot.program.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.serial.load(std::memory_order_relaxed) != taken + 1) return Take(under_way);
            ++count;
        }
    }
    /// The list's end is reached: what is open moves to its start; more than half of it open is too much to keep.
    template <class F>
    void MakeRoom(F&& under_way) noexcept {
        while (first < count && (own_begin[first] >= own_end[first] || !under_way(own_tick[first]))) ++first;
        if (count - first > Room) {
            lost.fetch_add(count - first - Room, std::memory_order_relaxed);
            first = count - Room;
        }
        for (auto* const list : {&own_begin, &own_end, &own_tick, &own_program}) std::copy(list->begin() + first, list->begin() + count, list->begin());
        count -= first;
        first = 0;
    }

    std::array<Slot, Room> slots{};
    alignas(64) std::atomic<u64> head{};
    // The front's own.
    alignas(64) u64 taken{};
    size_t first{}, count{};
    std::array<u64, 2 * Room> own_begin{}, own_end{}, own_tick{}, own_program{};
};

inline Check check;

} // namespace VideoCommon::BookDropped

#endif
