// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>

#include "common/common_types.h"

/// The watchdog for a graphics chip that stands still: work was handed over and nothing of it
/// finishes. macOS kills its WindowServer after 40 s of that, so the game has to stop first.
/// It reads KosmicKrisp's commit record (kk_record.h) and nothing else: idle, shader builds, a
/// missing picture and work not handed over yet do not count.
namespace VideoCommon::GpuWatch {

// All limits. Time counts in the watchdog's own steps, on a clock that stops in sleep: a stopped
// process or a starved Mac adds at most StepCapMs a look.
constexpr u64 LookMs = 100;
constexpr u64 StepCapMs = 200;
constexpr u64 SuspectMs = 2'000;    ///< A copy of the record is saved
/// The game is stopped for good (Common::HostFault). Four times the longest healthy gap seen (2.3 s
/// in 2,164 boots, all of one M5 Max); not longer than the app waits for a stop (10 s) and than the
/// record reaches back in a heavy game.
constexpr u64 StandstillMs = 10'000;
constexpr u32 MaxCopies = 4;        ///< Copies made on suspicion, a session

/// The driver's layout (kk_record.h); Start refuses another Layout.
constexpr u32 Layout = 1;
constexpr u32 NumRows = 65'536;
constexpr u32 MaxQueues = 8;
constexpr u32 MaxEvents = 512;
constexpr std::size_t HeadSize = 16'384;

enum class RowKind : u8 { Events = 1, Commit = 2, Sparse = 3 };

struct Row {
    u64 seq, begin_ns, handed_ns, done_ns, gpu_start_ns;
    u64 wait_value, signal_value, indirect_addr;
    std::array<u64, 4> pipe;
    u32 submit, picture;
    u16 wait_event, signal_event, renders, computes, draws, dispatches, indirects;
    u8 queue, kind, flags, error, waits, signals;
    u32 pad;
};
static_assert(sizeof(Row) == 128);

struct Queue {
    u64 entered, returned, enter_ns, return_ns;
};

struct Record {
    std::array<char, 8> magic;
    u32 layout, rows, row_size, head_size, pid, queues, events;
    std::atomic<u32> closed; ///< The verdict (Common::HostFault::Standstill reads this word)
    u64 start_unix_ns, start_ns, next, stepped;
    u32 verdict, verdict_place;
    u64 verdict_row, verdict_ns;
    std::array<Queue, MaxQueues> queue;
    std::array<u64, MaxEvents> handed;
    std::array<u64, MaxEvents> seen;
    std::array<u32, MaxEvents> asked;
};
static_assert(sizeof(Record) <= HeadSize);

template <typename T>
[[nodiscard]] inline T Read(const T& word) noexcept {
    return __atomic_load_n(&word, __ATOMIC_ACQUIRE);
}

enum class What : u32 {
    Nothing,
    Unfinished, ///< A commit was handed over and does not finish
    InDriver,   ///< A submit does not return from the driver
    Signal,     ///< A signal was handed over, is waited for and does not come
};

struct Finding {
    What what{};
    u32 place{}; ///< The queue, or the timeline (Signal)
    u64 row{};   ///< Row::seq of the oldest unfinished commit (Unfinished)
    u64 stood_ms{};
};

/// Finds the longest standstill of all queues and signals. Plain memory reads, no allocation.
class Judge {
public:
    /// `rows` follow the head of the record.
    Judge(const Record& record_, const Row* rows_) noexcept : record{record_}, rows{rows_} {}

    [[nodiscard]] Finding Look(u64 step_ms) noexcept {
        step_ms = (std::min)(step_ms, StepCapMs);
        Finding worst{};
        const u32 count = (std::min)(Read(record.queues), MaxQueues);
        for (u32 index = 0; index < count; ++index) {
            const Finding found = LookAt(index, step_ms);
            if (found.stood_ms > worst.stood_ms) {
                worst = found;
            }
        }
        const u32 events = (std::min)(Read(record.events), MaxEvents);
        for (u32 event = 1; event < events; ++event) {
            // A commit that stands keeps its signal back: then the commit is named.
            const u64 stood_ms = SignalStood(event, step_ms);
            if (stood_ms > worst.stood_ms + 5 * LookMs) {
                worst = {What::Signal, event, 0, stood_ms};
            }
        }
        return worst;
    }

private:
    struct Watch {
        u64 from{};    ///< Every row before it is done, or another queue's
        u64 pending{}; ///< 1 + the position met in the last look before it was filled in
        u64 oldest{};  ///< Row::seq that stood_ms is about, 0: none
        u64 stood_ms{};
        u64 entered{};
        u64 inside_ms{};
    };
    struct Signal {
        u64 seen{};
        u64 stood_ms{};
        u32 asked{};
    };

    [[nodiscard]] Finding LookAt(u32 index, u64 step_ms) noexcept {
        Watch& watch = watches[index];
        const u64 oldest = OldestOpen(index, watch);
        // The same row, or the time starts again.
        watch.stood_ms = oldest != 0 && oldest == watch.oldest ? watch.stood_ms + step_ms : 0;
        watch.oldest = oldest;

        const Queue& queue = record.queue[index];
        const u64 returned = Read(queue.returned);
        const u64 entered = Read(queue.entered);
        watch.inside_ms =
            entered != returned && entered == watch.entered ? watch.inside_ms + step_ms : 0;
        watch.entered = entered;

        if (watch.inside_ms > watch.stood_ms) {
            return {What::InDriver, index, 0, watch.inside_ms};
        }
        return {watch.stood_ms != 0 ? What::Unfinished : What::Nothing, index, oldest,
                watch.stood_ms};
    }

    /// Row::seq of the queue's oldest unfinished commit, 0: none.
    [[nodiscard]] u64 OldestOpen(u32 index, Watch& watch) noexcept {
        const u64 next = Read(record.next);
        u64 at = (std::max)(watch.from, next > NumRows ? next - NumRows : 0);
        u64 keep = next; // the next look starts here
        u64 open{};
        u64 pending{};
        for (; at < next; ++at) {
            const Row& row = rows[at % NumRows];
            const u64 seq = Read(row.seq);
            if (seq != at + 1) {
                // Stepped over, or its writer has not come to fill it in: one more look.
                if (seq < at + 1 && pending == 0) {
                    pending = at + 1;
                    if (pending != watch.pending) {
                        keep = (std::min)(keep, at);
                    }
                }
                continue;
            }
            if (row.queue != index) {
                continue;
            }
            if (Read(row.handed_ns) == 0) {
                keep = (std::min)(keep, at); // still in the driver (inside_ms)
            } else if (row.signal_event != 0 &&
                       Read(record.seen[row.signal_event % MaxEvents]) >= row.signal_value) {
                open = 0; // signals come after all earlier work of the queue: late feedback
            } else if (open == 0 && row.kind == static_cast<u8>(RowKind::Commit) &&
                       Read(row.done_ns) == 0) {
                open = seq;
            }
        }
        watch.pending = pending;
        watch.from = open != 0 ? (std::min)(keep, open - 1) : keep;
        return open;
    }

    /// A signal that a returned submit owes and somebody's waits run out of time for, whatever
    /// became of the commits before it.
    [[nodiscard]] u64 SignalStood(u32 event, u64 step_ms) noexcept {
        Signal& signal = signals[event];
        const u64 seen = Read(record.seen[event]);
        const u32 asked = Read(record.asked[event]);
        if (seen != signal.seen || Read(record.handed[event]) <= seen) {
            signal.stood_ms = 0;
        } else if (asked != signal.asked) {
            signal.stood_ms += step_ms;
        }
        signal.seen = seen;
        signal.asked = asked;
        return signal.stood_ms;
    }

    const Record& record;
    const Row* rows;
    std::array<Watch, MaxQueues> watches{};
    std::array<Signal, MaxEvents> signals{};
};

/// Starts the watchdog of this process, once, when the driver keeps a record. It runs until the
/// process ends: tearing the device down can stand still too.
void Start();

} // namespace VideoCommon::GpuWatch
