// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nx2_held_why.h"

/// Diagnosis only, decides nothing: the "done" that ends a wait of the game (a slot event, nx2:syncpt 201): what it owed itself, what the fence before it
/// owed, and where the time went on its way. Line nx2lastdone.
namespace VideoCommon::LastDone {

[[nodiscard]] inline u64 Now() noexcept {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

/// One done of a syncpoint. The recorder fills it before its fence is queued, whoever tells it reads it.
struct Done {
    u64 reached{};         ///< The recorder came to it
    u64 tick{};            ///< The newest work its place in the line waits for (its own, or of a real fence before it); 0: none
    u32 own{}, earlier{};  ///< HeldWhy reasons: its own / of the newest fence that owes, if that one is not released (`behind`)
    bool held{};           ///< NextDone said so; else it is told as the recorder reaches it
    bool queued{};         ///< ... and it got a fence. Else it was told at once over saves whose pages are shut
    bool behind{}, marked{}, stub{}; ///< ... marked: a save owed to a page somebody marked
    u64 landed{};          ///< Its turn came: all before it is in memory, its own saves and reports too
    std::atomic<u32> satisfied{};
};
inline thread_local Done* t_telling = nullptr; ///< The done being told on this thread
inline thread_local u64 t_taken = 0;           ///< Fencing thread: the wait for the chip of this batch was over

[[nodiscard]] inline std::function<void()> Wrapped(std::shared_ptr<Done> done, std::function<void()>&& func) {
    return [done = std::move(done), told = std::move(func)] {
        done->landed = Now();
        Done* const before = std::exchange(t_telling, done.get());
        told();
        t_telling = before;
    };
}

/// When a tick went to the queue / was seen done, by tick.
class Stamps {
public:
    void Stamp(u64 tick) noexcept {
        At& at = ring[tick % ring.size()];
        at.tick.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        at.ns.store(Now(), std::memory_order_relaxed);
        at.tick.store(tick, std::memory_order_release);
    }
    [[nodiscard]] u64 Of(u64 tick) const noexcept { // 0: not there
        const At& at = ring[tick % ring.size()];
        if (at.tick.load(std::memory_order_acquire) != tick) return 0;
        const u64 ns = at.ns.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        return at.tick.load(std::memory_order_relaxed) == tick ? ns : 0;
    }
    static constexpr u64 Size = 1024;

private:
    struct At {
        std::atomic<u64> tick{}, ns{};
    };
    std::array<At, Size> ring{};
};
inline Stamps submitted, completed;

enum Stage : u32 { ToReached, ToSubmit, ToChip, ToTaken, ToLanded, ToEvent, Stages };
inline constexpr std::array<const char*, Stages> stage_names{"recorder_reaches_it", "submitted", "chip_done", "fence_thread_has_it", "landed", "event"};

struct Row {
    u32 slot{}, syncpoint{};
    u64 asked{}, already{}, other{}, again{}; ///< Requests; the value was there already; not by a done of a fence; by a done that had ended another request
    u64 at_once{}, over_saves{}, held{}, stubs{};
    u64 only_own{}, only_before{}, both{}, neither{}, marked{};
    std::array<u64, HeldWhy::Count> own{}, own_alone{}, before{}, before_alone{}, own_us{}, before_us{};
    u64 waited{}, longest{};                    ///< ns from the request to the event
    std::array<u64, Stages> part{}, whole{};    ///< ns: of that wait / of the done's way, whether somebody waited or not
    u64 no_submit{}, no_chip{};
};
inline std::mutex mutex; ///< Taken where a request ends, a few times a picture
inline std::array<Row, 8> rows; ///< By slot and syncpoint; the last one takes the rest
inline u32 used{};
inline std::atomic<u64> cancelled{};

[[nodiscard]] inline Row& RowOf(u32 slot, u32 syncpoint) {
    for (u32 i = 0; i < used; ++i) {
        if (rows[i].slot == slot && rows[i].syncpoint == syncpoint) return rows[i];
    }
    if (used + 1 < rows.size()) {
        rows[used].slot = slot, rows[used].syncpoint = syncpoint;
        return rows[used++];
    }
    rows.back().slot = rows.back().syncpoint = ~0U;
    return rows.back();
}

/// Where a wait that began at `asked` and ended at `end` passed, by the times of the done.
inline void Split(Row& row, u64 asked, u64 end, std::array<u64, Stages> at) {
    // (a tick is often submitted before the recorder comes to the done that waits for it)
    u64 before = 0;
    for (u32 i = 0; i < Stages; ++i) {
        at[i] = (std::min)((std::max)(at[i], before), end);
        const u64 from = (std::max)(before, asked), to = (std::max)(at[i], asked);
        row.part[i] += to - (std::min)(from, to);
        if (i != ToReached) row.whole[i] += at[i] - before;
        before = at[i];
    }
}

/// Right after the event was signalled, on the thread that completed the value. `waits`: the value was not there when the game asked.
inline void Signalled(u32 slot, u32 syncpoint, u64 asked, bool waits) {
    const u64 end = Now();
    Done* const done = t_telling;
    std::scoped_lock lock{mutex};
    Row& row = RowOf(slot, syncpoint);
    ++row.asked;
    if (!waits) return void(++row.already);
    if (!done) return void(++row.other);
    if (done->satisfied.fetch_add(1) != 0) return void(++row.again);
    const u64 waited = end - (std::min)(asked, end);
    row.waited += waited;
    row.longest = (std::max)(row.longest, waited);
    std::array<u64, Stages> at{done->reached, done->reached, done->reached, done->reached, done->landed, end};
    if (!done->held) {
        ++row.at_once;
    } else if (!done->queued) {
        ++row.over_saves;
    } else {
        ++row.held;
        row.stubs += done->stub;
        if (done->tick != 0) {
            at[ToSubmit] = submitted.Of(done->tick);
            at[ToChip] = completed.Of(done->tick);
            row.no_submit += at[ToSubmit] == 0;
            row.no_chip += at[ToChip] == 0; // (the fencing thread can be there before the pump: then its own time)
        }
        at[ToTaken] = t_taken;
        if (at[ToChip] == 0 || at[ToChip] > t_taken) at[ToChip] = t_taken;
        const bool before = done->behind;
        ++(done->own != 0 ? (before ? row.both : row.only_own) : before ? row.only_before : row.neither);
        row.marked += done->marked;
        for (u32 i = 0; i < HeldWhy::Count; ++i) {
            const u32 bit = u32{1} << i;
            if ((done->own & bit) != 0) ++row.own[i], row.own_alone[i] += done->own == bit, row.own_us[i] += waited / 1000;
            if (before && (done->earlier & bit) != 0) ++row.before[i], row.before_alone[i] += done->earlier == bit, row.before_us[i] += waited / 1000;
        }
    }
    Split(row, asked, end, at);
}

inline void Print(u64 picture) {
    std::array<Row, 8> now;
    u32 count;
    {
        std::scoped_lock lock{mutex};
        now = std::exchange(rows, {});
        count = std::exchange(used, 0U);
        if (now.back().asked != 0) count = static_cast<u32>(now.size());
    }
    // The one the game waited for longest in full, the others by their sums
    std::ranges::sort(now.begin(), now.begin() + count, [](const Row& a, const Row& b) { return a.waited > b.waited; });
    std::string others;
    for (u32 i = 1; i < count; ++i) {
        others += fmt::format(" {:#x}/{}:asked={},already={},other={},waited_us={}", now[i].slot, now[i].syncpoint, now[i].asked, now[i].already, now[i].other, now[i].waited / 1000);
    }
    const Row& row = now[0];
    std::string own, before, part, whole;
    for (u32 i = 0; i < HeldWhy::Count; ++i) {
        own += fmt::format(" {}={}({})/{}", HeldWhy::names[i], row.own[i], row.own_alone[i], row.own_us[i]);
        before += fmt::format(" {}={}({})/{}", HeldWhy::names[i], row.before[i], row.before_alone[i], row.before_us[i]);
    }
    for (u32 i = 0; i < Stages; ++i) {
        part += fmt::format(" {}={}", stage_names[i], row.part[i] / 1000);
        whole += i == ToReached ? "" : fmt::format(" {}={}", stage_names[i], row.whole[i] / 1000);
    }
    LOG_INFO(HW_GPU,
             "nx2lastdone 300 pictures to {}: slot={:#x} syncpoint={} requests={} (value there already={} not by a fence's done={} by a done that ended another one={} "
             "cancelled in all slots={}) told_at_once={} told_over_shut_saves={} held={} (without work of its own={}) | waited_us={} longest={} until:{} | its whole way from the "
             "recorder on, us:{} (no stamp: submit={} chip={}) | held for: own alone={} before it alone={} both={} neither={} marked_save={} | own, n(alone)/waited_us:{} | fence before "
             "it:{} | other slots:{}",
             picture, row.slot, row.syncpoint, row.asked, row.already, row.other, row.again, cancelled.exchange(0), row.at_once, row.over_saves, row.held, row.stubs, row.waited / 1000,
             row.longest / 1000, part, whole, row.no_submit, row.no_chip, row.only_own, row.only_before, row.both, row.neither, row.marked, own, before, others);
}

} // namespace VideoCommon::LastDone

#endif
