// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#ifdef NX2_COH_DIAG
#include <execinfo.h>
#include <unordered_set>
#endif
#include <cstdlib>
#include <functional>
#include <mutex>
#include <unordered_map>

#include "common/common_types.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_page_gate.h"

/// EDEN_NX2_EARLY_DONE (default on, 0 = off): a "done" of the GPU is told while window writes before it are still under way, if every page they
/// go to is closed to the reads and stores of all cores (lease mode 2): who looks, faults and waits. The page protection
/// does not stop our own code. So it says here that it reads or stores:
/// - AskRound, a reader. It marks the page for good and waits once for the window writes a "done" told early has left open. A
///   window write to a marked page counts as not closed, and its "done" is held as without the switch.
/// - StoreScope, a store through a raw pointer. No "done" is told early while one is open, and it waits for the GPU work on
///   the page that a "done" told early left open: its fence would have covered the reads before it as well.
/// Order: formal-v3/f10-book-round, f10-book-wait. Marked, then the bump of the lease memos, then open_tick, then told_tick; the sign for
/// the quick way (Settled) only after the wait, else a second reader goes in while the first one still waits.
namespace Common::EarlyDone {

inline const bool on = [] {
    const char* const value = std::getenv("EDEN_NX2_EARLY_DONE");
    return value == nullptr || value[0] != '0';
}();

/// Who marked a page (diagnosis).
enum class Who : u8 { Block, Span, Scalar, Word, Kernel, Message, Sync, Device, Code, Outside, Present, Shared, Count };

/// What this thread is, for this switch. (Its reader mode says less: the recorder's is taken away around some waits.)
struct Thread {
    /// Reads and records the GPU's commands: their order holds for it, and nobody else can submit what it would wait for.
    /// For the whole life of the thread.
    bool commands{};
    bool lands{};    ///< The fencing thread: ordered by its own landings, must never wait for the GPU here. For its whole life.
    u32 emulates{};  ///< A core runs stores for the guest (EmulationScope): its loads see the page's protection themselves

    /// Goes round the page protection and has no order of its own: it asks.
    [[nodiscard]] bool Asks() const noexcept {
        return !commands && !lands && Nx2Direct::t_reader_mode == Nx2Direct::ReaderMode::None;
    }
};
inline thread_local Thread t_self;

/// Presents left out because the picture's memory was no longer the memory marked for it (raw_present_moved).
inline std::atomic<u64> g_raw_present_moved{0};

#ifdef NX2_COH_DIAG
/// Whether this thread holds a lock of the caches (the rasterizer). Nobody who waits here may: the recorder can need it to submit.
inline std::function<bool()> g_holds_cache_lock;
#endif

#ifdef NX2_COH_DIAG
/// Counts of a "done" told before a save has landed (line nx2earlysave).
struct SaveCounts {
    std::atomic<u64> told{}, pages{}, unseen{}, list_full{}, told_over_buffers{}, told_over_earlier{}, held_report{};
    std::atomic<u64> told_over_reports{}, opened_past{}, report_pages{}, report_pageless{}, report_not_closable{}, report_over_work{}; ///< "Dones" told over reports, pages opened to reads although later reports are due, pages of reports closed at fences / fences waited for: a report without a page of its own, on a page that cannot be closed, over work of the chip
    std::atomic<u64> report_reads{}, report_read_us{}, report_read_most{};                       ///< Cores that waited at the page of a due report
    std::atomic<u64> opened_beside{}, runs_gone_on{};                                            ///< Pages opened beside the one a core read / cores that came to the end of such a run
    std::atomic<u64> beside_reads{}, beside_read_us{};                                           ///< Of these, no save and no report was due on the bytes they read
    std::atomic<u64> early_reads{}, early_read_us{}, early_read_most{};                          ///< Reads there before the "done" (EDEN_NX2_BOOK_SAVE_READS), until the report was in ///< "Dones" told over saves, the pages asked for them / fences the game does not see, with saves / their list was full / told over a buffer's save, over one of an earlier fence / held: a held word on such a page
    std::atomic<u64> held_kind{}, held_word{}, held_marked{}, held_state{}; ///< Fences whose saves cannot be asked page by page: no rows, no debt or a word there / of these the word / "dones" held: marked / not to be closed everywhere, or refused by TellEarly
    std::atomic<u64> reads{}, us{}, longest{}, again{};                       ///< Cores that came to a shut page; more than one save was due there
    std::atomic<u64> marks_waited{}, marks_blind{};                           ///< Our own readers: waited / may not wait
    std::atomic<u64> landed_short{};                                          ///< Saves that ended with bytes they never brought
};
inline SaveCounts g_saves;
/// The read that a core faulted with: place in the backing, bytes (0: not known).
struct ReadAt {
    u64 place{};
    u32 bytes{};
    u64 pc{};
};
inline thread_local ReadAt t_read;
#endif

/// Set by the renderer (DirectMemory::WindowPromised). Whether a window write is under way on the page that a "done" was announced over, or can have
/// been: it stays closed to reads. Every opening asks here first (DeviceMemoryManager::EndShutLocked).
inline bool (*g_window_promised)(u64 page) = nullptr;
[[nodiscard]] inline bool WindowPromised(u64 page) {
    return g_window_promised != nullptr && g_window_promised(page);
}

/// Set by the renderer. After the pages were marked: a save still owed to backing pages [first, last] keeps every later "done" held until
/// it has landed, and a caller that may wait waits for that. False if something is still owed.
inline bool (*g_mark_saves)(u64 first, u64 last, bool may_wait) = nullptr;

/// Stores through a raw pointer that are running.
inline std::atomic<u32> g_stores{0};

/// Set by the renderer. Backing pages [first, last] are marked: voids what the recorder remembers of them, keeps their GPU work
/// that is not told yet held, then waits for what a "done" told early has left open there. False when it did not wait to the end.
inline bool (*g_mark)(u64 first, u64 last, bool may_wait, Who who) = nullptr;
/// A tick that covers the GPU work on the pages of backing [offset, offset + size) which a "done" told early left open, or 0.
/// `sure`: it was told for certain. Else later work has the same number, or older work can hide behind a newer stamp.
inline u64 (*g_store_tick)(u64 offset, u64 size, bool& sure) = nullptr;
inline bool (*g_wait_tick)(u64 tick) = nullptr; ///< As g_store_tick answers: a tick of the GPU itself

/// The backing offset of `host`, or ~0.
[[nodiscard]] inline u64 Offset(const void* host) noexcept {
    const u64 at = reinterpret_cast<u64>(host) - reinterpret_cast<u64>(PageGate::g_backing);
    return PageGate::g_backing != nullptr && at < PageGate::g_pages << 12 ? at : ~u64{0};
}

#ifdef NX2_COH_DIAG
/// Who marked a page first, and how often the GPU writes it.
struct Marks {
    struct Page {
        Who who{};
        u64 last{};     ///< The picture the GPU wrote it in last
        u32 pictures{}; ///< ... and in how many
        u64 read_last{};
        u32 read_pictures{}; ///< The same of its reads
        std::array<void*, 14> from{}; ///< Who marked it first: the calls
    };
    std::mutex mutex;
    std::unordered_map<u64, Page> pages;
    std::unordered_set<u64> given_away; ///< Marked once, given away by the kernel since, and not marked again
    std::atomic<u64> pages_given{}, not_settled{}, free_again{}; ///< Such pages / rounds that did not settle for that reason / ranges of the chip on such pages: held without it
    std::array<u64, static_cast<size_t>(Who::Count)> count{};
};
inline Marks g_marks;
#endif

/// The marks of a page belong to the use the kernel made of it. They go when the kernel gives the page away (GivenAway): after the last mapping and
/// reference, before it can be had anew. This count goes up with each giving away. Under g_marks_guard, a leaf, as setting and taking the marks.
inline std::mutex g_marks_guard;
inline std::atomic<u64> g_given_away{0};

[[gnu::noinline]] inline void MarkRound(u64 first, u64 last, bool may_wait, Who who) {
    u64 given;
    {
        std::scoped_lock lock{g_marks_guard};
        given = g_given_away.load(std::memory_order_relaxed);
        for (u64 page = first; page <= last; ++page) {
            PageGate::Change(page, [](u64 old) { return old | PageGate::Word::Marked; });
        }
    }
#ifdef NX2_COH_DIAG
    {
        std::scoped_lock lock{g_marks.mutex};
        for (u64 page = first; page <= last; ++page) {
            g_marks.given_away.erase(page);
            if (const auto [it, fresh] = g_marks.pages.try_emplace(page, Marks::Page{.who = who}); fresh) {
                ++g_marks.count[static_cast<size_t>(who)];
                (void)::backtrace(it->second.from.data(), static_cast<int>(it->second.from.size()));
            }
        }
    }
#endif
    const auto mark = g_mark;
    bool over = mark == nullptr || mark(first, last, may_wait, who);
    // (also if window writes are still under way: the saves keep the next "done" held for themselves)
    if (const auto saves = g_mark_saves; saves != nullptr) {
        over &= saves(first, last, may_wait);
    }
    if (!over) {
        return;
    }
    // What was waited for is the GPU's work of the use the page had then. If the kernel gave one away meanwhile, it can be this one: the next reader
    // asks again.
    std::scoped_lock lock{g_marks_guard};
    if (g_given_away.load(std::memory_order_relaxed) != given) {
#ifdef NX2_COH_DIAG
        ++g_marks.not_settled;
#endif
        return;
    }
    for (u64 page = first; page <= last; ++page) {
        PageGate::Change(page, [](u64 old) { return old | PageGate::Word::Settled; });
    }
}

/// The kernel gives backing [offset, offset + size) away. Nobody has a right to it any more, so nobody reads it round the closing: both marks go, in one
/// step. A "done" that is held for them stays held. The caller puts the pages back into the heap after this.
inline void GivenAway(u64 offset, u64 size) {
    if (!on || size == 0 || offset >> 12 >= PageGate::g_pages) {
        return;
    }
    const u64 first = offset >> 12;
    const u64 last = (std::min)((offset + size - 1) >> 12, PageGate::g_pages - 1);
    constexpr u64 Marks_ = PageGate::Word::Marked | PageGate::Word::Settled;
    std::scoped_lock lock{g_marks_guard};
    g_given_away.fetch_add(1, std::memory_order_seq_cst);
    for (u64 page = first; page <= last; ++page) {
        if ((PageGate::Load(page).raw & Marks_) == 0) {
            continue;
        }
        PageGate::Change(page, [](u64 old) { return old & ~Marks_; });
#ifdef NX2_COH_DIAG
        ++g_marks.pages_given;
        std::scoped_lock marks{g_marks.mutex};
        g_marks.pages.erase(page);
        g_marks.given_away.insert(page);
#endif
    }
}

/// Before a read of guest memory [host, host + size) by our own code, also if the pointer is kept. `may_wait()`: this thread
/// holds no lock that the recorder or the fencing thread needs.
template <typename MayWait>
void AskRound(const void* host, u64 size, Who who, MayWait&& may_wait) {
    if (!on || size == 0 || t_self.emulates != 0 || !t_self.Asks()) {
        return;
    }
    const u64 offset = Offset(host);
    if (offset == ~u64{0}) {
        return;
    }
    const u64 first = offset >> 12;
    const u64 last = (std::min)((offset + size - 1) >> 12, PageGate::g_pages - 1);
    for (u64 page = first; page <= last; ++page) {
        if ((PageGate::Load(page).raw & PageGate::Word::Settled) == 0) [[unlikely]] {
            MarkRound(first, last, may_wait(), who);
            return;
        }
    }
}

/// Pages that never count as closed, whoever maps them (also the recorder: nx2:gpu's own backing). No GPU work is on them yet.
inline void MarkForGood(const void* host, u64 size, Who who) {
    const u64 offset = Offset(host);
    if (!on || offset == ~u64{0} || size == 0) {
        return;
    }
    const u64 first = offset >> 12;
    const u64 last = (std::min)((offset + size - 1) >> 12, PageGate::g_pages - 1);
    for (u64 page = first; page <= last; ++page) {
        if ((PageGate::Load(page).raw & PageGate::Word::Settled) == 0) {
            MarkRound(first, last, false, who);
            return;
        }
    }
}

/// The bytes a kernel copy really touches, under the page table lock: nobody waits there. Marked already, for the caller asked by
/// the guest address before the lock (Memory::AskBeforeLock); else the mapping has changed since (`g_chunks_unmarked`).
inline std::atomic<u64> g_chunks_unmarked{0};
/// Stores under a lock over GPU work a "done" told early left open. 0 expected: the caller waits before the lock, and work on a
/// marked page keeps every later "done" held.
inline std::atomic<u64> g_stores_blind{0};
inline std::atomic<u64> g_stores_maybe{0}; ///< ... or perhaps only over work not told yet
inline void MarkChunk(const void* host, u64 size) {
    if (!on || size == 0) {
        return;
    }
    if (const u64 offset = Offset(host); offset != ~u64{0}) {
        for (u64 page = offset >> 12; page <= (std::min)((offset + size - 1) >> 12, PageGate::g_pages - 1); ++page) {
            if ((PageGate::Load(page).raw & PageGate::Word::Marked) == 0) {
                g_chunks_unmarked.fetch_add(1, std::memory_order_relaxed);
            }
        }
        AskRound(host, size, Who::Kernel, [] { return false; });
    }
}

/// Waits for the GPU work on [host, host + size) that a "done" told early left open.
template <typename MayWait>
void WaitStore(const void* host, u64 size, MayWait&& may_wait) {
    const u64 offset = Offset(host);
    if (offset == ~u64{0} || size == 0) {
        return;
    }
    while (g_store_tick != nullptr) {
        bool sure = false;
        const u64 tick = g_store_tick(offset, size, sure);
        if (tick == 0) {
            return;
        }
        if (!may_wait()) {
            (sure ? g_stores_blind : g_stores_maybe).fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (!g_wait_tick(tick)) {
            return;
        }
    }
}

/// Around a store through a raw pointer. Counted first, then the look at the page: the recorder looks at the count after it
/// has closed the pages, so one of the two sees the other.
class StoreScope {
public:
    template <typename MayWait>
    StoreScope(const void* host, u64 size, MayWait&& may_wait)
        : counted{on && t_self.Asks()} {
        if (counted) [[unlikely]] {
            g_stores.fetch_add(1, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            WaitStore(host, size, may_wait);
        }
    }
    ~StoreScope() {
        if (counted) [[unlikely]] {
            g_stores.fetch_sub(1, std::memory_order_seq_cst);
        }
    }
    StoreScope(const StoreScope&) = delete;
    StoreScope& operator=(const StoreScope&) = delete;

private:
    bool counted;
};

/// Counts stores that wait for the GPU themselves (Nx2Direct::BeforeGuestWrite), by a thread that is not the recorder.
class CountScope {
public:
    CountScope() : counted{on && !t_self.commands} {
        if (counted) {
            g_stores.fetch_add(1, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }
    ~CountScope() {
        if (counted) {
            g_stores.fetch_sub(1, std::memory_order_seq_cst);
        }
    }
    CountScope(const CountScope&) = delete;
    CountScope& operator=(const CountScope&) = delete;

private:
    const bool counted;
};

/// A core runs loads and stores for the guest. It has to look at the page's protection again after this.
class EmulationScope {
public:
    EmulationScope() {
        ++t_self.emulates;
    }
    ~EmulationScope() {
        --t_self.emulates;
    }
    EmulationScope(const EmulationScope&) = delete;
    EmulationScope& operator=(const EmulationScope&) = delete;

private:
    const CountScope counted; // (nothing with the switch off)
};

} // namespace Common::EarlyDone
