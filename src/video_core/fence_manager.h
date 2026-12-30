// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>
#include <queue>

#include "common/awake_wait.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_early_done.h"
#include "common/nx2_frame_timeline.h"
#include "common/nx2_page_gate.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/gpu.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_held_why.h"
#include "video_core/nx2_last_done.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

class FenceBase {
public:
    explicit FenceBase(bool is_stubbed_) : is_stubbed{is_stubbed_} {}

    bool IsStubbed() const {
        return is_stubbed;
    }

protected:
    bool is_stubbed;
};

template <typename Traits>
class FenceManager {
    using TFence = typename Traits::FenceType;
    using TTextureCache = typename Traits::TextureCacheType;
    using TBufferCache = typename Traits::BufferCacheType;
    using TQueryCache = typename Traits::QueryCacheType;
    static constexpr bool can_async_check = Traits::HAS_ASYNC_CHECK;

public:
    /// Notify the fence manager about a new frame
    void TickFrame() {
        std::unique_lock lock(ring_guard);
        delayed_destruction_ring.Tick();
    }

    // Unlike other fences, this one doesn't
    void SignalOrdering() {
        if constexpr (!can_async_check) {
            TryReleasePendingFences<false>();
        }
        // The book selects from the union at the fence. No separate set per
        // ordering marker, nor a quadratic subtraction of the later sets.
    }

    void SignalReference() {
        std::function<void()> do_nothing([] {});
        SignalFenceImpl(std::move(do_nothing), false); // (the game sees nothing of it)
    }

    /// Returns the sequence number of the fence that will run `func` (the next one made), when
    /// the query cache counts fences (QueryCacheBase::FencesCommitted).
    /// `report`: it writes a counter report guest memory is owed (Owes).
    std::optional<u32> SyncOperation(std::function<void()>&& func, bool report = false) {
        // Not only the GPU thread queues these (query cache work runs elsewhere too), while
        // SignalFence moves the list into pending_operations: unguarded, the list was corrupted
        // and the fencing thread crashed walking it. Its own lock, held for no callbacks.
        std::scoped_lock lock{uncommitted_guard};
        uncommitted_operations.emplace_back(std::move(func));
        report_queued |= report;
        return CommittedSeq();
    }

    /// SyncOperation of a counter report, EDEN_NX2_EARLY_DONE: on this memory page it owes its bytes. None: they lie on two, or nowhere.
    std::optional<u32> SyncReport(std::function<void()>&& func, std::optional<u64> page) {
        std::scoped_lock lock{uncommitted_guard};
        uncommitted_operations.emplace_back(std::move(func));
        report_queued = true;
        if (!page) {
            report_without_page = true;
        } else if (report_pages.empty() || report_pages.back() != *page) {
            report_pages.push_back(*page);
        }
        return CommittedSeq();
    }

    /// Returns the sequence number of the fence that runs `func`, or nothing when it ran here
    /// already.
    std::optional<u32> SignalFence(std::function<void()>&& func) {
        return SignalFenceImpl(Counted(std::move(func)), false);
    }

    /// RasterizerInterface::NextDone. Ask once per "done": the fencing thread may finish in
    /// between. @pre neither cache's mutex is held
    [[nodiscard]] VideoCore::DoneMode NextDone() {
        using VideoCore::DoneMode;
        if constexpr (can_async_check && requires { query_cache.FenceReleased(0U); }) {
            if (!Tegra::Nx2HeldDoneOn()) {
                return DoneMode::Now;
            }
            if (FencesDelay()) {
                return DoneMode::Delayed;
            }
            if constexpr (requires { buffer_cache.runtime.Direct().NewDone(); }) {
                buffer_cache.runtime.Direct().NewDone();
            }
            return Owes() ? DoneMode::Held : DoneMode::Now;
        } else {
            return DoneMode::Now;
        }
    }

    /// The next fence made carries a held word (HeldWords).
    void NoteHeldWord() {
        held_word = true;
    }

    /// The fence of a held "done" (NextDone said so): `func` runs on the fencing thread, after
    /// the fences before this one and this one's own landings and reports. With nothing else to
    /// wait for it is stubbed: it keeps its place in the line and costs no submission.
    /// EDEN_NX2_EARLY_DONE: window writes are no reason to wait here either, if they pass TellEarly now. The done then counts as told
    /// from here on for whoever goes by told_tick, and is told right behind the one before it. Else one held done would keep every
    /// later one held, each for its own window writes, as long as they come faster than they are told.
    /// If it owes nothing but saves whose pages can be closed to reads, it is told at once: who looks there waits.
    std::optional<u32> SignalHeldFence(std::function<void()>&& func) {
        std::function<void()> done = Counted(std::move(func));
        if (TellOverSaves()) {
            told_early = true;
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            done();
            rasterizer.InvalidateGPUCache();
            return std::nullopt;
        }
        return SignalFenceImpl(std::move(done), false, true, true);
    }

    /// A "done" was told early: what is recorded goes to the chip now. Left open it waits until somebody asks, the recorder sleeps or the picture ends
    /// (Scheduler::NoteTold), and nobody notices a chip that runs dry meanwhile. The recorder, behind the telling, so never in a record window. A reduction,
    /// and a held release told over its own saves, leave it to the next sync point or release. HandOver acknowledges the protection first.
    void SendTold() {
        if (!std::exchange(told_early, false)) {
            return;
        }
        static const bool on = [] {
            const char* const value = std::getenv("EDEN_NX2_SEND_TOLD");
            return !value || value[0] != '0';
        }();
        if (!on) {
            return;
        }
        if constexpr (requires { buffer_cache.runtime.CurrentTick(); }) {
            const u64 tick = buffer_cache.runtime.CurrentTick();
            HandOverFence(true);
            Nx2Perf::Add(Nx2Perf::Counter::ToldSent, buffer_cache.runtime.CurrentTick() != tick);
        }
    }

    /// The one wait of whoever comes to a page that is shut (Common::PageGate): returns when nothing is owed to it any more. False: emulation
    /// stops, or no fence is released any more. Any thread but the recording and the fencing one, holding nothing.
    /// `ask()`: about once a millisecond while no fence on its way brings what is owed, or after a few in any case. Not every debt ends with a
    /// fence: the save of a view that left goes on only when the recorder looks after it. False: stop waiting.
    /// `core`: a core of the game that wants to read. Reports that came after the last announced "done" are nothing to wait for then.
    template <typename Ask>
    bool WaitPage(u64 page, bool core, Ask&& ask) {
        const auto due = [&] {
            return core ? gpu.Host1x().MemoryManager().ReadsWait(page) : Common::PageGate::Load(page).Owed();
        };
        if constexpr (can_async_check) {
            page_waiters.fetch_add(1, std::memory_order_seq_cst);
            SCOPE_EXIT { page_waiters.fetch_sub(1, std::memory_order_seq_cst); };
            for (u32 rounds = 0; !Common::Nx2Direct::g_gpu_stopping.load(std::memory_order_acquire); ++rounds) {
                // Asked outside forced_guard: the fencing thread needs that one to wake us, and the answer can wait for the recorder (alias_guard).
                // Who wakes after this number was read is not missed.
                const u32 seen = page_wakes.load(std::memory_order_seq_cst);
                if (!due()) {
                    break;
                }
                {
                    std::unique_lock lk(forced_guard);
                    if (worker_stopped) {
                        break;
                    }
                    if (page_wakes.load(std::memory_order_seq_cst) == seen) {
                        forced_cv.wait_for(lk, std::chrono::milliseconds{1}); // (a save can also end by a store, which wakes nobody)
                    }
                }
                if (rounds < 4 && !AllReleased()) {
                    continue;
                }
                if (due() && !ask()) {
                    break;
                }
            }
        }
        return !due();
    }

    /// A page was marked (Common::EarlyDone) while a save is owed to it: no "done" is told early before all saves made so far have landed.
    void NoteMarkedSave() {
        std::scoped_lock lock{uncommitted_guard};
        if (const auto next = CommittedSeq()) {
            marked_landing.store(MarkedLanding | (*next - 1), std::memory_order_seq_cst);
        }
    }

private:
    /// EDEN_NX2_EARLY_DONE, for a "done" that owes saves or reports itself. They are recorded and get a fence of their own first, which carries no "done":
    /// its pages come on the list as those of every such fence (NoteSavesDue). Then the look over the list.
    bool TellOverSaves() {
        if constexpr (requires(std::span<const u64> pages) { buffer_cache.runtime.Direct().TellOverSaves(pages); }) {
            if (!Common::EarlyDone::on || (owing_fence && !query_cache.FenceReleased(*owing_fence)) || MarkedSaveDue() ||
                query_cache.ReportOverGpuWorkDue()) {
                return false;
            }
            bool reports = query_cache.HasUncommittedFlushes();
            {
                std::scoped_lock lock{uncommitted_guard};
                if (report_without_page) {
                    return false;
                }
                reports |= report_queued;
            }
            const auto owes = [](auto& cache) {
                std::scoped_lock lock{cache.mutex};
                return cache.HasUncommittedFlushes();
            };
            if (!reports && !owes(texture_cache) && !owes(buffer_cache)) {
                return false; // (the look over the list has just refused: Owes)
            }
            owing_fence.reset();
            const bool word = std::exchange(held_word, false); // (it belongs to the "done")
            const bool own = saves_due.empty();
            SignalReference();
            held_word = word;
            if (owing_fence || !PassOverSavesDue(own)) {
                return false;
            }
            held_word = false;
            return true;
        } else {
            return false;
        }
    }
    /// EDEN_NX2_EARLY_DONE, for a fence that the game does not see: nobody has to wait for it, but the next "done" owes the bytes of its saves.
    /// Their pages come on the list. False: one of them is not kept closed, so whoever comes waits for this fence.
    bool NoteSavesDue([[maybe_unused]] u8 committed) {
        if constexpr (requires { buffer_cache.CommittedSaves(saves_due); }) {
            bool all = true;
            if (committed & TextureFlushes) {
                std::scoped_lock lock{texture_cache.mutex};
                all = !texture_cache.HasCommittedSaves() || texture_cache.CommittedRowSaves(saves_due);
            }
            if (all && (committed & BufferFlushes)) {
                std::scoped_lock lock{buffer_cache.mutex};
                [[maybe_unused]] const size_t before = saves_due.size();
                all = buffer_cache.CommittedSaves(saves_due);
#ifdef NX2_COH_DIAG
                buffers_due |= saves_due.size() != before;
#endif
            }
            if (saves_due.size() > MostSavesDue) {
                DropLanded();
            }
#ifdef NX2_COH_DIAG
            auto& counts = Common::EarlyDone::g_saves;
            counts.unseen += committed != 0;
            counts.held_kind += !all;
            counts.list_full += saves_due.size() > MostSavesDue;
#endif
            if (all && saves_due.size() <= MostSavesDue) {
                return true;
            }
            saves_due.clear(); // (fences are released in order: this one stands for all before it)
        }
        return false;
    }
    /// EDEN_NX2_EARLY_DONE, for the same fence: its reports. They are written by its operations, in their order, and each only where the game has
    /// not stored since: therefore their pages are closed to stores from here on, and owe one debt for all of them, which ends behind the last one.
    /// The pages come on the list. False: one report has no page of its own, so whoever comes waits for this fence.
    bool NoteReportsDue() {
        std::vector<u64> pages;
        {
            std::scoped_lock lock{uncommitted_guard};
            if (!report_queued) {
                return true;
            }
            if (report_without_page) {
#ifdef NX2_COH_DIAG
                ++Common::EarlyDone::g_saves.report_pageless;
#endif
                return false;
            }
            pages.swap(report_pages);
        }
        std::ranges::sort(pages);
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        auto& memory = gpu.Host1x().MemoryManager();
        auto debts = std::make_shared<typename std::remove_reference_t<decltype(memory)>::ReportDebts>();
        if (!memory.OwePages(pages, *debts)) {
#ifdef NX2_COH_DIAG
            ++Common::EarlyDone::g_saves.report_not_closable;
#endif
            return false; // (`debts` go back here; the queries and reports of this fence are waited for as they were)
        }
        saves_due.insert(saves_due.end(), pages.begin(), pages.end());
#ifdef NX2_COH_DIAG
        reports_due = true;
        Common::EarlyDone::g_saves.report_pages += pages.size();
        SaveReads::ReportsDue(pages);
#endif
        std::scoped_lock lock{uncommitted_guard};
        report_queued = false;
#ifdef NX2_COH_DIAG
        uncommitted_operations.emplace_back([in = pages] {
            SaveReads::ReportsIn(in);
        });
#endif
        uncommitted_operations.emplace_back([this, debts = std::move(debts)] {
            debts->End();
            WakePageWaiters();
        });
        return true;
    }
    /// What has landed is owed no more. Ascending afterwards, each page once.
    void DropLanded() {
        std::erase_if(saves_due, [](u64 page) { return !Common::PageGate::Load(page).Owed(); });
        std::ranges::sort(saves_due);
        saves_due.erase(std::unique(saves_due.begin(), saves_due.end()), saves_due.end());
    }
    /// The look of a "done" that owes nothing but window writes and saves on the list: may it be told now? Yes empties the list, for who reads
    /// one of its pages waits. No leaves it as it is.
    /// `own`: nothing was on the list but the saves that this "done" has just recorded.
    bool PassOverSavesDue([[maybe_unused]] bool own = false) {
        if constexpr (requires { buffer_cache.runtime.Direct().TellOverSaves(saves_due); }) {
            DropLanded();
            if (saves_due.empty()) {
                return !WindowOwed() || buffer_cache.runtime.Direct().TellEarly(false);
            }
            // 3.8i c. A word of this "done" itself, too: whoever looks at it would wait for the landing.
            if (std::ranges::any_of(saves_due, CohBook::Feed::WordOnSavePage)) {
#ifdef NX2_COH_DIAG
                ++Common::EarlyDone::g_saves.held_report;
#endif
                return false;
            }
            if (!buffer_cache.runtime.Direct().TellOverSaves(saves_due) || MarkedSaveDue()) {
                return false;
            }
#ifdef NX2_COH_DIAG
            Common::EarlyDone::g_saves.told_over_buffers += std::exchange(buffers_due, false);
            Common::EarlyDone::g_saves.told_over_earlier += !own;
            Common::EarlyDone::g_saves.told_over_reports += std::exchange(reports_due, false);
#endif
            saves_due.clear();
            return true;
        }
        return false;
    }
    /// Something landed: whoever waits at a page looks again. Fencing thread, holding nothing.
    void WakePageWaiters() {
        if (page_waiters.load(std::memory_order_seq_cst) != 0) {
            {
                std::scoped_lock lock{forced_guard};
                page_wakes.fetch_add(1, std::memory_order_seq_cst);
            }
            forced_cv.notify_all();
        }
    }
    /// No fence is on its way. Any thread, about.
    [[nodiscard]] bool AllReleased() const {
        const auto next = CommittedSeq();
        return !next || query_cache.FenceReleased(*next - 1);
    }
    [[nodiscard]] bool MarkedSaveDue() const {
        if (!Common::EarlyDone::on) {
            return false;
        }
        const u64 marked = marked_landing.load(std::memory_order_seq_cst);
        return marked != 0 && !query_cache.FenceReleased(static_cast<u32>(marked));
    }

    /// EDEN_NX2_BOOK_SAVE_READS: the count learns when a fence that the game can see is signalled. Else `func` as it is.
    static std::function<void()> Counted(std::function<void()>&& func) {
#ifdef NX2_COH_DIAG
        if (SaveReads::on) {
            return [number = SaveReads::Fence(), told = std::move(func)] {
                SaveReads::Signalled(number);
                told();
            };
        }
#endif
        return std::move(func);
    }
#ifdef NX2_COH_DIAG
    /// HeldWhy: what the next fence owes by itself. The same questions as Owes, all of them.
    u32 OwnDebts() {
        u32 why = WindowOwed() ? u32{1} << HeldWhy::Window : 0;
        why |= query_cache.HasUncommittedFlushes() ? u32{1} << HeldWhy::Query : 0;
        {
            std::scoped_lock lock{uncommitted_guard};
            why |= report_queued ? u32{1} << HeldWhy::Report : 0;
        }
        {
            std::scoped_lock lock{texture_cache.mutex};
            why |= texture_cache.HasUncommittedFlushes() ? u32{1} << HeldWhy::Image : 0;
        }
        std::scoped_lock lock{buffer_cache.mutex};
        if (buffer_cache.HasUncommittedFlushes()) {
            why |= HeldWhy::saves != 0 ? HeldWhy::saves : u32{1} << HeldWhy::SaveOther;
        }
        return why;
    }
#endif
    /// Is guest memory owed a result: a fence that carries one is not released, or a download, a
    /// query result or a report waits for the next fence?
    bool Owes() {
        bool window = false;
        if (WindowOwed()) {
            if (!Common::EarlyDone::on) return true;
            window = true;
        }
        if (owing_fence) {
            if (!query_cache.FenceReleased(*owing_fence)) {
                return true;
            }
            owing_fence.reset();
        }
        if (MarkedSaveDue()) {
            return true;
        }
        if (query_cache.HasUncommittedFlushes()) {
            return true;
        }
        {
            std::scoped_lock lock{uncommitted_guard};
            if (report_queued) {
                return true;
            }
        }
        {
            std::scoped_lock lock{texture_cache.mutex};
            if (texture_cache.HasUncommittedFlushes()) {
                return true;
            }
        }
        {
            std::scoped_lock lock{buffer_cache.mutex};
            if (buffer_cache.HasUncommittedFlushes()) {
                return true;
            }
        }
        if (!window && saves_due.empty()) {
            return false;
        }
        if (!PassOverSavesDue()) {
            return true;
        }
        told_early = true;
        return false;
    }

    // 3.7j. For the timing control only: disable the window obligation,
    // not the buffer saves, held reports or the existing high accuracy path.
    bool WindowOwed([[maybe_unused]] u64 covered = 0) {
        if constexpr (requires { buffer_cache.runtime.Direct().WindowWritePending(); }) {
            static const bool enabled = [] {
                const char* const value = std::getenv("EDEN_NX2_BOOK_WINDOW_FENCE");
                return !value || value[0] != '0';
            }();
            // (the timing control never takes the guard of an early "done" away)
            return (enabled || Common::EarlyDone::on) && buffer_cache.runtime.Direct().WindowWritePending(covered);
        }
        return false;
    }

    /// Every fence runs its callback once it retires (High accuracy, or the fence setting).
    static bool FencesDelay() {
        return Settings::IsGPUFenceBehaviorDefault()
                   ? Settings::IsGPULevelHigh()
                   : Settings::IsGPUFenceBehaviorBalanced() ||
                         Settings::IsGPUFenceBehaviorAccurate();
    }

    /// `delayed`: wait until the fence retires. `held`: as SignalHeldFence. `done`: the game is told by it.
    /// `open`: a save that no cache lists lies in the open command list, so the fence is a real one.
    std::optional<u32> SignalFenceImpl(std::function<void()>&& func, bool delayed,
                                       bool held = false, [[maybe_unused]] bool done = false, bool open = false) {
        VideoCommon::GpuCensus::Scope census_scope{VideoCommon::GpuCensus::Key::FenceSignals,
                                                   VideoCommon::GpuCensus::Key::FenceSignalNs};
        // A stubbed or immediate fence runs `func` now, before the work recorded so far is
        // submitted: the leases that work installed must already hold on every vCPU, or a guest
        // that saw the fence writes bytes the work still reads through a stale TLB entry (SDR I3).
        rasterizer.AcknowledgeDirectLeases();
        const bool delay_fence = delayed || held || FencesDelay();
        if constexpr (!can_async_check) {
            TryReleasePendingFences<false>();
        }
#ifdef NX2_COH_DIAG
        u32 own_debts = OwnDebts();
        const auto reached = std::chrono::steady_clock::now();
        const bool behind = owing_fence && !query_cache.FenceReleased(*owing_fence);
#endif
        auto [should_flush, committed_flushes] = CommitCacheFlushes();
        should_flush |= open;
#ifdef NX2_COH_DIAG
        HeldWhy::saves = 0;
#endif
        const bool cache_download = should_flush; // an empty buffer slot does not count as a save
        // NextDone held the game-facing completion (or it already delays).
        // An internal reference with an immediate callback is not such a fence.
        // A held stub still queues behind the real fence that covers the write.
        if (delay_fence && !should_flush && WindowOwed(last_real_tick)) {
            should_flush = true;
            if constexpr (requires { buffer_cache.runtime.Direct().TellEarly(true); }) {
                // (a word over GPU work still gets its real fence below: it must land behind that work)
                should_flush = !done || !buffer_cache.runtime.Direct().TellEarly(true);
            }
        }
#ifdef NX2_COH_DIAG
        if (Common::EarlyDone::on && done && !should_flush) {
            own_debts &= ~(u32{1} << HeldWhy::Window); // forgiven, or covered by the fences before
        }
#endif
        if (!delay_fence && committed_flushes == 0 && SkipEmptyFence()) {
            Nx2Perf::Add(Nx2Perf::Counter::FencesStubbed);
            last_fence_real = false;
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            func();
            rasterizer.InvalidateGPUCache();
            return std::nullopt;
        }
        skipped_fences = 0;
        const bool queries = query_cache.HasUncommittedFlushes();
        should_flush |= queries;
        bool over_gpu_work = false;
        // Downloads, copy landings and query results it takes along; its reports below.
        bool owes = should_flush || held;
        if constexpr (requires { query_cache.TakeReportOverGpuWork(); }) {
            over_gpu_work = query_cache.TakeReportOverGpuWork();
            if (over_gpu_work && !should_flush) [[unlikely]] {
                should_flush = true;
                Nx2Perf::Add(Nx2Perf::Counter::UboWindowFences);
            }
        }
        if (Common::EarlyDone::on && !done && !FencesDelay()) { // (when all fences delay nobody looks at the list)
            // No "done" stands here that a later one could overtake. What it brings is asked page by page.
            // (Unsynced queries owe the game nothing: their values come to memory by reports. One over work of the chip is waited for.)
            owes = over_gpu_work ? owes : !NoteReportsDue() || !NoteSavesDue(committed_flushes);
#ifdef NX2_COH_DIAG
            Common::EarlyDone::g_saves.report_over_work += over_gpu_work;
#endif
        }
#ifdef NX2_COH_DIAG
        own_debts |= over_gpu_work ? u32{1} << HeldWhy::Word : 0;
        if (done) {
            // (free when it is queued and nobody before it: the state that held it has just passed)
            func = [own = own_debts != 0 || behind ? own_debts : u32{1} << HeldWhy::Passed, earlier = owing_why, reached, told = std::move(func)] {
                told();
                HeldWhy::Told(own, earlier, reached);
            };
            if (making_done) {
                making_done->queued = true, making_done->own = own_debts, making_done->behind = behind, making_done->earlier = owing_why, making_done->stub = !should_flush;
            }
        }
#endif
        if (held && done) {
#ifdef NX2_COH_DIAG
            if (making_done) making_done->tick = last_real_tick; // (the fencing thread can have it at once)
#endif
            if (!should_flush && committed_flushes == 0) {
                if (const auto joined = JoinLastFence(func)) {
                    rasterizer.InvalidateGPUCache();
                    return joined;
                }
            }
            Nx2Perf::Add(should_flush ? Nx2Perf::Counter::DoneOwnReal : Nx2Perf::Counter::DoneOwnFence);
        }
        query_cache.CommitAsyncFlushes();
        const bool stubbed = !should_flush;
        last_fence_real = should_flush;
        census_real_made += static_cast<u32>(should_flush);
        Nx2Perf::Add(stubbed ? Nx2Perf::Counter::FencesStubbed : Nx2Perf::Counter::FencesReal);
        TFence new_fence = CreateFence(stubbed);
        if constexpr (can_async_check) {
            guard.lock();
        }
        std::optional<u32> func_seq;
        {
            std::scoped_lock lock{uncommitted_guard};
            if (delay_fence) {
                uncommitted_operations.emplace_back(std::move(func));
                func_seq = CommittedSeq();
            }
            pending_operations.emplace_back(std::move(uncommitted_operations));
            uncommitted_operations.clear(); // moved-from: make it empty explicitly
            owes |= std::exchange(report_queued, false);
            report_without_page = false;
            report_pages.clear();
            if (owes) {
#ifdef NX2_COH_DIAG
                if (own_debts != 0) {
                    owing_why = own_debts; // (else it is behind the one before and passes that one's debts on)
                }
#endif
                owing_fence = CommittedSeq();
            }
            if constexpr (requires { query_cache.NoteFenceCommitted(); }) {
                query_cache.NoteFenceCommitted();
            }
        }
        pending_flushes.push_back(committed_flushes | (std::exchange(held_word, false) ? HeldWord : u8{0}));
        bool riding = false;
        if constexpr (requires { new_fence->Ride(fence_thread.get_stop_token(), false); }) {
            // No other reason for a real fence: S was recorded here, or an earlier
            // window write needs this tick. The callback keeps its place even on a stub.
            if (should_flush && !queries && !over_gpu_work &&
                !(committed_flushes & TextureFlushes)) {
                riding = new_fence->Ride(fence_thread.get_stop_token(), cache_download);
            }
        }
        QueueFence(new_fence);
        if constexpr (requires { new_fence->WaitTick(); }) {
            if (!stubbed) last_real_tick = new_fence->WaitTick();
#ifdef NX2_COH_DIAG
            if (done && making_done) making_done->tick = last_real_tick; // (its fence is not in the line yet: nobody reads it)
#endif
        }
        if (!delay_fence) {
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            func();
        }
        fences.push(std::move(new_fence));
        if (should_flush && !riding) {
            rasterizer.FlushCommands();
        }
        if constexpr (can_async_check) {
            guard.unlock();
            if (Nx2Perf::wake_stamps) [[unlikely]] {
                Nx2Perf::HostWaitNotify(Nx2Perf::HostWait::FenceWait);
            }
            cv.notify_all();
        }
        rasterizer.InvalidateGPUCache();
        return func_seq;
    }

    /// A held "done" that owes nothing of its own would get an empty fence behind the last one in the line: it goes to the operations of that one instead, as
    /// their last. It runs where it would have run, after the same fences and landings, and nobody makes, queues and retires a fence for it.
    /// Nothing: the line is empty (the fencing thread took the last one, `guard`), or something queued since belongs before this "done".
    /// @pre the caches had nothing to commit, and what the chip was given is covered by the fences in the line or told (SignalFenceImpl)
    std::optional<u32> JoinLastFence(std::function<void()>& func) {
        if constexpr (can_async_check && requires { query_cache.HasPendingFenceWork(); }) {
            static const bool on = [] {
                const char* const value = std::getenv("EDEN_NX2_JOIN_HELD");
                return !value || value[0] != '0';
            }();
            if (!on || query_cache.HasPendingFenceWork()) {
                return std::nullopt;
            }
            std::scoped_lock lock{guard, uncommitted_guard};
            if (fences.empty() || !uncommitted_operations.empty()) {
                return std::nullopt;
            }
            pending_operations.back().emplace_back(std::move(func));
            pending_flushes.back() |= std::exchange(held_word, false) ? HeldWord : u8{0};
            last_fence_real = false;
            owing_fence = *CommittedSeq() - 1; // (every later "done" stays behind this one)
            Nx2Perf::Add(Nx2Perf::Counter::DoneJoined);
            return owing_fence;
        }
        return std::nullopt;
    }

public:
    void SignalSyncPoint(u32 value) {
        // The id comes from a command list (the 3D engine's sync method, the puller's fence
        // action). Past the syncpoint table, the increment would walk memory after it as an
        // action list; command words read wrong carry any id.
        if (value >= Tegra::Host1x::SyncpointManager::NUM_MAX_SYNCPOINTS) [[unlikely]] {
            LOG_ERROR(HW_GPU, "Signal of syncpoint {} past the table, ignored", value);
            return;
        }
        // The guest sees the increment once it completes, at the fence's release. With delayed
        // fences (delay_fence: the default at High accuracy) completed means every
        // guest-observable effect of the work before it is done, not that the host GPU ran it.
        // Immediate fence behaviour runs this callback inline and so publishes earlier, by
        // design. The fence is stubbed (released without waiting, or run inline when skipped) only if
        // nothing is copied back at it (no texture or buffer download, no unsynced query:
        // CommitCacheFlushes, HasUncommittedFlushes). Other GPU writes reach the guest only by a
        // flush on access (read traps, cached-page faults, gmmu reads), which waits for the GPU;
        // the GPU reads host copies made when the commands were recorded. (Real fences, which
        // completed the increment only when the host GPU had, measured +3 ms in MKW and are gone.)
        // The guest-side increment runs registered actions and wakes waiters now: the leases of
        // the work recorded so far hold first (SDR I3, as in SignalFence).
#ifdef NX2_COH_DIAG
        const auto done = std::make_shared<LastDone::Done>();
        done->reached = LastDone::Now();
#endif
        rasterizer.AcknowledgeDirectLeases();
        syncpoint_manager.IncrementGuest(value, true);
        std::function<void()> func([this, value] { syncpoint_manager.IncrementHost(value, true); });
#ifdef NX2_COH_DIAG
        func = LastDone::Wrapped(done, std::move(func));
#endif
        // EDEN_NX2_HELD_DONE: not completed before the results of the work before it are in guest
        // memory; the guest-side increment above stays (display and video wait on it).
        if (NextDone() == VideoCore::DoneMode::Held) {
#ifdef NX2_COH_DIAG
            done->held = true;
            done->marked = MarkedSaveDue();
            making_done = done.get();
#endif
            SignalHeldFence(std::move(func));
#ifdef NX2_COH_DIAG
            making_done = nullptr;
#endif
        } else {
            SignalFence(std::move(func));
        }
        SendTold();
    }

private:
    // The waiter can be a stub behind an unsent real fence. Only the recorder
    // calls this, after queueing the waiter and before giving up control.
    /// `stops`: the recorder itself waits now and answers no request (EDEN_NX2_EARLY_DONE: told work goes out too).
    void HandOverFence([[maybe_unused]] bool stops) {
        if constexpr (requires { buffer_cache.runtime.CurrentTick(); }) {
            if (last_real_tick && last_real_tick == buffer_cache.runtime.CurrentTick()) {
                rasterizer.FlushCommands();
            }
        }
        if constexpr (requires { buffer_cache.runtime.Direct().HandOver(); }) {
            if (Common::EarlyDone::on && stops) {
                buffer_cache.runtime.Direct().HandOver();
            }
        }
    }

public:
    /// `delayed`: also for the held "done"s before it (a forced wait's own callback runs at once
    /// unless fences delay).
    void WaitPendingFences([[maybe_unused]] bool force, [[maybe_unused]] bool delayed = false) {
        if constexpr (!can_async_check) {
            TryReleasePendingFences<true>();
        } else {
            if (!force) {
                return;
            }
            // The worker can stop with the callback still queued. Keep its state alive
            // independently of the caller; never run guest operations to wake a waiter.
            auto finished = std::make_shared<std::atomic<bool>>(false);
            std::function<void()> func([this, finished] {
                std::scoped_lock lk(forced_guard);
                finished->store(true, std::memory_order_relaxed);
                forced_cv.notify_all();
            });
            SignalFenceImpl(std::move(func), delayed);
            HandOverFence(!finished->load(std::memory_order_relaxed));
            // Not waited for: this fence if it is a real one, and the real ones still queued.
            Tegra::UpCensus::ForcedWait(
                finished->load(std::memory_order_relaxed),
                last_fence_real ||
                    census_real_made != census_real_released.load(std::memory_order_relaxed));
            std::unique_lock lk(forced_guard);
            forced_cv.wait(lk, [&] {
                return worker_stopped || finished->load(std::memory_order_relaxed);
            });
        }
    }

    /// For a guest core that has to wait for what is on its way to a page: submit the whole prefix,
    /// including previously committed downloads still in the open tick.
    /// Set on the fencing thread once every download queued so far has landed or was refused, never later ones.
    /// @pre neither cache's mutex is held
    [[nodiscard]] VideoCore::Landed SignalLanded() {
        auto landed = std::make_shared<std::atomic<bool>>(false);
        const bool open = [this] {
            std::scoped_lock lock{texture_cache.mutex};
            return texture_cache.SavesLieOpen();
        }();
        if (open) GateDiag::Add(GateDiag::Key::StrandedSent);
        SignalFenceImpl([this, landed] {
            std::scoped_lock lk(forced_guard);
            landed->store(true, std::memory_order_relaxed);
            forced_cv.notify_all();
        }, false, true, false, open);
        HandOverFence(false); // (a core waits, the recorder goes on)
        return landed;
    }

#ifdef NX2_COH_DIAG
    [[nodiscard]] bool LastFenceReal() const {
        return last_fence_real;
    }
#endif

    /// Any thread but the recording and the fencing one, holding nothing. Returns too when no fence is released any
    /// more: the fencing thread ends when the device is lost or the session closes.
    void WaitLanded(const VideoCore::Landed& landed) {
        if constexpr (can_async_check) {
            std::unique_lock lk(forced_guard);
            forced_cv.wait(lk, [&] { return worker_stopped || landed->load(std::memory_order_relaxed); });
            if (!landed->load(std::memory_order_relaxed)) [[unlikely]] {
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds{1}); // (it asks again until the session ends)
            }
        }
    }

protected:
    explicit FenceManager(VideoCore::RasterizerInterface& rasterizer_, Tegra::GPU& gpu_,
                          TTextureCache& texture_cache_, TBufferCache& buffer_cache_,
                          TQueryCache& query_cache_)
        : rasterizer{rasterizer_}, gpu{gpu_}, syncpoint_manager{gpu.Host1x().GetSyncpointManager()},
          preserves{gpu.Host1x().MemoryManager().preserves}, texture_cache{texture_cache_},
          buffer_cache{buffer_cache_}, query_cache{query_cache_} {
        if constexpr (can_async_check) {
            fence_thread =
                std::jthread([this](std::stop_token token) { ReleaseThreadFunc(token); });
        }
    }

    virtual ~FenceManager() {
        if constexpr (can_async_check) {
            if (fence_thread.joinable()) {
                // Too late to be safe: the derived destructor has run, and IsFenceSignaled and
                // WaitFence are pure again.
                LOG_ERROR(HW_GPU, "The fencing thread outlived the derived fence manager's "
                                  "destructor, which must call StopFenceThread first");
            }
        }
        StopFenceThread();
    }

    /// Stops and joins the fencing thread; later calls do nothing. A derived class must call it
    /// first in its destructor: the thread calls IsFenceSignaled and WaitFence while it releases
    /// fences, and once the derived destructor has run they are this class's pure functions.
    void StopFenceThread() {
        if constexpr (can_async_check) {
            if (!fence_thread.joinable()) {
                return;
            }
            {
                // Under guard, as the fencing thread checks the stop under it before it sleeps:
                // requested between that check and the sleep, the stop and its notify were lost
                // and the join never returned.
                std::scoped_lock lock{guard};
                fence_thread.request_stop();
            }
            cv.notify_all();
            fence_thread.join();
        }
    }

    /// Creates a Fence Interface, does not create a backend fence if 'is_stubbed' is
    /// true
    virtual TFence CreateFence(bool is_stubbed) = 0;
    /// Queues a fence into the backend if the fence isn't stubbed.
    virtual void QueueFence(TFence& fence) = 0;
    /// Notifies that the backend fence has been signaled/reached in host GPU.
    virtual bool IsFenceSignaled(TFence& fence) const = 0;
    /// Waits until a fence has been signalled by the host GPU.
    virtual bool WaitFence(TFence& fence) = 0;

    VideoCore::RasterizerInterface& rasterizer;
    Tegra::GPU& gpu;
    Tegra::Host1x::SyncpointManager& syncpoint_manager;
    // Host1x outlives the GPU, but GPU::impl is already cleared when the renderer joins us.
    Preserve::Backings& preserves;
    TTextureCache& texture_cache;
    TBufferCache& buffer_cache;
    TQueryCache& query_cache;

private:
    template <bool force_wait>
    void TryReleasePendingFences() {
        while (!fences.empty()) {
            TFence& current_fence = fences.front();
            if (ShouldWait() && !IsFenceSignaled(current_fence)) {
                if constexpr (force_wait) {
                    if (!WaitFence(current_fence)) [[unlikely]] {
                        return;
                    }
                } else {
                    return;
                }
            }
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            const u8 committed = pending_flushes.front();
            PopAsyncFlushes(committed);
            pending_flushes.pop_front();
            auto operations = std::move(pending_operations.front());
            pending_operations.pop_front();
            for (auto& operation : operations) {
                operation();
            }
            if constexpr (requires { query_cache.NoteFenceReleased(); }) {
                query_cache.NoteFenceReleased();
            }
            {
                std::unique_lock lock(ring_guard);
                delayed_destruction_ring.Push(std::move(current_fence));
            }
            fences.pop();
        }
    }

    void ReleaseThreadFunc(std::stop_token stop_token) {
        Common::SetCurrentThreadName("GPUFencingThread");
        Common::EarlyDone::t_self.lands = true;
        Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        Common::SetCurrentThreadToPerformanceCores();

        // Every fence the host GPU has already passed is released together: Switch 2 titles
        // signal thousands a second and the host GPU completes them in bursts, so each cache's
        // lock is taken once per burst instead of once per fence (the GPU thread, which holds
        // them for nearly every command, spun, slept and woke this thread for each one).
        static constexpr size_t MaxBatch = 64;
        struct Released {
            TFence fence;
            std::deque<std::function<void()>> operations;
            u8 flushes;
        };
        std::vector<Released> batch;
        batch.reserve(MaxBatch);
        const auto take_front = [&] {
            batch.push_back({std::move(fences.front()), std::move(pending_operations.front()),
                             pending_flushes.front()});
            fences.pop();
            pending_operations.pop_front();
            pending_flushes.pop_front();
        };
        SCOPE_EXIT {
            std::scoped_lock lock{forced_guard};
            worker_stopped = true;
            preserves.Cancel();
            forced_cv.notify_all();
        };
        while (!stop_token.stop_requested()) {
            TFence* first;
            {
                std::unique_lock lock(guard);
                // EDEN_NX2_WAKE_STAMPS: a wait from the first check that found no fence.
                u64 wait_begin = 0;
                cv.wait(lock, [&] {
                    const bool ready = stop_token.stop_requested() || !fences.empty();
                    if (Nx2Perf::wake_stamps && !ready && wait_begin == 0) [[unlikely]] {
                        wait_begin = Nx2Perf::HostWaitBegin(Nx2Perf::HostWait::FenceWait);
                    }
                    return ready;
                });
                if (wait_begin != 0) [[unlikely]] {
                    Nx2Perf::HostWaitEnd(Nx2Perf::HostWait::FenceWait, wait_begin);
                }
                if (stop_token.stop_requested()) [[unlikely]] {
                    return;
                }
                // Only this thread pops. Pushes at the back preserve deque references.
                // Leave the head and its operations queued until completion is proven.
                first = &fences.front();
            }
            if (!(*first)->IsStubbed()) {
                Nx2Perf::ScopedUs wait_us{Nx2Perf::Counter::FenceWaitUs};
                if (!WaitFence(*first)) [[unlikely]] {
                    return;
                }
            }
#ifdef NX2_COH_DIAG
            LastDone::t_taken = LastDone::Now();
#endif
            {
                std::unique_lock lock(guard);
                take_front();
                // Later downloads never land before a held word taken here: they can be over it.
                bool word = (batch.back().flushes & HeldWord) != 0;
                while (batch.size() < MaxBatch && !fences.empty() &&
                       !(word && (pending_flushes.front() & (TextureFlushes | BufferFlushes)) != 0) &&
                       (fences.front()->IsStubbed() || IsFenceSignaled(fences.front()))) {
                    take_front();
                    word |= (batch.back().flushes & HeldWord) != 0;
                }
            }
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            size_t texture_pops = 0;
            size_t buffer_pops = 0;
            for (const Released& released : batch) {
                texture_pops += (released.flushes & TextureFlushes) != 0 ? 1 : 0;
                buffer_pops += (released.flushes & BufferFlushes) != 0 ? 1 : 0;
            }
            if (texture_pops != 0) {
                std::scoped_lock lock{texture_cache.mutex};
                for (size_t i = 0; i < texture_pops; ++i) {
                    texture_cache.PopAsyncFlushes();
                }
            }
            if (buffer_pops != 0) {
                std::unique_lock lock{buffer_cache.mutex};
                // The download census: this hold, and the waits for the mutex it causes.
                const bool census = VideoCommon::GpuCensus::On();
                if (census) [[unlikely]] {
                    buffer_cache.mutex.SetHolderTag(true);
                }
                {
                    using VideoCommon::GpuCensus::Key;
                    VideoCommon::GpuCensus::Scope hold{Key::FenceHolds, Key::FenceHoldNs};
                    buffer_cache.PopAsyncFlushesTogether(lock, buffer_pops);
                }
                if (census) [[unlikely]] {
                    buffer_cache.mutex.SetHolderTag(false);
                }
            }
            // Queries and operations keep their per-fence order.
            for (Released& released : batch) {
                query_cache.PopAsyncFlushes();
                for (auto& operation : released.operations) {
                    operation();
                }
                if constexpr (requires { released.fence->NoteReleased(); }) {
                    released.fence->NoteReleased();
                }
                Tegra::UpCensus::FenceReleased(!released.fence->IsStubbed(), census_real_released);
                if constexpr (requires { query_cache.NoteFenceReleased(); }) {
                    query_cache.NoteFenceReleased();
                }
            }
            Common::FrameTimeline::Record(Common::FrameTimeline::Ev::FenceReleased, batch.size());
            // The operations wrote releases (and flushed data) channels may be suspended on.
            Tegra::Nx2SemaphoreWaiters::Get().Wake();
            WakePageWaiters();
            {
                std::unique_lock lock(ring_guard);
                for (Released& released : batch) {
                    delayed_destruction_ring.Push(std::move(released.fence));
                }
            }
            batch.clear();
        }
    }

    /// The sequence number the next fence made gets. @pre uncommitted_guard is locked
    std::optional<u32> CommittedSeq() const {
        if constexpr (requires { query_cache.FencesCommitted(); }) {
            return query_cache.FencesCommitted();
        } else {
            return std::nullopt;
        }
    }

    bool ShouldWait() const {
        Common::BothLocks lock{buffer_cache.mutex, texture_cache.mutex};
        return texture_cache.ShouldWaitAsyncFlushes() || buffer_cache.ShouldWaitAsyncFlushes() ||
               query_cache.ShouldWaitAsyncFlushes();
    }

    static constexpr u8 TextureFlushes = 1;
    static constexpr u8 BufferFlushes = 2;
    static constexpr u8 HeldWord = 4; ///< NoteHeldWord

    /// committed: what CommitAsyncFlushes returned for this fence.
    void PopAsyncFlushes(u8 committed) {
        if (committed & TextureFlushes) {
            std::scoped_lock lock{texture_cache.mutex};
            texture_cache.PopAsyncFlushes();
        }
        if (committed & BufferFlushes) {
            std::scoped_lock lock{buffer_cache.mutex};
            buffer_cache.PopAsyncFlushes();
        }
        query_cache.PopAsyncFlushes();
    }

    struct CacheFlushes {
        bool should_flush;  ///< Downloads to wait for: the fence must reach the host GPU
        u8 committed;       ///< TextureFlushes, BufferFlushes: the caches that committed downloads
    };

    /// Commits the texture and buffer caches' downloads for a new fence (the query cache's are
    /// committed once a fence is made). Switch 2 titles signal a fence per compute dispatch
    /// (thousands a second), mostly with nothing or only buffer data to download: each cache's
    /// lock is taken once, alone, and the fencing thread later takes only the lock of the cache
    /// with work, instead of holding both while it copies (the GPU thread's draws and uploads
    /// waited for it).
    CacheFlushes CommitCacheFlushes() {
        CacheFlushes flushes{};
        {
            std::scoped_lock lock{texture_cache.mutex};
            flushes.should_flush = texture_cache.HasUncommittedFlushes();
            if (texture_cache.HasAsyncFlushWork()) {
                texture_cache.CommitAsyncFlushes();
                flushes.committed |= TextureFlushes;
            }
        }
        {
            // As in Owes, only the buffer lock protects this queue. O4 still
            // needs both locks to choose the physical bytes of a nonempty save.
            std::unique_lock images{texture_cache.mutex, std::defer_lock};
            std::unique_lock buffers{buffer_cache.mutex};
            if (!buffer_cache.HasUncommittedFlushes()) return flushes;
            if (!images.try_lock()) {
                buffers.unlock();
                Common::LockBoth(buffers, images);
                if (!buffer_cache.HasUncommittedFlushes()) return flushes;
            }
            flushes.should_flush |= buffer_cache.CommitAsyncFlushes();
            flushes.committed |= BufferFlushes;
        }
        return flushes;
    }

    /// Whether a fence with no downloads would do nothing, so need not be made: with fast GPU
    /// fences its callback runs at once anyway, and most of the per-dispatch fences of Switch 2
    /// titles have no queries or queued operations either. Making, queueing and retiring them
    /// cost the GPU thread ~5% and woke the fencing thread for each. One in 64 is still made, so
    /// the operations fences carry along (query slot cleanup) keep running.
    bool SkipEmptyFence() {
        if constexpr (requires { query_cache.HasPendingFenceWork(); }) {
            if (skipped_fences >= 64 || query_cache.HasPendingFenceWork()) {
                return false;
            }
            {
                std::scoped_lock lock{uncommitted_guard};
                if (!uncommitted_operations.empty()) {
                    return false;
                }
            }
            ++skipped_fences;
            return true;
        } else {
            return false;
        }
    }

    std::queue<TFence> fences;
    std::deque<std::function<void()>> uncommitted_operations;
    std::deque<std::deque<std::function<void()>>> pending_operations;
    std::deque<u8> pending_flushes; ///< Per fence: the caches that committed downloads, HeldWord
    bool held_word{};               ///< NoteHeldWord (the thread that makes fences)
    u32 skipped_fences{}; ///< Empty fences skipped since the last one made (GPU thread only)
    bool last_fence_real{}; ///< The last SignalFence made a fence the host GPU must pass
    u64 last_real_tick{}; ///< Prefix already covered by this FIFO, not necessarily completed.
    /// EDEN_NX2_UPCENSUS: such fences made (GPU thread) and released (fencing thread).
    u32 census_real_made{};
    std::atomic<u32> census_real_released{};

    std::mutex guard;
    std::mutex ring_guard;
    std::mutex uncommitted_guard; ///< Guards uncommitted_operations and the reports among them, the next three
    bool report_queued{}; ///< uncommitted_operations hold a counter report (SyncOperation)
    bool report_without_page{};    ///< ... one whose bytes do not lie on one memory page (SyncReport)
    std::vector<u64> report_pages; ///< The memory pages of the others
    bool told_early{}; ///< A "done" was told early since the last look of SendTold. Thread that makes fences.
    /// The newest fence that owes guest memory something (Owes). Thread that makes fences.
    std::optional<u32> owing_fence;
    /// EDEN_NX2_EARLY_DONE. The memory pages of saves and reports whose fence the game does not see, recorded since the last look that passed. Recording thread.
    std::vector<u64> saves_due;
    static constexpr size_t MostSavesDue = 4096;
#ifdef NX2_COH_DIAG
    bool reports_due{}; ///< The same of a report
    bool buffers_due{}; ///< Pages of a buffer save came on it since the last look that passed
#endif
    /// The newest fence whose saves a marked page may still be owed, with MarkedLanding; 0: none yet. Raised by who marks.
    std::atomic<u64> marked_landing{};
    static constexpr u64 MarkedLanding = u64{1} << 32;
    std::atomic<u32> page_waiters{}; ///< WaitPage
    std::atomic<u32> page_wakes{}; ///< Counts WakePageWaiters. Changed under forced_guard
#ifdef NX2_COH_DIAG
    u32 owing_why{}; ///< HeldWhy: what it owes
    LastDone::Done* making_done{}; ///< The held syncpoint done whose fence is being made. Thread that makes fences.
#endif
    std::condition_variable cv;

    std::mutex forced_guard;
    std::condition_variable forced_cv;
    bool worker_stopped{}; // forced_guard; independent of the pending operations
    std::jthread fence_thread;

    DelayedDestructionRing<TFence, 8> delayed_destruction_ring;
};

} // namespace VideoCommon
