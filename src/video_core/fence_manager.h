// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <queue>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/gpu.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_profile.h"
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
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.AccumulateFlushes();
    }

    void SignalReference() {
        std::function<void()> do_nothing([] {});
        SignalFence(std::move(do_nothing));
    }

    /// Returns the sequence number of the fence that will run `func` (the next one made), when
    /// the query cache counts fences (QueryCacheBase::FencesCommitted).
    std::optional<u32> SyncOperation(std::function<void()>&& func) {
        // Not only the GPU thread queues these (query cache work runs elsewhere too), while
        // SignalFence moves the list into pending_operations: unguarded, the list was corrupted
        // and the fencing thread crashed walking it. Its own lock, held for no callbacks.
        std::scoped_lock lock{uncommitted_guard};
        uncommitted_operations.emplace_back(std::move(func));
        return CommittedSeq();
    }

    /// Returns the sequence number of the fence that runs `func`, or nothing when it ran here
    /// already.
    std::optional<u32> SignalFence(std::function<void()>&& func) {
        return SignalFenceImpl(std::move(func), false);
    }

private:
    /// EDEN_NX2_FORCED_FENCE_WAIT=1 (off by default): the fence of a forced wait
    /// (WaitPendingFences(true)) is delayed whatever the fence setting (upstream 286a4dc411).
    /// With fences that run their operation at once, `func` runs inside this call, so the forced
    /// wait returns without waiting for anything and the code after it can read GPU results the
    /// host GPU has not made yet. Delayed, `func` runs on the fencing thread once this fence and
    /// every fence before it have retired: each forced wait then waits for the host GPU (Ocarina
    /// of Time makes about 70 a second).
    static bool ForcedWaitDelays() {
        static const bool on = [] {
            const char* const value = std::getenv("EDEN_NX2_FORCED_FENCE_WAIT");
            return value != nullptr && value[0] == '1';
        }();
        return on;
    }

    std::optional<u32> SignalFenceImpl(std::function<void()>&& func, bool forced_wait) {
        Nx2Profile::Scope profile_scope{Nx2Profile::Zone::Fence};
        VideoCommon::GpuCensus::Scope census_scope{VideoCommon::GpuCensus::Key::FenceSignals,
                                                   VideoCommon::GpuCensus::Key::FenceSignalNs};
        // A stubbed or immediate fence runs `func` now, before the work recorded so far is
        // submitted: the leases that work installed must already hold on every vCPU, or a guest
        // that saw the fence writes bytes the work still reads through a stale TLB entry (SDR I3).
        rasterizer.AcknowledgeDirectLeases();
        const bool delay_fence = forced_wait || (Settings::IsGPUFenceBehaviorDefault() ? Settings::IsGPULevelHigh() : Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate());
        if constexpr (!can_async_check) {
            TryReleasePendingFences<false>();
        }
        auto [should_flush, committed_flushes] = CommitCacheFlushes();
        if (!delay_fence && committed_flushes == 0 && SkipEmptyFence()) {
            Nx2Profile::Scope skipped_scope{Nx2Profile::Zone::FenceSkipped};
            Nx2Perf::Add(Nx2Perf::Counter::FencesStubbed);
            last_fence_real = false;
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            func();
            rasterizer.InvalidateGPUCache();
            return std::nullopt;
        }
        skipped_fences = 0;
        should_flush |= query_cache.HasUncommittedFlushes();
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
            if constexpr (requires { query_cache.NoteFenceCommitted(); }) {
                query_cache.NoteFenceCommitted();
            }
        }
        pending_flushes.push_back(committed_flushes);
        QueueFence(new_fence);
        if (!delay_fence) {
            gpu.BeginAsyncGuestWrite();
            SCOPE_EXIT { gpu.EndAsyncGuestWrite(); };
            func();
        }
        fences.push(std::move(new_fence));
        if (should_flush) {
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
        rasterizer.AcknowledgeDirectLeases();
        syncpoint_manager.IncrementGuest(value, true);
        std::function<void()> func([this, value] { syncpoint_manager.IncrementHost(value, true); });
        SignalFence(std::move(func));
    }

    void WaitPendingFences([[maybe_unused]] bool force) {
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
            SignalFenceImpl(std::move(func), ForcedWaitDelays());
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
            {
                std::unique_lock lock(guard);
                take_front();
                while (batch.size() < MaxBatch && !fences.empty() &&
                       (fences.front()->IsStubbed() || IsFenceSignaled(fences.front()))) {
                    take_front();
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
            // EDEN_NX2_HANDOFF_STATS: the pops' holds are the fence's in the lock waits.
            const bool handoff_stats = VideoCommon::Nx2Perf::HandoffStats();
            if (texture_pops != 0) {
                std::scoped_lock lock{texture_cache.mutex};
                if (handoff_stats) [[unlikely]] {
                    texture_cache.mutex.SetHolderTag(true);
                }
                for (size_t i = 0; i < texture_pops; ++i) {
                    texture_cache.PopAsyncFlushes();
                }
                if (handoff_stats) [[unlikely]] {
                    texture_cache.mutex.SetHolderTag(false);
                }
            }
            if (buffer_pops != 0) {
                std::scoped_lock lock{buffer_cache.mutex};
                // The download census: this hold, and the waits for the mutex it causes.
                const bool census = VideoCommon::GpuCensus::On() || handoff_stats;
                if (census) [[unlikely]] {
                    buffer_cache.mutex.SetHolderTag(true);
                }
                {
                    using VideoCommon::GpuCensus::Key;
                    VideoCommon::GpuCensus::Scope hold{Key::FenceHolds, Key::FenceHoldNs};
                    for (size_t i = 0; i < buffer_pops; ++i) {
                        buffer_cache.PopAsyncFlushes();
                    }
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
                Tegra::UpCensus::FenceReleased(!released.fence->IsStubbed(), census_real_released);
                if constexpr (requires { query_cache.NoteFenceReleased(); }) {
                    query_cache.NoteFenceReleased();
                }
            }
            Common::FrameTimeline::Record(Common::FrameTimeline::Ev::FenceReleased, batch.size());
            // The operations wrote releases (and flushed data) channels may be suspended on.
            Tegra::Nx2SemaphoreWaiters::Get().Wake();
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
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        return texture_cache.ShouldWaitAsyncFlushes() || buffer_cache.ShouldWaitAsyncFlushes() ||
               query_cache.ShouldWaitAsyncFlushes();
    }

    static constexpr u8 TextureFlushes = 1;
    static constexpr u8 BufferFlushes = 2;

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
            std::scoped_lock lock{buffer_cache.mutex};
            if (buffer_cache.HasUncommittedFlushes()) {
                buffer_cache.CommitAsyncFlushes();
                flushes.should_flush = true;
                flushes.committed |= BufferFlushes;
            }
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
    std::deque<u8> pending_flushes; ///< Per fence: the caches that committed downloads
    u32 skipped_fences{}; ///< Empty fences skipped since the last one made (GPU thread only)
    bool last_fence_real{}; ///< The last SignalFence made a fence the host GPU must pass
    /// EDEN_NX2_UPCENSUS: such fences made (GPU thread) and released (fencing thread).
    u32 census_real_made{};
    std::atomic<u32> census_real_released{};

    std::mutex guard;
    std::mutex ring_guard;
    std::mutex uncommitted_guard; ///< Guards uncommitted_operations
    std::condition_variable cv;

    std::mutex forced_guard;
    std::condition_variable forced_cv;
    bool worker_stopped{}; // forced_guard; independent of the pending operations
    std::jthread fence_thread;

    DelayedDestructionRing<TFence, 8> delayed_destruction_ring;
};

} // namespace VideoCommon
