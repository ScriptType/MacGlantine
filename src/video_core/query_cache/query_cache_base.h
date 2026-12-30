// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include "common/container/unordered_map.h"
#include <utility>
#include <vector>

#include "common/assert.h"
#include "common/bit_field.h"
#include "common/common_types.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/query_cache/query_base.h"
#include "video_core/query_cache/types.h"

namespace VideoCore {
class RasterizerInterface;
}

namespace Tegra {
class GPU;
class MemoryManager;
}

namespace VideoCommon {

struct LookupData {
    VAddr address;
    QueryBase* found_query;
};

template <typename Traits>
class QueryCacheBase : public VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
    using RuntimeType = typename Traits::RuntimeType;

public:
    union QueryLocation {
        BitField<27, 5, u32> stream_id;
        BitField<0, 27, u32> query_id;
        u32 raw;

        std::pair<size_t, size_t> unpack() const {
            return {static_cast<size_t>(stream_id.Value()), static_cast<size_t>(query_id.Value())};
        }
    };

    explicit QueryCacheBase(Tegra::GPU& gpu, VideoCore::RasterizerInterface& rasterizer_,
                            Tegra::MaxwellDeviceMemoryManager& device_memory_,
                            RuntimeType& runtime_);

    ~QueryCacheBase();

    void InvalidateRegion(VAddr addr, std::size_t size) {
        IterateCache<true>(addr, size,
                           [this](QueryLocation location) { InvalidateQuery(location); });
    }

    void FlushRegion(VAddr addr, std::size_t size) {
        bool result = false;
        std::vector<std::function<void()>> after;
        IterateCache<false>(addr, size, [this, &result, &after](QueryLocation location) {
            result |= SemiFlushQueryDirty(location, after);
            return result;
        });
        for (auto& store : after) store();
        if (result) {
            Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::Query};
            RequestGuestHostSync();
        }
    }

    static u64 BuildMask(std::span<const QueryType> types) {
        u64 mask = 0;
        for (auto query_type : types) {
            mask |= 1ULL << (static_cast<u64>(query_type));
        }
        return mask;
    }

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr addr, size_t size) {
        bool result = false;
        IterateCache<false>(addr, size, [this, &result](QueryLocation location) {
            result |= IsQueryDirty(location);
            return result;
        });
        return result;
    }

    /// Perf counters (TryTransferGpuOwnership's refusal): whether every query IsRegionGpuModified
    /// finds in the region has its final value on the CPU already (IsFinalValueSynced: only its
    /// guest write is missing), none still needing the host.
    [[nodiscard]] bool UnsyncedQueriesFinal(VAddr addr, size_t size);

    /// Early query read: whether a query in the region has its final value on the CPU
    /// but not yet in guest memory (the ordered flush writes it). Any thread.
    [[nodiscard]] bool AnyQueryFinalUnwritten(VAddr addr, size_t size);

    /// Early query read: the fences still to write report values into
    /// [addr, addr + size) (device addresses), for a guest CPU read fault on any thread.
    struct ReportFences {
        bool unfenced{};          ///< One may be in no fence made yet (or unsure)
        u32 count{};              ///< Distinct fences of the newest reports per slot (seqs)
        std::array<u32, 16> seqs; ///< ... at most this many (more: unfenced is set)
        /// A slot also holds older pending reports: in any fence up to this one (the registry
        /// keeps a slot's newest fence and the one before it only).
        std::optional<u32> older_upto;
    };
    ReportFences FindReportFences(DAddr addr, u64 size);

    void CounterEnable(QueryType counter_type, bool is_enabled);

    void CounterReset(QueryType counter_type);

    /// StreamerInterface::HasActiveCounter of the counter's streamer.
    bool CounterActive(QueryType counter_type) const;

    void CounterClose(QueryType counter_type);

    /// StreamerInterface::AddPhantomSamples of the counter's streamer.
    void CounterAddPhantom(QueryType counter_type, u64 count, bool additive);

    void CounterReport(GPUVAddr addr, QueryType counter_type, QueryPropertiesFlags flags,
                       u32 payload, u32 subreport);

    void NotifyWFI();

    bool AccelerateHostConditionalRendering(bool supported = true);

    /// The payload of the newest semaphore release to cpu_addr that the GPU processed but whose
    /// guest write still waits for the host GPU to finish the work before it (fences, and every
    /// release in accurate GPU mode).
    std::optional<u32> PendingRelease(DAddr cpu_addr);
    /// RasterizerInterface::EnterRelease / LeaveRelease (when the entry goes: OwedRelease).
    void EnterRelease(DAddr cpu_addr, u32 value);
    void LeaveRelease(DAddr cpu_addr, u32 value);

    // Async downloads
    void CommitAsyncFlushes();

    bool HasUncommittedFlushes() const;

    /// Whether a new fence has queries to flush or host writes to sync for this cache.
    bool HasPendingFenceWork() const;

    bool ShouldWaitAsyncFlushes();

    void PopAsyncFlushes();

    void NotifySegment(bool resume);

    /// Report values still to be written into guest memory a read covers (FindPendingReportWrites).
    struct PendingReportRead {
        bool overlap{};               ///< A report write still to land covers part of the range
        bool unfenced{};              ///< One of them was recorded since the last fence made
        std::optional<u32> wait_seq;  ///< The newest fence made whose operations write there
        u64 report_ns{};              ///< steady_clock ns when that report was recorded
    };

    /// Before the GPU's command processor reads guest memory at record time (MME DMA reads):
    /// report values reach guest memory in their fence's operations, after the host GPU ran the
    /// work. Finds the newest fence still to write a value into [addr, addr + size) of `memory`.
    /// A report recorded since the last fence has no value a wait could bring (it would take a
    /// fence and a submit): the read waits for the older reports to the slot instead. Called on
    /// the thread that records reports (or with it drained, GpuSplit).
    PendingReportRead FindPendingReportWrites(Tegra::MemoryManager& memory, GPUVAddr addr,
                                              u64 size);

    /// A report value the CPU still has to write lands in device [addr, addr + size): one with a
    /// fence not released yet whose value the GPU did not copy into guest memory in stream
    /// (IsDirectWritten). The thread that records reports; its lock is a leaf.
    [[nodiscard]] bool CpuReportPending(DAddr addr, u64 size);

    /// FenceManager, for the fence made now: the CPU writes one of its reports into bytes a draw
    /// may still have to read through a direct window, or an older direct GPU write still has to
    /// write. The host GPU must pass that fence.
    [[nodiscard]] bool TakeReportOverGpuWork() noexcept {
        return std::exchange(report_over_gpu_work, false);
    }
    [[nodiscard]] bool ReportOverGpuWorkDue() const noexcept {
        return report_over_gpu_work;
    }

    /// FenceManager, under its uncommitted_guard: the sequence number the next fence made gets
    /// (the fence that runs the operations queued now) / a fence took the operations queued.
    u32 FencesCommitted() const noexcept {
        return fences_committed.load(std::memory_order_relaxed);
    }
    void NoteFenceCommitted() noexcept {
        // Its tick is not known until NoteFenceQueued: a reader on another thread
        // (early query read) must not take the slot's old tick for it.
        const u32 seq = fences_committed.load(std::memory_order_relaxed);
        fence_ticks[seq % fence_ticks.size()].store(FenceTickUnknown, std::memory_order_relaxed);
        fences_committed.fetch_add(1, std::memory_order_release);
    }
    /// FenceTick of a fence made but not queued yet (only seen off the thread that makes fences).
    static constexpr u64 FenceTickUnknown = ~u64{0};
    /// FenceManager, right after NoteFenceCommitted: that fence waits for host GPU tick `tick`
    /// (0: stubbed, released without waiting).
    void NoteFenceQueued(u64 tick) noexcept {
        const u32 seq = fences_committed.load(std::memory_order_relaxed) - 1;
        fence_ticks[seq % fence_ticks.size()].store(tick, std::memory_order_relaxed);
    }
    /// The fencing thread ran the operations of the oldest fence not released yet.
    void NoteFenceReleased() noexcept {
        const u32 seq = fences_released.load(std::memory_order_relaxed);
        release_ns[seq % release_ns.size()].store(SteadyNs(), std::memory_order_relaxed);
        fences_released.fetch_add(1, std::memory_order_seq_cst);
        if (release_waiters.load(std::memory_order_seq_cst) != 0) {
            { std::scoped_lock lock{release_mutex}; }
            release_cv.notify_all();
        }
    }

    u32 FencesReleased() const noexcept {
        return fences_released.load(std::memory_order_acquire);
    }
    bool FenceReleased(u32 seq) const noexcept {
        return !SeqPending(seq, fences_released.load(std::memory_order_acquire));
    }
    /// The host GPU tick fence `seq` waits for (0: stubbed, or too old to be remembered).
    u64 FenceTick(u32 seq) const noexcept {
        if (static_cast<s32>(FencesCommitted() - seq) >= static_cast<s32>(fence_ticks.size())) {
            return 0;
        }
        return fence_ticks[seq % fence_ticks.size()].load(std::memory_order_relaxed);
    }
    /// steady_clock ns when fence `seq` was released. @pre FenceReleased(seq), recently
    u64 FenceReleaseNs(u32 seq) const noexcept {
        return release_ns[seq % release_ns.size()].load(std::memory_order_relaxed);
    }
    /// Blocks until fence `seq` is released or `deadline` passes (false).
    bool WaitFenceReleased(u32 seq, std::chrono::steady_clock::time_point deadline) {
        const auto released = [this, seq] {
            return !SeqPending(seq, fences_released.load(std::memory_order_seq_cst));
        };
        if (released()) {
            return true;
        }
        release_waiters.fetch_add(1, std::memory_order_seq_cst);
        bool result;
        {
            std::unique_lock lock{release_mutex};
            result = release_cv.wait_until(lock, deadline, released);
        }
        release_waiters.fetch_sub(1, std::memory_order_relaxed);
        return result;
    }

    static u64 SteadyNs() noexcept {
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count());
    }

    void BindToChannel(s32 id) override;

protected:
    template <bool remove_from_cache, typename Func>
    void IterateCache(VAddr addr, std::size_t size, Func&& func) {
        std::scoped_lock lock(cache_mutex);
        IterateCacheLocked<remove_from_cache>(addr, size, std::forward<Func>(func));
    }

    /// @pre cache_mutex is locked
    template <bool remove_from_cache, typename Func>
    void IterateCacheLocked(VAddr addr, std::size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result<Func, QueryLocation>, bool>;
        const u64 addr_begin = addr;
        const u64 addr_end = addr_begin + size;

        // Pages outside the ones queries were ever cached in have none.
        const u64 page_begin = (std::max)(addr_begin >> Core::DEVICE_PAGEBITS, lowest_query_page);
        const u64 page_end = (std::min)(addr_end >> Core::DEVICE_PAGEBITS, highest_query_page);
        for (u64 page = page_begin; page <= page_end; ++page) {
            const u64 page_start = page << Core::DEVICE_PAGEBITS;
            // A report's guest slot: 16 bytes with a timestamp, else 8 (the cached copy can hold
            // a 64-bit value). Guest-write invalidations are byte-exact
            // (exact guest-write invalidations): a write to the slot's upper half must still hit it.
            // A store drops a report by the bytes it writes: 16, else 4 (StoreReport).
            const auto in_range = [this, page_start, addr_begin, addr_end](
                                      const u32 query_location, QueryLocation location) {
                const u64 cache_begin = page_start + query_location;
                if (!(cache_begin < addr_end && addr_begin < cache_begin + 16)) {
                    return false;
                }
                if (addr_begin < cache_begin + (remove_from_cache ? 4 : 8)) {
                    return true;
                }
                return QueryHasTimestamp(location);
            };
            const auto& it = cached_queries.find(page);
            if (it == std::end(cached_queries)) {
                continue;
            }
            auto& contents = it->second;
            for (auto& query : contents) {
                [[maybe_unused]] QueryBase* left = nullptr;
                if constexpr (remove_from_cache) {
                    const u64 slot = page_start + query.first;
                    if (slot < addr_end && addr_begin < slot + 16) {
                        left = InvalidateOlder(query.second, slot, addr_begin, addr_end);
                    }
                }
                if (!in_range(query.first, query.second)) {
                    continue;
                }
                if constexpr (RETURNS_BOOL) {
                    if (func(query.second)) {
                        return;
                    }
                } else {
                    func(query.second);
                }
                if constexpr (remove_from_cache) {
                    if (left != nullptr) [[unlikely]] {
                        query.second = NameOlder(left);
                    }
                }
            }
            if constexpr (remove_from_cache) {
                const auto in_range2 = [&](const std::pair<u32, QueryLocation>& pair) {
                    return in_range(pair.first, pair.second);
                };
                erase_if(contents, in_range2);
                if (contents.empty()) {
                    inval_query_pages.Unmark(page_start, Core::DEVICE_PAGESIZE,
                                             [](u64) { return false; });
                }
            }
        }
    }

    using ContentCache = ::Common::unordered_map<u64, ::Common::unordered_map<u32, QueryLocation>>;

    void InvalidateQuery(QueryLocation location);
    /// A store over [begin, end): the reports to `slot` before `newest`, which the cache does not
    /// name any more. Each that still waits for its fence would land over the store. Returns the
    /// newest one the store has no byte of (null: none).
    QueryBase* InvalidateOlder(QueryLocation newest, u64 slot, u64 begin, u64 end);
    /// `left` (InvalidateOlder) is its slot's newest report now: the ones after it are dropped. A
    /// later store has to find it.
    QueryLocation NameOlder(QueryBase* left);
    /// The query writes a timestamp after its value (a 16-byte guest slot). @pre cache_mutex
    bool QueryHasTimestamp(QueryLocation location);
    bool IsQueryDirty(QueryLocation location);
    bool SemiFlushQueryDirty(QueryLocation location, std::vector<std::function<void()>>& after);
    void RequestGuestHostSync();
    void UnregisterPending();

    ::Common::unordered_map<u64, ::Common::unordered_map<u32, QueryLocation>> cached_queries;
    std::mutex cache_mutex;
    /// The pages cached_queries holds queries in (under cache_mutex), and
    /// every page a report write was registered for (never cleared).
    InvalSkip::PageFlags inval_query_pages{InvalSkip::QueryBit};
    InvalSkip::PageFlags inval_report_pages{InvalSkip::ReportBit};
    /// Bounds of the cached_queries pages (never removed), under cache_mutex.
    u64 lowest_query_page = ~u64{0};
    u64 highest_query_page = 0;

    /// Releases not written to guest memory yet (PendingRelease). Written on the GPU thread,
    /// erased by the fence that writes them. With EDEN_NX2_HELD_DONE the last write to come
    /// erases: a word can go down and come back to a value still on its way
    /// (formal-v3/few-down.txt). Without it any write of the entry's value does.
    struct OwedRelease {
        u32 value{};  ///< the newest
        u32 writes{}; ///< to come, one LeaveRelease each, also if refused; asked with the switch on
        const u8* host{}; ///< the memory it is for: mapped to other memory since, the address has no value to come
    };
    void AddRelease(DAddr cpu_addr, u32 value);
#ifdef NX2_COH_DIAG
    VideoCore::ReleaseTicket release_ticket{}; ///< Of the release being held (HoldRelease). Recording thread
#endif
    ::Common::unordered_map<DAddr, OwedRelease> pending_releases;
    std::mutex pending_releases_mutex;

    /// Whether fence `seq` is not past `count` (fences made, or released) yet.
    static bool SeqPending(u32 seq, u32 count) noexcept {
        return static_cast<s32>(seq - count) >= 0;
    }

    /// CounterReport: the operation writing `extent` bytes at `addr` went into fence `seq`;
    /// `location` is the report's query in cached_queries (NoReportLocation: not registered).
    /// Queued in report_write_batch, not taken into report_writes under its lock now (the
    /// prefilters move at once).
    void RegisterReportWrite(DAddr addr, u32 extent, u32 seq, u32 location);
    /// EDEN_NX2_HELD_DONE: a release whose write waits for its fence (LandRelease). No query
    /// record: nothing frees, reads early or cancels it.
    void HoldRelease(DAddr cpu_addr, u32 payload, bool has_timestamp, u64 seq);
    /// Its landing, on the fencing thread. Not a guest write of its own: the release was emitted.
    void LandRelease(DAddr cpu_addr, u32 payload, std::span<const u8> bytes, u64 id, u64 place);

    /// How a host conditional compare can read the u64 at `addr` (AccelerateHostConditionalRendering).
    enum class ReportOperand {
        Landed,   ///< No report value still to land there: guest memory holds it
        InStream, ///< The only one still to land is a samples value already copied into the
                  ///< cache buffer by the host GPU, in stream (PresyncWrites/SyncWrites)
        Unknown,  ///< Anything else: the CPU must wait for it
    };
    ReportOperand ClassifyReportOperand(DAddr addr);

    /// Fences made / released (operations run), in order: a fence's sequence number is
    /// fences_committed when it was made. The fencing thread releases them in that order.
    std::atomic<u32> fences_committed{};
    std::atomic<u32> fences_released{};
    std::array<std::atomic<u64>, 256> fence_ticks{}; ///< By sequence number (NoteFenceQueued)
    std::array<std::atomic<u64>, 256> release_ns{};  ///< By sequence number (NoteFenceReleased)
    std::atomic<u32> release_waiters{};
    std::mutex release_mutex;
    std::condition_variable release_cv;

    /// Report values still to be written, by slot address: written by their fence's operation.
    /// Immutable once registered (the queries themselves are changed by the fencing thread).
    struct ReportWrite {
        u32 seq;       ///< Fence of the newest report to the slot
        u32 prev_seq;  ///< Fence of the report before it with another fence (seq: none)
        u32 extent;    ///< Bytes the pending reports write, at most (16 with a timestamp, 4 without)
        u32 newest_extent; ///< Bytes the newest report writes
        u32 location;  ///< QueryLocation raw of the newest report (NoReportLocation: none)
        u64 report_ns; ///< When the newest report was recorded (steady_clock ns; 0 unless
                       ///< the perf counters are on: only their occlusion wait log reads it)
    };
    static constexpr u32 NoReportLocation = ~u32{0};
    static constexpr u32 MaxReportExtent = 16;
    bool report_over_gpu_work{}; ///< TakeReportOverGpuWork (recording thread)
    std::map<DAddr, ReportWrite> report_writes;          ///< Under report_writes_mutex
    std::deque<std::pair<DAddr, u32>> report_write_order; ///< Registrations in fence order
    std::mutex report_writes_mutex;

    /// Registrations not yet in report_writes, in fence order. Touched only
    /// by the thread that records reports (or with it drained), as the streamers are: it takes
    /// them in under report_writes_mutex before it reads report_writes itself, before any other
    /// registration, at each fence (CommitAsyncFlushes) and every ReportWriteBatchSize.
    struct ReportWriteEntry {
        DAddr addr;
        u32 extent;
        u32 seq;
        u32 location;
        u64 report_ns;
    };
    static constexpr size_t ReportWriteBatchSize = 64;
    std::vector<ReportWriteEntry> report_write_batch;
    /// report_writes nodes of released fences kept for new slots (no heap
    /// allocation per registration), under report_writes_mutex.
    std::vector<typename std::map<DAddr, ReportWrite>::node_type> spare_report_nodes;
    static constexpr size_t MaxSpareReportNodes = 4096;
    /// Perf trigger: report_ns read once per back thread entry batch
    /// (Nx2Perf::t_entry_batch) and fence made, not per report. Recording thread only.
    u64 report_ns_key = ~u64{0};
    u64 report_ns_value = 0;

    /// @pre report_writes_mutex is locked
    void EraseReleasedReportWritesLocked(u32 released);
    void InsertReportWriteLocked(const ReportWriteEntry& entry);
    void ApplyReportWriteBatchLocked();
    /// The lock-free prefilters for a registration (only ever moved forward).
    void StoreReportPrefilters(DAddr addr, u32 extent, u32 seq);
    /// Lock-free prefilter for reads: the newest fence registered, overall and by hashed page
    /// (only ever moved forward). A read whose pages hold no fence not yet released takes no lock.
    std::atomic<u32> newest_report_seq{};
    std::array<std::atomic<u32>, 256> report_page_seq{};
    static size_t ReportPageBucket(u64 page) noexcept {
        return static_cast<size_t>((page ^ (page >> 8)) & 0xff);
    }

    struct QueryCacheBaseImpl;
    friend struct QueryCacheBaseImpl;
    friend RuntimeType;

    std::unique_ptr<QueryCacheBaseImpl> impl;
};

} // namespace VideoCommon
