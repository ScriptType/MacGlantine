// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <tuple>
#include "core/memory.h"
#include "common/container/unordered_map.h"
#include <utility>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/query_cache/bank_base.h"
#include "video_core/query_cache/query_base.h"
#include "video_core/query_cache/query_cache_base.h"
#include "video_core/query_cache/query_stream.h"
#include "video_core/query_cache/types.h"

namespace VideoCommon {

using Maxwell = Tegra::Engines::Maxwell3D;

struct SyncValuesStruct {
    VAddr address;
    u64 value;
    u64 size;
    size_t query{};     ///< The streamer's query
    bool timestamp{};   ///< The query has a timestamp (after the 8-byte value)
    bool direct{};      ///< Set by SyncValues: copied into direct memory, timestamp and all

    static constexpr bool GeneratesBaseBuffer = true;
};

template <typename Traits>
class GuestStreamer : public SimpleStreamer<GuestQuery> {
public:
    using RuntimeType = typename Traits::RuntimeType;

    GuestStreamer(size_t id_, RuntimeType& runtime_)
        : SimpleStreamer<GuestQuery>(id_), runtime{runtime_} {}

    virtual ~GuestStreamer() = default;

    size_t WriteCounter(VAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport = std::nullopt) override {
        auto new_id = BuildQuery(has_timestamp, address, static_cast<u64>(value));
        pending_sync.push_back(new_id);
        return new_id;
    }

    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    void SyncWrites() override {
        if (pending_sync.empty()) {
            return;
        }
        std::vector<SyncValuesStruct> sync_values;
        sync_values.reserve(pending_sync.size());
        for (size_t pending_id : pending_sync) {
            auto& query = slot_queries[pending_id];
            // A direct release was written by the GPU already (CounterReport): no second copy.
            if (True(query.flags & QueryFlagBits::IsRewritten) ||
                True(query.flags & QueryFlagBits::IsInvalidated) ||
                True(query.flags & QueryFlagBits::IsDirectWritten)) {
                continue;
            }
            query.SetFlags(QueryFlagBits::IsHostSynced);
            sync_values.emplace_back(SyncValuesStruct{
                .address = query.guest_address,
                .value = query.value,
                .size = static_cast<u64>(True(query.flags & QueryFlagBits::HasTimestamp) ? 8 : 4),
                .query = pending_id,
                .timestamp = True(query.flags & QueryFlagBits::HasTimestamp)});
        }
        pending_sync.clear();
        if (sync_values.size() > 0) {
            runtime.template SyncValues<SyncValuesStruct>(sync_values);
            for (const SyncValuesStruct& value : sync_values) {
                if (value.direct) {
                    slot_queries[value.query].SetFlags(QueryFlagBits::IsDirectWritten);
                }
            }
        }
    }

private:
    RuntimeType& runtime;
    std::deque<size_t> pending_sync;
};

template <typename Traits>
class StubStreamer : public GuestStreamer<Traits> {
public:
    using RuntimeType = typename Traits::RuntimeType;

    StubStreamer(size_t id_, RuntimeType& runtime_, u32 stub_value_)
        : GuestStreamer<Traits>(id_, runtime_), stub_value{stub_value_} {}

    ~StubStreamer() override = default;

    size_t WriteCounter(VAddr address, bool has_timestamp, [[maybe_unused]] u32 value,
                        std::optional<u32> subreport = std::nullopt) override {
        size_t new_id =
            GuestStreamer<Traits>::WriteCounter(address, has_timestamp, stub_value, subreport);
        return new_id;
    }

private:
    u32 stub_value;
};

template <typename Traits>
struct QueryCacheBase<Traits>::QueryCacheBaseImpl {
    using RuntimeType = typename Traits::RuntimeType;

    QueryCacheBaseImpl(QueryCacheBase<Traits>* owner_, VideoCore::RasterizerInterface& rasterizer_,
                       Tegra::MaxwellDeviceMemoryManager& device_memory_, RuntimeType& runtime_,
                       Tegra::GPU& gpu_)
        : owner{owner_}, rasterizer{rasterizer_}, device_memory{device_memory_}, runtime{runtime_},
          gpu{gpu_} {
        streamer_mask = 0;
        for (size_t i = 0; i < static_cast<size_t>(QueryType::MaxQueryTypes); i++) {
            streamers[i] = runtime.GetStreamerInterface(static_cast<QueryType>(i));
            if (streamers[i]) {
                streamer_mask |= 1ULL << streamers[i]->GetId();
            }
        }
    }

    template <typename Func>
    void ForEachStreamerIn(u64 mask, Func&& func) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result<Func, StreamerInterface*>, bool>;
        while (mask != 0) {
            size_t position = std::countr_zero(mask);
            mask &= ~(1ULL << position);
            if constexpr (RETURNS_BOOL) {
                if (func(streamers[position])) {
                    return;
                }
            } else {
                func(streamers[position]);
            }
        }
    }

    template <typename Func>
    void ForEachStreamer(Func&& func) {
        ForEachStreamerIn(streamer_mask, func);
    }

    QueryBase* ObtainQuery(QueryCacheBase<Traits>::QueryLocation location) {
        size_t which_stream = location.stream_id.Value();
        auto* streamer = streamers[which_stream];
        if (!streamer) {
            return nullptr;
        }
        return streamer->GetQuery(location.query_id.Value());
    }

    /// CounterReport's operation (run by the fence that takes it): the report's value, with its
    /// timestamp, into guest memory.
    /// `release` (0: none): a semaphore release, the mirror's copy of one (ReleaseMirrored) or a
    /// direct one, to `gpu_addr` (EDEN_NX2_SEM_MIRROR, Tegra::Nx2MirrorShadow).
    void WriteReport(StreamerInterface* streamer, QueryBase* query_base,
                     QueryCacheBase<Traits>::QueryLocation query_location, u8* pointer,
                     u8* pointer_timestamp, DAddr cpu_addr, bool is_synced, u8 release = 0,
                     GPUVAddr gpu_addr = 0) {
        if (True(query_base->flags & QueryFlagBits::IsInvalidated)) {
            if (!is_synced) [[likely]] {
                pending_unregister.push_back(query_location);
            }
            return;
        }
        if (False(query_base->flags & QueryFlagBits::IsFinalValueSynced)) [[unlikely]] {
            LOG_ERROR(HW_GPU,
                      "Query report value not synchronized. Consider increasing GPU accuracy.");
            if (!is_synced) [[likely]] {
                pending_unregister.push_back(query_location);
            }
            return;
        }
        query_base->value += streamer->GetAmendValue();
        streamer->SetAccumulationValue(query_base->value);
        // Phantom samples count for the guest only, never in the carried count.
        const u64 reported = query_base->value + query_base->phantom;
        // Its value (and timestamp) already went into direct memory on the GPU timeline: a CPU
        // write now could land after a newer GPU-written one.
        if (release == ReleaseMirrored && Tegra::Nx2MirrorShadow::Get().Diverts(cpu_addr)) {
            // A word with direct releases of its own: the mirrored value is for GPU acquires only.
            u32 guest;
            std::memcpy(&guest, pointer, sizeof(guest));
            Tegra::Nx2MirrorShadow::Get().Set(cpu_addr, static_cast<u32>(reported), guest);
            Tegra::UpCensus::Add(Tegra::UpCensus::C::SemShadowed);
        } else if (True(query_base->flags & QueryFlagBits::IsDirectWritten) ||
            (True(query_base->flags & QueryFlagBits::IsRewritten) &&
             Nx2Direct::Pages::AnyIn(cpu_addr, 8))) {
            // Nothing to write (a newer report to the address writes it).
        } else if (True(query_base->flags & QueryFlagBits::HasTimestamp)) {
            u64 timestamp = gpu.GetTicks();
            Common::Nx2Direct::DeviceWriteScope guard{cpu_addr, 16};
            if (!guard) [[unlikely]] {
                return;
            }
            Core::Memory::BackingWriteScope backing_write;
            std::memcpy(pointer_timestamp, &timestamp, sizeof(timestamp));
            std::memcpy(pointer, &reported, sizeof(reported));
        } else {
            u32 value = static_cast<u32>(reported);
            Common::Nx2Direct::DeviceWriteScope guard{cpu_addr, sizeof(value)};
            if (!guard) [[unlikely]] {
                return;
            }
            Core::Memory::BackingWriteScope backing_write;
            std::memcpy(pointer, &value, sizeof(value));
        }
        if (release == ReleaseDirect) {
            Tegra::Nx2MirrorShadow::Get().NoteDirectRelease(cpu_addr, gpu_addr,
                                                            static_cast<u32>(reported));
        }
        Tegra::Nx2SemaphoreWaiters::Get().OnWrite(cpu_addr, static_cast<u32>(reported),
                                                  VideoCommon::Nx2Perf::SemRelease::FenceReport);
        if (!is_synced) [[likely]] {
            pending_unregister.push_back(query_location);
        }
    }

    /// A report operation's arguments, so its std::function holds two
    /// pointers (libc++ keeps up to 16 bytes inline: no heap allocation per report). The
    /// recording thread takes one; the thread that runs the operation gives it back.
    struct ReportOp {
        StreamerInterface* streamer;
        QueryBase* query;
        u8* pointer;
        u8* pointer_timestamp;
        DAddr cpu_addr;
        QueryCacheBase<Traits>::QueryLocation location;
        u32 payload;
        bool is_synced;
        bool release; ///< Then drop the pending_releases entry of cpu_addr if still `payload`
        u8 mirror_release; ///< ReleaseDirect / ReleaseMirrored with EDEN_NX2_SEM_MIRROR, else 0
        GPUVAddr gpu_addr;
        ReportOp* next;
    };
    static constexpr u8 ReleaseDirect = 1;
    static constexpr u8 ReleaseMirrored = 2;
    /// Recording thread: a free ReportOp (the ones given back since are taken all at once: one
    /// taker, so no ABA).
    ReportOp* AcquireReportOp() {
        if (free_report_ops == nullptr) {
            free_report_ops = returned_report_ops.exchange(nullptr, std::memory_order_acquire);
        }
        if (free_report_ops == nullptr) {
            return &report_op_storage.emplace_back();
        }
        ReportOp* const op = free_report_ops;
        free_report_ops = op->next;
        return op;
    }
    /// Recording thread: a ReportOp whose operation is never queued.
    void RecycleReportOp(ReportOp* op) {
        op->next = free_report_ops;
        free_report_ops = op;
    }
    /// Any thread, after the operation ran.
    void ReleaseReportOp(ReportOp* op) {
        ReportOp* head = returned_report_ops.load(std::memory_order_relaxed);
        do {
            op->next = head;
        } while (!returned_report_ops.compare_exchange_weak(head, op, std::memory_order_release,
                                                            std::memory_order_relaxed));
    }
    ReportOp* free_report_ops{};                  ///< Recording thread only
    std::atomic<ReportOp*> returned_report_ops{}; ///< Given back, not yet taken
    std::deque<ReportOp> report_op_storage;       ///< Recording thread only; owns every one

    QueryCacheBase<Traits>* owner;
    VideoCore::RasterizerInterface& rasterizer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    RuntimeType& runtime;
    Tegra::GPU& gpu;
    std::array<StreamerInterface*, static_cast<size_t>(QueryType::MaxQueryTypes)> streamers;
    u64 streamer_mask;
    std::mutex flush_guard;
    std::deque<u64> flushes_pending;
    std::vector<QueryCacheBase<Traits>::QueryLocation> pending_unregister;
};

template <typename Traits>
QueryCacheBase<Traits>::QueryCacheBase(Tegra::GPU& gpu_,
                                       VideoCore::RasterizerInterface& rasterizer_,
                                       Tegra::MaxwellDeviceMemoryManager& device_memory_,
                                       RuntimeType& runtime_)
    : cached_queries{} {
    impl = std::make_unique<QueryCacheBase<Traits>::QueryCacheBaseImpl>(
        this, rasterizer_, device_memory_, runtime_, gpu_);
    if constexpr (requires { runtime_.SetGpu(gpu_); }) {
        runtime_.SetGpu(gpu_); // timestamps of query values copied into direct memory
    }
}

template <typename Traits>
QueryCacheBase<Traits>::~QueryCacheBase() = default;

template <typename Traits>
void QueryCacheBase<Traits>::CounterEnable(QueryType counter_type, bool is_enabled) {
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNREACHABLE();
        return;
    }
    if (is_enabled) {
        streamer->StartCounter();
    } else {
        streamer->PauseCounter();
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterClose(QueryType counter_type) {
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNREACHABLE();
        return;
    }
    streamer->CloseCounter();
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterAddPhantom(QueryType counter_type, u64 count,
                                               bool additive) {
    if (StreamerInterface* streamer = impl->streamers[static_cast<size_t>(counter_type)]) {
        streamer->AddPhantomSamples(count, additive);
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterReset(QueryType counter_type) {
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNIMPLEMENTED();
        return;
    }
    streamer->ResetCounter();
}

template <typename Traits>
bool QueryCacheBase<Traits>::CounterActive(QueryType counter_type) const {
    const StreamerInterface* streamer = impl->streamers[static_cast<size_t>(counter_type)];
    return streamer != nullptr && streamer->HasActiveCounter();
}

template <typename Traits>
void QueryCacheBase<Traits>::BindToChannel(s32 id) {
    VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo>::BindToChannel(id);
    impl->runtime.Bind3DEngine(maxwell3d);
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterReport(GPUVAddr addr, QueryType counter_type,
                                           QueryPropertiesFlags flags, u32 payload, u32 subreport) {
    // report_packets, report_ns (perf trigger): each report and its time here, from the counter
    // register (no clock call).
    const u64 report_begin = Nx2Perf::enabled ? Nx2Perf::WakeStamp() : 0;
    SCOPE_EXIT {
        if (report_begin != 0) {
            Nx2Perf::Add(Nx2Perf::Counter::ReportPackets);
            Nx2Perf::Add(Nx2Perf::Counter::ReportNs,
                         Nx2Perf::WakeNs(Nx2Perf::WakeStamp() - report_begin));
        }
    };
    // Little work per report on the recording thread (the GPU back thread with GpuSplit; OoT's heavy view records ~2,600 reports
    // a frame):
    // - the operation's arguments go into a pooled ReportOp behind a two-pointer std::function,
    //   which libc++ keeps inline, and a pending release is dropped by that same operation: no
    //   heap allocation per report (report_writes reuses its nodes too, RegisterReportWrite);
    // - the report_writes registration is batched (report_write_batch): report_writes_mutex once
    //   per batch, not per report. A report then takes uncommitted_guard and cache_mutex (and a
    //   payload pending_releases_mutex), each alone and none nested, as before;
    // - with the perf trigger, report_ns (the occlusion read wait log's report age, nothing else
    //   reads it) is one clock read per back thread entry batch and fence, not per report: the
    //   age shown can be up to that batch older than the report.
    // Report values, their fences and the GPU ticks written as timestamps stay as they are: one
    // GetTicks per timestamp at the same point (a commpage read; the clock cost was report_ns).
    const bool has_timestamp = True(flags & QueryPropertiesFlags::HasTimeout);
    const bool is_fence = True(flags & QueryPropertiesFlags::IsAFence);
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (static const bool trace = std::getenv("EDEN_NX2_QUERY_TRACE") != nullptr;
        trace || (watch != 0 && (addr & ~GPUVAddr{0xf}) == watch)) {
        LOG_INFO(HW_GPU, "nx2 report addr={:#x} type={} flags={:#x} payload={:#x} as={} device={:#x}", addr,
                 static_cast<u32>(counter_type), static_cast<u32>(flags), payload, gpu_memory->GetID(),
                 gpu_memory->GpuToCpuAddress(addr).value_or(0));
    }
    size_t streamer_id = static_cast<size_t>(counter_type);
    auto* streamer = impl->streamers[streamer_id];
    if (streamer == nullptr) [[unlikely]] {
        // No host counter for this type: the guest reads 1 instead of a count.
        static constexpr std::array<const char*, static_cast<size_t>(QueryType::MaxQueryTypes)>
            type_names{"payload", "vertices_generated", "zpass_pixel_count32",
                       "primitives_generated", "alpha_beta_clocks", "vs_invocations",
                       "streaming_needed_minus_succeeded", "gs_invocations", "type8",
                       "gs_primitives_generated", "zcull0", "streaming_succeeded", "zcull1",
                       "streaming_needed", "zcull2", "clipper_invocations", "zcull3",
                       "clipper_primitives", "vtg_primitives_out", "ps_invocations", "type20",
                       "zpass_pixel_count64", "type22", "type23", "ieee_clean_color",
                       "ieee_clean_zeta", "streaming_byte_count", "tess_init_invocations",
                       "bounding_rectangle", "tess_invocations",
                       "total_streaming_needed_minus_succeeded", "tess_primitives_generated"};
        Nx2Diag::NoteKey(
            Nx2Diag::Counter::QueryPayloadSubstituted, streamer_id,
            [&] {
                return streamer_id < type_names.size() ? std::string{type_names[streamer_id]}
                                                       : fmt::format("type{}", streamer_id);
            },
            [&] {
                return fmt::format("query type {} has no host counter: payload 1 written at "
                                   "{:#x}", streamer_id, addr);
            });
        counter_type = QueryType::Payload;
        payload = 1U;
        streamer_id = static_cast<size_t>(counter_type);
        streamer = impl->streamers[streamer_id];
    }
    auto cpu_addr_opt = gpu_memory->GpuToCpuAddress(addr);
    if (!cpu_addr_opt) [[unlikely]] {
        Nx2Diag::Note(Nx2Diag::Counter::QueryReportUnmapped, [&] {
            return fmt::format("query report type {} to unmapped {:#x}: dropped",
                               static_cast<u32>(counter_type), addr);
        });
        return;
    }
    DAddr cpu_addr = *cpu_addr_opt;
    // EDEN_NX2_COH: the report is the guest write (not the semaphore mirror's synthetic copy)
    Coh::EmitReport(cpu_addr, has_timestamp, True(flags & QueryPropertiesFlags::Nx2Mirror));
    const size_t new_query_id = streamer->WriteCounter(cpu_addr, has_timestamp, payload, subreport);
    auto* query = streamer->GetQuery(new_query_id);
    if (is_fence) {
        query->SetFlags(QueryFlagBits::IsFence);
    }
    // EDEN_NX2_SEM_MIRROR: a release is the mirror's copy or a direct one (Nx2MirrorShadow).
    const u8 mirror_release =
        counter_type != QueryType::Payload || !Tegra::Nx2SemMirrorOn()
            ? u8{0}
            : True(flags & QueryPropertiesFlags::Nx2Mirror) ? QueryCacheBaseImpl::ReleaseMirrored
                                                            : QueryCacheBaseImpl::ReleaseDirect;
    // A mirrored release into a word with direct releases never reaches guest memory.
    const bool shadowed = mirror_release == QueryCacheBaseImpl::ReleaseMirrored &&
                          Tegra::Nx2MirrorShadow::Get().Diverts(cpu_addr);
    if (counter_type == QueryType::Payload && !shadowed) {
        // A release into direct guest memory: the GPU writes its value there in order with the
        // work around it (earlier work still reads the old one); the CPU writes no value.
        if constexpr (requires { impl->runtime.DirectWrite(cpu_addr, std::span<const u8>{}); }) {
            const std::array<u64, 2> words{payload, has_timestamp ? impl->gpu.GetTicks() : 0};
            if (impl->runtime.DirectWrite(cpu_addr,
                                          std::span{reinterpret_cast<const u8*>(words.data()),
                                                    has_timestamp ? 16U : 4U})) {
                query->SetFlags(QueryFlagBits::IsDirectWritten);
                // An older query to the address still to be synced must not land after this
                // (also when this one is never registered below: is_synced).
                std::scoped_lock lock(cache_mutex);
                if (const auto page = cached_queries.find(cpu_addr >> Core::DEVICE_PAGEBITS);
                    page != cached_queries.end()) {
                    if (const auto it = page->second.find(cpu_addr & Core::DEVICE_PAGEMASK);
                        it != page->second.end()) {
                        if (auto* old_query = impl->ObtainQuery(it->second)) {
                            old_query->SetFlags(QueryFlagBits::IsRewritten);
                        }
                    }
                }
            }
        }
    }
    QueryLocation query_location{};
    query_location.stream_id.Assign(static_cast<u32>(streamer_id));
    query_location.query_id.Assign(static_cast<u32>(new_query_id));
    const auto gen_caching_indexing = [](VAddr cur_addr) {
        return std::make_pair<u64, u32>(cur_addr >> Core::DEVICE_PAGEBITS,
                                        static_cast<u32>(cur_addr & Core::DEVICE_PAGEMASK));
    };
    u8* pointer = impl->device_memory.template GetPointer<u8>(cpu_addr);
    u8* pointer_timestamp = impl->device_memory.template GetPointer<u8>(cpu_addr + 8);
    bool is_synced = (Settings::IsGPUFenceBehaviorDefault() ? !Settings::IsGPULevelHigh() : !Settings::IsGPUFenceBehaviorBalanced() && !Settings::IsGPUFenceBehaviorAccurate()) && is_fence;
    typename QueryCacheBaseImpl::ReportOp* const fast_op = impl->AcquireReportOp();
    *fast_op = {streamer, query, pointer, pointer_timestamp, cpu_addr, query_location, payload,
                is_synced, false, mirror_release, addr, nullptr};
    auto run = [this, fast_op] {
        impl->WriteReport(fast_op->streamer, fast_op->query, fast_op->location, fast_op->pointer,
                          fast_op->pointer_timestamp, fast_op->cpu_addr, fast_op->is_synced,
                          fast_op->mirror_release, fast_op->gpu_addr);
        if (fast_op->release) {
            std::scoped_lock lock{pending_releases_mutex};
            if (const auto it = pending_releases.find(fast_op->cpu_addr);
                it != pending_releases.end() && it->second == fast_op->payload) {
                pending_releases.erase(it);
            }
        }
        impl->ReleaseReportOp(fast_op);
    };
    static_assert(sizeof(run) <= 2 * sizeof(void*), "kept inline by libc++'s std::function");
    std::function<void()> operation = std::move(run);
    if (counter_type == QueryType::Payload && (is_fence || Settings::IsGPULevelHigh())) {
        // Written later, from the fence: remembered until then for GPU acquires (PendingRelease).
        {
            std::scoped_lock lock{pending_releases_mutex};
            pending_releases.insert_or_assign(cpu_addr, payload);
        }
        fast_op->release = true;
    }
    // The fence whose operations write the value (none: written already). MME DMA reads of the
    // slot at record time wait for it (FindPendingReportWrites).
    std::optional<u32> write_seq;
    // A counter's fence report is queued as the others are, ahead of the fence's own operations:
    // SignalFence takes `operation` after CommitAsyncFlushes queued PresyncWrites' (the replica
    // carrying the count into amend_value), and the operation added the count twice. The fence
    // is made once the report is registered: its UnregisterPending frees the report.
    const bool fence_after = is_fence && counter_type != QueryType::Payload && !is_synced;
    if (is_fence && !fence_after) {
        write_seq = impl->rasterizer.SignalFence(std::move(operation));
    } else {
        if (!Settings::IsGPULevelHigh() && counter_type == QueryType::Payload) {
            // A direct release is written by the GPU, timestamp and all (above).
            const bool gpu_written = True(query->flags & QueryFlagBits::IsDirectWritten);
            if (!gpu_written) {
                // Published now, before the recorded work is submitted: as at a fence, the
                // leases that work installed hold on every vCPU first (SDR I3).
                impl->rasterizer.AcknowledgeDirectLeases();
            }
            if (shadowed) {
                u32 guest;
                std::memcpy(&guest, pointer, sizeof(guest));
                Tegra::Nx2MirrorShadow::Get().Set(cpu_addr, payload, guest);
                Tegra::UpCensus::Add(Tegra::UpCensus::C::SemShadowed);
            } else if (gpu_written) {
                // Nothing to write.
            } else if (has_timestamp) {
                u64 timestamp = impl->gpu.GetTicks();
                u64 value = static_cast<u64>(payload);
                Common::Nx2Direct::DeviceWriteScope guard{cpu_addr, 16};
                if (!guard) [[unlikely]] {
                    return;
                }
                Core::Memory::BackingWriteScope backing_write;
                std::memcpy(pointer_timestamp, &timestamp, sizeof(timestamp));
                std::memcpy(pointer, &value, sizeof(value));
            } else {
                Common::Nx2Direct::DeviceWriteScope guard{cpu_addr, sizeof(payload)};
                if (!guard) [[unlikely]] {
                    return;
                }
                Core::Memory::BackingWriteScope backing_write;
                std::memcpy(pointer, &payload, sizeof(payload));
            }
            if (mirror_release == QueryCacheBaseImpl::ReleaseDirect) {
                Tegra::Nx2MirrorShadow::Get().NoteDirectRelease(cpu_addr, addr, payload);
            }
            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(cpu_addr, payload,
                                                      VideoCommon::Nx2Perf::SemRelease::Payload);
            streamer->Free(new_query_id);
            impl->RecycleReportOp(fast_op); // its operation is never queued
            return;
        }
        write_seq = impl->rasterizer.SyncOperation(std::move(operation));
    }
    streamer->NoteReportQueued(new_query_id);
    if (write_seq) {
        RegisterReportWrite(cpu_addr, has_timestamp ? 16U : 4U, *write_seq,
                            is_synced ? NoReportLocation : query_location.raw);
    }
    if (is_synced) {
        streamer->Free(new_query_id);
        return;
    }
    auto [cont_addr, base] = gen_caching_indexing(cpu_addr);
    {
        std::scoped_lock lock(cache_mutex);
        auto it1 = cached_queries.try_emplace(cont_addr);
        inval_query_pages.Mark(cont_addr << Core::DEVICE_PAGEBITS, Core::DEVICE_PAGESIZE);
        lowest_query_page = (std::min)(lowest_query_page, cont_addr);
        highest_query_page = (std::max)(highest_query_page, cont_addr);
        auto& sub_container = it1.first->second;
        auto it_current = sub_container.find(base);
        if (it_current != sub_container.end()) {
            auto* old_query = impl->ObtainQuery(it_current->second);
            old_query->SetFlags(QueryFlagBits::IsRewritten);
        }
        sub_container.insert_or_assign(base, query_location);
    }
    if (fence_after) {
        impl->rasterizer.SignalFence([] {});
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::RegisterReportWrite(DAddr addr, u32 extent, u32 seq, u32 location) {
    u64 now = 0;
    if (VideoCommon::Nx2Perf::enabled) {
        const u64 key = (u64{Nx2Perf::t_entry_batch} << 32) |
                        fences_committed.load(std::memory_order_relaxed);
        if (key != report_ns_key) {
            report_ns_key = key;
            report_ns_value = SteadyNs();
        }
        now = report_ns_value;
    }
    report_write_batch.push_back({addr, extent, seq, location, now});
    StoreReportPrefilters(addr, extent, seq);
    if (report_write_batch.size() >= ReportWriteBatchSize) {
        std::scoped_lock lock{report_writes_mutex};
        ApplyReportWriteBatchLocked();
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::EraseReleasedReportWritesLocked(u32 released) {
    // Registrations come in fence order: those of released fences leave from the front.
    while (!report_write_order.empty() && !SeqPending(report_write_order.front().second, released)) {
        const auto [old_addr, old_seq] = report_write_order.front();
        if (const auto it = report_writes.find(old_addr);
            it != report_writes.end() && it->second.seq == old_seq) {
            if (spare_report_nodes.size() < MaxSpareReportNodes) {
                spare_report_nodes.push_back(report_writes.extract(it));
            } else {
                report_writes.erase(it);
            }
        }
        report_write_order.pop_front();
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::InsertReportWriteLocked(const ReportWriteEntry& entry) {
    const auto [addr, extent, seq, location, now] = entry;
    const ReportWrite fresh{seq, seq, extent, extent, location, now};
    typename std::map<DAddr, ReportWrite>::iterator it;
    bool inserted;
    if (!spare_report_nodes.empty()) {
        it = report_writes.lower_bound(addr);
        inserted = it == report_writes.end() || it->first != addr;
        if (inserted) {
            auto node = std::move(spare_report_nodes.back());
            spare_report_nodes.pop_back();
            node.key() = addr;
            node.mapped() = fresh;
            it = report_writes.insert(it, std::move(node));
        }
    } else {
        std::tie(it, inserted) = report_writes.try_emplace(addr, fresh);
    }
    if (!inserted) {
        ReportWrite& write = it->second;
        if (write.seq != seq) {
            // Fences release in order: the newest older one covers every report before it.
            write.prev_seq = write.seq;
            write.seq = seq;
        }
        write.extent = (std::max)(write.extent, extent);
        write.newest_extent = extent;
        write.location = location;
        write.report_ns = now;
    }
    report_write_order.emplace_back(addr, seq);
}

template <typename Traits>
void QueryCacheBase<Traits>::ApplyReportWriteBatchLocked() {
    if (report_write_batch.empty()) {
        return;
    }
    EraseReleasedReportWritesLocked(fences_released.load(std::memory_order_acquire));
    for (const ReportWriteEntry& entry : report_write_batch) {
        InsertReportWriteLocked(entry);
    }
    report_write_batch.clear();
}

template <typename Traits>
void QueryCacheBase<Traits>::StoreReportPrefilters(DAddr addr, u32 extent, u32 seq) {
    inval_report_pages.Mark(addr, extent);
    // The prefilters only ever move forward (in fence order): a registration of an older fence
    // after a newer one must not hide the newer one from a read.
    const auto store_newer = [seq](std::atomic<u32>& newest) {
        u32 current = newest.load(std::memory_order_relaxed);
        while (static_cast<s32>(seq - current) > 0 &&
               !newest.compare_exchange_weak(current, seq, std::memory_order_relaxed)) {
        }
    };
    store_newer(newest_report_seq);
    for (u64 page = addr >> Core::DEVICE_PAGEBITS; page <= (addr + extent - 1) >> Core::DEVICE_PAGEBITS;
         ++page) {
        store_newer(report_page_seq[ReportPageBucket(page)]);
    }
}

template <typename Traits>
auto QueryCacheBase<Traits>::FindPendingReportWrites(Tegra::MemoryManager& memory, GPUVAddr addr,
                                                     u64 size) -> PendingReportRead {
    PendingReportRead result;
    const u32 released = fences_released.load(std::memory_order_acquire);
    if (!SeqPending(newest_report_seq.load(std::memory_order_relaxed), released)) {
        return result; // every report value is written
    }
    // The device ranges of the read, one per GPU page (reads are at most 16 KiB), and whether a
    // page they or a report write starting before them touch has a fence not released yet.
    std::array<std::pair<DAddr, u64>, 8> ranges;
    size_t num_ranges = 0;
    bool candidate = false;
    for (GPUVAddr at = addr; at < addr + size && num_ranges < ranges.size();) {
        const GPUVAddr next = (std::min)((at | 0xfff) + 1, addr + size);
        if (const auto device = memory.GpuToCpuAddress(at)) {
            ranges[num_ranges++] = {*device, next - at};
            const DAddr first = *device >= MaxReportExtent - 1 ? *device - (MaxReportExtent - 1) : 0;
            for (u64 page = first >> Core::DEVICE_PAGEBITS;
                 page <= (*device + (next - at) - 1) >> Core::DEVICE_PAGEBITS; ++page) {
                candidate |= SeqPending(
                    report_page_seq[ReportPageBucket(page)].load(std::memory_order_relaxed),
                    released);
            }
        }
        at = next;
    }
    if (!candidate) {
        return result;
    }
    // Fences are made on this thread (or with it drained): the count is exact here.
    const u32 committed = fences_committed.load(std::memory_order_relaxed);
    std::scoped_lock lock{report_writes_mutex};
    ApplyReportWriteBatchLocked();
    for (size_t i = 0; i < num_ranges; ++i) {
        const auto [begin, length] = ranges[i];
        auto it = report_writes.lower_bound(begin >= MaxReportExtent - 1
                                                ? begin - (MaxReportExtent - 1)
                                                : 0);
        for (; it != report_writes.end() && it->first < begin + length; ++it) {
            const ReportWrite& write = it->second;
            if (it->first + write.extent <= begin || !SeqPending(write.seq, released)) {
                continue;
            }
            result.overlap = true;
            u32 seq = write.seq;
            if (SeqPending(seq, committed)) {
                result.unfenced = true;
                if (write.prev_seq == seq || !SeqPending(write.prev_seq, released)) {
                    continue;
                }
                seq = write.prev_seq;
            }
            if (!result.wait_seq || static_cast<s32>(seq - *result.wait_seq) > 0) {
                result.wait_seq = seq;
                result.report_ns = write.report_ns;
            }
        }
    }
    return result;
}

template <typename Traits>
auto QueryCacheBase<Traits>::ClassifyReportOperand(DAddr addr) -> ReportOperand {
    constexpr u64 size = sizeof(u64);
    const u32 released = fences_released.load(std::memory_order_acquire);
    if (!SeqPending(newest_report_seq.load(std::memory_order_relaxed), released)) {
        return ReportOperand::Landed;
    }
    const u32 committed = fences_committed.load(std::memory_order_relaxed);
    u32 location = NoReportLocation;
    {
        std::scoped_lock lock{report_writes_mutex};
        ApplyReportWriteBatchLocked();
        auto it = report_writes.lower_bound(addr >= MaxReportExtent - 1 ? addr - (MaxReportExtent - 1)
                                                                        : 0);
        for (; it != report_writes.end() && it->first < addr + size; ++it) {
            const ReportWrite& write = it->second;
            if (it->first + write.extent <= addr || !SeqPending(write.seq, released)) {
                continue;
            }
            // One report to exactly this slot, whose fence is made (CommitAsyncFlushes ran
            // PresyncWrites for it before the fence), writing the whole u64 (with its timestamp:
            // a 4-byte report leaves the guest's upper word, the cache buffer copy is 8 bytes):
            // anything else is left to the CPU.
            if (it->first != addr || write.location == NoReportLocation ||
                write.newest_extent != MaxReportExtent || SeqPending(write.seq, committed) ||
                location != NoReportLocation) {
                using C = Nx2Perf::Counter;
                Nx2Perf::Add(it->first != addr                         ? C::CondUnkSlot
                             : write.location == NoReportLocation       ? C::CondUnkNoQuery
                             : write.newest_extent != MaxReportExtent   ? C::CondUnkShort
                             : SeqPending(write.seq, committed)          ? C::CondUnkUnfenced
                                                                        : C::CondUnkMulti);
                return ReportOperand::Unknown;
            }
            location = write.location;
        }
    }
    if (location == NoReportLocation) {
        return ReportOperand::Landed;
    }
    QueryLocation query_location;
    query_location.raw = location;
    if (query_location.stream_id.Value() != static_cast<u32>(QueryType::ZPassPixelCount64)) {
        Nx2Perf::Add(Nx2Perf::Counter::CondUnkStream);
        return ReportOperand::Unknown;
    }
    // Pending, so not reused (only this thread builds queries). value_in_stream is set on this
    // thread (PresyncWrites) only for values the cache buffer holds as their fence writes them;
    // none without a host query behind it (value on the CPU only, at its fence). Not the flags:
    // the fencing thread changes them meanwhile.
    QueryBase* query = impl->ObtainQuery(query_location);
    const u8 in_stream =
        query != nullptr && query->guest_address == addr
            ? std::atomic_ref{query->value_in_stream}.load(std::memory_order_relaxed)
            : QueryBase::ValueNotInStream;
    if (in_stream != QueryBase::ValueInStream) {
        using C = Nx2Perf::Counter;
        Nx2Perf::Add(C::CondUnkNotInStream);
        Nx2Perf::Add(query == nullptr || query->guest_address != addr ? C::CondNisGone
                     : in_stream == QueryBase::ValueInvalidated         ? C::CondNisInvalidated
                     : query->stream_miss == QueryBase::MissNoHost      ? C::CondNisNoHost
                     : query->stream_miss == QueryBase::MissSlots       ? C::CondNisSlots
                     : query->stream_miss == QueryBase::MissAccumulated ? C::CondNisAccumulated
                     : query->stream_miss == QueryBase::MissAmend       ? C::CondNisAmend
                     : query->stream_miss == QueryBase::MissPhantom     ? C::CondNisPhantom
                                                                       : C::CondNisUnsynced);
        return ReportOperand::Unknown;
    }
    return ReportOperand::InStream;
}

template <typename Traits>
std::optional<u32> QueryCacheBase<Traits>::PendingRelease(DAddr cpu_addr) {
    std::scoped_lock lock{pending_releases_mutex};
    if (const auto it = pending_releases.find(cpu_addr); it != pending_releases.end()) {
        return it->second;
    }
    return std::nullopt;
}

template <typename Traits>
void QueryCacheBase<Traits>::UnregisterPending() {
    const auto gen_caching_indexing = [](VAddr cur_addr) {
        return std::make_pair<u64, u32>(cur_addr >> Core::DEVICE_PAGEBITS,
                                        static_cast<u32>(cur_addr & Core::DEVICE_PAGEMASK));
    };
    std::scoped_lock lock(cache_mutex);
    for (QueryLocation loc : impl->pending_unregister) {
        const auto [streamer_id, query_id] = loc.unpack();
        auto* streamer = impl->streamers[streamer_id];
        if (!streamer) [[unlikely]] {
            continue;
        }
        auto* query = streamer->GetQuery(query_id);
        auto [cont_addr, base] = gen_caching_indexing(query->guest_address);
        auto it1 = cached_queries.find(cont_addr);
        if (it1 != cached_queries.end()) {
            auto it2 = it1->second.find(base);
            if (it2 != it1->second.end()) {
                if (it2->second.raw == loc.raw) {
                    it1->second.erase(it2);
                    if (it1->second.empty()) {
                        inval_query_pages.Unmark(cont_addr << Core::DEVICE_PAGEBITS,
                                                 Core::DEVICE_PAGESIZE, [](u64) { return false; });
                    }
                }
            }
        }
        streamer->Free(query_id);
    }
    impl->pending_unregister.clear();
}

template <typename Traits>
void QueryCacheBase<Traits>::NotifyWFI() {
    bool should_sync = false;
    impl->ForEachStreamer(
        [&should_sync](StreamerInterface* streamer) { should_sync |= streamer->HasPendingSync(); });
    if (!should_sync) {
        return;
    }

    impl->ForEachStreamer([](StreamerInterface* streamer) { streamer->PresyncWrites(); });
    impl->runtime.Barriers(true);
    impl->ForEachStreamer([](StreamerInterface* streamer) { streamer->SyncWrites(); });
    impl->runtime.Barriers(false);
}

template <typename Traits>
void QueryCacheBase<Traits>::NotifySegment(bool resume) {
    if (resume) {
        impl->runtime.ResumeHostConditionalRendering();
    } else {
        impl->runtime.PauseHostConditionalRendering();
    }
}

template <typename Traits>
bool QueryCacheBase<Traits>::AccelerateHostConditionalRendering() {
    auto& regs = maxwell3d->regs;
    if (regs.render_enable_override != Maxwell::Regs::RenderEnable::Override::UseRenderEnable) {
        impl->runtime.EndHostConditionalRendering();
        return false;
    }
    // The registers, or the compare the occlusion test macro HLE stands for.
    const auto condition = maxwell3d->CurrentRenderCondition();
    const ComparisonMode mode = static_cast<ComparisonMode>(condition.mode);
    const GPUVAddr address = condition.address;
    switch (mode) {
    case ComparisonMode::True:
        impl->runtime.EndHostConditionalRendering();
        return false;
    case ComparisonMode::False:
        impl->runtime.EndHostConditionalRendering();
        return false;
    case ComparisonMode::Conditional: {
        // Both u32 words at address nonzero. As below: on the GPU only from a report value in
        // stream; the CPU compares landed values at once and waits for the others.
        const auto first = gpu_memory->GpuToCpuAddress(address);
        if (!first) [[unlikely]] {
            impl->runtime.EndHostConditionalRendering();
            return false;
        }
        const ReportOperand op = ClassifyReportOperand(*first);
        if (op != ReportOperand::InStream) {
            impl->runtime.EndHostConditionalRendering();
            return false;
        }
        return impl->runtime.HostConditionalRenderingCompareValue(*first);
    }
    case ComparisonMode::IfEqual:
    case ComparisonMode::IfNotEqual: {
        // The u64 values at address and address + 16, compared exactly. Only while one is a
        // report value still to land that the host GPU already wrote into the cache buffer, in
        // stream, does the GPU compare them (no CPU wait). Otherwise the CPU does
        // (ProcessQueryCondition): at once when both landed, after waiting for the reports
        // when one is to land in a way the GPU doesn't see in stream (no host query behind it,
        // no fence made yet, ...).
        const auto first = gpu_memory->GpuToCpuAddress(address);
        const auto second = gpu_memory->GpuToCpuAddress(address + 16);
        if (!first || !second) [[unlikely]] {
            impl->runtime.EndHostConditionalRendering();
            return false;
        }
        const ReportOperand first_op = ClassifyReportOperand(*first);
        const ReportOperand second_op = ClassifyReportOperand(*second);
        if ((first_op == ReportOperand::Landed && second_op == ReportOperand::Landed) ||
            first_op == ReportOperand::Unknown || second_op == ReportOperand::Unknown) {
            impl->runtime.EndHostConditionalRendering();
            return false;
        }
        return impl->runtime.HostConditionalRenderingCompareReports(
            *first, *second, first_op == ReportOperand::InStream,
            second_op == ReportOperand::InStream, mode == ComparisonMode::IfEqual);
    }
    default:
        impl->runtime.EndHostConditionalRendering();
        return false;
    }
}

// Async downloads
template <typename Traits>
void QueryCacheBase<Traits>::CommitAsyncFlushes() {
    if (!report_write_batch.empty()) { // taken in at each fence
        std::scoped_lock lock{report_writes_mutex};
        ApplyReportWriteBatchLocked();
    }
    // Make sure to have the results synced in Host.
    NotifyWFI();

    u64 mask{};
    {
        std::scoped_lock lk(impl->flush_guard);
        impl->ForEachStreamer([&mask](StreamerInterface* streamer) {
            bool local_result = streamer->HasUnsyncedQueries();
            if (local_result) {
                mask |= 1ULL << streamer->GetId();
            }
        });
        impl->flushes_pending.push_back(mask);
    }
    std::function<void()> func([this] { UnregisterPending(); });
    impl->rasterizer.SyncOperation(std::move(func));
    if (mask == 0) {
        return;
    }
    u64 ran_mask = ~mask;
    while (mask) {
        impl->ForEachStreamerIn(mask, [&mask, &ran_mask](StreamerInterface* streamer) {
            u64 dep_mask = streamer->GetDependentMask();
            if ((dep_mask & ~ran_mask) != 0) {
                return;
            }
            u64 index = streamer->GetId();
            ran_mask |= (1ULL << index);
            mask &= ~(1ULL << index);
            streamer->PushUnsyncedQueries();
        });
    }
}

template <typename Traits>
bool QueryCacheBase<Traits>::HasUncommittedFlushes() const {
    bool result = false;
    impl->ForEachStreamer([&result](StreamerInterface* streamer) {
        result |= streamer->HasUnsyncedQueries();
        return result;
    });
    return result;
}

template <typename Traits>
bool QueryCacheBase<Traits>::HasPendingFenceWork() const {
    bool result = false;
    impl->ForEachStreamer([&result](StreamerInterface* streamer) {
        result |= streamer->HasUnsyncedQueries() || streamer->HasPendingSync();
        return result;
    });
    return result;
}

template <typename Traits>
bool QueryCacheBase<Traits>::ShouldWaitAsyncFlushes() {
    std::scoped_lock lk(impl->flush_guard);
    return !impl->flushes_pending.empty() && impl->flushes_pending.front() != 0ULL;
}

template <typename Traits>
void QueryCacheBase<Traits>::PopAsyncFlushes() {
    u64 mask;
    {
        std::scoped_lock lk(impl->flush_guard);
        mask = impl->flushes_pending.front();
        impl->flushes_pending.pop_front();
    }
    if (mask == 0) {
        return;
    }
    u64 ran_mask = ~mask;
    while (mask) {
        impl->ForEachStreamerIn(mask, [&mask, &ran_mask](StreamerInterface* streamer) {
            u64 dep_mask = streamer->GetDependenceMask();
            if ((dep_mask & ~ran_mask) != 0) {
                return;
            }
            u64 index = streamer->GetId();
            ran_mask |= (1ULL << index);
            mask &= ~(1ULL << index);
            streamer->PopUnsyncedQueries();
        });
    }
}

// Invalidation

template <typename Traits>
void QueryCacheBase<Traits>::InvalidateQuery(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return;
    }
    query_base->SetFlags(QueryFlagBits::IsInvalidated);
    std::atomic_ref{query_base->value_in_stream}.store(QueryBase::ValueInvalidated,
                                                       std::memory_order_relaxed);
}

template <typename Traits>
bool QueryCacheBase<Traits>::QueryHasTimestamp(QueryCacheBase<Traits>::QueryLocation location) {
    QueryBase* const query = impl->ObtainQuery(location);
    if (query == nullptr) {
        return true; // unknown: the wider slot
    }
    // The fencing thread changes other bits of `flags` (PublishFinalValue).
    const QueryFlagBits flags =
        std::atomic_ref<QueryFlagBits>{query->flags}.load(std::memory_order_relaxed);
    return True(flags & QueryFlagBits::HasTimestamp);
}

template <typename Traits>
bool QueryCacheBase<Traits>::IsQueryDirty(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return false;
    }
    return True(query_base->flags & QueryFlagBits::IsHostManaged) &&
           False(query_base->flags & QueryFlagBits::IsGuestSynced);
}

template <typename Traits>
bool QueryCacheBase<Traits>::UnsyncedQueriesFinal(VAddr addr, size_t size) {
    bool needs_host = false;
    IterateCache<false>(addr, size, [this, &needs_host](QueryLocation location) {
        const auto* query = impl->ObtainQuery(location);
        // |=: IterateCacheLocked never stops early (its RETURNS_BOOL is always false).
        needs_host |= query != nullptr && True(query->flags & QueryFlagBits::IsHostManaged) &&
                      False(query->flags & QueryFlagBits::IsGuestSynced) &&
                      False(query->flags & QueryFlagBits::IsFinalValueSynced);
        return needs_host;
    });
    return !needs_host;
}

template <typename Traits>
bool QueryCacheBase<Traits>::AnyQueryFinalUnwritten(VAddr addr, size_t size) {
    bool any = false;
    IterateCache<false>(addr, size, [this, &any](QueryLocation location) {
        auto* const query = impl->ObtainQuery(location);
        if (query == nullptr) {
            return false;
        }
        // The fencing thread changes the flags (PublishFinalValue). As SemiFlushQueryDirty's
        // write condition, host managed or not; a direct one it leaves alone counts too (unsure:
        // the ordered read).
        const QueryFlagBits flags =
            std::atomic_ref<QueryFlagBits>{query->flags}.load(std::memory_order_acquire);
        any |= False(flags & QueryFlagBits::IsGuestSynced) &&
               True(flags & QueryFlagBits::IsFinalValueSynced);
        return any;
    });
    return any;
}

template <typename Traits>
auto QueryCacheBase<Traits>::FindReportFences(DAddr addr, u64 size) -> ReportFences {
    ReportFences result;
    // A registration in report_write_batch is not in report_writes yet: the batch is taken in
    // (under the lock) before each fence is counted as made, so it only holds reports of the
    // fence not made yet. The page prefilters move at registration: one at or past the fences
    // made may be such a report (or another page in its bucket).
    const u32 committed = fences_committed.load(std::memory_order_acquire);
    const u32 released = fences_released.load(std::memory_order_acquire);
    const DAddr first = addr >= MaxReportExtent - 1 ? addr - (MaxReportExtent - 1) : 0;
    for (u64 page = first >> Core::DEVICE_PAGEBITS;
         page <= (addr + size - 1) >> Core::DEVICE_PAGEBITS; ++page) {
        if (SeqPending(report_page_seq[ReportPageBucket(page)].load(std::memory_order_relaxed),
                       committed)) {
            result.unfenced = true;
            return result;
        }
    }
    const auto add = [&result](u32 seq) {
        for (u32 i = 0; i < result.count; ++i) {
            if (result.seqs[i] == seq) {
                return;
            }
        }
        if (result.count == result.seqs.size()) {
            result.unfenced = true; // too many to judge: as unsure
            return;
        }
        result.seqs[result.count++] = seq;
    };
    std::scoped_lock lock{report_writes_mutex};
    for (auto it = report_writes.lower_bound(first);
         it != report_writes.end() && it->first < addr + size; ++it) {
        const ReportWrite& write = it->second;
        if (it->first + write.extent <= addr || !SeqPending(write.seq, released)) {
            continue;
        }
        if (SeqPending(write.seq, committed)) {
            result.unfenced = true;
            return result;
        }
        add(write.seq);
        // Older reports to the slot in other fences: the registry keeps only the newest one's
        // (prev_seq); every older one is in a fence up to it, any of them may still be pending.
        if (write.prev_seq != write.seq && SeqPending(write.prev_seq, released) &&
            (!result.older_upto || static_cast<s32>(write.prev_seq - *result.older_upto) > 0)) {
            result.older_upto = write.prev_seq;
        }
    }
    return result;
}

template <typename Traits>
bool QueryCacheBase<Traits>::SemiFlushQueryDirty(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return false;
    }
    if (True(query_base->flags & QueryFlagBits::IsFinalValueSynced) &&
        False(query_base->flags & QueryFlagBits::IsGuestSynced)) {
        // Direct memory: the GPU timeline (IsDirectWritten) or the report's own operation writes
        // it; a replay here could land over a newer GPU-written value. The read waits for the
        // pending direct writes instead.
        if (True(query_base->flags & QueryFlagBits::IsDirectWritten) ||
            Nx2Direct::Pages::AnyIn(query_base->guest_address, 8)) [[unlikely]] {
            return false;
        }
        auto* ptr = impl->device_memory.template GetPointer<u8>(query_base->guest_address);
        Core::Memory::BackingWriteScope backing_write;
        if (True(query_base->flags & QueryFlagBits::HasTimestamp)) {
            std::memcpy(ptr, &query_base->value, sizeof(query_base->value));
            return false;
        }
        u32 value_l = static_cast<u32>(query_base->value);
        std::memcpy(ptr, &value_l, sizeof(value_l));
        return false;
    }
    return True(query_base->flags & QueryFlagBits::IsHostManaged) &&
           False(query_base->flags & QueryFlagBits::IsGuestSynced);
}

template <typename Traits>
void QueryCacheBase<Traits>::RequestGuestHostSync() {
    impl->rasterizer.ReleaseFences();
}

} // namespace VideoCommon
