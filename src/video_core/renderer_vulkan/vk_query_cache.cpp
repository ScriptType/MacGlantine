// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <utility>
#include <vector>
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/query_cache/query_cache.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/buffer_cache/buffer_cache.h" // PrepareGuestWrite (a member template)
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

// The pair ledger's log (vk_pipeline_cache.cpp): additive phantom samples (pair drops, or skip
// level 2), the epoch's running total after this addition.
void NoteAdditivePhantoms(u64 count, u64 epoch_total) noexcept;

using Tegra::Engines::Maxwell3D;
using VideoCommon::QueryType;

namespace {
/// The destinations of one vkCmdCopyBuffer must not overlap (the KK fork copies more than 8
/// small regions with one unordered dispatch), but two query values of one SyncValues can go to
/// the same address. The values are in submission order, so the last one to a byte wins.
/// Returns the copies (values, timestamps) that lost bytes to a later one, and whether one
/// overlapped only in part.
struct QueryCopyOverlap {
    u32 overwritten = 0;
    bool partial = false;
};

/// The general case: every byte from its last writer (fork 650fe2f0c6). `lost`: the copies that
/// lost bytes to a later one.
std::vector<VkBufferCopy> NonOverlappingQueryCopies(std::span<const VkBufferCopy> copies,
                                                    u32& lost) {
    lost = 0;
    std::map<VkDeviceSize, VkDeviceSize> covered;
    std::vector<VkBufferCopy> result;
    result.reserve(copies.size());
    for (auto copy = copies.rbegin(); copy != copies.rend(); ++copy) {
        const VkDeviceSize end = copy->dstOffset + copy->size;
        VkDeviceSize cursor = copy->dstOffset;
        VkDeviceSize kept = 0;
        auto next = covered.lower_bound(cursor);
        if (next != covered.begin() && std::prev(next)->second > cursor) {
            --next;
        }
        const auto append = [&](VkDeviceSize begin, VkDeviceSize finish) {
            if (begin < finish) {
                result.push_back({copy->srcOffset + begin - copy->dstOffset, begin, finish - begin});
                kept += finish - begin;
            }
        };
        for (; next != covered.end() && next->first < end; ++next) {
            append(cursor, (std::min)(end, next->first));
            cursor = (std::max)(cursor, next->second);
        }
        append(cursor, end);
        lost += kept < copy->size ? 1 : 0;

        VkDeviceSize begin = copy->dstOffset;
        VkDeviceSize finish = end;
        next = covered.lower_bound(begin);
        if (next != covered.begin() && std::prev(next)->second >= begin) {
            --next;
        }
        while (next != covered.end() && next->first <= finish) {
            begin = (std::min)(begin, next->first);
            finish = (std::max)(finish, next->second);
            next = covered.erase(next);
        }
        covered.emplace_hint(next, begin, finish);
    }
    return result;
}

/// Ascending destinations (one pass) need nothing; values to the same address and size keep
/// the last; any other overlap goes through the splitter above. `order` is scratch.
QueryCopyOverlap KeepLastQueryCopies(std::vector<VkBufferCopy>& copies, std::vector<u32>& order) {
    const size_t count = copies.size();
    if (count < 2) {
        return {};
    }
    bool ascending = true;
    for (size_t i = 1; i < count && ascending; ++i) {
        ascending = copies[i].dstOffset >= copies[i - 1].dstOffset + copies[i - 1].size;
    }
    if (ascending) {
        return {};
    }
    order.resize(count);
    std::iota(order.begin(), order.end(), 0U);
    // By destination, then submission order: the last of equal destinations is the winner.
    std::sort(order.begin(), order.end(), [&](u32 lhs, u32 rhs) {
        return copies[lhs].dstOffset != copies[rhs].dstOffset
                   ? copies[lhs].dstOffset < copies[rhs].dstOffset
                   : lhs < rhs;
    });
    QueryCopyOverlap result;
    VkDeviceSize max_end = copies[order[0]].dstOffset + copies[order[0]].size;
    for (size_t k = 1; k < count; ++k) {
        const VkBufferCopy& previous = copies[order[k - 1]];
        const VkBufferCopy& current = copies[order[k]];
        if (current.dstOffset < max_end) {
            ++result.overwritten;
            result.partial |=
                current.dstOffset != previous.dstOffset || current.size != previous.size;
        }
        max_end = (std::max)(max_end, current.dstOffset + current.size);
    }
    if (result.overwritten == 0) {
        return result;
    }
    if (result.partial) {
        copies = NonOverlappingQueryCopies(copies, result.overwritten);
        return result;
    }
    // Only whole duplicates: all but the last of each are dropped (size 0 marks them).
    for (size_t k = 1; k < count; ++k) {
        VkBufferCopy& previous = copies[order[k - 1]];
        if (copies[order[k]].dstOffset == previous.dstOffset) {
            previous.size = 0;
        }
    }
    std::erase_if(copies, [](const VkBufferCopy& copy) { return copy.size == 0; });
    return result;
}

class SamplesQueryBank : public VideoCommon::BankBase {
public:
    static constexpr size_t BANK_SIZE = 256;
    static constexpr size_t QUERY_SIZE = 8;
    explicit SamplesQueryBank(const Device& device_, Scheduler& scheduler_, size_t index_)
        : BankBase(BANK_SIZE), device{device_}, scheduler{scheduler_}, index{index_} {
        const auto& dev = device.GetLogical();
        query_pool = dev.CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_OCCLUSION,
            .queryCount = BANK_SIZE,
            .pipelineStatistics = 0,
        });
        Reset();
    }

    ~SamplesQueryBank() = default;

    void Reset() override {
        ASSERT(references == 0);
        VideoCommon::BankBase::Reset();
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QueryReset);
        if (device.IsHostQueryResetSupported()) {
            const auto& dev = device.GetLogical();
            dev.ResetQueryPool(*query_pool, 0, BANK_SIZE);
        } else {
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
            scheduler.Record([pool = *query_pool](vk::CommandBuffer cmdbuf) {
                cmdbuf.ResetQueryPool(pool, 0, BANK_SIZE);
            });
        }
        host_results.fill(0ULL);
        next_bank = 0;
    }

    void AddReference(size_t how_many = 1) {
        BankBase::AddReference(how_many);
        last_used_tick = scheduler.CurrentTick();
    }

    [[nodiscard]] bool IsDead() const {
        return BankBase::IsDead() && scheduler.IsFreeRecorded(last_used_tick);
    }

    void Sync(size_t start, size_t size) {
        const auto& dev = device.GetLogical();
        const VkResult query_result = dev.GetQueryResults(
            *query_pool, static_cast<u32>(start), static_cast<u32>(size), sizeof(u64) * size,
            &host_results[start], sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        switch (query_result) {
        case VK_SUCCESS:
            return;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            throw vk::Exception(query_result);
        }
    }

    VkQueryPool GetInnerPool() {
        return *query_pool;
    }

    size_t GetIndex() const {
        return index;
    }

    const std::array<u64, BANK_SIZE>& GetResults() const {
        return host_results;
    }

    /// EDEN_NX2_OCCL_CHECK: the sum of `size` results from `start`, read apart from host_results.
    /// Nothing on a failed or not ready read.
    std::optional<u64> SumResults(size_t start, size_t size) const {
        std::array<u64, BANK_SIZE> values;
        // No wait: the caller checked the work completed (an unavailable result is skipped).
        const VkResult result = device.GetLogical().GetQueryResults(
            *query_pool, static_cast<u32>(start), static_cast<u32>(size), sizeof(u64) * size,
            values.data(), sizeof(u64), VK_QUERY_RESULT_64_BIT);
        if (result != VK_SUCCESS) {
            return std::nullopt;
        }
        return std::accumulate(values.begin(), values.begin() + size, u64{0});
    }

    size_t next_bank;
    /// Order of reservation (SamplesStreamer::ReserveBank): bank ids repeat out of order once
    /// banks are reused, and a resolve lays a query's slots out in the order they were taken.
    u64 sequence{};

private:
    const Device& device;
    Scheduler& scheduler;
    const size_t index;
    vk::QueryPool query_pool;
    std::array<u64, BANK_SIZE> host_results;
    u64 last_used_tick{};
};

using BaseStreamer = VideoCommon::SimpleStreamer<VideoCommon::HostQueryBase>;

// EDEN_NX2_NO_HOST_OCCLUSION=1 (measurement only): never begin host occlusion queries; every
// guest Z-pass pixel count report reads EDEN_NX2_NO_HOST_OCCLUSION_VALUE (default 0xFFFFFF, i.e.
// "visible", so occlusion culling never hides anything).
const bool no_host_occlusion = [] {
    const char* value = std::getenv("EDEN_NX2_NO_HOST_OCCLUSION");
    return value != nullptr && *value != '\0' && std::string_view{value} != "0";
}();
const u64 no_host_occlusion_value = [] {
    const char* value = std::getenv("EDEN_NX2_NO_HOST_OCCLUSION_VALUE");
    return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{0xFFFFFF};
}();

/// EDEN_NX2_OCCL_CARRY_BOUND=<slots> (default 1024, four banks; diagnostic: a small bound drives
/// carries inside report windows): the running query's size past which a submit carries it. It
/// is carried past occl_carry_bound_banks banks too: each fence with unsynced queries closes the
/// current bank (PushUnsyncedQueries), so its slots may lie in many partly used banks.
const size_t occl_carry_bound = [] {
    const char* value = std::getenv("EDEN_NX2_OCCL_CARRY_BOUND");
    const unsigned long long slots = value != nullptr ? std::strtoull(value, nullptr, 0) : 0;
    return slots != 0 ? static_cast<size_t>(slots) : 4 * SamplesQueryBank::BANK_SIZE;
}();
constexpr size_t occl_carry_bound_banks = 4;

/// EDEN_NX2_OCCL_CHECK=<n> (diagnostic, off unless set to n >= 1): every guest Z-pass report is
/// compared, when its value lands, with the sum of every host slot since the guest's last reset
/// (occl_check_*; the first 16 mismatches are logged). The GPU copy of an in-stream value (the
/// bytes a host compare or a shader reads before the fence) is read back right after the copy's
/// barrier and compared with the fence value too (occl_check_copies / _copy_mismatch). n > 1:
/// also an extra submit after every n-th draw, dispatch or copy that ends while a Z-pass epoch is
/// open (Scheduler::SubmitIfRequested), to move host submits inside report windows.
const u32 occl_check = [] {
    const char* value = std::getenv("EDEN_NX2_OCCL_CHECK");
    return value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 0)) : 0U;
}();

struct HostSyncValues {
    DAddr address;
    size_t size;
    size_t offset;
    size_t query{};    ///< The streamer's query
    bool timestamp{};  ///< The query has a timestamp (after the 8-byte value)
    bool direct{};     ///< Set by SyncValues: copied into direct memory, timestamp and all

    static constexpr bool GeneratesBaseBuffer = false;
};

/// After SyncValues: queries whose value (and timestamp) went into direct memory on the GPU
/// timeline write nothing from the CPU (VideoCommon::QueryFlagBits::IsDirectWritten).
template <typename GetQuery>
void MarkDirectWritten(std::span<const HostSyncValues> values, GetQuery&& get_query) {
    for (const HostSyncValues& value : values) {
        if (value.direct) {
            get_query(value.query)->SetFlags(VideoCommon::QueryFlagBits::IsDirectWritten);
        }
    }
}

class SamplesStreamer : public BaseStreamer {
public:
    explicit SamplesStreamer(size_t id_, QueryCacheRuntime& runtime_,
                             VideoCore::RasterizerInterface* rasterizer_, TextureCache& texture_cache_, const Device& device_,
                             Scheduler& scheduler_, const MemoryAllocator& memory_allocator_,
                             ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                             DescriptorPool& descriptor_pool,
                             Tegra::MaxwellDeviceMemoryManager& device_memory_)
        : BaseStreamer(id_), texture_cache{texture_cache_}, device_memory{device_memory_},
          runtime{runtime_}, rasterizer{rasterizer_}, device{device_}, scheduler{scheduler_},
          memory_allocator{memory_allocator_} {
        current_bank = nullptr;
        current_query = nullptr;
        amend_value = 0;
        accumulation_value = 0;
        queries_prefix_scan_pass.emplace(device, scheduler, descriptor_pool, compute_pass_descriptor_queue);

        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = 8,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        accumulation_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
        scheduler.Record([buffer = *accumulation_buffer](vk::CommandBuffer cmdbuf) {
            cmdbuf.FillBuffer(buffer, 0, 8, 0);
        });
    }

    ~SamplesStreamer() = default;

    void StartCounter() override {
        if (has_started || no_host_occlusion) {
            return;
        }

        ReserveHostQuery();
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QueryBegin);
        scheduler.MarkRenderPassQuery();
        samples_since_reset = true;

        scheduler.Record([query_pool = current_query_pool,
                                 query_index = current_bank_slot](vk::CommandBuffer cmdbuf) {
            const bool use_precise = Settings::IsGPULevelHigh();
            cmdbuf.BeginQuery(query_pool, static_cast<u32>(query_index),
                              use_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        });

        has_started = true;
    }


    void PauseCounter() override {
        if (!has_started) {
            return;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QueryEnd);
        scheduler.Record([query_pool = current_query_pool,
                          query_index = current_bank_slot](vk::CommandBuffer cmdbuf) {
            cmdbuf.EndQuery(query_pool, static_cast<u32>(query_index));
        });
        has_started = false;
    }

    void ResetCounter() override {
        if (has_started) {
            PauseCounter();
        }
        if (occl_check != 0) {
            ReleaseCheckEpoch();
        }
        phantom_samples = 0;
        additive_phantoms = 0;
        AbandonCurrentQuery();
        samples_since_reset = false;
        std::function<void()> func([this] {
            amend_value = 0;
            accumulation_value = 0;
        });
        rasterizer->SyncOperation(std::move(func));
        accumulation_since_last_sync = false;
        accumulation_maybe_nonzero = false;
        amend_maybe_nonzero = false;
        first_accumulation_checkpoint = (std::min)(first_accumulation_checkpoint, num_slots_used);
        last_accumulation_checkpoint = (std::max)(last_accumulation_checkpoint, num_slots_used);
    }

    /// At most `count` per epoch (skip level 1: the rasterizer drops counted draws only before
    /// the epoch's first report, so every report carries them), or `additive` (skip level 2:
    /// draws are dropped between reports too, and each must show in the next report: the
    /// difference of the reports around it is then at least `count`). Every report until the
    /// guest's reset carries them in QueryBase::phantom (WriteCounter), added only to the value
    /// written for the guest (WriteReport), whatever the fence timeline does meanwhile (an
    /// inline fence report, a sync's amend value).
    void AddPhantomSamples(u64 count, bool additive) override {
        if (no_host_occlusion) {
            return;
        }
        // QueryBase::phantom is 32 bits.
        phantom_samples = additive ? (std::min<u64>)(phantom_samples + count, 0xffff'ffffULL)
                                   : (std::max)(phantom_samples, count);
        if (additive) {
            additive_phantoms += count;
            NoteAdditivePhantoms(count, additive_phantoms);
        }
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::UnbuiltSkipPhantom, [count] {
            return fmt::format("{} phantom Z-pass sample(s) for a draw async shader building "
                               "dropped", count);
        });
    }

    /// Occlusion carry (Scheduler::EndPendingOperations, at each submit or epoch end): the
    /// counter pauses (never resets) and the running query keeps its slots across the submit, as
    /// across a render pass end; the next counted draw extends it (ReserveHostQuery), the guest's reset or a
    /// report's sync ends it. A title that counts without resetting or reporting (MKW, OoT's title
    /// screen) would grow it by a slot per pass, keeping every bank it touches alive: past
    /// occl_carry_bound slots it is synced as a report would sync it (CarryRunningQuery) and its
    /// count carries into the next query, losing nothing.
    void CloseCounter() override {
        PauseCounter();
        if (current_query == nullptr) {
            return;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCarries);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCarryBanks,
                                  current_query->size_banks);
        if (current_query->size_banks > running_banks_max) {
            running_banks_max = current_query->size_banks;
            LOG_INFO(Render_Vulkan, "occl carry: running query reached {} banks ({} slots)",
                     running_banks_max, current_query->size_slots);
        }
        if (current_query->size_slots <= occl_carry_bound &&
            current_query->size_banks <= occl_carry_bound_banks) {
            return;
        }
        if (!pending_sync.empty()) {
            // A report's sync (the next fence's NotifyWFI) carries it; its guest writes aren't
            // made here, in the middle of a submit.
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCarryBoundPending);
            return;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCarryBound);
        CarryRunningQuery();
    }

    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    /// EDEN_NX2_OCCL_CHECK: the bytes the GPU copied for in-stream values (SyncWrites), copied
    /// into a readback ring right after the copies' barrier, compared at the report's fence
    /// (CheckReport). A slot is reused once its tick is done; a check whose slot was taken again
    /// first is skipped.
    void SyncWrites() override {
        if (sync_values_stash.empty()) {
            return;
        }

        auto* const copy_log = occl_check != 0 ? runtime.QueryCopyLog() : nullptr;
        for (size_t i = 0; i < sync_values_stash.size(); i++) {
            const size_t logged = copy_log != nullptr ? copy_log->size() : 0;
            runtime.template SyncValues<HostSyncValues>(sync_values_stash[i],
                                                        *buffers[resolve_buffers[i]]);
            MarkDirectWritten(sync_values_stash[i], [this](size_t q) { return GetQuery(q); });
            if (copy_log != nullptr) [[unlikely]] {
                // EDEN_NX2_OCCL_CHECK: this streamer's in-stream values (claimed exact before the
                // fence; not amend, phantom or multi-slot ones) are checked.
                for (size_t k = logged; k < copy_log->size(); ++k) {
                    auto& copy = (*copy_log)[k];
                    copy.check = std::atomic_ref{GetQuery(copy.query)->value_in_stream}.load(
                                     std::memory_order_relaxed) ==
                                 VideoCommon::QueryBase::ValueInStream;
                }
            }
        }

        sync_values_stash.clear();
    }

    void PresyncWrites() override {
        if (pending_sync.empty()) {
            return;
        }
        PauseCounter();
        const auto driver_id = device.GetDriverID();
        if (driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
            driver_id == VK_DRIVER_ID_ARM_PROPRIETARY || driver_id == VK_DRIVER_ID_MESA_TURNIP) {
            pending_sync.clear();
            sync_values_stash.clear();
            return;
        }
        sync_values_stash.clear();
        sync_values_stash.emplace_back();
        std::vector<HostSyncValues>* sync_values = &sync_values_stash.back();
        sync_values->reserve(num_slots_used);
        ::Common::unordered_map<size_t, std::pair<size_t, size_t>> offsets;
        resolve_buffers.clear();
        size_t resolve_buffer_index = ObtainBuffer<true>(num_slots_used);
        resolve_buffers.push_back(resolve_buffer_index);
        size_t base_offset = 0;

        ApplyBanksWideOp<true>(pending_sync, [&](SamplesQueryBank* bank, size_t start,
                                                 size_t amount) {
            size_t bank_id = bank->GetIndex();
            auto& resolve_buffer = buffers[resolve_buffer_index];
            VkQueryPool query_pool = bank->GetInnerPool();
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QueryResolve);
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
            scheduler.Record([start, amount, base_offset, query_pool,
                              buffer = *resolve_buffer](vk::CommandBuffer cmdbuf) {
                const VkBufferMemoryBarrier copy_query_pool_barrier{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = buffer,
                    .offset = base_offset,
                    .size = amount * SamplesQueryBank::QUERY_SIZE,
                };

                cmdbuf.CopyQueryPoolResults(
                    query_pool, static_cast<u32>(start), static_cast<u32>(amount), buffer,
                    static_cast<u32>(base_offset), SamplesQueryBank::QUERY_SIZE,
                    VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, copy_query_pool_barrier);
            });
            offsets[bank_id] = {start, base_offset};
            base_offset += amount * SamplesQueryBank::QUERY_SIZE;
        });

        // Convert queries
        bool has_multi_queries = false;
        for (auto q : pending_sync) {
            auto* query = GetQuery(q);
            size_t sync_value_slot = 0;
            if (True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                continue;
            }
            if (True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated)) {
                continue;
            }
            if (accumulation_since_last_sync || query->size_slots > 1) {
                if (!has_multi_queries) {
                    has_multi_queries = true;
                    sync_values_stash.emplace_back();
                }
                sync_value_slot = 1;
            }
            query->SetFlags(VideoCommon::QueryFlagBits::IsHostSynced);
            if (query->guest_address == 0) {
                continue; // a carry (CarryRunningQuery) syncs only the accumulated count
            }
            // The value copied into the cache buffer is the one its fence writes only from a
            // single slot and with no amend value added to it (the count carried over from
            // earlier syncs, which the copy leaves out): those a host compare may use. Reports
            // are queued (NoteReportQueued) before this, but for fence reports below High
            // accuracy (is_synced), queued after it (NoteReportQueued clears it then).
            if (sync_value_slot == 0 && !query->amend_nonzero && query->phantom == 0) {
                // Not over an invalidation since the check above (CPU threads, cache_mutex).
                u8 expected = VideoCommon::QueryBase::ValueNotInStream;
                std::atomic_ref{query->value_in_stream}.compare_exchange_strong(
                    expected, VideoCommon::QueryBase::ValueInStream, std::memory_order_relaxed);
            } else {
                using Q = VideoCommon::QueryBase;
                query->stream_miss = query->phantom != 0      ? Q::MissPhantom
                                     : query->amend_nonzero   ? Q::MissAmend
                                     : query->size_slots > 1  ? Q::MissSlots
                                                              : Q::MissAccumulated;
            }
            if (query->phantom != 0 &&
                VideoCommon::Nx2Direct::Pages::AnyIn(
                    query->guest_address,
                    True(query->flags & VideoCommon::QueryFlagBits::HasTimestamp) ? 16 : 4)) {
                // The GPU's copy into direct memory would be the raw count, without the phantom
                // samples: the CPU writes the report (WriteReport).
                continue;
            }
            auto loc_data = offsets[query->start_bank_id];
            sync_values_stash[sync_value_slot].emplace_back(HostSyncValues{
                .address = query->guest_address,
                .size = SamplesQueryBank::QUERY_SIZE,
                .offset =
                    loc_data.second + (query->start_slot - loc_data.first + query->size_slots - 1) *
                                          SamplesQueryBank::QUERY_SIZE,
                .query = q,
                .timestamp = True(query->flags & VideoCommon::QueryFlagBits::HasTimestamp),
            });
        }

        if (has_multi_queries) {
            const size_t min_accumulation_limit =
                (std::min)(first_accumulation_checkpoint, num_slots_used);
            const size_t max_accumulation_limit =
                (std::max)(last_accumulation_checkpoint, num_slots_used);
            const size_t intermediary_buffer_index = ObtainBuffer<false>(num_slots_used);
            resolve_buffers.push_back(intermediary_buffer_index);
            queries_prefix_scan_pass->Run(*accumulation_buffer, *buffers[intermediary_buffer_index],
                                          *buffers[resolve_buffer_index], num_slots_used,
                                          min_accumulation_limit, max_accumulation_limit);

        } else {
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
            scheduler.Record([buffer = *accumulation_buffer](vk::CommandBuffer cmdbuf) {
                cmdbuf.FillBuffer(buffer, 0, 8, 0);
            });
        }

        ReplicateCurrentQueryIfNeeded();
        std::function<void()> func([this] { amend_value = accumulation_value; });
        rasterizer->SyncOperation(std::move(func));
        amend_maybe_nonzero = accumulation_maybe_nonzero;
        AbandonCurrentQuery();
        num_slots_used = 0;
        first_accumulation_checkpoint = (std::numeric_limits<size_t>::max)();
        last_accumulation_checkpoint = 0;
        accumulation_since_last_sync = has_multi_queries;
        pending_sync.clear();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        [[maybe_unused]] std::optional<u32> subreport) override {
        PauseCounter();
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        new_query->phantom = static_cast<u32>(phantom_samples);
        if (occl_check != 0 && !no_host_occlusion) {
            RecordCheck(index);
        }
        if (phantom_samples != 0) [[unlikely]] {
            VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::UnbuiltSkipPhantomReports,
                                       [address] {
                                           return fmt::format("Z-pass report to {:#x} includes "
                                                              "phantom samples",
                                                              address);
                                       });
        }
        if (!current_query) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclReportsNoHost);
            if (no_host_occlusion) {
                new_query->value = no_host_occlusion_value;
            }
            new_query->stream_miss = VideoCommon::QueryBase::MissNoHost;
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        new_query->start_bank_id = current_query->start_bank_id;
        new_query->size_banks = current_query->size_banks;
        new_query->start_slot = current_query->start_slot;
        new_query->size_slots = current_query->size_slots;
        ApplyBankOp(new_query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->AddReference(amount);
        });
        pending_sync.push_back(index);
        pending_flush_queries.push_back(index);
        return index;
    }

    void NoteReportQueued(size_t query_id) override {
        auto* query = GetQuery(query_id);
        // A report with phantom samples is written by the CPU only: never a host compare's operand.
        query->amend_nonzero = amend_maybe_nonzero || query->phantom != 0;
        if (query->amend_nonzero) {
            u8 expected = VideoCommon::QueryBase::ValueInStream;
            std::atomic_ref{query->value_in_stream}.compare_exchange_strong(
                expected, VideoCommon::QueryBase::ValueNotInStream, std::memory_order_relaxed);
            if (query->stream_miss == VideoCommon::QueryBase::MissNoHost) {
                // Its fence adds the carried count (or phantom samples).
                query->stream_miss = query->phantom != 0 ? VideoCommon::QueryBase::MissPhantom
                                                         : VideoCommon::QueryBase::MissAmend;
            }
        }
        accumulation_maybe_nonzero = true; // the operation sets accumulation_value to the value
    }

    bool HasActiveCounter() const override {
        // Samples counted since the last reset, also once a WFI (PresyncWrites) carried them
        // into amend_value / the accumulation buffer and let the query go: a reset drops them.
        return samples_since_reset || current_query != nullptr;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        PauseCounter();
        current_bank->Close();
        {
            std::scoped_lock lk(flush_guard);
            pending_flush_sets.emplace_back(std::move(pending_flush_queries));
        }
    }

    void PopUnsyncedQueries() override {
        std::vector<size_t> current_flush_queries;
        {
            std::scoped_lock lk(flush_guard);
            current_flush_queries = std::move(pending_flush_sets.front());
            pending_flush_sets.pop_front();
        }
        ApplyBanksWideOp<false>(
            current_flush_queries,
            [](SamplesQueryBank* bank, size_t start, size_t amount) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclHostReads);
                bank->Sync(start, amount);
            });
        for (auto q : current_flush_queries) {
            auto* query = GetQuery(q);
            u64 total = 0;
            ApplyBankOp(query, [&total](SamplesQueryBank* bank, size_t start, size_t amount) {
                const auto& results = bank->GetResults();
                for (size_t i = 0; i < amount; i++) {
                    total += results[start + i];
                }
            });
            query->value = total;
            query->PublishFinalValue();
        }
    }

private:
    template <typename Func>
    void ApplyBankOp(VideoCommon::HostQueryBase* query, Func&& func) {
        bank_pool.ForEachBankOf(*query, std::forward<Func>(func));
    }
    TextureCache& texture_cache;
    Tegra::MaxwellDeviceMemoryManager& device_memory; ///< EDEN_NX2_OCCL_CHECK: deposited values
    /// func(bank, first slot, slots) once per bank the queries' slots are in, over the span
    /// they cover. Ordered (a resolve: PresyncWrites lays the slots out in this order, and a
    /// report's value is read at its last slot's place, its slots taken as contiguous): banks in
    /// the order they were reserved, not by id, which repeats out of order once banks are reused
    /// (a query from bank 7 into a reused bank 0 read past its slots).
    template <bool is_ordered, typename Func>
    void ApplyBanksWideOp(std::vector<size_t>& queries, Func&& func) {
        struct Span {
            size_t bank;
            size_t first = (std::numeric_limits<size_t>::max)();
            size_t last = 0;
        };
        std::conditional_t<is_ordered, std::map<u64, Span>, ::Common::unordered_map<size_t, Span>>
            indexer;
        for (auto q : queries) {
            auto* query = GetQuery(q);
            ApplyBankOp(query, [&indexer](SamplesQueryBank* bank, size_t start, size_t amount) {
                const u64 key = is_ordered ? bank->sequence : bank->GetIndex();
                Span& span = indexer.try_emplace(key, Span{bank->GetIndex()}).first->second;
                span.first = (std::min)(span.first, start);
                span.last = (std::max)(span.last, amount + start);
            });
        }
        [[maybe_unused]] size_t previous_bank = 0;
        for (auto& [key, span] : indexer) {
            if constexpr (is_ordered) {
                if (span.bank < previous_bank) {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclResolveWraps);
                }
                previous_bank = span.bank;
            }
            func(&bank_pool.GetBank(span.bank), span.first, span.last - span.first);
        }
    }

    void ReserveBank() {
        current_bank_id =
            bank_pool.ReserveBank([this](auto& queue, size_t index) {
                queue.emplace_back(device, scheduler, index);
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclBanksNew);
                if (index + 1 >= 16 && std::has_single_bit(index + 1)) {
                    LOG_INFO(Render_Vulkan, "occl: {} sample query banks", index + 1);
                }
            });
        if (current_bank) {
            current_bank->next_bank = current_bank_id + 1;
        }
        current_bank = &bank_pool.GetBank(current_bank_id);
        current_bank->sequence = ++bank_sequence;
        current_query_pool = current_bank->GetInnerPool();
    }

    size_t ReserveBankSlot() {
        if (!current_bank || current_bank->IsClosed()) {
            ReserveBank();
        }
        auto [built, index] = current_bank->Reserve();
        current_bank_slot = index;
        return index;
    }

    void ReserveHostQuery() {
        size_t new_slot = ReserveBankSlot();
        current_bank->AddReference(1);
        num_slots_used++;
        if (occl_check != 0) {
            NoteCheckSlot(new_slot);
        }
        if (current_query) {
            size_t bank_id = current_query->start_bank_id;
            size_t banks_set = current_query->size_banks - 1;
            bool found = bank_id == current_bank_id;
            while (!found && banks_set > 0) {
                SamplesQueryBank& some_bank = bank_pool.GetBank(bank_id);
                bank_id = some_bank.next_bank - 1;
                found = bank_id == current_bank_id;
                banks_set--;
            }
            if (!found) {
                current_query->size_banks++;
            }
            current_query->size_slots++;
        } else {
            current_query_id = BuildQuery();
            current_query = GetQuery(current_query_id);
            current_query->start_bank_id = static_cast<u32>(current_bank_id);
            current_query->size_banks = 1;
            current_query->start_slot = new_slot;
            current_query->size_slots = 1;
        }
    }

    void Free(size_t query_id) override {
        if (occl_check != 0) {
            CheckReport(query_id);
        }
        std::scoped_lock lk(guard);
        auto* query = GetQuery(query_id);
        ApplyBankOp(query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->CloseReference(amount);
        });
        ReleaseQuery(query_id);
    }

    void AbandonCurrentQuery() {
        if (!current_query) {
            return;
        }
        Free(current_query_id);
        current_query = nullptr;
        current_query_id = 0;
    }

    void ReplicateCurrentQueryIfNeeded() {
        if (pending_sync.empty()) {
            return;
        }
        if (!current_query) {
            return;
        }
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = 0;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        new_query->start_bank_id = current_query->start_bank_id;
        new_query->size_banks = current_query->size_banks;
        new_query->start_slot = current_query->start_slot;
        new_query->size_slots = current_query->size_slots;
        ApplyBankOp(new_query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->AddReference(amount);
        });
        pending_flush_queries.push_back(index);
        std::function<void()> func([this, index] {
            auto* query = GetQuery(index);
            query->value += GetAmendValue();
            SetAccumulationValue(query->value);
            Free(index);
        });
        rasterizer->SyncOperation(std::move(func));
        accumulation_maybe_nonzero = true;
    }

    /// CloseCounter past the bound with no report pending: the running query is synced as a
    /// report's sync would sync it (bda09fbc77 -> cfa945eaf3 -> 8483917f19). A query over its
    /// slots goes through PresyncWrites, which resolves them into the accumulation buffer (GPU)
    /// and, through the replica, amend_value (fence timeline), and lets the running query go; it
    /// writes no guest memory (guest_address 0). The resolve covers only the running query's
    /// slots: they are every slot since the last guest reset or sync, and after a reset the
    /// accumulation starts from zero, not from what the last sync left.
    void CarryRunningQuery() {
        const size_t carry = BuildQuery();
        auto* query = GetQuery(carry);
        query->guest_address = 0;
        query->value = 0;
        query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        query->start_bank_id = current_query->start_bank_id;
        query->size_banks = current_query->size_banks;
        query->start_slot = current_query->start_slot;
        query->size_slots = current_query->size_slots;
        ApplyBankOp(query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->AddReference(amount);
        });
        pending_sync.push_back(carry);
        if (first_accumulation_checkpoint <= num_slots_used) {
            // A guest reset since the last sync (ResetCounter's checkpoint).
            scheduler.RequestOutsideRenderPassOperationContext(
                VideoCommon::Nx2Perf::BreakReason::Query);
            scheduler.Record([buffer = *accumulation_buffer](vk::CommandBuffer cmdbuf) {
                // After the last prefix scan's write to it.
                static constexpr VkMemoryBarrier scan_barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, scan_barrier);
                cmdbuf.FillBuffer(buffer, 0, 8, 0);
            });
        }
        num_slots_used = current_query->size_slots;
        first_accumulation_checkpoint = (std::numeric_limits<size_t>::max)();
        last_accumulation_checkpoint = 0;
        PresyncWrites();
        // Its stash holds no value (the carry is skipped there), and a later NotifyWFI for another
        // streamer's sync runs SyncWrites without a new PresyncWrites here.
        sync_values_stash.clear();
        Free(carry);
    }

    /// EDEN_NX2_OCCL_CHECK ledger (recording thread): a slot begun in the guest's epoch, its bank
    /// kept alive by a reference until the epoch ends. Past 4096 slots or 16 banks the epoch goes
    /// unchecked: KosmicKrisp has 32768 occlusion queries (128 banks) in all, and fences close
    /// banks early, so a long epoch's slots may lie in many banks.
    void NoteCheckSlot(size_t slot) {
        if (check_epoch_overflow) {
            return;
        }
        if (check_epoch.empty() || check_epoch.back().bank != current_bank_id) {
            ++check_epoch_banks;
        }
        if (check_epoch.size() >= 4096 || check_epoch_banks > 16) {
            ReleaseCheckEpoch();
            check_epoch_overflow = true;
            return;
        }
        current_bank->AddReference(1);
        check_epoch.push_back({static_cast<u32>(current_bank_id), static_cast<u32>(slot)});
    }

    void ReleaseCheckEpoch() {
        for (const CheckSlot& slot : check_epoch) {
            bank_pool.GetBank(slot.bank).CloseReference(1);
        }
        check_epoch.clear();
        check_epoch_banks = 0;
        check_epoch_overflow = false;
    }

    /// A report (WriteCounter): its expected value is the sum of the epoch's slots so far.
    void RecordCheck(size_t query_id) {
        if (check_epoch_overflow) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckSkipped);
            return;
        }
        for (const CheckSlot& slot : check_epoch) {
            bank_pool.GetBank(slot.bank).AddReference(1);
        }
        std::scoped_lock lock{check_mutex};
        check_records.insert_or_assign(
            query_id, CheckRecord{scheduler.CurrentTick(), check_epoch, GetQuery(query_id)->phantom});
    }

    /// At the report's free (the fencing thread, after its fence wrote the value): the value
    /// against the ledger's sum. Frees before the report's work completed (no final value yet)
    /// only drop the record.
    void CheckReport(size_t query_id) {
        CheckRecord record;
        std::optional<u64> copied; // the GPU copy's bytes (SnapshotQueryCopies), when readable
        u32 copied_size = 0;
        {
            if (const auto snap = runtime.TakeQueryCopySnapshot(query_id)) {
                copied = snap->first;
                copied_size = snap->second;
            }
            std::scoped_lock lock{check_mutex};
            const auto it = check_records.find(query_id);
            if (it == check_records.end()) {
                return;
            }
            record = std::move(it->second);
            check_records.erase(it);
        }
        SCOPE_EXIT {
            for (const CheckSlot& slot : record.slots) {
                bank_pool.GetBank(slot.bank).CloseReference(1);
            }
        };
        auto* const query = GetQuery(query_id);
        const auto flags = std::atomic_ref<VideoCommon::QueryFlagBits>{query->flags}.load(
            std::memory_order_acquire);
        if (!scheduler.IsFree(record.tick) || True(flags & VideoCommon::QueryFlagBits::IsInvalidated) ||
            False(flags & VideoCommon::QueryFlagBits::IsFinalValueSynced)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckSkipped);
            return;
        }
        u64 expected = 0;
        for (size_t i = 0; i < record.slots.size();) {
            const CheckSlot first = record.slots[i];
            size_t run = 1;
            while (i + run < record.slots.size() && record.slots[i + run].bank == first.bank &&
                   record.slots[i + run].slot == first.slot + run) {
                ++run;
            }
            const auto sum = bank_pool.GetBank(first.bank).SumResults(first.slot, run);
            if (!sum) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckSkipped);
                return;
            }
            expected += *sum;
            i += run;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckReports);
        // The GPU's copy of the value (the bytes a host compare or a shader read before the
        // fence) against the fence value.
        if (copied) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckCopies);
            const u64 mask = copied_size >= sizeof(u64) ? ~u64{0}
                                                        : (u64{1} << (copied_size * 8)) - 1;
            if (*copied != (query->value & mask)) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckCopyMismatch);
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckMismatch);
                if (check_mismatch_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
                    LOG_WARNING(Render_Vulkan,
                                "occl check: GPU copy of report {:#x} wrote {} value {} expected "
                                "{} ({} bytes, flags {:#x})",
                                query->guest_address, *copied, query->value, expected,
                                copied_size, static_cast<u32>(flags));
                }
            }
        }
        // The bytes in guest memory too (a GPU copy into direct memory writes them, else the
        // CPU): its low word, unless a newer report to the address took over.
        if (query->guest_address != 0 && False(flags & VideoCommon::QueryFlagBits::IsRewritten)) {
            u32 deposited{};
            if (const u8* const pointer = device_memory.GetPointer<u8>(query->guest_address)) {
                std::memcpy(&deposited, pointer, sizeof(deposited));
                if (deposited != static_cast<u32>(expected + record.phantom)) {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckMismatch);
                    if (check_mismatch_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
                        LOG_WARNING(Render_Vulkan,
                                    "occl check: report {:#x} deposited {} expected {} (value {}, "
                                    "flags {:#x})",
                                    query->guest_address, deposited, expected + record.phantom,
                                    query->value,
                                    static_cast<u32>(flags));
                    }
                }
            }
        }
        if (query->value == expected) {
            return;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckMismatch);
        if (query->value == 0) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckZero);
        }
        if (check_mismatch_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(Render_Vulkan,
                        "occl check: report {:#x} value {} expected {} ({} slots since the guest "
                        "reset, flags {:#x})",
                        query->guest_address, query->value, expected, record.slots.size(),
                        static_cast<u32>(flags));
        }
    }

    template <bool is_resolve>
    size_t ObtainBuffer(size_t num_needed) {
        const size_t log_2 = std::max<size_t>(11U, Common::Log2Ceil(num_needed));
        if constexpr (is_resolve) {
            if (resolve_table[log_2] != 0) {
                return resolve_table[log_2] - 1;
            }
        } else {
            if (intermediary_table[log_2] != 0) {
                return intermediary_table[log_2] - 1;
            }
        }
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = SamplesQueryBank::QUERY_SIZE * (1ULL << log_2),
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffers.emplace_back(memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal));
        if constexpr (is_resolve) {
            resolve_table[log_2] = buffers.size();
        } else {
            intermediary_table[log_2] = buffers.size();
        }
        return buffers.size() - 1;
    }

    QueryCacheRuntime& runtime;
    VideoCore::RasterizerInterface* rasterizer;
    const Device& device;
    Scheduler& scheduler;
    const MemoryAllocator& memory_allocator;
    VideoCommon::BankPool<SamplesQueryBank> bank_pool;
    std::deque<vk::Buffer> buffers;
    std::array<size_t, 32> resolve_table{};
    std::array<size_t, 32> intermediary_table{};
    vk::Buffer accumulation_buffer;
    std::deque<std::vector<HostSyncValues>> sync_values_stash;
    std::vector<size_t> resolve_buffers;

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    std::vector<size_t> pending_flush_queries;
    std::deque<std::vector<size_t>> pending_flush_sets;

    // State Machine
    size_t current_bank_slot;
    size_t current_bank_id;
    SamplesQueryBank* current_bank;
    VkQueryPool current_query_pool;
    size_t current_query_id;
    size_t num_slots_used{};
    size_t first_accumulation_checkpoint{};
    size_t last_accumulation_checkpoint{};
    /// A host query began since the last ResetCounter: a reset would drop counted samples.
    bool samples_since_reset{};
    /// AddPhantomSamples since the guest's last reset: later reports include them.
    u64 phantom_samples{};
    u64 additive_phantoms{}; ///< this epoch's additive phantom samples (NoteAdditivePhantoms)
    bool accumulation_since_last_sync{};
    /// The fence timeline's accumulation_value / amend_value as of the newest operation queued
    /// (in queue order, on this thread): false only while surely zero. Report operations add
    /// amend_value; the single-slot copies into the cache buffer don't (PresyncWrites).
    bool accumulation_maybe_nonzero{};
    bool amend_maybe_nonzero{};
    VideoCommon::HostQueryBase* current_query;
    bool has_started{};
    std::mutex flush_guard;
    std::optional<QueriesPrefixScanPass> queries_prefix_scan_pass;
    u64 bank_sequence{};           ///< The last bank's SamplesQueryBank::sequence
    size_t running_banks_max{};    ///< Most banks a running query held at a submit (logged)

    // EDEN_NX2_OCCL_CHECK
    struct CheckSlot {
        u32 bank;
        u32 slot;
    };
    struct CheckRecord {
        u64 tick{}; ///< The report was recorded in this tick
        std::vector<CheckSlot> slots;
        u64 phantom{}; ///< The report's phantom samples (QueryBase::phantom)
    };
    std::vector<CheckSlot> check_epoch; ///< Slots since the guest's last reset (recording thread)
    size_t check_epoch_banks{}; ///< Bank changes along check_epoch
    bool check_epoch_overflow{};
    std::mutex check_mutex; ///< check_records: recorded here, checked by the fencing thread
    ::Common::unordered_map<size_t, CheckRecord> check_records;
    std::atomic<u32> check_mismatch_logs{};
};

// Transform feedback queries
class TFBQueryBank : public VideoCommon::BankBase {
public:
    static constexpr size_t BANK_SIZE = 1024;
    static constexpr size_t QUERY_SIZE = 4;
    explicit TFBQueryBank(Scheduler& scheduler_, const MemoryAllocator& memory_allocator,
                          size_t index_)
        : BankBase(BANK_SIZE), scheduler{scheduler_}, index{index_} {
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = QUERY_SIZE * BANK_SIZE,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
    }

    ~TFBQueryBank() = default;

    void Reset() override {
        ASSERT(references == 0);
        VideoCommon::BankBase::Reset();
    }

    void AddReference(size_t how_many = 1) {
        BankBase::AddReference(how_many);
        last_used_tick = scheduler.CurrentTick();
    }

    [[nodiscard]] bool IsDead() const {
        return BankBase::IsDead() && scheduler.IsFreeRecorded(last_used_tick);
    }

    void Sync(StagingBufferRef& stagging_buffer, size_t extra_offset, size_t start, size_t size) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QueryResolve);
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
        scheduler.Record([this, dst_buffer = stagging_buffer.buffer, extra_offset, start,
                          size](vk::CommandBuffer cmdbuf) {
            std::array<VkBufferCopy, 1> copy{VkBufferCopy{
                .srcOffset = start * QUERY_SIZE,
                .dstOffset = extra_offset,
                .size = size * QUERY_SIZE,
            }};
            cmdbuf.CopyBuffer(*buffer, dst_buffer, copy);
        });
    }

    size_t GetIndex() const {
        return index;
    }

    VkBuffer GetBuffer() const {
        return *buffer;
    }

private:
    Scheduler& scheduler;
    const size_t index;
    vk::Buffer buffer;
    u64 last_used_tick{};
};

class PrimitivesSucceededStreamer;

class TFBCounterStreamer : public BaseStreamer {
public:
    explicit TFBCounterStreamer(size_t id_, QueryCacheRuntime& runtime_, const Device& device_,
                                Scheduler& scheduler_, const MemoryAllocator& memory_allocator_,
                                StagingBufferPool& staging_pool_)
        : BaseStreamer(id_), runtime{runtime_}, device{device_}, scheduler{scheduler_},
          memory_allocator{memory_allocator_}, staging_pool{staging_pool_} {
        buffers_count = 0;
        current_bank = nullptr;
        counter_buffers.fill(VK_NULL_HANDLE);
        offsets.fill(0);
        last_queries.fill(0);
        last_queries_stride.fill(1);
        stream_to_slot.fill(INVALID_SLOT);
        VkBufferUsageFlags counter_buffer_usage =
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (device.IsExtTransformFeedbackSupported()) {
            counter_buffer_usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
        }
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = TFBQueryBank::QUERY_SIZE * NUM_STREAMS,
            .usage = counter_buffer_usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };

        counters_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        for (auto& c : counter_buffers) {
            c = *counters_buffer;
        }
        size_t base_offset = 0;
        for (auto& o : offsets) {
            o = base_offset;
            base_offset += TFBQueryBank::QUERY_SIZE;
        }
    }

    ~TFBCounterStreamer() = default;

    void StartCounter() override {
        if (!device.IsExtTransformFeedbackSupported()) {
            return;
        }
        FlushBeginTFB();
        has_started = true;
    }

    void PauseCounter() override {
        CloseCounter();
    }

    void ResetCounter() override {
        CloseCounter();
    }

    void CloseCounter() override {
        if (has_flushed_end_pending) {
            if (scheduler.IsRenderPassActive()) {
                FlushEndTFB();
            }
        }
        runtime.View3DRegs([this](Maxwell3D& maxwell3d) {
            if (maxwell3d.regs.transform_feedback_enabled == 0) {
                streams_mask = 0;
                has_started = false;
            }
        });
    }

    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    void SyncWrites() override {
        CloseCounter();
        ::Common::unordered_map<size_t, std::vector<HostSyncValues>> sync_values_stash;
        for (auto q : pending_sync) {
            auto* query = GetQuery(q);
            if (True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                continue;
            }
            if (True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated)) {
                continue;
            }
            query->SetFlags(VideoCommon::QueryFlagBits::IsHostSynced);
            sync_values_stash.try_emplace(query->start_bank_id);
            sync_values_stash[query->start_bank_id].emplace_back(HostSyncValues{
                .address = query->guest_address,
                .size = TFBQueryBank::QUERY_SIZE,
                .offset = query->start_slot * TFBQueryBank::QUERY_SIZE,
                .query = q,
                .timestamp = True(query->flags & VideoCommon::QueryFlagBits::HasTimestamp),
            });
        }
        for (auto& p : sync_values_stash) {
            auto& bank = bank_pool.GetBank(p.first);
            runtime.template SyncValues<HostSyncValues>(p.second, bank.GetBuffer());
            MarkDirectWritten(p.second, [this](size_t q) { return GetQuery(q); });
        }
        pending_sync.clear();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport_) override {
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        if (!device.IsExtTransformFeedbackSupported()) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        if (!subreport_) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t subreport = static_cast<size_t>(*subreport_);
        if (subreport >= NUM_STREAMS) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        last_queries[subreport] = address;
        if ((streams_mask & (1ULL << subreport)) == 0) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t slot = stream_to_slot[subreport];
        if (slot >= NUM_STREAMS) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }

        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
        CloseCounter();
        auto [bank_slot, data_slot] = ProduceCounterBuffer(slot);
        new_query->start_bank_id = static_cast<u32>(bank_slot);
        new_query->size_banks = 1;
        new_query->start_slot = static_cast<u32>(data_slot);
        new_query->size_slots = 1;
        pending_sync.push_back(index);
        pending_flush_queries.push_back(index);
        return index;
    }

    std::optional<std::pair<DAddr, size_t>> GetLastQueryStream(size_t stream) {
        if (stream >= NUM_STREAMS) {
            return std::nullopt;
        }
        if (last_queries[stream] != 0) {
            std::pair<DAddr, size_t> result(last_queries[stream], last_queries_stride[stream]);
            return result;
        }
        return std::nullopt;
    }

    Maxwell3D::Regs::PrimitiveTopology GetOutputTopology() const {
        return out_topology;
    }

    u32 GetPatchVertices() const {
        return patch_vertices;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        CloseCounter();
        auto staging_ref = staging_pool.Request(
            pending_flush_queries.size() * TFBQueryBank::QUERY_SIZE, MemoryUsage::Download, true);
        size_t offset_base = staging_ref.offset;
        for (auto q : pending_flush_queries) {
            auto* query = GetQuery(q);
            auto& bank = bank_pool.GetBank(query->start_bank_id);
            bank.Sync(staging_ref, offset_base, query->start_slot, 1);
            offset_base += TFBQueryBank::QUERY_SIZE;
            bank.CloseReference();
        }
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
        scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   vk::PIPELINE_STAGE_HOST, 0, WRITE_BARRIER);
        });

        std::scoped_lock lk(flush_guard);
        for (auto& str : free_queue) {
            staging_pool.FreeDeferred(str);
        }
        free_queue.clear();
        download_buffers.emplace_back(staging_ref);
        pending_flush_sets.emplace_back(std::move(pending_flush_queries));
    }

    void PopUnsyncedQueries() override {
        StagingBufferRef staging_ref;
        std::vector<size_t> flushed_queries;
        {
            std::scoped_lock lk(flush_guard);
            staging_ref = download_buffers.front();
            flushed_queries = std::move(pending_flush_sets.front());
            download_buffers.pop_front();
            pending_flush_sets.pop_front();
        }

        size_t offset_base = staging_ref.offset;
        for (auto q : flushed_queries) {
            auto* query = GetQuery(q);
            u32 result = 0;
            std::memcpy(&result, staging_ref.mapped_span.data() + offset_base, sizeof(u32));
            query->value = static_cast<u64>(result);
            query->PublishFinalValue();
            offset_base += TFBQueryBank::QUERY_SIZE;
        }

        {
            std::scoped_lock lk(flush_guard);
            free_queue.emplace_back(staging_ref);
        }
    }

private:
    void FlushBeginTFB() {
        if (!device.IsExtTransformFeedbackSupported()) [[unlikely]] {
            return;
        }
        if (has_flushed_end_pending) [[unlikely]] {
            return;
        }
        has_flushed_end_pending = true;
        // Refresh buffers state before beginning transform feedback so counters are up-to-date
        UpdateBuffers();
        if (!has_started || buffers_count == 0) {
            // No counter buffers available: begin without counters
            scheduler.Record([](vk::CommandBuffer cmdbuf) {
                cmdbuf.BeginTransformFeedbackEXT(0, 0, nullptr, nullptr);
            });
            return;
        }
        static constexpr VkMemoryBarrier COUNTER_RESUME_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
            .dstAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT,
        };
        scheduler.Record([this, total = static_cast<u32>(buffers_count)](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                   VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, 0,
                                   COUNTER_RESUME_BARRIER);
            cmdbuf.BeginTransformFeedbackEXT(0, total, counter_buffers.data(), offsets.data());
        });
    }

    void FlushEndTFB() {
        if (!device.IsExtTransformFeedbackSupported()) [[unlikely]] {
            return;
        }
        if (!has_flushed_end_pending) [[unlikely]] {
            UNREACHABLE();
            return;
        }
        has_flushed_end_pending = false;

        if (buffers_count == 0) {
            LOG_DEBUG(Render_Vulkan, "EndTransformFeedbackEXT called with no counters (buffers_count=0)");
            scheduler.Record([](vk::CommandBuffer cmdbuf) {
                cmdbuf.EndTransformFeedbackEXT(0, 0, nullptr, nullptr);
            });
        } else {
            LOG_DEBUG(Render_Vulkan, "EndTransformFeedbackEXT called with counters (buffers_count={})", buffers_count);
            scheduler.Record([this,
                              total = static_cast<u32>(buffers_count)](vk::CommandBuffer cmdbuf) {
                cmdbuf.EndTransformFeedbackEXT(0, total, counter_buffers.data(), offsets.data());
            });
        }
    }

    void UpdateBuffers() {
        last_queries.fill(0);
        last_queries_stride.fill(1);
        stream_to_slot.fill(INVALID_SLOT);
        streams_mask = 0; // reset previously recorded streams
        runtime.View3DRegs([this](Maxwell3D& maxwell3d) {
            buffers_count = 0;
            out_topology = maxwell3d.draw_manager.draw_state.topology;
            patch_vertices = (std::max)(maxwell3d.regs.patch_vertices, 1U);
            if (out_topology == Maxwell3D::Regs::PrimitiveTopology::Patches) {
                switch (maxwell3d.regs.tessellation.params.output_primitives.Value()) {
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Points:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::Points;
                    break;
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Lines:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::LineStrip;
                    break;
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Triangles_CW:
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Triangles_CCW:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::TriangleStrip;
                    break;
                }
            }
            for (size_t i = 0; i < Maxwell3D::Regs::NumTransformFeedbackBuffers; i++) {
                const auto& tf = maxwell3d.regs.transform_feedback;
                if (tf.buffers[i].enable == 0) {
                    continue;
                }
                buffers_count = std::max<size_t>(buffers_count, i + 1);
                const size_t stream = tf.controls[i].stream;
                if (stream >= last_queries_stride.size()) {
                    LOG_WARNING(Render_Vulkan, "TransformFeedback stream {} out of range", stream);
                    continue;
                }
                if ((streams_mask & (1ULL << stream)) != 0) {
                    continue;
                }
                last_queries_stride[stream] = tf.controls[i].stride;
                stream_to_slot[stream] = i;
                streams_mask |= 1ULL << stream;
            }
        });
    }

    std::pair<size_t, size_t> ProduceCounterBuffer(size_t slot_index) {
        if (current_bank == nullptr || current_bank->IsClosed()) {
            current_bank_id =
                bank_pool.ReserveBank([this](auto& queue, size_t index) {
                    queue.emplace_back(scheduler, memory_allocator, index);
                });
            current_bank = &bank_pool.GetBank(current_bank_id);
        }
        auto [dont_care, other] = current_bank->Reserve();
        const size_t slot = other; // workaround to compile bug.
        current_bank->AddReference();

        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
        };
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
        scheduler.Record([dst_buffer = current_bank->GetBuffer(),
                          src_buffer = counter_buffers[slot_index],
                          src_offset = offsets[slot_index],
                          slot](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
            std::array<VkBufferCopy, 1> copy{VkBufferCopy{
                .srcOffset = src_offset,
                .dstOffset = slot * TFBQueryBank::QUERY_SIZE,
                .size = TFBQueryBank::QUERY_SIZE,
            }};
            cmdbuf.CopyBuffer(src_buffer, dst_buffer, copy);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, WRITE_BARRIER);
        });
        return {current_bank_id, slot};
    }

    friend class PrimitivesSucceededStreamer;

    static constexpr size_t NUM_STREAMS = 4;
    static constexpr size_t INVALID_SLOT = NUM_STREAMS;

    QueryCacheRuntime& runtime;
    const Device& device;
    Scheduler& scheduler;
    const MemoryAllocator& memory_allocator;
    StagingBufferPool& staging_pool;
    VideoCommon::BankPool<TFBQueryBank> bank_pool;
    size_t current_bank_id;
    TFBQueryBank* current_bank;
    vk::Buffer counters_buffer;

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    std::vector<size_t> pending_flush_queries;
    std::deque<StagingBufferRef> download_buffers;
    std::deque<std::vector<size_t>> pending_flush_sets;
    std::vector<StagingBufferRef> free_queue;
    std::mutex flush_guard;

    // state machine
    bool has_started{};
    bool has_flushed_end_pending{};
    size_t buffers_count{};
    std::array<VkBuffer, NUM_STREAMS> counter_buffers{};
    std::array<VkDeviceSize, NUM_STREAMS> offsets{};
    std::array<DAddr, NUM_STREAMS> last_queries;
    std::array<size_t, NUM_STREAMS> last_queries_stride;
    std::array<size_t, NUM_STREAMS> stream_to_slot;
    Maxwell3D::Regs::PrimitiveTopology out_topology;
    u32 patch_vertices{1};
    u64 streams_mask;
};

class PrimitivesQueryBase : public VideoCommon::QueryBase {
public:
    // Default constructor
    PrimitivesQueryBase()
        : VideoCommon::QueryBase(0, VideoCommon::QueryFlagBits::IsHostManaged, 0) {}

    // Parameterized constructor
    PrimitivesQueryBase(bool has_timestamp, DAddr address)
        : VideoCommon::QueryBase(address, VideoCommon::QueryFlagBits::IsHostManaged, 0) {
        if (has_timestamp) {
            flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
    }

    u64 stride{};
    DAddr dependant_address{};
    Maxwell3D::Regs::PrimitiveTopology topology{Maxwell3D::Regs::PrimitiveTopology::Points};
    u32 patch_vertices{1};
    size_t dependant_index{};
    bool dependant_manage{};
};

class PrimitivesSucceededStreamer : public VideoCommon::SimpleStreamer<PrimitivesQueryBase> {
public:
    explicit PrimitivesSucceededStreamer(size_t id_, QueryCacheRuntime& runtime_,
                                         TFBCounterStreamer& tfb_streamer_,
                                         Tegra::MaxwellDeviceMemoryManager& device_memory_)
        : VideoCommon::SimpleStreamer<PrimitivesQueryBase>(id_), runtime{runtime_},
          tfb_streamer{tfb_streamer_}, device_memory{device_memory_} {
        MakeDependent(&tfb_streamer);
    }

    ~PrimitivesSucceededStreamer() = default;

    void ResetCounter() override {
        tfb_streamer.ResetCounter();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport_) override {
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        if (!subreport_) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t subreport = static_cast<size_t>(*subreport_);
        auto dependant_address_opt = tfb_streamer.GetLastQueryStream(subreport);
        bool must_manage_dependance = false;
        new_query->topology = tfb_streamer.GetOutputTopology();
        new_query->patch_vertices = tfb_streamer.GetPatchVertices();
        if (dependant_address_opt) {
            auto [dep_address, stride] = *dependant_address_opt;
            new_query->dependant_address = dep_address;
            new_query->stride = stride;
        } else {
            new_query->dependant_index =
                tfb_streamer.WriteCounter(address, has_timestamp, value, subreport_);
            auto* dependant_query = tfb_streamer.GetQuery(new_query->dependant_index);
            dependant_query->SetFlags(VideoCommon::QueryFlagBits::IsInvalidated);
            must_manage_dependance = true;
            if (True(dependant_query->flags & VideoCommon::QueryFlagBits::IsFinalValueSynced)) {
                new_query->value = 0;
                new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
                if (must_manage_dependance) {
                    tfb_streamer.Free(new_query->dependant_index);
                }
                return index;
            }
            new_query->stride = 1;
            runtime.View3DRegs([new_query, subreport](Maxwell3D& maxwell3d) {
                new_query->patch_vertices = (std::max)(maxwell3d.regs.patch_vertices, 1U);
                for (size_t i = 0; i < Maxwell3D::Regs::NumTransformFeedbackBuffers; i++) {
                    const auto& tf = maxwell3d.regs.transform_feedback;
                    if (tf.buffers[i].enable == 0) {
                        continue;
                    }
                    if (tf.controls[i].stream != subreport) {
                        continue;
                    }
                    new_query->stride = tf.controls[i].stride;
                    break;
                }
            });
        }

        new_query->dependant_manage = must_manage_dependance;
        pending_flush_queries.push_back(index);
        return index;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        std::scoped_lock lk(flush_guard);
        pending_flush_sets.emplace_back(std::move(pending_flush_queries));
        pending_flush_queries.clear();
    }

    void PopUnsyncedQueries() override {
        std::vector<size_t> flushed_queries;
        {
            std::scoped_lock lk(flush_guard);
            flushed_queries = std::move(pending_flush_sets.front());
            pending_flush_sets.pop_front();
        }

        for (auto q : flushed_queries) {
            auto* query = GetQuery(q);
            if (True(query->flags & VideoCommon::QueryFlagBits::IsFinalValueSynced)) {
                continue;
            }

            u64 num_vertices = 0;
            // Protect against stride == 0 (avoid divide-by-zero). Use fallback stride=1 and warn.
            u64 safe_stride = query->stride == 0 ? 1 : query->stride;
            if (query->stride == 0) {
                LOG_WARNING(Render_Vulkan, "TransformFeedback query has stride 0; using 1 to avoid div-by-zero (addr={:#x})", query->dependant_address);
            }
            if (query->dependant_manage) {
                auto* dependant_query = tfb_streamer.GetQuery(query->dependant_index);
                num_vertices = dependant_query->value / safe_stride;
                tfb_streamer.Free(query->dependant_index);
            } else {
                u8* pointer = device_memory.GetPointer<u8>(query->dependant_address);
                if (pointer != nullptr) {
                    u32 result;
                    std::memcpy(&result, pointer, sizeof(u32));
                    num_vertices = static_cast<u64>(result) / safe_stride;
                }
            }
            query->value = [&]() -> u64 {
                const auto saturating_subtract = [](u64 value, u64 amount) {
                    return value > amount ? value - amount : 0;
                };
                switch (query->topology) {
                case Maxwell3D::Regs::PrimitiveTopology::Points:
                    return num_vertices;
                case Maxwell3D::Regs::PrimitiveTopology::Lines:
                    return num_vertices / 2;
                case Maxwell3D::Regs::PrimitiveTopology::LineLoop:
                    return num_vertices > 1 ? num_vertices : 0;
                case Maxwell3D::Regs::PrimitiveTopology::LineStrip:
                    return saturating_subtract(num_vertices, 1);
                case Maxwell3D::Regs::PrimitiveTopology::LinesAdjacency:
                    return num_vertices / 4;
                case Maxwell3D::Regs::PrimitiveTopology::LineStripAdjacency:
                    return saturating_subtract(num_vertices, 3);
                case Maxwell3D::Regs::PrimitiveTopology::Triangles:
                    return num_vertices / 3;
                case Maxwell3D::Regs::PrimitiveTopology::TrianglesAdjacency:
                    return num_vertices / 6;
                case Maxwell3D::Regs::PrimitiveTopology::TriangleFan:
                case Maxwell3D::Regs::PrimitiveTopology::TriangleStrip:
                    return saturating_subtract(num_vertices, 2);
                case Maxwell3D::Regs::PrimitiveTopology::TriangleStripAdjacency:
                    return num_vertices > 4 ? (num_vertices - 4) / 2 : 0;
                case Maxwell3D::Regs::PrimitiveTopology::Quads:
                    return num_vertices / 4;
                case Maxwell3D::Regs::PrimitiveTopology::QuadStrip:
                    return num_vertices > 2 ? (num_vertices - 2) / 2 : 0;
                case Maxwell3D::Regs::PrimitiveTopology::Polygon:
                    return num_vertices >= 3 ? 1U : 0U;
                case Maxwell3D::Regs::PrimitiveTopology::Patches:
                    return num_vertices / std::max<u64>(query->patch_vertices, 1U);
                default:
                    return num_vertices;
                }
            }();
            query->PublishFinalValue();
        }
    }

private:
    QueryCacheRuntime& runtime;
    TFBCounterStreamer& tfb_streamer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    std::vector<size_t> pending_flush_queries;
    std::deque<std::vector<size_t>> pending_flush_sets;
    std::mutex flush_guard;
};

} // namespace

bool OcclCheckStress() {
    return occl_check >= 2;
}

bool OcclCheckStressSubmit() {
    static u32 count{}; // the recording thread's
    return ++count % occl_check == 0;
}

namespace {
/// Hoisted GPU predicates: a GPU predicate whose operands no command of the current command
/// buffer writes (and no CPU write is to sync: the capture-hoist rule) is resolved in the upload
/// command buffer into a slot of its own, without a pass break; plain draws (direct, one
/// instance, not mesh) under it draw indirectly with its flag copied into their instance count,
/// the rest take the slot as the predicate. Refused ones (or a full ring) resolve in place.
/// EDEN_NX2_COND_HOIST=verify (diagnostic): also the in-place resolve into a check slot,
/// compared on the host once done (cond_hoist_verify_*).
bool CondHoistVerify() {
    static const bool verify = [] {
        const char* const value = std::getenv("EDEN_NX2_COND_HOIST");
        return value != nullptr && std::string_view{value} == "verify";
    }();
    return verify;
}
} // namespace

struct QueryCacheRuntimeImpl {
    QueryCacheRuntimeImpl(QueryCacheRuntime& runtime, VideoCore::RasterizerInterface* rasterizer_, Tegra::MaxwellDeviceMemoryManager& device_memory_, Vulkan::BufferCache& buffer_cache_, const Device& device_, const MemoryAllocator& memory_allocator_, Scheduler& scheduler_, StagingBufferPool& staging_pool_, ComputePassDescriptorQueue& compute_pass_descriptor_queue, DescriptorPool& descriptor_pool, TextureCache& texture_cache_)
        : rasterizer{rasterizer_}, device_memory{device_memory_}, buffer_cache{buffer_cache_}
        , device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_}
        , staging_pool{staging_pool_}, guest_streamer(0, runtime)
        , sample_streamer(size_t(QueryType::ZPassPixelCount64), runtime, rasterizer, texture_cache_, device, scheduler, memory_allocator, compute_pass_descriptor_queue, descriptor_pool, device_memory_)
        , tfb_streamer(size_t(QueryType::StreamingByteCount), runtime, device, scheduler, memory_allocator, staging_pool)
        , primitives_succeeded_streamer(size_t(QueryType::StreamingPrimitivesSucceeded), runtime, tfb_streamer, device_memory_)
        , primitives_needed_minus_succeeded_streamer(size_t(QueryType::StreamingPrimitivesNeededMinusSucceeded), runtime, 0u)
        , hcr_setup{}, hcr_is_set{}, is_hcr_running{}, maxwell3d{} {

        hcr_setup.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        hcr_setup.pNext = nullptr;
        hcr_setup.flags = 0;

        VkBufferUsageFlags hcr_buffer_usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (device.IsExtConditionalRendering()) {
            conditional_resolve_pass.emplace(device, scheduler, descriptor_pool, compute_pass_descriptor_queue);
            hcr_buffer_usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        }

        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = sizeof(u32),
            .usage = hcr_buffer_usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        hcr_resolve_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        if (conditional_resolve_pass) {
            hoist_stride = static_cast<u32>(
                (std::max)(VkDeviceSize{32}, device.GetStorageBufferAlignment()));
            const VkBufferCreateInfo ring_ci = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = VkDeviceSize{hoist_stride} * HoistSlots,
                .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            };
            hoist_ring = memory_allocator.CreateBuffer(ring_ci, MemoryUsage::Download);
            hoist_slot_tick.assign(HoistSlots, 0);
        }
    }

    /// A free slot of the hoist ring (its tick done, not the set predicate's flag), or none.
    std::optional<u32> TakeHoistSlot() {
        DrainHoistChecks();
        for (u32 tries = 0; tries < 2; ++tries) {
            const u32 slot = hoist_next;
            hoist_next = (hoist_next + 1) % HoistSlots;
            if (hcr_is_set && hcr_hoisted && slot == hcr_slot) {
                continue;
            }
            // verify: not a slot of a check still to compare (the GPU may have finished its
            // tick since the drain): those are at or past the oldest pending check's tick.
            if (!scheduler.IsFree(hoist_slot_tick[slot]) ||
                (!hoist_checks.empty() && hoist_slot_tick[slot] >= hoist_checks.front().tick)) {
                return std::nullopt;
            }
            hoist_slot_tick[slot] = scheduler.CurrentTick();
            return slot;
        }
        return std::nullopt;
    }

    /// verify: compares the done checks (before their slots are taken again).
    void DrainHoistChecks() {
        while (!hoist_checks.empty() && scheduler.IsFree(hoist_checks.front().tick)) {
            const HoistCheck check = hoist_checks.front();
            hoist_checks.pop_front();
            const u8* const base = hoist_ring.Mapped().data();
            u32 hoisted;
            u32 in_place;
            std::memcpy(&hoisted, base + size_t{check.slot} * hoist_stride, sizeof(u32));
            std::memcpy(&in_place, base + size_t{check.check} * hoist_stride, sizeof(u32));
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondHoistVerifyChecks);
            ++hoist_verify_totals[0];
            if (hoisted != in_place) {
                ++hoist_verify_totals[1];
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondHoistVerifyMismatch);
                static u32 logged{};
                if (logged < 32) {
                    ++logged;
                    LOG_WARNING(Render_Vulkan,
                                "cond hoist verify: hoisted {} in place {} (slot {}, tick {})",
                                hoisted, in_place, check.slot, check.tick);
                }
            }
        }
    }

    VideoCore::RasterizerInterface* rasterizer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    Vulkan::BufferCache& buffer_cache;

    const Device& device;
    const MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;

    // Streamers
    VideoCommon::GuestStreamer<QueryCacheParams> guest_streamer;
    SamplesStreamer sample_streamer;
    TFBCounterStreamer tfb_streamer;
    PrimitivesSucceededStreamer primitives_succeeded_streamer;
    VideoCommon::StubStreamer<QueryCacheParams> primitives_needed_minus_succeeded_streamer;

    std::vector<std::pair<DAddr, DAddr>> little_cache;
    std::vector<std::pair<VkBuffer, VkDeviceSize>> buffers_to_upload_to;
    std::vector<size_t> redirect_cache;
    std::vector<std::vector<VkBufferCopy>> copies_setup;
    std::vector<u32> copy_order; ///< KeepLastQueryCopies' scratch
    /// Guest 4-byte words SyncValues copied since the last barrier of command buffer
    /// `copied_tick` (OrderQueryCopies; Barriers clears it).
    ::Common::unordered_set<u64> copied_words;
    u64 copied_tick{};

    // Host conditional rendering data
    std::optional<ConditionalRenderingResolvePass> conditional_resolve_pass;
    vk::Buffer hcr_resolve_buffer;
    VkConditionalRenderingBeginInfoEXT hcr_setup;
    VkBuffer hcr_buffer;
    size_t hcr_offset;
    bool hcr_is_set;
    bool is_hcr_running;
    bool hcr_first_pending{}; ///< Hoist dry run: the predicate set last has no consumer yet
    bool hcr_hoistable{};     ///< ... and the capture-hoist rule would have hoisted its resolve

    // Hoisted GPU predicates: predicate flags and draw arguments in slots of hoist_stride bytes.
    static constexpr u32 HoistSlots = 4096;
    vk::Buffer hoist_ring;
    u32 hoist_stride{};
    std::vector<u64> hoist_slot_tick; ///< The last command buffer using each slot
    u32 hoist_next{};
    bool hcr_hoisted{}; ///< The set predicate's flag is hoist slot hcr_slot (1 = draw)
    u32 hcr_slot{};
    u64 hoist_refused_tick{}; ///< The command buffer of the last tick refusal (episodes)
    struct HoistCheck {
        u32 slot;
        u32 check;
        u64 tick;
    };
    std::deque<HoistCheck> hoist_checks; ///< verify: hoisted and in-place flags to compare
    std::array<u64, 2> hoist_verify_totals{}; ///< verify: checks, mismatches (whole run)

    // EDEN_NX2_OCCL_CHECK: the GPU copies of query values in this WFI (SyncValues, every
    // streamer), and the readback ring of the Z-pass ones checked (SnapshotQueryCopies,
    // TakeQueryCopySnapshot; the ring and snaps under snap_mutex).
    struct CopySnap {
        u64 tick{}; ///< The readback copy was recorded in this tick
        u32 slot{};
        u32 gen{};  ///< copy_slot_gen[slot] when taken: another value took the slot since if not
        u32 width{};
    };
    static constexpr u32 CopySnapSlots = 4096;
    std::vector<QueryCacheRuntime::QueryCopy> copy_log;
    std::mutex snap_mutex;
    vk::Buffer copy_ring; ///< CopySnapSlots u64 slots, host-visible
    std::vector<u64> copy_slot_tick;
    std::vector<u32> copy_slot_gen;
    u32 copy_next{};
    ::Common::unordered_map<size_t, CopySnap> copy_snaps;

    template <typename Value>
    void LogQueryCopy(const Value& value, VkBuffer buffer, VkDeviceSize offset) {
        size_t query = ~size_t{0};
        bool timestamp = false;
        if constexpr (requires { value.query; value.timestamp; }) {
            query = value.query;
            timestamp = value.timestamp;
        }
        copy_log.push_back({
            .address = value.address,
            .end = value.address + (timestamp ? 16 : (std::max)(u64{value.size}, u64{8})),
            .buffer = buffer,
            .offset = offset,
            .query = query,
            .width = timestamp ? 8U : 4U,
            .check = false,
        });
    }

    /// After Barriers(false): the in-stream Z-pass values (the bytes a host compare or a shader
    /// reads before the fence) whose bytes no later copy of this WFI may write (the last copy of
    /// a byte wins, as KeepLastQueryCopies keeps it) are copied into the ring at the guest's
    /// width, compared at the report's fence (SamplesStreamer::CheckReport).
    void SnapshotQueryCopies() {
        if (copy_log.empty()) {
            return;
        }
        std::map<DAddr, DAddr> later; // merged [begin, end) guest ranges written after
        const auto overlaps = [&](DAddr begin, DAddr end) {
            auto it = later.upper_bound(begin);
            if (it != later.begin() && std::prev(it)->second > begin) {
                return true;
            }
            return it != later.end() && it->first < end;
        };
        const auto add = [&](DAddr begin, DAddr end) {
            auto it = later.upper_bound(begin);
            if (it != later.begin() && std::prev(it)->second >= begin) {
                --it;
            }
            while (it != later.end() && it->first <= end) {
                begin = (std::min)(begin, it->first);
                end = (std::max)(end, it->second);
                it = later.erase(it);
            }
            later.emplace(begin, end);
        };
        if (!copy_ring) {
            const VkBufferCreateInfo ring_ci{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = VkDeviceSize{CopySnapSlots} * sizeof(u64),
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            };
            copy_ring = memory_allocator.CreateBuffer(ring_ci, MemoryUsage::Download);
            copy_slot_tick.assign(CopySnapSlots, 0);
            copy_slot_gen.assign(CopySnapSlots, 0);
        }
        std::vector<std::pair<VkBuffer, VkBufferCopy>> copies;
        {
            std::scoped_lock lock{snap_mutex};
            const u64 tick = scheduler.CurrentTick();
            for (size_t k = copy_log.size(); k-- > 0;) {
                const QueryCacheRuntime::QueryCopy& copy = copy_log[k];
                const bool superseded = overlaps(copy.address, copy.address + copy.width);
                add(copy.address, copy.end);
                if (!copy.check || superseded) {
                    continue;
                }
                const u32 slot = copy_next;
                copy_next = (copy_next + 1) % CopySnapSlots;
                if (!scheduler.IsFree(copy_slot_tick[slot])) {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclCheckSkipped);
                    continue;
                }
                copy_slot_tick[slot] = tick;
                const u32 gen = ++copy_slot_gen[slot];
                copy_snaps.insert_or_assign(copy.query, CopySnap{tick, slot, gen, copy.width});
                copies.emplace_back(copy.buffer, VkBufferCopy{
                                                     .srcOffset = copy.offset,
                                                     .dstOffset = VkDeviceSize{slot} * sizeof(u64),
                                                     .size = copy.width,
                                                 });
            }
        }
        copy_log.clear();
        if (copies.empty()) {
            return;
        }
        scheduler.RequestOutsideRenderPassOperationContext(
            VideoCommon::Nx2Perf::BreakReason::Query);
        scheduler.Record([copies = std::move(copies), ring = *copy_ring](vk::CommandBuffer cmdbuf) {
            for (const auto& [buffer, copy] : copies) {
                cmdbuf.CopyBuffer(buffer, ring, copy);
            }
            static constexpr VkMemoryBarrier HOST_BARRIER{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                   HOST_BARRIER);
        });
    }

    // maxwell3d
    Maxwell3D* maxwell3d;

    Tegra::GPU* gpu{}; ///< Timestamps of query values copied into direct memory
    std::vector<bool> little_direct; ///< little_cache entries over direct pages
    std::vector<u64> little_host;    ///< ... their window slice's host address (lease backing)
};

QueryCacheRuntime::QueryCacheRuntime(VideoCore::RasterizerInterface* rasterizer, Tegra::MaxwellDeviceMemoryManager& device_memory_, Vulkan::BufferCache& buffer_cache_, const Device& device_, const MemoryAllocator& memory_allocator_, Scheduler& scheduler_, StagingBufferPool& staging_pool_, ComputePassDescriptorQueue& compute_pass_descriptor_queue, DescriptorPool& descriptor_pool, TextureCache& texture_cache_) {
    impl = std::make_unique<QueryCacheRuntimeImpl>(
        *this, rasterizer, device_memory_, buffer_cache_, device_, memory_allocator_, scheduler_,
        staging_pool_, compute_pass_descriptor_queue, descriptor_pool, texture_cache_);
}

void QueryCacheRuntime::SetGpu(Tegra::GPU& gpu) {
    impl->gpu = &gpu;
}

bool QueryCacheRuntime::DirectWrite(DAddr addr, std::span<const u8> data) {
    if (!VideoCommon::Nx2Direct::Pages::AnyIn(addr, data.size())) [[likely]] {
        return false;
    }
    std::scoped_lock lk(impl->buffer_cache.mutex);
    if (!impl->buffer_cache.DirectInlineMemory(addr, data)) {
        return false;
    }
    impl->buffer_cache.WriteMemory(addr, data.size());
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectReleases);
    return true;
}

void QueryCacheRuntime::Bind3DEngine(Maxwell3D* maxwell3d) {
    impl->maxwell3d = maxwell3d;
}

template <typename Func>
void QueryCacheRuntime::View3DRegs(Func&& func) {
    if (impl->maxwell3d) {
        func(*impl->maxwell3d);
    }
}

void QueryCacheRuntime::EndHostConditionalRendering() {
    PauseHostConditionalRendering();
    impl->hcr_is_set = false;
    impl->is_hcr_running = false;
    impl->hcr_first_pending = false;
    impl->hcr_hoisted = false;
    impl->hcr_buffer = VkBuffer{};
    impl->hcr_offset = 0;
}

void QueryCacheRuntime::PauseHostConditionalRendering() {
    if (!impl->hcr_is_set) {
        return;
    }
    if (impl->is_hcr_running) {
        impl->scheduler.Record(
            [](vk::CommandBuffer cmdbuf) { cmdbuf.EndConditionalRenderingEXT(); });
    }
    impl->is_hcr_running = false;
}

void QueryCacheRuntime::ResumeHostConditionalRendering() {
    // Begun only inside a render pass instance, so the pass end (NotifySegment(false)) ends it
    // in the same one (VUID-vkCmdEndConditionalRenderingEXT-None-01986), and work recorded
    // outside passes (transfers, uploads, resolves) is never predicated. Draws and clears resume
    // it once their pass is begun.
    if (!impl->hcr_is_set || !impl->scheduler.IsRenderPassActive()) {
        return;
    }
    if (!impl->is_hcr_running) {
        if (impl->hcr_hoisted) {
            impl->hoist_slot_tick[impl->hcr_slot] = impl->scheduler.CurrentTick();
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondFlagUses);
        }
        impl->scheduler.Record([hcr_setup = impl->hcr_setup](vk::CommandBuffer cmdbuf) {
            cmdbuf.BeginConditionalRenderingEXT(hcr_setup);
        });
    }
    impl->is_hcr_running = true;
}

void QueryCacheRuntime::HostConditionalRenderingCompareBCImpl(DAddr address, bool is_equal,
                                                              bool compare_to_zero,
                                                              std::optional<u64> compare_value) {
    VkBuffer to_resolve;
    u32 to_resolve_offset;
    const u32 resolve_size = compare_to_zero || compare_value ? 8 : 24;
    namespace Perf = VideoCommon::Nx2Perf;
    bool hoistable = false;
    {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        // The capture-hoist rule (RasterizerVulkan's array capture) for the compared u64
        // operands: no CPU write to sync (checked before the obtain, whose sync would upload in
        // this command buffer), and their latest noted GPU write in an earlier command buffer
        // (after it: the buffer it settles on, with what joining overlaps copied in; its own
        // use is a read, which the write tick leaves out). A resolve ahead of the submission
        // then reads what one here would.
        const bool cpu_sync = impl->buffer_cache.IsRegionCpuModified(address, resolve_size);
        const auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
        const auto post_op = VideoCommon::ObtainBufferOperation::DoNothing;
        const auto [buffer, offset] = impl->buffer_cache.ObtainCPUBuffer(
            address, resolve_size, sync_info, post_op, false);
        const u64 current = impl->scheduler.CurrentTick();
        const auto written_before = [&](DAddr operand) {
            const u64 write_tick = impl->buffer_cache.PendingGpuWriteTick(operand, 8);
            return write_tick == 0 || impl->scheduler.RecordedTick(write_tick) < current;
        };
        if (cpu_sync) {
            Perf::Add(Perf::Counter::CondHoistRefusedCpu);
        } else if (!written_before(address) ||
                   (resolve_size == 24 && !written_before(address + 16))) {
            Perf::Add(Perf::Counter::CondHoistRefusedTick);
            if (current != impl->hoist_refused_tick) {
                impl->hoist_refused_tick = current;
                Perf::Add(Perf::Counter::CondHoistRefusedEpisodes);
            }
        } else {
            hoistable = true;
            Perf::Add(Perf::Counter::CondHoistable);
        }
        to_resolve = buffer->Handle();
        to_resolve_offset = static_cast<u32>(offset);
    }
    // The new predicate is left paused: the next draw or clear begins it inside its pass
    // (NotifySegment(true)), or a plain draw takes a hoisted one as its instance count.
    PauseHostConditionalRendering();
    std::optional<u32> slot;
    if (hoistable) {
        slot = impl->TakeHoistSlot();
        if (!slot) {
            Perf::Add(Perf::Counter::CondHoistRingFull);
        }
    }
    if (slot) {
        // Ahead of the submission (no pass break), 1 = draw.
        const u32 slot_offset = *slot * impl->hoist_stride;
        impl->conditional_resolve_pass->Resolve(*impl->hoist_ring, slot_offset, to_resolve,
                                                to_resolve_offset, compare_to_zero, compare_value,
                                                !is_equal, true);
        Perf::Add(Perf::Counter::CondHoisted);
        if (CondHoistVerify()) {
            if (const std::optional<u32> check = impl->TakeHoistSlot()) {
                impl->conditional_resolve_pass->Resolve(
                    *impl->hoist_ring, *check * impl->hoist_stride, to_resolve, to_resolve_offset,
                    compare_to_zero, compare_value, !is_equal, false);
                impl->hoist_checks.push_back({*slot, *check, impl->scheduler.CurrentTick()});
            }
        }
        impl->hcr_setup.buffer = *impl->hoist_ring;
        impl->hcr_setup.offset = slot_offset;
        impl->hcr_setup.flags = 0;
        impl->hcr_hoisted = true;
        impl->hcr_slot = *slot;
    } else {
        // In place: outside a render pass (it ends the current one).
        impl->conditional_resolve_pass->Resolve(*impl->hcr_resolve_buffer, 0, to_resolve,
                                                to_resolve_offset, compare_to_zero, compare_value,
                                                false, false);
        impl->hcr_setup.buffer = *impl->hcr_resolve_buffer;
        impl->hcr_setup.offset = 0;
        impl->hcr_setup.flags = is_equal ? 0 : VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
        impl->hcr_hoisted = false;
    }
    impl->hcr_is_set = true;
    impl->is_hcr_running = false;
    impl->hcr_first_pending = Perf::enabled;
    impl->hcr_hoistable = hoistable;
}

void QueryCacheRuntime::DrainHoistChecks(bool report) {
    impl->DrainHoistChecks();
    if (report && CondHoistVerify()) {
        LOG_INFO(Render_Vulkan, "cond hoist verify total: {} checks, {} mismatches, {} unread",
                 impl->hoist_verify_totals[0], impl->hoist_verify_totals[1],
                 impl->hoist_checks.size());
    }
}

bool QueryCacheRuntime::HoistedPredicateIdle() const {
    return impl->hcr_is_set && impl->hcr_hoisted && !impl->is_hcr_running;
}

std::optional<std::pair<VkBuffer, u32>> QueryCacheRuntime::HoistedDrawArgs(
    bool indexed, u32 count, u32 first, u32 vertex_offset, u32 first_instance) {
    const std::optional<u32> slot = impl->TakeHoistSlot();
    if (!slot) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondHoistRingFull);
        return std::nullopt;
    }
    impl->hoist_slot_tick[impl->hcr_slot] = impl->scheduler.CurrentTick();
    const u32 offset = *slot * impl->hoist_stride;
    u8* const words = impl->hoist_ring.Mapped().data() + offset;
    // Instance count 0 until the flag's copy (the slot's tick is done: the GPU no longer reads it).
    if (indexed) {
        const VkDrawIndexedIndirectCommand command{count, 0, first,
                                                   static_cast<s32>(vertex_offset),
                                                   first_instance};
        std::memcpy(words, &command, sizeof(command));
    } else {
        const VkDrawIndirectCommand command{count, 0, first, first_instance};
        std::memcpy(words, &command, sizeof(command));
    }
    const VkBuffer ring = *impl->hoist_ring;
    const u32 flag = impl->hcr_slot * impl->hoist_stride;
    // After the flag's resolve (this upload command buffer or an earlier submission), before
    // the draw (the main command buffer or a later submission).
    // The main command buffer's leading barrier (transfer writes to all) orders the draw's read.
    impl->scheduler.RecordWithUploadBuffer(
        [sched = &impl->scheduler, ring, flag, offset](vk::CommandBuffer) {
            sched->EnsureUploadCmdbuf().CopyBuffer(
                ring, ring,
                VkBufferCopy{.srcOffset = flag,
                             .dstOffset = offset + offsetof(VkDrawIndirectCommand, instanceCount),
                             .size = sizeof(u32)});
        });
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondArgsDraws);
    return std::make_pair(ring, offset);
}

void QueryCacheRuntime::NoteHostConditionalUse(HcrUse use) {
    if (!impl->hcr_first_pending) [[likely]] {
        return;
    }
    impl->hcr_first_pending = false;
    namespace Perf = VideoCommon::Nx2Perf;
    static constexpr std::array<Perf::Counter, 6> counters{
        Perf::Counter::CondUseDraw,     Perf::Counter::CondUseInstanced,
        Perf::Counter::CondUseMesh,     Perf::Counter::CondUseIndirect,
        Perf::Counter::CondUseClear,    Perf::Counter::CondUseTexture,
    };
    Perf::Add(counters[static_cast<size_t>(use)]);
    if (use == HcrUse::Draw && impl->hcr_hoistable) {
        Perf::Add(Perf::Counter::CondHoistDraw);
    }
}

bool QueryCacheRuntime::HostConditionalRenderingSet() const {
    return impl->hcr_is_set;
}

[[nodiscard]] u32 AsyncSkipLevel() noexcept; // vk_pipeline_cache.cpp
void EndPairDropIf(bool kept) noexcept;      // vk_pipeline_cache.cpp

bool QueryCacheRuntime::CountedDrawWaitsForPredicate() const {
    const bool waits = HostConditionalRenderingSet() && AsyncSkipLevel() < 2;
    VideoCommon::PipelineLog::predicate_wait_reject = u64{waits} << 15;
    // The draw waits without CanSkipUnbuiltNativeDraw being asked: also one the pair ledger
    // would have dropped.
    EndPairDropIf(waits);
    return waits;
}

bool QueryCacheRuntime::HostConditionalRenderingCompareValue(DAddr address) {
    // Direct pages: as HostConditionalRenderingCompareReports, the CPU compares.
    if (!impl->device.IsExtConditionalRendering() ||
        VideoCommon::Nx2Direct::Pages::AnyIn(address, sizeof(u64))) {
        EndHostConditionalRendering();
        return false;
    }
    HostConditionalRenderingCompareBCImpl(address, true, true);
    return true;
}

bool QueryCacheRuntime::HostConditionalRenderingCompareReports(DAddr first, DAddr second,
                                                               bool first_in_stream,
                                                               bool second_in_stream, bool equal) {
    namespace Direct = VideoCommon::Nx2Direct;
    // Direct pages: neither their cache copies nor (with GPU writes pending) guest memory are
    // what the GPU sees in stream, and a CPU read may wait for the GPU.
    if (!impl->device.IsExtConditionalRendering() || Direct::Pages::AnyIn(first, sizeof(u64)) ||
        Direct::Pages::AnyIn(second, sizeof(u64))) {
        EndHostConditionalRendering();
        return false;
    }
    // The cache buffer holds an operand in stream if the host GPU wrote it there: a report copy
    // (in_stream), or GPU-written bytes not downloaded yet. A landed operand it doesn't hold is
    // read from guest memory (not direct: nothing to wait for) and compared as a constant.
    bool first_in_cache = first_in_stream;
    bool second_in_cache = second_in_stream;
    {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        // (EDEN_NX2_COH_R1: or a recorded constant not filled yet: the cache path's sync fills)
        first_in_cache = first_in_cache || impl->buffer_cache.IsRegionGpuModified(first, 8) ||
                         impl->buffer_cache.R1OwesInline(first, 8);
        second_in_cache = second_in_cache || impl->buffer_cache.IsRegionGpuModified(second, 8) ||
                          impl->buffer_cache.R1OwesInline(second, 8);
    }
    if (first_in_cache && second_in_cache) {
        if (second != first + 16) [[unlikely]] {
            EndHostConditionalRendering();
            return false;
        }
        HostConditionalRenderingCompareBCImpl(first, equal);
        return true;
    }
    if (!first_in_cache && !second_in_cache) {
        EndHostConditionalRendering();
        return false;
    }
    const DAddr gpu_operand = first_in_cache ? first : second;
    const DAddr cpu_operand = first_in_cache ? second : first;
    const u8* const pointer = impl->device_memory.GetPointer<u8>(cpu_operand);
    if (pointer == nullptr) [[unlikely]] {
        EndHostConditionalRendering();
        return false;
    }
    u64 value;
    std::memcpy(&value, pointer, sizeof(value));
    HostConditionalRenderingCompareBCImpl(gpu_operand, equal, false, value);
    return true;
}

QueryCacheRuntime::~QueryCacheRuntime() = default;

VideoCommon::StreamerInterface* QueryCacheRuntime::GetStreamerInterface(QueryType query_type) {
    switch (query_type) {
    case QueryType::Payload:
        return &impl->guest_streamer;
    case QueryType::ZPassPixelCount64:
        return &impl->sample_streamer;
    case QueryType::StreamingByteCount:
        return &impl->tfb_streamer;
    case QueryType::StreamingPrimitivesNeeded:
    case QueryType::VtgPrimitivesOut:
    case QueryType::StreamingPrimitivesSucceeded:
        return &impl->primitives_succeeded_streamer;
    case QueryType::StreamingPrimitivesNeededMinusSucceeded:
        return &impl->primitives_needed_minus_succeeded_streamer;
    default:
        return nullptr;
    }
}

std::vector<QueryCacheRuntime::QueryCopy>* QueryCacheRuntime::QueryCopyLog() {
    return occl_check != 0 ? &impl->copy_log : nullptr;
}

std::optional<std::pair<u64, u32>> QueryCacheRuntime::TakeQueryCopySnapshot(size_t query) {
    std::scoped_lock lock{impl->snap_mutex};
    const auto it = impl->copy_snaps.find(query);
    if (it == impl->copy_snaps.end()) {
        return std::nullopt;
    }
    const QueryCacheRuntimeImpl::CopySnap snap = it->second;
    impl->copy_snaps.erase(it);
    if (impl->copy_slot_gen[snap.slot] != snap.gen || !impl->scheduler.IsFree(snap.tick)) {
        return std::nullopt;
    }
    u64 bytes = 0;
    std::memcpy(&bytes, impl->copy_ring.Mapped().data() + size_t{snap.slot} * sizeof(u64),
                snap.width);
    return std::pair{bytes, snap.width};
}

void QueryCacheRuntime::Barriers(bool is_prebarrier) {
    impl->copied_words.clear(); // both barriers order transfer writes before and after them
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    impl->scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
    if (is_prebarrier) {
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
        });
    } else {
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST, 0, WRITE_BARRIER);
        });
        if (occl_check != 0) [[unlikely]] {
            impl->SnapshotQueryCopies(); // EDEN_NX2_OCCL_CHECK: the copies just made visible
        }
    }
}

template <typename SyncValuesType>
void QueryCacheRuntime::SyncValues(std::span<SyncValuesType> values, VkBuffer base_src_buffer) {
    if (values.size() == 0) {
        return;
    }
    namespace Direct = VideoCommon::Nx2Direct;
    // Values into direct pages (all direct, none class S) are copied into their window, not into
    // a cache buffer guest memory never sees; their timestamps too, so the CPU writes neither
    // (IsDirectWritten). A little_cache entry never mixes direct and other pages. Plain pages
    // are not made direct for them (D3.2 E45A1/A2: report/semaphore pages the CPU writes became
    // GPU-owned, OoT p50 40-42 ms and 'written unreserved' criticals).
    const bool any_direct = Direct::Pages::Any();
    // The guest layout the CPU writes (CounterReport): a u32 value, or a u64 value and a u64
    // timestamp. A source slot may be wider (samples are 8 bytes either way).
    const auto direct_bytes = [](const SyncValuesType& value) -> u64 {
        return value.timestamp ? 16 : 4;
    };
    const auto value_bytes = [&](size_t i) -> u64 {
        if (impl->little_direct[impl->redirect_cache[i]]) {
            return values[i].timestamp ? 8 : 4;
        }
        return values[i].size;
    };
    impl->redirect_cache.clear();
    impl->little_cache.clear();
    impl->little_direct.clear();
    size_t total_size = 0;
    for (auto& sync_val : values) {
        total_size += sync_val.size;
        const u64 bytes = direct_bytes(sync_val);
        const bool direct = any_direct && sync_val.size >= (sync_val.timestamp ? 8U : 4U) &&
                            Direct::Pages::AllIn(sync_val.address, bytes) &&
                            !Direct::Pages::DemotedIn(sync_val.address, bytes);
        bool found = false;
        DAddr base = Common::AlignDown(sync_val.address, Core::DEVICE_PAGESIZE);
        DAddr base_end = base + Core::DEVICE_PAGESIZE;
        for (size_t i = 0; i < impl->little_cache.size(); i++) {
            const auto set_found = [&] {
                impl->redirect_cache.push_back(i);
                found = true;
            };
            if (impl->little_direct[i] != direct) {
                continue;
            }
            auto& loc = impl->little_cache[i];
            if (base < loc.second && loc.first < base_end) {
                set_found();
                break;
            }
            if (direct) {
                continue; // one page each: one host range
            }
            if (loc.first == base_end) {
                loc.first = base;
                set_found();
                break;
            }
            if (loc.second == base) {
                loc.second = base_end;
                set_found();
                break;
            }
        }
        if (!found) {
            impl->redirect_cache.push_back(impl->little_cache.size());
            impl->little_cache.emplace_back(base, base_end);
            impl->little_direct.push_back(direct);
        }
    }

    // Vulkan part.
    std::scoped_lock lk(impl->buffer_cache.mutex);
    // Uses and pending query values are noted for every destination before the copies are
    // recorded, and obtaining a later one may submit (SynchronizeBufferWrites).
    impl->scheduler.OpenRecordWindow();
    SCOPE_EXIT {
        impl->scheduler.CloseRecordWindow();
    };
    auto& direct = impl->buffer_cache.runtime.Direct();
    impl->buffer_cache.BufferOperations([&] {
        impl->buffers_to_upload_to.clear();
        impl->little_host.assign(impl->little_cache.size(), 0);
        for (size_t i = 0; i < impl->little_cache.size(); ++i) {
            const auto& pair = impl->little_cache[i];
            const u32 size = static_cast<u32>(pair.second - pair.first);
            if (impl->little_direct[i]) {
                // D3.2: the canonical guest write (committed per value below). Its page's write
                // lease now, on the slice's backing: refused, the value takes a cache buffer.
                if (impl->buffer_cache.PrepareGuestWrite(
                        pair.first, size,
                        [&](const auto& slice) {
                            if (!impl->buffer_cache.LeaseGuestWrite(
                                    pair.first, size, slice.host,
                                    BufferCache::GuestWriteKind::Query)) {
                                return false;
                            }
                            impl->little_host[i] = slice.host;
                            impl->buffers_to_upload_to.emplace_back(slice.buffer, slice.offset);
                            return true;
                        })) {
                    continue;
                }
                // Guest memory gets the value from the CPU later, as for other pages.
                impl->little_direct[i] = false;
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectQueryFallback);
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_CRITICAL(Render_Vulkan,
                                 "nx2direct: query values {:#x}+{:#x} over direct pages have no "
                                 "window or were demoted since: copied into a cache buffer",
                                 pair.first, size);
                }
            }
            static constexpr auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
            const auto post_op = VideoCommon::ObtainBufferOperation::DoNothing;
            const auto [buffer, offset] =
                impl->buffer_cache.ObtainCPUBuffer(pair.first, size, sync_info, post_op);
            // Query values guest memory doesn't have yet: no CPU write or guest snapshot of the
            // range until the copy ran.
            buffer->MarkPendingTransfer(offset, size, Buffer::PendingGpuData | Buffer::PendingInMain);
            impl->buffers_to_upload_to.emplace_back(buffer->Handle(), offset);
        }
    });

    // Census (once, after BufferOperations' retries): values copied into cache buffers only.
    for (size_t i = 0; i < values.size(); ++i) {
        if (!impl->little_direct[impl->redirect_cache[i]]) {
            impl->buffer_cache.NoteLegacyGpuWrite(
                VideoCommon::Nx2Perf::Counter::LegacyGpuWriteQuery, values[i].size);
        }
    }

    // Direct values: pending GPU writes, class G for the work recorded now; timestamps from a
    // staging buffer (the ticks now, as the CPU would write them later).
    std::vector<std::pair<VkBuffer, VkBufferCopy>> stamps;
    [[maybe_unused]] StagingBufferRef stamp_ref;
    if (any_direct) {
        size_t stamp_count = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            const size_t group = impl->redirect_cache[i];
            if (impl->little_direct[group]) {
                const u64 bytes = direct_bytes(values[i]);
                // Its page's lease was taken above (a refusal sent the page to a cache buffer);
                // this one is for the tick the copy lands in. Refused now (a remap in between):
                // no copy or timestamp of this value is recorded (skipped below, not direct),
                // the query's CPU completion writes it as for any other page.
                // A page one value's lease was refused on (little_host 0) drops the rest too:
                // its pages were demoted, they would be refused again.
                if (impl->little_host[group] == 0 ||
                    !impl->buffer_cache.CommitGuestWrite(
                        values[i].address, bytes,
                        impl->little_host[group] +
                            (values[i].address - impl->little_cache[group].first),
                        BufferCache::GuestWriteKind::Query)) [[unlikely]] {
                    impl->little_host[group] = 0;
                    values[i].direct = false;
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectQueryFallback);
                    continue;
                }
                impl->buffer_cache.WriteMemory(values[i].address, bytes);
                // EDEN_NX2_COH_CENSUS: this copy is the deferred report's write
                VideoCommon::CohCensus::NoteReportCopy(values[i].address, bytes);
                values[i].direct = true;
                stamp_count += values[i].timestamp ? 1 : 0;
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectQueryCopies);
            }
        }
        if (stamp_count != 0) {
            stamp_ref = impl->staging_pool.Request(stamp_count * sizeof(u64), MemoryUsage::Upload);
            const u64 ticks = impl->gpu != nullptr ? impl->gpu->GetTicks() : 0;
            size_t at = 0;
            for (size_t i = 0; i < values.size(); ++i) {
                if (!values[i].direct || !values[i].timestamp) {
                    continue;
                }
                const size_t which_copy = impl->redirect_cache[i];
                std::memcpy(stamp_ref.mapped_span.data() + at, &ticks, sizeof(ticks));
                stamps.emplace_back(impl->buffers_to_upload_to[which_copy].first,
                                    VkBufferCopy{
                                        .srcOffset = stamp_ref.offset + at,
                                        .dstOffset = impl->buffers_to_upload_to[which_copy].second +
                                                     values[i].address + 8 -
                                                     impl->little_cache[which_copy].first,
                                        .size = sizeof(u64),
                                    });
                at += sizeof(u64);
            }
        }
        direct.AcknowledgeProtection();
    }

    // A value of a direct page whose lease was refused at commit: no GPU copy into guest memory.
    const auto dropped = [&](size_t i) {
        return impl->little_direct[impl->redirect_cache[i]] && !values[i].direct;
    };
    VkBuffer src_buffer;
    [[maybe_unused]] StagingBufferRef ref;
    impl->copies_setup.clear();
    impl->copies_setup.resize(impl->little_cache.size());
    if constexpr (SyncValuesType::GeneratesBaseBuffer) {
        ref = impl->staging_pool.Request(total_size, MemoryUsage::Upload);
        size_t current_offset = ref.offset;
        size_t accumulated_size = 0;
        for (size_t i = 0; i < values.size(); i++) {
            size_t which_copy = impl->redirect_cache[i];
            if (dropped(i)) [[unlikely]] {
                std::memcpy(ref.mapped_span.data() + accumulated_size, &values[i].value,
                            values[i].size);
                accumulated_size += values[i].size;
                continue;
            }
            impl->copies_setup[which_copy].emplace_back(VkBufferCopy{
                .srcOffset = current_offset + accumulated_size,
                .dstOffset = impl->buffers_to_upload_to[which_copy].second + values[i].address -
                             impl->little_cache[which_copy].first,
                .size = value_bytes(i),
            });
            if (occl_check != 0) [[unlikely]] {
                impl->LogQueryCopy(values[i], impl->buffers_to_upload_to[which_copy].first,
                                   impl->copies_setup[which_copy].back().dstOffset);
            }
            std::memcpy(ref.mapped_span.data() + accumulated_size, &values[i].value,
                        values[i].size);
            accumulated_size += values[i].size;
        }
        src_buffer = ref.buffer;
    } else {
        for (size_t i = 0; i < values.size(); i++) {
            size_t which_copy = impl->redirect_cache[i];
            if (dropped(i)) [[unlikely]] {
                continue;
            }
            impl->copies_setup[which_copy].emplace_back(VkBufferCopy{
                .srcOffset = values[i].offset,
                .dstOffset = impl->buffers_to_upload_to[which_copy].second + values[i].address -
                             impl->little_cache[which_copy].first,
                .size = value_bytes(i),
            });
            if (occl_check != 0) [[unlikely]] {
                impl->LogQueryCopy(values[i], impl->buffers_to_upload_to[which_copy].first,
                                   impl->copies_setup[which_copy].back().dstOffset);
            }
        }
        src_buffer = base_src_buffer;
    }
    // A direct value's timestamp goes into the same destination, after the value: it takes part
    // in the last-writer selection in report order (a later short report at a timestamp's
    // address must win over it), tagged by its source, and is split out again after.
    constexpr VkDeviceSize StampTag = VkDeviceSize{1} << 63;
    if (!stamps.empty()) {
        std::vector<std::vector<VkBufferCopy>> merged(impl->copies_setup.size());
        std::vector<size_t> cursor(impl->copies_setup.size());
        size_t stamp_at = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            const size_t group = impl->redirect_cache[i];
            if (dropped(i)) [[unlikely]] {
                continue;
            }
            merged[group].push_back(impl->copies_setup[group][cursor[group]++]);
            if (values[i].direct && values[i].timestamp) {
                VkBufferCopy stamp = stamps[stamp_at++].second;
                stamp.srcOffset |= StampTag;
                merged[group].push_back(stamp);
            }
        }
        impl->copies_setup.swap(merged);
    }
    for (auto& copies : impl->copies_setup) {
        const QueryCopyOverlap overlap = KeepLastQueryCopies(copies, impl->copy_order);
        if (overlap.overwritten != 0 && VideoCommon::Nx2Perf::DrawPrepStats()) [[unlikely]] {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QcopyDstOverlap,
                                      overlap.overwritten);
            if (overlap.partial) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QcopyDstPartial);
            }
        }
    }
    // The surviving timestamps (byte-disjoint from the values now), by guest address too.
    std::vector<std::pair<DAddr, u64>> stamp_ranges;
    if (!stamps.empty()) {
        stamps.clear();
        for (size_t group = 0; group < impl->copies_setup.size(); ++group) {
            const DAddr guest_base = impl->little_cache[group].first;
            const auto [buffer, buffer_base] = impl->buffers_to_upload_to[group];
            std::erase_if(impl->copies_setup[group], [&](const VkBufferCopy& copy) {
                if ((copy.srcOffset & StampTag) == 0) {
                    return false;
                }
                VkBufferCopy stamp = copy;
                stamp.srcOffset &= ~StampTag;
                stamps.emplace_back(buffer, stamp);
                stamp_ranges.emplace_back(guest_base + (copy.dstOffset - buffer_base), copy.size);
                return true;
            });
        }
    }

    if (VideoCommon::GpuCensus::On()) [[unlikely]] {
        // The guest ranges written by the copies of this command buffer (their later uses).
        const u64 tick = impl->scheduler.CurrentTick();
        for (const auto& [begin, end] : impl->little_cache) {
            VideoCommon::GpuCensus::NoteQueryDest(begin, end - begin, tick);
        }
    }
    impl->scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Query);
    // KosmicKrisp (patch 0030) batches small copies across vkCmdCopyBuffer calls into one
    // unordered dispatch until the next barrier: copies to words an earlier copy since the last
    // barrier wrote (an older query's value, another SyncValues of the same SyncWrites, the
    // timestamps below) get a transfer barrier first. Per batch, counted (qcopy_cross_barrier).
    const auto order_copies = [&](auto&& for_each_range) {
        const u64 tick = impl->scheduler.CurrentTick();
        if (impl->copied_tick != tick) {
            impl->copied_words.clear();
            impl->copied_tick = tick;
        }
        bool hit = false;
        const auto note = [&](DAddr addr, u64 bytes) {
            for (u64 word = addr >> 2, end = (addr + bytes + 3) >> 2; word < end; ++word) {
                hit |= !impl->copied_words.insert(word).second;
            }
        };
        for_each_range(note);
        if (!hit) {
            return;
        }
        static constexpr VkMemoryBarrier COPY_ORDER_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, COPY_ORDER_BARRIER);
        });
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::QcopyCrossBarrier);
        impl->copied_words.clear();
        for_each_range(note); // the copies after the barrier
    };
    order_copies([&](const auto& note) {
        // The copies as recorded (after KeepLastQueryCopies), by guest address.
        for (size_t group = 0; group < impl->copies_setup.size(); ++group) {
            const DAddr guest_base = impl->little_cache[group].first;
            const VkDeviceSize buffer_base = impl->buffers_to_upload_to[group].second;
            for (const VkBufferCopy& copy : impl->copies_setup[group]) {
                note(guest_base + (copy.dstOffset - buffer_base), copy.size);
            }
        }
    });
    impl->scheduler.Record([src_buffer, dst_buffers = std::move(impl->buffers_to_upload_to), vk_copies = std::move(impl->copies_setup)](vk::CommandBuffer cmdbuf) {
        size_t size = dst_buffers.size();
        for (size_t i = 0; i < size; i++) {
            if (vk_copies[i].empty()) {
                continue; // every value of the page dropped (a lease refused at commit)
            }
            cmdbuf.CopyBuffer(src_buffer, dst_buffers[i].first, vk_copies[i]);
        }
    });
    if (!stamps.empty()) {
        order_copies([&](const auto& note) {
            for (const auto& [addr, bytes] : stamp_ranges) {
                note(addr, bytes);
            }
        });
        impl->scheduler.Record([src = stamp_ref.buffer, stamps = std::move(stamps)](vk::CommandBuffer cmdbuf) {
            for (const auto& [dst, copy] : stamps) {
                cmdbuf.CopyBuffer(src, dst, copy);
            }
        });
    }
}

} // namespace Vulkan

namespace VideoCommon {

template class QueryCacheBase<Vulkan::QueryCacheParams>;

} // namespace VideoCommon
