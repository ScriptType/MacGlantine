#include <array>
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "core/guest_memory.h"
#include "core/core.h"
#include "core/memory.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_held_words.h"
#include "common/nx2_mem_census.h"
#include "common/nx2_mem_profile.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_conflicts.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_dma_way.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_p40_diag.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#include <fmt/ranges.h>

#include "common/range_sets.inc"
#include "common/scope_exit.h"
#include "shader_recompiler/write_bound.h"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/shader_environment.h"
#include "video_core/storage_table.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_prov.h"
#include "video_core/nx2_same_bytes.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/texture_cache/util.h"


namespace Nx2TablePtr {
/// EDEN_NX2_TABLE_PTR_REACH_MIB=<compute>[,<graphics>] (MiB, 1..1024 each; one value sets both;
/// unset or invalid: 1024, as upstream b72195422b; it was 64 until 2026-12-05): how far a read-only native pointer read from a table in memory (a
/// storage descriptor with an indirect offset: the base of an object pool, read anywhere in it)
/// is bound past itself, to its mapping's end at most and within the device's storage buffer
/// range. Upstream b72195422b binds these to 1 GiB, fork a5b68a3956 compute ones to 256 MiB
/// (OoT's light probes lie 104-122 MiB past their pointer: the Hyrule Field white haze).
inline const std::array<u64, 2> reach = [] {
    using namespace Common::Literals;
    std::array<u64, 2> result{1024_MiB, 1024_MiB}; // compute, graphics
    const char* const text = std::getenv("EDEN_NX2_TABLE_PTR_REACH_MIB");
    if (text == nullptr) {
        return result;
    }
    // "<digits>" or "<digits>,<digits>", each 1..1024; anything else (signs, spaces, an empty
    // or extra field, "256oops", "256,") rejects the whole setting: both stay 1 GiB.
    const std::string_view setting{text};
    const size_t comma = setting.find(',');
    const auto parse = [](std::string_view field) -> u64 {
        if (field.empty() || field.size() > 4) {
            return 0;
        }
        u64 mib = 0;
        for (const char digit : field) {
            if (digit < '0' || digit > '9') {
                return 0;
            }
            mib = mib * 10 + static_cast<u64>(digit - '0');
        }
        return mib >= 1 && mib <= 1024 ? mib : 0;
    };
    const u64 compute = parse(setting.substr(0, comma));
    const u64 graphics =
        comma == std::string_view::npos ? compute : parse(setting.substr(comma + 1));
    if (compute == 0 || graphics == 0) {
        return result;
    }
    result[0] = compute << 20;
    result[1] = graphics << 20;
    return result;
}();
} // namespace Nx2TablePtr

namespace Nx2Watch {
// EDEN_NX2_WATCH=auto: while the draw trace window runs, remember every storage buffer bound by
// traced draws (EDEN_NX2_TRACE_VSHASH) and log buffer cache events that touch them.
struct Range { u64 va; u64 size; u64 daddr; };
inline std::array<Range, 8>& Ranges() { static std::array<Range, 8> r{}; return r; }
inline size_t& Count() { static size_t c = 0; return c; }
inline bool Enabled() {
    static const bool on = std::getenv("EDEN_NX2_WATCH") != nullptr;
    return on && Core::g_nx2_trace_active.load(std::memory_order_relaxed);
}
inline void Add(u64 va, u64 size, u64 daddr) {
    for (size_t i = 0; i < Count(); ++i) if (Ranges()[i].va == va) return;
    if (Count() < Ranges().size()) Ranges()[Count()++] = {va, size, daddr};
}
inline int FindDa(u64 da, u64 size) {
    for (size_t i = 0; i < Count(); ++i)
        if (da < Ranges()[i].daddr + Ranges()[i].size && Ranges()[i].daddr < da + size) return int(i);
    return -1;
}
} // namespace Nx2Watch

namespace VideoCommon {

using Core::DEVICE_PAGESIZE;

template <class P>
BufferCache<P>::BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_)
    : runtime{runtime_}, device_memory{device_memory_} {
    if constexpr (requires { runtime.InitDirect(device_memory); }) {
        runtime.InitDirect(device_memory);
    }
    // Ensure the first slot is used for the null buffer
    void(slot_buffers.insert(runtime, NullBufferParams{}));
    inline_buffer_id = NULL_BUFFER_ID;
    if (GpuCensus::On()) {
        mutex.EnableWaitStats(&GpuCensus::FenceWaitStats());
    }
    Nx2Perf::InitCacheLockSpin(); // GPU threads' cache-lock spin
#ifdef YUZU_LEGACY
    immediately_free = (Settings::values.vram_usage_mode.GetValue() == Settings::VramUsageMode::Aggressive);
#endif
    if (!runtime.CanReportMemoryUsage()) {
        minimum_memory = DEFAULT_EXPECTED_MEMORY;
        critical_memory = DEFAULT_CRITICAL_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
    const s64 min_spacing_expected = device_local_memory - 1_GiB;
    const s64 min_spacing_critical = device_local_memory - 512_MiB;
    const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    minimum_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                 DEFAULT_EXPECTED_MEMORY));
    critical_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                 DEFAULT_CRITICAL_MEMORY));
}

template <class P>
BufferCache<P>::~BufferCache() = default;

template <class P>
void BufferCache<P>::RunGarbageCollector(bool aggressive_gc) {
    const u64 ticks_to_destroy = aggressive_gc ? 60 : 120;
    int num_iterations = aggressive_gc ? 64 : 32;
    // Their GPU-written data is downloaded first, all with one wait for the GPU: one wait per
    // buffer stalled the GPU thread every frame on title 1 (an 8 GB GPU near its budget, no
    // per-fence downloads keeping the buffers clean), ~2.5% of its time.
    boost::container::small_vector<BufferId, 64> evicted;
    lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, [&](BufferId buffer_id) {
        if (num_iterations == 0) {
            return true;
        }
        if constexpr (!IS_OPENGL) {
            // Queued query values (PendingGpuData) live only in this copy until their fence;
            // its deletion would drop the mark that keeps them from being read past. Skipped
            // without spending the scan budget (a few buffers; the mark clears with the GPU).
            if (slot_buffers[buffer_id].HasPendingTransfer(0, slot_buffers[buffer_id].SizeBytes(),
                                                           Buffer::PendingGpuData)) {
                return false;
            }
        }
        --num_iterations;
        // Below the critical threshold, buffers holding GPU-written data stay: evicting one
        // means downloading it first. The thresholds compare the whole device's use (mostly
        // textures) with fixed headroom, so on an 8 GB GPU the collector ran every frame once a
        // title 1 course was loaded, and the downloads were ~2.7% of the GPU thread.
        Buffer& buffer = slot_buffers[buffer_id];
        if (!aggressive_gc && !buffer.IsHostOnly() && CohBook::Feed::OnlyHere(reinterpret_cast<u64>(buffer.Handle()))) {
            return false;
        }
        evicted.push_back(buffer_id);
        return false;
    });
    if constexpr (USE_MEMORY_MAPS) {
        DownloadBuffersMemory(evicted);
    } else {
        for (const BufferId buffer_id : evicted) {
            DownloadBufferMemory(slot_buffers[buffer_id]);
        }
    }
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        for (const BufferId buffer_id : evicted) { // landed by the downloads above
            const Buffer& buffer = slot_buffers[buffer_id];
            if (!buffer.IsHostOnly()) {
                GpuCensus::GapPagesClear(buffer.CpuAddr(), buffer.SizeBytes(), true);
            }
        }
    }
    for (const BufferId buffer_id : evicted) {
        // (its download failed or was refused: it stays, as an image does, and a later pass tries again)
        if (CohBook::Feed::KeptUnsaved(reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()))) continue;
        DeleteBuffer(buffer_id);
    }
}

template <class P>
void BufferCache<P>::TickFrame() {
    if constexpr (!IS_OPENGL) { // the book's look at a buffer copy the chip does not use: no copy, no wait
        const auto [begin, size] = CohBook::Feed::WantBuffer();
        const u64 page = begin >> CACHING_PAGEBITS;
        if (const BufferId id = size != 0 && page < page_table.size() ? page_table[page] : BufferId{}; id) {
            Buffer& buffer = slot_buffers[id];
            const std::span<const u8> mapped = buffer.HostReadbackMemory();
            if (buffer.IsInBounds(begin, size) && !mapped.empty() && !buffer.IsRangeBusy(buffer.Offset(begin), size) &&
                !buffer.HasPendingTransfer(buffer.Offset(begin), size)) { // (a staged upload that has not run is in none of the bytes yet)
                CohBook::Feed::CompareBuffer(begin, mapped.subspan(buffer.Offset(begin), size));
            }
        }
    }
    // Homebrew console apps don't create or bind any channels, so this will be nullptr.
    if (!channel_state) {
        return;
    }
    runtime.TickFrame(slot_buffers);
    ++readback_frame;
    early_submit_requests = 0;
    for (size_t i = 0; i < readback_hot_count;) {
        if (readback_frame - readback_hot[i].frame > READBACK_HOT_FRAMES) {
            readback_hot[i] = readback_hot[--readback_hot_count];
        } else {
            ++i;
        }
    }
    if (static u64 frames{}; ++frames % 600 == 0) {
        u64 total{};
        size_t count{};
        std::vector<std::pair<u64, VAddr>> largest;
        for (const auto [buffer_id, buffer] : slot_buffers) {
            total += buffer->SizeBytes();
            ++count;
            largest.emplace_back(buffer->SizeBytes(), buffer->CpuAddr());
        }
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()),
                          largest.end(), std::greater<>{});
        Common::MemCensus::Set(Common::MemCensus::Gauge::BufferCacheBytes, total);
        Common::MemCensus::Set(Common::MemCensus::Gauge::BufferCacheCount, count);
        LOG_INFO(HW_GPU, "Buffer cache: {} buffers {} MiB; largest {}", count, total >> 20,
                 fmt::join(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()), ", "));
#ifdef NX2_COH_DIAG
        LOG_INFO(HW_GPU, "coh_op kept range {}: kept={} anew={} looked={} wrong={}",
                 kept_range.Verdict(), kept_range.kept, kept_range.anew, kept_range.looked,
                 kept_range.wrong);
        LookAtDmaChecks();
        LOG_INFO(HW_GPU, "{}", DmaWay::Text());
#endif
    }

    // Calculate hits and shots and move hit bits to the right
    const u32 hits = std::reduce(channel_state->uniform_cache_hits.begin(),
                                 channel_state->uniform_cache_hits.end());
    const u32 shots = std::reduce(channel_state->uniform_cache_shots.begin(),
                                  channel_state->uniform_cache_shots.end());
    std::copy_n(channel_state->uniform_cache_hits.begin(),
                channel_state->uniform_cache_hits.size() - 1,
                channel_state->uniform_cache_hits.begin() + 1);
    std::copy_n(channel_state->uniform_cache_shots.begin(),
                channel_state->uniform_cache_shots.size() - 1,
                channel_state->uniform_cache_shots.begin() + 1);
    channel_state->uniform_cache_hits[0] = 0;
    channel_state->uniform_cache_shots[0] = 0;

    const bool skip_preferred = hits * 256 < shots * 251;
    channel_state->uniform_buffer_skip_cache_size = skip_preferred ? DEFAULT_SKIP_CACHE_SIZE : 0;

    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    if (gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
        // Switch 2 titles fill the device with textures (their collector watches the budget);
        // title 1's buffers were ~200 MiB of an 8 GB GPU's ~6.8 GB in use, yet this collector
        // ran aggressively every frame on the device-wide figure, evicting up to 64 buffers (and
        // downloading the GPU-written ones, ~5% of the GPU thread) that were recreated later.
        // Collect when the buffers themselves are large.
        // (The bound is the memory profile's: Common::MemProfile buffer_cache_bound.)
        const u64 bound = Common::MemProfile::Get().buffer_cache_bound;
        if (buffer_bytes >= bound) {
            RunGarbageCollector(buffer_bytes >= 2 * bound);
        }
    } else if (total_used_memory >= minimum_memory) {
        RunGarbageCollector(total_used_memory >= critical_memory);
    }
    ++frame_tick;
#ifdef NX2_COH_DIAG
    if (frame_tick % 120 == 0) {
        const auto& x = fence_saves;
        const double n = static_cast<double>(frame_tick);
        LOG_INFO(HW_GPU, "coh_book fence_saves pictures={} batches={} pieces/picture={:.2f} bytes/picture={:.1f} "
                 "record_us/picture={:.2f} pop_us/picture={:.2f} groups={} landed together={} in rounds={} most={}", frame_tick, x.batches, x.pieces / n,
                 x.bytes / n, x.record_ns / (1000.0 * n), x.pop_ns.load() / (1000.0 * n), x.groups, x.hold_landed, x.rounds, x.most);
    }
#endif
    delayed_destruction_ring.Tick();

    for (auto& buffer : async_buffers_death_ring) {
        runtime.FreeDeferredStagingBuffer(buffer);
    }
    async_buffers_death_ring.clear();
}

template <class P>
void BufferCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        virtual_ranges.Unmap(as_id, gpu_addr, size);
    }
}

template <class P>
void BufferCache<P>::Nx2WatchLog(const char* kind, DAddr addr, u64 size) {
    if (!Nx2Watch::Enabled()) return;
    if (const int i = Nx2Watch::FindDa(addr, size); i >= 0) {
        LOG_INFO(HW_GPU, "DT p={} WATCH{} {} daddr={:#x} off={:#x} size={:#x} gpu_mod={}",
                 Core::g_nx2_present_count.load(), i, kind, addr,
                 addr - Nx2Watch::Ranges()[i].daddr, size, IsRegionGpuModified(addr, size));
    }
}

template <class P>
bool BufferCache<P>::WatchesStores() {
    return Nx2Watch::Enabled() || GpuCensus::gap_probe_on;
}

template <class P>
void BufferCache<P>::NoteStore(DAddr device_addr, u64 size) {
    if (!WatchesStores()) [[likely]] return;
    std::scoped_lock lock{mutex};
    Nx2WatchLog("cpu-write", device_addr, size);
    // A CPU store (or a transfer's, which landed the GPU bytes first) over whole pages. A partial page keeps its other gap bytes unlanded (counted).
    if (GpuCensus::gap_probe_on) GpuCensus::GapPagesWrite(device_addr, size, __builtin_return_address(0));
}

template <class P>
void BufferCache<P>::NoteGpuMark(DAddr device_addr, u64 size) {
    // Notes CurrentTick() for work that may be recorded only later (bound now, drawn after). A
    // submit in between is caught by the scheduler's record window around binding and
    // recording; tick checks then lift the noted tick to the one the work was recorded in
    // (Scheduler::RecordedTick, through BufferCacheRuntime::IsFree and Wait).
    if constexpr (!IS_OPENGL) {
        const u64 tick = runtime.CurrentTick();
        const DAddr end = device_addr + size;
#ifdef NX2_COH_DIAG
        P40::marks.Note(device_addr, end, tick, [this, state = runtime.LoadFreeRecorded()](u64 noted) {
            return runtime.IsFree(state, noted);
        });
#endif
        if (readback_hot_count != 0 && early_submit_requests < EARLY_SUBMITS_PER_FRAME) {
            for (size_t i = 0; i < readback_hot_count; ++i) {
                if (readback_hot[i].begin < end && device_addr < readback_hot[i].end) {
                    Nx2Perf::Add(Nx2Perf::Counter::EarlySubmitHits);
                    ++early_submit_requests;
                    runtime.RequestEarlySubmit();
                    break;
                }
            }
        }
        gpu_marks.Note(device_addr, end, tick, [this] { // one completion state for all of them
            return [this, state = runtime.LoadFreeRecorded()](u64 noted) { return runtime.IsFree(state, noted); };
        });
    }
}

template <class P>
std::string BufferCache<P>::DescribeGpuOwnership(DAddr device_addr, u64 size) {
    std::string text;
    if constexpr (!IS_OPENGL) {
        if (!IsRegionGpuModified(device_addr, size)) {
            return text;
        }
        const DAddr end = device_addr + size;
        text += fmt::format("tick {}", runtime.CurrentTick());
        gpu_marks.Any(device_addr, end, [&](DAddr start, DAddr stop, u64 tick) {
            text += fmt::format(" mark[{:#x},{:#x})@{}{}", start, stop, tick, runtime.IsFree(tick) ? "" : "!");
            return false;
        });
        ForEachBufferInRange(device_addr, size, [&](BufferId id, Buffer& buffer) {
            const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
            const DAddr finish = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
            const u64 offset = begin - buffer.CpuAddr();
            text += fmt::format(" buf{}[{:#x}+{:#x}] write@{}{} use@{}{} used={} pending={} "
                                "mapped={}",
                                id.index, buffer.CpuAddr(), buffer.SizeBytes(),
                                buffer.getWriteTick(),
                                runtime.IsFree(buffer.getWriteTick()) ? "" : "!",
                                buffer.LastUsageTick(),
                                runtime.IsFree(buffer.LastUsageTick()) ? "" : "!",
                                begin < finish && buffer.IsRegionUsed(offset, finish - begin) ? 1 : 0,
                                begin < finish && buffer.HasPendingTransfer(offset, finish - begin) ? 1 : 0,
                                buffer.HostReadbackMemory().empty() ? 0 : 1);
        });
    }
    return text;
}

template <class P>
void BufferCache<P>::NoteReadbackRange(DAddr begin, DAddr end, bool waited) {
    bool found = false;
    for (size_t i = 0; i < readback_hot_count; ++i) {
        ReadbackHotRange& hot = readback_hot[i];
        if (hot.begin < end && begin < hot.end) {
            hot.frame = readback_frame;
            if (waited) {
                hot.begin = (std::min)(hot.begin, begin);
                hot.end = (std::max)(hot.end, end);
            }
            found = true;
        }
    }
    if (found || !waited) {
        return;
    }
    size_t slot = readback_hot_count;
    if (slot == READBACK_HOT_RANGES) {
        slot = 0; // the one read back longest ago
        for (size_t i = 1; i < readback_hot_count; ++i) {
            if (readback_hot[i].frame < readback_hot[slot].frame) {
                slot = i;
            }
        }
    } else {
        ++readback_hot_count;
    }
    readback_hot[slot] = {.begin = begin, .end = end, .frame = readback_frame};
}

template <class P>
u64 BufferCache<P>::ReadbackTick(Buffer& buffer, DAddr device_addr, u64 size) {
    u64 tick = 0;
    if constexpr (!IS_OPENGL) {
        const DAddr end = device_addr + size;
        gpu_marks.Any(device_addr, end, [&](DAddr, DAddr, u64 noted) {
            tick = (std::max)(tick, noted);
            return false;
        });
        // A use may write the range without a mark of its own (the
        // copies into a buffer that replaces overlapping ones), and so may a pending transfer.
        const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
        const DAddr finish = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
        if constexpr (requires { buffer.PendingTransferTick(0, 0); }) {
            if (begin < finish) {
                if (runtime.IsFree(buffer.LastUsageTick())) {
                    buffer.ResetUsageTracking();
                }
                const u64 offset = begin - buffer.CpuAddr();
                tick = (std::max)(tick, buffer.RangeUseTick(offset, finish - begin, true));
                tick = (std::max)(tick, buffer.PendingTransferTick(offset, finish - begin));
            }
        }
    }
    return tick;
}

template <class P>
u64 BufferCache<P>::PendingReadbackTick(DAddr device_addr, u64 size) {
    u64 pending = 0;
    if constexpr (!IS_OPENGL) {
        if (!IsRegionGpuModified(device_addr, size)) {
            return 0;
        }
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        // As ReadBufferMapped: the GPU's progress read now, not a stale known tick.
        runtime.RefreshGpuTick();
        ForEachBufferInRange(begin, end - begin, [&](BufferId, Buffer& buffer) {
            // Only mapped readback waits for a tick that can be handed out: a buffer without host
            // readback memory takes a staging copy and a Finish whatever its tick.
            if (buffer.IsHostOnly()) {
                return;
            }
            if constexpr (requires { buffer.HostReadbackMemory(); }) {
                if (buffer.HostReadbackMemory().empty()) {
                    return;
                }
            }
            const DAddr demand_begin = (std::max)(begin, buffer.CpuAddr());
            const DAddr demand_end = (std::min)(end, buffer.CpuAddr() + buffer.SizeBytes());
            if (demand_begin >= demand_end ||
                !MemoryLacks(demand_begin, demand_end - demand_begin)) {
                return;
            }
            const u64 tick = ReadbackTick(buffer, demand_begin, demand_end - demand_begin);
            if (tick != 0 && !runtime.IsFree(tick)) {
                pending = (std::max)(pending, tick);
            }
        });
    }
    return pending;
}

template <class P>
void BufferCache<P>::WriteBackDownload(DAddr device_addr, const u8* data, u64 size,
                                       const BookLanding::Ticket& ticket, bool pop) {
    if (SaveReads::on) SaveReads::Listen();
    if (ticket) (void)CohBook::Feed::LandTicket(&*ticket, device_addr, device_addr + size, data);
    if (SaveReads::on) SaveReads::Saved(pop);
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> BufferCache<P>::GetFlushArea(DAddr device_addr,
                                                                              u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    area.emplace();
    DAddr device_addr_start_aligned = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
    DAddr device_addr_end_aligned = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
    area->start_address = device_addr_start_aligned;
    area->end_address = device_addr_end_aligned;
    return area;
}

template <class P>
void BufferCache<P>::DownloadMemory(DAddr device_addr, u64 size) {
    ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
        DownloadBufferMemory(buffer, device_addr, size);
    });
    if (GpuCensus::gap_probe_on) [[unlikely]] {
        GpuCensus::GapPagesClear(device_addr, size, false); // landed: a flush lands whole pages
    }
}

template <class P>
bool BufferCache<P>::DMAClearDirect(GPUVAddr dst_address, u64 amount, u32 value,
                                    DAddr& device_addr) {
    const std::optional<DAddr> cpu_dst_address = gpu_memory->GpuToCpuAddress(dst_address);
    const u64 size = amount * sizeof(u32);
    // One device range only if the GPU range maps contiguously.
    if (!cpu_dst_address || gpu_memory->MaxContinuousRange(dst_address, size) < size ||
        !DirectDmaClear(*cpu_dst_address, size, value)) {
        return false;
    }
    Coh::EmitRange(Coh::ViewDirect, Coh::KindDma, true, *cpu_dst_address, size);
    // Copies of the bytes outside direct pages are stale once the fill ran.
    NoteStore(*cpu_dst_address, size);
    device_addr = *cpu_dst_address;
    return true;
}

template <class P>
bool BufferCache<P>::DMACopyDirect(DAddr device_src, DAddr device_dest, GPUVAddr dest_address, u64 amount, bool through_memory) {
    const u64 host = DirectDmaCopy(device_src, device_dest, amount, through_memory);
    if (host == 0) {
        return false;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopy); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopyBytes, amount);
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(device_dest, amount);
    }
#ifdef NX2_COH_DIAG
    // (planted only where another view has the bytes: else nobody misses the telling)
    if (!CohBook::Feed::OnlyMemoryHas(device_dest, device_dest + amount) && CohBook::Feed::PlantsDma(true)) {
        ++DmaWay::counts.planted_tell;
    } else
#endif
    {
        const CohBook::Feed::Into into{{.host = host}}; // (the memory that was leased, wherever the address leads by now)
        Coh::EmitRange(Coh::ViewDirect, Coh::KindDma, true, device_dest, amount);
    }
#ifdef NX2_COH_DIAG
    DmaWay::counts.not_told += !CohBook::Feed::OnlyMemoryHas(device_dest, device_dest + amount);
#endif
    NoteStore(device_dest, amount);
    gpu_memory->InvalidateRegion(dest_address, amount, CacheType::ShaderCache); // (as in DMACopy)
    if constexpr (!IS_OPENGL) {
        runtime.SubmitIfRequested(); // the copy is recorded
    }
    return true;
}

template <class P>
Tegra::DMA::CopyResult BufferCache<P>::DMACopy(GPUVAddr src_address, GPUVAddr dest_address,
                                               u64 amount, DAddr* dest_device) {
    // One device range each: past the end of the first one, its device address leads to pages the
    // copy does not name. The caller copies any other range page by page through guest memory.
    const u64 mapped = device_memory.MappingGeneration();
    std::optional<DAddr> cpu_src_address = ContiguousDeviceRange(src_address, amount);
    std::optional<DAddr> cpu_dest_address = ContiguousDeviceRange(dest_address, amount);
    const auto fallback = [&] {
        if constexpr (!IS_OPENGL) {
            // The caller copies mapped pieces even when the first GPU page is absent.
            // Never hand its scoped store a pending direct source on cancellation.
            if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) {
                for (const auto& [gpu, bytes] : gpu_memory->GetSubmappedRange(src_address, amount)) {
                    const auto device = gpu_memory->GpuToCpuAddress(gpu);
                    if (!device || !runtime.Direct().WaitWrites(*device, bytes)) [[unlikely]] {
                        return Tegra::DMA::CopyResult::Cancelled;
                    }
                }
            }
        }
        return Tegra::DMA::CopyResult::Fallback;
    };
    if (!cpu_src_address || !cpu_dest_address) {
        return fallback();
    }
    // Between ranges no buffer copy lies over the caller copies through memory: then it also waits for what memory lacks of the source.
    const auto unregistered = [&] { return !IsRegionRegistered(*cpu_src_address, amount) && !IsRegionRegistered(*cpu_dest_address, amount); };
    bool through_memory = unregistered();
    if (DMACopyDirect(*cpu_src_address, *cpu_dest_address, dest_address, amount, through_memory)) {
        if (dest_device != nullptr) {
            *dest_device = *cpu_dest_address;
        }
        return Tegra::DMA::CopyResult::Copied;
    }
    if ((mapped & 1) != 0 || device_memory.MappingGeneration() != mapped) [[unlikely]] {
        // The addresses above may lead elsewhere by now.
        cpu_src_address = ContiguousDeviceRange(src_address, amount);
        cpu_dest_address = ContiguousDeviceRange(dest_address, amount);
        if (!cpu_src_address || !cpu_dest_address) {
            return fallback();
        }
        // Never back to a copy between buffers: the refused attempt may have put an incomplete one over the source. Through memory is right for any range.
        through_memory = through_memory || unregistered();
    }
    // MirrorLands writes on the CPU for this command, unlike a save that lands
    // behind a fence. Finish the previous window's use before touching the copy.
    if (!Common::Nx2Direct::BeforeGuestWrite(*cpu_dest_address, amount)) {
        return Tegra::DMA::CopyResult::Cancelled;
    }
    if (dest_device != nullptr) {
        *dest_device = *cpu_dest_address;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopy); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcDmaCopyBytes, amount);
    if (Nx2Direct::Pages::AnyIn(*cpu_dest_address, amount)) [[unlikely]] {
        // DirectDmaCopy refused: the CPU copies into the direct pages now (the caller, or below),
        // after every GPU access recorded so far has run.
        if constexpr (!IS_OPENGL) {
            if (!runtime.Finish()) [[unlikely]] {
                return Tegra::DMA::CopyResult::Cancelled;
            }
        }
    }
    if (through_memory) { // (as decided before the attempt)
        return fallback();
    }

    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Dma};
    if (Prov::On()) {
        const auto writer = Prov::LastWriter(*cpu_src_address, amount);
        const auto& origin = Prov::CurrentOrigin();
        const u64 seq = Prov::Write(
            "cpy", fmt::format(R"("t":"buffer","src":"{:x}","dst":"{:x}","srcd":"{:x}",)"
                               R"("dstd":"{:x}","n":{},"src_gpu":{},"lw":{},"sub":{},"pbe":{},)"
                               R"("mac":{})",
                               src_address, dest_address, *cpu_src_address, *cpu_dest_address,
                               amount, IsRegionGpuModified(*cpu_src_address, amount) ? 1 : 0,
                               writer ? writer->seq : 0, origin.sub, origin.pbe, origin.mac));
        Prov::NoteWrite(*cpu_dest_address, amount, 1, seq);
    }

    BufferId buffer_a;
    BufferId buffer_b;
    do {
        channel_state->has_deleted_buffers = false;
        buffer_a = FindBuffer(*cpu_src_address, static_cast<u32>(amount), false);
        buffer_b = FindBuffer(*cpu_dest_address, static_cast<u32>(amount), false);
    } while (channel_state->has_deleted_buffers);
    auto& src_buffer = slot_buffers[buffer_a];
    auto& dest_buffer = slot_buffers[buffer_b];
    {
        const ReadOnlySync read_only_sync{sync_read_only, true};
        SynchronizeBuffer(src_buffer, *cpu_src_address, static_cast<u32>(amount));
    }
    SynchronizeBuffer(dest_buffer, *cpu_dest_address, static_cast<u32>(amount));
    std::array copies{BufferCopy{
        .src_offset = src_buffer.Offset(*cpu_src_address),
        .dst_offset = dest_buffer.Offset(*cpu_dest_address),
        .size = amount,
    }};

    boost::container::small_vector<std::pair<DAddr, size_t>, 4> tmp_intervals;
    auto mirror = [&](DAddr base_address, DAddr base_address_end) {
        const u64 size = base_address_end - base_address;
        const DAddr diff = base_address - *cpu_src_address;
        const DAddr new_base_address = *cpu_dest_address + diff;
        tmp_intervals.push_back({new_base_address, size});
        // The copy proves these bytes written: they land at the next fence whether or not a read
        // of them was noticed. Only with the "done" held
        // behind
        // the landing: told early, the game would read the old bytes.
        if (Tegra::Nx2HeldDoneOn()) {
            uncommitted_gpu_modified_ranges.Add(new_base_address, size);
        }
    };
    std::vector<std::pair<u64, u64>> mirrored; ///< (decide) Offsets of what memory has at the source
    // A CPU read of a pending window write waits. Do not read the parts
    // only the chip copies. Keep offsets for overlapping source and target.
    const auto read = [&](u64 device, u64 size) {
        if constexpr (!IS_OPENGL) {
            if (!runtime.Direct().WaitWrites(device, size)) return false;
        }
        tmp_buffer.resize(amount);
        if (GpuCensus::gap_probe_on) [[unlikely]] {
            GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Dma, device, size,
                                      __builtin_return_address(0));
        }
        device_memory.ReadBlockUnsafe(device, tmp_buffer.data() + (device - *cpu_src_address), size);
        return true;
    };
    if (!CohBook::Feed::CaptureMirror(reinterpret_cast<u64>(src_buffer.Handle()), *cpu_src_address,
                                      *cpu_src_address + amount, read, mirrored)) {
        return Tegra::DMA::CopyResult::Cancelled;
    }
    // Queue the complement only after every read succeeded, including
    // pieces the source copy lost to a guest store during capture.
    u64 at = 0;
    for (const auto& [lo, hi] : mirrored) {
        if (at < lo) mirror(*cpu_src_address + at, *cpu_src_address + lo);
        at = hi;
    }
    if (at < amount) mirror(*cpu_src_address + at, *cpu_src_address + amount);
    const bool has_new_downloads = tmp_intervals.size() != 0;
    for (const auto& pair : tmp_intervals) {
        NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteDma, pair.second);
        if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
            Tegra::Nx2MarkGpuWritten(pair.first, pair.second);
        }
    }
    const auto& copy = copies[0];
    if constexpr (!IS_OPENGL) CohBook::Feed::CopyReads(reinterpret_cast<u64>(src_buffer.Handle()), *cpu_src_address, *cpu_src_address + amount);
    // Coh: a guest copy into the destination's buffer copy
    {
        const CohBook::Feed::Into into{{.buffer = reinterpret_cast<u64>(dest_buffer.Handle()), .dma = CohBook::Feed::Dma::Copy}};
        Coh::EmitRange(Coh::ViewBuffer, Coh::KindDma, true, *cpu_dest_address, amount);
    }
    src_buffer.MarkUsage(copy.src_offset, copy.size, false);
    dest_buffer.MarkUsage(copy.dst_offset, copy.size);
    runtime.CopyBuffer(dest_buffer, src_buffer, copies, true, Nx2Perf::BreakReason::Upload);
    if (has_new_downloads) {
        NoteGpuMark(*cpu_dest_address, amount);
        const bool should_sync = Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
        if (should_sync && !runtime.Finish()) [[unlikely]] {
            return Tegra::DMA::CopyResult::Cancelled;
        }
        if constexpr (!IS_OPENGL) {
            runtime.SubmitIfRequested(); // the copy is recorded
        }
    }

    if (SaveReads::on) SaveReads::Listen();
    for (const auto& [lo, hi] : mirrored) CohBook::Feed::MirrorLands(reinterpret_cast<u64>(dest_buffer.Handle()), *cpu_dest_address + lo, *cpu_dest_address + hi, tmp_buffer.data() + lo);
    if (SaveReads::on) {
        SaveReads::Mirrored();
        SaveReads::Listen();
        for (const auto& [at, size] : tmp_intervals) CohBook::Feed::CopyOwes(at, at + size);
        SaveReads::Owed();
    }
    // The unsafe write tells no cache: programs copied in this way (or over a rejected one) are
    // captured again (upstream 4b70c0c0a2).
    gpu_memory->InvalidateRegion(dest_address, amount, CacheType::ShaderCache);
    return Tegra::DMA::CopyResult::Copied;
}

template <class P>
bool BufferCache<P>::DMAClear(GPUVAddr dst_address, u64 amount, u32 value) {
    // One device range, as DMACopy: the caller fills any other page by page.
    const std::optional<DAddr> cpu_dst_address =
        ContiguousDeviceRange(dst_address, amount * sizeof(u32));
    if (!cpu_dst_address) {
        return false;
    }
    return DMAClearAt(*cpu_dst_address, amount * sizeof(u32), value);
}

template <class P>
bool BufferCache<P>::DMAClearAt(DAddr device_addr, u64 size, u32 value) {
    const bool dest_dirty = IsRegionRegistered(device_addr, size);
    if (!dest_dirty) {
        return false;
    }

    const BufferId buffer = FindBuffer(device_addr, static_cast<u32>(size), false);
    Buffer& dest_buffer = slot_buffers[buffer];
    const u32 offset = dest_buffer.Offset(device_addr);
    // Coh: a guest fill of the buffer copy
    {
        const CohBook::Feed::Into into{{.buffer = reinterpret_cast<u64>(dest_buffer.Handle()), .dma = CohBook::Feed::Dma::Clear}};
        Coh::EmitRange(Coh::ViewBuffer, Coh::KindDma, true, device_addr, size);
    }
    runtime.ClearBuffer(dest_buffer, offset, size, value, Nx2Perf::BreakReason::Clear);
    dest_buffer.MarkUsage(offset, size);
    return true;
}

template <class P>
void BufferCache<P>::CohMarkWritten(BufferId buffer_id, DAddr device_addr, u64 size) noexcept {
    // The caller's note is taken back first: the inherit below can fill, and a fill marks its
    // own bytes written (it must find the defaults: a write of its own)
    const u8 source = std::exchange(coh_bind_source, u8{0});
    const bool bounded = std::exchange(coh_bind_bounded, false);
    const bool in_op = std::exchange(coh_bind_op, false);
    CohBindWritten(buffer_id, Coh::ViewBuffer, device_addr, size, source, bounded, in_op);
}

template <class P>
void BufferCache<P>::CohBindDirect(const Binding& binding, u64 written_bytes,
                                   const DirectAdmission& admission, u32 stage) noexcept {
    // Bounded: the shader's own bound or a proven written size; and a compute binding whose
    // write bound was evaluated, even when the bound gave the whole binding. (Out of line:
    // BindDirectStorage keeps its shape.)
    const bool bounded =
        admission.shader_bound || (binding.written_size != 0 && (stage == StorageBindingSite::Compute ? coh_declared[stage][coh_bind_index].why != CohBook::Feed::PointerChanged : !coh_end_moved)) ||
        (admission.bound_proven && stage == StorageBindingSite::Compute);
    CohBindWritten(NULL_BUFFER_ID, Coh::ViewDirect, binding.device_addr, written_bytes,
                   binding.size_source, bounded, true);
}

template <class P>
void BufferCache<P>::CohBindWritten(BufferId buffer_id, u8 view, DAddr device_addr, u64 size,
                                    u8 source, bool bounded, bool in_op) noexcept {
    const bool guessed = source >= static_cast<u8>(SizeSource::Guess8M) && !bounded;
    // The book hears which buffer copy was bound, and of a storage binding whose it is and why its reach is a guess.
    CohBook::Feed::Bound bound{.buffer = buffer_id == NULL_BUFFER_ID ? 0 : reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()), .guessed = guessed, .dma = CohBook::Feed::Now().dma};
    if (const u8 stage = std::exchange(coh_bind_stage, u8{0xff}); in_op && stage < coh_declared.size() && coh_bind_index < coh_declared[stage].size()) {
        const CohDeclared& declared = coh_declared[stage][coh_bind_index];
        bound.program = declared.program;
        bound.beside = declared.beside;
        if (stage == StorageBindingSite::Compute) {
            bound.reached = ComputeReach(coh_bind_index);
            bound.word_reach = ComputeWordReach(coh_bind_index);
        }
        bound.why = declared.why;
        bound.stage = stage;
        bound.index = coh_bind_index;
        bound.storage = true;
        bound.guessed = guessed && declared.why != CohBook::Feed::Proven;
        // (not where the second look found another end: the size word of the slot was read as early as that one)
        if (bound.guessed && stage != StorageBindingSite::Compute && !coh_end_moved && channel_state->storage_buffers[stage][coh_bind_index].device_addr == device_addr) {
            bound.word_reach = DrawWordReach(stage, coh_bind_index);
#ifdef NX2_COH_DIAG
            if (bound.word_reach != 0) Nx2Perf::Add(Nx2Perf::Counter::LeaseUnreadSlot);
#endif
        }
    }
    const CohBook::Feed::Into into{bound};
    (void)Coh::EmitBindReach(view, device_addr, size, in_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                                 ObtainBufferSynchronize sync_info,
                                                                 ObtainBufferOperation post_op) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return {&slot_buffers[NULL_BUFFER_ID], 0};
    }
    return ObtainCPUBuffer(*device_addr, size, sync_info, post_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainCPUBuffer(
    DAddr device_addr, u32 size, ObtainBufferSynchronize sync_info, ObtainBufferOperation post_op,
    bool may_write, bool* capture_clean) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Dma};
    const BufferId buffer_id = FindBuffer(device_addr, size, false);
    Buffer& buffer = slot_buffers[buffer_id];

    // synchronize op
    switch (sync_info) {
    case ObtainBufferSynchronize::FullSynchronize: {
        [[maybe_unused]] const bool no_upload = SynchronizeBuffer(buffer, device_addr, size);
        if constexpr (!IS_OPENGL) { // (its caller reads right after this, there is no other door)
            const bool present = CohBook::Feed::ObtainReads(reinterpret_cast<u64>(buffer.Handle()),
                device_addr, device_addr + size, capture_clean != nullptr);
            if (capture_clean) *capture_clean = no_upload && present;
        }
        break;
    }
    default:
        break;
    }

    // The callers record GPU reads or writes of the range (native indirect snapshots, query
    // values, image/buffer DMA): CPU writes into the mapped buffer must wait for them.
    buffer.MarkUsage(buffer.Offset(device_addr), size, may_write);

    switch (post_op) {
    case ObtainBufferOperation::MarkAsWritten:
        NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteObtain, size);
        MarkWrittenBuffer(buffer_id, device_addr, size);
        break;
    default:
        break;
    }

    return {&buffer, buffer.Offset(device_addr)};
}

template <class P>
void BufferCache<P>::AcceptObtainedWrite(GPUVAddr gpu_addr, u32 size) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return;
    }
    const u64 page = *device_addr >> CACHING_PAGEBITS;
    const BufferId buffer_id = page < page_table.size() ? page_table[page] : BufferId{};
    if (!buffer_id) {
        return;
    }
    NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteObtain, size);
    MarkWrittenBuffer(buffer_id, *device_addr, size);
}

template <class P>
void BufferCache<P>::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                               u32 size) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        // An unmapped address: bind nothing rather than read an empty optional.
        channel_state->uniform_buffers[stage][index] = NULL_BINDING;
        Nx2Diag::Note(Nx2Diag::Counter::NullUboGraphics, [&] {
            return fmt::format("stage {} cbuf {}: unmapped address {:#x} size {:#x}", stage, index,
                               gpu_addr, size);
        });
        return;
    }
    const Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = BufferId{},
    };
    channel_state->uniform_buffers[stage][index] = binding;
}

template <class P>
void BufferCache<P>::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    channel_state->uniform_buffers[stage][index] = NULL_BINDING;
}

template <class P>
void BufferCache<P>::UpdateGraphicsBuffers(bool is_indexed) {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateGraphicsBuffers(is_indexed);
    } while (channel_state->has_deleted_buffers);
    if (GpuCensus::On()) [[unlikely]] {
        CensusQueryUses(true, is_indexed);
    }
}

template <class P>
void BufferCache<P>::UpdateComputeBuffers(bool retry) {
    if (!retry) {
        compute_reroute_slots = 0; // a fresh dispatch: every slot may be direct again
    }
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateComputeBuffers();
    } while (channel_state->has_deleted_buffers);
    if (GpuCensus::On()) [[unlikely]] {
        CensusQueryUses(false, false);
    }
}

template <class P>
void BufferCache<P>::CensusQueryUses(bool graphics, bool is_indexed) {
    if constexpr (!IS_OPENGL) {
        const u64 tick = runtime.CurrentTick();
        if (!GpuCensus::QueryDestsLive(tick)) [[likely]] {
            return;
        }
        using GpuCensus::QueryUse;
        const auto note = [tick](QueryUse use, const Binding& binding) {
            if (binding.device_addr != 0) {
                GpuCensus::NoteQueryUse(use, binding.device_addr, binding.size, tick);
            }
        };
        if (!graphics) {
            ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
                note(QueryUse::Uniform, channel_state->compute_uniform_buffers[index]);
            });
            ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
                note(QueryUse::Storage, channel_state->compute_storage_buffers[index]);
            });
            return;
        }
        if (is_indexed) {
            note(QueryUse::Index, channel_state->index_buffer);
        }
        for (const Binding& binding : channel_state->vertex_buffers) {
            note(QueryUse::Vertex, binding);
        }
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
                note(QueryUse::Uniform, channel_state->uniform_buffers[stage][index]);
            });
            ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                note(QueryUse::Storage, channel_state->storage_buffers[stage][index]);
            });
        }
    }
}

template <class P>
void BufferCache<P>::BindHostGeometryBuffers(bool is_indexed) {
    if (is_indexed) {
        BindHostIndexBuffer();
    } else if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            runtime.BindQuadIndexBuffer(draw_state.topology, draw_state.vertex_buffer.first,
                                        draw_state.vertex_buffer.count);
        }
    }
    BindHostVertexBuffers();
    BindHostTransformFeedbackBuffers();
    if (current_draw_indirect) {
        BindHostDrawIndirectBuffers();
    }
}

template <class P>
void BufferCache<P>::BindHostStageBuffers(size_t stage) {
    BindHostGraphicsUniformBuffers(stage);
    BindHostGraphicsStorageBuffers(stage);
    BindHostGraphicsTextureBuffers(stage);
}

template <class P>
void BufferCache<P>::BindHostComputeBuffers(u32 pointer_bank) {
    if constexpr (IS_OPENGL) {
        BindHostComputeUniformBuffers(pointer_bank);
    } else {
        // Compute storage is admitted after the uniform buffers are bound (the write bounds read
        // them) and before the first storage descriptor. A refusal rewinds the descriptors and
        // the dispatch capture and re-runs the update with the refused slots legacy; each pass
        // forces a new slot legacy, so it ends.
        for (u32 pass = 0;; ++pass) {
            const auto mark = runtime.DescriptorMark();
            BindHostComputeUniformBuffers(pointer_bank);
            if (AdmitComputeStorage()) [[likely]] {
                break;
            }
            if (pass > NUM_COMPUTE_STORAGE_BUFFERS) [[unlikely]] {
                // Cannot happen (a refused slot routes legacy): a tripwire. The slots left
                // unadmitted are admitted again at their bind, bound
                // as none only if that is refused.
                LOG_CRITICAL(HW_GPU, "nx2direct: compute storage admission did not settle");
                break;
            }
            runtime.RewindDescriptors(mark);
            ReachAsksAgain(); // the next admission reads the newly bound uniforms
#ifdef NX2_COH_DIAG
            if (pass == 0) Nx2Perf::Add(Nx2Perf::Counter::ComputeRetried);
#endif
            runtime.RestartDispatchCapture();
            UpdateComputeBuffers(true);
        }
    }
    BindHostComputeStorageBuffers();
    BindHostComputeTextureBuffers();
    if (any_buffer_uploaded) {
        runtime.PostCopyBarrier(Nx2Perf::BreakReason::Upload);
        any_buffer_uploaded = false;
    }
}

template <class P>
void BufferCache<P>::SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                            const UniformBufferSizes* sizes) {
    if (channel_state->enabled_uniform_buffer_masks != mask) {
        channel_state->fast_bound_uniform_buffers.fill(0);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers.fill(~u32{0});
            channel_state->uniform_buffer_binding_sizes.fill({});
        }
    }
    channel_state->enabled_uniform_buffer_masks = mask;
    channel_state->uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::SetComputeUniformBufferState(u32 mask,
                                                  const ComputeUniformBufferSizes* sizes) {
    channel_state->enabled_compute_uniform_buffer_mask = mask;
    channel_state->compute_uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::FlushSsboMemoCounts() const {
    static_assert(SsboMemoCount(Nx2Perf::Counter::SsboBindMemoBackoffLost) + 1 ==
                  std::tuple_size_v<decltype(ssbo_bind_memo_counts)>);
    for (u32 i = 0; i < ssbo_bind_memo_counts.size(); ++i) {
        if (ssbo_bind_memo_counts[i] != 0) {
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                             static_cast<u32>(Nx2Perf::Counter::SsboBindMemoHits) + i),
                         ssbo_bind_memo_counts[i]);
            ssbo_bind_memo_counts[i] = 0;
        }
    }
}

template <class P>
void BufferCache<P>::NoteSsboBindMemoMismatch(const char* what, u32 stage, u32 index,
                                              const Binding& memo, const Binding& fresh,
                                              bool memo_direct, bool fresh_direct) const {
    ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoMismatch)];
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        const auto text = [](const Binding& b) {
            return fmt::format("device {:#x} gpu {:#x} size {:#x} written {:#x} buffer {} "
                               "segments {}+{} direct {} native {} deferred {} "
                               "class {}",
                               b.device_addr, b.gpu_addr, b.size, b.written_size,
                               b.buffer_id.index, b.segment_first, b.segment_count, b.direct,
                               b.native, b.deferred, b.read_class);
        };
        LOG_ERROR(HW_GPU,
                  "ssbo_bind_memo mismatch ({}, stage {} slot {}): memo {} (direct {}), fresh {} "
                  "(direct {})",
                  what, stage, index, text(memo), memo_direct, text(fresh), fresh_direct);
    }
}

template <class P>
void BufferCache<P>::UnbindGraphicsStorageBuffers(size_t stage) {
    FlushSsboMemoCounts();
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_graphics_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_storage_buffers[stage]));
        }
    }
    channel_state->enabled_storage_buffers[stage] = 0;
    channel_state->written_storage_buffers[stage] = 0;
}

template <class P>
inline bool BufferCache<P>::EnableGraphicsStorage(size_t stage, size_t ssbo_index, bool is_written) {
    const bool already_enabled =
        ((channel_state->enabled_storage_buffers[stage] >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_graphics_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping graphics storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return false;
            }
        }
    }
    channel_state->enabled_storage_buffers[stage] |= u64{1} << ssbo_index;
    channel_state->written_storage_buffers[stage] |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_graphics_storage_buffers;
        }
    }
    return true;
}

template <class P>
bool BufferCache<P>::BindGraphicsRootStorageBuffer(size_t stage, size_t index,
                                                  const Shader::StorageBufferDescriptor& desc,
                                                  u64 shader_hash, std::atomic<u64>* small_reported,
                                                  bool host_base) {
    if (!EnableGraphicsStorage(stage, index, desc.is_written)) {
        return false;
    }
    Binding& binding = channel_state->storage_buffers[stage][index];
    binding = NULL_BINDING;
    read_bound_sites[stage][index] = {};
    graphics_write_bounds[stage][index] = {}; // (a root table's words: not evaluated)
    Common::Nx2Direct::t_pointer_waited = false;
    Common::Nx2Direct::t_read_deferred = false;
    const auto& tables = maxwell3d->root_tables;
    const auto root = ReadRootTable<u64>(tables, desc.cbuf_offset);
    if (!root || !*root) {
        return false;
    }
    const bool cbuf_descriptor = desc.indirect_offset == Shader::INDIRECT_CBUF_DESCRIPTOR;
    const bool indirect = desc.indirect_offset != ~0U && !cbuf_descriptor;
    const RootDescriptor named = cbuf_descriptor ? DecodeCbufDescriptor(*root) : RootDescriptor{*root, 0};
    const auto size = cbuf_descriptor ? std::optional{named.size}
                      : !indirect && !desc.is_written
                          ? ReadRootTable<u64>(tables, desc.cbuf_offset + sizeof(u64))
                          : std::nullopt;
    const StorageBindingSite site{
        .shader_hash = shader_hash, .stage = static_cast<u32>(stage),
        .index = static_cast<u32>(index), .static_size = desc.static_size,
        .small_reported = small_reported, .written_size = desc.written_size,
        .access_size = desc.access_size,
        .defer = indirect && host_base && !desc.is_written && DeferPointers(),
        .read_class = static_cast<u8>(Shader::ClassifyReadBound(desc)),
        .table_pointer = indirect, .sized = size.has_value()};
    GPUVAddr pointer{};
    if (indirect) {
        // The root contains the holder, not the descriptor. Only the guest entry may defer.
        const GPUVAddr entry = StorageTableEntry<true>(*gpu_memory, *root, desc.indirect_offset);
        if (!entry) {
            return false;
        }
        auto& deferred = deferred_pointers[stage][index];
        binding = StorageBufferBinding(entry, desc.cbuf_index,
                                       desc.is_written, true, site, &pointer, &deferred,
                                       &ssbo_decode_memos[stage][index]);
        SettleDeferredPointer(binding, deferred, host_base, true, &pointer);
    } else {
        binding = StorageBufferBinding(RootDescriptor{named.address, size.value_or(0)}, desc.cbuf_index,
                                       desc.is_written, true, site, &pointer, nullptr,
                                       &ssbo_decode_memos[stage][index]);
    }
    if (Prov::On()) {
        Prov::NoteSsbo(static_cast<u32>(stage), binding.gpu_addr, binding.device_addr, binding.size,
                       desc.is_written);
    }
    return binding.buffer_id != NULL_BUFFER_ID;
}

template <class P>
bool BufferCache<P>::BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index,
                                               u32 cbuf_offset, bool is_written, u64 shader_hash,
                                               u32 static_size, std::atomic<u64>* small_reported,
                                               u32 written_size, u32 indirect_offset,
                                               u32 access_size, bool host_base, u8 read_class,
                                               const std::vector<u32>* read_bound,
                                               const std::vector<u32>* written_bound) {
    if (!EnableGraphicsStorage(stage, ssbo_index, is_written)) {
        return false;
    }
    graphics_write_bounds[stage][ssbo_index] = {};
    read_bound_sites[stage][ssbo_index] = {}; // (a binding that ends as none below must not get the size of the program before)
    const auto& cbuf = maxwell3d->state.shader_stages[stage].const_buffers[cbuf_index];
    GPUVAddr ssbo_addr = cbuf.address + cbuf_offset;
    if (indirect_offset == Shader::INDIRECT_CBUF_DESCRIPTOR) {
        Binding& named = channel_state->storage_buffers[stage][ssbo_index];
        named = StorageBufferBinding(
            DecodeCbufDescriptor(gpu_memory->Read<u64>(ssbo_addr)), cbuf_index, is_written, true,
            {.shader_hash = shader_hash, .stage = static_cast<u32>(stage),
             .index = static_cast<u32>(ssbo_index), .static_size = static_size,
             .small_reported = small_reported, .read_class = read_class, .sized = true},
            nullptr, nullptr, &ssbo_decode_memos[stage][ssbo_index]);
        deferred_pointers[stage][ssbo_index] = {};
        return named.buffer_id != NULL_BUFFER_ID;
    }
    if (indirect_offset != ~0U) {
        // The pointer is an entry of a table the constant buffer points to.
        const GPUVAddr holder = gpu_memory->Read<u64>(ssbo_addr);
        ssbo_addr = StorageTableEntry(*gpu_memory, holder, indirect_offset);
        if (!ssbo_addr) {
            channel_state->storage_buffers[stage][ssbo_index] = NULL_BINDING;
            return false;
        }
    }
    // A native (Switch 2) program's storage pointer is bare in graphics stages too: the word
    // after it is another parameter, not a size (see StorageBufferBinding). The exception is an
    // NVN storage descriptor slot, which holds an address and a size (upstream df46b37751).
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool sized =
        native && IsNvnStorageSlot(stage, cbuf_index, cbuf_offset, indirect_offset != ~0U,
                                   is_written, cbuf.enabled, cbuf.size);
    Binding& binding = channel_state->storage_buffers[stage][ssbo_index];
    DeferredPointer& deferred = deferred_pointers[stage][ssbo_index];
    Common::Nx2Direct::t_pointer_waited = false;
    GPUVAddr pointer = 0;
    binding = StorageBufferBinding(
        ssbo_addr, cbuf_index, is_written, native,
        {.shader_hash = shader_hash, .stage = static_cast<u32>(stage),
         .index = static_cast<u32>(ssbo_index), .static_size = static_size,
         .small_reported = small_reported, .written_size = written_size,
         .access_size = access_size,
         .defer = host_base && !is_written && DeferPointers(),
         .read_class = read_class,
         .table_pointer = indirect_offset != ~0U,
         .sized = sized},
        &pointer, &deferred,
        &ssbo_decode_memos[stage][ssbo_index]);
    SettleDeferredPointer(binding, deferred, host_base, indirect_offset != ~0U, &pointer);
    read_bound_sites[stage][ssbo_index] =
        read_bound != nullptr && !read_bound->empty() && (indirect_offset == ~0U || !is_written)
            ? ReadBoundSite{.program = read_bound,
                            .pointer = pointer,
                            .cbuf_index = cbuf_index,
                            .cbuf_offset = cbuf_offset,
                            .static_size = static_size,
                            .record = indirect_offset != ~0U ? ssbo_addr : 0,
                            .whole = indirect_offset != ~0U ? binding.size : 0}
            : ReadBoundSite{};
    if (is_written && written_size == 0 && indirect_offset == ~0U && written_bound != nullptr &&
        !written_bound->empty()) {
        // Evaluated by UpdateStorageBuffers, after the stage's uniform buffers.
        graphics_write_bounds[stage][ssbo_index] = {.program = written_bound,
                                                    .pointer = pointer,
                                                    .cbuf_index = cbuf_index,
                                                    .cbuf_offset = cbuf_offset};
    } else if (is_written && written_size != 0 && indirect_offset == ~0U) {
        // A constant end: nothing to work out, but the pointer it counts from is looked at again (LookAgain).
        graphics_write_bounds[stage][ssbo_index] = {.program = nullptr,
                                                    .pointer = pointer,
                                                    .cbuf_index = cbuf_index,
                                                    .cbuf_offset = cbuf_offset};
    }
    if (Prov::On()) {
        Prov::NoteSsbo(static_cast<u32>(stage), binding.gpu_addr, binding.device_addr, binding.size,
                       is_written);
    }
    return (channel_state->storage_buffers[stage][ssbo_index].buffer_id != NULL_BUFFER_ID);
}

template <class P>
void BufferCache<P>::UnbindGraphicsTextureBuffers(size_t stage) {
    channel_state->enabled_texture_buffers[stage] = 0;
    channel_state->written_texture_buffers[stage] = 0;
    channel_state->image_texture_buffers[stage] = 0;
}

template <class P>
void BufferCache<P>::BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr,
                                               u32 size, PixelFormat format, bool is_written,
                                               bool is_image) {
    channel_state->enabled_texture_buffers[stage] |= 1U << tbo_index;
    channel_state->written_texture_buffers[stage] |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_texture_buffers[stage] |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->texture_buffers[stage][tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::UnbindComputeStorageBuffers() {
    FlushSsboMemoCounts();
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_compute_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_compute_storage_buffers));
        }
    }
    channel_state->enabled_compute_storage_buffers = 0;
    channel_state->written_compute_storage_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
    compute_write_bound_any = false;
}

template <class P>
void BufferCache<P>::BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                              bool is_written, u64 shader_hash, u32 static_size,
                                              std::atomic<u64>* small_reported,
                                              u32 indirect_offset, u32 written_size,
                                              const std::vector<u32>* written_bound,
                                              u32 access_size, bool host_base, u8 read_class,
                                              const std::vector<u32>* read_bound, bool short_table) {
    if (ssbo_index >= channel_state->compute_storage_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Storage buffer index {} exceeds maximum storage buffer count",
                  ssbo_index);
        return;
    }
    const bool already_enabled =
        ((channel_state->enabled_compute_storage_buffers >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_compute_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping compute storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return;
            }
        }
    }
    channel_state->enabled_compute_storage_buffers |= u64{1} << ssbo_index;
    channel_state->written_compute_storage_buffers |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_compute_storage_buffers;
        }
    }

    // Evaluated by BindHostComputeStorageBuffers, after the uniform buffers are bound.
    compute_write_bounds[ssbo_index] = {};
    read_bound_sites[StorageBindingSite::Compute][ssbo_index] = {};
    const auto& launch_desc = kepler_compute->launch_description;
    if (((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) == 0) {
        LOG_WARNING(HW_GPU, "Skipped binding SSBO: cbuf index {} is not enabled", cbuf_index);
        channel_state->compute_storage_buffers[ssbo_index] = NULL_BINDING;
        return;
    }

    const auto& cbufs = launch_desc.const_buffer_config;
    GPUVAddr ssbo_addr = cbufs[cbuf_index].Address() + cbuf_offset;
    if (indirect_offset == Shader::INDIRECT_CBUF_DESCRIPTOR) {
        channel_state->compute_storage_buffers[ssbo_index] = StorageBufferBinding(
            DecodeCbufDescriptor(gpu_memory->Read<u64>(ssbo_addr)), cbuf_index, is_written, true,
            {.shader_hash = shader_hash, .stage = StorageBindingSite::Compute,
             .index = static_cast<u32>(ssbo_index), .static_size = static_size,
             .small_reported = small_reported, .read_class = read_class, .sized = true},
            nullptr, nullptr, &ssbo_decode_memos[StorageBindingSite::Compute][ssbo_index]);
        compute_deferred_pointers[ssbo_index] = {};
        return;
    }
    if (indirect_offset != ~0U) {
        const GPUVAddr holder = gpu_memory->Read<u64>(ssbo_addr);
        ssbo_addr = StorageTableEntry(*gpu_memory, holder, indirect_offset);
        if (!ssbo_addr) {
            channel_state->compute_storage_buffers[ssbo_index] = NULL_BINDING;
            return;
        }
    }
    GPUVAddr pointer = 0;
    Binding& binding = channel_state->compute_storage_buffers[ssbo_index];
    DeferredPointer& deferred = compute_deferred_pointers[ssbo_index];
    Common::Nx2Direct::t_pointer_waited = false;
    binding =
        StorageBufferBinding(ssbo_addr, cbuf_index, is_written, kepler_compute->IsNativeMode(),
                             {.shader_hash = shader_hash, .stage = StorageBindingSite::Compute,
                              .index = static_cast<u32>(ssbo_index), .static_size = static_size,
                              .small_reported = small_reported, .written_size = written_size,
                              .access_size = access_size,
                              .defer = host_base && !is_written && DeferPointers(),
                              .read_class = read_class,
                              .table_pointer = indirect_offset != ~0U && !short_table},
                             &pointer, &deferred,
                             &ssbo_decode_memos[StorageBindingSite::Compute][ssbo_index]);
    SettleDeferredPointer(binding, deferred, host_base, indirect_offset != ~0U, &pointer);
    if (indirect_offset == ~0U) {
        coh_reach.pointers[ssbo_index] = {pointer, cbuf_index, cbuf_offset, static_size};
    }
    read_bound_sites[StorageBindingSite::Compute][ssbo_index] =
        read_bound != nullptr && !read_bound->empty() && (indirect_offset == ~0U || !is_written)
            ? ReadBoundSite{.program = read_bound,
                            .pointer = pointer,
                            .cbuf_index = cbuf_index,
                            .cbuf_offset = cbuf_offset,
                            .static_size = static_size,
                            .record = indirect_offset != ~0U ? ssbo_addr : 0,
                            .whole = indirect_offset != ~0U ? binding.size : 0}
            : ReadBoundSite{};
    if (is_written && written_size == 0 && written_bound != nullptr && !written_bound->empty()) {
        compute_write_bounds[ssbo_index] = {.program = written_bound,
                                            .pointer = pointer,
                                            .cbuf_index = cbuf_index,
                                            .cbuf_offset = cbuf_offset,
                                            .record = indirect_offset != ~0U ? ssbo_addr : 0};
        compute_write_bound_any = true;
    } else if (is_written && written_size != 0 && indirect_offset == ~0U) {
        // A constant end: nothing to work out, but the pointer it counts from is looked at again (ComputeWrittenSize).
        compute_write_bounds[ssbo_index] = {.program = nullptr,
                                            .pointer = pointer,
                                            .cbuf_index = cbuf_index,
                                            .cbuf_offset = cbuf_offset};
    }
    if (Prov::On()) {
        Prov::NoteSsbo(5, binding.gpu_addr, binding.device_addr, binding.size, is_written);
    }
}

template <class P>
void BufferCache<P>::UnbindComputeTextureBuffers() {
    channel_state->enabled_compute_texture_buffers = 0;
    channel_state->written_compute_texture_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                              PixelFormat format, bool is_written, bool is_image) {
    if (tbo_index >= channel_state->compute_texture_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Texture buffer index {} exceeds maximum texture buffer count",
                  tbo_index);
        return;
    }
    channel_state->enabled_compute_texture_buffers |= 1U << tbo_index;
    channel_state->written_compute_texture_buffers |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_compute_texture_buffers |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->compute_texture_buffers[tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
bool BufferCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_gpu_modified_ranges.Empty() || !committed_gpu_modified_ranges.empty();
}

template <class P>
void BufferCache<P>::AccumulateFlushes() {
    if (uncommitted_gpu_modified_ranges.Empty()) {
        return;
    }
    committed_gpu_modified_ranges.emplace_back(std::move(uncommitted_gpu_modified_ranges));
}

template <class P>
bool BufferCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return (!async_buffers.empty() && async_buffers.front().has_value());
}

template <class P>
void BufferCache<P>::CommitAsyncFlushesHigh() {
    GpuCensus::Scope census_scope{GpuCensus::Key::CommitCalls, GpuCensus::Key::CommitNs};
    AccumulateFlushes();

    if (committed_gpu_modified_ranges.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }

    auto it = committed_gpu_modified_ranges.begin();
    while (it != committed_gpu_modified_ranges.end()) {
        auto& current_intervals = *it;
        auto next_it = std::next(it);
        while (next_it != committed_gpu_modified_ranges.end()) {
            next_it->ForEach([&current_intervals](DAddr start, DAddr end) {
                current_intervals.Subtract(start, end - start);
            });
            next_it++;
        }
        it++;
    }

    boost::container::small_vector<std::pair<BufferCopy, BufferId>, 16> downloads;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    for (const Common::RangeSet<DAddr>& range_set : committed_gpu_modified_ranges) {
        range_set.ForEach([&](DAddr interval_lower, DAddr interval_upper) {
            const std::size_t size = interval_upper - interval_lower;
            const DAddr device_addr = interval_lower;
            ForEachBufferInRange(device_addr, size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_start = buffer.CpuAddr();
                const DAddr buffer_end = buffer_start + buffer.SizeBytes();
                const DAddr new_start = (std::max)(buffer_start, device_addr);
                const DAddr new_end = (std::min)(buffer_end, device_addr + size);
                const DAddr buffer_addr = buffer.CpuAddr();
                const auto add_download = [&](DAddr start, DAddr end) {
                    const u64 new_offset = start - buffer_addr;
                    const u64 new_size = end - start;
                    downloads.push_back({
                        BufferCopy{
                            .src_offset = new_offset,
                            .dst_offset = total_size_bytes,
                            .size = new_size,
                        },
                        buffer_id,
                    });
                    // Align up to avoid cache conflicts
                    constexpr u64 align = 64ULL;
                    constexpr u64 mask = ~(align - 1ULL);
                    total_size_bytes += (new_size + align - 1) & mask;
                    largest_copy = (std::max)(largest_copy, new_size);
                };

                CohBook::Feed::OnlyInBuffer(reinterpret_cast<u64>(buffer.Handle()), new_start, new_end,
                    [&](u64 start, u64 bytes) {
                        ++fence_saves.pieces;
                        fence_saves.bytes += bytes;
                        add_download(start, start + bytes);
                    }, true);
            });
        });
    }
    committed_gpu_modified_ranges.clear();
    if (downloads.empty()) {
        if (GpuCensus::On()) [[unlikely]] {
            GpuCensus::NoteDownloadCopies({}); // the marks queued nothing still GPU-modified
        }
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }
    if (GpuCensus::On()) [[unlikely]] {
        u64 bytes = 0;
        u64 pages = 0;
        std::vector<std::pair<u64, u64>> copies;
        copies.reserve(downloads.size());
        u64 tick = 0; // a query copy destination's uses (none on OpenGL)
        if constexpr (!IS_OPENGL) {
            tick = runtime.CurrentTick();
        }
        for (const auto& [copy, buffer_id] : downloads) {
            const DAddr begin = slot_buffers[buffer_id].CpuAddr() + copy.src_offset;
            bytes += copy.size;
            pages += ((begin + copy.size - 1) >> Core::DEVICE_PAGEBITS) -
                     (begin >> Core::DEVICE_PAGEBITS) + 1;
            copies.emplace_back(begin, copy.size);
            GpuCensus::NoteQueryUse(GpuCensus::QueryUse::Download, begin, copy.size, tick);
        }
        GpuCensus::Add(GpuCensus::Key::QueuedCopies, downloads.size());
        GpuCensus::Add(GpuCensus::Key::QueuedBytes, bytes);
        GpuCensus::Add(GpuCensus::Key::QueuedPages, pages);
        GpuCensus::NoteDownloadCopies(copies);
    }
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
    boost::container::small_vector<PendingCopy, 4> normalized_copies;
    Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbAsyncFlush};
    const bool batch = !IS_OPENGL;
    if (!batch) {
        runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
    } else if constexpr (!IS_OPENGL) {
        runtime.BeginSaveBatch();
    }
    for (auto& [copy, buffer_id] : downloads) {
        copy.dst_offset += download_staging.offset;
        BufferCopy second_copy{copy};
        Buffer& buffer = slot_buffers[buffer_id];
        second_copy.src_offset = static_cast<size_t>(buffer.CpuAddr()) + copy.src_offset;
        const DAddr orig_device_addr = static_cast<DAddr>(second_copy.src_offset);
        // Capture the destination before recording the copy.
        auto ticket = BookLanding::CaptureTicket(BookLanding::Path::BufferPop, 0, orig_device_addr,
                                         orig_device_addr + copy.size);
        buffer.MarkUsage(copy.src_offset, copy.size, false);
        if (!batch) {
            const std::array copies{copy};
            runtime.CopyBuffer(download_staging.buffer, buffer, copies, false, Nx2Perf::BreakReason::Readback);
        }
        normalized_copies.push_back({second_copy, std::move(ticket)});
    }
    if (!batch) {
        runtime.PostCopyBarrier(Nx2Perf::BreakReason::Readback);
    } else if constexpr (!IS_OPENGL) {
        // Only the GPU commands are grouped. Every piece keeps its own ticket and landing.
        [[maybe_unused]] const u64 groups =
            runtime.RecordSaveBatch(download_staging.buffer, downloads, slot_buffers);
#ifdef NX2_COH_DIAG
        fence_saves.groups += groups;
#endif
    }
    pending_downloads.emplace_back(std::move(normalized_copies));
    async_buffers.emplace_back(download_staging);
}

template <class P>
bool BufferCache<P>::CommitAsyncFlushes() {
    const u64 start = CohBook::Counting ? Nx2Perf::CsNowNs() : 0;
    CommitAsyncFlushesHigh();
    if (CohBook::Counting) fence_saves.record_ns += Nx2Perf::CsNowNs() - start;
    // Still pop the empty slot, but no real tick for already-struck bytes.
    const bool recorded = async_buffers.back().has_value();
    fence_saves.batches += recorded;
    return recorded;
}

template <class P>
bool BufferCache<P>::CommittedSaves(std::vector<u64>& pages) const {
    if (async_buffers.empty() || !async_buffers.back()) {
        return true;
    }
    return std::ranges::all_of(pending_downloads.back(), [&](const PendingCopy& save) {
        return save.ticket && CohBook::Feed::SavePages(&*save.ticket, pages);
    });
}

template <class P>
void BufferCache<P>::PopAsyncFlushes() {
#ifdef NX2_COH_DIAG
    const u64 start = Nx2Perf::CsNowNs();
    PopAsyncBuffers();
    if (SaveReads::on) SaveReads::Arm(); // (before the fence is signalled)
    fence_saves.pop_ns += Nx2Perf::CsNowNs() - start;
#else
    PopAsyncBuffers();
#endif
}

template <class P>
bool BufferCache<P>::ReadTrapMemoUsed() const {
    return Core::Memory::ReadTrapsConfigured() || Prov::Enabled();
}

template <class P>
void BufferCache<P>::PopAsyncBuffers() {
    GpuCensus::Scope census_scope{GpuCensus::Key::PopCalls, GpuCensus::Key::PopNs};
    if (async_buffers.empty()) {
        return;
    }
    if (!async_buffers.front().has_value()) {
        async_buffers.pop_front();
        return;
    }
    auto& downloads = pending_downloads.front();
    auto& async_buffer = async_buffers.front();
    u8* base = async_buffer->mapped_span.data();
    const size_t base_offset = async_buffer->offset;
    // The download census: the bytes and pages written, and (EDEN_NX2_GPU_CENSUS_DL_COMPARE=1,
    // default off even with the census: it compares every page in the lock hold and doubles it)
    // the pages they change.
    const bool census = GpuCensus::On();
    static const bool census_compare = [] {
        const char* const value = std::getenv("EDEN_NX2_GPU_CENSUS_DL_COMPARE");
        return value != nullptr && value[0] == '1';
    }();
    const auto census_copy = [&](DAddr start, DAddr end, const u8* data) {
        u64 pages = 0;
        u64 changed = 0;
        for (DAddr at = start; at < end;) {
            const DAddr next = (std::min)(Common::AlignDown(at, Core::DEVICE_PAGESIZE) +
                                              Core::DEVICE_PAGESIZE,
                                          end);
            ++pages;
            if (census_compare) {
                const u8* const guest = device_memory.GetPointer<u8>(at);
                if (guest == nullptr ||
                    std::memcmp(guest, data + (at - start), next - at) != 0) {
                    ++changed;
                }
            }
            at = next;
        }
        GpuCensus::Add(GpuCensus::Key::CopiedBytes, end - start);
        GpuCensus::Add(GpuCensus::Key::CopiedPages, pages);
        GpuCensus::Add(GpuCensus::Key::ChangedPages, changed);
    };
    for (const auto& [copy, ticket] : downloads) {
        const DAddr device_addr = static_cast<DAddr>(copy.src_offset);
        const u64 dst_offset = copy.dst_offset - base_offset;
        const u8* read_mapped_memory = base + dst_offset;
        const auto land = [&](DAddr start, DAddr end) {
            if (census) [[unlikely]] {
                census_copy(start, end, &read_mapped_memory[start - device_addr]);
            }
            // Through WriteBackDownload, as the sync download paths: the 64-byte chunks with
            // collected CPU writes not applied yet keep the CPU's bytes.
            WriteBackDownload(start, &read_mapped_memory[start - device_addr], end - start, ticket, true);
        };
        // An intervening device invalidation can remove the scheduler's mark,
        // never the physical ticket. L clips stores, reuse and superseded bytes.
        land(device_addr, device_addr + copy.size);
    }
    async_buffers_death_ring.emplace_back(*async_buffer);
    async_buffers.pop_front();
    pending_downloads.pop_front();
}

template <class P>
void BufferCache<P>::PopAsyncFlushesTogether(std::unique_lock<Common::SpinRecursiveMutex>& lock, size_t pops) {
    bool together = !GpuCensus::On();
#ifdef NX2_COH_DIAG
    together = together && !SaveReads::on; // (these two keep their state under the lock)
    const u64 start = Nx2Perf::CsNowNs();
#endif
    if (!together) {
        for (size_t i = 0; i < pops; ++i) {
            PopAsyncFlushes();
        }
        return;
    }
    // A round of the fence thread: everything in it is through on the chip. L needs no cache lock (rules O5): who may write is asked page by page under the stripe,
    // and nothing in it touches a buffer. So one hold takes the batches out, one hold clears their lists, and the lock is not taken back for the end of the
    // tickets: the recorder waited for it at each dispatch, and this thread for the recorder at each batch. Only this thread pops.
    struct Batch {
        typename decltype(pending_downloads)::value_type pieces;
        Async_Buffer staging;
    };
    std::vector<Batch> batches; // (its tickets end with it, behind the lock: the book first, then the debts of their pages)
    pops = (std::min)(pops, async_buffers.size());
    batches.reserve(pops);
    for (size_t i = 0; i < pops; ++i) {
        if (async_buffers[i]) batches.push_back({std::move(pending_downloads[batches.size()]), *async_buffers[i]});
    }
    lock.unlock();
    {
        SCOPE_EXIT { lock.lock(); };
        for (const Batch& batch : batches) {
            const u8* const base = batch.staging.mapped_span.data();
            for (const auto& [copy, ticket] : batch.pieces) {
                WriteBackDownload(static_cast<DAddr>(copy.src_offset), base + (copy.dst_offset - batch.staging.offset), copy.size, ticket, true);
            }
        }
    }
    for (const Batch& batch : batches) {
        async_buffers_death_ring.emplace_back(batch.staging);
        pending_downloads.pop_front();
    }
    async_buffers.erase(async_buffers.begin(), async_buffers.begin() + static_cast<std::ptrdiff_t>(pops));
#ifdef NX2_COH_DIAG
    ++fence_saves.rounds;
    fence_saves.most = (std::max<u64>)(fence_saves.most, batches.size());
    fence_saves.hold_landed += batches.size();
#endif
    lock.unlock();
    batches.clear();
#ifdef NX2_COH_DIAG
    fence_saves.pop_ns += Nx2Perf::CsNowNs() - start;
#endif
}

template <class P>
bool BufferCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    return size != 0 && CohBook::Feed::LackedBy(CohBook::Feed::What::Buffer, addr, addr + size);
}

template <class P>
bool BufferCache<P>::StorageBufferAliases(GPUVAddr descriptor, u32 cbuf_index,
                                          GPUVAddr target, u32 size,
                                          std::pair<GPUVAddr, u32>* binding_out,
                                          bool table_pointer) const {
    // Inside one 4 KiB block a translated start proves the whole range mapped.
    const bool descriptor_mapped =
        (WithinGpuBlock(descriptor, 16) && gpu_memory->GpuToCpuAddressWalked(descriptor)) ||
        gpu_memory->IsFullyMappedRange(descriptor, 16);
    if (!descriptor_mapped ||
        gpu_memory->IsMemoryDirty(descriptor, 16, VideoCommon::CacheType::BufferCache) ||
        GuestBuffersAlias(descriptor, 16, target, size)) return true;
    // The widest binding the descriptor can make, written or not: read-only bindings round up to
    // the page; a written table pointer keeps the 64 MiB cap, which is wider than a read-only one
    // when EDEN_NX2_TABLE_PTR_REACH_MIB sets less (graphics reach): then both are decoded.
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    Binding binding = StorageBufferBinding(descriptor, cbuf_index, false, native,
                                           {.table_pointer = table_pointer});
    if (table_pointer && native && Nx2TablePtr::reach[1] < 64_MiB) {
        const Binding written = StorageBufferBinding(descriptor, cbuf_index, true, native,
                                                     {.table_pointer = true});
        if (written.gpu_addr == binding.gpu_addr && written.size > binding.size) {
            binding = written;
        } else if (written.gpu_addr != binding.gpu_addr && written.size != 0) [[unlikely]] {
            return true; // not one range: unsure
        }
    }
    if (binding_out != nullptr) {
        *binding_out = {binding.gpu_addr, binding.size};
    }
    if (binding.gpu_addr == 0 || binding.size == 0) return false;
    return GuestBuffersAlias(binding.gpu_addr, binding.size, target, size);
}

template <class P>
bool BufferCache<P>::GuestBuffersAlias(GPUVAddr source, u32 source_size,
                                       GPUVAddr target, u32 target_size) const {
    // The answer only depends on the page tables.
    const size_t memory_id = gpu_memory->GetID();
    const u64 generation = gpu_memory->MappingGeneration();
    // Multiplicative mixing: the XOR of shifted addresses put the ~40 pairs of a race into a
    // few of the 64 slots (2,200 conflict misses per frame).
    const u64 hash = (source * 0x9E3779B97F4A7C15ULL) ^ (target * 0xC2B2AE3D27D4EB4FULL) ^
                     (((u64{source_size} << 32) | target_size) * 0x165667B19E3779F9ULL) ^
                     u64{memory_id};
    // Two ways per set, most recently used first: in a direct-mapped table two pairs that
    // share a slot evict each other on every draw.
    const size_t set = (((hash ^ (hash >> 29)) >> 32) % (GuestAliasProofCount / 2)) * 2;
    const auto matches = [&](const GuestAliasProof& proof) {
        return proof.generation == generation && proof.memory_id == memory_id &&
               proof.source == source && proof.source_size == source_size &&
               proof.target == target && proof.target_size == target_size;
    };
    auto& proof = guest_alias_proofs[set];
    if (!matches(proof)) {
        std::swap(proof, guest_alias_proofs[set + 1]);
    }
    bool aliases;
    if (matches(proof)) {
        aliases = proof.aliases;
    } else {
        aliases = GuestBuffersAliasSegments(source, source_size, target, target_size, memory_id,
                                            generation);
        proof = GuestAliasProof{
            .memory_id = memory_id,
            .generation = generation,
            .source = source,
            .target = target,
            .source_size = source_size,
            .target_size = target_size,
            .aliases = aliases,
        };
    }
    return aliases;
}

template <class P>
bool BufferCache<P>::GuestBuffersAliasSegments(GPUVAddr source, u32 source_size, GPUVAddr target,
                                               u32 target_size, size_t memory_id,
                                               u64 generation) const {
    // Two ranges inside 4 KiB blocks take GuestBuffersAliasUncached's own short path.
    if (WithinGpuBlock(source, source_size) && WithinGpuBlock(target, target_size)) {
        return GuestBuffersAliasUncached(source, source_size, target, target_size);
    }
    // Two ways per set, most recently used first (as guest_alias_proofs).
    const u64 hash = (source * 0x9E3779B97F4A7C15ULL) ^
                     ((u64{source_size} << 8 | u64{memory_id}) * 0xC2B2AE3D27D4EB4FULL);
    const size_t set = (((hash ^ (hash >> 29)) >> 32) % (GuestSourceSegmentCount / 2)) * 2;
    const auto matches = [&](const GuestSourceSegments& entry) {
        return entry.generation == generation && entry.memory_id == memory_id &&
               entry.source == source && entry.source_size == source_size;
    };
    auto& entry = guest_source_segments[set];
    if (!matches(entry)) {
        std::swap(entry, guest_source_segments[set + 1]);
    }
    if (!matches(entry)) {
        // GuestBuffersAliasUncached's walk of the source, kept: any target aliases a source that
        // is not fully mapped or has a range without translation.
        entry.memory_id = memory_id;
        entry.generation = generation;
        entry.source = source;
        entry.source_size = source_size;
        entry.segments.clear();
        entry.aliases_any = !gpu_memory->IsFullyMappedRange(source, source_size);
        if (!entry.aliases_any) {
            for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(source, source_size)) {
                const auto physical = gpu_memory->GpuToCpuAddress(address);
                if (!physical) {
                    entry.aliases_any = true;
                    break;
                }
                entry.segments.emplace_back(*physical, bytes);
            }
        }
    }
    if (entry.aliases_any) return true;
    // The target (12 bytes of cbuf0) inside one 4 KiB block lies in one GPU page: a walked
    // translation proves it mapped as one segment.
    boost::container::small_vector<std::pair<DAddr, u64>, 4> target_segments;
    bool target_untranslated = false;
    const std::optional<DAddr> target_walked =
        WithinGpuBlock(target, target_size) ? gpu_memory->GpuToCpuAddressWalked(target)
                                            : std::nullopt;
    if (target_walked) {
        target_segments.emplace_back(*target_walked, target_size);
    } else {
        if (!gpu_memory->IsFullyMappedRange(target, target_size)) return true;
        for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(target, target_size)) {
            const auto physical = gpu_memory->GpuToCpuAddress(address);
            if (!physical) {
                target_untranslated = true;
                break;
            }
            target_segments.emplace_back(*physical, bytes);
        }
    }
    if (entry.segments.empty()) return false;
    if (target_untranslated) return true;
    for (const auto& [physical, bytes] : entry.segments) {
        for (const auto& [target_physical, target_bytes] : target_segments) {
            if (physical < target_physical + target_bytes && target_physical < physical + bytes) {
                return true;
            }
        }
    }
    return false;
}

template <class P>
bool BufferCache<P>::GuestBuffersAliasUncached(GPUVAddr source, u32 source_size,
                                               GPUVAddr target, u32 target_size) const {
    // Ranges inside one 4 KiB block lie in one GPU page each (pages are at least that large):
    // when the walk sees both mapped, each is one segment translating linearly from its start,
    // so compare the device ranges without walking. Anything else takes the full walk.
    if (WithinGpuBlock(source, source_size) && WithinGpuBlock(target, target_size)) {
        const std::optional<DAddr> physical = gpu_memory->GpuToCpuAddressWalked(source);
        const std::optional<DAddr> target_physical = gpu_memory->GpuToCpuAddressWalked(target);
        if (physical && target_physical) {
            return *physical < *target_physical + target_size &&
                   *target_physical < *physical + source_size;
        }
    }
    if (!gpu_memory->IsFullyMappedRange(source, source_size) ||
        !gpu_memory->IsFullyMappedRange(target, target_size)) return true;
    const auto target_ranges = gpu_memory->GetSubmappedRange(target, target_size);
    for (const auto& [address, bytes] : gpu_memory->GetSubmappedRange(source, source_size)) {
        const auto physical = gpu_memory->GpuToCpuAddress(address);
        if (!physical) return true;
        for (const auto& [target_address, target_bytes] : target_ranges) {
            const auto target_physical = gpu_memory->GpuToCpuAddress(target_address);
            if (!target_physical || (*physical < *target_physical + target_bytes &&
                                     *target_physical < *physical + bytes)) return true;
        }
    }
    return false;
}

template <class P>
bool BufferCache<P>::IsRegionRegistered(DAddr addr, size_t size) {
    const DAddr end_addr = addr + size;
    const u64 page_end = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    for (u64 page = addr >> CACHING_PAGEBITS; page < page_end;) {
        const BufferId buffer_id = page_table[page];
        if (!buffer_id) {
            ++page;
            continue;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buf_start_addr = buffer.CpuAddr();
        const DAddr buf_end_addr = buf_start_addr + buffer.SizeBytes();
        if (buf_start_addr < end_addr && addr < buf_end_addr) {
            return true;
        }
        page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    }
    return false;
}

template <class P>
bool BufferCache<P>::IsRegionCpuModified(DAddr addr, size_t size) {
    return true;
}

template <class P>
void BufferCache<P>::UseBound(Buffer& buffer, BufferId id, [[maybe_unused]] DAddr device_addr, u32 offset, u32 size, [[maybe_unused]] bool read) {
    buffer.MarkUsage(offset, size, false);
    if constexpr (!IS_OPENGL) {
        if (read && id && id != NULL_BUFFER_ID) CohBook::bound_proofs.Bound(runtime.UseStamp(), buffer.book_view, device_addr, device_addr + size, true);
        else CohBook::bound_proofs.NotRead(runtime.UseStamp());
    }
}

template <class P>
void BufferCache<P>::BindHostIndexBuffer() {
#ifdef NX2_COH_DIAG
    coh_end_by_index = false;
#endif
    index_window = 0;
    index_slice = {};
    if (skip_index_binding) {
        return;
    }
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Index};
    Buffer& buffer = slot_buffers[channel_state->index_buffer.buffer_id];
    TouchBuffer(buffer, channel_state->index_buffer.buffer_id);
    const u32 offset = buffer.Offset(channel_state->index_buffer.device_addr);
    const u32 size = channel_state->index_buffer.size;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const bool restart = maxwell3d->regs.primitive_restart.enabled != 0;
    if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        if (draw_state.index_buffer.format == Maxwell::IndexFormat::UnsignedByte &&
            draw_state.topology != Maxwell::PrimitiveTopology::Quads &&
            draw_state.topology != Maxwell::PrimitiveTopology::QuadStrip) {
            Nx2Perf::Add(Nx2Perf::Counter::U8DrawGuest);
            // CPU-current guest bytes are widened straight into the upload ring: no host buffer
            // sync and no Uint8Pass breaking the render pass. GPU-written ranges keep Uint8Pass.
            // The whole [0, first + count) range is widened since the draw reads from firstIndex.
            const DAddr device_addr = channel_state->index_buffer.device_addr;
            if (size != 0 && !current_draw_indirect &&
                draw_state.inline_index_draw_indexes.empty() &&
                !IsRegionGpuModified(device_addr, size)) {
                index_slice = runtime.BindWidenedU8IndexBuffer(draw_state.topology, restart,
                                                               ImmediateBufferWithData(device_addr, size));
                return;
            }
        }
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            // EDEN_NX2_QUAD_CPU=1|0 (default 1): the U8 branch's gates and read for
            // quads, expanded as QuadIndexedPass would (no compute pass breaking the render
            // pass). Only for first index 0: the pass adds first as a base but reads from element
            // 0, which the CPU path does not copy. Everything else keeps the pass.
            static const bool quad_cpu = [] {
                const char* const value = std::getenv("EDEN_NX2_QUAD_CPU");
                const bool on = value == nullptr || value[0] != '0';
                LOG_INFO(HW_GPU, "EDEN_NX2_QUAD_CPU: {}", on ? "on" : "off");
                return on;
            }();
            if (draw_state.base_index != 0) {
                Nx2Perf::Add(Nx2Perf::Counter::QuadBaseIndexNonzero);
            }
            if (quad_cpu) {
                const DAddr device_addr = channel_state->index_buffer.device_addr;
                const u32 count = draw_state.index_buffer.count;
                const u32 bytes = count * u32(draw_state.index_buffer.FormatSizeInBytes());
                Nx2Perf::Counter fallback;
                if (current_draw_indirect) {
                    fallback = Nx2Perf::Counter::QuadFbIndirect;
                } else if (!draw_state.inline_index_draw_indexes.empty()) {
                    fallback = Nx2Perf::Counter::QuadFbInline;
                } else if (draw_state.index_buffer.first != 0) {
                    fallback = Nx2Perf::Counter::QuadFbFirstNonzero;
                } else if (count < 4 || size < bytes) {
                    fallback = Nx2Perf::Counter::QuadFbShort;
                } else if (IsRegionGpuModified(device_addr, bytes)) {
                    fallback = Nx2Perf::Counter::QuadFbGpuModified;
                } else if (IsDirectWritePending(device_addr, bytes)) {
                    // The read below would wait for that GPU write; the pass stays GPU-ordered.
                    fallback = Nx2Perf::Counter::QuadFbDirectPending;
                } else {
                    const Nx2Perf::ScopedNs quad_ns{Nx2Perf::Counter::QuadCpuNs, Nx2Perf::enabled};
                    Nx2Perf::Add(Nx2Perf::Counter::CcQuadExpandBytes, bytes); // copycensus
                    runtime.BindExpandedQuadIndexBuffer(
                        draw_state.index_buffer.format,
                        draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip,
                        ImmediateBufferWithData(device_addr, bytes));
                    return;
                }
                Nx2Perf::Add(fallback);
            }
        }
    }
    if (draw_state.inline_index_draw_indexes.empty()) {
        bool synced = false, marked = false;
        if constexpr (!IS_OPENGL && !HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
            const DAddr device_addr = channel_state->index_buffer.device_addr;
            if (GeometryFromWindow(buffer, device_addr, size, marked, true)) [[unlikely]] {
                const u64 mapping = device_memory.MappingGeneration();
                const auto direct = ResolveDirectGeometry(device_addr, size, index_window);
                // The slice was looked up before the lease: only on the mapping that still stands is it this list's memory.
                if (direct && (mapping & 1) == 0 && device_memory.MappingGeneration() == mapping) {
                    runtime.OrderIndexWindow(device_addr, size);
                    runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format,
                                            draw_state.index_buffer.first,
                                            draw_state.index_buffer.count, direct->first,
                                            direct->second, size, restart);
                    return;
                }
                index_window = 0;
            }
            if (const auto shadow = TryShadowBinding(channel_state->index_buffer.buffer_id,
                                                     channel_state->index_buffer.device_addr,
                                                     size, false, false, synced, marked)) {
                runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format,
                                        draw_state.index_buffer.first,
                                        draw_state.index_buffer.count, shadow->buffer,
                                        static_cast<u32>(shadow->offset), size, restart);
                index_slice = {shadow->mapped_span, static_cast<u32>(draw_state.index_buffer.FormatSizeInBytes())};
                return;
            }
        }
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, channel_state->index_buffer.device_addr, size);
        }
    } else {
        Nx2Perf::Add(Nx2Perf::Counter::Uploads);
        Nx2Perf::Add(Nx2Perf::Counter::UploadBytes, size);
        Nx2Perf::UploadSiteScope inline_site{Nx2Perf::UploadSite::Inline};
        Nx2Perf::AddUploadSiteBytes(size); // copycensus
        if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
            const std::array<BufferCopy, 1> direct{{BufferCopy{.src_offset = 0, .dst_offset = 0, .size = size}}};
            if (u8* const mapped = DirectWritePointer(buffer, direct)) {
                std::memcpy(mapped, draw_state.inline_index_draw_indexes.data(), size);
                Nx2Perf::Add(Nx2Perf::Counter::UploadDirect);
                Nx2Perf::Add(Nx2Perf::Counter::UploadDirectBytes, size);
            } else {
                auto upload_staging = runtime.UploadStagingBuffer(size);
                std::array<BufferCopy, 1> copies{{BufferCopy{.src_offset = upload_staging.offset, .dst_offset = 0, .size = size}}};
                std::memcpy(upload_staging.mapped_span.data(), draw_state.inline_index_draw_indexes.data(), size);
                runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, Nx2Perf::BreakReason::Upload);
                if constexpr (!IS_OPENGL) {
                    buffer.MarkPendingTransfer(0, size, Buffer::PendingUpload | Buffer::PendingInMain);
                }
            }
        } else {
            buffer.ImmediateUpload(0, draw_state.inline_index_draw_indexes);
        }
    }
    if constexpr (HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const u32 new_offset = offset + draw_state.index_buffer.first * u32(draw_state.index_buffer.FormatSizeInBytes());
        runtime.BindIndexBuffer(buffer, new_offset, size);
    } else {
        UseBound(buffer, channel_state->index_buffer.buffer_id, channel_state->index_buffer.device_addr, offset, size);
        runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format, draw_state.index_buffer.first, draw_state.index_buffer.count, buffer, offset, size, restart);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size,
                                          u32 stride) {
    if constexpr (IS_OPENGL) {
        runtime.BindVertexBuffer(index, buffer, offset, size, stride);
    } else {
        runtime.BindVertexBuffer(index, buffer.Handle(), offset, size, stride);
    }
}

template <class P>
Binding& BufferCache<P>::VertexBufferSlot(u32 index) {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
const Binding& BufferCache<P>::VertexBufferSlot(u32 index) const {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
void BufferCache<P>::UpdateVertexBufferSlot(u32 index, const Binding& binding) {
    Binding& slot = VertexBufferSlot(index);
    if (slot.device_addr != binding.device_addr || slot.size != binding.size) {
        ++vertex_buffers_serial;
    }
    slot = binding;
    if (binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
        enabled_vertex_buffers_mask |= (1u << index);
    } else {
        enabled_vertex_buffers_mask &= ~(1u << index);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Vertex};

#ifdef __ANDROID__
    const bool use_optimized_vertex_buffers = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool use_optimized_vertex_buffers = true;
#endif

    if (use_optimized_vertex_buffers) {
        auto& flags = maxwell3d->dirty.flags;
        u32 enabled_mask = enabled_vertex_buffers_mask;
        HostBindings<Buffer> bindings{};
        u32 last_index = (std::numeric_limits<u32>::max)();
        const auto flush_bindings = [&]() {
            if (bindings.buffers.empty()) {
                return;
            }
            bindings.max_index = bindings.min_index + static_cast<u32>(bindings.buffers.size());
            runtime.BindVertexBuffers(bindings);
            bindings = HostBindings<Buffer>{};
            last_index = (std::numeric_limits<u32>::max)();
        };
        while (enabled_mask != 0) {
            const u32 index = std::countr_zero(enabled_mask);
            enabled_mask &= (enabled_mask - 1);
            const Binding& binding = VertexBufferSlot(index);
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            bool synced = false, marked = false;
            vertex_slices[index] = {};
            vertex_windows[index] = 0; // (the proof of what a draw covers would read an earlier draw's buffer there)
            if constexpr (!IS_OPENGL) {
                if (const auto direct = GeometryFromWindow(buffer, binding.device_addr, binding.size, marked)
                                            ? ResolveDirectGeometry(binding.device_addr, binding.size,
                                                                    vertex_windows[index])
                                            : std::nullopt)
                    [[unlikely]] {
                    flush_bindings();
                    runtime.BindVertexBuffer(index, direct->first, direct->second, binding.size,
                                             maxwell3d->regs.vertex_streams[index].stride);
                    Nx2Perf::Add(Nx2Perf::Counter::DirectVertexBindings);
                    // Every draw binds it again: its class R note is for the work recorded then.
                    flags[Dirty::VertexBuffer0 + index] = true;
                    continue;
                }
                if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr,
                                                         binding.size, false, false, synced, marked)) {
                    flush_bindings();
                    runtime.BindVertexBuffer(index, shadow->buffer,
                                             static_cast<u32>(shadow->offset), binding.size,
                                             maxwell3d->regs.vertex_streams[index].stride);
                    vertex_slices[index] = shadow->mapped_span;
                    // The next draw must bind again: the cached buffer, or a newer snapshot.
                    flags[Dirty::VertexBuffer0 + index] = true;
                    continue;
                }
            }
            if (!synced) {
                const ReadOnlySync read_only_sync{sync_read_only, true};
                SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            }
            if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
                LOG_INFO(HW_GPU, "DT p={} VB idx={} daddr={:#x} size={:#x} stride={} gpu_mod={} divisor={}",
                         Core::g_nx2_present_count.load(), index, binding.device_addr, binding.size,
                         maxwell3d->regs.vertex_streams[index].stride,
                         IsRegionGpuModified(binding.device_addr, binding.size),
                         maxwell3d->regs.vertex_stream_instances.IsInstancingEnabled(index));
                if (Nx2Watch::Enabled()) Nx2Watch::Add(binding.device_addr, binding.size, binding.device_addr);
            }
            if (!flags[Dirty::VertexBuffer0 + index]) {
                if constexpr (!IS_OPENGL) CohBook::bound_proofs.Bound(runtime.UseStamp(), buffer.book_view, binding.device_addr, binding.device_addr + binding.size, false);
                flush_bindings();
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;
#ifdef NX2_COH_DIAG
            if constexpr (!IS_OPENGL) CohBook::Feed::GeometryBound();
#endif
            const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
            const u32 offset = buffer.Offset(binding.device_addr);
            UseBound(buffer, binding.buffer_id, binding.device_addr, offset, binding.size);
            if constexpr (!IS_OPENGL) {
                buffer.NoteVertexBind(offset, binding.size); // EDEN_NX2_RP_KEEP_UPLOAD
            }
            if (!bindings.buffers.empty() && index != last_index + 1) {
                flush_bindings();
            }
            if (bindings.buffers.empty()) {
                bindings.min_index = index;
            }
            bindings.buffers.push_back(&buffer);
            bindings.offsets.push_back(offset);
            bindings.sizes.push_back(binding.size);
            bindings.strides.push_back(stride);
            last_index = index;
        }
        flush_bindings();
        if constexpr (!IS_OPENGL) CohBook::bound_proofs.VerticesDone(runtime.UseStamp());
    } else {
        HostBindings<typename P::Buffer> host_bindings;
        bool any_valid{false};
        auto& flags = maxwell3d->dirty.flags;
        for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
            const Binding& binding = channel_state->vertex_buffers[index];
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            if (!flags[Dirty::VertexBuffer0 + index]) {
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;

            host_bindings.min_index = (std::min)(host_bindings.min_index, index);
            host_bindings.max_index = (std::max)(host_bindings.max_index, index);
            any_valid = true;
        }

        if (any_valid) {
            host_bindings.max_index++;
            for (u32 index = host_bindings.min_index; index < host_bindings.max_index; index++) {
                flags[Dirty::VertexBuffer0 + index] = false;

                const Binding& binding = channel_state->vertex_buffers[index];
                Buffer& buffer = slot_buffers[binding.buffer_id];

                const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
                const u32 offset = buffer.Offset(binding.device_addr);
                buffer.MarkUsage(offset, binding.size, false);
                if constexpr (!IS_OPENGL) {
                    buffer.NoteVertexBind(offset, binding.size); // EDEN_NX2_RP_KEEP_UPLOAD
                }

                host_bindings.buffers.push_back(&buffer);
                host_bindings.offsets.push_back(offset);
                host_bindings.sizes.push_back(binding.size);
                host_bindings.strides.push_back(stride);
            }
            runtime.BindVertexBuffers(host_bindings);
        }
    }
}

template <class P>
void BufferCache<P>::BindHostDrawIndirectBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Indirect};
    const auto bind_buffer = [this](Binding& binding, [[maybe_unused]] size_t slot) {
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        if constexpr (!IS_OPENGL) {
            // Where memory has them the chip reads the words there: a copy behind their writer would end the pass.
            u64 host{}; const auto window = ResolveDirectGeometry(binding.device_addr, binding.size, host); // (nobody asks where it lies)
            binding.direct = window.has_value(); // (the book's list leaves it out)
            runtime.indirect_windows[slot] = window.value_or(std::pair<typename Runtime::DirectBufferHandle, u32>{});
            if (window) {
                // Draws of one pass are not ordered: neither behind a write of this pass, nor a later one before it (as BindWindowUniform).
                (void)runtime.EndPassThatWrote(binding.device_addr, binding.size);
                runtime.NoteWindowRead(binding.device_addr, binding.size);
                return;
            }
        }
        const ReadOnlySync read_only_sync{sync_read_only, true};
        SynchronizeBuffer(buffer, binding.device_addr, binding.size);
        UseBound(buffer, binding.buffer_id, binding.device_addr, buffer.Offset(binding.device_addr), binding.size);
    };
    if (current_draw_indirect->include_count) {
        bind_buffer(channel_state->count_buffer_binding, 1);
    }
    bind_buffer(channel_state->indirect_buffer_binding, 0);
}

template <class P>
std::optional<u32> BufferCache<P>::BoundWord([[maybe_unused]] size_t stage, [[maybe_unused]] u32 index, [[maybe_unused]] u32 offset) const {
    if constexpr (!IS_OPENGL) {
        const u32 mask = channel_state->enabled_uniform_buffer_masks[stage];
        if (index >= NUM_GRAPHICS_UNIFORM_BUFFERS || ((mask >> index) & 1) == 0) return std::nullopt;
        // (the enabled ones are bound in ascending order, one descriptor each)
        const std::span<const u8> bytes = runtime.PaperVertexUniform(uniform_entries + std::popcount(mask & ((1U << index) - 1)));
        u32 word;
        if (offset > bytes.size() || bytes.size() - offset < sizeof(word)) return std::nullopt;
        std::memcpy(&word, bytes.data() + offset, sizeof(word));
        return word;
    }
    return std::nullopt;
}

/// HighestDrawVertex once more, from the slice of the upload ring the indices were bound from. None: bound from a window or a buffer copy.
template <class P>
std::optional<u32> BufferCache<P>::BoundHighestVertex() const {
    const auto& ib = maxwell3d->draw_manager.draw_state.index_buffer;
    const auto& [bytes, width] = index_slice;
    const u64 size = ib.FormatSizeInBytes(), begin = u64{ib.first} * size, count = ib.count;
    if (bytes.empty() || width != size || begin > bytes.size() || count > (bytes.size() - begin) / size) return std::nullopt;
    u32 highest = 0;
    for (u64 i = 0; i < count; ++i) {
        u32 value = 0;
        std::memcpy(&value, bytes.data() + begin + i * size, size);
        highest = (std::max)(highest, value);
    }
    // (the first look refused a base vertex below 0; a restart marker or a wrap round is a very large vertex here)
    return static_cast<u32>((std::min<u64>)(u64{highest} + maxwell3d->draw_manager.draw_state.base_index, (std::numeric_limits<u32>::max)()));
}

/// Rule 3.7q: the end of a draw's stores (GraphicsWrittenSize) took values from guest memory before this draw's uniform buffers were bound. Now they are:
/// the end once more from the bytes the chip will read. Another pointer, or a larger end: all of the binding counts as written, for lease, marks, emit
/// and pass ranges. What cannot be read there keeps its first value (Unread): told as before, the caller closes the tail.
template <class P>
typename BufferCache<P>::PointerLook BufferCache<P>::LookAgain(size_t stage, u32 index, const Binding& binding) {
    coh_end_moved = false;
    const ComputeWriteBound& bound = graphics_write_bounds[stage][index];
    u32& written = graphics_written_sizes[stage][index];
    if (bound.pointer == 0 || written >= binding.size) return PointerLook::Same; // (nothing rests on it)
    PointerLook look = PointerLook::Same;
#ifdef NX2_COH_DIAG
    coh_lacks = 0;
#endif
    const auto word = [&](u32 cbuf, u32 offset) -> std::optional<u32> {
        if (const auto now = BoundWord(stage, cbuf, offset)) return now;
        look = PointerLook::Unread;
#ifdef NX2_COH_DIAG
        const Binding& uniform = channel_state->uniform_buffers[stage][cbuf];
        const bool image = CohBook::Feed::LackedBy(CohBook::Feed::What::Image, uniform.device_addr + offset, uniform.device_addr + offset + 4);
        Nx2Perf::Add(image ? Nx2Perf::Counter::LeaseUnreadImage : Nx2Perf::Counter::LeaseUnreadUniform);
        // (a write of the chip under way over the slot: that is when it is bound from its window)
        if constexpr (!IS_OPENGL) coh_lacks |= image ? 1U : runtime.Direct().WritePending(uniform.device_addr, uniform.size) ? 2U : 4U;
#endif
        return CurrentUniformWord(static_cast<u32>(stage), cbuf, offset);
    };
    bool moved = word(bound.cbuf_index, bound.cbuf_offset).value_or(static_cast<u32>(bound.pointer)) != static_cast<u32>(bound.pointer);
    if (!moved && bound.program != nullptr && ((coh_stores_only[stage].known >> index) & 1) == 0 && Shader::BoundReadsMemory(*bound.program) && draw_write_ids) {
        const std::optional<u64> end = DrawEnd(bound, binding, word, [&](DrawWriteIds& ids) -> std::optional<u32> {
            if (const auto now = BoundHighestVertex()) {
#ifdef NX2_COH_DIAG
                coh_end_by_index = true;
#endif
                return now;
            }
            look = PointerLook::Unread;
#ifdef NX2_COH_DIAG
            coh_lacks |= 8;
            Nx2Perf::Add(Nx2Perf::Counter::LeaseUnreadIndex);
#endif
            return ids.highest_vertex.value_or(std::nullopt);
        });
        moved = !end || *end > written;
    }
    if (moved) {
        look = PointerLook::Other;
        written = binding.size;
        coh_end_moved = true;
        coh_declared[stage][index].why = CohBook::Feed::PointerChanged;
    }
#ifdef NX2_COH_DIAG
    Nx2Perf::Add(static_cast<Nx2Perf::Counter>(static_cast<u32>(Nx2Perf::Counter::LeaseLookSame) + static_cast<u32>(look)));
#endif
    return look;
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffers(size_t stage) {
    if constexpr (!IS_OPENGL) uniform_entries = runtime.NumDescriptors();
    u32 dirty = ~0U;
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        dirty = std::exchange(channel_state->dirty_uniform_buffers[stage], 0);
    }
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        const bool needs_bind = ((dirty >> index) & 1) != 0;
        BindHostGraphicsUniformBuffer(stage, index, binding_index, needs_bind);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            ++binding_index;
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::UboGfx};
    ++channel_state->uniform_cache_shots[0];
    const Binding& binding = channel_state->uniform_buffers[stage][index];
    // Banks 24-31 (the root tables) are read from bank 17, which such games do not bind.
    using RootTables = Tegra::Engines::Maxwell3D::RootTables;
    if (index == RootTables::Bank &&
        !maxwell3d->state.shader_stages[stage].const_buffers[index].enabled &&
        maxwell3d->root_tables.loaded &&
        (*channel_state->uniform_buffer_sizes)[stage][index] != 0) {
        return BindRootTableUniform(stage, binding_index);
    }
    const DAddr device_addr = binding.device_addr;
    const u32 size = (std::min)(binding.size, (*channel_state->uniform_buffer_sizes)[stage][index]);
    if constexpr (!IS_OPENGL) {
        // EDEN_NX2_UBO_TAGS: the slot's ring slice again, when the front tagged no change of its
        // bytes since they were last compared or copied here. That was on the stream path below
        // with the range not GPU-modified, and it still is not (a GPU write over it is a packet
        // the front tags the slot for): the bytes are the ones any path below would bind. The
        // buffer's LRU touch is left to the slot's first use of a command list or command
        // buffer, which never takes this path.
        if (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off &&
            !Core::g_nx2_trace_draw.load(std::memory_order_relaxed) &&
            runtime.BindCleanUniform(device_memory, stage, index, device_addr, size)) {
            channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
            channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
            return;
        }
        // Over a pending direct write: its window slice, else the copies below wait for it.
        const bool window = Nx2Perf::AbOn(Nx2Perf::ubo_direct);
        if ((window || Nx2Perf::enabled) && DeferPointers() &&
            Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) &&
            runtime.Direct().WritePending(device_addr, size)) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::UboPendingGraphics);
            if (window && BindWindowUniform(device_addr, size)) {
                channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
                channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
                return;
            }
        }
    }
    Buffer& buffer = slot_buffers[binding.buffer_id];
    TouchBuffer(buffer, binding.buffer_id);
    const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
    const u32 offset = has_host_buffer ? buffer.Offset(device_addr) : 0;
    const bool needs_alignment_stream = [&]() {
        if constexpr (IS_OPENGL) {
            return false;
        } else {
            if (!has_host_buffer) {
                return false;
            }
            const u32 alignment = runtime.GetUniformBufferAlignment();
            return alignment > 1 && (offset % alignment) != 0;
        }
    }();
    const bool use_fast_buffer = needs_alignment_stream
        || (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size
            && !MemoryLacks(device_addr, size));
    if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        LOG_INFO(HW_GPU, "DT p={} UBO stage={} idx={} daddr={:#x} size={:#x} off={:#x} align_stream={} fast={} gpu_mod={}",
                 Core::g_nx2_present_count.load(), stage, index, device_addr, size, offset,
                 needs_alignment_stream, use_fast_buffer,
                 has_host_buffer && MemoryLacks(device_addr, size));
        if (Nx2Watch::Enabled()) Nx2Watch::Add(device_addr, size, device_addr);
    }
    if (use_fast_buffer) {
        if (needs_alignment_stream && GpuCensus::gap_probe_on) [[unlikely]] {
            // The stream copies guest memory without the GPU-modified check (the dlpages
            // tripwire, gc_dlp_unsafe_read_gap_pages_ubo).
            GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Ubo, device_addr, size,
                                      __builtin_return_address(0));
        }
        if constexpr (IS_OPENGL) {
            if (runtime.HasFastBufferSubData()) {
                // Fast path for Nvidia
                const bool should_fast_bind =
                    !HasFastUniformBufferBound(stage, binding_index) ||
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
                if (should_fast_bind) {
                    // We only have to bind when the currently bound buffer is not the fast version
                    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
                    runtime.BindFastUniformBuffer(stage, binding_index, size);
                }
                const auto span = ImmediateBufferWithData(device_addr, size);
                runtime.PushFastUniformBuffer(stage, binding_index, span);
                return;
            }
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        // Stream buffer path to avoid stalling on non-Nvidia drivers or Vulkan
        if constexpr (!IS_OPENGL) {
            // A misaligned slot is streamed whatever the cache holds: over GPU-modified memory
            // the bytes read are not the slot's for good (the download lands later). Only
            // looked up with EDEN_NX2_UBO_TAGS (without it the answer is not used).
            const bool may_untag =
                !needs_alignment_stream || (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off &&
                                            !MemoryLacks(device_addr, size));
            if (runtime.BindSmallUniformReusing(device_memory, stage, index, device_addr, size,
                                                may_untag)) {
                return;
            }
        }
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return;
    }
    bool synced = false;
    if constexpr (!IS_OPENGL) {
        if (const auto shadow =
                TryShadowBinding(binding.buffer_id, device_addr, size, false, false, synced)) {
            channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
            channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
            runtime.BindShadowBuffer(*shadow, size);
            return;
        }
    }
    // Classic cached path
    const ReadOnlySync read_only_sync{sync_read_only, true};
    if (synced || SynchronizeBuffer(buffer, device_addr, size)) {
        ++channel_state->uniform_cache_hits[0];
    }
    // Skip binding if it's not needed and if the bound buffer is not the fast version
    // This exists to avoid instances where the fast buffer is bound and a GPU write happens
    needs_bind |= HasFastUniformBufferBound(stage, binding_index);
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        needs_bind |= channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
    }
    if (!needs_bind) {
        return;
    }
    if constexpr (IS_OPENGL) {
        // Mark the index as dirty if offset doesn't match
        const bool is_copy_bind = offset != 0 && !runtime.SupportsNonZeroUniformOffset();
        channel_state->dirty_uniform_buffers[stage] |= (is_copy_bind ? 1U : 0U) << index;
    }
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    }
    UseBound(buffer, binding.buffer_id, device_addr, offset, size);
    if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
        runtime.BindUniformBuffer(stage, binding_index, buffer, offset, size);
    } else {
        runtime.BindUniformBuffer(buffer, offset, size);
    }
    channel_state->fast_bound_uniform_buffers[stage] &= ~(1u << binding_index);
}

template <class P>
void BufferCache<P>::BindRootTableUniform(size_t stage, u32 binding_index) {
    using RootTables = Tegra::Engines::Maxwell3D::RootTables;
    const auto& tables = maxwell3d->root_tables;
    // The size the shaders read; past the tables it reads zeros.
    const u32 size = (*channel_state->uniform_buffer_sizes)[stage][RootTables::Bank];
    const std::span<const u8> bytes{reinterpret_cast<const u8*>(tables.words.data()),
                                    sizeof(tables.words)};
    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    if constexpr (IS_OPENGL) {
        const u32 copied = (std::min)(size, static_cast<u32>(bytes.size()));
        runtime.BindFastUniformBuffer(stage, binding_index, copied);
        runtime.PushFastUniformBuffer(stage, binding_index, bytes.first(copied));
    } else {
        runtime.BindRootTableUniform(stage, bytes, size, tables.version);
    }
}

template <class P>
bool BufferCache<P>::StorageContinuous(const Binding& binding, const SsboDecodeMemo* memo) const {
#ifdef NX2_COH_DIAG
    const u64 before = gpu_memory->MappingGeneration();
#endif
    const bool hit = memo && memo->native && binding.gpu_addr == memo->binding.gpu_addr &&
                     binding.size <= memo->binding.size &&
                     gpu_memory->CoversContinuousRange(memo->gpu_id, memo->gpu_generation,
                                                       memo->pointer, memo->logical_size,
                                                       binding.gpu_addr, binding.size);
#ifdef NX2_COH_DIAG
    kept_range.Asked(hit);
    const bool walked = gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) >= binding.size;
    if (hit && before == gpu_memory->MappingGeneration()) {
        kept_range.Looked(walked);
        if (!walked) NoteSsboBindMemoMismatch("range WRONG", ~0U, ~0U, memo->binding, binding, true, false);
    }
    return walked;
#else
    return hit || gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) >= binding.size;
#endif
}

template <class P>
void BufferCache<P>::ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                              std::vector<MultiRangeSegment>& pool,
                                              const SsboDecodeMemo* memo) {
    binding.segment_first = 0;
    binding.segment_count = 0;
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.gpu_addr == 0 || binding.size == 0) {
            return;
        }
        if (WithinGpuBlock(binding.gpu_addr, binding.size)) {
            return; // One page: never more than one segment
        }
        if (is_written && !runtime.PrefersSparseSources()) {
            return;
        }
        // Mapped onto one run of device addresses: the segment walk (GetSubmappedRange, the same
        // page walk) finds one segment, and one is no multi-range. MaxContinuousRange keeps its
        // walks' answers and runs per page table generation; the lookup walked each new size.
        if (StorageContinuous(binding, memo)) {
            Nx2Perf::Add(Nx2Perf::Counter::RangeFastpath);
            virtual_ranges.ApplyPendingUnmaps();
            return;
        }
        const VirtualSegments* found =
            virtual_ranges.Query(*gpu_memory, binding.gpu_addr, binding.size);
        if (!found || found->size() < 2) {
            return;
        }
        const VirtualSegments segments = *found;
        const u32 first = static_cast<u32>(pool.size());
        const bool prefer_sparse = runtime.PrefersSparseSources();
        for (const VirtualSegment& segment : segments) {
            const BufferId buffer_id =
                FindBuffer(segment.device_addr, segment.size, prefer_sparse);
            if (!buffer_id) {
                pool.resize(first);
                return;
            }
            pool.push_back(MultiRangeSegment{
                .buffer_id = buffer_id,
                .device_addr = segment.device_addr,
                .size = segment.size,
            });
        }
        binding.segment_first = first;
        binding.segment_count = static_cast<u32>(segments.size());
    }
}

template <class P>
bool BufferCache<P>::BindMultiRangeStorage(const Binding& binding, bool is_written,
                                           std::span<const MultiRangeSegment> pool) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.segment_count < 2) {
            return false;
        }
        if (binding.segment_first + binding.segment_count > pool.size()) {
            return false;
        }
        const u64 key = (static_cast<u64>(gpu_memory->GetID()) << 48) ^ binding.gpu_addr;
        runtime.ResetMultiRange();
        for (u32 index = 0; index < binding.segment_count; ++index) {
            const MultiRangeSegment& segment = pool[binding.segment_first + index];
            Buffer& buffer = slot_buffers[segment.buffer_id];
            TouchBuffer(buffer, segment.buffer_id);
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            SynchronizeBuffer(buffer, segment.device_addr, segment.size);
            const u32 offset = buffer.Offset(segment.device_addr);
            UseBound(buffer, segment.buffer_id, segment.device_addr, offset, segment.size);
            if (is_written) {
                coh_bind_source = binding.size_source; // Coh: the binding's reach class
                coh_bind_op = true; // Coh: a bind of the operation being set up
                coh_bind_stage = 0xfe; // (its site is not known here)
                MarkWrittenBuffer(segment.buffer_id, segment.device_addr, segment.size);
            }
            runtime.PushMultiRangeSource(buffer, offset, segment.size);
        }
        runtime.InvalidateMultiRange(key);
        const bool bound = runtime.BindMultiRangeStorageBuffer(key, is_written);
        if (bound && is_written) {
            // Counted once bound: a refused written one is counted by its single-range path.
            for (u32 index = 0; index < binding.segment_count; ++index) {
                NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteMultiRange,
                                   pool[binding.segment_first + index].size);
            }
        }
        return bound;
    } else {
        return false;
    }
}

template <class P>
void BufferCache<P>::BindHostGraphicsStorageBuffers(size_t stage) {
    nx2_mark_stage = static_cast<u32>(stage);
    SCOPE_EXIT {
        nx2_mark_stage = ~0U;
    };
    u32 binding_index = 0;
    auto& host_bases = storage_host_bases[stage];
    host_bases.fill(0);
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        const Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
#ifdef NX2_COH_DIAG
        if (read_bound_sites[stage][index].whole > binding.size && TableReadSize(static_cast<u32>(stage), index, binding) > binding.size) Nx2Perf::Add(Nx2Perf::Counter::ReadEndLate);
#endif
        // Every bound range starts at the binding's (aligned) address.
        host_bases[index] = static_cast<u32>(binding.gpu_addr);
        Nx2Perf::UploadSiteScope upload_site{is_written ? Nx2Perf::UploadSite::SsboRw
                                                        : Nx2Perf::UploadSite::SsboRo};
        CountStorageRoute(binding, is_written); // copycensus
        if constexpr (!IS_OPENGL) {
            // EDEN_NX2_DEP_CENSUS: a guessed (native) size's provable reach, as compute's
            if (runtime.DepCensusCapture() && binding.native) [[unlikely]] {
                runtime.SetDispatchReach(binding.deferred
                                             ? std::nullopt
                                             : ProvableWriterReach(binding,
                                                                   static_cast<u32>(stage), index,
                                                                   is_written));
            }
        }
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (binding.direct) {
                // Consumes the admission routing made (TryDirectStorage).
                if (!BindDirectStorage(binding, is_written, static_cast<u32>(stage), index,
                                       direct_admissions[stage][index],
                                       deferred_pointers[stage][index])) {
                    runtime.BindStorageBuffer(slot_buffers[NULL_BUFFER_ID], 0, 0, false);
#ifdef NX2_COH_DIAG
                    Nx2Perf::Add(Nx2Perf::Counter::StorageBoundNull);
#endif
                }
                return;
            }
        }
        if (BindMultiRangeStorage(binding, is_written, graphics_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     is_written, false, synced)) {
                runtime.BindShadowBuffer(*shadow, size);
                return;
            }
        }
        // The bytes the draw's shader can write (GraphicsWrittenSize).
        if constexpr (!IS_OPENGL) {
            coh_end_moved = false;
            if (is_written) (void)LookAgain(stage, index, binding);
        }
        const u32 written = is_written ? (std::min)(graphics_written_sizes[stage][index], size) : 0;
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            SynchronizeBuffer(buffer, binding.device_addr, size);
        }
        const u32 offset = buffer.Offset(binding.device_addr);
        UseBound(buffer, binding.buffer_id, binding.device_addr, offset, size);

        if (is_written && written != 0) { // 0: the draw runs no invocation
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteStorage, written);
            coh_bind_source = binding.size_source; // Coh: the reach class
            coh_bind_bounded = !coh_end_moved && DrawBoundedForImages(binding, written);
            coh_bind_op = true; // Coh: a bind of the operation being set up
            coh_bind_stage = static_cast<u8>(stage);
            coh_bind_index = static_cast<u8>(index);
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, written);
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindStorageBuffer(stage, binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsTextureBuffers(size_t stage) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::TexBuf};
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->texture_buffers[stage][index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        const bool is_written = ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0;
        const ReadOnlySync read_only_sync{sync_read_only, !is_written};
        SynchronizeBuffer(buffer, binding.device_addr, size);

        if (is_written && size != 0) {
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTexel, size);
            coh_bind_op = true; // Coh: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        UseBound(buffer, binding.buffer_id, binding.device_addr, offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_texture_buffers[stage] >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    // No host stream output means no write, even if a slot still holds an old binding.
    if constexpr (!IS_OPENGL) {
        if (!runtime.SupportsTransformFeedback()) {
            return;
        }
    }
    HostBindings<typename P::Buffer> host_bindings;
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        const Binding& binding = channel_state->transform_feedback_buffers[index];
        const auto& control = maxwell3d->regs.transform_feedback.controls[index];
        const bool has_layout = control.varying_count != 0 || control.stride != 0;

        Buffer* host_buffer = &slot_buffers[NULL_BUFFER_ID];
        u32 offset = 0;
        u32 size = 0;

        if (has_layout && binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            size = binding.size;
            SynchronizeBuffer(buffer, binding.device_addr, size);
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTfb, size);
            coh_bind_op = true; // Coh: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
            offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, size, false);
            host_buffer = &buffer;
        }

        host_bindings.buffers.push_back(host_buffer);
        host_bindings.offsets.push_back(offset);
        host_bindings.sizes.push_back(size);
    }
    runtime.BindTransformFeedbackBuffers(host_bindings);
}

template <class P>
void BufferCache<P>::BindHostComputeUniformBuffers(u32 pointer_bank) {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::UboCompute};
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        // Mark all uniform buffers as dirty
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->fast_bound_uniform_buffers.fill(0);
    }
    u32 binding_index = 0;
    compute_uniform_views.fill({});
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        const Binding& binding = channel_state->compute_uniform_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size =
            (std::min)(binding.size, (*channel_state->compute_uniform_buffer_sizes)[index]);
        ComputeUniformView& view = compute_uniform_views[index];
        view = {.bytes = nullptr, .cached = false, .device_addr = binding.device_addr,
                .size = size, .buffer_id = binding.buffer_id};
        if constexpr (!IS_OPENGL && !NEEDS_BIND_UNIFORM_INDEX) {
            if (BindSnapshotUniform(binding.device_addr, size, binding_index, view.bytes))
                [[unlikely]] {
                return;
            }
        }
        const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
        const u32 offset = has_host_buffer ? buffer.Offset(binding.device_addr) : 0;
        const bool needs_alignment_stream = [&]() {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                if (!has_host_buffer) {
                    return false;
                }
                const u32 alignment = runtime.GetUniformBufferAlignment();
                return alignment > 1 && (offset % alignment) != 0;
            }
        }();
        // Small buffers the GPU has not written are streamed, as graphics ones are: synchronizing
        // them made every dispatch re-protect pages an inline upload had just unprotected (two
        // VirtualProtect calls per dispatch, ~4,000 dispatches a second in title 1).
        const bool use_fast_buffer =
            needs_alignment_stream ||
            (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size &&
             !MemoryLacks(binding.device_addr, size));
        if constexpr (!IS_OPENGL) {
            if (use_fast_buffer) {
                if (needs_alignment_stream && GpuCensus::gap_probe_on) [[unlikely]] {
                    // As graphics: no GPU-modified check (gc_dlp_unsafe_read_gap_pages_ubo).
                    GpuCensus::NoteUnsafeRead(GpuCensus::GapRead::Ubo, binding.device_addr, size,
                                              __builtin_return_address(0));
                }
                const std::span<u8> span =
                    runtime.BindMappedUniformBuffer(0, binding_index, size);
                device_memory.ReadBlockUnsafe(binding.device_addr, span.data(), size);
                Nx2Perf::Add(Nx2Perf::Counter::CcUboCsStreamBytes, size); // copycensus
                view.bytes = span.data();
                return;
            }
        }

        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_UNIFORM_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     false, true, synced)) {
                runtime.BindShadowBuffer(*shadow, size);
                if constexpr (requires { shadow->mapped_span; }) {
                    view.bytes = shadow->mapped_span.size() >= size ? shadow->mapped_span.data()
                                                                    : nullptr;
                    view.size = view.bytes != nullptr ? size : 0;
                }
                return;
            }
        }
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, true};
            SynchronizeBuffer(buffer, binding.device_addr, size);
        }
        bool keeps_words = compute_write_bound_any;
        // The admission looks at the size words of NVN slots, which lie in c0, a second time (ComputeWordReach). An indirect dispatch of the game gets
        // here because the chip wrote its grid beside them; without the bytes a known word would count as changed, and its window go to a copy.
        keeps_words |= index == 0 && coh_reach.nvn_slots;
        keeps_words |= compute_image_proof;
        keeps_words |= index == pointer_bank;
        if (keeps_words && has_host_buffer) {
            // What the cached buffer holds now, except GPU-written bytes (ComputeUniformWord).
            std::vector<u8>& copy = compute_uniform_copies[index];
            copy.resize(size);
            // The chip reads the copy, we read memory: a word the game has changed and changed back in between would prove what the chip does not
            // see. So under each page's stripe, and only what both have in that hold (3.7q).
            Common::Nx2Direct::BeforeGuestRead(binding.device_addr, size);
            CohBook::Feed::ReadAgreed(reinterpret_cast<u64>(buffer.Handle()), binding.device_addr, copy, compute_uniform_agreed[index]);
            view.bytes = copy.data();
            view.cached = true;
#ifdef NX2_COH_DIAG
            PlantLateWord(index, copy);
#endif
        }

        UseBound(buffer, binding.buffer_id, binding.device_addr, offset, size);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            runtime.BindComputeUniformBuffer(binding_index, buffer, offset, size);
            ++binding_index;
        } else {
            runtime.BindUniformBuffer(buffer, offset, size);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeStorageBuffers() {
    nx2_mark_stage = 5;
    SCOPE_EXIT {
        nx2_mark_stage = ~0U;
    };
    u32 binding_index = 0;
    compute_written_binding_sizes.fill(0);
    compute_storage_host_bases.fill(0);
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        Binding binding = channel_state->compute_storage_buffers[index];
        if (binding.direct && coh_reach.pointers[index].window) {
            binding.size = coh_reach.pointers[index].window; // the admitted descriptor and lease
        }
#ifdef NX2_COH_DIAG
        if (read_bound_sites[StorageBindingSite::Compute][index].whole > binding.size && TableReadSize(StorageBindingSite::Compute, index, binding) > binding.size) Nx2Perf::Add(Nx2Perf::Counter::ReadEndLate);
#endif
        compute_storage_host_bases[index] = static_cast<u32>(binding.gpu_addr);
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        compute_written_binding_sizes[index] = is_written ? binding.size : 0;
        if constexpr (!IS_OPENGL) {
            if ((GpuCensus::On() || runtime.DepCensusCapture()) && binding.native) [[unlikely]] {
                runtime.SetDispatchReach(compute_census_reach[index]);
            }
        }
        Nx2Perf::UploadSiteScope upload_site{is_written ? Nx2Perf::UploadSite::SsboRw
                                                        : Nx2Perf::UploadSite::SsboRo};
        CountStorageRoute(binding, is_written); // copycensus
        // Multi-range bindings mark every segment whole.
        compute_marked_sizes[index] = binding.size;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (binding.direct) {
                // Consumes the admission AdmitComputeStorage made (its extent, not a second
                // evaluation here).
                DirectAdmission& admission =
                    direct_admissions[StorageBindingSite::Compute][index];
                const bool bound = BindDirectStorage(binding, is_written,
                                                     StorageBindingSite::Compute, index, admission,
                                                     compute_deferred_pointers[index]);
                // The admission's extent (one taken again at the bind, if it was stale).
                compute_marked_sizes[index] = bound ? admission.written : 0;
                if (!bound) {
                    runtime.BindStorageBuffer(slot_buffers[NULL_BUFFER_ID], 0, 0, false);
#ifdef NX2_COH_DIAG
                    Nx2Perf::Add(Nx2Perf::Counter::StorageBoundNull);
#endif
                }
                return;
            }
        }
        if (BindMultiRangeStorage(binding, is_written, compute_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        bool synced = false;
        if constexpr (!IS_OPENGL && !NEEDS_BIND_STORAGE_INDEX) {
            if (const auto shadow = TryShadowBinding(binding.buffer_id, binding.device_addr, size,
                                                     is_written, true, synced)) {
                runtime.BindShadowBuffer(*shadow, size);
                return;
            }
        }
        if (!synced) {
            const ReadOnlySync read_only_sync{sync_read_only, !is_written};
            // Never loaded: memory's bytes are wanted only where it writes. The rest of a guessed size, up to 64 MiB, is nobody's question.
            const bool never_loaded = ((coh_never_loaded >> index) & 1) != 0;
            const auto reach = never_loaded && is_written ? ComputeReach(index) : CohBook::Feed::DispatchWrites{};
            if (never_loaded && !is_written) {
                // (its only load died, and it has no store: nothing of it is wanted)
            } else if (!reach.known) {
                SynchronizeBuffer(buffer, binding.device_addr, size);
            } else if (reach.lo < reach.hi) {
                SynchronizeBuffer(buffer, reach.lo, static_cast<u32>(reach.hi - reach.lo));
            }
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        UseBound(buffer, binding.buffer_id, binding.device_addr, offset, size, ((coh_never_loaded >> index) & 1) == 0);

        if (is_written) {
            bool shader_bound = false;
            const u32 written = ComputeWrittenSize(index, binding, false, &shader_bound);
            compute_marked_sizes[index] = written;
            if (written != 0) { // 0: the dispatch launches no workgroup
                NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteStorage, written);
                if (GpuCensus::On()) [[unlikely]] {
                    GpuCensus::NoteWriterMark(
                        Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                        shader_bound ? static_cast<u8>(SizeSource::Shader) : binding.size_source,
                        written, binding.size);
                }
                coh_bind_source = binding.size_source; // Coh: the reach class
                coh_bind_bounded = shader_bound | coh_bound_proven;
                coh_bind_op = true; // Coh: a bind of the operation being set up
                coh_bind_stage = 5;
                coh_bind_index = static_cast<u8>(index);
                MarkWrittenBuffer(binding.buffer_id, binding.device_addr, written, true);
            }
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindComputeStorageBuffer(binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeTextureBuffers() {
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::TexBuf};
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->compute_texture_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        const bool is_written =
            ((channel_state->written_compute_texture_buffers >> index) & 1) != 0;
        const ReadOnlySync read_only_sync{sync_read_only, !is_written};
        SynchronizeBuffer(buffer, binding.device_addr, size);

        if (is_written && size != 0) {
            NoteLegacyGpuWrite(Nx2Perf::Counter::LegacyGpuWriteTexel, size);
            coh_bind_op = true; // Coh: a bind of the operation being set up
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        UseBound(buffer, binding.buffer_id, binding.device_addr, offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_compute_texture_buffers >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateGraphicsBuffers(bool is_indexed) {
    ++update_pass; // ReachUniformWord's clean uniform buffers
    graphics_segments.clear();
    BufferOperations([&]() {
        if (is_indexed) {
            UpdateIndexBuffer();
        }
        UpdateVertexBuffers();
        UpdateTransformFeedbackBuffers();
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            UpdateUniformBuffers(stage);
            UpdateStorageBuffers(stage);
            UpdateTextureBuffers(stage);
        }
        ReconcileDirectAliases(true);
        if (current_draw_indirect) {
            UpdateDrawIndirect();
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateComputeBuffers() {
    ++update_pass; // ReachUniformWord's clean uniform buffers
    compute_segments.clear();
    BufferOperations([&]() {
        UpdateComputeUniformBuffers();
        UpdateComputeStorageBuffers();
        UpdateComputeTextureBuffers();
        ReconcileDirectAliases(false);
    });
}

template <class P>
void BufferCache<P>::UpdateIndexBuffer() {
    // We have to check for the dirty flags and index count
    // The index count is currently changed without updating the dirty flags
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const auto& index_buffer_ref = draw_state.index_buffer;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::IndexBuffer]) {
        return;
    }
    flags[Dirty::IndexBuffer] = false;
    if (!draw_state.inline_index_draw_indexes.empty()) [[unlikely]] {
        auto inline_index_size = static_cast<u32>(draw_state.inline_index_draw_indexes.size());
        u32 buffer_size = Common::AlignUp(inline_index_size, CACHING_PAGESIZE);
        if (inline_buffer_id == NULL_BUFFER_ID) [[unlikely]] {
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        if (slot_buffers[inline_buffer_id].SizeBytes() < buffer_size) [[unlikely]] {
            // Unregistered (LRU entry, byte accounting) like any deleted buffer: an erased slot
            // left its LRU entry behind, and the collector then evicted whichever buffer reused
            // the slot. Recorded draws may still read it (the delayed destruction ring).
            DeleteBuffer(inline_buffer_id, true);
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        channel_state->index_buffer = Binding{
            .device_addr = 0,
            .size = inline_index_size,
            .buffer_id = inline_buffer_id,
        };
        return;
    }

    const GPUVAddr gpu_addr_begin = index_buffer_ref.StartAddress();
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 size = maxwell3d->IndexBindingSize(index_buffer_ref);
    if (size == 0 || !device_addr) {
        channel_state->index_buffer = NULL_BINDING;
        return;
    }
    channel_state->index_buffer = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = FindBuffer(*device_addr, size, false),
    };
    RejectPastPageTable(channel_state->index_buffer, "index", 0, 0);
}

template <class P>
void BufferCache<P>::UpdateVertexBuffers() {
    auto& flags = maxwell3d->dirty.flags;
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffers]) {
        return;
    }
    flags[Dirty::VertexBuffers] = false;

    static_assert(Dirty::VertexBuffer31 < 64 && NUM_VERTEX_BUFFERS == 32);
    constexpr Tegra::Engines::Maxwell3D::DirtyState::Flags slots{u64{~0U} << Dirty::VertexBuffer0};
    const u32 changed = static_cast<u32>((flags & slots).to_ullong() >> Dirty::VertexBuffer0);
    ForEachEnabledBit(changed, [&](u32 index) { UpdateVertexBuffer(index); });
}

template <class P>
void BufferCache<P>::UpdateVertexBuffer(u32 index) {
    const auto& array = maxwell3d->regs.vertex_streams[index];
    if (array.enable == 0) {
        channel_state->vertex_buffers[index] = NULL_BINDING;
        UpdateVertexBufferSlot(index, NULL_BINDING);
        // The sparse bind walk never visits disabled slots. Enabling writes the stream word
        // and dirties the slot again; an enabled but unmapped stream still needs retries.
#ifdef __ANDROID__
        if (!Settings::values.use_optimized_vertex_buffers.GetValue()) {
            return; // The dense walk must still bind the null buffer.
        }
#endif
        maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index] = false;
        return;
    }
    const auto& limit = maxwell3d->regs.vertex_stream_limits[index];
    const GPUVAddr gpu_addr_begin = array.Address();
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const u64 native_size = native ? maxwell3d->regs.NativeVertexStreamSize(index) : 0;
    if (native && native_size > (std::numeric_limits<u32>::max)()) {
        throw std::runtime_error("Native vertex stream exceeds supported 32-bit buffer size");
    }
    const GPUVAddr gpu_addr_end = native ? gpu_addr_begin + native_size : limit.Address() + 1;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    u32 size = address_size; // TODO: Analyze stride and number of vertices
    if (size == 0 || !device_addr) {
        channel_state->vertex_buffers[index] = NULL_BINDING;
        UpdateVertexBufferSlot(index, NULL_BINDING);
        return;
    }
    if (!gpu_memory->IsWithinGPUAddressRange(gpu_addr_end) || size >= 64_MiB) {
        size = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr_begin, size));
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    RejectPastPageTable(binding, "vertex", 0, index);
    channel_state->vertex_buffers[index] = binding;
    UpdateVertexBufferSlot(index, binding);
}

template <class P>
void BufferCache<P>::UpdateDrawIndirect() {
    const auto update = [this](GPUVAddr gpu_addr, size_t size, Binding& binding) {
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr) {
            binding = NULL_BINDING;
            return;
        }
        binding = Binding{
            .device_addr = *device_addr,
            .size = static_cast<u32>(size),
            .buffer_id = FindBuffer(*device_addr, static_cast<u32>(size), false),
        };
        RejectPastPageTable(binding, "indirect", 0, 0);
    };
    if (current_draw_indirect->include_count) {
        update(current_draw_indirect->count_start_address, sizeof(u32),
               channel_state->count_buffer_binding);
    }
    update(current_draw_indirect->indirect_start_address, current_draw_indirect->buffer_size,
           channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::UpdateUniformBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        Binding& binding = channel_state->uniform_buffers[stage][index];
        if (binding.buffer_id) {
            // Already updated
            return;
        }
        // Mark as dirty
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers[stage] |= 1U << index;
        }
        // Resolve buffer
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "uniform", stage, index);
    });
}

template <class P>
void BufferCache<P>::UpdateStorageBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        // Resolve buffer
        Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        if (is_written) {
            graphics_written_sizes[stage][index] =
                GraphicsWrittenSize(static_cast<u32>(stage), index, binding);
        }
        CutTableRead(static_cast<u32>(stage), index, binding);
        const bool direct =
            TryDirectStorage(binding, is_written, static_cast<u32>(stage), index);
        if (direct) {
            return;
        }
        if (binding.deferred) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
            GPUVAddr pointer = 0;
            RemakeDeferred(binding, deferred_pointers[stage][index], &pointer);
            read_bound_sites[stage][index].Remade(pointer, binding.size);
        }
        DemoteForLegacyWrite(binding, is_written, static_cast<u32>(stage), index);
        const BufferId buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        binding.buffer_id = buffer_id;
        RejectPastPageTable(binding, "storage", stage, index, is_written);
        ResolveMultiRangeStorage(binding, is_written, graphics_segments,
                                 &ssbo_decode_memos[stage][index]);
    });
}

template <class P>
void BufferCache<P>::UpdateTextureBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        Binding& binding = channel_state->texture_buffers[stage][index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "texture", stage, index);
    });
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    if constexpr (!IS_OPENGL) {
        if (!runtime.SupportsTransformFeedback()) {
            return;
        }
    }
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        UpdateTransformFeedbackBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffer(u32 index) {
    const auto& binding = maxwell3d->regs.transform_feedback.buffers[index];
    const GPUVAddr gpu_addr = binding.Address() + binding.start_offset;
    const u32 size = binding.size;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (binding.enable == 0 || size == 0 || !device_addr) {
        channel_state->transform_feedback_buffers[index] = NULL_BINDING;
        return;
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    channel_state->transform_feedback_buffers[index] = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    RejectPastPageTable(channel_state->transform_feedback_buffers[index], "transform feedback", 0,
                        index);
}

template <class P>
void BufferCache<P>::UpdateComputeUniformBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        Binding& binding = channel_state->compute_uniform_buffers[index];
        binding = NULL_BINDING;
        const auto& launch_desc = kepler_compute->launch_description;
        if (((launch_desc.const_buffer_enable_mask >> index) & 1) != 0) {
            const auto& cbuf = launch_desc.const_buffer_config[index];
            const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(cbuf.Address());
            if (device_addr) {
                binding.device_addr = *device_addr;
                binding.size = cbuf.size;
            }
            if (!device_addr || cbuf.size == 0) [[unlikely]] {
                Nx2Diag::Note(Nx2Diag::Counter::NullUboCompute, [&] {
                    return fmt::format("compute shader {:016x} cbuf {}: address {:#x} size {:#x}{}",
                                       Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                                       index, cbuf.Address(), cbuf.size,
                                       device_addr ? "" : " (unmapped)");
                });
            }
        } else [[unlikely]] {
            Nx2Diag::Note(Nx2Diag::Counter::UboNotEnabled, [&] {
                return fmt::format("compute shader {:016x} cbuf {}: not enabled in the QMD",
                                   Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                                   index);
            });
        }
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute uniform", 5, index);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeStorageBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        // Resolve buffer
        Binding& binding = channel_state->compute_storage_buffers[index];
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        CutTableRead(StorageBindingSite::Compute, index, binding);
        const bool dep_census = [&] {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                return runtime.DepCensusCapture(); // EDEN_NX2_DEP_CENSUS
            }
        }();
        if ((GpuCensus::On() || dep_census) && binding.native) [[unlikely]] {
            // A deferred pointer is made again below: its reach is not known here.
            compute_census_reach[index] =
                binding.deferred ? std::nullopt
                                 : ProvableWriterReach(binding, StorageBindingSite::Compute, index,
                                                       is_written);
        }
        // The book takes and accepts a guessed NVN binding up to its declared end.
        // Try that window, but keep the raw binding for proof checks and all fallbacks.
        const u32 raw = binding.size;
        auto& window = coh_reach.pointers[index].window;
        window = 0;
        if (binding.native && !binding.deferred && !binding.written_size &&
            binding.size_source >= static_cast<u8>(SizeSource::Guess8M) &&
            ((compute_reroute_slots >> index) & 1) == 0) {
            if (const u64 end = ComputeWordReach(index, true); end && end < raw) {
                // The program's proven write bound can lie behind the word's end: an interval that knows no conditions. The chip may write there as far as
                // anybody can prove, so the window contains it, and all of it is asked for (memory has every byte, one lease). A bound that is not
                // shorter than the raw binding gives no end: no window, before one is tried (its refusal later prepares the dispatch twice).
                bool known = true;
                u64 extent = end;
                if (const u32 bound = is_written && compute_write_bounds[index].program ? ComputeWrittenSize(index, binding, true, nullptr, &known) : 0;
                    bound && known && coh_bound_proven) extent = (std::max<u64>)(end, bound);
                if (extent >= raw) {
                    compute_reroute_slots |= u64{1} << index;
                    coh_declared[StorageBindingSite::Compute][index].beside = CohBook::Feed::Beside::Mapping;
#ifdef NX2_COH_DIAG
                    Nx2Perf::Add(Nx2Perf::Counter::ComputeEarlyNo);
#endif
                } else {
                    binding.size = window = static_cast<u32>(extent);
                    coh_reach.pointers[index].word_end = static_cast<u32>(end);
#ifdef NX2_COH_DIAG
                    if (extent > end) Nx2Perf::Add(Nx2Perf::Counter::ComputeWidened), Nx2Perf::Add(Nx2Perf::Counter::ComputeWidenedBytes, extent - end);
#endif
                }
            }
        }
        const bool direct =
            TryDirectStorage(binding, is_written, StorageBindingSite::Compute, index);
#ifdef NX2_COH_DIAG
        if (!direct && window > coh_reach.pointers[index].word_end) Nx2Perf::Add(Nx2Perf::Counter::ComputeWidenedRefused);
#endif
        binding.size = raw;
        if (direct) {
            return;
        }
        if (binding.deferred) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
            GPUVAddr pointer = 0;
            RemakeDeferred(binding, compute_deferred_pointers[index], &pointer);
            if (compute_write_bounds[index].program != nullptr) {
                compute_write_bounds[index].pointer = pointer;
            }
            read_bound_sites[StorageBindingSite::Compute][index].Remade(pointer, binding.size);
        }
        DemoteForLegacyWrite(binding, is_written, StorageBindingSite::Compute, index);
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute storage", 5, index, is_written);
        ResolveMultiRangeStorage(binding, is_written, compute_segments,
                                 &ssbo_decode_memos[StorageBindingSite::Compute][index]);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        Binding& binding = channel_state->compute_texture_buffers[index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        RejectPastPageTable(binding, "compute texture", 5, index);
    });
}

template <class P>
void BufferCache<P>::MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync) {
    HeldWords::written |= HeldWords::In(device_addr, size); // (LandWritten, after the operation)
    P40::Written(device_addr, size);
    // Coh: a guest write through the buffer copy (bound for writing: it may not run),
    // by its reach class (where the size came from; the caller's note, taken there)
    CohMarkWritten(buffer_id, device_addr, size);
    if (Nx2Direct::Pages::AnyIn(device_addr, size)) [[unlikely]] {
        // A cache copy written by the GPU over direct pages (a texture buffer, a DMA image
        // download, transform feedback): the pages become class S, so the cache's copy is the one
        // that is downloaded. It was synchronized from guest memory after the direct writes
        // before it (the reads wait for them).
        Nx2Direct::Pages::DemoteFor(device_addr, size, "legacy GPU write, stage", nx2_mark_stage,
                                    Nx2Direct::Pages::Source::MarkWritten);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU, "nx2direct: legacy GPU write over direct pages {:#x}+{:#x} (stage {}): "
                                "demoted",
                        device_addr, size, nx2_mark_stage);
        }
    }
    if constexpr (!IS_OPENGL) {
        if (needs_sync) {
            Buffer& buffer = slot_buffers[buffer_id];
            buffer.setWriteTick(runtime.CurrentTick());
        }
    }
    NoteGpuMark(device_addr, size);
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(device_addr, size);
    }
    // Only a draw/dispatch's binding is a candidate writer: an unattributed mark (writer 0) must
    // not hide a real last writer such as an explicit copy.
    if (Prov::On() && Prov::CurrentWriter() != 0) {
        Prov::NoteWrite(device_addr, size, 0, Prov::CurrentWriter());
    }
}

template <class P>
bool BufferCache<P>::TryDirectStorage(Binding& binding, bool is_written, u32 stage, u32 index) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        binding.direct = false;
        if (stage == StorageBindingSite::Compute &&
            ((compute_reroute_slots >> index) & 1) != 0) [[unlikely]] {
            return false; // its admission was refused in this dispatch: legacy
        }
        using Beside = CohBook::Feed::Beside;
        auto& reason = coh_declared[stage][index].beside;
        reason = Beside::Policy;
        if (!Nx2Direct::Enabled() || binding.device_addr == 0 || binding.size == 0 ||
            !gpu_memory->DirectAllowed()) {
            return false;
        }
        // Over CPU-hot pages a read-only binding reads a shadow (a cache copy synced
        // without demote), a writer takes the legacy path.
        if (runtime.Direct().CpuHotIn(binding.device_addr, binding.size)) {
            reason = Beside::Hot;
#ifdef NX2_COH_DIAG
            Conflicts::Copied(runtime.Direct().HotPageIn(binding.device_addr, binding.size), binding.size, is_written);
            runtime.Direct().CountHotCopy(binding.device_addr, binding.size, is_written);
#endif
            return false;
        }
        if (Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size)) {
#ifdef NX2_COH_DIAG
            reason = Beside::Demoted;
#endif
            // Over class S pages: legacy, whole (a native binding's size is a guess of how far
            // the shader may reach, never cut).
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackDemoted);
            static_assert(static_cast<u32>(Shader::ReadBoundClass::Count) == 8 &&
                          static_cast<u32>(Nx2Perf::Counter::SGateHitsOther) -
                                  static_cast<u32>(Nx2Perf::Counter::SGateHitsStatic) == 7 &&
                          static_cast<u32>(Nx2Perf::Counter::SGateKibOther) -
                                  static_cast<u32>(Nx2Perf::Counter::SGateKibStatic) == 7);
            if (is_written) {
                // Guessed (native) vs exact ranges, their size and the part
                // the shader writes.
                Nx2Perf::Add(binding.native ? Nx2Perf::Counter::SGateWrittenNative
                                            : Nx2Perf::Counter::SGateWrittenExact);
                Nx2Perf::Add(Nx2Perf::Counter::SGateWrittenRangeKib, binding.size >> 10);
                Nx2Perf::Add(Nx2Perf::Counter::SGateWrittenBytesKib,
                             (binding.written_size != 0 ? (std::min)(binding.written_size,
                                                                     binding.size)
                                                        : binding.size) >> 10);
            } else if (binding.read_class < 8) {
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                    static_cast<u32>(Nx2Perf::Counter::SGateHitsStatic) + binding.read_class));
                Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                                 static_cast<u32>(Nx2Perf::Counter::SGateKibStatic) +
                                 binding.read_class),
                             binding.size >> 10);
            }
            static std::atomic<u32> logged{};
            if (binding.size >= (u64{1} << 20) &&
                logged.fetch_add(1, std::memory_order_relaxed) < 24) {
                LOG_INFO(HW_GPU, "nx2direct: legacy {} binding {:#x}+{:#x} over class S pages "
                                 "(native {}, undemoted prefix {:#x})",
                         is_written ? "written" : "read-only", binding.device_addr, binding.size,
                         binding.native,
                         Nx2Direct::Pages::UndemotedPrefix(binding.device_addr, binding.size));
            }
            return false;
        }
        auto& direct = runtime.Direct();
        using Fallback = std::remove_reference_t<decltype(direct)>::Fallback;
        // DirectMemory::Fallback order (direct_fallback_*).
        static_assert(static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnleasable) -
                          static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnavailable) ==
                      static_cast<u32>(Fallback::Unleasable));
        static_assert(static_cast<u32>(Fallback::Unleasable) + 1 ==
                      static_cast<u32>(Fallback::Count));
        const auto fallback = [](Fallback why) {
            Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                static_cast<u32>(Nx2Perf::Counter::DirectFallbackUnavailable) +
                static_cast<u32>(why)));
            return false;
        };
        Fallback why{};
        // One device range only if the GPU range maps contiguously (else a multi-range binding).
        if (!StorageContinuous(binding, &ssbo_decode_memos[stage][index])) {
#ifdef NX2_COH_DIAG
            reason = Beside::Mapping;
#endif
            Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackMultiRange);
            return false;
        }
        const bool already = Nx2Direct::Pages::AllIn(binding.device_addr, binding.size);
        // An existing direct range normally needs no generation. The book's
        // preflight does: only the same mapping may use its answer at admission.
        const bool preflight = (is_written || stage == StorageBindingSite::Compute);
        using DeviceMemory = std::remove_reference_t<decltype(device_memory)>;
        const u64 walked = already && !preflight ? DeviceMemory::FORCE_REWALK_GENERATION
                                                 : device_memory.MappingGeneration();
        const auto slice = direct.Resolve(binding.device_addr, binding.size, already, why);
        if (!slice) {
#ifdef NX2_COH_DIAG
            reason = Beside::Slice;
#endif
            const bool host_range = why == Fallback::Unavailable || why == Fallback::Unmapped ||
                                    why == Fallback::NonContiguous ||
                                    why == Fallback::OutsideBacking || why == Fallback::TooLarge ||
                                    why == Fallback::Unleasable;
            if (host_range) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 24) {
                    LOG_INFO(HW_GPU,
                             "nx2direct: legacy {} binding {:#x}+{:#x} (gpu {:#x}): reason {}, "
                             "over direct pages {}",
                             is_written ? "written" : "read-only", binding.device_addr,
                             binding.size, binding.gpu_addr, static_cast<u32>(why),
                             Nx2Direct::Pages::AnyIn(binding.device_addr, binding.size));
                }
            } else if (already) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_CRITICAL(HW_GPU,
                                 "nx2direct: no window for direct pages {:#x}+{:#x}: legacy "
                                 "binding over direct pages",
                                 binding.device_addr, binding.size);
                }
            }
            return fallback(why);
        }
#ifdef NX2_COH_DIAG
        {
            const std::array<u64, 9> now{binding.device_addr, binding.gpu_addr, binding.size, binding.written_size, is_written, gpu_memory->GetID(),
                                         gpu_memory->MappingGeneration(), device_memory.MappingGeneration(), Nx2Perf::direct_state_gen.load(std::memory_order_acquire)};
            CohBook::Feed::CountRoute(std::exchange(counted_routes[stage][index], now) == now);
        }
#endif
        // Graphics reads are admitted immediately and in one piece. NoteGpuAccess checks
        // their actual slice before even a memo hit. A write may have separate G and R leases.
        if (preflight) {
            // Before the compute descriptor loop: a refusal needs no rewind. A copy
            // blocking a real storage use gets a chance to hand back its bytes at the
            // next fence. This queue is only a request: S asks the book again there.
            auto& look = direct_admissions[stage][index].look;
            look = {};
            const u32 gen = Coh::g_op.gen;
            const bool open = Coh::g_op.open;
            bool copy = false;
            if (!CohBook::Feed::MayWindow(slice->host, binding.size, &copy)) {
                reason = copy ? Beside::Copy : Beside::Book;
                if (copy) uncommitted_gpu_modified_ranges.Add(binding.device_addr, binding.size);
                return false;
            }
            if (open && !(walked & 1) && walked == device_memory.MappingGeneration())
                look = {slice->host, walked, binding.size, gen};
        }
        // The book never converts or untracks a page: NoteGpuAccess asks about the
        // actual slice, including any outstanding image or report, before leasing it.
        // Graphics: admitted now (its extent is static), where a refusal still routes it
        // legacy (the pages it missed are demoted). Compute: admitted once the uniform buffers
        // are bound (AdmitComputeStorage).
        if (stage != StorageBindingSite::Compute &&
            !AdmitDirectStorage(binding, is_written, stage, index,
                                is_written ? graphics_written_sizes[stage][index] : binding.size,
                                is_written && DrawBoundedForImages(
                                                  binding, graphics_written_sizes[stage][index]),
                                std::remove_reference_t<decltype(direct)>::AccessRefusable))
            [[unlikely]] {
            return false; // direct_refused_lease
        }
        binding.direct = true;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.segment_first = 0;
        binding.segment_count = 0;
        return true;
    }
}

template <class P>
bool BufferCache<P>::CollectPassRanges(std::vector<PassRange>& writes,
                                       std::vector<PassRange>& reads, bool is_indexed,
                                       u64 unread) const {
    constexpr size_t Geometry = 3;
    writes.clear();
    reads.clear();
    bool limited = maxwell3d->regs.transform_feedback_enabled == 0;
    const auto add = [](std::vector<PassRange>& to, const Binding& binding, u32 size) {
        to.push_back({binding.device_addr, binding.device_addr + size});
    };
    if (is_indexed) {
        add(reads, channel_state->index_buffer, channel_state->index_buffer.size);
    }
    if (current_draw_indirect != nullptr) {
        add(reads, channel_state->indirect_buffer_binding,
            channel_state->indirect_buffer_binding.size);
        if (current_draw_indirect->include_count) {
            add(reads, channel_state->count_buffer_binding,
                channel_state->count_buffer_binding.size);
        }
    }
    ForEachEnabledBit(enabled_vertex_buffers_mask, [&](u32 index) {
        add(reads, v_buffer[index], v_buffer[index].size);
    });
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
            const Binding& binding = channel_state->uniform_buffers[stage][index];
            add(reads, binding, binding.size);
        });
        ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
            const Binding& binding = channel_state->storage_buffers[stage][index];
            if (((channel_state->written_storage_buffers[stage] >> index) & 1) != 0) {
                add(writes, binding, graphics_written_sizes[stage][index]);
                limited &= !binding.deferred;
            }
            if (stage != Geometry || ((unread >> index) & 1) == 0) {
                add(reads, binding, binding.size);
            }
        });
        ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
            const Binding& binding = channel_state->texture_buffers[stage][index];
            if (((channel_state->written_texture_buffers[stage] >> index) & 1) != 0) {
                add(writes, binding, binding.size);
            }
            add(reads, binding, binding.size);
        });
    }
    return limited;
}

template <class P>
std::optional<u64> BufferCache<P>::ProvableWriterReach(const Binding& binding, u32 stage,
                                                       u32 index, bool written) {
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        const bool compute = stage == StorageBindingSite::Compute;
        if (!binding.native) {
            // An exact descriptor size bounds every access.
            return u64{binding.size};
        }
        // Write reach: constant-offset writes (written_size) or the dispatch's write bound.
        std::optional<u64> write_reach;
        if (!written) {
            write_reach = 0;
        } else if (binding.written_size != 0) {
            write_reach = (std::min)(binding.written_size, binding.size);
        } else if (compute && index < NUM_COMPUTE_STORAGE_BUFFERS) {
            const u32 written = ComputeWrittenSize(index, binding, true);
            if (written < binding.size) {
                write_reach = written;
            }
        }
        // Read reach: the binding's read_bound program with the current uniforms.
        std::optional<u64> read_reach;
        const ReadBoundSite* const site =
            stage <= NUM_STAGES && index < NUM_COMPUTE_STORAGE_BUFFERS
                ? &read_bound_sites[stage][index]
                : nullptr;
        if (site != nullptr && site->program != nullptr && site->pointer != 0) {
            const auto word = [&](u32 cbuf, u32 offset) {
                return ReachUniformWord(stage, cbuf, offset);
            };
            const std::optional<u32> pointer_word = word(site->cbuf_index, site->cbuf_offset);
            if (pointer_word && *pointer_word == static_cast<u32>(site->pointer) &&
                site->pointer >= binding.gpu_addr) {
                const bool indirect =
                    compute && kepler_compute->GetIndirectComputeAddress().has_value();
                const auto grid = [&](u32 axis) -> std::optional<u32> {
                    if (!compute || indirect) {
                        return std::nullopt;
                    }
                    const auto& launch = kepler_compute->launch_description;
                    return axis == 0   ? static_cast<u32>(launch.grid_dim_x)
                           : axis == 1 ? static_cast<u32>(launch.grid_dim_y)
                                       : static_cast<u32>(launch.grid_dim_z);
                };
                const std::optional<u64> dynamic = Shader::EvaluateBound(
                    *site->program, static_cast<u32>(site->pointer),
                    static_cast<u32>(binding.gpu_addr), word, grid,
                    [](u32) { return std::optional<std::pair<u32, u32>>{}; });
                if (dynamic) {
                    read_reach = Common::AlignUp(
                        (std::max)(*dynamic, site->pointer - binding.gpu_addr + site->static_size),
                        u64{16});
                }
            }
        }
        if (!write_reach || !read_reach) {
            return std::nullopt;
        }
        return (std::min)(u64{(std::max)(*write_reach, *read_reach)}, u64{binding.size});
    }
}

#ifdef NX2_COH_DIAG
template <class P>
std::optional<u64> BufferCache<P>::KnownReadEnd(const Binding& binding, u32 stage, u32 index) {
    if (stage > NUM_STAGES || index >= NUM_COMPUTE_STORAGE_BUFFERS) return std::nullopt;
    const ReadBoundSite& site = read_bound_sites[stage][index];
    if (site.program == nullptr || site.pointer == 0 || site.pointer < binding.gpu_addr) return std::nullopt;
    const bool compute = stage == StorageBindingSite::Compute;
    const auto word = [&](u32 cbuf, u32 offset) { return CurrentUniformWord(stage, cbuf, offset); };
    if (const auto pointer = word(site.cbuf_index, site.cbuf_offset); !pointer || *pointer != static_cast<u32>(site.pointer)) return std::nullopt;
    const bool indirect = compute && kepler_compute->GetIndirectComputeAddress().has_value();
    const auto grid = [&](u32 axis) -> std::optional<u32> {
        if (!compute || indirect) return std::nullopt;
        const auto& launch = kepler_compute->launch_description;
        return axis == 0 ? static_cast<u32>(launch.grid_dim_x) : axis == 1 ? static_cast<u32>(launch.grid_dim_y) : static_cast<u32>(launch.grid_dim_z);
    };
    const std::optional<u64> end = Shader::EvaluateBound(*site.program, static_cast<u32>(site.pointer), static_cast<u32>(binding.gpu_addr), word, grid,
                                                         [](u32) { return std::optional<std::pair<u32, u32>>{}; });
    if (!end) return std::nullopt;
    return Common::AlignUp((std::max)(*end, site.pointer - binding.gpu_addr + site.static_size), u64{16});
}
#endif

template <class P>
bool BufferCache<P>::DeferPointers() {
    // Don't wait for pending pointer words. The OoT vegetation flash that the per-frame wait used
    // to hide was the macro occlusion read racing its report (fixed by the occlusion read wait and
    // the occlusion test HLE), not these bindings.
    return Nx2Direct::Enabled();
}

template <class P>
bool BufferCache<P>::DirectFeasible(const Binding& binding, bool is_written) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // TryDirectStorage's tests up to the window, without counters or side effects (HostRange
        // without its heal: the acting resolve heals and counts).
        if (!Nx2Direct::Enabled() || binding.device_addr == 0 || binding.size == 0 ||
            !gpu_memory->DirectAllowed() ||
            (is_written && direct_image_conflict &&
             direct_image_conflict(binding.device_addr, binding.written_size != 0
                                                            ? binding.written_size
                                                            : binding.size)) ||
            Nx2Direct::Pages::DemotedIn(binding.device_addr, binding.size) ||
            gpu_memory->MaxContinuousRange(binding.gpu_addr, binding.size) < binding.size) {
            return false;
        }
        typename std::remove_reference_t<decltype(runtime.Direct())>::Fallback why{};
        return runtime.Direct().HostRange(binding.device_addr, binding.size, why, false) != nullptr;
    }
}

template <class P>
void BufferCache<P>::RemakeDeferred(Binding& binding, const DeferredPointer& deferred,
                                    GPUVAddr* pointer) {
    if constexpr (!IS_OPENGL) {
        // The legacy copy covers only where the pointer points: wait for its writer, read again.
        const std::optional<DAddr> slot =
            deferred.slot != 0 ? std::optional<DAddr>{deferred.slot}
                               : gpu_memory->GpuToCpuAddress(deferred.ssbo_addr);
        if (slot && !runtime.Direct().WaitWrites(*slot, 16)) [[unlikely]] {
            binding = NULL_BINDING;
            return;
        }
        binding = StorageBufferBinding(deferred.ssbo_addr, deferred.cbuf_index,
                                       deferred.is_written, deferred.native, deferred.site,
                                       pointer);
    }
}

template <class P>
void BufferCache<P>::SettleDeferredPointer(Binding& binding, const DeferredPointer& deferred,
                                           bool host_base, bool indirect, GPUVAddr* pointer) {
    using Counter = Nx2Perf::Counter;
    if (std::exchange(Common::Nx2Direct::t_read_deferred, false) || binding.deferred)
        [[unlikely]] {
        if (binding.deferred && runtime.Direct().SlotMoving(deferred.slot)) [[unlikely]] {
            // Its words moved under a deferred binding before (a miss): wait for it from now on.
            Nx2Perf::Add(Counter::PointerWaitMoved);
            RemakeDeferred(binding, deferred, pointer);
            return;
        }
        if (binding.deferred && DirectFeasible(binding, deferred.is_written)) {
            return;
        }
        // Not a direct binding (or none, from a pointer still being written): wait after all.
        Nx2Perf::Add(Counter::PointerWaitLegacy);
        RemakeDeferred(binding, deferred, pointer);
        return;
    }
    if (std::exchange(Common::Nx2Direct::t_pointer_waited, false)) [[unlikely]] {
        Nx2Perf::Add(!DeferPointers() ? Counter::PointerWaitOff
                     : indirect       ? Counter::PointerWaitIndirect
                     : !host_base     ? Counter::PointerWaitNoBases
                                      : Counter::PointerWaitOther);
    }
}

/// Whether a vertex or index buffer is tried as a window. A window needs a lease of its own for every draw, so its slot is bound
/// anew by each; a copy stays bound until the state changes, and one that goes stale is found at the door of the next operation (K2). So the copy
/// where it has all bytes, else the window as long as the chip still writes there through one (loading the copy would wait for it), else the copy, loaded.
/// Indices the chip wrote through a window in this picture or the last: the window as well. Such a list is written anew before the copy is used again, so the
/// CPU would carry it over once a picture. Only a choice between two right ways: memory has the bytes, or the lease is refused (ResolveDirectGeometry).
template <class P>
bool BufferCache<P>::GeometryFromWindow([[maybe_unused]] const Buffer& buffer, [[maybe_unused]] DAddr device_addr, [[maybe_unused]] u32 size, [[maybe_unused]] bool& marked, [[maybe_unused]] bool index) {
    if constexpr (!IS_OPENGL) {
        // EDEN_NX2_BOOK_GEOMETRY_WINDOWS=1: a window wherever memory has all bytes, as before the book (for comparing in one build)
        static const bool always = CohBook::Counting && [] {
            const char* const value = std::getenv("EDEN_NX2_BOOK_GEOMETRY_WINDOWS");
            return value && value[0] == '1';
        }();
        if (always) return true;
        // (one question for the whole bind: the proof for the door is noted here, with the number read before it; TryShadowBinding and UseBound take it over)
        const bool has = marked = CohBook::bound_proofs.Marked(runtime.UseStamp(), buffer.book_view, device_addr, device_addr + size);
        bool window = !has && Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) && runtime.Direct().WritePending(device_addr, size);
        if (index && !has && !window) {
            window = runtime.Direct().WrittenLately(device_addr, size) && !DrawWritesOver(device_addr, size);
#ifdef NX2_COH_DIAG
            Nx2Perf::Add(window ? Nx2Perf::Counter::IndexWindowLately : Nx2Perf::Counter::IndexCopyLoaded);
            Nx2Perf::Add(window ? Nx2Perf::Counter::IndexWindowLatelyBytes : Nx2Perf::Counter::IndexCopyLoadedBytes, size);
#endif
        }
        if constexpr (CohBook::Counting) CohBook::Feed::GeometryWay(has, window);
        return window;
    }
    return true;
}

template <class P>
bool BufferCache<P>::DrawWritesOver(DAddr addr, u32 size) const {
    const auto over = [&](DAddr begin, u64 bytes) { return begin < addr + size && addr < begin + bytes; };
    const auto meets = [&](u64 mask, const auto& bindings) {
        for (; mask != 0; mask &= mask - 1) {
            const auto& other = bindings[std::countr_zero(mask)];
            if (other.segment_count == 0) {
                if (over(other.device_addr, other.size)) return true;
                continue;
            }
            // Over several device ranges: each of them (as ReconcileDirectAliases)
            if (other.segment_first + other.segment_count > graphics_segments.size()) return true;
            for (u32 part = 0; part < other.segment_count; ++part) {
                const auto& segment = graphics_segments[other.segment_first + part];
                if (over(segment.device_addr, segment.size)) return true;
            }
        }
        return false;
    };
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (meets(channel_state->enabled_storage_buffers[stage] & channel_state->written_storage_buffers[stage], channel_state->storage_buffers[stage]) ||
            meets(channel_state->enabled_texture_buffers[stage] & channel_state->written_texture_buffers[stage], channel_state->texture_buffers[stage])) return true;
    }
    // By device address that holds only where the bytes have no second one. Images: the same question as for a written window (rule C); targets that
    // are still to be looked up answer nothing.
    return maxwell3d->regs.transform_feedback_enabled != 0 || maxwell3d->dirty.flags[Dirty::RenderTargets] ||
           (size != 0 && index_mappings.AnyMulti(device_memory, addr >> Core::DEVICE_PAGEBITS, (u64{addr} + size + Core::DEVICE_PAGEMASK) >> Core::DEVICE_PAGEBITS)) ||
           !book_window_image || book_window_image(addr, size);
}

template <class P>
auto BufferCache<P>::ResolveDirectGeometry(DAddr device_addr, u32 size, u64& host) {
    using Result = std::optional<std::pair<typename Runtime::DirectBufferHandle, u32>>;
    host = 0;
    if constexpr (IS_OPENGL) {
        return Result{};
    } else {
        if (size == 0 || (!Nx2Direct::Enabled() || !DirectAllowed()) ||
            Nx2Direct::Pages::DemotedIn(device_addr, size)) {
            return Result{};
        }
        auto& direct = runtime.Direct();
        if (direct.CpuHotIn(device_addr, size)) {
            return Result{};
        }
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const auto slice = direct.Resolve(device_addr, size, false, why);
        if (!slice) {
            return Result{};
        }
        if (slice->offset + size > (std::numeric_limits<u32>::max)()) {
            return Result{};
        }
        // Class R for the work recorded now; the hazards are keyed by host address (KK 0159).
        if (!direct.NoteGpuAccess(device_addr, size, slice->host, false, true,
                                  std::remove_reference_t<decltype(direct)>::LeaseOrigin::Geometry)) {
            return Result{}; // direct_refused_lease
        }
        host = slice->host;
        return Result{std::make_pair(slice->buffer, static_cast<u32>(slice->offset))};
    }
}

template <class P>
bool BufferCache<P>::BindWindowUniform(DAddr device_addr, u32 size) {
    if constexpr (IS_OPENGL || NEEDS_BIND_UNIFORM_INDEX) {
        return false;
    } else {
        // The rules below are checked with a TLA+ model.
        using Nx2Perf::Counter;
        const auto refuse = [](Counter why) {
            Nx2Perf::Add(why);
            return false;
        };
        auto& direct = runtime.Direct();
        // With the book the exact physical slice is checked by NoteGpuAccess.
        if ((!DirectAllowed()) ||
            Nx2Direct::Pages::DemotedIn(device_addr, size)) {
            return refuse(Counter::UboWindowNoPage);
        }
        if (direct.CpuHotIn(device_addr, size)) {
            return refuse(Counter::UboWindowHot);
        }
        // Rule 5: the CPU's late value could land around the GPU's read. Not waited for here
        // (the fence that writes it may need the cache locks this draw holds): the copy.
        // Rule 6: a report made after this draw lands behind its read. A value the GPU copies and
        // a release into direct pages are in GPU order (IsDirectWritten); one the fencing thread
        // writes gets a real fence while this read is in flight (WindowReadPending), as nothing
        // else makes one for a report without a host query.
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const auto slice = direct.Resolve(device_addr, size, false, why);
        if (!slice || slice->offset % runtime.GetUniformBufferAlignment() != 0 ||
            slice->offset + size > (std::numeric_limits<u32>::max)()) {
            return refuse(Counter::UboWindowNoSlice);
        }
        // Rule 1: class R until the command buffer the draw is recorded in has run (the lease's
        // tick is lifted past a submit in this record window, Scheduler::RecordedTick).
        // Rule 2: every vCPU acknowledges it before that submit and before any fence is
        // signalled (Scheduler's before_submit, FenceManager::SignalFenceImpl).
        if (!direct.NoteGpuAccess(device_addr, size, slice->host, false, true,
                                  std::remove_reference_t<decltype(direct)>::LeaseOrigin::Uniform)) {
            return refuse(Counter::UboWindowNoLease);
        }
        // Rule 3: a draw of the open pass wrote the bytes, and draws of one pass are not ordered.
        if (runtime.EndPassThatWrote(device_addr, size)) {
            Nx2Perf::Add(Counter::UboWindowEndRead);
        }
        // Rule 4: a later write over the bytes in this pass ends it (BindDirectStorage).
        runtime.NoteWindowRead(device_addr, size);
        direct.NoteHotRead(device_addr, size); // as the wait did: its writer is submitted early
        runtime.BindDirectStorageBuffer(*slice, size, false);
        Nx2Perf::Add(Counter::UboWindowBinds);
        return true;
    }
}

template <class P>
bool BufferCache<P>::BindSnapshotUniform(DAddr device_addr, u32 size, u32 binding_index,
                                         const u8*& bytes) {
    if constexpr (IS_OPENGL || NEEDS_BIND_UNIFORM_INDEX) {
        return false;
    } else {
        if (size == 0 || !DeferPointers() ||
            !Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[likely]] {
            return false;
        }
        auto& direct = runtime.Direct();
        if (!direct.WritePending(device_addr, size)) [[likely]] {
            return false;
        }
        // Only where guest memory is the one copy of every byte (direct, not demoted): a legacy
        // copy's GPU-written bytes or queued data would be lost (the regular path waits).
        if (!Nx2Direct::Pages::AllIn(device_addr, size) ||
            Nx2Direct::Pages::DemotedIn(device_addr, size)) {
            return false;
        }
        if (direct.CpuHotIn(device_addr, size)) {
            // No patch reads (R leases) over CPU-hot pages; the regular path waits.
            return false;
        }
        using Slice = typename std::remove_reference_t<decltype(direct)>::Slice;
        struct Patch {
            DAddr begin;
            u64 size;
            Slice slice;
        };
        boost::container::small_vector<Patch, 4> patches;
        bool ok = true;
        for (const auto& [begin, end] : direct.PendingWritesIn(device_addr, size)) {
            typename std::remove_reference_t<decltype(direct)>::Fallback why{};
            const u8* const host = direct.HostRange(begin, end - begin, why);
            const auto slice = host != nullptr ? direct.Acquire(host, end - begin, true, why)
                                               : std::nullopt;
            if (!slice) {
                ok = false;
                break;
            }
            patches.push_back({begin, end - begin, *slice});
        }
        // Read on the GPU timeline after their writers: guest writes wait meanwhile (R). Every
        // patch's lease before the buffer is bound: a refused one leaves the regular path.
        for (const Patch& patch : patches) {
            if (!ok) {
                break;
            }
            ok = direct.NoteGpuAccess(
                patch.begin, patch.size, patch.slice.host, false, true,
                std::remove_reference_t<decltype(direct)>::LeaseOrigin::UniformPatch);
        }
        if (!ok || patches.empty()) {
            // The regular path reads guest memory and waits for the writes.
            return false;
        }
        const auto ref = runtime.BindMappedUniformBufferRef(size);
        {
            // Guest memory as it is now; the pending bytes are copied over it on the GPU.
            Common::Nx2Direct::ReaderSiteScope reader_site{3};
            device_memory.ReadBlockUnsafe(device_addr, ref.mapped_span.data(), size);
            Common::Nx2Direct::t_read_deferred = false;
        }
        for (const Patch& patch : patches) {
            direct.RecordCopyFromSlice(patch.slice, patch.size, ref.buffer,
                                       ref.offset + (patch.begin - device_addr));
        }
        // The CPU's bytes are not what the shader reads where the GPU patches them: no CPU view
        // (ComputeUniformWord unknown, write bounds fall back to the whole binding).
        bytes = nullptr;
        (void)binding_index;
        return true;
    }
}

template <class P>
void BufferCache<P>::NoteHandoffPending(DAddr addr, u64 size, const char* what) {
    if constexpr (!IS_OPENGL) {
        if (Nx2Direct::Pages::AnyIn(addr, size) && runtime.Direct().WritePending(addr, size))
            [[unlikely]] {
            // Direct to legacy over GPU writes not known run: the legacy copy's upload must wait
            // for them (BeforeGuestRead); counted to check that against image errors.
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                LOG_INFO(HW_GPU, "nx2direct: {} over pending direct writes {:#x}+{:#x} (stage {})",
                         what, addr, size, nx2_mark_stage);
            }
        }
    }
}

template <class P>
void BufferCache<P>::ReconcileDirectAliases(bool graphics) {
    if constexpr (IS_OPENGL) {
        return;
    } else {
        if (!Nx2Direct::Enabled()) [[likely]] {
            return;
        }
        struct Entry {
            Binding* binding;
            bool written;
            size_t stage;
            u32 index;
            bool is_storage;
        };
        // Storage buffers, and texel/image buffers (always legacy copies) aliasing them.
        std::array<Entry, NUM_STAGES * (NUM_STORAGE_BUFFERS + NUM_TEXTURE_BUFFERS) +
                              NUM_COMPUTE_STORAGE_BUFFERS + NUM_TEXTURE_BUFFERS>
            entries;
        size_t count = 0;
        bool any_direct = false;
        const auto add = [&](Binding& binding, bool written, size_t stage, u32 index,
                             bool is_storage) {
            if (binding.size == 0 || count == entries.size()) {
                return;
            }
            entries[count++] = {&binding, written, stage, index, is_storage};
            any_direct |= binding.direct;
        };
        if (graphics) {
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                    add(channel_state->storage_buffers[stage][index],
                        ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0, stage,
                        index, true);
                });
                ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
                    add(channel_state->texture_buffers[stage][index],
                        ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0, stage,
                        index, false);
                });
            }
        } else {
            ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
                add(channel_state->compute_storage_buffers[index],
                    ((channel_state->written_compute_storage_buffers >> index) & 1) != 0, 5, index,
                    true);
            });
            ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
                add(channel_state->compute_texture_buffers[index],
                    ((channel_state->written_compute_texture_buffers >> index) & 1) != 0, 5, index,
                    false);
            });
        }
        if (!any_direct) [[likely]] {
            return;
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < count; ++i) {
                Entry& a = entries[i];
                Binding& binding = *a.binding;
                if (!binding.direct) {
                    continue;
                }
                u32 size_direct = binding.size;
                if (!graphics && a.is_storage && coh_reach.pointers[a.index].window) {
                    size_direct = coh_reach.pointers[a.index].window;
                }
                bool legacy = Nx2Direct::Pages::DemotedIn(binding.device_addr, size_direct);
                // A legacy multi-range binding reads all of its segments. A
                // legacy writer counts by whole pages: on a page it shares with a direct writer
                // its GPU marks and the direct bytes can't both be kept (a CPU-modified page is
                // untracked), so both go to one backing.
                const auto& segments = graphics ? graphics_segments : compute_segments;
                const auto overlaps_legacy = [&](const Binding& other, bool other_written) {
                    const auto overlaps_range = [&](DAddr addr, u64 size) {
                        constexpr u64 PAGE = Nx2Direct::Pages::PAGE_SIZE;
                        Binding range{};
                        range.device_addr = other_written ? Common::AlignDown(addr, PAGE) : addr;
                        range.size = static_cast<u32>(
                            (other_written ? Common::AlignUp(addr + size, PAGE) : addr + size) -
                            range.device_addr);
                        return binding.device_addr < range.device_addr + range.size &&
                               range.device_addr < binding.device_addr + size_direct;
                    };
                    if (other.segment_count == 0) {
                        return overlaps_range(other.device_addr, other.size);
                    }
                    if (other.segment_first + other.segment_count > segments.size()) {
                        return true; // not this pass's segments: assume an overlap
                    }
                    for (u32 s = 0; s < other.segment_count; ++s) {
                        const MultiRangeSegment& segment = segments[other.segment_first + s];
                        if (overlaps_range(segment.device_addr, segment.size)) {
                            return true;
                        }
                    }
                    return false;
                };
                // Read-only shadows and direct readers of the same bytes read the same guest
                // memory: only a writer joins the group.
                for (size_t j = 0; j < count && !legacy; ++j) {
                    const Entry& b = entries[j];
                    legacy = j != i && !b.binding->direct &&
                             (a.written || b.written) && overlaps_legacy(*b.binding, b.written);
                }
                if (!legacy) {
                    continue;
                }
                Nx2Perf::Add(Nx2Perf::Counter::DirectFallbackAlias);
#ifdef NX2_COH_DIAG
                Conflicts::Alias(binding.size, a.written);
#endif
                if (a.is_storage) coh_declared[a.stage][a.index].beside = CohBook::Feed::Beside::Alias;
                NoteHandoffPending(binding.device_addr, binding.size, "alias fallback");
                binding.direct = false;
                if (binding.deferred && a.is_storage) [[unlikely]] {
                    Nx2Perf::Add(Nx2Perf::Counter::PointerWaitLate);
                    GPUVAddr pointer = 0;
                    if (graphics) {
                        RemakeDeferred(binding, deferred_pointers[a.stage][a.index], &pointer);
                    } else {
                        RemakeDeferred(binding, compute_deferred_pointers[a.index], &pointer);
                        if (compute_write_bounds[a.index].program != nullptr) {
                            compute_write_bounds[a.index].pointer = pointer;
                        }
                    }
                    read_bound_sites[a.stage][a.index].Remade(pointer, binding.size);
                }
                DemoteForLegacyWrite(binding, a.written, a.stage, a.index, true);
                binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
                RejectPastPageTable(binding, graphics ? "storage" : "compute storage", a.stage,
                                    a.index, a.written);
                ResolveMultiRangeStorage(binding, a.written,
                                         graphics ? graphics_segments : compute_segments);
                changed = true;
            }
        }
    }
}

template <class P>
void BufferCache<P>::DemoteForLegacyWrite(const Binding& binding, bool is_written, u32 stage,
                                          u32 index, bool alias) {
    if (!is_written) [[likely]] {
        return;
    }
    // The bytes the shader can write: its constant-offset writes (written_size), a
    // write bound for this dispatch or draw (the uniforms resolved now), else all of the binding.
    // The rest of it is synchronized from guest memory like a read-only binding's.
    u32 written = binding.written_size != 0 ? (std::min)(binding.written_size, binding.size)
                                            : binding.size;
    if (binding.written_size == 0 && stage == StorageBindingSite::Compute &&
        index < NUM_COMPUTE_STORAGE_BUFFERS) {
        written = (std::min)(ComputeWrittenSize(index, binding, true), binding.size);
        compute_write_bounds[index].updated = written;
    } else if (stage < NUM_STAGES && index < NUM_STORAGE_BUFFERS) {
        written = (std::min)(graphics_written_sizes[stage][index], binding.size);
    }
    if (!Nx2Direct::Pages::AnyIn(binding.device_addr, written)) [[likely]] {
        return;
    }
    // A cache copy the GPU writes over direct pages: a second writer of those bytes. They become
    // class S (legacy, sticky) before the copy is synchronized (from guest memory, after the
    // direct writes recorded so far: the reads wait), so there is one copy again.
    NoteHandoffPending(binding.device_addr, written, "written legacy storage");
    Nx2Direct::Pages::DemoteFor(binding.device_addr, written, "written legacy storage, stage",
                                nx2_mark_stage,
                                alias ? Nx2Direct::Pages::Source::Alias
                                      : Nx2Direct::Pages::Source::LegacyWrite);
    Nx2Perf::Add(Nx2Perf::Counter::DirectDemotes);
}

template <class P>
u32 BufferCache<P>::DirectWrittenBytes(const Binding& binding, bool is_written, u32 written) {
    if (!is_written || written == 0) {
        return 0;
    }
    return (std::min)(written, binding.size);
}

template <class P>
bool BufferCache<P>::AdmitDirectStorage(const Binding& binding, bool is_written, u32 stage,
                                        u32 index, u32 written, bool shader_bound, u8 flags) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        const u32 bytes = DirectWrittenBytes(binding, is_written, written);
        using Beside = CohBook::Feed::Beside;
        auto& reason = coh_declared[stage][index].beside;
        const auto look = std::exchange(direct_admissions[stage][index].look, {});
        if (bytes) {
            // C. ReconcileDirectAliases checked the other buffer outputs by device range. That is sufficient only
            // for single-mapped backing. Image views are resolved already, except dirty draw targets looked up after the binds.
            if (stage == StorageBindingSite::Compute && bytes < binding.size) {
                // A proven piece used at acceptance may not extend beyond the G lease.
                if (const auto reach = ComputeReach(index); reach.known && reach.hi > binding.device_addr + bytes) {
                    reason = Beside::Mapping;
#ifdef NX2_COH_DIAG
                    Nx2Perf::Add(Nx2Perf::Counter::ComputeLateLeaseEnd);
#endif
                    return false;
                }
            }
            if (device_memory.AnyBackingMultiMapped(binding.device_addr, bytes)) {
                reason = Beside::Alias;
                return false;
            }
            if (stage != StorageBindingSite::Compute && maxwell3d->regs.transform_feedback_enabled) {
                reason = Beside::Feedback;
                return false;
            }
            if (stage != StorageBindingSite::Compute && maxwell3d->dirty.flags[Dirty::RenderTargets]) {
                reason = Beside::Targets;
                return false;
            }
            if (!book_window_image || book_window_image(binding.device_addr, bytes)) {
                reason = Beside::Output;
                return false;
            }
        }
        reason = Beside::Slice;
        // The slice resolved under a sampled generation: a refusal after a device remap since
        // (the old mapping's backing in the slice) demotes nothing and is resolved and leased
        // once more; only one under an unchanged generation is final.
        for (int attempt = 0; attempt < 2; ++attempt) {
            const u64 generation = device_memory.MappingGeneration();
            typename std::remove_reference_t<decltype(direct)>::Fallback why{};
            const auto slice = direct.Resolve(binding.device_addr, binding.size, false, why);
            if (!slice) {
                // A resolve under an odd or moved generation may have seen a remap in progress:
                // resolved once more, as a raced lease.
                if (attempt == 0 && ((generation & 1) != 0 ||
                                     device_memory.MappingGeneration() != generation)) {
                    continue;
                }
                return false;
            }
            bool raced = false;
            u8 lease_flags = flags;
            // Both G and R are contained in this slice. No operation boundary between
            // the two calls; NoteGpuAccess rechecks the mapping on each. Never carry a retry.
            if (attempt == 0 && look.Covers(slice->host, binding.size, generation))
                lease_flags |= std::remove_reference_t<decltype(direct)>::AccessWindowChecked;
            if (!LeaseDirectStorage(binding, bytes, stage, index, slice->host, lease_flags, generation, &raced)) {
                if (attempt == 0 && raced) {
                    continue;
                }
                if (!is_written && stage != StorageBindingSite::Compute) {
                    // Only the last attempt counts. Request a hand-back at X for a blocking
                    // copy on this slice, not for one on a mapping we have since left.
                    bool copy = false;
                    const bool allowed = CohBook::Feed::MayWindow(slice->host, binding.size, &copy);
                    reason = allowed ? Beside::Lease : copy ? Beside::Copy : Beside::Book;
                    if (copy) uncommitted_gpu_modified_ranges.Add(binding.device_addr, binding.size);
                } else if (bytes) {
                    reason = CohBook::Feed::MayWindow(slice->host, binding.size) ? Beside::Lease : Beside::Book;
                }
                return false;
            }
            if (stage <= StorageBindingSite::Compute && index < NUM_COMPUTE_STORAGE_BUFFERS) {
                direct_admissions[stage][index] = DirectAdmission{
                    .buffer = slice->buffer,
                    .address = slice->address,
                    .offset = slice->offset,
                    .host = slice->host,
                    .written = is_written ? written : 0,
                    .shader_bound = shader_bound,
                    .bound_proven = coh_bound_proven,
                    .pass = update_pass,
                };
            }
            return true;
        }
        return false;
    }
}

template <class P>
bool BufferCache<P>::AdmitComputeStorage() {
    if constexpr (IS_OPENGL) {
        return true;
    } else {
        constexpr u32 stage = StorageBindingSite::Compute;
        auto& direct = runtime.Direct();
        using DirectT = std::remove_reference_t<decltype(direct)>;
        bool all = true;
        BringRecordWords(); // (before the first admission: an upload can give pages up)
        ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
            const Binding& binding = channel_state->compute_storage_buffers[index];
            if (!SettleRecordEnd(index)) [[unlikely]] {
                all = false;
            }
            if (!binding.direct) {
                return;
            }
            const bool is_written =
                ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
            u32 extent = binding.size;
            const u32 window = coh_reach.pointers[index].window;
            if (window) {
                extent = window;
            }
            if (Nx2Direct::Pages::DemotedIn(binding.device_addr, extent)) [[unlikely]] {
                coh_declared[stage][index].beside = CohBook::Feed::Beside::Demoted;
                // A uniform buffer's read-only sync demoted pages it overlaps since routing:
                // class S is legacy, re-routed (as a refusal, counted apart: no lease refused).
                compute_reroute_slots |= u64{1} << index;
                all = false;
                return;
            }
            // The extent from the uniform buffers as bound for this dispatch.
            bool shader_bound = false;
            u32 written = is_written ? ComputeWrittenSize(index, binding, false, &shader_bound) : 0;
            Binding candidate = binding;
            if (window) {
                // Both proofs still see the original mapping size, never their own clamp.
                const auto reach = is_written ? ComputeReach(index) : CohBook::Feed::DispatchWrites{};
                const u32 word_end = coh_reach.pointers[index].word_end;
                const bool changed = ComputeWordReach(index) != word_end;
                // Behind the word's end only what is proven again now: else the book is told of the write up to the word's end only (EndByWord).
                const bool unproven = window > word_end && !coh_bound_proven;
                const bool past = is_written && (shader_bound || coh_bound_proven) && written > window;
                if (changed || unproven || past || (reach.known && reach.hi > binding.device_addr + window)) {
#ifdef NX2_COH_DIAG
                    if (is_written && changed) {
                        // Of these: nobody kept the bytes, or the word is only in a copy or still to come from the chip. The rest really changed.
                        if (compute_uniform_views[0].bytes == nullptr) Nx2Perf::Add(Nx2Perf::Counter::ComputeLateWordMissing);
                        else if (!ComputeUniformWord(0, coh_reach.pointers[index].cbuf_offset + 8)) Nx2Perf::Add(Nx2Perf::Counter::ComputeLateWordHeld);
                    }
                    if (is_written)
                        Nx2Perf::Add(changed ? Nx2Perf::Counter::ComputeLateWord
                                     : unproven ? Nx2Perf::Counter::ComputeLateUnproven
                                     : past ? Nx2Perf::Counter::ComputeLateBound : Nx2Perf::Counter::ComputeLateReach);
#endif
                    coh_declared[stage][index].beside = CohBook::Feed::Beside::Mapping;
                    compute_reroute_slots |= u64{1} << index;
                    all = false;
                    return;
                }
                candidate.size = window;
                written = (std::min)(written, window);
            }
            if (!AdmitDirectStorage(candidate, is_written, stage, index, written, shader_bound,
                                    DirectT::AccessRefusable | DirectT::AccessBind)) {
                // Every refusal of this pass collected; the update re-routes them legacy.
                compute_reroute_slots |= u64{1} << index;
                all = false;
            }
        });
        return all;
    }
}

template <class P>
bool BufferCache<P>::LeaseDirectStorage(const Binding& binding, u32 written_bytes, u32 stage, u32 index, u64 host,
                                        u8 flags, u64 resolved_generation, bool* raced) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // Class G where it writes, class R for the rest: protected for the guest until this
        // work completed, on the backing `host` (the window slice's) reaches. A native binding's
        // size is a guess (up to 64 MiB): the shader may read far less.
        auto& direct = runtime.Direct();
        using Origin = typename std::remove_reference_t<decltype(direct)>::LeaseOrigin;
#ifdef NX2_COH_DIAG
        if (binding.native && !(stage < coh_declared.size() && index < 64 && coh_declared[stage][index].why == CohBook::Feed::Proven)) {
            flags |= std::remove_reference_t<decltype(direct)>::AccessEndGuessed;
        }
#endif
        if (written_bytes != 0 &&
            !direct.NoteGpuAccess(binding.device_addr, written_bytes, host, true, true,
                                  Origin::Storage, flags, resolved_generation, raced)) {
            return false;
        }
        if (binding.size <= written_bytes) {
            return true;
        }
        // The program only stores here: the chip neither reads nor writes behind `written_bytes`, and a store of the game there waits for nothing. Only
        // under the lease above and on the mapping it was taken with; without one nothing would notice that the slice has moved. A draw looks at the
        // pointer once more when its uniform buffers are bound (BindDirectStorage); a dispatch has them bound already (AdmitComputeStorage).
        const bool stores_only = stage < coh_stores_only.size() && ((coh_stores_only[stage].known >> index) & 1) != 0;
        const bool tail_free = stores_only && written_bytes != 0 && device_memory.MappingGeneration() == resolved_generation;
#ifdef NX2_COH_DIAG
        if (!tail_free && binding.native && direct.StoresMetAt(host + written_bytes, binding.size - written_bytes)) {
            if (const auto end = KnownReadEnd(binding, stage, index)) direct.known_read_bytes = *end > written_bytes ? *end - written_bytes : 0;
        }
#endif
        // A refused R tail leaves the G part's lease in place: it protects the pages for this
        // tick and is released with it (no GPU work is recorded over them; harmless).
        if (!tail_free && !direct.NoteGpuAccess(binding.device_addr + written_bytes,
                                                binding.size - written_bytes, host + written_bytes, false,
                                                !binding.native, Origin::Storage, flags,
                                                resolved_generation, raced)) {
            return false;
        }
#ifdef NX2_COH_DIAG
        if (stores_only || (stage == StorageBindingSite::Compute && written_bytes != 0 && compute_write_bounds[index].record != 0)) {
            const CohDeclared& declared = coh_declared[stage][index];
            direct.WatchBehind(binding.device_addr, written_bytes, host, {declared.program, stage, index, binding.size, declared.why, declared.cbuf, declared.offset, 0, !stores_only});
        }
        if (stores_only || written_bytes != 0) {
            using C = Nx2Perf::Counter;
            const bool by_memory = stage < coh_stores_only.size() && ((coh_stores_only[stage].by_memory >> index) & 1) != 0;
            Nx2Perf::Add(tail_free ? C::LeaseTailFree : stores_only ? C::LeaseTailNothing : by_memory ? C::LeaseTailByMemory : C::LeaseTailMayLoad);
            Nx2Perf::Add(tail_free ? C::LeaseTailFreeKib : stores_only ? C::LeaseTailNothingKib : by_memory ? C::LeaseTailByMemoryKib : C::LeaseTailMayLoadKib,
                         (binding.size - written_bytes) >> 10);
        }
#endif
        return true;
    }
}

template <class P>
bool BufferCache<P>::BindDirectStorage(const Binding& binding, bool is_written, u32 stage,
                                       u32 index, DirectAdmission& admission,
                                       const DeferredPointer& deferred) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        if (admission.pass != update_pass) [[unlikely]] {
            // Every direct binding is admitted in its update pass (routing, or
            // AdmitComputeStorage): a tripwire. Admitted now with the current split (the
            // binding's written size; compute: the bound uniforms' write bound), not refusable
            // by the test hooks; bound as none only if that is refused.
            bool shader_bound = false;
            const u32 split =
                stage != StorageBindingSite::Compute
                    ? (is_written ? graphics_written_sizes[stage][index] : binding.size)
                : is_written ? ComputeWrittenSize(index, binding, false, &shader_bound)
                             : 0;
            shader_bound |= stage != StorageBindingSite::Compute && is_written &&
                            DrawBoundedForImages(binding, split);
            const bool admitted =
                AdmitDirectStorage(binding, is_written, stage, index, split, shader_bound, 0);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_CRITICAL(HW_GPU,
                             "nx2direct: direct binding {:#x}+{:#x} without an admission of this "
                             "pass: {}",
                             binding.device_addr, binding.size,
                             admitted ? "admitted at the bind" : "refused, bound as none");
            }
            if (!admitted) {
                return false;
            }
        }
        if (stage != StorageBindingSite::Compute && is_written && admission.written != 0) {
            const PointerLook look = LookAgain(stage, index, binding);
#ifdef NX2_COH_DIAG
            if (look == PointerLook::Unread) {
                const CohDeclared& declared = coh_declared[stage][index];
                direct.WatchBehind(binding.device_addr, admission.written, admission.host, {declared.program, stage, index, binding.size, declared.why, declared.cbuf, declared.offset, coh_lacks});
            }
#endif
            if (look == PointerLook::Other) {
                if (!AdmitDirectStorage(binding, is_written, stage, index, binding.size, false, 0)) return false;
            } else if (look == PointerLook::Unread && ((coh_stores_only[stage].known >> index) & 1) != 0) {
                // Nobody can say: the tail is leased as read, as for every other program (named anew at the next setup).
                coh_stores_only[stage].known &= ~(u64{1} << index);
                if (!AdmitDirectStorage(binding, is_written, stage, index, admission.written, admission.shader_bound, 0)) return false;
            }
        }
        const u32 written = admission.written;
        const bool writes = is_written && written != 0;
        static const u64 watch = [] {
            const char* value = std::getenv("EDEN_NX2_DIRECT_WATCH");
            return value != nullptr ? std::strtoull(value, nullptr, 16) : u64{0};
        }();
        if (watch != 0 && binding.device_addr <= watch &&
            watch < binding.device_addr + binding.size) [[unlikely]] {
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 40) {
                LOG_INFO(HW_GPU, "nx2direct: watch {:#x} in binding {:#x}+{:#x} written {:#x} "
                                 "stage {} cs {:016x} tick {}",
                         watch, binding.device_addr, binding.size, writes ? written : 0,
                         nx2_mark_stage, Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed),
                         runtime.CurrentTick());
            }
        }
        const u32 written_bytes = DirectWrittenBytes(binding, is_written, written);
        // Admitted (leased over this slice, this extent) in this pass: only the notes and the
        // bind remain, nothing here can refuse.
        if (writes) {
            if (written_bytes >= binding.size) {
                Nx2Diag::Note(Nx2Diag::Counter::DirectWrittenWhole, [&] {
                    return fmt::format("{:#x}+{:#x} stage {}", binding.device_addr, binding.size,
                                       nx2_mark_stage);
                });
            }
            // The bytes the shader can write, as the cache's GPU-modified marks have them
            // (written_size, ComputeWrittenSize): a native binding runs to the end of its
            // mapping, and what else lives there (command data the DMA pusher reads, MKW's macro
            // parameters) must not wait for this work. Images over them are invalidated.
            // Coh: written through the direct window
            coh_bind_stage = static_cast<u8>(stage);
            coh_bind_index = static_cast<u8>(index);
            CohBindDirect(binding, written_bytes, admission, stage);
            // Window rule 4: an earlier draw of the open pass reads these bytes itself, no copy
            // of them, and draws of one pass are not ordered.
            if (stage != StorageBindingSite::Compute &&
                runtime.EndPassThatReads(binding.device_addr, written_bytes)) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::UboWindowEndWrite);
            }
            // The book strikes at acceptance, not here. The pending tick is published there
            // too, for the inputs of this
            // same command may still upload their old value before it is recorded.
            // Command data on these pages is GPU-written (the DMA pusher's native parameter
            // and command list paths look here), as for the cache's marks.
            if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
                Tegra::Nx2MarkGpuWritten(binding.device_addr, written_bytes);
            }
        }
        if (binding.deferred) [[unlikely]] {
            // The pointer word may still change. The binding covers where it pointed: ownership,
            // page demotion and hazards are for exactly that range, so any move is a miss.
            direct.NotePointerCheck({
                .slot = deferred.slot,
                .pointer = deferred.pointer,
                .next_word = deferred.next_word,
                .bound_begin = binding.gpu_addr,
                .bound_end = binding.gpu_addr + binding.size,
                .reach = binding.size,
                .native = deferred.native,
                .written = writes,
                .present = Core::g_nx2_present_count.load(std::memory_order_relaxed),
            });
        }
        typename std::remove_reference_t<decltype(direct)>::Slice slice{};
        slice.buffer = admission.buffer;
        slice.address = admission.address;
        slice.offset = admission.offset;
        slice.host = admission.host;
        runtime.BindDirectStorageBuffer(slice, binding.size, is_written);
        return true;
    }
}

template <class P>
auto BufferCache<P>::ObtainDirectRead(GPUVAddr gpu_addr, u32 size) {
    using Result = std::optional<std::pair<typename Runtime::DirectBufferHandle, u64>>;
    if constexpr (IS_OPENGL) {
        return Result{};
    } else {
        if (!Nx2Direct::Enabled() || !DirectAllowed() || !size ||
                                   gpu_memory->MaxContinuousRange(gpu_addr, size) < size) [[likely]] {
            return Result{};
        }
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr ||
            Nx2Direct::Pages::DemotedIn(*device_addr, size)) {
            return Result{};
        }
        auto& direct = runtime.Direct();
        if (direct.CpuHotIn(*device_addr, size)) {
            return Result{};
        }
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const u8* const host = direct.HostRange(*device_addr, size, why);
        const auto slice = host != nullptr ? direct.Acquire(host, size, false, why) : std::nullopt;
        if (!slice) {
            return Result{};
        }
        if (!direct.NoteGpuAccess(*device_addr, size, slice->host, false, true,
                                  std::remove_reference_t<decltype(direct)>::LeaseOrigin::ObtainRead)) {
            return Result{};
        }
        direct.AcknowledgeProtection();
        return Result{std::make_pair(slice->buffer, slice->offset)};
    }
}

template <class P>
bool BufferCache<P>::IsDirectWritePending(DAddr addr, u64 size) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        return Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, size);
    }
}

template <class P>
u64 BufferCache<P>::PendingGpuWriteTick(DAddr addr, u64 size) {
    u64 tick = 0;
    ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
        tick = (std::max)(tick, ReadbackTick(buffer, addr, size));
    });
    return tick;
}

template <class P>
template <typename Counter>
void BufferCache<P>::NoteLegacyGpuWrite(Counter site, u64 size) {
    Nx2Perf::Add(site);
    Nx2Perf::Add(Nx2Perf::Counter::LegacyGpuWriteBytes, size);
}

template <class P>
bool BufferCache<P>::LeaseGuestWrite(DAddr dst, u64 size, u64 host, GuestWriteKind kind) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        auto& direct = runtime.Direct();
        using Origin = typename std::remove_reference_t<decltype(direct)>::LeaseOrigin;
        return direct.NoteGpuAccess(dst, size, host, true, true,
                                    kind == GuestWriteKind::Dma        ? Origin::DmaDest
                                    : kind == GuestWriteKind::Query    ? Origin::Query
                                    : kind == GuestWriteKind::Snapshot ? Origin::Snapshot
                                                                       : Origin::GuestWrite);
    }
}

template <class P>
bool BufferCache<P>::CommitGuestWrite(DAddr dst, u64 size, u64 host, GuestWriteKind kind) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // The lease first (on the slice's backing): refused, nothing is noted or recorded.
        if (!LeaseGuestWrite(dst, size, host, kind)) [[unlikely]] {
            return false;
        }
        PublishGuestWrite(dst, size);
        return true;
    }
}

template <class P>
void BufferCache<P>::PublishGuestWrite(DAddr dst, u64 size) {
    if constexpr (!IS_OPENGL) {
        runtime.Direct().NoteGpuWrite(dst, size);
        // The views at its other addresses are told of it: what they read then waits as well.
        typename std::remove_reference_t<decltype(device_memory)>::DeviceRanges others;
        device_memory.OtherAddresses(dst, size, others);
        for (const auto& [begin, bytes] : others) {
            runtime.Direct().NoteGpuWrite(begin, bytes);
        }
    }
}

template <class P>
bool BufferCache<P>::DirectDmaClear(DAddr dest_address, u64 size, u32 value) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        // vkCmdFillBuffer's alignment (a window slice keeps the address's offset in its page).
        if (size % 4 != 0 || dest_address % 4 != 0) {
            return false;
        }
        // 3.7i: into memory itself, by the chip, where the book lets a window write (NoteGpuAccess asks it). Else the copy is cleared.
        auto& direct = runtime.Direct();
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        if (!Nx2Direct::Enabled() || !DirectAllowed() || Nx2Direct::Pages::DemotedIn(dest_address, size)) return false;
        const u64 generation = device_memory.MappingGeneration();
        const auto slice = direct.Resolve(dest_address, size, false, why);
        if (!slice || slice->offset % 4 != 0 || !CommitGuestWrite(dest_address, size, slice->host, GuestWriteKind::Dma) ||
            (generation & 1) != 0 || device_memory.MappingGeneration() != generation) return false;
        direct.AcknowledgeProtection();
        direct.RecordFillSlice(*slice, size, value);
        return true;
    }
}

template <class P>
u64 BufferCache<P>::DirectDmaCopy(DAddr src_address, DAddr dest_address, u64 amount, bool through_memory) {
    if constexpr (IS_OPENGL) {
        return 0;
    } else {
        using DmaWay::Refused, DmaWay::Why;
        auto& direct = runtime.Direct();
        using Origin = typename std::remove_reference_t<decltype(direct)>::LeaseOrigin;
#ifdef NX2_COH_DIAG
        LookAtDmaChecks();
#endif
        if (!Common::Nx2Direct::g_owned_any.load(std::memory_order_relaxed) || !Nx2Direct::Enabled() || !DirectAllowed() ||
            Nx2Direct::Pages::DemotedIn(dest_address, amount)) return Refused(Why::NoWindows);
        const u64 generation = device_memory.MappingGeneration(); // (before all that looks at the mapping, second names too)
        // 3.7i A: a write of ours waits for the chip's accesses there, or goes by the chip. Where none is under way the CPU's copy costs less.
        const bool pending = direct.WritePending(src_address, amount);
        // (a guess: with a byte missing in memory the source mostly is only in its buffer copy, and the CPU reads none of it. If it does read some, it waits)
        const bool target_busy = direct.AccessTick(dest_address, amount) != 0;
        const bool waits_source = pending && !MemoryLacks(src_address, amount);
        if (!waits_source && !target_busy && !Nx2Direct::Pages::AnyIn(dest_address, amount) &&
            !(through_memory && MemoryLacks(src_address, amount))) return Refused(Why::Idle);
        // As every other window: where the cores store all the time a lease holds them up, and a uniform buffer there is read by the CPU, which then waits.
        if (direct.CpuHotIn(dest_address, amount)) return Refused(Why::Hot);
#ifdef NX2_COH_DIAG
        auto& reason = target_busy ? DmaWay::counts.for_target : waits_source ? DmaWay::counts.for_source
                       : Nx2Direct::Pages::AnyIn(dest_address, amount) ? DmaWay::counts.for_page : DmaWay::counts.for_memory;
#endif
        typename std::remove_reference_t<decltype(device_memory)>::DeviceRanges others;
        if (device_memory.OtherAddresses(dest_address, amount, others) != 0) return Refused(Why::SecondName);
        typename std::remove_reference_t<decltype(direct)>::Fallback why{};
        const u8* const from = direct.HostRange(src_address, amount, why);
        const u8* const to = direct.HostRange(dest_address, amount, why);
        if (from == nullptr || to == nullptr) return Refused(Why::Pieces);
        if (from < to + amount && to < from + amount) return Refused(Why::Overlap);
        if (!CohBook::Feed::MayWindow(reinterpret_cast<u64>(to), amount)) return Refused(Why::Book);

        // Staging, leases, note and copy belong to one tick, also if something submits in between.
        runtime.OpenRecordWindow();
        SCOPE_EXIT {
            runtime.CloseRecordWindow();
        };
        // The source where its newest bytes are. Nothing here changes what the book says of the target.
        Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::Dma};
        typename std::remove_reference_t<decltype(direct)>::Slice source{};
        const bool in_memory = CohBook::Feed::MayWindow(reinterpret_cast<u64>(from), amount);
        const bool staged = in_memory && !pending && !direct.ChipWrites(from, amount);
#ifdef NX2_COH_DIAG
        std::span<const u8> staged_bytes;
#endif
        if (staged) {
            const auto staging = runtime.UploadStagingBuffer(amount);
            std::memcpy(staging.mapped_span.data(), from, amount); // (of the memory `generation` stands for)
            source.buffer = staging.buffer;
            source.offset = staging.offset;
#ifdef NX2_COH_DIAG
            staged_bytes = staging.mapped_span.first(amount);
#endif
        } else if (in_memory) {
            const auto slice = direct.Acquire(from, amount, false, why);
            if (!slice || !direct.NoteGpuAccess(src_address, amount, slice->host, false, true, Origin::DmaSource)) return Refused(Why::Source);
            source = *slice;
        } else {
            BufferId id;
            do {
                channel_state->has_deleted_buffers = false;
                id = FindBuffer(src_address, static_cast<u32>(amount), false);
            } while (channel_state->has_deleted_buffers);
            if (id == NULL_BUFFER_ID) return Refused(Why::Source);
            Buffer& buffer = slot_buffers[id];
            {
                const ReadOnlySync read_only_sync{sync_read_only, true};
                SynchronizeBuffer(buffer, src_address, static_cast<u32>(amount));
            }
            CohBook::Feed::CopyReads(reinterpret_cast<u64>(buffer.Handle()), src_address, src_address + amount);
            if (!CohBook::Feed::BufferHolds(reinterpret_cast<u64>(buffer.Handle()), src_address, src_address + amount)) return Refused(Why::Source);
            source.buffer = buffer.Handle();
            source.offset = buffer.Offset(src_address);
            buffer.MarkUsage(source.offset, amount, false);
        }

        const auto target = direct.Acquire(to, amount, false, why); // (the lease asks the book again)
        if (!target) return Refused(Why::Lease);
#ifdef NX2_COH_DIAG
        // The rooms for a comparison now: asking for one can wait, and from the note to the telling nothing may.
        std::optional<DmaCheck> check;
        const auto drop_check = [&] { // (no command has used its rooms)
            if (check && check->source) runtime.FreeDeferredStagingBuffer(*check->source);
            if (check) runtime.FreeDeferredStagingBuffer(check->target);
            check.reset();
        };
        bool refused = true;
        SCOPE_EXIT {
            if (refused) drop_check();
        };
        if (DmaWay::counts.copies.load() % 64 == 0) {
            check.emplace(DmaCheck{.target = runtime.DownloadStagingBuffer(amount, true), .dest = dest_address, .size = amount});
            if (staged) {
                check->expected.resize(amount);
                device_memory.ReadBlockUnsafe(src_address, check->expected.data(), amount); // (as the CPU's way reads it)
                if (!std::ranges::equal(check->expected, staged_bytes)) {
                    ++DmaWay::counts.raced;
                    drop_check();
                }
            } else {
                check->source = runtime.DownloadStagingBuffer(amount, true);
            }
        }
        // (planted only where no lease of this tick lies already)
        const bool planted = !direct.WriteLeased(target->host, amount) && CohBook::Feed::PlantsDma(false);
        DmaWay::counts.planted_lease += planted;
        if (!planted)
#endif
        if (!LeaseGuestWrite(dest_address, amount, target->host, GuestWriteKind::Dma)) return Refused(Why::Lease);
        // A lease without a copy only keeps stores out for a while. A noted write without one would promise bytes: so noted behind the last refusal.
        if ((generation & 1) != 0 || device_memory.MappingGeneration() != generation) return Refused(Why::Moved);
        PublishGuestWrite(dest_address, amount);
        direct.AcknowledgeProtection();
#ifdef NX2_COH_DIAG
        DmaWay::counts.not_leased += !direct.WriteLeased(target->host, amount);
        refused = false;
        ++DmaWay::counts.copies;
        if (check && check->source) {
            // What waits for the end of the pass (parameters of draws) and an open batch of copies are recorded here, outside of the mark.
            runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
            const EntryCheck::NoSave own{EntryCheck::Reader::Diagnosis}; // (for the comparison alone, no save)
            direct.RecordCopyFromSlice(source, amount, check->source->buffer, check->source->offset);
        }
#endif
        direct.RecordCopyFromSlice(source, amount, target->buffer, target->offset);
#ifdef NX2_COH_DIAG
        auto& counts = DmaWay::counts;
        DmaWay::targets[counts.copies % DmaWay::targets.size()] = {dest_address, dest_address + amount, runtime.CurrentTick()};
        counts.bytes += amount;
        ++reason;
        ++(staged ? counts.staged : in_memory ? counts.windows : counts.buffers);
        if (check) {
            direct.RecordCopyFromSlice(*target, amount, check->target.buffer, check->target.offset);
            check->tick = runtime.CurrentTick();
            dma_checks.push_back(std::move(*check));
        }
#endif
        return target->host;
    }
}

#ifdef NX2_COH_DIAG
template <class P>
void BufferCache<P>::LookAtDmaChecks() {
    if constexpr (!IS_OPENGL) {
        for (; !dma_checks.empty() && runtime.IsFree(dma_checks.front().tick); dma_checks.pop_front()) {
            DmaCheck& check = dma_checks.front();
            const std::span<const u8> got = check.target.mapped_span;
            const std::span<const u8> expected = check.source ? std::span<const u8>{check.source->mapped_span} : std::span<const u8>{check.expected};
            const size_t size = check.size; // (a room is larger than what was asked for)
            const auto differ = std::mismatch(got.begin(), got.begin() + size, expected.begin()).first - got.begin();
            ++DmaWay::counts.compared;
            if (static_cast<size_t>(differ) != size && DmaWay::counts.wrong++ < 8) {
                LOG_ERROR(HW_GPU, "nx2dma WRONG: target {:#x}+{:#x} differs from byte {:#x} on, tick {}", check.dest, size, differ, check.tick);
            }
            if (check.source) runtime.FreeDeferredStagingBuffer(*check.source);
            runtime.FreeDeferredStagingBuffer(check.target);
        }
    }
}
#endif

template <class P>
bool BufferCache<P>::RejectPastPageTable(Binding& binding, const char* kind, size_t stage,
                                         u32 index, bool is_written) {
    // FindBuffer gives every other nonzero address a buffer.
    if (binding.buffer_id || binding.device_addr == 0) [[likely]] {
        return false;
    }
    LogPastPageTable(kind, stage, index, binding.device_addr, binding.size);
    const std::string_view name{kind};
    const bool compute = stage == StorageBindingSite::Compute;
    if (name.ends_with("storage") || name.ends_with("uniform")) {
        Nx2Diag::Note(name.ends_with("storage")
                          ? (compute ? Nx2Diag::Counter::NullSsboCompute
                                     : Nx2Diag::Counter::NullSsboGraphics)
                          : (compute ? Nx2Diag::Counter::NullUboCompute
                                     : Nx2Diag::Counter::NullUboGraphics),
                      [&] {
                          return fmt::format("{} buffer {} of stage {} at device {:#x}+{:#x}: past "
                                             "the page table",
                                             kind, index, stage, binding.device_addr, binding.size);
                      });
        if (is_written) {
            Nx2Diag::Note(Nx2Diag::Counter::NullSsboWritten, [&] {
                return fmt::format("{} buffer {} of stage {} at device {:#x}+{:#x}: past the page "
                                   "table, written",
                                   kind, index, stage, binding.device_addr, binding.size);
            });
        }
    }
    binding = NULL_BINDING;
    return true;
}

template <class P>
void BufferCache<P>::LogPastPageTable(const char* kind, size_t stage, u32 index, DAddr device_addr,
                                      u32 size) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        LOG_ERROR(HW_GPU,
                  "{} buffer {} of stage {} at {:#x}+{:#x} is past the buffer cache's page "
                  "table, bound as none (logged once)",
                  kind, index, stage, device_addr, size);
    }
}

template <class P>
std::string BufferCache<P>::Nx2HostDumpBuffer(GPUVAddr gpu_addr, u64 size, bool guest_only,
                                              std::vector<u8>& out) {
    std::scoped_lock lock{mutex};
    out.assign(size, 0);
    struct Piece {
        BufferId id;
        u64 dst;
        u64 src;
        u64 size;
    };
    std::vector<Piece> pieces;
    std::vector<std::array<u64, 3>> guest_reads; // dst, device address, size
    u64 from_buffer = 0, from_guest = 0, direct = 0, unmapped = 0;
    std::string buffers;
    for (u64 offset = 0; offset < size;) {
        const GPUVAddr va = gpu_addr + offset;
        const u64 chunk = std::min<u64>(((va | 0xfff) + 1) - va, size - offset);
        const std::optional<DAddr> daddr = gpu_memory->GpuToCpuAddress(va);
        if (!daddr) {
            unmapped += chunk;
            offset += chunk;
            continue;
        }
        direct += Nx2Direct::Pages::AllIn(*daddr, chunk) ? chunk : 0;
        const u64 page = *daddr >> CACHING_PAGEBITS;
        const BufferId id = !guest_only && page < page_table.size() ? page_table[page] : BufferId{};
        if (id && slot_buffers[id].IsInBounds(*daddr, chunk)) {
            const u64 src = slot_buffers[id].Offset(*daddr);
            if (!pieces.empty() && pieces.back().id == id &&
                pieces.back().dst + pieces.back().size == offset &&
                pieces.back().src + pieces.back().size == src) {
                pieces.back().size += chunk;
            } else {
                if (std::ranges::none_of(pieces, [id](const Piece& p) { return p.id == id; })) {
                    const Buffer& buffer = slot_buffers[id];
                    buffers += fmt::format(R"({}[{},"{:x}",{}])", buffers.empty() ? "" : ",",
                                           id.index, buffer.CpuAddr(), buffer.SizeBytes());
                }
                pieces.push_back({id, offset, src, chunk});
            }
            from_buffer += chunk;
        } else {
            guest_reads.push_back({offset, *daddr, chunk});
            from_guest += chunk;
        }
        offset += chunk;
    }
    if (!runtime.Finish()) [[unlikely]] {
        return {};
    }
    if (from_buffer != 0) {
        const EntryCheck::NoSave host_dump{EntryCheck::Reader::Diagnosis};
        auto staging = runtime.DownloadStagingBuffer(from_buffer);
        u64 staged = 0;
        runtime.PreCopyBarrier(Nx2Perf::BreakReason::Readback);
        for (const Piece& piece : pieces) {
            const std::array copies{BufferCopy{
                .src_offset = piece.src,
                .dst_offset = staging.offset + staged,
                .size = piece.size,
            }};
            runtime.CopyBuffer(staging.buffer, slot_buffers[piece.id].Handle(), copies, false,
                               Nx2Perf::BreakReason::Readback);
            staged += piece.size;
        }
        if (!runtime.Finish()) [[unlikely]] {
            return {};
        }
        staged = 0;
        for (const Piece& piece : pieces) {
            std::memcpy(out.data() + piece.dst, staging.mapped_span.data() + staged, piece.size);
            staged += piece.size;
        }
    }
    for (const auto& [dst, daddr, bytes] : guest_reads) {
        device_memory.ReadBlockUnsafe(daddr, out.data() + dst, bytes);
    }
    return fmt::format(R"("from_buffer":{},"from_guest":{},"direct":{},"unmapped":{},)"
                       R"("pieces":{},"buffers":[{}])",
                       from_buffer, from_guest, direct, unmapped, pieces.size(), buffers);
}

template <class P>
BufferId BufferCache<P>::FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible) {
    const u64 page = device_addr >> CACHING_PAGEBITS;
    // The page table covers 2^36 bytes; Mario Kart World has bound a uniform buffer far past it.
    if (device_addr == 0 || page >= page_table.size()) {
        return NULL_BUFFER_ID;
    }
    const BufferId buffer_id = page_table[page];
    if (buffer_id) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsInBounds(device_addr, size)) {
            const bool should_sync = Settings::IsGPUFenceBehaviorAccurate();
            if (should_sync) {
                SynchronizeBufferWrites(buffer);
            }
            bool usable = true;
            if constexpr (requires { buffer.IsSparseCompatible(); }) {
                if (sparse_compatible && !buffer.IsSparseCompatible()) {
                    usable = false;
                }
            }
            if (usable) {
                return buffer_id;
            }
        }
    }
    return CreateBuffer(device_addr, size, sparse_compatible);
}

template <class P>
void BufferCache<P>::SynchronizeBufferWrites(Buffer& buffer) {
    if constexpr (!IS_OPENGL) {
        const u64 buffer_tick = buffer.getWriteTick();
        if (!runtime.IsFree(buffer_tick)) {
            // Accuracy pacing only; mapped reads and downloads have their own checked wait.
            (void)runtime.Wait(buffer_tick);
        }
    }
}

template <class P>
typename BufferCache<P>::OverlapResult BufferCache<P>::ResolveOverlaps(DAddr device_addr,
                                                                       u32 wanted_size) {
    static constexpr int STREAM_LEAP_THRESHOLD = 16;
    boost::container::small_vector<BufferId, 16> overlap_ids;
    DAddr begin = device_addr;
    DAddr end = device_addr + wanted_size;
    const DAddr wanted_begin = begin;
    const DAddr wanted_end = end;
    int stream_score = 0;
    bool has_stream_leap = false;
    auto expand_begin = [&](DAddr add_value) {
        static constexpr DAddr min_page = CACHING_PAGESIZE + Core::DEVICE_PAGESIZE;
        if (begin <= min_page) {
            return; // begin - min_page would wrap
        }
        if (add_value > begin - min_page) {
            begin = min_page;
            device_addr = Core::DEVICE_PAGESIZE;
            return;
        }
        begin -= add_value;
        device_addr = begin - CACHING_PAGESIZE;
    };
    auto expand_end = [&](DAddr add_value) {
        static constexpr DAddr max_page = 1ULL << Tegra::MaxwellDeviceMemoryManager::AS_BITS;
        if (add_value > max_page - end) {
            end = max_page;
            return;
        }
        end += add_value;
    };
    // A guest range aligned down to 0 is resolved like any other (host-only buffers don't get
    // here: CreateBuffer).
    for (; device_addr >> CACHING_PAGEBITS < Common::DivCeil(end, CACHING_PAGESIZE);
         device_addr += CACHING_PAGESIZE) {
        const BufferId overlap_id = page_table[device_addr >> CACHING_PAGEBITS];
        if (!overlap_id) {
            continue;
        }
        Buffer& overlap = slot_buffers[overlap_id];
        if (overlap.IsPicked()) {
            continue;
        }
        overlap_ids.push_back(overlap_id);
        overlap.Pick();
        const DAddr overlap_device_addr = overlap.CpuAddr();
        Tegra::UpCensus::BufferJoin(overlap_device_addr, overlap.SizeBytes(), wanted_begin,
                                    wanted_end, CACHING_PAGESIZE);
        const bool expands_left = overlap_device_addr < begin;
        if (expands_left) {
            begin = overlap_device_addr;
        }
        const DAddr overlap_end = overlap_device_addr + overlap.SizeBytes();
        const bool expands_right = overlap_end > end;
        if (overlap_end > end) {
            end = overlap_end;
        }
        stream_score += overlap.StreamScore();
        if (stream_score > STREAM_LEAP_THRESHOLD && !has_stream_leap) {
            // When this memory region has been joined a bunch of times, we assume it's being used
            // as a stream buffer. Increase the size to skip constantly recreating buffers.
            has_stream_leap = true;
            if (expands_right) {
                expand_begin(CACHING_PAGESIZE * 128);
            }
            if (expands_left) {
                expand_end(CACHING_PAGESIZE * 128);
            }
        }
    }
    return OverlapResult{
        .ids = std::move(overlap_ids),
        .begin = begin,
        .end = end,
        .has_stream_leap = has_stream_leap,
    };
}

template <class P>
void BufferCache<P>::JoinOverlap(BufferId new_buffer_id, BufferId overlap_id,
                                 bool accumulate_stream_score) {
    Buffer& new_buffer = slot_buffers[new_buffer_id];
    Buffer& overlap = slot_buffers[overlap_id];
    if (accumulate_stream_score) {
        new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
    }
    boost::container::small_vector<BufferCopy, 10> copies;
    const size_t dst_base_offset = overlap.CpuAddr() - new_buffer.CpuAddr();
    copies.push_back(BufferCopy{
        .src_offset = 0,
        .dst_offset = dst_base_offset,
        .size = overlap.SizeBytes(),
    });
    new_buffer.MarkUsage(copies[0].dst_offset, copies[0].size);
    if constexpr (!IS_OPENGL) {
        // Query values queued into the old copy (PendingGpuData) move with its bytes: the new
        // copy holds them until a fence after this copy (conservative: the current tick).
        if (overlap.HasPendingTransfer(0, overlap.SizeBytes(), Buffer::PendingGpuData)) {
            new_buffer.MarkPendingTransfer(copies[0].dst_offset, copies[0].size,
                                           Buffer::PendingGpuData | Buffer::PendingInMain);
        }
    }
    Nx2Perf::UploadSiteScope upload_site{Nx2Perf::UploadSite::OverlapJoin};
    Nx2Perf::Add(Nx2Perf::Counter::CcJoinBytes, overlap.SizeBytes()); // copycensus
    runtime.CopyBuffer(new_buffer, overlap, copies, true, Nx2Perf::BreakReason::Upload);
    if constexpr (!IS_OPENGL) CohBook::Feed::BufferJoined(reinterpret_cast<u64>(new_buffer.Handle()), reinterpret_cast<u64>(overlap.Handle()));
#ifdef YUZU_LEGACY
    if (immediately_free && !runtime.Finish()) [[unlikely]] {
        return;
    }
#endif
    DeleteBuffer(overlap_id, true);
}

template <class P>
BufferId BufferCache<P>::CreateBuffer(DAddr device_addr, u32 wanted_size,
                                      bool sparse_compatible) {
    // Address 0 (before alignment) is a host allocation (inline indices): no overlaps, page
    // table entries, downloads or CPU marks over guest pages 0..size.
    const bool host_only = device_addr == 0;
    DAddr device_addr_end = Common::AlignUp(device_addr + wanted_size, CACHING_PAGESIZE);
    device_addr = Common::AlignDown(device_addr, CACHING_PAGESIZE);
    wanted_size = static_cast<u32>(device_addr_end - device_addr);
    const OverlapResult overlap = host_only
                                      ? OverlapResult{.begin = device_addr, .end = device_addr_end}
                                      : ResolveOverlaps(device_addr, wanted_size);
    const u32 size = static_cast<u32>(overlap.end - overlap.begin);
    const BufferId new_buffer_id =
        slot_buffers.insert(runtime, overlap.begin, size, sparse_compatible);
    auto& new_buffer = slot_buffers[new_buffer_id];
    if (host_only) {
        EntryCheck::Excluded(reinterpret_cast<u64>(new_buffer.Handle()), EntryCheck::Why::Staging, false);
    } else {
        CohBook::Feed::Entered(CohBook::Feed::What::Buffer, reinterpret_cast<u64>(new_buffer.Handle()), overlap.begin, overlap.begin + size);
        if constexpr (!IS_OPENGL) {
            new_buffer.book_view = CohBook::Feed::ViewOf(reinterpret_cast<u64>(new_buffer.Handle()));
        }
    }
    if (host_only) {
        new_buffer.MarkHostOnly();
    }
    const size_t size_bytes = new_buffer.SizeBytes();
    bool cleared = false;
    if constexpr (!IS_OPENGL) {
        // Nothing can use a brand-new buffer yet: the CPU clears it, without a fill that breaks
        // the render pass and a use that keeps CPU uploads off it until the GPU ran it.
        const std::span<u8> mapped = new_buffer.HostWriteMemory();
        if (mapped.size() >= size_bytes && size_bytes <= 64_MiB) {
            std::memset(mapped.data(), 0, size_bytes);
            Nx2Perf::Add(Nx2Perf::Counter::ClearDirect);
            cleared = true;
        }
    }
    if (!cleared) {
        runtime.ClearBuffer(new_buffer, 0, size_bytes, 0, Nx2Perf::BreakReason::Clear);
        new_buffer.MarkUsage(0, size_bytes);
    }
    for (const BufferId overlap_id : overlap.ids) {
        JoinOverlap(new_buffer_id, overlap_id, !overlap.has_stream_leap);
    }
    Register(new_buffer_id);
    TouchBuffer(new_buffer, new_buffer_id);
    return new_buffer_id;
}

template <class P>
void BufferCache<P>::Register(BufferId buffer_id) {
    ChangeRegister<true>(buffer_id);
}

template <class P>
void BufferCache<P>::Unregister(BufferId buffer_id) {
    ChangeRegister<false>(buffer_id);
}

template <class P>
template <bool insert>
void BufferCache<P>::ChangeRegister(BufferId buffer_id) {
    Buffer& buffer = slot_buffers[buffer_id];
    const auto size = buffer.SizeBytes();
    if (insert) {
        buffer_bytes += Common::AlignUp(size, 1024);
        total_used_memory += Common::AlignUp(size, 1024);
        buffer.setLRUID(lru_cache.Insert(buffer_id, frame_tick));
    } else {
        buffer_bytes -= Common::AlignUp(size, 1024);
        total_used_memory -= Common::AlignUp(size, 1024);
        lru_cache.Free(buffer.getLRUID());
    }
    if (buffer.IsHostOnly()) {
        return; // no guest pages
    }
    const DAddr device_addr_begin = buffer.CpuAddr();
    const DAddr device_addr_end = device_addr_begin + size;
    const u64 page_begin = device_addr_begin / CACHING_PAGESIZE;
    const u64 page_end = Common::DivCeil(device_addr_end, CACHING_PAGESIZE);
    for (u64 page = page_begin; page != page_end; ++page) {
        if constexpr (insert) {
            page_table[page] = buffer_id;
        } else {
            page_table[page] = BufferId{};
        }
    }
}

template <class P>
void BufferCache<P>::TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept {
    if (buffer_id != NULL_BUFFER_ID) {
        lru_cache.Touch(buffer.getLRUID(), frame_tick);
    }
}

/// The bytes of a buffer copy, if nothing recorded can still write them; else null.
template <class P>
const u8* BufferCache<P>::BookIdleBytes(u64 handle, DAddr device, u64 size) {
    Buffer* const buffer = BookBuffer(handle, device);
    using CohBook::Feed::WhyBusy;
    const auto busy = [](WhyBusy why) { return CohBook::Feed::Busy(why), static_cast<const u8*>(nullptr); };
    if (!buffer) return busy(WhyBusy::Unmapped);
    if (HeldWords::In(device, size)) return busy(WhyBusy::Held); // (a held word may be in the copy already: it would be told early)
    if constexpr (requires { buffer->HostReadbackMemory(); }) {
        const u64 offset = device - buffer->CpuAddr();
        const std::span<const u8> mapped = buffer->HostReadbackMemory();
        const u64 tick = ReadbackTick(*buffer, device, size);
        if (mapped.size() < offset + size) return busy(WhyBusy::Unmapped);
        if (tick != 0 && !runtime.IsFree(tick)) return busy(WhyBusy::InUse);
        if (buffer->HasPendingTransfer(offset, size)) return busy(WhyBusy::Transfer);
        return mapped.data() + offset;
    }
    return busy(WhyBusy::Unmapped);
}
/// M: these device pages are about to lose their memory. What only a copy has is saved.
template <class P>
void BufferCache<P>::BookLeaves(DAddr device, u64 size) {
    ForEachBufferInRange(device, size, [&](BufferId, Buffer& buffer) {
        CohBook::Feed::Leaving(reinterpret_cast<u64>(buffer.Handle()), nullptr, true, [this](u64 at, u64 bytes, s32 delta) { device_memory.UpdatePagesCachedCount(at, bytes, delta); },
                               [this](u64 at, u64 bytes, Common::PageGate::Debt& debt) { device_memory.TakeDebt(at, bytes, debt); });
    });
}
/// Whether the tracker, or the book, says that memory has not the newest bytes there: whoever reads memory itself asks this.
template <class P>
bool BufferCache<P>::MemoryLacks(DAddr device_addr, u64 size) {
    return size != 0 && !CohBook::Feed::MemoryHas(device_addr, device_addr + size);
}

/// The book says what the buffer copy lacks and memory has (T); it goes up by the ways of every upload. What an image has newer comes at the
/// operation's door. True: nothing was to be uploaded into the main command buffer.
template <class P>
bool BufferCache<P>::CopyFromWindow(Buffer& buffer, DAddr device_addr, u64 size) {
    auto& direct = runtime.Direct();
    typename std::remove_reference_t<decltype(direct)>::Fallback why{};
    if (!DirectAllowed()) return false;
    const auto slice = direct.Resolve(device_addr, size, false, why);
    // The lease keeps the game's next store out until the copy is through. It is refused where memory does not have all of the bytes.
    if (!slice || !direct.NoteGpuAccess(device_addr, size, slice->host, false, true, std::remove_reference_t<decltype(direct)>::LeaseOrigin::Snapshot)) return false;
    const u64 offset = device_addr - buffer.CpuAddr();
    direct.RecordCopyFromSlice(*slice, size, buffer, offset);
    // A later upload of these bytes must not go ahead of it.
    buffer.MarkPendingTransfer(offset, size, Buffer::PendingUpload | Buffer::PendingInMain);
    return true;
}

template <class P>
bool BufferCache<P>::SynchronizeForBook(Buffer& buffer, DAddr device_addr, u32 size) {
    if (size == 0 || buffer.IsHostOnly()) return true;
#ifdef NX2_COH_DIAG
    // Snapshot the whole request *before* DemoteFor and TakeMemory. The actual upload
    // pieces below come from memory by definition (Book::Take(..., memory_only=true)).
    const u64 sample = Nx2Perf::upload_site == Nx2Perf::UploadSite::Index
                           ? Core::g_nx2_present_count.load(std::memory_order_relaxed) : 0;
    const bool observe = sample >= 600 && sample % 600 < 3;
    u64 generation{}, other{};
    bool memory{}, demoted{}, hot{}, any{}, multi{};
    if (observe) {
        generation = device_memory.MappingGeneration();
        memory = CohBook::Feed::MemoryListed(device_addr, device_addr + size, &other);
        demoted = Nx2Direct::Pages::DemotedIn(device_addr, size);
        any = Nx2Direct::Pages::AnyIn(device_addr, size);
        hot = runtime.Direct().CpuHotIn(device_addr, size);
        multi = device_memory.AnyBackingMultiMapped(device_addr, size);
    }
#endif
    if (Nx2Direct::Enabled() && Nx2Direct::Pages::AnyIn(device_addr, size)) {
        // Pages that stay open to the game cannot be held: they become ordinary ones, once the chip's own writes into them are through.
        NoteHandoffPending(device_addr, size, "the book's sync");
        Nx2Direct::Pages::DemoteFor(device_addr, size, "sync for the book", 0, Nx2Direct::Pages::Source::WriterSync);
        Nx2Perf::Add(Nx2Perf::Counter::DirectDemotes);
    }
    upload_copies.clear();
    u64 total = 0, largest = 0;
    const auto upload = [&](u64 device, u64 bytes) {
        upload_copies.push_back({.src_offset = total, .dst_offset = device - buffer.CpuAddr(), .size = bytes});
        total += bytes;
        largest = (std::max)(largest, bytes);
    };
    auto& direct = runtime.Direct();
    // 3.7i B: bytes the chip is still writing through a window go by the chip, behind that write. The rest is read here.
    boost::container::small_vector<std::pair<DAddr, DAddr>, 4> by_chip;
    CohBook::Feed::TakeMemory(reinterpret_cast<u64>(buffer.Handle()), device_addr, device_addr + size, [&](u64 device, u64 bytes) {
        const u64 end = device + bytes;
        for (const auto& [lo, hi] : direct.PendingWritesIn(device, bytes)) {
            if (device < lo) upload(device, lo - device);
            by_chip.emplace_back(lo, hi);
            device = hi;
        }
        if (device < end) upload(device, end - device);
    }, [&](u64 device, u64 bytes) {
        const auto offset = device - buffer.CpuAddr();
        return !buffer.IsRangeBusy(offset, bytes) && !buffer.HasPendingTransfer(offset, bytes) && !direct.WritePending(device, bytes);
    });
    if (total == 0 && by_chip.empty()) return true;
    const u64 pass = runtime.BookPass();
    for (const auto& [lo, hi] : by_chip) {
        if (!CopyFromWindow(buffer, lo, hi - lo)) upload(lo, hi - lo); // (it waits for the write)
    }
#ifdef NX2_COH_DIAG
    if (observe) {
        u64 pending = 0;
        for (const auto& [lo, hi] : by_chip) pending += hi - lo;
        const u64 op = Coh::g_op.gen;
        LOG_INFO(HW_GPU, "idx_observe I p={} op={} map={} endmap={} tick={} buffer={} addr={} bytes={} mem={} other={} demoted={} direct={} hot={} multi={} pending={} cpu={} pieces={}",
                 sample, op, generation, device_memory.MappingGeneration(), runtime.CurrentTick(),
                 reinterpret_cast<u64>(buffer.Handle()), device_addr, size, u32(memory), other,
                 u32(demoted), u32(any), u32(hot), u32(multi), pending, total, upload_copies.size());
        size_t ordinal = 0;
        for (const BufferCopy& copy : upload_copies) {
            LOG_INFO(HW_GPU, "idx_observe U p={} op={} i={} addr={} bytes={}", sample, op,
                     ordinal++, buffer.CpuAddr() + copy.dst_offset, copy.size);
        }
    }
#endif
    if (total != 0 && UploadMemory(buffer, total, largest, std::span<BufferCopy>{upload_copies.data(), upload_copies.size()})) any_buffer_uploaded = true;
    CohBook::Feed::BufferUpload(true, pass, runtime.BookPass());
    return false;
}

template <class P>
bool BufferCache<P>::SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size) {
    return SynchronizeForBook(buffer, device_addr, size);
}

template <class P>
bool BufferCache<P>::UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                                  std::span<BufferCopy> copies) {
    Nx2Perf::Add(Nx2Perf::Counter::Uploads);
    Nx2Perf::Add(Nx2Perf::Counter::UploadBytes, total_size_bytes);
    Nx2Perf::AddUploadSiteBytes(total_size_bytes); // copycensus
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcUploadNs, Nx2Perf::enabled};
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        return MappedUploadMemory(buffer, total_size_bytes, copies);
    } else {
        ImmediateUploadMemory(buffer, largest_copy, copies);
        return true;
    }
}

template <class P>
void BufferCache<P>::ImmediateUploadMemory([[maybe_unused]] Buffer& buffer,
                                           [[maybe_unused]] u64 largest_copy,
                                           [[maybe_unused]] std::span<const BufferCopy> copies) {
    if constexpr (!USE_MEMORY_MAPS_FOR_UPLOADS) {
        std::span<u8> immediate_buffer;
        for (const BufferCopy& copy : copies) {
            std::span<const u8> upload_span;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            if (IsRangeGranular(device_addr, copy.size)) {
                Common::Nx2Direct::BeforeGuestRead(device_addr, copy.size);
                auto* const ptr = device_memory.GetPointer<u8>(device_addr);
                if (ptr != nullptr) {
                    upload_span = std::span(ptr, copy.size);
                }
            } else {
                if (immediate_buffer.empty()) {
                    immediate_buffer = ImmediateBuffer(largest_copy);
                }
                device_memory.ReadBlockUnsafe(device_addr, immediate_buffer.data(), copy.size);
                upload_span = immediate_buffer.subspan(0, copy.size);
            }
            buffer.ImmediateUpload(copy.dst_offset, upload_span);
        }
    }
}

template <class P>
u8* BufferCache<P>::DirectWritePointer(Buffer& buffer, std::span<const BufferCopy> copies) {
    // The CPU may write the ranges straight into the mapped buffer when no GPU work recorded or
    // in flight touches them: no use (MarkUsage, kept until the GPU ran the last one) and no
    // transfer still to write them. The writes are coherent and land before the vkQueueSubmit of
    // any later command reading them. GPU-written ranges never get here: uploads skip them.
    // Grouped array captures (RasterizerVulkan::CaptureNativeArrayGrouped) rely on this for correctness: a
    // snapshot copied ahead from a cache buffer marks its range used (MarkUsage), and the
    // IsRangeBusy check below keeps a CPU write from changing the bytes before that copy ran.
    if constexpr (IS_OPENGL) {
        return nullptr;
    } else {
        const std::span<u8> mapped = buffer.HostWriteMemory();
        if (mapped.empty()) {
            Nx2Perf::Add(Nx2Perf::Counter::DirectRejectNotMapped);
            return nullptr;
        }
        if (runtime.IsFree(buffer.LastUsageTick())) {
            buffer.ResetUsageTracking();
        }
        // Every use counts (IsRangeBusy, RangeUseTick with writes_only false): reads, and writes
        // of storage and transform feedback bindings, which may_write does not track.
        bool stale_bitmap = false;
        for (const BufferCopy& copy : copies) {
            if (!buffer.IsRangeBusy(copy.dst_offset, copy.size)) {
                stale_bitmap = stale_bitmap || (Nx2Perf::enabled &&
                                                buffer.IsRegionUsed(copy.dst_offset, copy.size));
                continue;
            }
            Nx2Perf::Add(Nx2Perf::Counter::DirectRejectInUse);
            if (Nx2Perf::enabled) {
                using Nx2Perf::Counter;
                const u64 recorded =
                    runtime.RecordedTick(buffer.RangeUseTick(copy.dst_offset, copy.size, false));
                Nx2Perf::Add(recorded < runtime.CurrentTick() ? Counter::DirectRejectInflight
                             : runtime.SubmitOwed()           ? Counter::DirectRejectCurOwed
                                                              : Counter::DirectRejectCur);
            }
            return nullptr;
        }
        for (const BufferCopy& copy : copies) {
            if (buffer.HasPendingTransfer(copy.dst_offset, copy.size)) {
                Nx2Perf::Add(Nx2Perf::Counter::DirectRejectPendingTransfer);
                return nullptr;
            }
        }
        return mapped.data();
    }
}

template <class P>
std::optional<typename BufferCache<P>::Async_Buffer> BufferCache<P>::TryShadowBinding(
    BufferId buffer_id, DAddr device_addr, u32 size, bool is_written, bool is_compute,
    bool& synced, bool marked) {
    // A read-only binding the guest CPU wrote while the GPU still uses (or will still write) the
    // cached copy needs a GPU copy, and a render pass break, to sync. A snapshot of the guest bytes
    // in the upload ring is bound instead, like small uniform buffers are. The cached range stays
    // CPU-dirty and syncs once it is idle. Ring slices live until the GPU ran their command buffer.
    // `synced` tells the caller SynchronizeBuffer would change nothing: the page pass here then
    // replaces its pass.
    synced = false;
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        // Perf mode: the refusal, for the sync upload it leaves (Nx2Perf::UploadBreak).
        const auto refuse = [&](Nx2Perf::UploadBreakWhy why) {
            if (Nx2Perf::enabled) {
                Nx2Perf::shadow_refusal = {.addr = device_addr, .size = size, .why = why};
            }
        };
        if (Nx2Perf::enabled) {
            Nx2Perf::shadow_refusal = {};
        }
        if (buffer_id == NULL_BUFFER_ID || size == 0) {
            return std::nullopt;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const u32 offset = buffer.Offset(device_addr);
        if (runtime.IsFree(buffer.LastUsageTick())) {
            buffer.ResetUsageTracking();
        }
        // The book before the busy test: a range that lacks nothing is not synchronized.
        // `marked`: the same bind has asked it for this very range (GeometryFromWindow). What is lost since is found where a loss behind this line is: at the operation's door.
        bool early_clean = marked;
        if constexpr (CohBook::Counting) {
            if (early_clean) CohBook::Feed::BindingMarkedBefore();
        }
        early_clean = early_clean || CohBook::Feed::BindingMarked(buffer.book_view, reinterpret_cast<u64>(buffer.Handle()), device_addr, device_addr + size, runtime.UseStamp()); // (then SynchronizeForBook would load nothing)
        if (early_clean) {
            synced = true;
            return std::nullopt;
        }
        // Every use counts (IsRangeBusy): storage and transform feedback writers lack may_write.
        // Grouped array captures (RasterizerVulkan::CaptureNativeArrayGrouped) rely on it too: a snapshot copied
        // ahead marks its range used (MarkUsage) so the sync below does not go around it.
        if (!buffer.IsRangeBusy(offset, size) && !buffer.HasPendingTransfer(offset, size)) {
            return std::nullopt; // A direct write or the upload command buffer syncs it, no break
        }
        if (is_written) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectWritten);
            refuse(Nx2Perf::UploadBreakWhy::NotReadOnly);
            return std::nullopt;
        }
        if (size > UMA_SHADOW_MAX_BYTES) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectTooBig);
            refuse(Nx2Perf::UploadBreakWhy::TooLarge);
            return std::nullopt;
        }
        // GPU-written bytes exist only in the cached copy, as do queued query values.
        // Dispatch already ends the pass. Let the usual upload take an available pass slot first.
        if (is_compute || !runtime.BookPass()) return std::nullopt;
        const std::array copies{BufferCopy{.dst_offset = offset, .size = size}};
        if (runtime.BookAtDoor().slot && runtime.UploadSlotAllowed(buffer, copies)) return std::nullopt;
        if (!CohBook::Feed::SnapshotFromMemory(reinterpret_cast<u64>(buffer.Handle()), device_addr, device_addr + size))
            return std::nullopt;
        if (buffer.HasPendingTransfer(offset, size, Buffer::PendingGpuData)) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectGpuPending);
            refuse(Nx2Perf::UploadBreakWhy::GpuWritten);
            return std::nullopt;
        }
        // Nor may this draw or dispatch write the range through another binding (bound later, so
        // not GPU-modified yet): the shader would not see its own writes.
        bool aliases_written = false;
        const auto scan = [&](u64 mask, const auto& bindings) {
            ForEachEnabledBit(mask, [&](u32 index) {
                const auto& other = bindings[index];
                aliases_written |= other.size != 0 && other.device_addr < device_addr + size &&
                                   device_addr < other.device_addr + other.size;
                if (!aliases_written && other.size) {
                    aliases_written = other.direct || other.segment_count || !other.buffer_id || other.buffer_id == NULL_BUFFER_ID ||
                        CohBook::Feed::SnapshotConflict(reinterpret_cast<u64>(buffer.Handle()), device_addr, device_addr + size,
                            reinterpret_cast<u64>(slot_buffers[other.buffer_id].Handle()), other.device_addr, other.device_addr + other.size);
                }
            });
        };
        if (is_compute) {
            scan(channel_state->enabled_compute_storage_buffers &
                     channel_state->written_compute_storage_buffers,
                 channel_state->compute_storage_buffers);
            scan(channel_state->enabled_compute_texture_buffers &
                     channel_state->written_compute_texture_buffers,
                 channel_state->compute_texture_buffers);
        } else {
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                scan(channel_state->enabled_storage_buffers[stage] &
                         channel_state->written_storage_buffers[stage],
                     channel_state->storage_buffers[stage]);
                scan(channel_state->enabled_texture_buffers[stage] &
                         channel_state->written_texture_buffers[stage],
                     channel_state->texture_buffers[stage]);
            }
        }
        if (aliases_written) {
            Nx2Perf::Add(Nx2Perf::Counter::ShadowRejectWritten);
            refuse(Nx2Perf::UploadBreakWhy::NotReadOnly);
            return std::nullopt;
        }
        // Bound before in this command buffer: only what the cached copy lacked then can have changed
        // without the book being told. A held word is in no memory yet: then all is read.
        const u64 handle = reinterpret_cast<u64>(buffer.Handle());
        Common::Nx2Direct::BeforeGuestRead(device_addr, size);
        const bool plain = !HeldWords::In(device_addr, size);
        if (const auto* const kept = plain ? runtime.KeptShadow(device_addr, size) : nullptr) {
            const bool stands = CohBook::Feed::SnapshotStands(kept->proof, handle);
            const bool same = stands && SameInMemory(device_addr, kept->ref.mapped_span, kept->proof.lacked);
#ifdef NX2_COH_DIAG
            CohBook::Feed::CountSnapshot(kept->proof, stands, same, size);
            static constexpr std::array<std::pair<u32, u32>, 1> whole{{{0U, UMA_SHADOW_MAX_BYTES}}};
            static u32 asked = 0, wrong = 0; // (finds a store nobody was told of only if it goes on: no line does not exclude a single one)
            if (same && ++asked % 64 == 0 && !SameInMemory(device_addr, kept->ref.mapped_span, whole) &&
                CohBook::Feed::SnapshotStands(kept->proof, handle) && wrong++ < 8) {
                LOG_ERROR(HW_GPU, "coh_book SNAPSHOT_WRONG {:#x}+{:#x}: other bytes, and nobody was told", device_addr, size);
            }
#endif
            if (same) {
                CohBook::Feed::BufferSnapshot();
                return kept->ref;
            }
        }
        if (plain) CohBook::Feed::ProveSnapshot(handle, device_addr, device_addr + size, snapshot_proof);
        else snapshot_proof.name = 0;
        std::span<const u8> bytes;
        if (device_memory.GetPointer<u8>(device_addr) != nullptr) {
            bytes = ImmediateBufferWithData(device_addr, size);
        } else {
            const std::span<u8> scratch = ImmediateBuffer(size);
            device_memory.ReadBlockUnsafe(device_addr, scratch.data(), size);
            bytes = scratch;
        }
        CohBook::Feed::BufferSnapshot();
        return runtime.ShadowUpload(bytes, device_addr, snapshot_proof);
    }
}

template <class P>
bool BufferCache<P>::SameInMemory(DAddr device_addr, std::span<const u8> bytes,
                                  std::span<const std::pair<u32, u32>> parts) {
    for (const auto& [first, last] : parts) {
        for (size_t at = first, end = (std::min<size_t>)(last, bytes.size()), size; at < end; at += size) {
            const DAddr device = device_addr + at;
            size = (std::min<size_t>)(end - at, Core::DEVICE_PAGESIZE - (device & Core::DEVICE_PAGEMASK));
            const u8* const memory = device_memory.GetPointer<u8>(device);
            if (!memory || !SameSnapshot(memory, bytes.data() + at, size)) return false;
        }
    }
    return true;
}

template <class P>
bool BufferCache<P>::MappedUploadMemory([[maybe_unused]] Buffer& buffer,
                                        [[maybe_unused]] u64 total_size_bytes,
                                        [[maybe_unused]] std::span<BufferCopy> copies) {
    if constexpr (USE_MEMORY_MAPS) {
        if (u8* const mapped = DirectWritePointer(buffer, copies)) {
            for (const BufferCopy& copy : copies) {
                device_memory.ReadBlockUnsafe(buffer.CpuAddr() + copy.dst_offset,
                                              mapped + copy.dst_offset, copy.size);
            }
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirect);
            Nx2Perf::Add(Nx2Perf::Counter::UploadDirectBytes, total_size_bytes);
            return false;
        }
        // The reads below may submit (a pending direct write to the bytes): the staging buffer
        // stays taken until its copy is recorded (Scheduler::RecordedTick), also where no draw,
        // dispatch or copy has a record window open.
        if constexpr (!IS_OPENGL) {
            runtime.OpenRecordWindow();
        }
        SCOPE_EXIT {
            if constexpr (!IS_OPENGL) {
                runtime.CloseRecordWindow();
            }
        };
        auto upload_staging = runtime.UploadStagingBuffer(total_size_bytes);
        const std::span<u8> staging_pointer = upload_staging.mapped_span;
        for (BufferCopy& copy : copies) {
            u8* const src_pointer = staging_pointer.data() + copy.src_offset;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            device_memory.ReadBlockUnsafe(device_addr, src_pointer, copy.size);
            // Apply the staging offset
            copy.src_offset += upload_staging.offset;
        }
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        // Perf mode: a pass end for this sync upload, with the shadow refusal over its range.
        Nx2Perf::UploadBreakNote note{.why = Nx2Perf::UploadBreakWhy::NoShadow};
        if (Nx2Perf::enabled && !copies.empty()) {
            note.addr = buffer.CpuAddr() + copies.front().dst_offset;
            for (const BufferCopy& copy : copies) {
                note.why = Nx2Perf::ShadowRefusalFor(buffer.CpuAddr() + copy.dst_offset, copy.size);
                if (note.why != Nx2Perf::UploadBreakWhy::NoShadow) {
                    break;
                }
            }
        }
        const Nx2Perf::UploadBreakScope break_note{note};
        const bool reordered = runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true,
                                                  Nx2Perf::BreakReason::Upload, can_reorder);
        if constexpr (!IS_OPENGL) {
            const u8 kind = reordered ? Buffer::PendingUpload
                                      : Buffer::PendingUpload | Buffer::PendingInMain;
            for (const BufferCopy& copy : copies) {
                buffer.MarkPendingTransfer(copy.dst_offset, copy.size, kind);
            }
            // EDEN_NX2_RP_KEEP_UPLOAD: the pass slot's copies have their own post-copy barrier
            // (no PostCopyBarrier, which would end the pass).
            if (runtime.TakeUploadInSlot()) {
                return false;
            }
        }
        return !reordered;
    }
    return true;
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer) {
    DownloadBufferMemory(buffer, buffer.CpuAddr(), buffer.SizeBytes());
}

template <class P>
void BufferCache<P>::DownloadBuffersMemory(std::span<const BufferId> buffer_ids) {
    Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::Buffer}; // back_wait_buffer_*
    struct Download {
        BufferId buffer_id;
        BufferCopy copy;
        BookLanding::Ticket ticket{};
    };
    std::vector<Download> downloads;
    u64 total_size_bytes = 0;
    for (const BufferId buffer_id : buffer_ids) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsHostOnly()) {
            continue; // its bytes are no guest memory's
        }
        const DAddr buffer_addr = buffer.CpuAddr();
        // What memory lacks and this copy has, by the book.
        CohBook::Feed::OnlyInBuffer(reinterpret_cast<u64>(buffer.Handle()), buffer_addr, buffer_addr + buffer.SizeBytes(), [&](u64 device, u64 bytes) {
            downloads.push_back({buffer_id, BufferCopy{.src_offset = device - buffer_addr, .dst_offset = total_size_bytes, .size = bytes}});
            total_size_bytes += Common::AlignUp(bytes, 64);
        });
    }
    if (total_size_bytes == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSync); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSyncBytes, total_size_bytes);
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcBufDlSyncNs, Nx2Perf::enabled};
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
    Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbBufferDownload};
    for (Download& download : downloads) {
        download.copy.dst_offset += download_staging.offset;
        Buffer& buffer = slot_buffers[download.buffer_id];
        const DAddr begin = buffer.CpuAddr() + download.copy.src_offset;
        download.ticket = BookLanding::CaptureTicket(BookLanding::Path::BufferSync, 0, begin,
                                                begin + download.copy.size);
        buffer.MarkUsage(download.copy.src_offset, download.copy.size);
        runtime.CopyBuffer(download_staging.buffer, buffer, std::span{&download.copy, 1}, true,
                           Nx2Perf::BreakReason::Readback);
    }
    if (!runtime.Finish()) [[unlikely]] {
        return;
    }
    Nx2Perf::Readback(Nx2Perf::readback_site, Nx2Perf::ReadbackWait::Flush);
    const u8* const mapped_memory = download_staging.mapped_span.data();
    for (const Download& download : downloads) {
        const DAddr device_addr = slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
        WriteBackDownload(
            device_addr, mapped_memory + (download.copy.dst_offset - download_staging.offset),
            download.copy.size, download.ticket);
    }
}

template <class P>
void BufferCache<P>::CollectDownloadRanges(DAddr buffer_addr, DAddr query_addr, u64 query_size,
                                           boost::container::small_vector<BufferCopy, 1>& copies,
                                           u64& total_size_bytes, u64& largest_copy) {
    const BufferId id = page_table[buffer_addr / CACHING_PAGESIZE];
    if (!id) return;
    CohBook::Feed::OnlyInBuffer(reinterpret_cast<u64>(slot_buffers[id].Handle()), query_addr, query_addr + query_size, [&](u64 device, u64 bytes) {
        copies.push_back({.src_offset = device - buffer_addr, .dst_offset = total_size_bytes, .size = bytes});
        total_size_bytes += Common::AlignUp(bytes, 64);
        largest_copy = (std::max)(largest_copy, bytes);
    });
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer, DAddr device_addr, u64 size) {
    if (buffer.IsHostOnly()) {
        return; // its bytes are no guest memory's
    }
    Nx2Perf::HostWaitClassScope wait_class{Nx2Perf::HostWaitClass::Buffer}; // back_wait_buffer_*
    boost::container::small_vector<BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    const auto collect = [&](DAddr query_addr, u64 query_size) {
        CollectDownloadRanges(buffer.CpuAddr(), query_addr, query_size, copies, total_size_bytes, largest_copy);
    };
    // Whole 4 KiB pages are downloaded: every GPU-written byte of the pages the range
    // touches. Those are the bytes whose producing work the readback waits for.
    const DAddr buffer_begin = buffer.CpuAddr();
    const DAddr buffer_end = buffer.CpuAddr() + buffer.SizeBytes();
    const auto [demand_begin, demand_end] =
        DownloadDemand(buffer_begin, buffer_end, device_addr, size);
    // This buffer's part of the request only: a request over several buffers reaches each of
    // them (DownloadMemory), and the offsets below are this buffer's
    collect(demand_begin, demand_end - demand_begin);
    if constexpr (requires { runtime.ReadBufferMapped(buffer, u64{}, DAddr{}, u64{}); }) {
        if (total_size_bytes != 0 && !buffer.HostReadbackMemory().empty()) {
            // Indirect command records share pages: download nearby GPU-dirty pages with this
            // one, but only those whose GPU work has finished, so the wait stays the demanded
            // range's own. The exact dirty ranges exclude bytes overwritten by the CPU.
            static const u64 window = [] {
                const char* value = std::getenv("EDEN_NX2_READBACK_PREFETCH_KIB");
                const u64 kib = value != nullptr ? std::strtoull(value, nullptr, 10) : 64;
                return kib >= 4 && kib <= 1024 && std::has_single_bit(kib) ? kib * 1024
                                                                          : u64{64 * 1024};
            }();
            const DAddr begin = (std::max)(buffer_begin, Common::AlignDown(device_addr, window));
            const DAddr end = (std::min)(buffer_end, Common::AlignUp(device_addr + size, window));
            runtime.RefreshGpuTick();
            for (DAddr page = begin; page < end; page += Core::DEVICE_PAGESIZE) {
                if (page >= demand_begin && page < demand_end) {
                    continue;
                }
                const u64 page_size = (std::min)(end - page, u64{Core::DEVICE_PAGESIZE});
                if (!IsRegionGpuModified(page, page_size)) {
                    continue;
                }
                if (runtime.IsFree(ReadbackTick(buffer, page, page_size))) {
                    collect(page, page_size);
                    Nx2Perf::Add(Nx2Perf::Counter::RbPrefetchPages);
                } else {
                    Nx2Perf::Add(Nx2Perf::Counter::RbPrefetchSkipped);
                }
            }
        }
    }
    if (total_size_bytes == 0) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSync); // copycensus
    Nx2Perf::Add(Nx2Perf::Counter::CcBufDlSyncBytes, total_size_bytes);
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcBufDlSyncNs, Nx2Perf::enabled};

    // Freeze before the first wait; the staging offset can change, the order cannot.
    const BookLanding::BufferTickets tickets{buffer.CpuAddr(), {copies.data(), copies.size()}};
    if constexpr (USE_MEMORY_MAPS) {
        if constexpr (requires { runtime.ReadBufferMapped(buffer, u64{}, DAddr{}, u64{}); }) {
            const u64 tick = ReadbackTick(buffer, demand_begin, demand_end - demand_begin);
            runtime.RefreshGpuTick();
            NoteReadbackRange(demand_begin, demand_end, !runtime.IsFree(tick));
            if (const auto mapped =
                    runtime.ReadBufferMapped(buffer, tick, device_addr, size);
                !mapped.empty()) {
                for (const BufferCopy& copy : copies) {
                    WriteBackDownload(buffer.CpuAddr() + copy.src_offset,
                                      mapped.data() + copy.src_offset, copy.size, tickets[copy]);
                }
                return;
            }
        }
        auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
        const u8* const mapped_memory = download_staging.mapped_span.data();
        const std::span<BufferCopy> copies_span(copies.data(), copies.data() + copies.size());
        for (BufferCopy& copy : copies) {
            // Modify copies to have the staging offset in mind
            copy.dst_offset += download_staging.offset;
            buffer.MarkUsage(copy.src_offset, copy.size);
        }
        Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteRbBufferDownload};
        runtime.CopyBuffer(download_staging.buffer, buffer, copies_span, true, Nx2Perf::BreakReason::Readback);
        if constexpr (!IS_OPENGL) {
            NoteReadbackRange(demand_begin, demand_end, true);
        }
        if (!runtime.Finish()) [[unlikely]] {
            return;
        }
        Nx2Perf::Readback(Nx2Perf::readback_site, Nx2Perf::ReadbackWait::Flush);
        for (const BufferCopy& copy : copies) {
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            // Undo the modified offset
            const u64 dst_offset = copy.dst_offset - download_staging.offset;
            const u8* copy_mapped_memory = mapped_memory + dst_offset;
            WriteBackDownload(copy_device_addr, copy_mapped_memory, copy.size, tickets[copy]);
        }
    } else {
        const std::span<u8> immediate_buffer = ImmediateBuffer(largest_copy);
        for (const BufferCopy& copy : copies) {
            buffer.ImmediateDownload(copy.src_offset, immediate_buffer.subspan(0, copy.size));
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            WriteBackDownload(copy_device_addr, immediate_buffer.data(), copy.size, tickets[copy]);
        }
    }
}

template <class P>
void BufferCache<P>::DeleteBuffer(BufferId buffer_id, bool do_not_mark) {
    if (inline_buffer_id == buffer_id) {
        inline_buffer_id = NULL_BUFFER_ID; // evicted: the next inline draw creates one
    }
    CohBook::Feed::Leaving(reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()), nullptr, true, [this](u64 device, u64 size, s32 delta) {
        device_memory.UpdatePagesCachedCount(device, size, delta);
    }, [this](u64 device, u64 size, Common::PageGate::Debt& debt) { device_memory.TakeDebt(device, size, debt); });
    CohBook::Feed::Left(reinterpret_cast<u64>(slot_buffers[buffer_id].Handle()));
    bool sparse_source = false;
    if constexpr (requires { runtime.OnBufferDeleted(slot_buffers[buffer_id]); }) {
        sparse_source = runtime.OnBufferDeleted(slot_buffers[buffer_id]);
    }
    const bool host_only = slot_buffers[buffer_id].IsHostOnly();
    if (!host_only) {
        read_trapped_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(),
                                     slot_buffers[buffer_id].SizeBytes());
        inval_trap_pages.Unmark(slot_buffers[buffer_id].CpuAddr(), slot_buffers[buffer_id].SizeBytes(),
                                [this](u64 page) {
                                    return read_trapped_ranges.Intersects(
                                        page, InvalSkip::PageFlags::PAGE_SIZE);
                                });
    }
    // Every channel keeps its own bindings, and a resolved uniform buffer id survives across its
    // draws (UpdateUniformBuffers resolves null ids only). A channel left out would bind whatever
    // buffer reuses the slot next, at the old address's offset. Each channel's own dirty flags
    // (the back mirror's, which this thread applies) re-resolve index and vertex buffers; the
    // others are resolved again by the update pass (has_deleted_buffers). Returns the bindings
    // cleared.
    const auto scrub = [&](BufferCacheChannelInfo& channel) {
        u64 cleared = 0;
        const auto scalar_replace = [&](Binding& binding) {
            if (binding.buffer_id == buffer_id) {
                binding.buffer_id = BufferId{};
                ++cleared;
            }
        };
        const auto replace = [&](auto& bindings) {
            std::ranges::for_each(bindings, scalar_replace);
        };
        auto& flags = channel.maxwell3d.dirty.flags;
        if (channel.index_buffer.buffer_id == buffer_id) {
            channel.index_buffer.buffer_id = BufferId{};
            flags[Dirty::IndexBuffer] = true;
            ++cleared;
        }
        for (u32 index = 0; index < channel.vertex_buffers.size(); index++) {
            auto& binding = channel.vertex_buffers[index];
            if (binding.buffer_id != buffer_id) {
                continue;
            }
            binding.buffer_id = BufferId{};
            // The host vertex slots are the bound channel's; a channel switch dirties them all.
            if (&channel == channel_state) {
                UpdateVertexBufferSlot(index, binding);
            }
            flags[Dirty::VertexBuffers] = true;
            flags[Dirty::VertexBuffer0 + index] = true;
            ++cleared;
        }
        std::ranges::for_each(channel.uniform_buffers, replace);
        std::ranges::for_each(channel.storage_buffers, replace);
        std::ranges::for_each(channel.texture_buffers, replace);
        replace(channel.transform_feedback_buffers);
        scalar_replace(channel.count_buffer_binding);
        scalar_replace(channel.indirect_buffer_binding);
        replace(channel.compute_uniform_buffers);
        replace(channel.compute_storage_buffers);
        replace(channel.compute_texture_buffers);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel.dirty_uniform_buffers.fill(~u32{0});
            channel.uniform_buffer_binding_sizes.fill({});
        }
        channel.has_deleted_buffers = true;
        return cleared;
    };
    scrub(*channel_state);
    u64 cleared_other = 0;
    for (const size_t channel_id : active_channel_ids) {
        if (&channel_storage[channel_id] != channel_state) {
            cleared_other += scrub(channel_storage[channel_id]);
        }
    }
    if (cleared_other != 0) {
        Nx2Perf::Add(Nx2Perf::Counter::BufferScrubOther, cleared_other);
    }

    Unregister(buffer_id);

    if constexpr (requires { runtime.RetireSparseSource(std::move(slot_buffers[buffer_id])); }) {
        if (sparse_source) {
            // Its memory is bound by a sparse alias: kept until the GPU passed the current tick.
            runtime.RetireSparseSource(std::move(slot_buffers[buffer_id]));
            slot_buffers.erase(buffer_id);
            return;
        }
    }
#ifdef YUZU_LEGACY
    if (!do_not_mark || !immediately_free)
#endif
        delayed_destruction_ring.Push(std::move(slot_buffers[buffer_id]));

    slot_buffers.erase(buffer_id);
}

template <class P>
std::optional<u32> BufferCache<P>::ComputeUniformWord(u32 index, u32 offset) {
    if (index >= NUM_COMPUTE_UNIFORM_BUFFERS || offset % sizeof(u32) != 0 ||
        ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0) {
        return std::nullopt;
    }
    const ComputeUniformView& view = compute_uniform_views[index];
    if (offset >= view.size || view.size - offset < sizeof(u32)) {
        return std::nullopt;
    }
    if (view.bytes == nullptr) {
        return std::nullopt;
    }
    if (view.cached) {
        // The synchronized cached buffer holds guest memory's bytes except the GPU-written ones
        // (the book: not downloaded yet) and queued GPU data such as query values.
        const DAddr addr = view.device_addr + offset;
        if (view.buffer_id == NULL_BUFFER_ID || IsRegionGpuModified(addr, sizeof(u32))) {
            return std::nullopt;
        }
        if (!UniformAgreed(index, offset, offset + sizeof(u32))) return std::nullopt;
        if constexpr (!IS_OPENGL) {
            Buffer& buffer = slot_buffers[view.buffer_id];
            if (buffer.HasPendingTransfer(buffer.Offset(addr), sizeof(u32),
                                          Buffer::PendingGpuData)) {
                return std::nullopt;
            }
        }
    }
    u32 value;
    std::memcpy(&value, view.bytes + offset, sizeof(value));
    return value;
}

template <class P>
std::array<std::optional<u32>, 4> BufferCache<P>::CurrentUniformWords(u32 stage, u32 index, u32 offset) {
    std::array<std::optional<u32>, 4> words;
    constexpr u32 Size = sizeof(u32) * 4;
    if (offset % sizeof(u32) == 0 && stage < NUM_STAGES && index < NUM_GRAPHICS_UNIFORM_BUFFERS &&
        ((channel_state->enabled_uniform_buffer_masks[stage] >> index) & 1) != 0) {
        const Binding& binding = channel_state->uniform_buffers[stage][index];
        const DAddr addr = binding.device_addr + offset;
        if (binding.device_addr != 0 && offset < binding.size && binding.size - offset >= Size &&
            addr / Core::DEVICE_PAGESIZE == (addr + Size - 1) / Core::DEVICE_PAGESIZE) {
            bool plain = !IsRegionGpuModified(addr, Size) && !HeldWords::In(addr, Size);
            if constexpr (!IS_OPENGL) {
                plain = plain && !(Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, Size));
                if (plain) {
                    ForEachBufferInRange(addr, Size, [&](BufferId, Buffer& buffer) {
                        plain &= buffer.CpuAddr() <= addr && addr + Size <= buffer.CpuAddr() + buffer.SizeBytes() &&
                                 !buffer.HasPendingTransfer(buffer.Offset(addr), Size, Buffer::PendingGpuData);
                    });
                }
            }
            if (const u8* const bytes = plain ? device_memory.GetPointer<u8>(addr) : nullptr) {
                std::array<u32, 4> values;
                std::memcpy(values.data(), bytes, Size);
                std::ranges::copy(values, words.begin());
                return words;
            }
        }
    }
    for (u32 i = 0; i < words.size(); ++i) {
        words[i] = CurrentUniformWord(stage, index, offset + i * static_cast<u32>(sizeof(u32)));
    }
    return words;
}

template <class P>
std::optional<u32> BufferCache<P>::CurrentUniformWord(u32 stage, u32 index, u32 offset) {
    if (offset % sizeof(u32) != 0) {
        return std::nullopt;
    }
    const bool compute = stage == StorageBindingSite::Compute;
    if (compute ? index >= NUM_COMPUTE_UNIFORM_BUFFERS ||
                      ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0
                : stage >= NUM_STAGES || index >= NUM_GRAPHICS_UNIFORM_BUFFERS ||
                      ((channel_state->enabled_uniform_buffer_masks[stage] >> index) & 1) == 0) {
        return std::nullopt;
    }
    // UpdateComputeUniformBuffers / UpdateUniformBuffers (stage by stage, before its storage
    // buffers) resolved them for this dispatch or draw.
    const Binding& binding = compute ? channel_state->compute_uniform_buffers[index]
                                     : channel_state->uniform_buffers[stage][index];
    if (binding.device_addr == 0 || offset >= binding.size || binding.size - offset < sizeof(u32)) {
        return std::nullopt;
    }
    return MemoryWord(binding.device_addr + offset);
}

template <class P>
std::optional<u32> BufferCache<P>::MemoryWord(DAddr addr) {
    // As ComputeUniformWord: guest memory, unless the GPU wrote the word (not downloaded yet, or
    // a direct write still pending) or the cache buffer holds queued GPU data there.
    if (IsRegionGpuModified(addr, sizeof(u32))) {
        return std::nullopt;
    }
    if constexpr (!IS_OPENGL) {
        if (Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, sizeof(u32))) {
            return std::nullopt;
        }
        // The cache buffers over the word now (the binding's buffer_id may be a stale one).
        bool gpu_pending = false;
        ForEachBufferInRange(addr, sizeof(u32), [&](BufferId, Buffer& buffer) {
            gpu_pending |= buffer.CpuAddr() <= addr &&
                           addr + sizeof(u32) <= buffer.CpuAddr() + buffer.SizeBytes() &&
                           buffer.HasPendingTransfer(buffer.Offset(addr), sizeof(u32),
                                                     Buffer::PendingGpuData);
        });
        if (gpu_pending) {
            return std::nullopt;
        }
    }
    const u8* const bytes = device_memory.GetPointer<u8>(addr);
    if (bytes == nullptr || HeldWords::In(addr, sizeof(u32))) {
        return std::nullopt;
    }
    u32 value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

template <class P>
std::optional<u32> BufferCache<P>::BoundStorageWord(u32 index, GPUVAddr addr, bool bring) {
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        u32 slot = ~0U;
        ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 other) {
            const Binding& binding = channel_state->compute_storage_buffers[other];
            if (binding.size != 0 && binding.gpu_addr <= addr &&
                (slot == ~0U || binding.gpu_addr > channel_state->compute_storage_buffers[slot].gpu_addr)) {
                slot = other;
            }
        });
        if (slot >= index || addr % sizeof(u32) != 0) {
            return std::nullopt;
        }
        const Binding& holder = channel_state->compute_storage_buffers[slot];
        const u64 offset = addr - holder.gpu_addr;
        const DAddr word = holder.device_addr + offset;
        if (offset + sizeof(u32) > holder.size || holder.segment_count != 0) {
            return std::nullopt;
        }
        u32 value{};
        if (bring) {
            if (!holder.direct && holder.buffer_id != NULL_BUFFER_ID) SynchronizeBuffer(slot_buffers[holder.buffer_id], word, sizeof(u32));
            return std::nullopt;
        }
        if (holder.direct) {
            // The chip reads memory itself: its bytes, once the lease is known to every core and no store of the game can come before that
            const DirectAdmission& admission = direct_admissions[StorageBindingSite::Compute][slot];
            if (admission.pass != update_pass) {
                return std::nullopt;
            }
            auto& direct = runtime.Direct();
            direct.AcknowledgeProtection();
            const u64 host = admission.host + offset;
            return CohBook::Feed::WindowInput(host, sizeof(u32), &value, direct.ReadHeld(host, sizeof(u32))) ? std::optional{value} : std::nullopt;
        }
        // The chip reads the copy, up to date at this word (BringRecordWords): what it and memory both have (as for the uniform buffers, BindHostComputeUniformBuffers)
        if (holder.buffer_id == NULL_BUFFER_ID || !MemoryWord(word)) {
            return std::nullopt;
        }
        std::vector<std::pair<u32, u32>> agreed;
        CohBook::Feed::ReadAgreed(reinterpret_cast<u64>(slot_buffers[holder.buffer_id].Handle()), word,
                                  std::span{reinterpret_cast<u8*>(&value), sizeof(value)}, agreed);
        return agreed.size() == 1 && agreed.front() == std::pair{0U, u32{sizeof(u32)}} ? std::optional{value} : std::nullopt;
    }
}

template <class P>
void BufferCache<P>::BringRecordWords() {
    if (!compute_write_bound_any) {
        return;
    }
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers & channel_state->written_compute_storage_buffers, [&](u32 index) {
        const ComputeWriteBound& bound = compute_write_bounds[index];
        if (bound.program == nullptr || bound.record == 0) {
            return;
        }
        (void)Shader::EvaluateWriteBound(*bound.program, static_cast<u32>(bound.pointer), static_cast<u32>(bound.pointer),
                                         [](u32, u32) { return std::optional<u32>{}; }, [](u32) { return std::optional<u32>{}; },
                                         [&](u32 offset) -> std::optional<u32> {
                                             (void)BoundStorageWord(index, bound.record + offset, true);
                                             return offset == 0 ? static_cast<u32>(bound.pointer) : 1U; // (so that every word is asked for)
                                         });
    });
}

template <class P>
bool BufferCache<P>::SettleRecordEnd(u32 index) {
    ComputeWriteBound& bound = compute_write_bounds[index];
    const Binding& binding = channel_state->compute_storage_buffers[index];
    if (bound.program == nullptr || bound.record == 0 || binding.size == 0) [[likely]] {
        return true;
    }
    if (bound.settled == binding.size) {
        return true; // whole since an earlier pass over this dispatch
    }
    bound.settled = 0;
    const u32 updated = bound.updated;
    const u32 written = ComputeWrittenSize(index, binding);
    bool read = true;
    const std::optional<u64> end = written >= binding.size ? std::nullopt : Shader::EvaluateWriteBound(
        *bound.program, static_cast<u32>(bound.pointer), static_cast<u32>(binding.gpu_addr),
        [&](u32 cbuf, u32 offset) { return ComputeUniformWord(cbuf, offset); }, // (bound by now: what the chip reads)
        [&](u32 axis) -> std::optional<u32> {
            if (kepler_compute->GetIndirectComputeAddress().has_value()) return std::nullopt;
            const auto& launch = kepler_compute->launch_description;
            return axis == 0 ? static_cast<u32>(launch.grid_dim_x) : axis == 1 ? static_cast<u32>(launch.grid_dim_y) : static_cast<u32>(launch.grid_dim_z);
        },
        [&](u32 offset) {
            const std::optional<u32> word = BoundStorageWord(index, bound.record + offset);
            read &= word.has_value();
            return word;
        });
    const bool holds = end && *end <= written;
    // A copy whose pages were given up for a shorter end: whole, and the update once more, which gives up the rest before anything is bound
    const bool past = !binding.direct && (!holds || written > updated) && updated < binding.size;
    bound.settled = holds && !past ? written : binding.size;
#ifdef NX2_COH_DIAG
    using Count = Nx2Perf::Counter;
    Nx2Perf::Add(Count::RecordEnds);
    if (holds && !past) {
        Nx2Perf::Add(Count::RecordEndProven);
        Nx2Perf::Add(Count::RecordEndWholeKib, binding.size >> 10);
        Nx2Perf::Add(Count::RecordEndToldKib, (u64{written} + 1023) >> 10);
    } else {
        Nx2Perf::Add(written >= binding.size ? Count::RecordEndNone : read ? Count::RecordEndOther : Count::RecordEndUnread);
        Nx2Perf::Add(Count::RecordEndFallbackKib, binding.size >> 10);
        if (past) Nx2Perf::Add(Count::RecordEndAgain);
    }
#endif
    return !past;
}

template <class P>
std::optional<u32> BufferCache<P>::ReachUniformWord(u32 stage, u32 index, u32 offset) {
    if constexpr (IS_OPENGL) {
        return CurrentUniformWord(stage, index, offset);
    } else {
        const bool compute = stage == StorageBindingSite::Compute;
        if (offset % sizeof(u32) != 0 ||
            (compute ? index >= NUM_COMPUTE_UNIFORM_BUFFERS ||
                           ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0
                     : stage >= NUM_STAGES || index >= NUM_GRAPHICS_UNIFORM_BUFFERS ||
                           ((channel_state->enabled_uniform_buffer_masks[stage] >> index) & 1) ==
                               0)) {
            return std::nullopt;
        }
        const Binding& binding = compute ? channel_state->compute_uniform_buffers[index]
                                         : channel_state->uniform_buffers[stage][index];
        if (binding.device_addr == 0 || offset >= binding.size ||
            binding.size - offset < sizeof(u32)) {
            return std::nullopt;
        }
        // CurrentUniformWord's checks over the whole buffer, once a pass: clean, every word is
        // guest memory's. Invariant: nothing in an update pass adds GPU-modified marks, pending
        // direct writes or PendingGpuData (they come when work is bound, after it); waits and
        // downloads in it only remove them.
        UniformClean& state = uniform_clean[stage][index];
        if (state.pass != update_pass || state.addr != binding.device_addr ||
            state.size != binding.size) {
            const DAddr addr = binding.device_addr;
            const u32 size = binding.size;
            bool clean = !IsRegionGpuModified(addr, size) &&
                         !(Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, size));
            if (clean) {
                ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
                    const DAddr begin = (std::max)(addr, buffer.CpuAddr());
                    const DAddr end = (std::min)(addr + size, buffer.CpuAddr() + buffer.SizeBytes());
                    clean = clean && (begin >= end ||
                                      !buffer.HasPendingTransfer(buffer.Offset(begin), end - begin,
                                                        Buffer::PendingGpuData));
                });
            }
            state = {.addr = addr, .size = size, .pass = update_pass, .clean = clean};
        }
        if (!state.clean) {
            return CurrentUniformWord(stage, index, offset);
        }
        const u8* const bytes = device_memory.GetPointer<u8>(binding.device_addr + offset);
        if (bytes == nullptr || HeldWords::In(binding.device_addr + offset, sizeof(u32))) {
            return std::nullopt;
        }
        u32 value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
}

// Exact binary16 → binary32. Even half subnormals become normal binary32
// numbers, so the active half-precision flush mode cannot change a corner.
inline std::optional<float> PaperWidenHalf(u16 bits) {
    const u32 exp = (bits >> 10) & 31, fraction = bits & 1023;
    if (exp == 31) return {};
    const u32 sign = (bits & 0x8000U) << 16;
    const u32 magnitude = exp ? ((exp + 112) << 23) | (fraction << 13)
                              : std::bit_cast<u32>(static_cast<float>(fraction) * 0x1p-24f);
    return std::bit_cast<float>(sign | magnitude);
}

// Under the same cache locks as HighestDrawVertex. Refuse when either today's
// binding or B* cannot use memory now. Only the feed keeps versioned input words.
template <class P>
bool BufferCache<P>::PaperBytes(DAddr addr, u32 bytes, void* dest, u64 window) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        if (!addr || !bytes || bytes > 4 || addr % bytes || addr + bytes < addr ||
            IsRegionGpuModified(addr, bytes) ||
            (Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, bytes)) ||
            (direct_image_conflict && direct_image_conflict(addr, bytes)) || HeldWords::In(addr, bytes)) return false;
        bool owed = false;
        ForEachBufferInRange(addr, bytes, [&](BufferId, Buffer& buffer) {
            const DAddr lo = (std::max)(addr, buffer.CpuAddr());
            const DAddr hi = (std::min)(addr + bytes, buffer.CpuAddr() + buffer.SizeBytes());
            owed |= lo < hi && buffer.HasPendingTransfer(buffer.Offset(lo), hi - lo, Buffer::PendingGpuData);
        });
        // The chip reads a window when it draws: its own bytes, once no store of the game can come before that.
        if (window)
            return !owed && CohBook::Feed::WindowInput(window, bytes, dest, runtime.Direct().ReadHeld(window, bytes));
        return !owed && CohBook::Feed::PaperInput(addr, bytes, dest);
    }
}

/// From a slice of the upload ring: the host has filled it for this draw, and nobody writes it before the chip has read it.
inline bool PaperSlice(std::span<const u8> slice, u64 pos, u32 bytes, void* dest) {
    if (pos > slice.size() || bytes > slice.size() - pos) return false;
    std::memcpy(dest, slice.data() + pos, bytes);
    CohBook::Feed::SliceInput();
    return true;
}

template <class P>
std::optional<u32> BufferCache<P>::PaperIndex(u32 index) {
    const auto& state = maxwell3d->draw_manager.draw_state;
    const auto& ib = state.index_buffer;
    const Binding& binding = channel_state->index_buffer;
    if (skip_index_binding || !state.inline_index_draw_indexes.empty() || !binding.device_addr ||
        index >= 6 || index >= ib.count) return {};
    const u32 size = ib.FormatSizeInBytes();
    const u64 pos = (u64{ib.first} + index) * size;
    u32 raw = 0;
    if ((size != 1 && size != 2 && size != 4) || pos + size > binding.size) return {};
    if (const auto [slice, width] = index_slice; !slice.empty()) {
        // (widened: a restart became the wide one, which no index of a byte is)
        if (width > 4 || !PaperSlice(slice, (u64{ib.first} + index) * width, width, &raw) || (size < 4 && raw >> (size * 8))) return {};
    } else if (!PaperBytes(binding.device_addr + pos, size, &raw, index_window ? index_window + pos : 0)) return {};
    const auto& restart = maxwell3d->regs.primitive_restart;
    if (PaperRestarts(raw, size, restart.enabled != 0, restart.index)) return {};
    const s64 vertex = static_cast<s64>(raw) + static_cast<s32>(state.base_index);
    if (vertex < 0 || vertex > UINT32_MAX) return {};
    return static_cast<u32>(vertex);
}

template <class P>
std::optional<float> BufferCache<P>::PaperPosition(const Shader::Info::PaperCoordinate& term, u32 vertex) {
    using C = Shader::Info::PaperCoordinate;
    if (term.source == C::Literal) return term.add;
    if (term.source == C::Uniform) {
        if (term.index >= NUM_GRAPHICS_UNIFORM_BUFFERS || term.offset % 4 ||
            !((channel_state->enabled_uniform_buffer_masks[0] >> term.index) & 1)) return {};
        float x{};
        if constexpr (!IS_OPENGL) {
            // The enabled bits are bound in ascending order. Use this draw's descriptor,
            // not what the guest page (or a previous binding of this slot) says now.
            const u32 before = channel_state->enabled_uniform_buffer_masks[0] & ((1U << term.index) - 1);
            const auto bytes = runtime.PaperVertexUniform(std::popcount(before));
            if (!bytes.empty()) {
                if (term.offset >= bytes.size() || bytes.size() - term.offset < sizeof(x)) return {};
                std::memcpy(&x, bytes.data() + term.offset, sizeof(x));
                return x * term.factor;
            }
        }
        const auto& binding = channel_state->uniform_buffers[0][term.index];
        if (!binding.device_addr || term.offset >= binding.size || binding.size - term.offset < 4 ||
            !PaperBytes(binding.device_addr + term.offset, 4, &x)) return {};
        return x * term.factor;
    }
    using Attr = Maxwell::VertexAttribute;
    const auto& regs = maxwell3d->regs;
    const auto& a = regs.vertex_attrib_format[term.index];
    const bool half = a.size == Attr::Size::Size_R16_G16_B16_A16;
    if (a.constant || a.bgra || a.type != Attr::Type::Float ||
        (!half && a.size != Attr::Size::Size_R32_G32_B32_A32 && a.size != Attr::Size::Size_R32_G32_B32 &&
         a.size != Attr::Size::Size_R32_G32 && a.size != Attr::Size::Size_R32) ||
        term.offset >= a.ComponentCount() || regs.vertex_stream_instances.IsInstancingEnabled(a.buffer)) return {};
    const auto& stream = regs.vertex_streams[a.buffer];
    const auto& binding = channel_state->vertex_buffers[a.buffer];
    const u32 width = half ? 2 : 4;
    const u64 pos = static_cast<u64>(vertex) * stream.stride + a.offset + width * term.offset;
    const u64 window = ((enabled_vertex_buffers_mask >> a.buffer) & 1) && VertexBufferSlot(a.buffer).device_addr == binding.device_addr
                           ? vertex_windows[a.buffer] : 0;
    u32 bits{};
    if (!stream.IsEnabled() || !binding.device_addr || pos + width > binding.size) return {};
    const auto slice = ((enabled_vertex_buffers_mask >> a.buffer) & 1) &&
                               VertexBufferSlot(a.buffer).device_addr == binding.device_addr
                           ? vertex_slices[a.buffer] : std::span<const u8>{};
    if (slice.empty() ? !PaperBytes(binding.device_addr + pos, width, &bits, window ? window + pos : 0)
                      : !PaperSlice(slice, pos, width, &bits)) return {};
    if (half) {
        const auto x = PaperWidenHalf(static_cast<u16>(bits));
        if (!x) return {};
        return *x * term.factor;
    }
    if ((bits & 0x7f800000) == 0x7f800000) return {};
    return std::bit_cast<float>(bits) * term.factor;
}

template <class P>
std::optional<u32> BufferCache<P>::HighestDrawVertex() {
    // Within the draw's setup, under both cache locks, after UpdateIndexBuffer: no landing comes
    // between this look and the bind. A game that stores to the indices of a draw it submitted
    // races with it on the console too. Nothing is kept for another draw.
    constexpr u32 MaxIndices = 1U << 16;
    if constexpr (IS_OPENGL) {
        return std::nullopt;
    } else {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        const auto& ib = draw_state.index_buffer;
        const Binding& binding = channel_state->index_buffer;
        if (skip_index_binding || binding.device_addr == 0 ||
            !draw_state.inline_index_draw_indexes.empty() || ib.count == 0 ||
            ib.count > MaxIndices) {
            return std::nullopt;
        }
        switch (draw_state.topology) {
        case Maxwell::PrimitiveTopology::Quads:
        case Maxwell::PrimitiveTopology::QuadStrip:
            return std::nullopt; // drawn through indices of our own
        default:
            break;
        }
        const u64 index_size = ib.FormatSizeInBytes();
        const u64 begin = u64{ib.first} * index_size;
        const u64 size = u64{ib.count} * index_size;
        const DAddr addr = binding.device_addr + begin;
        if (begin + size > binding.size || addr % index_size != 0) {
            return std::nullopt; // the host reads no guest bytes past the binding
        }
        // As CurrentUniformWord, over all index bytes: guest memory is what the GPU reads unless
        // something newer is owed there.
        if (IsRegionGpuModified(addr, size) ||
            (Nx2Direct::Enabled() && runtime.Direct().WritePending(addr, size)) ||
            (direct_image_conflict && direct_image_conflict(addr, size)) ||
            HeldWords::In(addr, size)) {
            return std::nullopt;
        }
        bool gpu_pending = false;
        ForEachBufferInRange(addr, size, [&](BufferId, Buffer& buffer) {
            const DAddr from = (std::max)(addr, buffer.CpuAddr());
            const DAddr to = (std::min)(addr + size, buffer.CpuAddr() + buffer.SizeBytes());
            gpu_pending |= from < to && buffer.HasPendingTransfer(buffer.Offset(from), to - from,
                                                                  Buffer::PendingGpuData);
        });
        if (gpu_pending) {
            return std::nullopt;
        }
        // Page by page: the guest's pages need not lie side by side in the host's memory. No index
        // crosses a page (addr is aligned to its size).
        const auto highest_of = [&]<typename T>(T) -> std::optional<std::pair<u64, u64>> {
            T highest = 0;
            for (u64 done = 0; done < size;) {
                const u64 part = (std::min)(size - done, Core::DEVICE_PAGESIZE -
                                                             ((addr + done) & Core::DEVICE_PAGEMASK));
                const T* const indices =
                    reinterpret_cast<const T*>(device_memory.GetSpan(addr + done, part));
                if (indices == nullptr) {
                    return std::nullopt;
                }
                for (u64 i = 0; i < part / sizeof(T); ++i) {
                    highest = (std::max)(highest, indices[i]);
                }
                done += part;
            }
            return std::pair{u64{highest}, u64{(std::numeric_limits<T>::max)()}};
        };
        const auto found = index_size == 1   ? highest_of(u8{})
                           : index_size == 2 ? highest_of(u16{})
                                             : highest_of(u32{});
        if (!found) {
            return std::nullopt;
        }
        const auto [highest, marker] = *found;
        if (highest == marker) {
            return std::nullopt; // perhaps a restart marker: which indices run is not looked up
        }
        const s64 vertex = static_cast<s64>(highest) + static_cast<s32>(draw_state.base_index);
        // A negative base vertex can wrap the lower indices round.
        if (static_cast<s32>(draw_state.base_index) < 0 ||
            vertex > (std::numeric_limits<s32>::max)()) {
            return std::nullopt;
        }
        return static_cast<u32>(vertex);
    }
}

/// The end of what this draw's program stores into the binding, from its bound: `uniform_word` and `highest_vertex` (of an indexed draw) say what the
/// bound takes from guest memory. None: anywhere.
template <class P>
template <typename WordFn, typename VertexFn, typename RecordFn>
std::optional<u64> BufferCache<P>::DrawEnd(const ComputeWriteBound& bound, const Binding& binding, WordFn&& uniform_word, VertexFn&& highest_vertex, RecordFn&& record) {
    DrawWriteIds& ids = *draw_write_ids;
    const auto draw_id = [&](u32 kind) -> std::optional<std::pair<u32, u32>> {
        constexpr u64 Max = (std::numeric_limits<u32>::max)();
        if (kind == 0 && ids.indexed) {
            // From 0: which of the lower vertices run is not known.
            const std::optional<u32> highest = highest_vertex(ids);
            return highest ? std::optional{std::pair{0U, *highest}} : std::nullopt;
        }
        const u64 first = kind == 0 ? ids.first_vertex : 0;
        const u64 count = kind == 0 ? ids.vertices : kind == 1 ? ids.instances : ids.primitives;
        if ((kind == 0 && !ids.vertices_known) || first + count > Max) {
            return std::nullopt;
        }
        return count == 0 ? std::pair{1U, 0U}
                          : std::pair{static_cast<u32>(first), static_cast<u32>(first + count - 1)};
    };
    return Shader::EvaluateBound(
        *bound.program, static_cast<u32>(bound.pointer), static_cast<u32>(binding.gpu_addr),
        uniform_word, [](u32) { return std::optional<u32>{}; }, draw_id, record);
}

template <class P>
u32 BufferCache<P>::TableReadSize(u32 stage, u32 index, const Binding& binding) {
    const ReadBoundSite& site = read_bound_sites[stage][index];
    std::optional<u64> end;
    const bool compute = stage == StorageBindingSite::Compute;
    if ((compute || draw_write_ids) && !binding.deferred && site.pointer >= binding.gpu_addr) {
        // Every word as a draw's write end reads them: guest memory's, unless something newer is owed there. The pointer too (Record 0).
        const auto uniform_word = [&](u32 cbuf, u32 offset) { return ReachUniformWord(stage, cbuf, offset); };
        const auto at = [&](GPUVAddr addr) -> std::optional<u32> {
            const std::optional<DAddr> word = gpu_memory->GpuToCpuAddress(addr);
            return word && *word % sizeof(u32) == 0 ? MemoryWord(*word) : std::nullopt;
        };
        const auto record = [&](u32 first, auto... rest) -> std::optional<u32> { // (bytes) of the record, or (cbuf, offset, bytes) behind a pointer
            if constexpr (sizeof...(rest) == 0) {
                return at(site.record + first);
            } else {
                const auto [offset, bytes] = std::array<u32, 2>{rest...};
                const auto low = uniform_word(first, offset), high = uniform_word(first, offset + 4);
                return low && high ? at(((u64{*high} << 32) | *low) + bytes) : std::nullopt;
            }
        };
        if (compute) {
            end = Shader::EvaluateWriteBound(*site.program, static_cast<u32>(site.pointer), static_cast<u32>(binding.gpu_addr), uniform_word,
                                             [](u32) { return std::optional<u32>{}; }, record);
        } else {
            end = DrawEnd({.program = site.program, .pointer = site.pointer}, binding, uniform_word, [this](DrawWriteIds& ids) {
                if (!ids.highest_vertex) ids.highest_vertex = HighestDrawVertex();
                return *ids.highest_vertex;
            }, record);
        }
    }
    if (!end) {
        return site.whole;
    }
    const u64 reach = (std::max)(*end, site.pointer - binding.gpu_addr + site.static_size);
    return static_cast<u32>((std::min<u64>)(site.whole, Common::AlignUp(binding.gpu_addr + reach, Core::DEVICE_PAGESIZE) - binding.gpu_addr));
}

template <class P>
void BufferCache<P>::CutTableRead(u32 stage, u32 index, Binding& binding) {
    const u32 whole = read_bound_sites[stage][index].whole;
    if (whole == 0) [[likely]] {
        return;
    }
    binding.size = TableReadSize(stage, index, binding);
#ifdef NX2_COH_DIAG
    Nx2Perf::Add(binding.size < whole ? Nx2Perf::Counter::ReadEnds : Nx2Perf::Counter::ReadEndNone);
    Nx2Perf::Add(Nx2Perf::Counter::ReadEndWholeKib, whole >> 10);
    Nx2Perf::Add(Nx2Perf::Counter::ReadEndKib, binding.size >> 10);
#endif
}

template <class P>
u32 BufferCache<P>::GraphicsWrittenSize(u32 stage, u32 index, const Binding& binding) {
    if (binding.written_size != 0) {
        return (std::min)(binding.written_size, binding.size);
    }
    const ComputeWriteBound& bound = graphics_write_bounds[stage][index];
    if (bound.program == nullptr || bound.pointer < binding.gpu_addr || !draw_write_ids ||
        binding.deferred) [[likely]] {
        return binding.size;
    }
    // As ComputeWrittenSize: the shader's offsets start at its own copy of the pointer, the
    // uniform word the binding was read from; another word (or an unknown one) bounds nothing.
    const auto uniform_word = [&](u32 cbuf, u32 offset) {
        return CurrentUniformWord(stage, cbuf, offset);
    };
    if (const std::optional<u32> word = uniform_word(bound.cbuf_index, bound.cbuf_offset);
        !word || *word != static_cast<u32>(bound.pointer)) {
        coh_declared[stage][index].why = CohBook::Feed::PointerChanged;
        return binding.size;
    }
    const std::optional<u64> reach = DrawEnd(bound, binding, uniform_word, [this](DrawWriteIds& ids) {
        if (!ids.highest_vertex) {
            ids.highest_vertex = HighestDrawVertex();
        }
        return *ids.highest_vertex;
    });
    coh_declared[stage][index].why = reach ? CohBook::Feed::Proven : CohBook::Feed::WordUnknown;
    return reach && *reach < binding.size ? static_cast<u32>(*reach) : binding.size;
}

template <class P>
u32 BufferCache<P>::ComputeWrittenSize(u32 index, const Binding& binding, bool current,
                                       bool* shader_bound, bool* inputs_known) {
    // `current`: before BindHostComputeBuffers (the views are still the previous dispatch's).
    const auto uniform_word = [&](u32 cbuf, u32 offset) {
        const auto word = current ? CurrentUniformWord(StorageBindingSite::Compute, cbuf, offset)
                                  : ComputeUniformWord(cbuf, offset);
        if (inputs_known && !word) *inputs_known = false;
        return word;
    };
    coh_bound_proven = false; // Coh: until the bound below evaluates
    const u32 size = binding.size;
    if (const u32 settled = compute_write_bounds[index].settled) {
        // (whole: a doubt, not a proof)
        coh_bound_proven = settled < size;
        coh_declared[5][index].why = settled < size ? CohBook::Feed::Proven : CohBook::Feed::PointerChanged;
        if (shader_bound != nullptr) *shader_bound = settled < size;
        return settled;
    }
    const u32 known = binding.written_size != 0 ? binding.written_size : size;
    const ComputeWriteBound& bound = compute_write_bounds[index];
    if (bound.program == nullptr || bound.pointer == 0) {
        if (!current && bound.pointer != 0 && known < size) {
            // The uniform buffers are bound: does the constant end still count from the pointer the chip will read (rule 3.7q, as LookAgain)?
            const std::optional<u32> word = uniform_word(bound.cbuf_index, bound.cbuf_offset);
            const bool other = word && *word != static_cast<u32>(bound.pointer);
#ifdef NX2_COH_DIAG
            Nx2Perf::Add(other ? Nx2Perf::Counter::LeaseLookOther : word ? Nx2Perf::Counter::LeaseLookSame : Nx2Perf::Counter::LeaseLookUnread);
#endif
            if (other) {
                coh_declared[5][index].why = CohBook::Feed::PointerChanged;
                return size;
            }
        }
        if (shader_bound != nullptr) {
            *shader_bound = known < size;
        }
        return known;
    }
    // The program's offsets start at the shader's own copy of the pointer, the dispatch's uniform
    // word the binding was read from. A program without a Base leaf would not check that: require
    // it here for every program, else the whole binding. (A pointer out of a record: its Record leaf
    // is that check, read from where the binding read the pointer; SettleRecordEnd looks again.)
    const auto record_word = [&](u32 offset) -> std::optional<u32> {
        const std::optional<DAddr> addr = gpu_memory->GpuToCpuAddress(bound.record + offset);
        return addr && *addr % sizeof(u32) == 0 ? MemoryWord(*addr) : std::nullopt;
    };
    if (const std::optional<u32> word = bound.record ? record_word(0) : uniform_word(bound.cbuf_index, bound.cbuf_offset);
        !word || *word != static_cast<u32>(bound.pointer)) {
        coh_declared[5][index].why = CohBook::Feed::PointerChanged;
        Nx2Diag::Note(Nx2Diag::Counter::WriteBoundUnknown, [&] {
            return fmt::format("compute shader {:016x} binding {}: pointer {:#x} but c{}[{:#x}] "
                               "{}",
                               Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                               bound.pointer, bound.cbuf_index, bound.cbuf_offset,
                               word ? fmt::format("{:#x}", *word) : std::string{"unknown"});
        });
        return size;
    }
    // The shader's offsets start at the binding's aligned base, which StorageBufferBinding took
    // from the same pointer.
    const auto& launch_desc = kepler_compute->launch_description;
    const bool indirect = kepler_compute->GetIndirectComputeAddress().has_value();
    const auto grid = [&](u32 axis) -> std::optional<u32> {
        if (indirect) {
            if (inputs_known) *inputs_known = false;
            return std::nullopt;
        }
        return axis == 0   ? static_cast<u32>(launch_desc.grid_dim_x)
               : axis == 1 ? static_cast<u32>(launch_desc.grid_dim_y)
                           : static_cast<u32>(launch_desc.grid_dim_z);
    };
    const std::optional<u64> reach = Shader::EvaluateWriteBound(
        *bound.program, static_cast<u32>(bound.pointer), static_cast<u32>(binding.gpu_addr),
        [&](u32 cbuf, u32 offset) { return uniform_word(cbuf, offset); }, grid, record_word);
    coh_declared[5][index].why = reach ? CohBook::Feed::Proven : CohBook::Feed::WordUnknown;
    if (!reach) {
        Nx2Diag::Note(Nx2Diag::Counter::WriteBoundUnknown, [&] {
            std::string words;
            (void)Shader::EvaluateWriteBound(
                *bound.program, static_cast<u32>(bound.pointer),
                static_cast<u32>(binding.gpu_addr),
                [&](u32 cbuf, u32 offset) {
                    const std::optional<u32> word = uniform_word(cbuf, offset);
                    words += word ? fmt::format(" c{}[{:#x}]={:#x}", cbuf, offset, *word)
                                  : fmt::format(" c{}[{:#x}]=?", cbuf, offset);
                    return word;
                },
                grid,
                [&](u32 offset) {
                    const std::optional<u32> word = record_word(offset);
                    words += fmt::format(" record[{:#x}]={}", offset, word ? fmt::format("{:#x}", *word) : std::string{"?"});
                    return word;
                });
            return fmt::format("compute shader {:016x} binding {}: pointer {:#x}, size {:#x}, "
                               "grid {}x{}x{}{},{}",
                               Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), index,
                               bound.pointer, size, launch_desc.grid_dim_x.Value(),
                               launch_desc.grid_dim_y.Value(), launch_desc.grid_dim_z.Value(),
                               indirect ? " (indirect)" : "", words);
        });
        return size;
    }
    // Coh: the bound was evaluated; the result is a proven reach also when it is not
    // shorter than the binding (`shader_bound` only says "shortened")
    coh_bound_proven = true;
    if (shader_bound != nullptr) {
        *shader_bound = *reach < size;
    }
    return *reach < size ? static_cast<u32>(*reach) : size;
}

template <class P>
const u8* BufferCache<P>::ComputeUniformBytes(u32 index, u64 lo, u64 hi) {
    // ComputeUniformWord for a run of words: one look at who else wrote there.
    if (index >= NUM_COMPUTE_UNIFORM_BUFFERS ||
        ((channel_state->enabled_compute_uniform_buffer_mask >> index) & 1) == 0) {
        return nullptr;
    }
    const ComputeUniformView& view = compute_uniform_views[index];
    if (view.bytes == nullptr || lo >= hi || hi > view.size) {
        return nullptr;
    }
    if (view.cached) {
        const DAddr addr = view.device_addr + lo;
        if (view.buffer_id == NULL_BUFFER_ID || IsRegionGpuModified(addr, hi - lo)) {
            return nullptr;
        }
        if (!UniformAgreed(index, lo, hi)) return nullptr;
        if constexpr (!IS_OPENGL) {
            Buffer& buffer = slot_buffers[view.buffer_id];
            if (buffer.HasPendingTransfer(buffer.Offset(addr), hi - lo, Buffer::PendingGpuData)) {
                return nullptr;
            }
        }
    }
    return view.bytes;
}

template <class P>
CohBook::Feed::ReachState BufferCache<P>::AskReach() {
    using State = CohBook::Feed::ReachState;
    if (coh_reach.program == nullptr || coh_reach_table == nullptr) {
        return State::NoProgram;
    }
    const Shader::WriteReachProgram& program = *coh_reach.program;
    if (kepler_compute->GetIndirectComputeAddress().has_value()) {
        return State::Indirect;
    }
    std::vector<u32>& words = coh_reach.words;
    words.resize(program.words.size());
    for (size_t first = 0; first < words.size();) {
        // Ascending by buffer and offset
        const u32 index = program.words[first].index;
        size_t last = first;
        while (last + 1 < words.size() && program.words[last + 1].index == index) {
            ++last;
        }
        const u8* const bytes = ComputeUniformBytes(index, program.words[first].offset,
                                                    u64{program.words[last].offset} + sizeof(u32));
        for (; first <= last; ++first) {
            const u32 offset = program.words[first].offset;
            if (bytes != nullptr) {
                std::memcpy(&words[first], bytes + offset, sizeof(u32));
            } else if (const std::optional<u32> word = ComputeUniformWord(index, offset)) {
                words[first] = *word;
            } else {
                return State::WordUnknown;
            }
        }
    }
    // The offsets start at the shader's own copy of each pointer: the one the binding was made
    // from. (As ComputeWrittenSize; a program that needs the pointers has them among its words.)
    const auto bound_from = [&](u32 binding) {
        const auto& pointer = coh_reach.pointers[binding];
        return pointer.value != 0 && ComputeUniformWord(pointer.cbuf_index, pointer.cbuf_offset) ==
                                         static_cast<u32>(pointer.value);
    };
    for (const Shader::WriteReachProgram::Pointer& pointer : program.pointers) {
        const u64 value = (u64{words[pointer.high]} << 32) | words[pointer.low];
        if (value != coh_reach.pointers[pointer.binding].value) {
            return State::PointerChanged;
        }
    }
    if (program.pointers.empty() && !std::ranges::all_of(program.bindings, bound_from)) {
        return State::PointerChanged;
    }
    const auto& launch = kepler_compute->launch_description;
    const std::vector<Shader::WriteReach>* const answer = coh_reach_table->Ask(
        coh_reach.program, words, {launch.grid_dim_x, launch.grid_dim_y, launch.grid_dim_z});
    if (answer == nullptr) {
        return State::Waiting;
    }
    // A store without a binding belongs to a buffer only inside the range bound for it now. One
    // that lies elsewhere may have gone anywhere.
    // (a failed binding's loose stores too)
    const auto room = [&](u32 index) -> u64 {
        const Binding& binding = channel_state->compute_storage_buffers[index];
        const u64 head = coh_reach.pointers[index].value - binding.gpu_addr;
        return head < binding.size ? binding.size - head : 0;
    };
    if (!Shader::LooseStoresInside(*answer, room)) {
        return State::LooseOutside;
    }
    if (std::ranges::all_of(*answer, [](const Shader::WriteReach& reach) {
            return reach.failure != Shader::WriteReachFailure::None;
        })) {
        return State::Failed;
    }
    coh_reach.answer = answer;
    return State::Known;
}

template <class P>
CohBook::Feed::DispatchWrites BufferCache<P>::ComputeReach(u32 index) {
    if (!coh_reach.asked) {
        coh_reach.asked = true;
        const auto begin = std::chrono::steady_clock::now();
        const CohBook::Feed::ReachState state = AskReach();
        CohBook::Feed::ReachAsked(state, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::steady_clock::now() - begin)
                                             .count()));
    }
    CohBook::Feed::DispatchWrites out;
    if (coh_reach.answer == nullptr) {
        return out;
    }
    const auto reach = std::ranges::find(*coh_reach.answer, index, &Shader::WriteReach::binding);
    const Binding& binding = channel_state->compute_storage_buffers[index];
    if (reach == coh_reach.answer->end() || reach->failure != Shader::WriteReachFailure::None ||
        coh_reach.pointers[index].value < binding.gpu_addr ||
        coh_reach.pointers[index].value % reach->width != 0) {
        return out;
    }
    // From the pointer to the binding's aligned start, and what the chip drops behind its end
    const u64 head = coh_reach.pointers[index].value - binding.gpu_addr;
    const auto device = [&](u64 offset) {
        return binding.device_addr + (std::min)(head + offset, u64{binding.size});
    };
    out.known = true;
    out.gaps = reach->gaps;
    out.lo = device(reach->lowest);
    out.hi = device(reach->highest);
    for (const Shader::WriteReachPiece& piece : reach->pieces) {
        if (const u64 lo = device(piece.begin), hi = device(piece.end); lo < hi) {
            out.pieces[out.count++] = {lo, hi};
        }
    }
    static_assert(CohBook::Feed::DispatchWrites::Most == Shader::WriteReach::MaxPieces);
    return out;
}

#ifdef NX2_COH_DIAG
/// EDEN_NX2_BOOK_LATE_WORD=N: in every Nth kept copy of c0 the size words of the slots are changed, as if the game had stored there between the two looks.
/// Only our copy: the windows must be refused (compute_late_word, neither missing nor held), and the picture must stay right.
template <class P>
void BufferCache<P>::PlantLateWord(u32 index, std::vector<u8>& bytes) {
    static const u32 every = [] {
        const char* const value = std::getenv("EDEN_NX2_BOOK_LATE_WORD");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    static u32 seen{};
    if (every == 0 || index != 0 || ++seen % every != 0) return;
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 slot) {
        const auto& pointer = coh_reach.pointers[slot];
        const size_t at = size_t{pointer.cbuf_offset} + 8;
        if (pointer.window != 0 && pointer.cbuf_index == 0 && at + sizeof(u32) <= bytes.size()) bytes[at] ^= 0x40;
    });
}
#endif

template <class P>
u64 BufferCache<P>::ComputeWordReach(u32 index, bool current) {
    const Binding& binding = channel_state->compute_storage_buffers[index];
    const auto& slot = coh_reach.pointers[index];
    if (!coh_reach.nvn_slots || slot.value == 0 || slot.cbuf_index != 0) {
        return 0;
    }
    std::array<std::optional<u32>, 4> words;
    for (u32 i = 0; i < words.size(); ++i) {
        const u32 offset = slot.cbuf_offset + i * 4;
        words[i] = current ? ReachUniformWord(StorageBindingSite::Compute, 0, offset)
                           : ComputeUniformWord(0, offset);
    }
    if (current && words[2].value_or(0) < slot.static_size) {
        return 0; // A known access would fall outside this window.
    }
    return NvnDeclaredEnd(words, slot.value, binding.gpu_addr, binding.size);
}

template <class P>
u64 BufferCache<P>::DrawWordReach(u32 stage, u32 index) {
    const Binding& binding = channel_state->storage_buffers[stage][index];
    const CohDeclared& declared = coh_declared[stage][index];
    if (!coh_nvn_slots[stage] || !declared.direct || declared.cbuf != 0 || binding.deferred) {
        return 0;
    }
    const std::array<std::optional<u32>, 4> words = CurrentUniformWords(stage, 0, declared.offset); // (as GraphicsWrittenSize reads them)
    // The binding starts at the pointer it was made from, aligned down: any other pointer is another buffer.
    const u64 pointer = (u64{words[1].value_or(0)} << 32) | words[0].value_or(0);
    return Common::AlignDown(pointer, u64{runtime.GetStorageBufferAlignment()}) == binding.gpu_addr
               ? NvnDeclaredEnd(words, pointer, binding.gpu_addr, binding.size)
               : 0;
}

template <class P>
template <typename Descriptor>
Binding BufferCache<P>::StorageBufferBinding(Descriptor descriptor, u32 cbuf_index,
                                             bool is_written, bool native_pointer,
                                             StorageBindingSite site, GPUVAddr* pointer,
                                             DeferredPointer* deferred,
                                             SsboDecodeMemo* decode_memo) const {
    // The root specialization has no guest descriptor slot, including on diagnostic paths.
    constexpr bool root = std::is_same_v<Descriptor, RootDescriptor>;
    GPUVAddr ssbo_addr{};
    if constexpr (!root) {
        ssbo_addr = descriptor;
    }
    const auto word = [&](bool size) -> u64 {
        if constexpr (root) {
            return size ? descriptor.size : descriptor.address;
        } else {
            return gpu_memory->Read<u64>(ssbo_addr + (size ? 8 : 0));
        }
    };
    // The pointer and size words (counted apart when they wait for direct GPU writes: a pointer
    // read before the GPU wrote it binds the old buffer while the shader follows the new one,
    // OoT's vegetation flashed white with the camera moving). A shader whose offsets count from
    // a host base doesn't need them current: they are read as they are (site 3) and the binding
    // goes direct over a window around them (Binding::deferred).
    // A word that is still being written cannot name the host slice checked by the book.
    const bool defer = false;
    Common::Nx2Direct::ReaderSiteScope reader_site{static_cast<u8>(defer ? 3 : 2)};
    Common::Nx2Direct::t_read_deferred = false;
    // Storage binding memo: the generation is sampled before the reads and the decode (a
    // mapping change during them leaves a decode that is not reused). Not with the debug watches
    // below, which run per bind.
    const bool memo_usable = decode_memo != nullptr &&
                             !Core::g_nx2_cs_readback_on.load(std::memory_order_relaxed) &&
                             !Nx2Watch::Enabled() &&
                             !Core::g_nx2_trace_draw.load(std::memory_order_relaxed);
    const u64 memo_generation = memo_usable ? gpu_memory->MappingGeneration() : 0;
    const GPUVAddr gpu_addr = word(false);
    if (pointer) {
        *pointer = gpu_addr;
    }
    if (defer) {
        // How to make the binding again; if it comes out deferred, also what it was made from
        // (a deferred read that ends in no binding leaves t_read_deferred set: remade too).
        StorageBindingSite remake = site;
        remake.defer = false;
        *deferred = DeferredPointer{
            .ssbo_addr = ssbo_addr,
            .pointer = gpu_addr,
            .cbuf_index = cbuf_index,
            .is_written = is_written,
            .native = native_pointer,
            .site = remake,
        };
    }
    // Nx2Diag details: which binding of which shader, and what it got.
    const auto where = [&](GPUVAddr addr, u64 bytes) {
        return fmt::format("{} shader {:016x} binding {} (cbuf {} pointer at {:#x}): addr {:#x} "
                           "size {:#x}{}",
                           site.stage == StorageBindingSite::Compute
                               ? std::string{"compute"}
                               : fmt::format("stage {}", site.stage),
                           site.shader_hash,
                           site.index, cbuf_index, ssbo_addr, addr, bytes,
                           is_written ? " written" : "");
    };
    const auto note_null = [&](GPUVAddr addr, u64 bytes) {
        if (site.stage == StorageBindingSite::AliasCheck) {
            return;
        }
        // A read-only slot left at 0 is usually an optional buffer the draw does not use.
        Nx2Diag::Note(addr == 0 && !is_written ? Nx2Diag::Counter::NullSsboZero
                      : site.stage == StorageBindingSite::Compute
                          ? Nx2Diag::Counter::NullSsboCompute
                          : Nx2Diag::Counter::NullSsboGraphics,
                      [&] { return where(addr, bytes); });
        if (is_written) {
            Nx2Diag::Note(Nx2Diag::Counter::NullSsboWritten, [&] { return where(addr, bytes); });
        }
    };

    if (gpu_addr == 0) {
        note_null(0, 0);
        return NULL_BINDING;
    }

    // The shader's constant offsets reach past the logical size `logical` (bound `bound` bytes
    // from `aligned`): reported once per pipeline binding (see below).
    const auto report_small = [&](u32 logical, u32 bound, GPUVAddr aligned) {
        if (site.static_size <= logical) [[likely]] {
            return;
        }
        const u64 bit = u64{1} << site.index;
        if (site.small_reported &&
            (site.small_reported->load(std::memory_order_relaxed) & bit) == 0 &&
            (site.small_reported->fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
            const bool out_of_bounds = u64{gpu_addr - aligned} + site.static_size > bound;
            Nx2Diag::Note(out_of_bounds ? Nx2Diag::Counter::SmallSsbo
                                        : Nx2Diag::Counter::StaleSsbo,
                          [&] {
                return where(gpu_addr, logical) +
                       fmt::format(", bound {:#x} from {:#x}, shader reaches {:#x}: {}", bound,
                                   aligned, site.static_size,
                                   out_of_bounds ? "accesses past the bound range may read 0 "
                                                   "(out of bounds)"
                                                 : "accesses past the synchronized range may "
                                                   "read stale data");
            });
        }
    };
    // Storage binding memo: the size word is read before the decode (as the decode would, after
    // the pointer word); the same words and site fields under the same mapping decode the same
    // binding. Its Nx2Diag notes (SsboDecodeDiag) and the small binding report are made again.
    enum SsboDecodeDiag : u8 {
        DiagClamp64M = 1,
        DiagClamp8M = 2,
        DiagLayoutOver4G = 4,
        DiagClampContinuous = 8,
        DiagTableOver64M = 16, ///< A read-only table pointer's mapping run past 64 MiB
    };
    u8 memo_diag = 0;
    std::optional<u64> memo_size_word;
    if (memo_usable) {
        if (!native_pointer || site.sized) {
            memo_size_word = word(true);
        }
        // The reads may have waited for GPU writes, while the GPU front mapped (a map next to
        // free space need not drain the back: a longer layout run): reused only if the mapping
        // is still the one before the reads, the generation a miss stores.
        const SsboDecodeMemo& memo = *decode_memo;
        if (memo.gpu_generation == memo_generation && memo.gpu_id == gpu_memory->GetID() &&
            memo.pointer == gpu_addr && memo.size_word == memo_size_word.value_or(0) &&
            memo.native == native_pointer && memo.is_written == is_written &&
            memo.access_size == site.access_size && memo.written_size == site.written_size &&
            memo.read_class == site.read_class && memo.table_pointer == site.table_pointer &&
            memo.sized == site.sized && !Common::Nx2Direct::t_read_deferred &&
            gpu_memory->MappingGeneration() == memo_generation) {
            ++ssbo_bind_memo_counts[SsboMemoCount(Nx2Perf::Counter::SsboBindMemoDecodeHits)];
            const auto again = [&](u8 bit, Nx2Diag::Counter counter) {
                if ((memo.diag & bit) != 0) [[unlikely]] {
                    Nx2Diag::Note(counter, [&] {
                        return where(gpu_addr, memo.binding.size) + " (reused decode)";
                    });
                }
            };
            again(DiagClamp64M, Nx2Diag::Counter::Clamp64M);
            again(DiagClamp8M, Nx2Diag::Counter::Clamp8M);
            again(DiagLayoutOver4G, Nx2Diag::Counter::LayoutOver4G);
            again(DiagClampContinuous, Nx2Diag::Counter::ClampContinuous);
            report_small(memo.logical_size, memo.report_size, memo.binding.gpu_addr);
            return memo.binding;
        }
    }
    // The decode's result, kept for the next bind of the slot. `logical` and `reported`: the small binding report's.
    const auto memo_finish = [&](const Binding& result, u32 logical, u32 reported) {
        if (!memo_usable) {
            return;
        }
        if (result.device_addr == 0 || result.deferred) {
            decode_memo->gpu_generation = 0;
            return;
        }
        *decode_memo = SsboDecodeMemo{
            .gpu_generation = memo_generation,
            .gpu_id = gpu_memory->GetID(),
            .pointer = gpu_addr,
            .size_word = memo_size_word.value_or(0),
            .access_size = site.access_size,
            .written_size = site.written_size,
            .logical_size = logical,
            .report_size = reported,
            .read_class = site.read_class,
            .diag = memo_diag,
            .native = native_pointer,
            .is_written = is_written,
            .table_pointer = site.table_pointer,
            .sized = site.sized,
            .binding = result,
        };
    };

    SizeSource size_source = SizeSource::Exact;
    u32 size = [&]() {
        // Clamp before narrowing: a mapping run of 4 GiB or more must not wrap to a small size.
        const u64 memory_layout_size = gpu_memory->GetMemoryLayoutSize(gpu_addr);
        // The caps below, as min() but counted (Nx2Diag) when one applies.
        const auto cap = [&](u64 limit, Nx2Diag::Counter counter) {
            if (memory_layout_size <= limit) [[likely]] {
                return static_cast<u32>(memory_layout_size);
            }
            if (site.stage != StorageBindingSite::AliasCheck) {
                memo_diag |= counter == Nx2Diag::Counter::Clamp64M ? DiagClamp64M : DiagClamp8M;
                Nx2Diag::Note(counter, [&] {
                    return where(gpu_addr, limit) +
                           fmt::format(", mapping run {:#x}", memory_layout_size);
                });
                if (memory_layout_size >= (u64{1} << 32)) {
                    memo_diag |= DiagLayoutOver4G;
                    Nx2Diag::Note(Nx2Diag::Counter::LayoutOver4G, [&] {
                        return where(gpu_addr, limit) +
                               fmt::format(", mapping run {:#x}", memory_layout_size);
                    });
                }
            }
            return static_cast<u32>(limit);
        };
        // A native (Switch 2) compute program's pointer is bare: the word after it is another
        // parameter (a dimension, stride or texture handle), not an NVN buffer size. Its buffers
        // can be whole images: OoT's title network reads and writes 1920x1080 RGBA16F activations
        // (16.6 MB), whose rows past 8 MiB read as zero (black). 64 MiB holds a 4K RGBA16F one.
        if (native_pointer) {
            size_source = SizeSource::Guess64M;
            if (site.sized) {
                // A declared size only extends the binding: a smaller one keeps the bare range
                // (the shader's reach still shortens it below).
                const u64 declared =
                    memo_size_word ? *memo_size_word : word(true);
                if (NvnDeclaredSizeExtends(declared, 64_MiB, memory_layout_size)) {
                    size_source = SizeSource::Exact;
                    // As a table pointer's reach: 1 GiB at most, within the device's storage
                    // buffer range less the alignment slack.
                    u64 limit = 1024_MiB;
                    if constexpr (requires { runtime.GetMaxStorageBufferRange(); }) {
                        const u64 range = runtime.GetMaxStorageBufferRange();
                        limit = (std::min)(limit, range - (std::min)(range, u64{64_KiB}));
                    }
                    return static_cast<u32>((std::min)(declared, limit));
                }
            }
            if (site.table_pointer && !is_written) {
                const bool compute = site.stage == StorageBindingSite::Compute;
                if (memory_layout_size > 64_MiB && site.stage != StorageBindingSite::AliasCheck) {
                    memo_diag |= DiagTableOver64M;
                }
                u64 reach = Nx2TablePtr::reach[compute ? 0 : 1];
                if constexpr (requires { runtime.GetMaxStorageBufferRange(); }) {
                    // Past 64 MiB: within the device's range, less the alignment slack.
                    if (reach > 64_MiB) {
                        const u64 range = runtime.GetMaxStorageBufferRange();
                        reach = (std::min)(reach, range - (std::min)(range, u64{64_KiB}));
                    }
                }
                return cap(reach, Nx2Diag::Counter::Clamp64M);
            }
            return cap(64_MiB, Nx2Diag::Counter::Clamp64M);
        }
        const u64 next_qword = memo_size_word ? *memo_size_word : word(true);
        const u32 packed_size = static_cast<u32>(next_qword);
        const bool next_qword_is_size = static_cast<u32>(next_qword >> 32) == 0 &&
                                        packed_size != 0 &&
                                        packed_size <= memory_layout_size;
        if (next_qword_is_size) {
            return packed_size;
        }
        size_source = SizeSource::Guess8M;
        return cap(8_MiB, Nx2Diag::Counter::Clamp8M);
    }();
    // Alignment only applies to the offset of the buffer
    const u32 alignment = runtime.GetStorageBufferAlignment();
    // The shader reaches no byte past this from the pointer (see the binding size below): the
    // mapping and device range need to hold only that much.
    if (site.access_size != 0 && u64{site.access_size} + alignment - 1 < size) {
        size = site.access_size + alignment - 1;
        size_source = SizeSource::Shader;
    }
    if (native_pointer && size != 0) {
        // Stop where the mapping or its device range does: the binding is one device range.
        const u32 contiguous = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr, size));
        if (contiguous < size && site.stage != StorageBindingSite::AliasCheck) [[unlikely]] {
            memo_diag |= DiagClampContinuous;
            Nx2Diag::Note(Nx2Diag::Counter::ClampContinuous, [&] {
                return where(gpu_addr, contiguous) + fmt::format(", wanted {:#x}", size);
            });
        }
        size = contiguous;
    }

    if (Core::g_nx2_cs_readback_on.load(std::memory_order_relaxed)) {
        const u32 n = Core::g_nx2_cs_rb_count.load(std::memory_order_relaxed);
        if (n < Core::g_nx2_cs_rb_va.size()) {
            Core::g_nx2_cs_rb_va[n].store(gpu_addr);
            Core::g_nx2_cs_rb_size[n].store(size);
            Core::g_nx2_cs_rb_written[n].store(is_written ? 1 : 0);
            Core::g_nx2_cs_rb_count.store(n + 1);
        }
    }
    if (Nx2Watch::Enabled() && !Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        for (size_t i = 0; i < Core::g_nx2_watch_va.size(); ++i) {
            const u64 va = Core::g_nx2_watch_va[i].load(std::memory_order_relaxed);
            const u64 vs = Core::g_nx2_watch_va_size[i].load(std::memory_order_relaxed);
            if (va != 0 && gpu_addr < va + vs && va < gpu_addr + size) {
                LOG_INFO(HW_GPU, "DT p={} ARGSWATCH{} ssbo addr={:#x} size={:#x} argsoff={:#x} w={} cs={:016x}",
                         Core::g_nx2_present_count.load(), i, gpu_addr, size, va - gpu_addr, is_written,
                         Core::g_nx2_current_cs_hash.load());
            }
        }
    }
    if (Nx2Watch::Enabled()) {
        if (const auto d = gpu_memory->GpuToCpuAddress(gpu_addr)) {
            if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
                Nx2Watch::Add(gpu_addr, size, *d);
            } else if (const int i = Nx2Watch::FindDa(*d, size); i >= 0) {
                LOG_INFO(HW_GPU, "DT p={} WATCH{} ssbo addr={:#x} off={:#x} size={:#x} w={} cs={:016x}",
                         Core::g_nx2_present_count.load(), i, gpu_addr,
                         *d - Nx2Watch::Ranges()[i].daddr, size, is_written,
                         Core::g_nx2_current_cs_hash.load());
            }
        }
    }
    if (Core::g_nx2_trace_draw.load(std::memory_order_relaxed)) {
        const auto desc_daddr = root ? std::nullopt : gpu_memory->GpuToCpuAddress(ssbo_addr);
        const auto data_daddr = gpu_memory->GpuToCpuAddress(gpu_addr);
        const bool desc_gpu = desc_daddr && const_cast<BufferCache<P>*>(this)->IsRegionGpuModified(*desc_daddr, 16);
        const bool data_gpu = data_daddr && const_cast<BufferCache<P>*>(this)->IsRegionGpuModified(*data_daddr, size);
        LOG_INFO(HW_GPU, "DT p={} SSBO cbuf={} desc={:#x} gpu_desc={} addr={:#x} size={:#x} gpu_data={} w={}",
                 Core::g_nx2_present_count.load(), cbuf_index, ssbo_addr, desc_gpu, gpu_addr, size,
                 data_gpu, is_written);
    }
    const GPUVAddr aligned_gpu_addr = Common::AlignDown(gpu_addr, alignment);
    const u32 aligned_size = static_cast<u32>(gpu_addr - aligned_gpu_addr) + size;

    const std::optional<DAddr> aligned_device_addr = gpu_memory->GpuToCpuAddress(aligned_gpu_addr);
    if (!aligned_device_addr || size == 0) {
        LOG_DEBUG(HW_GPU, "Failed to find storage buffer for cbuf index {}", cbuf_index);
        note_null(gpu_addr, size);
        memo_finish(NULL_BINDING, 0, 0);
        return NULL_BINDING;
    }
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    ASSERT_MSG(device_addr, "Unaligned storage buffer address not found for cbuf index {}",
               cbuf_index);
    // The end address used for size calculation does not need to be aligned
    const DAddr cpu_end = Common::AlignUp(*device_addr + size, Core::DEVICE_PAGESIZE);

    u32 binding_size = static_cast<u32>(cpu_end - *aligned_device_addr);
    if (is_written) {
        binding_size = aligned_size;
    }
    // The shader's constant offsets reach past the logical size: the buffer cache keeps only that
    // range in sync (Ocarina's white flicker read stale bytes there inside a page-rounded binding).
    // Past the bound size as well (offsets start at the aligned base), the accesses are out of
    // bounds: they read 0 or are dropped. Reported once per pipeline binding, the worse one.
    report_small(size, binding_size, aligned_gpu_addr);
    const u32 report_size = binding_size;
    // Every access at a constant offset (site.access_size past the pointer): the shader reaches no
    // byte past it, so bind and keep in sync only that much. A native binding runs to the end of
    // its mapping (up to 64 MiB), and each bind marks, scans and syncs all of it.
    // The shader's offsets are its own pointer word Q plus a constant, less Q aligned down: from
    // the binding's aligned base, at most alignment - 1 + access_size, whatever Q is. Q is the
    // uniform buffer's word as the draw sees it, which can differ from the guest memory word this
    // binding was read from (a cached uniform buffer holding a GPU write), so the reach does not
    // use this pointer's own misalignment.
    if (site.access_size != 0) {
        const u64 reach = Common::AlignUp(u64{alignment} - 1 + site.access_size, u64{16});
        if (reach < binding_size) {
            binding_size = static_cast<u32>(reach);
            size_source = SizeSource::Shader;
        }
    }
    // Every write at a constant offset (site.written_size past the pointer): only that much can be
    // GPU-written. A native binding runs to the end of its mapping, and marking all of it puts
    // whatever else lives there (MKW: a pushbuffer's macro parameters, read back with a whole-GPU
    // wait every frame) under GPU ownership.
    // As for access_size, the shader's offsets come from its own pointer word: from the aligned
    // base its writes end by alignment - 1 + written_size, whatever that word is.
    u32 written_size = 0;
    if (is_written && site.written_size != 0) {
        const u64 reach = u64{alignment} - 1 + site.written_size;
        written_size = reach < binding_size ? static_cast<u32>(reach) : 0;
    }
    Binding binding{
        .device_addr = *aligned_device_addr,
        .gpu_addr = aligned_gpu_addr,
        .size = binding_size,
        .buffer_id = BufferId{},
        .written_size = written_size,
        .native = native_pointer && site.access_size == 0,
        .read_class = site.read_class,
        .size_source = static_cast<u8>(size_source),
    };
    if (defer && Common::Nx2Direct::t_read_deferred) [[unlikely]] {
        if (const std::optional<DAddr> slot = gpu_memory->GpuToCpuAddress(ssbo_addr)) {
            deferred->slot = *slot;
            deferred->next_word = word(true);
            Common::Nx2Direct::t_read_deferred = false;
            binding.deferred = true;
        }
    }
    memo_finish(binding, size, report_size);
    return binding;
}

template <class P>
TextureBufferBinding BufferCache<P>::GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                             PixelFormat format) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    TextureBufferBinding binding;
    // The shader can declare a wider image format than the guest view. A partial
    // texel has no accessible elements and Metal cannot make a zero-width view.
    const bool too_small = size != 0 && format != PixelFormat::Invalid &&
                           size < VideoCore::Surface::BytesPerBlock(format);
    if (too_small) [[unlikely]] {
        static std::atomic<u32> logged{};
        if (logged.load(std::memory_order_relaxed) < 16 &&
            logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU, "Skipping texel buffer of {} bytes for format {}", size,
                        static_cast<u32>(format));
        }
    }
    if (!device_addr || size == 0 || too_small) {
        binding.device_addr = 0;
        binding.size = 0;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.format = PixelFormat::Invalid;
    } else {
        if (!WithinGpuBlock(gpu_addr, size)) {
            // One buffer shows one run of device addresses. Behind its end lies somebody else's
            // memory: the binding ends there (the rest reads 0 and is not written), as a storage
            // binding does.
            const u64 texel = (std::max)(BytesPerBlock(format), 1U);
            const u64 run = gpu_memory->MaxContinuousRange(gpu_addr, size) / texel * texel;
            if (run != 0 && run < size) [[unlikely]] {
                static u32 logged{};
                if (logged++ < 8) {
                    LOG_WARNING(HW_GPU, "Texture buffer at {:#x} of {:#x} bytes ends after {:#x}, its end is {}",
                                gpu_addr, size, run,
                                gpu_memory->GpuToCpuAddress(gpu_addr + size - 1) ? "mapped elsewhere" : "not mapped");
                }
                size = static_cast<u32>(run);
            }
        }
        binding.device_addr = *device_addr;
        binding.size = size;
        binding.buffer_id = BufferId{};
        binding.format = format;
    }
    return binding;
}

template <class P>
std::span<const u8> BufferCache<P>::ImmediateBufferWithData(DAddr device_addr, size_t size) {
    Common::Nx2Direct::BeforeGuestRead(device_addr, size);
    const u8* const base_pointer = device_memory.GetPointer<u8>(device_addr);
    if (!HeldWords::In(device_addr, size) &&
        (IsRangeGranular(device_addr, size) ||
         base_pointer + size == device_memory.GetPointer<u8>(device_addr + size))) {
        return std::span(base_pointer, size);
    } else {
        const std::span<u8> span = ImmediateBuffer(size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return span;
    }
}

template <class P>
std::span<u8> BufferCache<P>::ImmediateBuffer(size_t wanted_capacity) {
    immediate_buffer_alloc.resize_destructive(wanted_capacity);
    return std::span<u8>(immediate_buffer_alloc.data(), wanted_capacity);
}

template <class P>
bool BufferCache<P>::HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept {
    return ((channel_state->fast_bound_uniform_buffers[stage] >> binding_index) & 1u) != 0;
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectCount() {
    auto& buffer = slot_buffers[channel_state->count_buffer_binding.buffer_id];
    return std::make_pair(&buffer, buffer.Offset(channel_state->count_buffer_binding.device_addr));
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectBuffer() {
    auto& buffer = slot_buffers[channel_state->indirect_buffer_binding.buffer_id];
    return std::make_pair(&buffer,
                          buffer.Offset(channel_state->indirect_buffer_binding.device_addr));
}

#include "video_core/buffer_cache/nx2_book_gather.inc"

} // namespace VideoCommon
