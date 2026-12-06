// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <string>
#include <fmt/format.h>

#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/memory.h"
#include "video_core/nx2_profile.h"
#include "video_core/dma_pusher.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/draw_prep.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2.h"
#include "video_core/nx2_param_watch.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_prov.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/rasterizer_interface.h"
#ifdef ARCHITECTURE_x86_64
#include "video_core/macro_turing_jit.h"
#endif

namespace Tegra {

[[gnu::noinline]] u64 ComputeLookaheadNowNs() noexcept {
    static const bool enabled = [] {
        const char* const text = std::getenv("EDEN_NX2_COMPUTE_LOOKAHEAD");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled ? VideoCommon::PipelineLog::NowNs() : 0;
}

constexpr u32 MacroRegistersStart = 0xE00;
constexpr u32 ComputeInline = 0x6D;

namespace GpfifoCapture {
namespace {

constexpr std::size_t MaxBytes = 8 * 1024 * 1024;
constexpr std::size_t MaxRecords = 4096;
constexpr std::size_t MaxRecordBytes = 64 * 1024;
constexpr std::size_t MaxEntries = 1024;
constexpr std::size_t MaxWords = 4096;
std::atomic<bool> finished{};
std::atomic<u64> failures{};
std::atomic<u64> next_submit_id{};

const std::filesystem::path& Directory() noexcept {
    static const auto directory = []() noexcept {
        try {
#ifdef _WIN32
            const auto* value = _wgetenv(L"EDEN_NX2_GPFIFO_DUMP");
            const auto path = value ? std::filesystem::path{value} : std::filesystem::path{};
#else
            const auto* value = std::getenv("EDEN_NX2_GPFIFO_DUMP");
            const auto path = value ? std::filesystem::u8path(value) : std::filesystem::path{};
#endif
            std::error_code error;
            return !path.empty() && std::filesystem::is_directory(path, error)
                       ? path : std::filesystem::path{};
        } catch (...) {
            return std::filesystem::path{};
        }
    }();
    return directory;
}

struct Store {
    std::mutex mutex;
    std::deque<std::pair<u64, std::string>> records;
    std::size_t bytes{};
    u64 sequence{}, evicted_records{}, evicted_bytes{}, truncated_records{};
};

Store& Storage() {
    static Store store;
    return store;
}

u64 Append(std::string record) {
    auto& store = Storage();
    std::scoped_lock lock{store.mutex};
    if (finished.load(std::memory_order_relaxed)) return 0;
    const auto sequence = ++store.sequence;
    record = fmt::format("record={} {}\n", sequence, record);
    if (record.size() > MaxRecordBytes) {
        const auto original = record.size();
        record.resize(MaxRecordBytes - 128);
        record += fmt::format("\nTRUNCATED record original_bytes={} limit={}\n", original, MaxRecordBytes);
        ++store.truncated_records;
    }
    while (!store.records.empty() &&
           (store.bytes + record.size() > MaxBytes || store.records.size() >= MaxRecords)) {
        store.bytes -= store.records.front().second.size();
        store.evicted_bytes += store.records.front().second.size();
        ++store.evicted_records;
        store.records.pop_front();
    }
    store.records.emplace_back(sequence, std::move(record));
    store.bytes += store.records.back().second.size();
    return sequence;
}

void AppendWords(std::string& record, std::span<const CommandHeader> commands,
                 std::size_t word_offset) {
    for (std::size_t i = 0; i < commands.size(); ++i) {
        if (commands.size() > MaxWords && i == MaxWords / 2) {
            const auto next = commands.size() - MaxWords / 2;
            record += fmt::format("\nTRUNCATED words first={} count={}\n", word_offset + i, next - i);
            i = next;
        }
        if (i % 8 == 0 || (commands.size() > MaxWords && i == commands.size() - MaxWords / 2)) {
            record += fmt::format("\nword[{}]", word_offset + i);
        }
        record += fmt::format(" {:08x}", commands[i].argument);
    }
    record += '\n';
}

}

bool Configured() noexcept {
    return !Directory().empty();
}

bool Enabled() noexcept {
    return !Directory().empty() && !finished.load(std::memory_order_relaxed);
}

u64 BeginSubmission(s32 fd, u32 ioctl, u32 variant, u64 session,
                    std::span<const u8> input, std::size_t inline_size) noexcept try {
    if (!Enabled()) return 0;
    const auto id = ++next_submit_id;
    auto record = fmt::format("submit id={} fd={} session={} ioctl={:08x} variant={} input_bytes={} inline_bytes={} params_bytes={} params=",
                             id, fd, session, ioctl, variant, input.size(), inline_size,
                             std::min<std::size_t>(24, input.size()));
    for (const auto byte : input.first(std::min<std::size_t>(24, input.size()))) {
        record += fmt::format("{:02x}", byte);
    }
    if (input.size() >= 24) {
        std::array<u32, 6> params{};
        for (std::size_t i = 0; i < 24; ++i) {
            params[i / 4] |= u32{input[i]} << ((i % 4) * 8);
        }
        record += fmt::format(" address={:x} num_entries={} flags={:08x} fence_in=({}, {})",
            u64{params[0]} | (u64{params[1]} << 32), params[2], params[3], params[4], params[5]);
    }
    Append(std::move(record));
    return id;
} catch (...) {
    ++failures;
    return 0;
}

void RecordEnqueue(u64 submit_id, s32 channel, const char* origin, CommandList& entries) noexcept try {
    if (!Enabled()) return;
    entries.capture_submit_id = submit_id;
    entries.capture_origin = origin;
    auto record = fmt::format("enqueue submit={} channel={} origin={} entries={} prefetch_words={}\n",
                             submit_id, channel, origin, entries.command_lists.size(),
                             entries.prefetch_command_list.size());
    const auto count = (std::min)(MaxEntries, entries.command_lists.size());
    for (std::size_t i = 0; i < count; ++i) {
        record += fmt::format("entry[{}] raw={:016x}\n", i, entries.command_lists[i].raw);
    }
    if (count < entries.command_lists.size()) {
        record += fmt::format("TRUNCATED entries first={} count={}\n", count,
                              entries.command_lists.size() - count);
    }
    AppendWords(record, entries.prefetch_command_list, 0);
    entries.capture_enqueue_id = Append(std::move(record));
} catch (...) {
    ++failures;
}

void Flush(const char* reason) noexcept try {
    if (!Enabled()) return;
    const auto path = Directory() / "yoshi-gpfifo.txt";
    auto& store = Storage();
    std::scoped_lock lock{store.mutex};
    if (finished.exchange(true)) return;
#ifdef _WIN32
    std::FILE* file = _wfopen(path.c_str(), L"wx");
#else
    std::FILE* file = std::fopen(path.c_str(), "wx");
#endif
    if (!file) return;
    std::fprintf(file, "GPFIFO_CAPTURE version=1 reason=%s max_bytes=%zu max_records=%zu max_record_bytes=%zu max_entries=%zu max_words=%zu\n",
                 reason, MaxBytes, MaxRecords, MaxRecordBytes, MaxEntries, MaxWords);
    std::fprintf(file, "EVICTED records=%llu bytes=%llu first_retained=%llu last_record=%llu\n",
                 static_cast<unsigned long long>(store.evicted_records),
                 static_cast<unsigned long long>(store.evicted_bytes),
                 static_cast<unsigned long long>(store.records.empty() ? 0 : store.records.front().first),
                 static_cast<unsigned long long>(store.sequence));
    std::fprintf(file, "TRUNCATED oversized_records=%llu diagnostic_failures=%llu\n",
                 static_cast<unsigned long long>(store.truncated_records),
                 static_cast<unsigned long long>(failures.load()));
    for (const auto& item : store.records) {
        std::fwrite(item.second.data(), 1, item.second.size(), file);
    }
    std::fputs("END_CAPTURE anomaly may interrupt execution before its post-state record\n", file);
    std::fclose(file);
} catch (...) {
    ++failures;
}

}

#ifdef ARCHITECTURE_x86_64
namespace {

constexpr u32 NativeBindMethod = offsetof(Engines::Maxwell3D::Regs, load_mme.start_address) / sizeof(u32);

// EDEN_NX2_GPFIFO_DUMP: a native macro bind past the uploaded positions flushes the capture.
void CheckNativeBind(u32 pointer, std::size_t positions_size, std::size_t arguments) noexcept {
    const std::size_t available = pointer < positions_size ? positions_size - pointer : 0;
    if (arguments > available) GpfifoCapture::Flush("native-bind-outside-positions-span");
}

} // namespace
#endif

DmaPusher::DmaPusher(Core::System& system_, MemoryManager& memory_manager_, Control::ChannelState& channel_state_)
    : system{system_}
    , memory_manager{memory_manager_}
    , channel_state{channel_state_}
    , signal_sync{false}
    , synced{false}
{}

DmaPusher::~DmaPusher() = default;

void DmaPusher::DispatchCalls() {
    // Draw prep worker: the memory manager's rasterizer calls from here go to this channel's
    // PrepChannel (the rasterizer is the back's); front busy time is sampled per command list.
    using Clock = std::chrono::steady_clock;
    auto& split = VideoCommon::GpuSplit::Get();
    const bool worker =
        prep != nullptr && VideoCommon::GetPrepMode() == VideoCommon::PrepMode::Worker;
    VideoCommon::PrepChannel* const previous_front = VideoCommon::t_prep_front;
    if (worker) {
        VideoCommon::t_prep_front = prep;
    }
    const bool timed = worker && VideoCommon::Nx2Perf::enabled;
    const Clock::time_point start = timed ? Clock::now() : Clock::time_point{};
    const u64 waited_before = timed ? split.FrontWaitNs() : 0;
    SCOPE_EXIT {
        VideoCommon::t_prep_front = previous_front;
        if (timed) {
            const u64 elapsed = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                    .count());
            const u64 waited = split.FrontWaitNs() - waited_before;
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepFrontBusyNs,
                                      elapsed > waited ? elapsed - waited : 0);
        }
    };
    if (prep != nullptr) {
        prep->BeginCommandList();
    }
    // The sub-index is kept: a channel suspended on a semaphore resumes inside its command list.
    dma_state.is_last_call = true;
    while (system.IsPoweredOn()) {
        if (!Step()) {
            break;
        }
    }
    if (prep != nullptr) {
        prep->SendPending();
    }
    // The channel's guest writes still waiting for the caches are applied at the end of its command
    // list, where its caches run: an idle address space must not keep them (and so the ownership
    // transfers' copy-back, Core::Memory::DeferredBackingWrites) pending.
    if (split.Active()) {
        // Draw prep: a park gated on a fence-path reduction
        // (its callback runs when the back reaches the packet, a real fence submits itself)
        // closes the command epoch where FlushCommands would submit (the Z-pass counter pause or
        // reset, render pass and copy batch end: without them OoT flashed white) but leaves the
        // submit owed. The back makes it before it sleeps (GpuSplit::PaySubmitDebt) unless another
        // submit came first; if the gate opens and the acquire still waits, it is made then.
        const bool gated = prep != nullptr && puller.PendingPassedEnd() != 0;
        park_flush_owed = gated;
        if (gated) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepParkFlushSkipped);
        }
        split.Defer([gpu = &system.GPU(), memory = &memory_manager, gated] {
            memory->FlushDeferredBackingWrites();
            if (!gated) {
                gpu->FlushCommands();
            } else if (gpu->EndCommandEpoch()) {
                VideoCommon::GpuSplit::Get().NoteSubmitOwed();
            }
            gpu->OnCommandListEnd();
        });
        split.Publish();
        return;
    }
    memory_manager.FlushDeferredBackingWrites();
    system.GPU().FlushCommands();
    system.GPU().OnCommandListEnd();
}

void DmaPusher::PayParkFlush() {
    park_flush_owed = false;
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepParkFlushPaid);
    auto& split = VideoCommon::GpuSplit::Get();
    split.Defer([gpu = &system.GPU()] {
        using EpochPay = VideoCore::EpochPay;
        switch (gpu->PayCommandEpoch()) {
        case EpochPay::Paid:
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepParkOwedPaidOther);
            break;
        case EpochPay::None:
            // Paid since (an ordinary submit): the always-submit path made no submit here
            // either.
            break;
        }
    });
    split.Publish();
}

bool DmaPusher::Step() {
    // Command reads of GPU-written guest memory (direct guest memory, Nx2Direct).
    Common::Nx2Direct::ReaderSiteScope reader_site{1};
    if (!ib_enable || dma_pushbuffer.empty()) {
        return false;
    }
    if (puller.HasPendingAcquire()) RecordCapture("acquire-resume-attempt");
    if (!puller.ResumeAcquire(*this)) {
        pb_check_wait_ns = PbCheckNowNs();
        return false;
    }

    CommandList& command_list = dma_pushbuffer.front();
    if (prep != nullptr && dma_pushbuffer_subindex == 0 && command_resume_offset == 0) {
        // A queued list's first entry: DispatchCalls runs every list queued by now, and the
        // guest may have written memory between two submits.
        prep->BeginCommandList();
    }

    const size_t prefetch_size = command_list.prefetch_command_list.size();
    const size_t command_list_size = command_list.command_lists.size();

    if (prefetch_size == 0 && command_list_size == 0) {
        dma_pushbuffer.pop();
        dma_pushbuffer_subindex = 0;
        return true;
    }

    if (prefetch_size > 0) {
        const std::span<const CommandHeader> commands{command_list.prefetch_command_list};
        command_resume_offset +=
            ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        if (puller.HasPendingAcquire()) {
            return false;
        }
        command_resume_offset = 0;
        dma_pushbuffer.pop();
        return true;
    }

    auto& current_command = command_list.command_lists[dma_pushbuffer_subindex];
    const CommandListHeader& header = current_command;
    RecordCapture("entry-begin");
    dma_state.dma_get = header.addr;
    if (prep != nullptr && header.size > 0) {
        prep->FrontRead(VideoCommon::PrepRead::Gpfifo, header.addr, u64{header.size} * sizeof(u32));
    }

    if (signal_sync) {
        // The fence that signals it may still be in the split's ring.
        VideoCommon::GpuSplit::Get().Publish();
        std::unique_lock lk(sync_mutex);
        sync_cv.wait(lk, [this]() { return synced; });
        signal_sync = false;
        synced = false;
    }

    // Provenance: a pbe record per entry (again when resumed); the work it causes, here and on
    // the split's back, carries its seq.
    u64 prov_pbe{};
    if (VideoCommon::Prov::On() && header.size > 0) {
        const bool gpu_written = Nx2HasGpuWrittenPage(
            header.addr, size_t{header.size} * sizeof(u32),
            [&](GPUVAddr page) { return memory_manager.GpuToCpuAddress(page); });
        // A submission recorded in an earlier window (or before any) is no link of this one:
        // "subw" names its window (0: not recorded).
        const u64 window = VideoCommon::Prov::Window();
        const u64 sub = command_list.prov_sub_window == window ? command_list.prov_sub : 0;
        prov_pbe = VideoCommon::Prov::Write(
            "pbe", fmt::format(R"("sub":{},"subw":{},"i":{},"va":"{:x}","da":"{:x}","w":{},)"
                               R"("gpuw":{},"ch":{},"resume":{},"level":{},"origin":"{}")",
                               sub, command_list.prov_sub_window, dma_pushbuffer_subindex,
                               u64{header.addr},
                               memory_manager.GpuToCpuAddress(header.addr).value_or(0),
                               u64{header.size}, gpu_written ? 1 : 0,
                               channel_state.bind_id, command_resume_offset,
                               u64{header.is_push_buffer}, command_list.capture_origin));
        prov_flush = nullptr;
        const VideoCommon::Prov::Origin origin{sub, prov_pbe, 0, window};
        VideoCommon::Prov::CurrentOrigin() = origin;
        if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
            split.Defer([origin] { VideoCommon::Prov::CurrentOrigin() = origin; });
        }
    }
    // The flush decision for the entry's words, and the hash of the words parsed.
    const auto prov_decision = [&](std::string_view decision,
                                   std::span<const CommandHeader> commands) {
        VideoCommon::Prov::Write(
            "pbd", fmt::format(R"("ref":{},"fl":"{}","h":"{:x}","n":{})", prov_pbe, decision,
                               VideoCommon::Prov::Hash(commands.data(), commands.size_bytes()),
                               commands.size()));
    };
    const bool gpu_parameters = header.size > 0 && command_resume_offset == 0 &&
        TryNativeGpuCommandParameters(header.addr, header.size);
    if (prov_pbe != 0 && gpu_parameters) {
        prov_decision("native", {});
    }
    // A resumed entry is read again: the words after the acquire may be new by now.
    // A safe read flushes the caches, which belong to the split's back thread while it runs
    // (the split only starts with unsafe reads; the settings can change mid-game).
    const bool use_safe = !VideoCommon::GpuSplit::Get().Active() &&
                          (Settings::IsDMALevelDefault() ? Settings::IsGPULevelHigh() : Settings::IsDMALevelSafe());
    if (header.size > 0 && !gpu_parameters) {
        if (subchannels[dma_state.subchannel] && dma_state.method_count) {
            const auto engine = subchannel_type[dma_state.subchannel];
            const bool kepler_payload = engine == Engines::EngineTypes::KeplerCompute && dma_state.method == ComputeInline && dma_state.non_incrementing;
            const bool macro_payload = engine == Engines::EngineTypes::Maxwell3D && dma_state.method >= MacroRegistersStart;
            if (kepler_payload || macro_payload) {
                const size_t words = std::min<size_t>(dma_state.method_count, header.size);
                auto* const engine_state = subchannels[dma_state.subchannel];
                // Parameters continued in an entry of their own can be arguments the GPU wrote
                // (Donkey Kong Bananza's terrain: the culling pass counts each mesh's triangles
                // into a 5-word indirect draw record and the colour pass draws with it). Read
                // without a flush, the macro sees the older guest words (a zero count, so the
                // terrain is never drawn).
                bool flushed_parameters = false;
                if (words <= 64 &&
                    (!g_nx2_ampere.load(std::memory_order_relaxed) ||
                     Nx2HasGpuWrittenPage(dma_state.dma_get, words * sizeof(u32),
                                         [&](GPUVAddr page) {
                                             return memory_manager.GpuToCpuAddress(page);
                                         }))) {
                    const GPUVAddr address = dma_state.dma_get;
                    const size_t bytes = words * sizeof(u32);
                    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::MacroParams};
                    if (memory_manager.IsMemoryDirty(address, bytes, VideoCommon::CacheType::BufferCache)) {
                        namespace Pw = VideoCommon::Nx2ParamWatch;
                        std::array<u32, 64> before{};
                        std::string owner;
                        if (Pw::Enabled()) [[unlikely]] {
                            memory_manager.ReadBlockUnsafe(address, before.data(), bytes);
                            if (const auto daddr = memory_manager.GpuToCpuAddress(address)) {
                                Pw::watch_daddr.store(*daddr, std::memory_order_relaxed);
                                if (rasterizer) {
                                    owner = rasterizer->DescribeGpuOwnership(*daddr, bytes);
                                }
                            }
                        }
                        FlushCommandReadback("parameters", address, bytes);
                        flushed_parameters = true;
                        if (Pw::Enabled()) [[unlikely]] {
                            std::array<u32, 64> after{};
                            memory_manager.ReadBlockUnsafe(address, after.data(), bytes);
                            const bool changed = std::memcmp(before.data(), after.data(), bytes) != 0;
                            static u64 flushes{}, changes{}, logged{};
                            ++flushes;
                            changes += changed ? 1 : 0;
                            if (logged < 48 || (changed && logged < 96) || (flushes & 255) == 0) {
                                ++logged;
                                LOG_INFO(HW_GPU,
                                         "ParamFlush va={:#x} words={} method={:#x} first before={:#x} "
                                         "after={:#x} changed={} (flushes {}, changed {}) owner: {}",
                                         address, words, dma_state.method, before[0], after[0],
                                         changed, flushes, changes, owner);
                            }
                        }
                        static std::atomic<u32> flush_logs{};
                        if (flush_logs.fetch_add(1) < 20) {
                            LOG_INFO(HW_GPU, "Macro parameters at {:#x} ({} words) were written by the GPU: flushed",
                                     address, words);
                        }
                    }
                }
                if (flushed_parameters) {
                    engine_state->current_dirty = false;
                } else {
                    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::MacroParams};
                    engine_state->current_dirty = memory_manager.IsMemoryDirty(dma_state.dma_get, words * sizeof(u32));
                }
            }
        }
        if (command_resume_offset == 0) {
            // A method's data continues across GP entries, whatever their level: title 4 ends a
            // main entry after a macro's first word and supplies the remaining parameters in a
            // 5-word subroutine entry.
            if (g_nx2_ampere) {
                CensusSplitEntry(command_list);
                if (static u32 split_logs{}; dma_state.method_count != 0 && split_logs < 64) {
                    ++split_logs;
                    LOG_DEBUG(HW_GPU, "Split method {:#x} ({} left) on ch {}: next entry {:#x} size {} raw {:#x} (level bit {}, priv bit {}), expected {:#x}",
                             dma_state.method, dma_state.method_count, channel_state.bind_id,
                             u64{header.addr}, u64{header.size}, header.raw, u64{header.is_push_buffer},
                             u64{header.allow_flush}, split_method_end);
                    std::array<u32, 8> next_words{};
                    std::array<u32, 4> prev_words{};
                    memory_manager.ReadBlockUnsafe(header.addr, next_words.data(),
                                             std::min<size_t>(header.size, 8) * sizeof(u32));
                    memory_manager.ReadBlockUnsafe(split_method_end - sizeof(prev_words), prev_words.data(),
                                             sizeof(prev_words));
                    LOG_DEBUG(HW_GPU, "  previous entry ends {:08x}; next entry starts {:08x}",
                              fmt::join(prev_words, " "), fmt::join(next_words, " "));
                }
            }
            if (dma_pushbuffer_subindex < command_list.submit_hashes.size()) {
                CheckSubmitHash(header, command_list, dma_pushbuffer_subindex);
            }
        }
        if (use_safe) {
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::SafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            RecordParsedEntry(header, commands);
            if (prov_pbe != 0) {
                prov_decision(prov_flush ? prov_flush : "safe", commands);
            }
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        } else {
            // Only pages the GPU wrote can hold words newer in the caches (as in
            // FlushGpuWrittenCommands); the page check is far cheaper than IsMemoryDirty.
            const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Entry};
            const bool selective_readback = g_nx2_ampere &&
                Nx2HasGpuWrittenPage(dma_state.dma_get, size_t{header.size} * sizeof(u32),
                                     [&](GPUVAddr page) {
                                         return memory_manager.GpuToCpuAddress(page);
                                     }) &&
                memory_manager.IsMemoryDirty(dma_state.dma_get,
                    size_t{header.size} * sizeof(u32), VideoCommon::CacheType::BufferCache);
            if (!selective_readback) {
                FlushGpuWrittenCommands(dma_state.dma_get, size_t{header.size} * sizeof(u32));
            }
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::UnsafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            RecordParsedEntry(header, commands);
            if (prov_pbe != 0) {
                prov_decision(selective_readback ? "selective"
                              : prov_flush       ? prov_flush
                                                 : "none",
                              commands);
            }
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset,
                                selective_readback);
        }
        if (puller.HasPendingAcquire()) {
            pb_check_wait_ns = PbCheckNowNs();
            return false;
        }
        command_resume_offset = 0;
        if (dma_state.method_count != 0) {
            split_method_end = header.addr + header.size * sizeof(u32);
        }
    }

    if (++dma_pushbuffer_subindex >= command_list_size) {
        dma_pushbuffer.pop();
        dma_pushbuffer_subindex = 0;
    } else {
        signal_sync = command_list.command_lists[dma_pushbuffer_subindex].sync && Settings::values.sync_memory_operations.GetValue();
    }

    if (signal_sync) {
        rasterizer->SignalFence([this]() {
            std::scoped_lock lk(sync_mutex);
            synced = true;
            sync_cv.notify_all();
        });
    }

    return true;
}

void DmaPusher::RecordCapture(const char* phase, std::span<const CommandHeader> commands,
                              std::size_t word_offset) const noexcept try {
    if (!GpfifoCapture::Enabled()) return;
    const CommandList* list = dma_pushbuffer.empty() ? nullptr : &dma_pushbuffer.front();
    const auto* entry = list && dma_pushbuffer_subindex < list->command_lists.size()
                            ? &list->command_lists[dma_pushbuffer_subindex] : nullptr;
    const auto raw = entry ? entry->raw : 0;
    auto record = fmt::format("{} submit={} enqueue={} origin={} channel={} entry={} entries={} prefetch_words={} raw={:016x} addr={:x} size={} fetch={} priv={} level={} sync={} word_offset={} read_words={} resume_offset={}\n",
        phase, list ? list->capture_submit_id : 0, list ? list->capture_enqueue_id : 0,
        list ? list->capture_origin : "none", channel_state.bind_id, dma_pushbuffer_subindex,
        list ? list->command_lists.size() : 0, list ? list->prefetch_command_list.size() : 0,
        raw, entry ? entry->addr.Value() : 0, entry ? entry->size.Value() : 0,
        raw & 1, (raw >> 40) & 1, (raw >> 41) & 1, raw >> 63,
        word_offset, commands.size(), command_resume_offset);
    record += fmt::format("state method={:x} subchannel={} remaining={} length_pending={} dma_get={:x} dma_word_offset={} non_incrementing={} increment_once={} last_call={} pending_acquire={} split_end={:x}\n",
        dma_state.method, dma_state.subchannel, dma_state.method_count, dma_state.length_pending,
        dma_state.dma_get, dma_state.dma_word_offset, dma_state.non_incrementing,
        static_cast<bool>(dma_increment_once), dma_state.is_last_call, puller.HasPendingAcquire(),
        split_method_end);
    for (std::size_t i = 0; i < subchannels.size(); ++i) {
        record += fmt::format("binding[{}] bound={} type={} engine={:x}\n", i, subchannels[i] != nullptr,
                              subchannels[i] ? static_cast<u32>(subchannel_type[i]) : 0,
                              reinterpret_cast<std::uintptr_t>(subchannels[i]));
    }
    GpfifoCapture::AppendWords(record, commands, word_offset);
    GpfifoCapture::Append(std::move(record));
} catch (...) {
    ++GpfifoCapture::failures;
}

size_t DmaPusher::ProcessCommands(std::span<const CommandHeader> commands, size_t word_offset,
                                 bool synchronize_parameters) {
    // The methods run here: their reads are not command reads.
    Common::Nx2Direct::ReaderSiteScope reader_site{0};
    RecordCapture("execute-begin", commands, word_offset);
    std::vector<CommandHeader> refreshed_commands;
    for (size_t index = 0; index < commands.size();) {
        if (synchronize_parameters) {
            const GPUVAddr address = dma_state.dma_get + (word_offset + index) * sizeof(u32);
            const u32 remaining_parameters = dma_state.method_count;
            if (remaining_parameters && commands.size() - index >= remaining_parameters &&
                TryNativeGpuCommandParameters(address, remaining_parameters)) {
                dma_state.dma_word_offset = (word_offset + index) * sizeof(u32);
                index += remaining_parameters;
                continue;
            }
            const size_t words = dma_state.method_count && dma_state.non_incrementing
                ? std::min<size_t>(dma_state.method_count, commands.size() - index) : 1;
            const size_t bytes = words * sizeof(u32);
            const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::StreamParams};
            if (memory_manager.IsMemoryDirty(address, bytes, VideoCommon::CacheType::BufferCache)) {
                FlushCommandReadback(dma_state.method_count ? "stream parameters" : "stream header",
                                     address, bytes);
                if (refreshed_commands.empty()) {
                    refreshed_commands.assign(commands.begin(), commands.end());
                    commands = refreshed_commands;
                }
                // A download can also refresh nearby words through readback prefetch.
                memory_manager.ReadBlockUnsafe(address, refreshed_commands.data() + index,
                                               (commands.size() - index) * sizeof(u32));
            }
        }
        // Data word of methods command
        if (dma_state.method_count && dma_state.non_incrementing) {
            auto const& command_header = commands[index]; //must ref (MUltiMethod re)
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            u32 max_write = u32(std::min<std::size_t>(index + dma_state.method_count, commands.size()) - index);
            if (g_nx2_ampere && dma_state.method < non_puller_methods) {
                max_write = 1; // a semaphore acquire may suspend the channel after any word
            }
            CallMultiMethod(&command_header.argument, max_write);
            dma_state.method_count -= max_write;
            dma_state.is_last_call = true;
            index += max_write;
        } else if (dma_state.method_count) {
            auto const command_header = commands[index]; //can copy
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            dma_state.is_last_call = dma_state.method_count <= 1;
            CallMethod(command_header.argument);
            dma_state.method += !dma_state.non_incrementing ? 1 : 0;
            dma_state.non_incrementing |= dma_increment_once;
            dma_state.method_count--;
            index++;
        } else {
            auto const command_header = commands[index]; //can copy
            // No command active - this is the first word of a new one
            switch (command_header.mode) {
            case SubmissionMode::Increasing:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = false;
                break;
            case SubmissionMode::NonIncreasing:
                SetState(command_header);
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::Inline:
                dma_state.method = command_header.method;
                dma_state.subchannel = command_header.subchannel;
                dma_state.dma_word_offset = u64(-s64(dma_state.dma_get)); // negate to set address as 0
                CallMethod(command_header.arg_count);
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::IncreaseOnce:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = true;
                break;
            default:
                break;
            }
            index++;
        }
        if (puller.HasPendingAcquire()) {
            RecordCapture("execute-suspend", {}, word_offset + index);
            return index;
        }
    }
    RecordCapture("execute-end", {}, word_offset + commands.size());
    return commands.size();
}

void DmaPusher::SetState(const CommandHeader& command_header) {
    dma_state.method = command_header.method;
    dma_state.subchannel = command_header.subchannel;
    dma_state.method_count = command_header.method_count;
}

// EDEN_NX2_SEM_WATCH=<gpu address>: log every method whose argument is the low word of an
// address in the 16 bytes there (finds the engine and method that release a semaphore).
static const u32 g_semaphore_watch = [] {
    const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
    return value ? static_cast<u32>(std::strtoull(value, nullptr, 16)) : 0U;
}();

// EDEN_NX2_PB_CHECK also keeps the last parsed entries, for DumpCurrentEntry.
static const bool g_record_parsed_entries = std::getenv("EDEN_NX2_PB_CHECK") != nullptr;

void DmaPusher::WatchArgument(u32 method, u32 argument) const {
    const u32 watch = g_semaphore_watch;
    if ((argument & ~0xfU) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} subchannel {} method {:#x} argument {:#x}",
                 channel_state.bind_id, dma_state.subchannel, method, argument);
    }
}

void DmaPusher::CallMethod(u32 argument) {
    if (g_semaphore_watch != 0) [[unlikely]] {
        WatchArgument(dma_state.method, argument);
    }
    if (dma_state.method < non_puller_methods) {
        puller.CallPullerMethod(*this, Engines::Puller::MethodCall{
            dma_state.method,
            argument,
            dma_state.subchannel,
            dma_state.method_count,
        });
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        if (!subchannel->execution_mask[dma_state.method]) {
            subchannel->method_sink.emplace_back(dma_state.method, argument);
        } else {
            VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
            subchannel->ConsumeSink(system);
            subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
#ifdef ARCHITECTURE_x86_64
            if (dma_state.method == NativeBindMethod &&
                subchannel_type[dma_state.subchannel] == Engines::EngineTypes::Maxwell3D) {
                auto& maxwell3d = *static_cast<Engines::Maxwell3D*>(subchannel);
                if (maxwell3d.GetNativeMacroEngine().native_turing) {
                    CheckNativeBind(maxwell3d.regs.load_mme.start_address_ptr,
                                    maxwell3d.GetNativeMacroPositions().size(), 1);
                }
            }
#endif
            subchannel->CallMethod(system, dma_state.method, argument, dma_state.is_last_call);
        }
    }
}

void DmaPusher::CallMultiMethod(const u32* base_start, u32 num_methods) {
    if (g_semaphore_watch != 0) [[unlikely]] {
        for (u32 i = 0; i < num_methods; ++i) {
            WatchArgument(dma_state.method + (dma_state.non_incrementing ? 0 : i), base_start[i]);
        }
    }
    if (dma_state.method < non_puller_methods) {
        puller.CallMultiMethod(*this, dma_state.method, dma_state.subchannel, base_start, num_methods, dma_state.method_count);
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
        subchannel->ConsumeSink(system);
        subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
#ifdef ARCHITECTURE_x86_64
        if (dma_state.method == NativeBindMethod &&
            subchannel_type[dma_state.subchannel] == Engines::EngineTypes::Maxwell3D) {
            auto& maxwell3d = *static_cast<Engines::Maxwell3D*>(subchannel);
            if (maxwell3d.GetNativeMacroEngine().native_turing) {
                CheckNativeBind(maxwell3d.regs.load_mme.start_address_ptr,
                                maxwell3d.GetNativeMacroPositions().size(), num_methods);
            }
        }
#endif
        subchannel->CallMultiMethod(system, dma_state.method, base_start, num_methods, dma_state.method_count);
    }
}

bool DmaPusher::TryNativeGpuCommandParameters(GPUVAddr address, size_t words) {
    if (!g_nx2_ampere.load(std::memory_order_relaxed) ||
        words == 0 || words > 1024 * 1024 / sizeof(u32) || dma_state.method_count != words ||
        dma_state.method < MacroRegistersStart ||
        !(dma_state.non_incrementing || dma_increment_once) ||
        !subchannels[dma_state.subchannel]) {
        return false;
    }
    const auto engine = subchannel_type[dma_state.subchannel];
    if (engine != Engines::EngineTypes::KeplerCompute &&
        engine != Engines::EngineTypes::Maxwell3D) return false;
    {
        const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::NativeParams};
        if (!memory_manager.IsMemoryDirty(address, words * sizeof(u32),
                                          VideoCommon::CacheType::BufferCache)) {
            return false;
        }
    }
    const bool handled = engine == Engines::EngineTypes::KeplerCompute
        ? static_cast<Engines::KeplerCompute*>(subchannels[dma_state.subchannel])
              ->TryNativeGpuMacroParameters(dma_state.method, address, words)
        : static_cast<Engines::Maxwell3D*>(subchannels[dma_state.subchannel])
              ->TryNativeGpuMacroParameters(system, dma_state.method, address, words);
    if (!handled) return false;
    dma_state.method += !dma_state.non_incrementing ? 1 : 0;
    dma_state.non_incrementing |= dma_increment_once;
    dma_state.method_count = 0;
    dma_state.is_last_call = true;
    return true;
}

void DmaPusher::FlushGpuWrittenCommands(GPUVAddr address, size_t size) {
    // Title 1 runs small command lists its culling dispatches fill in each frame. Accurate GPU
    // mode reads every command list through the caches (safe reads); here only the ones on pages
    // the GPU has written are, or their draws run with an older frame's words (trees vanish).
    if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) || size == 0) {
        return;
    }
    if (!Nx2HasGpuWrittenPage(address, size, [&](GPUVAddr page) {
            return memory_manager.GpuToCpuAddress(page);
        })) {
        return;
    }
    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Entry};
    if (memory_manager.IsMemoryDirty(address, size, VideoCommon::CacheType::BufferCache)) {
        FlushCommandReadback("entry", address, size);
    }
}

void DmaPusher::FlushCommandReadback(const char* kind, GPUVAddr address, size_t size) {
    VideoCommon::Nx2Perf::ReadbackSiteScope readback_site{VideoCommon::Nx2Perf::ReadbackSite::Dma};
    if (VideoCommon::Prov::On()) {
        prov_flush = kind;
        VideoCommon::Prov::Write("pbf", fmt::format(R"("ref":{},"kind":"{}","va":"{:x}","n":{})",
                                                    VideoCommon::Prov::CurrentOrigin().pbe, kind,
                                                    address, size));
    }
    static const bool enabled = std::getenv("EDEN_NX2_COMMAND_READBACK_TRACE") != nullptr;
    if (!enabled) {
        memory_manager.FlushRegion(address, size, VideoCommon::CacheType::BufferCache);
        return;
    }
    static u32 reported{};
    static u32 large_reported{};
    const bool report = reported++ < 128 || (size > 20 && large_reported++ < 16);
    const auto engine = subchannel_type[dma_state.subchannel];
    u32 start = ~0U;
    if (report && subchannels[dma_state.subchannel] &&
        engine == Engines::EngineTypes::Maxwell3D &&
        dma_state.method >= MacroRegistersStart) {
        const auto positions = static_cast<Engines::Maxwell3D*>(subchannels[dma_state.subchannel])
                                   ->GetNativeMacroPositions();
        start = positions[((dma_state.method - MacroRegistersStart) >> 1) % positions.size()];
    } else if (report && subchannels[dma_state.subchannel] &&
               engine == Engines::EngineTypes::KeplerCompute &&
               dma_state.method >= MacroRegistersStart) {
        start = static_cast<Engines::KeplerCompute*>(subchannels[dma_state.subchannel])
                    ->TraceNativeMacroReadback(dma_state.method);
    }
    if (report) {
        LOG_INFO(HW_GPU, "Command readback {}: engine={} channel={} method={:#x} native_start={:#x} remaining={} "
                     "address={:#x} bytes={}",
                 kind, static_cast<u32>(engine), dma_state.subchannel, dma_state.method, start,
                 dma_state.method_count, address, size);
        if (size > 20 && size <= 4096) {
            std::vector<u32> dirty;
            for (u32 offset = 0; offset < size; offset += 4) {
                if (memory_manager.IsMemoryDirty(address + offset, std::min<size_t>(4, size - offset),
                                                 VideoCommon::CacheType::BufferCache)) {
                    dirty.push_back(offset);
                }
            }
            LOG_INFO(HW_GPU, "Command readback dirty offsets: {:#x}", fmt::join(dirty, ","));
        }
    }
    const auto begin = std::chrono::steady_clock::now();
    memory_manager.FlushRegion(address, size, VideoCommon::CacheType::BufferCache);
    const auto end = std::chrono::steady_clock::now();
    static auto window = begin;
    static std::array<u64, 3> calls{}, nanoseconds{}, bytes{};
    const size_t index = engine == Engines::EngineTypes::Maxwell3D ? 0
                         : engine == Engines::EngineTypes::KeplerCompute ? 1 : 2;
    ++calls[index];
    bytes[index] += size;
    nanoseconds[index] += std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
    if (end - window >= std::chrono::seconds{5}) {
        LOG_INFO(HW_GPU, "Command readback totals: graphics {} calls {} bytes {} us; "
                         "compute {} calls {} bytes {} us; other {} calls {} bytes {} us",
                 calls[0], bytes[0], nanoseconds[0] / 1000, calls[1], bytes[1],
                 nanoseconds[1] / 1000, calls[2], bytes[2], nanoseconds[2] / 1000);
        calls.fill(0);
        bytes.fill(0);
        nanoseconds.fill(0);
        window = end;
    }
}

void DmaPusher::ReportUnboundSubchannel() {
    // Methods sent to a subchannel with no engine (no SetObject yet) are dropped.
    const u32 method = dma_state.method;
    const u32 subchannel = dma_state.subchannel;
    VideoCommon::Nx2Diag::NoteKey(VideoCommon::Nx2Diag::Counter::UnboundSubchannelMethods,
                     (u64{subchannel} << 32) | method,
                     [&] { return fmt::format("sc{}:{:#x}", subchannel, method); });
    static std::atomic<u32> reported{};
    if (reported.fetch_add(1) < 8) {
        LOG_WARNING(HW_GPU, "Dropping method {:#x} on unbound subchannel {}", dma_state.method,
                    dma_state.subchannel);
    }
}

// Read once at startup: the callers in Step store the result, a function-local static would
// add a guard check there.
static const bool g_pb_check = std::getenv("EDEN_NX2_PB_CHECK") != nullptr;

[[gnu::noinline]] u64 PbCheckNowNs() noexcept {
    return g_pb_check ? static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count())
                 : 0;
}

u32 PbGpuWriteCount(const MemoryManager& memory, GPUVAddr address, u64 words) {
    constexpr u64 PageSize = u64{1} << Nx2WrittenPageBits;
    const GPUVAddr end = address + words * sizeof(u32);
    u32 sum = 0;
    for (GPUVAddr page = address & ~(PageSize - 1); page < end; page += PageSize) {
        if (const auto device = memory.GpuToCpuAddress(page)) {
            sum += Nx2GpuWriteCount(*device, 1);
        }
    }
    return sum;
}

bool PbGpuWritePending(const MemoryManager& memory, GPUVAddr address, u64 words) {
    constexpr GPUVAddr PageSize = GPUVAddr{1} << Nx2WrittenPageBits;
    const GPUVAddr end = address + words * sizeof(u32);
    const auto pending = Common::Nx2Direct::g_write_pending;
    for (GPUVAddr at = address; at < end;) {
        const GPUVAddr stop = (std::min)(end, (at & ~(PageSize - 1)) + PageSize);
        if (const auto device = memory.GpuToCpuAddress(at)) {
            if (Nx2IsRangeGpuModified(*device, stop - at) ||
                (pending != nullptr && pending(*device, stop - at))) {
                return true;
            }
        }
        at = stop;
    }
    return false;
}

namespace {
/// EDEN_NX2_PB_CHECK=2 detail: what each word of an entry is to the parser, starting from the
/// method state carried into the entry. 'h' header, 'i' inline header (carries its data), 'a'
/// argument of method (subchannel, method).
struct PbWordRole {
    char kind;
    u32 subchannel;
    u32 method;
};

std::vector<PbWordRole> DecodePbWords(std::span<const u32> words, u32 method, u32 subchannel,
                                      u32 count, bool non_incrementing, bool increment_once) {
    std::vector<PbWordRole> roles(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        if (count != 0) {
            roles[i] = {'a', subchannel, method};
            method += non_incrementing ? 0 : 1;
            non_incrementing |= increment_once;
            --count;
            continue;
        }
        CommandHeader header{};
        header.argument = words[i];
        roles[i] = {'h', header.subchannel, header.method};
        switch (header.mode) {
        case SubmissionMode::Increasing:
        case SubmissionMode::NonIncreasing:
        case SubmissionMode::IncreaseOnce:
            method = header.method;
            subchannel = header.subchannel;
            count = header.method_count;
            non_incrementing = header.mode == SubmissionMode::NonIncreasing;
            increment_once = header.mode == SubmissionMode::IncreaseOnce;
            break;
        case SubmissionMode::Inline:
            roles[i].kind = 'i';
            break;
        default:
            break;
        }
    }
    return roles;
}
} // namespace

void DmaPusher::CheckSubmitHash(const CommandListHeader& header, const CommandList& list,
                                size_t index) {
    std::vector<u32> words(header.size);
    memory_manager.ReadBlockUnsafe(header.addr, words.data(), words.size() * sizeof(u32));
    static std::atomic<u64> checked{};
    static std::atomic<u64> changed{};
    ++checked;
    UpCensus::Add(UpCensus::C::PbChecked);
    if (HashPushbufferWords(words) != list.submit_hashes[index]) {
        if (changed.fetch_add(1) < 16) {
            LOG_WARNING(HW_GPU, "pushbuffer entry {:#x}+{:#x} changed between submit and execution",
                        header.addr.Value(), header.size.Value());
        }
        // By writer: the GPU (its pages were marked GPU-written since the submit: a list a
        // compute program or copy writes, read back before it is parsed), or the guest CPU, with
        // or without a wait of this channel since the submit (a channel waits on semaphores the
        // CPU releases once it has written the next commands). A guest rewrite on a page the GPU
        // wrote at some earlier time is counted apart: the writer is less certain there.
        const bool gpu_marked =
            index < list.submit_write_counts.size() &&
            PbGpuWriteCount(memory_manager, header.addr, words.size()) !=
                list.submit_write_counts[index];
        // No mark since the submit, but GPU data for its pages was still on its way to guest
        // memory then (a download or a direct write): the change is that data, not the guest's.
        const bool gpu_late =
            !gpu_marked && index < list.submit_pending.size() && list.submit_pending[index];
        const bool gpu_written = gpu_marked || gpu_late;
        const bool waited = pb_check_wait_ns >= list.pb_submit_ns;
        UpCensus::Add(gpu_marked ? UpCensus::C::PbChangedGpu
                      : gpu_late ? UpCensus::C::PbChangedGpuLate
                      : waited   ? UpCensus::C::PbChangedCpuWaited
                                 : UpCensus::C::PbChangedCpu);
        if (!gpu_written && Nx2HasGpuWrittenPage(header.addr, words.size() * sizeof(u32),
                                                 [&](GPUVAddr page) {
                                                     return memory_manager.GpuToCpuAddress(page);
                                                 })) {
            UpCensus::Add(UpCensus::C::PbChangedCpuOnGpuPage);
        }
        static std::atomic<u32> detail_logs{};
        if (!gpu_written && index < list.submit_words.size() && detail_logs.fetch_add(1) < 48) {
            const auto& before = list.submit_words[index];
            size_t differing = 0;
            size_t first = words.size();
            for (size_t i = 0; i < words.size() && i < before.size(); ++i) {
                if (words[i] != before[i]) {
                    ++differing;
                    first = (std::min)(first, i);
                }
            }
            LOG_INFO(HW_GPU,
                     "upcensus pb guest rewrite ch {} entry {}/{} {:#x}+{}: {} words differ, first "
                     "{} ({:#010x} -> {:#010x}), waited {}, age {} us, method {:#x} left {}",
                     channel_state.bind_id, index, list.command_lists.size(), header.addr.Value(),
                     words.size(), differing, first, first < before.size() ? before[first] : 0,
                     first < words.size() ? words[first] : 0, waited,
                     (PbCheckNowNs() - list.pb_submit_ns) / 1000, dma_state.method,
                     dma_state.method_count);
            // Each differing word as the submitted and the executed words decode it: same role
            // and method on both sides = only that register's value changed (the executed value is
            // the new one); a header or a different method = the command stream changed shape.
            const auto old_roles =
                DecodePbWords(before, dma_state.method, dma_state.subchannel,
                              dma_state.method_count, dma_state.non_incrementing,
                              dma_increment_once);
            const auto new_roles =
                DecodePbWords(words, dma_state.method, dma_state.subchannel,
                              dma_state.method_count, dma_state.non_incrementing,
                              dma_increment_once);
            size_t listed = 0;
            size_t shape_changes = 0;
            for (size_t i = 0; i < words.size() && i < before.size(); ++i) {
                if (words[i] == before[i]) {
                    continue;
                }
                const PbWordRole& o = old_roles[i];
                const PbWordRole& n = new_roles[i];
                const bool same = o.kind == 'a' && n.kind == 'a' &&
                                  o.subchannel == n.subchannel && o.method == n.method;
                shape_changes += same ? 0 : 1;
                if (listed++ < 12) {
                    LOG_INFO(HW_GPU,
                             "upcensus pb guest rewrite word {}: {:#010x} -> {:#010x}, submitted "
                             "{}/sc{}/{:#x}, executed {}/sc{}/{:#x}{}, engine type {}",
                             i, before[i], words[i], o.kind, o.subchannel, o.method, n.kind,
                             n.subchannel, n.method, same ? " (value only)" : " (shape)",
                             static_cast<u32>(subchannel_type[o.subchannel % max_subchannels]));
                }
            }
            LOG_INFO(HW_GPU, "upcensus pb guest rewrite summary: {} words, {} change the shape",
                     listed, shape_changes);
        }
    }
    if ((checked % 20000) == 0) {
        LOG_WARNING(HW_GPU, "pushbuffer check: {} of {} entries changed after submit",
                    changed.load(), checked.load());
    }
}

[[gnu::noinline]] void DmaPusher::CensusSplitEntry(const CommandList& list) const noexcept {
    if (!UpCensus::on || dma_state.method_count == 0) {
        return;
    }
    const CommandListHeader header = list.command_lists[dma_pushbuffer_subindex];
    bool resumes_later = false;
    for (size_t i = dma_pushbuffer_subindex + 1; i < list.command_lists.size(); ++i) {
        resumes_later |= list.command_lists[i].size > 0 &&
                         list.command_lists[i].addr == split_method_end;
    }
    UpCensus::SplitEntry(dma_state.method, dma_state.method_count, header.addr, header.size,
                         split_method_end, resumes_later, MacroRegistersStart);
}

void DmaPusher::RecordParsedEntry(const CommandListHeader& header,
                                  std::span<const CommandHeader> commands) {
    if (!g_record_parsed_entries) {
        return;
    }
    u64 hash = 0xcbf29ce484222325ULL;
    for (const CommandHeader& command : commands) {
        hash = (hash ^ command.argument) * 0x100000001b3ULL;
    }
    parsed_entries[parsed_entry_count++ % parsed_entries.size()] = {header.addr, static_cast<u32>(header.size), hash};
}

void DmaPusher::DumpCurrentEntry(const char* reason) {
    // Entries whose memory changed after they were parsed (the CPU rewrote them meanwhile).
    for (size_t i = 0; i < (std::min)(parsed_entry_count, parsed_entries.size()); ++i) {
        const auto& entry = parsed_entries[(parsed_entry_count - 1 - i) % parsed_entries.size()];
        std::vector<u32> words(entry.size);
        memory_manager.ReadBlockUnsafe(entry.address, words.data(), words.size() * sizeof(u32));
        u64 hash = 0xcbf29ce484222325ULL;
        for (const u32 word : words) {
            hash = (hash ^ word) * 0x100000001b3ULL;
        }
        LOG_WARNING(HW_GPU, "  parsed -{}: {:#x}+{:#x} {}", i, entry.address, entry.size,
                    hash == entry.hash ? "unchanged" : "CHANGED since parsed");
    }
    // EDEN_NX2_PB_DUMP=<file>: also write the whole command list (u64 address, u32 size and the
    // current words of every entry, then the current entry index) for offline replay.
    if (static const char* const path = std::getenv("EDEN_NX2_PB_DUMP");
        path != nullptr && !dma_pushbuffer.empty()) {
        if (std::FILE* file = std::fopen(path, "wb")) {
            const auto& lists = dma_pushbuffer.front().command_lists;
            const u64 current = dma_pushbuffer_subindex;
            const u64 count = lists.size();
            std::fwrite(&count, sizeof(count), 1, file);
            std::fwrite(&current, sizeof(current), 1, file);
            for (const CommandListHeader& header : lists) {
                const u64 address = header.addr;
                const u32 size = static_cast<u32>(header.size);
                std::vector<u32> words(size);
                memory_manager.ReadBlockUnsafe(address, words.data(), words.size() * sizeof(u32));
                std::fwrite(&address, sizeof(address), 1, file);
                std::fwrite(&size, sizeof(size), 1, file);
                std::fwrite(words.data(), sizeof(u32), words.size(), file);
            }
            std::fclose(file);
        }
    }
    LOG_WARNING(HW_GPU, "pushbuffer dump ({}): method={:#x} sub={} count={} non_inc={} get={:#x}",
                reason, dma_state.method, dma_state.subchannel, dma_state.method_count,
                dma_state.non_incrementing, dma_state.dma_get);
    if (dma_pushbuffer.empty()) {
        return;
    }
    const auto& lists = dma_pushbuffer.front().command_lists;
    const size_t first = dma_pushbuffer_subindex >= 2 ? dma_pushbuffer_subindex - 2 : 0;
    for (size_t i = first; i <= dma_pushbuffer_subindex && i < lists.size(); ++i) {
        const CommandListHeader& header = lists[i];
        LOG_WARNING(HW_GPU, "  entry {} of {}: addr={:#x} size={:#x}", i, lists.size(),
                    header.addr.Value(), header.size.Value());
        const auto device = memory_manager.GpuToCpuAddress(header.addr);
        const auto* gpu_pointer = memory_manager.GetPointer(header.addr);
        const auto* cpu_pointer = system.ApplicationMemory().GetPointerSilent(header.addr.Value());
        LOG_WARNING(HW_GPU, "    backing: address_space={} device={:#x} gpu_physical={:#x} "
                    "same_numeric_cpu_physical={:#x} same_backing={}",
                    memory_manager.GetID(), device.value_or(0),
                    gpu_pointer ? system.DeviceMemory().GetRawPhysicalAddr(gpu_pointer) : 0,
                    cpu_pointer ? system.DeviceMemory().GetRawPhysicalAddr(cpu_pointer) : 0,
                    gpu_pointer != nullptr && gpu_pointer == cpu_pointer);
        if (header.size != 0) {
            const u32 gpu_before = memory_manager.Read<u32>(header.addr);
            const u32 cpu_value = system.ApplicationMemory().Read32(header.addr.Value());
            const u32 gpu_after = memory_manager.Read<u32>(header.addr);
            LOG_WARNING(HW_GPU, "    first word before/after CPU read: gpu={:08x} cpu={:08x} gpu={:08x}",
                        gpu_before, cpu_value, gpu_after);
        }
        for (u64 word = 0; word < std::min<u64>(header.size, 0x80); word += 8) {
            std::string gpu_line;
            std::string cpu_line;
            for (u64 j = word; j < std::min<u64>(header.size, word + 8); ++j) {
                const GPUVAddr address = header.addr + j * sizeof(u32);
                const u32 gpu_value = memory_manager.Read<u32>(address);
                const u32 cpu_value = system.ApplicationMemory().Read32(address);
                gpu_line += fmt::format(" {:08x}", gpu_value);
                cpu_line += gpu_value == cpu_value ? std::string(" ........")
                                                   : fmt::format(" {:08x}", cpu_value);
            }
            LOG_WARNING(HW_GPU, "    +{:03x}:{}", word * 4, gpu_line);
            LOG_WARNING(HW_GPU, "    cpu :{}", cpu_line);
        }
    }
}

void DmaPusher::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

} // namespace Tegra
