// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <functional>

#include <algorithm>
#include <array>
#include <bit>
#include <thread>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <cstdlib>
#include <cstdio>
#include <initializer_list>
#include <atomic>
#include <deque>
#include <map>
#include <limits>
#include <optional>
#include <memory>
#include <mutex>
#include <vector>
#include <ctime>
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach_time.h>
#include <unistd.h>
#endif
#include <fmt/format.h>

#include "common/nx2_frame_timeline.h"
#include "common/nx2_mem_census.h"
#include "common/alignment.h"
#include "common/display_clock.h"
#include "common/display_hdr.h"
#include "common/div_ceil.h"
#include "common/settings.h"
#include "common/swap.h"
#include "common/nx2_sched_class.h"
#include "common/thread.h"
#include "core/core.h"
#ifdef HAS_HYPERVISOR
#include "core/arm/hypervisor/hv_gprof.h"
#endif
#include "core/hle/service/filesystem/fsp/fs_i_storage.h"
#include "core/hle/service/nx2_hdr_notifications.h"
#include "core/hle/service/nx2_image_layout.h"
#include "core/hle/service/nx2_movie_clock.h"
#include "core/hle/service/nx2_present.h"
#include "core/hle/service/nx2_video_input_queue.h"
#include "core/hle/service/nx2_video_ready.h"
#include "core/hle/service/nx2_present_queue.h"
#include "core/hle/service/nx2_sparse_region.h"
#include "core/device_memory.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/perf_stats.h"
#include "video_core/gpu.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/nx2_lc_census.h"
#include "video_core/framebuffer_config.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_client_session.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/k_system_resource.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_page_group.h"
#include "core/hle/kernel/k_resource_limit.h"
#include "core/hle/kernel/k_server_session.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_hardware_timer.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_session.h"
#include "core/hle/kernel/k_transfer_memory.h"
#include "core/hle/kernel/svc_results.h"
#include "core/memory.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/nx2_video_decoder.h"
#include "video_core/nx2.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_sgate_log.h"
#include "video_core/textures/decoders.h"
#include "core/hle/service/hle_ipc.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/hle/service/nvdrv/core/container.h"
#include "core/hle/service/nvdrv/core/syncpoint_manager.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "core/hle/service/nvdrv/nvdrv_interface.h"
#include "core/hle/service/nx2_stub_interface.h"
#include "core/hle/service/nx2_decoder_image.h"
#include "core/hle/service/sm/sm.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/service.h"

namespace Service {

// Creates a session served by `iface` and returns its client end. Unlike PushIpcInterface this
// works from a domain too, for callers that want a raw session handle.
template <class T>
inline Kernel::KClientSession* CreateRawSession(Core::System& system, HLERequestContext& ctx,
                                                std::shared_ptr<T> iface) {
    auto& kernel = system.Kernel();
    ASSERT(Kernel::GetCurrentProcess(kernel).GetResourceLimit()->Reserve(
        kernel, Kernel::LimitableResource::SessionCountMax, 1));

    auto* session = Kernel::KSession::Create(kernel);
    session->Initialize(kernel, nullptr, 0);
    Kernel::KSession::Register(kernel, session);

    auto manager =
        std::make_shared<SessionRequestManager>(kernel, ctx.GetManager()->GetServerManager());
    manager->SetSessionHandler(std::move(iface));
    ctx.GetManager()->GetServerManager().RegisterSession(&session->GetServerSession(), manager);
    return &session->GetClientSession();
}

// Replies to a TIPC request with success and raw u32 data words. ResponseBuilder::Push(Result)
// writes the CMIF two-word result, which shifts TIPC data one word past where the client reads
// it (and past the copied size); TIPC has a one-word result followed directly by the data.
inline void TipcReplyWords(HLERequestContext& ctx, std::span<const u32> words) {
    IPC::ResponseBuilder rb{ctx, static_cast<u32>(2 + words.size())};
    rb.PushRaw<u32>(ResultSuccess.raw);
    for (const u32 w : words) {
        rb.Push<u32>(w);
    }
}

inline void TipcReplyWords(HLERequestContext& ctx, std::initializer_list<u32> words) {
    TipcReplyWords(ctx, std::span<const u32>{words.begin(), words.size()});
}

// TIPC 0(u64 token) on the Switch 2 sessions: a handshake newer SDKs send first; the reply echoes
// the token. (The auto stub's reply only echoed it by leaving the request's words in place.)
inline void TipcHandshake(HLERequestContext& ctx, std::string_view session) {
    const auto* w = ctx.CommandBuffer();
    LOG_INFO(Service, "{} TIPC 0 handshake {:#x}", session, u64{w[2]} | (u64{w[3]} << 32));
    TipcReplyWords(ctx, {w[2], w[3]});
}

// Replies with success and a copied handle to a new session served by `iface`.
template <class T>
inline void ReturnRawSession(Core::System& system, HLERequestContext& ctx, std::shared_ptr<T> iface) {
    auto* client = CreateRawSession(system, ctx, std::move(iface));
    IPC::ResponseBuilder rb{ctx, 2, 1, 0};
    rb.Push(ResultSuccess);
    rb.PushCopyObjects(ctx, *client);
}

// Placeholder for the Switch 2 NVIDIA driver server (nn::nvsrv). It has no handlers, so every
// command (CMIF or TIPC) gets an empty success and is logged through the nx2: prefix.
class INx2NvsrvSession final : public ServiceFramework<INx2NvsrvSession> {
public:
    explicit INx2NvsrvSession(Core::System& system_) : ServiceFramework{system_, "nx2:nvsrv"} {}
};

class INx2GpuTimeSession final : public ServiceFramework<INx2GpuTimeSession> {
public:
    explicit INx2GpuTimeSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:gpu_time"} {
        RegisterHandlersTipc({
            {0, &INx2GpuTimeSession::Handshake, "Handshake"},
            {11, &INx2GpuTimeSession::QueryApplicationGpuTimeSpan,
             "QueryApplicationGpuTimeSpan"},
        });
    }

private:
    void Handshake(HLERequestContext& ctx) {
        TipcHandshake(ctx, "nx2:gputime");
    }

    void QueryApplicationGpuTimeSpan(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.PushRaw<u32>(IPC::ResultNotSupported.raw);
    }
};

// Placeholder for the Switch 2 syncpoint server (nn::syncpt), handed out by gsv 202. TIPC 1
// returns a u32 the SDK requires to be < 0x400 and then passes min(value, 63) to TIPC 21.
// Everything else is auto-stubbed through the nx2: prefix.
// - TIPC 0(u64): handshake, echo the token (newer SDKs).
// - TIPC 22(u32 slot): an event handle for that slot (copy handle at word 3, result at word 4).
//   NVN's NvOsEventPool asks for slots and multi-waits on them.
// - TIPC 201(slot, counter, u64 value, mode): signal the slot's event once the counter reaches
//   value. The counter is a SyncCounterId, the bitwise NOT of the host1x syncpoint id; mode 0
//   compares 32-bit wrapping, mode 1 64-bit. Eden's guest syncpoints back it.
// - TIPC 202(slot): cancel the slot's request.
class INx2SyncptSession final : public ServiceFramework<INx2SyncptSession> {
public:
    explicit INx2SyncptSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:syncpt"}, m_context{system_, "nx2:syncpt"} {
        RegisterHandlersTipc({
            {0, &INx2SyncptSession::Handshake, "Handshake"},
            {1, &INx2SyncptSession::GetCount, "GetCount (guessed)"},
            {22, &INx2SyncptSession::GetSlotEvent, "GetSlotEvent (guessed)"},
            {103, &INx2SyncptSession::QueryCounter, "QueryCounter"},
            {201, &INx2SyncptSession::RequestSlotEvent, "RequestSlotEvent (guessed)"},
            {202, &INx2SyncptSession::CancelSlotEvent, "CancelSlotEvent (guessed)"},
        });
    }

    ~INx2SyncptSession() override {
        // A registered action may be running on the GPU thread right now: mark the session dead
        // under the lock it signals under, so it can't touch a request or event closed below.
        {
            std::scoped_lock lk{m_shared->mutex};
            m_shared->alive = false;
        }
        for (auto& [slot, request] : m_requests) {
            Cancel(request);
        }
        for (auto& [slot, event] : m_events) {
            m_context.CloseEvent(event);
        }
    }

private:
    // Newer SDKs (title 1) open with TIPC 0(u64 token) and abort unless the reply echoes it.
    void Handshake(HLERequestContext& ctx) {
        TipcHandshake(ctx, "nx2:syncpt");
    }

    void GetCount(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:syncpt TIPC 1, returning 32");
        TipcReplyWords(ctx, {32});
    }

    // From changes.patch: the counter is the bitwise NOT of the host1x syncpoint id. Completed
    // values, as on the nx2:gsv syncpoint page (the client may free what the work used).
    void QueryCounter(HLERequestContext& ctx) {
        const u32 syncpoint = ~ctx.CommandBuffer()[2];
        const u64 value =
            syncpoint < HostSyncpoints
                ? system.Host1x().GetSyncpointManager().GetCompletedGuestSyncpointValue(syncpoint)
                : 0;
        LOG_DEBUG(Service, "nx2:syncpt 103 syncpoint={} value={:#x}", syncpoint, value);
        TipcReplyWords(ctx, {static_cast<u32>(value), static_cast<u32>(value >> 32), 0});
    }

    void GetSlotEvent(HLERequestContext& ctx) {
        const u32 slot = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:syncpt TIPC 22 slot={:#x}, returning an event", slot);
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    // Map nodes are stable, so a registered action can hold a reference to its request.
    struct SlotRequest {
        u32 syncpoint{};
        std::atomic<bool> pending{};
        Tegra::Host1x::SyncpointManager::ActionHandle handle{};
    };

    // Outlives the session (actions hold a reference): signalling happens under `mutex` and only
    // while `alive`.
    struct SharedState {
        std::mutex mutex;
        bool alive{true};
    };

    void RequestSlotEvent(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        const u32 slot = cmd_buf[2];
        const u32 syncpoint = ~cmd_buf[3];
        const u64 value = u64{cmd_buf[4]} | (u64{cmd_buf[5]} << 32);
        const u32 mode = cmd_buf[6];
        LOG_DEBUG(Service, "nx2:syncpt TIPC 201 slot={:#x} syncpoint={} value={:#x} mode={}", slot,
                  syncpoint, value, mode);
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        if (syncpoint >= HostSyncpoints) {
            LOG_WARNING(Service, "nx2:syncpt TIPC 201 syncpoint {} out of range, signalling",
                        syncpoint);
            event->Signal(system.Kernel());
            TipcReplyWords(ctx, {});
            return;
        }
        auto& request = m_requests[slot];
        Cancel(request);
        // A new request starts unsignalled. Slots are reused by different client objects: title 1's
        // movie player got slot 0 after NVN's fence waits had left it signalled, took that as a
        // decoded frame and aborted when the decoder had none.
        event->Clear(system.Kernel());
        request.syncpoint = syncpoint;
        request.pending = true;
        auto& manager = system.Host1x().GetSyncpointManager();
        // nx2perf: how long the guest's slot waits take (register to completion).
        std::chrono::steady_clock::time_point wait_start{};
        if (VideoCommon::Nx2Perf::enabled &&
            manager.GetCompletedGuestSyncpointValue(syncpoint) < static_cast<u32>(value)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SyncptSlotWaits);
            wait_start = std::chrono::steady_clock::now();
        }
        // The action runs on the completing thread (one action at a time), or inline if the
        // value is already reached. At completion, as the counter (103) the client rechecks.
        request.handle = manager.RegisterCompletedAction(
            syncpoint, static_cast<u32>(value),
            [shared = m_shared, &kernel = system.Kernel(), &request, event, wait_start] {
                if (wait_start != std::chrono::steady_clock::time_point{}) {
                    VideoCommon::Nx2Perf::Add(
                        VideoCommon::Nx2Perf::Counter::SyncptSlotWaitUs,
                        static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                             std::chrono::steady_clock::now() - wait_start)
                                             .count()));
                }
                std::scoped_lock lk{shared->mutex};
                if (!shared->alive) {
                    return;
                }
                event->Signal(kernel);
                request.pending = false;
            });
        TipcReplyWords(ctx, {});
    }

    void CancelSlotEvent(HLERequestContext& ctx) {
        const u32 slot = ctx.CommandBuffer()[2];
        LOG_DEBUG(Service, "nx2:syncpt TIPC 202 slot={:#x}", slot);
        if (auto it = m_requests.find(slot); it != m_requests.end()) {
            Cancel(it->second);
        }
        // nn::syncpt::sdk's cancel always waits on the slot's event after this reply, so a cancel
        // signals it like a completion, also when nothing was pending; the client rechecks the
        // counter (TIPC 103) itself. Title 1 hung forever there when the GPU thread ran a frame
        // behind (frames ahead: present waits for the previous frame) and a mid-frame wait outlasted NvOsEventPool's 100 ms,
        // and its movie player cancels each slot before its first request: signalled only for
        // pending requests, the player never got to start a movie.
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        event->Signal(system.Kernel());
        TipcReplyWords(ctx, {});
    }

    /// Returns true if the request was still pending.
    bool Cancel(SlotRequest& request) {
        const bool was_pending = request.pending.exchange(false);
        // Also when it is no longer pending: its action may still be between taking the lock and
        // signalling the event. Deregistering waits for a running action, so it never signals
        // the slot after the next request cleared its event.
        if (request.handle != 0) {
            system.Host1x().GetSyncpointManager().DeregisterCompletedAction(request.syncpoint,
                                                                            request.handle);
            request.handle = {};
        }
        return was_pending;
    }

    static constexpr u32 HostSyncpoints = 192; // Tegra::Host1x::SyncpointManager

    KernelHelpers::ServiceContext m_context;
    std::map<u32, Kernel::KEvent*> m_events;
    std::map<u32, SlotRequest> m_requests;
    std::shared_ptr<SharedState> m_shared = std::make_shared<SharedState>();
};

// Placeholder for the Switch 2 GPU session (nn::gpu::sdk), handed out by gsv 497.
// - TIPC 11: [first, last] id range (first <= min(last, 64)); ids outside it are masked out.
// - TIPC 12(id): event handle for that id (handle at word 3, result at word 4); the SDK attaches
//   it as a SystemEvent.
// - TIPC 21(id): starts an operation; the SDK then waits on the id's event. Nothing runs here, so
//   the event is signalled at once.
// - TIPC 22: another handle the SDK keeps like a session; a placeholder session is returned.
class INx2GpuSession final : public ServiceFramework<INx2GpuSession> {
public:
    explicit INx2GpuSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:gpu"}, m_context{system_, "nx2:gpu"} {
        // Memory census (M-g): the page-exact tile map for the texture cache's tile census.
        Common::MemCensus::SetTileQuery([](u64 gpu_address, u64 size) {
            return Nvidia::Devices::Nx2GpuMemoryRegistry::Get().MappedTilesIn(gpu_address, size);
        });
        RegisterHandlersTipc({
            {0, &INx2GpuSession::Handshake, "Handshake"},
            {11, &INx2GpuSession::GetIdRange, "GetIdRange (guessed)"},
            {12, &INx2GpuSession::GetIdEvent, "GetIdEvent (guessed)"},
            {21, &INx2GpuSession::Start, "Start (guessed)"},
            {22, &INx2GpuSession::OpenSubSession, "OpenSubSession (guessed)"},
            {33, &INx2GpuSession::GetCount33, "Unknown33 (u32 count)"},
            {41, &INx2GpuSession::CreateGraphicsDevice, "CreateGraphicsDevice"},
            {42, &INx2GpuSession::DestroyGraphicsDevice, "DestroyGraphicsDevice"},
            {201, &INx2GpuSession::GetUserPartition, "GetUserPartition (newer SDKs)"},
            {202, &INx2GpuSession::GetGsvPartition, "GetGsvPartition (newer SDKs)"},
            {203, &INx2GpuSession::GetVaRange, "GetVaRange (guessed)"},
            // Sub-session commands (gpu 22 hands out a second session to this same object).
            {101, &INx2GpuSession::SubRegisterMemory, "CreateGpuAccessibleMemory"},
            {102, &INx2GpuSession::SubDestroyMemory, "DestroyGpuAccessibleMemory (guessed)"},
            {211, &INx2GpuSession::SubSubmitJob, "NormalMapGpuMemory4K"},
            {212, &INx2GpuSession::SubModifyKind, "NormalModifyMemoryKind4K"},
            {213, &INx2GpuSession::SubUnmapJob, "NormalUnmapGpuMemory4K"},
            {214, &INx2GpuSession::SubCreateGpuOnlyRegion, "CreateSparseRegion"},
            {215, &INx2GpuSession::SubDestroySparseRegion, "DestroySparseRegion"},
            {216, &INx2GpuSession::SubSparseMap, "ExecuteSparseMapRequests"},
        });
        Tegra::Nx2SetSparseBacking([this](u64 gpu_address, u64 size, const u8* data) {
            BackSparseWrite(gpu_address, size, data);
        });
    }

    ~INx2GpuSession() override {
        // Waits for a backing the GPU thread may be doing.
        Tegra::Nx2SetSparseBacking({});
        // Stale backings host threads left to the service thread (and regions the GPU is done
        // with) are not freed by a later 214/215 any more.
        FreeReleasedRegions();
        for (auto* event : m_events) {
            if (event != nullptr) {
                m_context.CloseEvent(event);
            }
        }
    }

private:
    static constexpr u32 NumIds = 32;

    Kernel::KEvent* EventFor(u32 id) {
        id %= NumIds;
        if (m_events[id] == nullptr) {
            m_events[id] = m_context.CreateEvent(fmt::format("nx2:gpu:Event{}", id));
        }
        return m_events[id];
    }

    void GetIdRange(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 11, returning [0, {}]", NumIds - 1);
        TipcReplyWords(ctx, {0, NumIds - 1});
    }

    void GetIdEvent(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 12 id={}", id);
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, EventFor(id)->GetReadableEvent());
    }

    void Start(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 21 id={}, signalling completion", id);
        EventFor(id)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    void Handshake(HLERequestContext& ctx) {
        TipcHandshake(ctx, "nx2:gpu");
    }

    // 41(u64 name "NvRmGpu", u64 flags, u64 label): u32 device id that later NvRm calls name.
    // Id 0 is invalid to the SDK. Only flags 0 has been seen.
    void CreateGraphicsDevice(HLERequestContext& ctx) {
        const auto* b = ctx.CommandBuffer();
        const u64 name = u64{b[2]} | (u64{b[3]} << 32);
        const u64 flags = u64{b[4]} | (u64{b[5]} << 32);
        u32 id = 0;
        for (u32 candidate = 1; candidate < m_devices.size(); ++candidate) {
            if (!m_devices[candidate]) {
                m_devices[candidate] = true;
                id = candidate;
                break;
            }
        }
        LOG_INFO(Service, "nx2:gpu 41 create graphics device name={:#x} flags={:#x} -> id {}", name,
                 flags, id);
        IPC::ResponseBuilder rb{ctx, 3};
        rb.Push(id != 0 ? ResultSuccess : Kernel::ResultOutOfResource);
        rb.Push(id);
    }

    void DestroyGraphicsDevice(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2] & 0xff;
        const bool existed = id < m_devices.size() && std::exchange(m_devices[id], false);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(existed ? ResultSuccess : Kernel::ResultNotFound);
    }

    void GetCount33(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 33 [2]={:#x}, returning 1", ctx.CommandBuffer()[2]);
        TipcReplyWords(ctx, {1});
    }

    // Used by nn::gpu::sdk::CreateGpuAddressSpace: three u64s after the result, a kind (< 5, 0 =
    // none) and the GPU VA range of the in-process VirtualMachine that serves AllocSpace
    // (nn::gpu::sdk::util::ExecuteVirtualMachineAllocSpace). NVN reserves fixed VA in
    // [Nx2GpuVaStart, Nx2GpuVaEnd) = [128 MiB, 768 GiB): reported, and AllocAsEx's page tables
    // cover it.
    void GetVaRange(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 203 [2]={:#x}", ctx.CommandBuffer()[2]);
        constexpr u64 kind = 1;
        constexpr u64 start = Tegra::Nx2GpuVaStart;
        constexpr u64 size = Tegra::Nx2GpuVaEnd - start;
        TipcReplyWords(ctx, {static_cast<u32>(kind), static_cast<u32>(kind >> 32),
                             static_cast<u32>(start), static_cast<u32>(start >> 32),
                             static_cast<u32>(size), static_cast<u32>(size >> 32)});
    }

    // Newer SDKs (title 1) query the address space's user and gsv partitions with 201/202(id):
    // two u64s each, stored as the partition's min/max. The user value works whether it is read
    // as (start, size) or (min, max). Title 4 never needed the gsv partition, so it stays empty.
    void GetUserPartition(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 201 [2]={:#x}", ctx.CommandBuffer()[2]);
        constexpr u64 first = Tegra::Nx2GpuVaStart;
        constexpr u64 second = Tegra::Nx2GpuVaEnd - first;
        TipcReplyWords(ctx, {static_cast<u32>(first), static_cast<u32>(first >> 32),
                             static_cast<u32>(second), static_cast<u32>(second >> 32)});
    }

    // An empty partition is min = ~0, max = 0 (min > max): an SDK that gets (0, 0) reads a
    // one-byte partition at address 0 and aborts in nn::gpu::sdk.
    void GetGsvPartition(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 202 [2]={:#x}, empty", ctx.CommandBuffer()[2]);
        TipcReplyWords(ctx, {~0U, ~0U, 0, 0});
    }

    void OpenSubSession(HLERequestContext& ctx) {
        // Served by this object so sub-session jobs can signal the per-id events.
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 22, returning a sub-session on nx2:gpu");
        ReturnRawSession(system, ctx, std::static_pointer_cast<INx2GpuSession>(shared_from_this()));
    }

    // Sub 101: (start u64, last u64, flags...) after CreateGpuAccessibleMemory's svc 0x80.
    void SubRegisterMemory(HLERequestContext& ctx) {
        const auto* b = ctx.CommandBuffer();
        const u64 start = u64{b[2]} | (u64{b[3]} << 32);
        const u64 last = u64{b[4]} | (u64{b[5]} << 32);
        LOG_DEBUG(Service, "nx2:gpu sub 101 start={:#x} last={:#x} [6]={:#x} [7]={:#x}", start,
                    last, b[6], b[7]);
        if (last > start) {
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Register(start, last - start + 1);
            // Two-page regions hold queue semaphores: GPU releases go to the second page, waits
            // read the first (see video_core/nx2.h).
            if (last - start + 1 == 0x2000) {
                Tegra::Nx2AddSemaphoreRegion(start);
                LOG_DEBUG(Service, "nx2:gpu semaphore page {:#x} mirrored to {:#x}", start + 0x1000,
                         start);
            }
        }
        // nn::gpu::sdk::CreateGpuAccessibleMemory stores word 3 of the reply as the
        // GpuMemoryHandle that later map jobs (211) name.
        const u32 handle = m_next_memory_handle++;
        m_memory[handle] = {start, last - start + 1};
        if (std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr) {
            LOG_INFO(Service, "nx2:gpu mapping register handle={} cpu={:#x} size={:#x}",
                     handle, start, last - start + 1);
        }
        TipcReplyWords(ctx, {handle});
    }

    // Jobs that complete through a job-slot event (word Slot of the request), like 211.
    template <size_t Slot>
    void SubSlotJob(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_DEBUG(Service, "(STUBBED) nx2:gpu {} words {:08x} slot={}", ctx.GetCommand(),
                 fmt::join(std::span<const u32>{w + 2, 18}, " "), w[Slot]);
        EventFor(w[Slot])->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 211: job submission (nn::gpu::sdk job tracking). Word 2 is a constant id; word 17 is
    // the job slot whose event (gpu TIPC 12) the SDK then waits on. Nothing runs here, so
    // complete it at once.
    void SubSubmitJob(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        const u32 slot = cmd_buf[17];
        const u64 a = u64{cmd_buf[3]} | (u64{cmd_buf[4]} << 32);
        const u64 b = u64{cmd_buf[5]} | (u64{cmd_buf[6]} << 32);
        const u64 c = u64{cmd_buf[8]} | (u64{cmd_buf[9]} << 32);
        // Words 3-4: first GPU address, 5-6: last, 7: memory handle, 8-9: offset into it.
        const u32 handle = cmd_buf[7];
        LOG_DEBUG(Service, "nx2:gpu 211 map [{:#x}, {:#x}] handle={} offset={:#x} slot={}", a, b,
                 handle, c, slot);
        if (const auto it = m_memory.find(handle); it != m_memory.end() && b > a) {
            // Also at the memory's own address: an earlier 213 may have unmapped the mapping 101
            // made there.
            const u64 cpu = it->second.address + c;
            if (std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr) {
                LOG_INFO(Service, "nx2:gpu mapping job handle={} gpu={:#x} cpu={:#x} size={:#x}",
                         handle, a, cpu, b - a + 1);
            }
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().MapAt(a, cpu, b - a + 1);
        } else {
            LOG_WARNING(Service, "nx2:gpu 211 map of unknown handle {}", handle);
        }
        EventFor(slot)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 212 (nn::gpu::sdk::NormalModifyMemoryKind4K, behind NvRmGpuMappingModify): word 2 the
    // address space, 3-4 first GPU address, 5-6 last, 7 the wanted (compressible) kind, 8 the
    // fallback kind, 9 a sync flag, 10 the job slot. The reply's word 3 is the kind applied. Kinds
    // do not matter to the emulated GPU, so keep the mapping and report the wanted kind.
    void SubModifyKind(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        const u32 kind = w[7] & 0xff;
        LOG_DEBUG(Service, "nx2:gpu 212 modify [{:#x}, {:#x}] kind={:#x} fallback={:#x} slot={}",
                  first, last, kind, w[8] & 0xff, w[10]);
        EventFor(w[10])->Signal(system.Kernel());
        TipcReplyWords(ctx, {kind});
    }

    // Sub 213: words 3-4 first GPU address, 5-6 last, job slot in word 8.
    void SubUnmapJob(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        LOG_DEBUG(Service, "nx2:gpu 213 unmap [{:#x}, {:#x}] slot={}", first, last, w[8]);
        if (last > first) {
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Unmap(first, last - first + 1);
        }
        SignalAfterGpu(w[8]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Signals a job slot's event once the GPU thread has run everything queued so far, as the
    // console's graphics server completes unmap jobs behind the submitted work.
    void SignalAfterGpu(u32 slot) {
        auto* const event = EventFor(slot);
        system.GPU().RunInOrder([this, event] { event->Signal(system.Kernel()); });
    }

    // Sub 102: word 2 is the memory handle 101 returned, word 3 the job slot. The game frees the
    // memory (svc 0x80 clears GPU access) and reuses it as ordinary heap right after, so nothing
    // on the GPU side may keep it: drop the mapping 101 made at its own address and every other
    // GPU range still mapped into it (Nx2GpuMemoryRegistry::Unregister).
    void SubDestroyMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 handle = w[2];
        if (const auto it = m_memory.find(handle); it != m_memory.end()) {
            const auto [address, size] = it->second;
            if (std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr) {
                LOG_INFO(Service, "nx2:gpu mapping destroy handle={} cpu={:#x} size={:#x}",
                         handle, address, size);
            }
            LOG_DEBUG(Service, "nx2:gpu 102 destroy handle={} [{:#x}, +{:#x}] slot={}", handle,
                      address, size, w[3]);
            if (size != 0) {
                RegistryCalls restores;
                std::vector<std::pair<u64, u64>> others;
                {
                    // The game's tiles of this memory in GPU-only regions are forgotten.
                    std::scoped_lock lk{m_region_mutex};
                    std::vector<std::pair<u64, u64>> tiles;
                    for (const auto& [tile_address, tile] : m_gpu_only_tiles) {
                        if (tile.memory_handle == handle) {
                            tiles.emplace_back(tile_address, tile.size);
                        }
                    }
                    for (const auto& [tile_address, tile_size] : tiles) {
                        DropGpuOnlyTiles(tile_address, tile_size, false, restores);
                    }
                }
                auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
                registry.Unregister(address, size, &others);
                {
                    // Only what still reached this memory: where it lay in a GPU-only region, the
                    // region's own memory shows again; a sparse region's tile is gone.
                    std::scoped_lock lk{m_region_mutex};
                    for (const auto& [gpu_address, range_size] : others) {
                        if (const auto backing = OwnBackingOf(gpu_address, range_size)) {
                            restores.push_back([&registry, gpu_address, own = *backing, range_size] {
                                registry.MapAt(gpu_address, own, range_size);
                            });
                            continue;
                        }
                        auto region = m_sparse_regions.upper_bound(gpu_address);
                        if (region == m_sparse_regions.begin()) {
                            continue;
                        }
                        --region;
                        if (gpu_address - region->first < region->second.size) {
                            m_tile_bytes -= region->second.MarkTiles(gpu_address - region->first,
                                                                     range_size, false,
                                                                     Core::Memory::YUZU_PAGESIZE) *
                                            Core::Memory::YUZU_PAGESIZE;
                        }
                    }
                }
                for (auto& restore : restores) {
                    restore();
                }
                for (const auto& [gpu_address, range_size] : others) {
                    Tegra::UpCensus::Add(Tegra::UpCensus::C::DestroyOtherRanges);
                    // The first 32, then every 1000th.
                    const u64 seen = m_destroy_others.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (seen <= 32 || seen % 1000 == 0) {
                        LOG_WARNING(Service,
                                    "nx2:gpu 102 destroy of memory {} [{:#x}, +{:#x}]: GPU range "
                                    "[{:#x}, +{:#x}] was still mapped into it ({} so far)",
                                    handle, address, size, gpu_address, range_size, seen);
                    }
                }
            }
            if (size == 0x2000) {
                Tegra::Nx2RemoveSemaphoreRegion(address);
            }
            m_memory.erase(it);
        } else {
            LOG_WARNING(Service, "nx2:gpu 102 destroy of unknown handle {}", handle);
        }
        SignalAfterGpu(w[3]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 214: GPU-only memory [start, last] (words 3-6, job slot in word 11). The graphics
    // server backs it itself: the client never maps anything there but renders into it (title 4
    // keeps its render targets in six 300 MB regions at 0x81_0000_0000). Back each region with
    // kernel memory placed in the process's alias code region and map that for the GPU.
    //
    // 214 and 215 change the service's state under m_region_mutex and call the registry and the GPU
    // queue after it: the registry's listeners queue work for the GPU thread, which waits for room
    // in a full queue, and the GPU thread takes m_region_mutex in BackSparseWrite. Holding it across
    // them stopped Mario Kart World at its first load screen. Freeing, allocating and mapping memory
    // wait on the guest page table lock, so they are not under it either (see AllocateGpuOnlyBacking).
    void SubCreateGpuOnlyRegion(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 start = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        const u32 slot = w[11];
        LOG_DEBUG(Service, "nx2:gpu 214 words {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
                 w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12]);
        if (last > start && ((last + 1 - start) % Core::Memory::YUZU_PAGESIZE) == 0) {
            const u64 size = last + 1 - start;
            FreeReleasedRegions();
            // A title may create the same region again from the same start with a different size,
            // without 215 (upstream d1fed516b7: Mario Kart World walks 300 MB -> 600 MB -> 1 GB on
            // the same address): the earlier region goes first, as 215 would drop it.
            u64 old_size = 0;
            {
                std::scoped_lock lk{m_region_mutex};
                if (const auto old = m_sparse_regions.find(start); old != m_sparse_regions.end()) {
                    old_size = old->second.size;
                } else if (const auto range = m_gpu_only_ranges.find(start);
                           range != m_gpu_only_ranges.end()) {
                    old_size = range->second;
                }
            }
            if (old_size != 0) {
                LOG_INFO(Service, "nx2:gpu 214 region at {:#x} made again ({:#x} -> {:#x} bytes): "
                                  "the earlier one is dropped first",
                         start, old_size, size);
                DestroyRegion(start, start + old_size - 1);
            }
            if ((w[7] & SparseRegionFlag) != 0) {
                // Title 1's terrain texture arrays and layer pools (170 MB-5.8 GB, mostly empty):
                // backed whole, they ran the pool dry and the later ones got no memory at all.
                // The region gets a device range of its own, unbacked pages read zero, and
                // BackSparseWrite gives a block memory before the GPU writes into it. The registry
                // knows the region before the service records it, so no block is backed for a
                // region the registry lacks.
                if (Nvidia::Devices::Nx2GpuMemoryRegistry::Get().CreateSparse(start, size)) {
                    std::scoped_lock lk{m_region_mutex};
                    m_sparse_regions.emplace(start, SparseRegion{size, ++m_sparse_generation});
                    // Ordinary mappings over the region (job 211) put memory there that is not
                    // zero: their blocks start as written (the state is published with them
                    // marked, the span widened last), and later ones mark theirs in MapAt.
                    Nvidia::Devices::Nx2GpuMemoryRegistry::Get().WithMappingsIn(
                        start, size, [&](std::span<const std::pair<u64, u64>> overlays) {
                            Tegra::Nx2SparseRegionCreated(start, size, SparseBlockSize, overlays);
                            Tegra::Nx2AddSparseSpan(start, size);
                        });
                    LOG_INFO(Service, "nx2:gpu 214 sparse region [{:#x}, {:#x}] backed as the GPU writes it",
                             start, last);
                }
            } else if (auto backing = AllocateGpuOnlyBacking(size, true, false)) {
                const u64 address = backing->address;
                {
                    std::scoped_lock lk{m_region_mutex};
                    RegisterGpuOnlyBacking(start, std::move(*backing));
                    m_gpu_only_ranges[start] = size; // where 216 maps the game's own memory
                    LOG_INFO(Service, "nx2:gpu 214 GPU-only region [{:#x}, {:#x}] backed at {:#x} "
                                      "({} MiB of GPU-only memory in use, peak {} MiB)",
                             start, last, address, m_gpu_only_bytes >> 20, m_gpu_only_peak >> 20);
                }
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().MapAt(start, address, size);
            }
        } else {
            LOG_WARNING(Service, "nx2:gpu 214 unexpected region [{:#x}, {:#x}]", start, last);
        }
        EventFor(slot)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 215 (nn::gpu::sdk::DestroySparseRegion): words 3-6 the range, word 8 the job slot, like
    // 213. Drop the GPU mapping, then the backing 214 added: its SMMU mapping (in GPU-thread
    // order) and, once the GPU thread is past that, its pages. Kept allocated, title 1 ran the
    // pool dry within minutes and later regions had no memory at all (GPU writes to them lost).
    void SubDestroySparseRegion(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        LOG_DEBUG(Service, "nx2:gpu 215 destroy sparse region [{:#x}, {:#x}] words {:#x} {:#x} {:#x} {:#x}",
                 first, last, w[1], w[2], w[7], w[8]);
        // last is inclusive. A range past the GMMU is refused whole: the page tables keep it
        // mapped (PageTableOp), so releasing its backing would free memory still mapped.
        if (last > first && last >= Tegra::Nx2GpuAddressSpaceSize) {
            LOG_ERROR(Service,
                      "nx2:gpu 215 region [{:#x}, {:#x}] extends past the {:#x}-byte GPU address "
                      "space; leaving it mapped",
                      first, last, Tegra::Nx2GpuAddressSpaceSize);
            SignalAfterGpu(w[8]);
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(ResultSuccess);
            return;
        }
        FreeReleasedRegions();
        DestroyRegion(first, last);
        SignalAfterGpu(w[8]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Drops the region at first (215, or 214 creating it again): the GPU mapping goes first, then
    // the backing 214 added, as SubDestroySparseRegion describes. Call it without m_region_mutex.
    void DestroyRegion(u64 first, u64 last) {
        if (last <= first) {
            return;
        }
        const u64 size = last - first + 1;
        bool sparse_region = false;
        bool released = true;
        struct Backing {
            u64 cpu_address;
            u64 size;
            std::shared_ptr<std::atomic<bool>> done;
        };
        std::vector<Backing> backings;
        RegistryCalls calls;
        {
            // Only the service's own state here; the registry and the GPU queue after it.
            std::scoped_lock lk{m_region_mutex};
            if (m_gpu_only_ranges.erase(first) != 0) {
                // The game's tiles in it are forgotten with it (the unmap below takes them).
                // Reuse the first old GPU packet, never a new mandatory queue
                // slot or a service-thread wait. Recreation may already have
                // installed a shorter service extent when this record runs.
                DropGpuOnlyTiles(first, size, false, calls, true);
                calls.push_back([this, first, size, capture = calls.empty()] {
                    system.GPU().RunInOrder([&gpu = system.GPU(), first, size, capture] {
                        if (capture) gpu.PreserveTiles(first, size, true);
                        Tegra::Nx2GpuOnlyRegionDestroyed(first);
                    });
                });
                m_shared_regions.erase(first);
                std::erase_if(m_shared_memory,
                              [first](const auto& entry) { return entry.second == first; });
            }
            if (const auto sparse = m_sparse_regions.find(first); sparse != m_sparse_regions.end()) {
                if (sparse->second.size == size) {
                    sparse_region = true;
                    m_tile_bytes -= Core::Memory::YUZU_PAGESIZE *
                                    static_cast<u64>(std::count(sparse->second.tile_pages.begin(),
                                                                sparse->second.tile_pages.end(),
                                                                true));
                    m_sparse_regions.erase(sparse);
                    m_region_cv.notify_all();
                    Tegra::Nx2SparseRegionDestroyed(first);
                } else {
                    LOG_ERROR(Service, "nx2:gpu 215 range [{:#x}, {:#x}] does not match its sparse region",
                              first, last);
                    released = false;
                }
            }
            // The region's backing: all of it, or the blocks a sparse region got as it was written.
            for (auto region = m_gpu_only_regions.lower_bound(first);
                 released && region != m_gpu_only_regions.end() && region->first <= last;) {
                if (region->first + region->second.size - 1 > last) {
                    ++region;
                    continue;
                }
                auto done = std::make_shared<std::atomic<bool>>(false);
                backings.push_back({region->second.cpu_address, region->second.size, done});
                m_released_regions.push_back({std::move(region->second), done});
                region = m_gpu_only_regions.erase(region);
            }
        }
        // (What the texture cache lists for the region goes before the page table does.)
        for (auto& call : calls) {
            call();
        }
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        if (released) {
            if (!sparse_region) {
                registry.Unmap(first, size);
            } else if (!registry.DestroySparse(first, size)) {
                LOG_ERROR(Service, "nx2:gpu 215 sparse region [{:#x}, {:#x}] unknown to the registry",
                          first, last);
            }
        }
        for (const auto& backing : backings) {
            registry.ReleaseBacking(backing.cpu_address, backing.size,
                                    [&sys = system, backing, first, size] {
                sys.GPU().RunInOrder([&sys, backing, first, size] {
                    sys.Host1x().MemoryManager().preserves.Acknowledge(
                        {backing.cpu_address, backing.size}, backing.done, {first, size});
                });
            });
        }
    }

    /// Registry calls a change needs, made once m_region_mutex is released (the registry's
    /// listeners queue work for the GPU thread, which takes m_region_mutex in BackSparseWrite).
    using RegistryCalls = std::vector<std::function<void()>>;

    // Sub 216 (nn::gpu::sdk::ExecuteSparseMapRequests, behind nvnMemoryPoolMapVirtual and NvRm's
    // remap): an A buffer of SparseMapRequests and a B buffer that gets the kind applied to each;
    // word 8-9 is 1, 10 the address space, 11-12 the request size (40), 13 a sync flag, 14 the job
    // slot. The reply is the number of requests done. This is how the game commits and releases
    // its sparse texture tiles: a map points a tile at its own memory (sub 101), an unmap makes it
    // read zero again. A region the game maps tiles into needs no memory of its own.
    void SubSparseMap(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 slot = w[14];
        const auto data = ctx.BufferDescriptorA().empty() ? std::span<const u8>{} : ctx.ReadBufferA(0);
        const size_t count = data.size() / sizeof(SparseMapRequest);
        std::vector<u8> kinds(count);
        FreeReleasedRegions();
        RegistryCalls calls;
        {
            std::scoped_lock lk{m_region_mutex};
            ++m_tile_calls;
            for (size_t i = 0; i < count; ++i) {
                SparseMapRequest request;
                std::memcpy(&request, data.data() + i * sizeof(SparseMapRequest), sizeof(request));
                kinds[i] = request.kind;
                ApplySparseMapRequest(request, calls);
            }
            Common::MemCensus::Set(Common::MemCensus::Gauge::TileBytes, m_tile_bytes);
            Common::MemCensus::Set(Common::MemCensus::Gauge::TileMaps, m_tile_maps);
            Common::MemCensus::Set(Common::MemCensus::Gauge::TileUnmaps, m_tile_unmaps);
            Common::MemCensus::Set(Common::MemCensus::Gauge::GpuOnlyTileBytes, m_gpu_only_tile_bytes);
            // The first requests, then at most every 30 s.
            const auto now = std::chrono::steady_clock::now();
            if (count != 0 && (m_tile_requests == count ||
                               now - m_tile_log_time >= std::chrono::seconds{30})) {
                m_tile_log_time = now;
                LOG_INFO(Service, "nx2:gpu 216: {} calls, {} maps, {} unmaps; {} MiB of sparse tiles "
                                  "and {} MiB in GPU-only regions mapped, {} maps into regions that "
                                  "keep their own memory left out; {} MiB of sparse blocks backed, {} "
                                  "MiB released",
                         m_tile_calls, m_tile_maps, m_tile_unmaps, m_tile_bytes >> 20,
                         m_gpu_only_tile_bytes >> 20, m_tile_kept, m_sparse_backed_bytes >> 20,
                         m_sparse_released_bytes >> 20);
            }
        }
        for (auto& call : calls) {
            call();
        }
        if (!ctx.BufferDescriptorB().empty() && count != 0) {
            ctx.WriteBufferB(kinds.data(), kinds.size(), 0);
        }
        SignalAfterGpu(slot);
        TipcReplyWords(ctx, {static_cast<u32>(count), static_cast<u32>(u64{count} >> 32)});
    }

    // nn::gpu::sdk::SparseMapRequest (216), filled from NvRm's nvgpu_as_remap_op.
    struct SparseMapRequest {
        u64 gpu_address;
        u64 size;
        u8 no_write;
        u8 cacheable;
        u8 unknown_12;
        u8 kind;          ///< Wanted: the compressible kind if there is one
        u8 fallback_kind; ///< The incompressible kind
        u8 unknown_15;    ///< Remap op flag bit 15
        u16 padding_16;
        u32 memory_handle; ///< Sub 101's handle; 0 unmaps the range
        u32 padding_1c;
        u64 offset; ///< Into that memory
    };
    static_assert(sizeof(SparseMapRequest) == 40);

    // Needs m_region_mutex; the registry calls go to `calls`.
    void ApplySparseMapRequest(const SparseMapRequest& request, RegistryCalls& calls) {
        using Core::Memory::YUZU_PAGESIZE;
        ++m_tile_requests;
        Tegra::UpCensus::Add(Tegra::UpCensus::C::SparseMapRequests);
        if (request.size == 0) {
            return;
        }
        const u64 gpu_address = request.gpu_address;
        const u64 size = request.size;
        if (size > std::numeric_limits<u64>::max() - gpu_address) {
            LOG_WARNING(Service, "nx2:gpu 216 [{:#x}, +{:#x}] wraps the address space", gpu_address,
                        size);
            return;
        }
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        auto it = m_sparse_regions.upper_bound(gpu_address);
        SparseRegion* region = nullptr;
        u64 start = 0;
        if (it != m_sparse_regions.begin()) {
            --it;
            if (size <= it->second.size && gpu_address - it->first <= it->second.size - size) {
                start = it->first;
                region = &it->second;
            }
        }
        if (const auto gpu_only = GpuOnlyRegionOf(gpu_address, size)) {
            ApplyGpuOnlyRequest(*gpu_only, request, calls);
            return;
        }
        if (request.memory_handle == 0) {
            ++m_tile_unmaps;
            LOG_DEBUG(Service, "nx2:gpu 216 unmap [{:#x}, +{:#x}]", gpu_address, size);
            if (region != nullptr) {
                // Memory census: do the game's unmaps cover whole 16 KiB host tiles?
                namespace MC = Common::MemCensus;
                constexpr u64 HostTile = u64{16} << 10;
                MC::Add((gpu_address | size) % HostTile == 0 ? MC::Gauge::TileUnmapWhole
                                                             : MC::Gauge::TileUnmapPartial,
                        1);
                MC::Add(MC::Gauge::TileUnmapBytes, size);
                if (!region->tiles) {
                    StartTiles(start, *region, calls);
                }
                calls.push_back([&registry, gpu_address, size] {
                    registry.MapSparseTile(gpu_address, 0, size);
                });
                m_tile_bytes -=
                    region->MarkTiles(gpu_address - start, size, false, YUZU_PAGESIZE) * YUZU_PAGESIZE;
            } else {
                calls.push_back([&registry, gpu_address, size] { registry.Unmap(gpu_address, size); });
            }
            return;
        }
        ++m_tile_maps;
        const auto memory = m_memory.find(request.memory_handle);
        if (memory == m_memory.end() || request.offset > memory->second.size ||
            size > memory->second.size - request.offset) {
            LOG_WARNING(Service, "nx2:gpu 216 map [{:#x}, +{:#x}] of unknown memory {} offset {:#x}",
                        gpu_address, size, request.memory_handle, request.offset);
            return;
        }
        const u64 cpu_address = memory->second.address + request.offset;
        LOG_DEBUG(Service, "nx2:gpu 216 map [{:#x}, +{:#x}] -> memory {} offset {:#x} kind {:#x}",
                  gpu_address, size, request.memory_handle, request.offset, request.kind);
        if (region == nullptr) {
            calls.push_back([&registry, gpu_address, cpu_address, size] {
                registry.MapAt(gpu_address, cpu_address, size);
            });
            return;
        }
        if (!region->tiles) {
            StartTiles(start, *region, calls);
        }
        Common::MemCensus::Add((gpu_address | size) % (u64{16} << 10) == 0
                                   ? Common::MemCensus::Gauge::TileMapWhole
                                   : Common::MemCensus::Gauge::TileMapPartial,
                               1);
        // The game's memory already holds what the tile shows (upstream: title 1 fills nine
        // world-sized masks in its own memory before mapping them): the blocks count as written,
        // so the texture cache gives the images over them memory and loads them.
        Tegra::Nx2SparseMarkWritten(gpu_address, size);
        calls.push_back([&registry, gpu_address, cpu_address, size] {
            registry.MapSparseTile(gpu_address, cpu_address, size);
        });
        m_tile_bytes +=
            region->MarkTiles(gpu_address - start, size, true, YUZU_PAGESIZE) * YUZU_PAGESIZE;
    }

    // Start of the region 214 made without the sparse flag that holds the range.
    std::optional<u64> GpuOnlyRegionOf(u64 gpu_address, u64 size) const {
        auto it = m_gpu_only_ranges.upper_bound(gpu_address);
        if (it == m_gpu_only_ranges.begin()) {
            return std::nullopt;
        }
        --it;
        if (size > it->second || gpu_address - it->first > it->second - size) {
            return std::nullopt;
        }
        return it->first;
    }

    // 216 into a GPU-only region: render targets, and with remap support also some texture arrays
    // (upstream: title 1, 5.8 GB and 1.4 GB). The game backs those with its own memory too, which
    // it fills through its own address, so a map points the range at that memory the way 211
    // does: both addresses reach the same device pages and the texture cache sees the writes.
    // Regions whose memory the game shares with another GPU-only region (render targets) are left
    // alone: the texture cache would flush and re-upload such overlapping render targets every
    // frame. All of a group keep the memory 214 gave them. Needs m_region_mutex.
    void ApplyGpuOnlyRequest(u64 region, const SparseMapRequest& request, RegistryCalls& calls) {
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        const u64 gpu_address = request.gpu_address;
        const u64 size = request.size;
        if (request.memory_handle == 0) {
            ++m_tile_unmaps;
            Common::MemCensus::Add(Common::MemCensus::Gauge::GpuOnlyUnmaps, 1);
            DropGpuOnlyTiles(gpu_address, size, true, calls);
            return;
        }
        ++m_tile_maps;
        Common::MemCensus::Add(Common::MemCensus::Gauge::GpuOnlyMaps, 1);
        if (m_shared_regions.contains(region)) {
            m_shared_memory[{request.memory_handle, request.offset}] = region;
            ++m_tile_kept;
            return;
        }
        const auto memory = m_memory.find(request.memory_handle);
        if (memory == m_memory.end() || request.offset > memory->second.size ||
            size > memory->second.size - request.offset) {
            LOG_WARNING(Service, "nx2:gpu 216 map [{:#x}, +{:#x}] of unknown memory {} offset {:#x}",
                        gpu_address, size, request.memory_handle, request.offset);
            return;
        }
        if (const auto other = RegionSharing(request.memory_handle, request.offset, size, region)) {
            ++m_tile_kept;
            for (const u64 shared : {region, *other}) {
                if (m_shared_regions.insert(shared).second) {
                    const auto range = m_gpu_only_ranges.find(shared);
                    if (range != m_gpu_only_ranges.end()) {
                        DropGpuOnlyTiles(shared, range->second, true, calls);
                    }
                    // (No region of tiles for the texture cache any more.)
                    calls.push_back([this, shared] {
                        system.GPU().RunInOrder(
                            [shared] { Tegra::Nx2GpuOnlyRegionDestroyed(shared); });
                    });
                    LOG_INFO(Service, "nx2:gpu GPU-only region at {:#x} shares memory with another: "
                                      "it keeps its own",
                             shared);
                }
            }
            return;
        }
        DropGpuOnlyTiles(gpu_address, size, false, calls);
        // (What the texture cache knows of the tile changes before the page table does, both
        // in GPU order: the cache hears of the remap with the tile listed. The region is listed
        // with its first tile, not when 214 makes it: a region that never gets one, a render
        // target's, is none the texture cache gives memory by tile in.)
        if (const auto range = m_gpu_only_ranges.find(region);
            range != m_gpu_only_ranges.end()) {
            calls.push_back([this, region, region_size = range->second, gpu_address, size] {
                system.GPU().RunInOrder([&gpu = system.GPU(), region, region_size, gpu_address, size] {
                    gpu.PreserveTiles(gpu_address, size);
                    Tegra::Nx2GpuOnlyRegionCreated(region, region_size);
                    Tegra::Nx2GpuOnlyTilesMapped(gpu_address, size);
                });
            });
        }
        calls.push_back([&registry, gpu_address, cpu = memory->second.address + request.offset, size] {
            registry.MapAt(gpu_address, cpu, size);
        });
        m_gpu_only_tiles[gpu_address] = {size, region, request.memory_handle, request.offset};
        m_gpu_only_memory[{request.memory_handle, request.offset}] = {request.offset + size, region};
        m_gpu_only_tile_max = (std::max)(m_gpu_only_tile_max, size);
        m_gpu_only_tile_bytes += size;
    }

    // Another GPU-only region whose tiles hold any of [offset, +size) of the memory, if one does.
    std::optional<u64> RegionSharing(u32 handle, u64 offset, u64 size, u64 region) const {
        auto it = m_gpu_only_memory.lower_bound({handle, offset + size});
        while (it != m_gpu_only_memory.begin()) {
            --it;
            const auto& [key, value] = *it;
            const auto& [end, owner] = value;
            if (key.first != handle || key.second + m_gpu_only_tile_max <= offset) {
                break;
            }
            if (end > offset && owner != region) {
                return owner;
            }
        }
        // Regions that already keep their own memory record no tiles: compare with their requests.
        if (const auto kept = m_shared_memory.find({handle, offset});
            kept != m_shared_memory.end() && kept->second != region) {
            return kept->second;
        }
        return std::nullopt;
    }

    // The memory 214 gave a GPU-only region at [gpu_address, +size).
    std::optional<u64> OwnBackingOf(u64 gpu_address, u64 size) const {
        auto it = m_gpu_only_regions.upper_bound(gpu_address);
        if (it == m_gpu_only_regions.begin()) {
            return std::nullopt;
        }
        --it;
        if (!m_gpu_only_ranges.contains(it->first) || size > it->second.size ||
            gpu_address - it->first > it->second.size - size) {
            return std::nullopt;
        }
        return it->second.cpu_address + (gpu_address - it->first);
    }

    // Forgets the game's tiles in [gpu_address, +size) of GPU-only regions; with `restore` (an
    // unmap) those ranges show the region's own memory again, or nothing where it has none.
    // Needs m_region_mutex; the registry calls go to `calls`.
    void DropGpuOnlyTiles(u64 gpu_address, u64 size, bool restore, RegistryCalls& calls,
                          bool destroy = false) {
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        auto it = m_gpu_only_tiles.upper_bound(gpu_address);
        if (it != m_gpu_only_tiles.begin()) {
            const auto previous = std::prev(it);
            if (previous->first + previous->second.size > gpu_address) {
                it = previous;
            }
        }
        std::vector<std::pair<u64, GpuOnlyTile>> kept;
        while (it != m_gpu_only_tiles.end() && it->first < gpu_address + size) {
            const u64 tile_address = it->first;
            const GpuOnlyTile tile = it->second;
            // The part of the tile the request covers; its ends stay the game's.
            const u64 first = (std::max)(tile_address, gpu_address);
            const u64 last = (std::min)(tile_address + tile.size, gpu_address + size);
            const bool capture = !destroy || calls.empty();
            calls.push_back([this, first, bytes = last - first, capture, destroy, gpu_address, size] {
                system.GPU().RunInOrder([&gpu = system.GPU(), first, bytes, capture, destroy,
                                         gpu_address, size] {
                    if (capture) gpu.PreserveTiles(destroy ? gpu_address : first,
                                                   destroy ? size : bytes, destroy);
                    Tegra::Nx2GpuOnlyTilesDropped(first, bytes);
                });
            });
            if (restore) {
                if (const auto backing = OwnBackingOf(first, last - first)) {
                    calls.push_back([&registry, first, own = *backing, bytes = last - first] {
                        registry.MapAt(first, own, bytes);
                    });
                } else {
                    calls.push_back([&registry, first, bytes = last - first] {
                        registry.Unmap(first, bytes);
                    });
                }
            }
            if (const auto owner = m_gpu_only_memory.find({tile.memory_handle, tile.offset});
                owner != m_gpu_only_memory.end() && owner->second.second == tile.region) {
                if (m_shared_regions.contains(tile.region)) {
                    m_shared_memory[owner->first] = tile.region;
                }
                m_gpu_only_memory.erase(owner);
            }
            m_gpu_only_tile_bytes -= tile.size;
            it = m_gpu_only_tiles.erase(it);
            if (tile_address < first) {
                kept.push_back({tile_address,
                                {first - tile_address, tile.region, tile.memory_handle, tile.offset}});
            }
            if (last < tile_address + tile.size) {
                kept.push_back({last,
                                {tile_address + tile.size - last, tile.region, tile.memory_handle,
                                 tile.offset + (last - tile_address)}});
            }
        }
        for (const auto& [address, tile] : kept) {
            m_gpu_only_tiles[address] = tile;
            m_gpu_only_memory[{tile.memory_handle, tile.offset}] = {tile.offset + tile.size,
                                                                    tile.region};
            m_gpu_only_tile_bytes += tile.size;
        }
    }

    // The game maps tiles into this region itself (216): writes outside its tiles are dropped, as
    // on the console, so it gets no more blocks, and the blocks it got before (written while no
    // tile was mapped, which the console would have dropped) go back. Needs m_region_mutex.
    void StartTiles(u64 start, Nx2SparseRegion& region, RegistryCalls& calls) {
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        u64 released = 0;
        for (const u64 block : region.StartTiles(Core::Memory::YUZU_PAGESIZE)) {
            const u64 block_address = start + block * SparseBlockSize;
            const auto backing = m_gpu_only_regions.find(block_address);
            if (backing == m_gpu_only_regions.end()) {
                continue;
            }
            auto done = std::make_shared<std::atomic<bool>>(false);
            // The region's device pages lose the block's memory (in GPU-thread order), then the
            // memory goes back once the GPU thread is past that.
            calls.push_back([&registry, &sys = system, block_address,
                             cpu = backing->second.cpu_address, bytes = backing->second.size, done] {
                registry.MapSparseTile(block_address, 0, bytes);
                registry.ReleaseBacking(cpu, bytes, [&sys, done, cpu, bytes] {
                    sys.GPU().RunInOrder([&sys, done, cpu, bytes] {
                        sys.Host1x().MemoryManager().preserves.Acknowledge({cpu, bytes}, done);
                    });
                });
            });
            released += backing->second.size;
            m_released_regions.push_back({std::move(backing->second), done});
            m_gpu_only_regions.erase(backing);
        }
        m_sparse_released_bytes += released;
        LOG_INFO(Service, "nx2:gpu sparse region at {:#x}: the game maps its tiles, {} MiB of blocks "
                          "released",
                 start, released >> 20);
    }

    // Returns the pages of destroyed regions the GPU thread is done with to the kernel. Call it
    // without m_region_mutex: the lock only covers taking them off the list, because unmapping
    // waits on the guest page table lock (see AllocateGpuOnlyBacking).
    void FreeReleasedRegions() {
        std::vector<GpuOnlyRegion> done;
        {
            std::scoped_lock lk{m_region_mutex};
            std::erase_if(m_released_regions, [&](ReleasedRegion& released) {
                if (!released.done->load(std::memory_order_acquire)) {
                    return false;
                }
                done.push_back(std::move(released.region));
                return true;
            });
        }
        auto* const process = system.ApplicationProcess();
        u64 freed = 0;
        for (auto& region : done) {
            const Common::Nx2Direct::RecorderInKernelScope in_kernel;
            if (process != nullptr &&
                R_FAILED(process->GetPageTable().UnmapPageGroup(
                    region.cpu_address, *region.pages, Kernel::KMemoryState::IoMemory))) {
                LOG_ERROR(Service, "nx2:gpu could not unmap GPU-only backing {:#x}+{:#x}",
                          region.cpu_address, region.size);
                continue; // still mapped: keep its pages
            }
            region.pages->Close(system.Kernel());
            freed += region.size;
        }
        if (freed != 0) {
            std::scoped_lock lk{m_region_mutex};
            m_gpu_only_bytes -= freed;
        }
    }

    struct MappedBacking {
        u64 address;
        u64 size;
        std::unique_ptr<Kernel::KPageGroup> pages;
    };

    // How long a host thread (GPU, back, service: a dummy kernel thread) waits for the guest page
    // table lock, or for another thread's backing of a block it needs, before leaving the block
    // unbacked: a guest thread can hold that lock while it waits for the GPU thread (a read
    // through OnCPURead, a backing retirement waiting for a tick), so an unbounded wait there is
    // a deadlock. Contention outside such a cycle ends in microseconds.
    static constexpr std::chrono::microseconds HostLockBound{2000};

    static bool OnHostThread(Kernel::KernelCore& kernel) {
        return Kernel::GetCurrentThreadPointer(kernel)->IsDummyThread();
    }

    // The wait budget of a host thread's write: one deadline for the whole write (every block,
    // slot and the wait for other backers). Within HostDropQuiet after this thread dropped a
    // write, only HostQuietBound: a write-back split into many writes (a swizzle row by row)
    // then costs about one bound, while ordinary backing latency still gets through.
    static constexpr std::chrono::milliseconds HostDropQuiet{20};
    static constexpr std::chrono::microseconds HostQuietBound{200};
    static inline thread_local std::chrono::steady_clock::time_point t_last_host_drop{};

    // EDEN_NX2_UPCENSUS: a host thread's bounded wait in BackSparseWrite ended (the gate of
    // 2b87033b95, which replaces these waits with a reserve and kept writes).
    static void CensusHostWait(std::chrono::steady_clock::time_point start, bool dropped) {
        using Tegra::UpCensus::C;
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count());
        Tegra::UpCensus::Add(C::SparseHostWaits);
        Tegra::UpCensus::Add(C::SparseHostWaitNs, ns);
        Tegra::UpCensus::Max(C::SparseHostWaitMaxNs, ns);
        Tegra::UpCensus::Add(C::SparseHostDrops, dropped ? 1 : 0);
    }

    static std::chrono::steady_clock::time_point HostWriteDeadline() {
        const auto now = std::chrono::steady_clock::now();
        const bool quiet = t_last_host_drop != std::chrono::steady_clock::time_point{} &&
                           now - t_last_host_drop < HostDropQuiet;
        return now + (quiet ? HostQuietBound : HostLockBound);
    }

    // Allocates kernel memory and maps it in the alias code region. Touches no region state, so
    // it needs no lock: the GPU back thread calls it without m_region_mutex, because mapping can
    // wait on the guest page table lock and a guest thread holding that lock must not be stalled
    // behind a host mutex the service thread is waiting for. deadline (a host thread's sparse
    // backing): past it, waiting for the page table lock, it gives up and sets *out_busy
    // (nothing allocated or mapped).
    std::optional<MappedBacking> AllocateGpuOnlyBacking(
        u64 size, bool log_failure, bool clear,
        const std::chrono::steady_clock::time_point* deadline = nullptr,
        bool* out_busy = nullptr) {
        using Core::Memory::YUZU_PAGESIZE;
        auto& kernel_core = system.Kernel();
        auto* const process = system.ApplicationProcess();
        if (process == nullptr) {
            return std::nullopt;
        }
        auto pg = std::make_unique<Kernel::KPageGroup>(
            kernel_core, std::addressof(kernel_core.GetSystemSystemResource().GetBlockInfoManager()));
        // The graphics server's own memory, not the application's: taken from the application
        // pool, title 4's six regions left it 1.8 GB less than the kernel reports to it. Not
        // cleared: the GPU writes these before reading them, and touching 300 MB would commit it
        // on the host.
        if (R_FAILED(kernel_core.MemoryManager().AllocateAndOpen(
                pg.get(), size / YUZU_PAGESIZE,
                Kernel::KMemoryManager::EncodeOption(Kernel::KMemoryManager::Pool::SystemNonSecure,
                                                     Kernel::KMemoryManager::Direction::FromBack),
                false))) {
            if (log_failure) {
                LOG_ERROR(Service, "nx2:gpu 214 could not allocate {:#x} bytes", size);
            }
            return std::nullopt;
        }
        if (clear) {
            // Cheap for memory that's still zero (most of it): only reused pages get cleared.
            for (const auto& block : *pg) {
                system.DeviceMemory().buffer.ClearBackingRegion(
                    GetInteger(block.GetAddress()) - Core::DramMemoryMap::Base, block.GetSize(), 0);
            }
        }
        auto& page_table = process->GetPageTable();
        const u64 region_start = GetInteger(page_table.GetAliasCodeRegionStart());
        const u64 region_size = page_table.GetAliasCodeRegionSize();
        constexpr u64 Alignment = 0x200000; // 2 MiB
        // From where the last backing went (sparse regions back hundreds of blocks), then wrapping.
        const u64 slots = region_size / Alignment;
        for (u64 i = 0; i < slots; ++i) {
            const u64 offset = ((m_alias_hint.load(std::memory_order_relaxed) + i) % slots) * Alignment;
            if (offset + size > region_size) {
                continue;
            }
            const Common::ProcessAddress address{region_start + offset};
            const Common::Nx2Direct::RecorderInKernelScope in_kernel;
            Result result = ResultSuccess;
            if (deadline != nullptr) {
                // TryLock until the write's deadline, then give the whole backing up (the slot
                // walk would only meet the same lock).
                bool contended = false;
                std::chrono::steady_clock::time_point wait_start{};
                while (true) {
                    result = page_table.TryMapPageGroup(address, *pg,
                                                        Kernel::KMemoryState::IoMemory,
                                                        Kernel::KMemoryPermission::UserReadWrite);
                    if (result != Kernel::ResultBusy) {
                        if (contended) {
                            CensusHostWait(wait_start, false);
                        }
                        break;
                    }
                    if (!contended) {
                        contended = true;
                        wait_start = std::chrono::steady_clock::now();
                        VideoCommon::Nx2Perf::Add(
                            VideoCommon::Nx2Perf::Counter::SparseLockContended);
                    }
                    if (std::chrono::steady_clock::now() >= *deadline) {
                        CensusHostWait(wait_start, true);
                        pg->Close(kernel_core);
                        if (out_busy != nullptr) {
                            *out_busy = true;
                        }
                        return std::nullopt;
                    }
                    std::this_thread::yield();
                }
            } else {
                result = page_table.MapPageGroup(address, *pg, Kernel::KMemoryState::IoMemory,
                                                 Kernel::KMemoryPermission::UserReadWrite);
            }
            if (R_SUCCEEDED(result)) {
                m_alias_hint.store((offset + Common::AlignUp(size, Alignment)) / Alignment,
                                   std::memory_order_relaxed);
                return MappedBacking{GetInteger(address), size, std::move(pg)};
            }
        }
        LOG_ERROR(Service, "nx2:gpu 214 no room for {:#x} bytes in the alias code region "
                           "[{:#x}, +{:#x})", size, region_start, region_size);
        pg->Close(kernel_core);
        return std::nullopt;
    }

    // Records a mapped backing for the region at gpu_address. Needs m_region_mutex.
    void RegisterGpuOnlyBacking(u64 gpu_address, MappedBacking&& backing) {
        m_gpu_only_regions[gpu_address] = {backing.address, backing.size, std::move(backing.pages)};
        m_gpu_only_bytes += backing.size;
        m_gpu_only_peak = (std::max)(m_gpu_only_peak, m_gpu_only_bytes);
    }

    // Runs before a GPU-side write that may land in a sparse region (Tegra::Nx2BackSparseWrite,
    // usually on the GPU thread): the blocks the write touches get memory, cleared, behind the
    // region's device pages. The GPU mapping stays as it is, so the images over the region keep
    // their storage and only see the write.
    void BackSparseWrite(u64 gpu_address, u64 size, const u8* data) {
        struct Pending {
            u64 region;
            SparseRegion::PendingBlock block;
        };
        std::vector<Pending> todo;
        const u64 end = gpu_address + size;
        // Calls fn(region_start, region, first_block, last_block) for each region the write touches.
        auto for_regions = [&](auto&& fn) {
            auto it = m_sparse_regions.upper_bound(gpu_address);
            if (it != m_sparse_regions.begin()) {
                --it;
            }
            for (; it != m_sparse_regions.end() && it->first < end; ++it) {
                auto& [start, region] = *it;
                if (start + region.size <= gpu_address) {
                    continue;
                }
                fn(start, region, ((std::max)(gpu_address, start) - start) / SparseBlockSize,
                   ((std::min)(end, start + region.size) - 1 - start) / SparseBlockSize);
            }
        };
        bool waits_for_other = false;
        u64 zero_bytes = 0;
        {
            std::unique_lock lk{m_region_mutex};
            for_regions([&](u64 start, SparseRegion& region, u64 first, u64 last) {
                if (region.tiles) {
                    // The game maps its tiles itself (216): a write outside them is dropped, as
                    // on the console; inside them it lands in the game's memory.
                    Tegra::t_nx2_sparse_write_unbacked = true;
                    return;
                }
                for (u64 block = first; block <= last; ++block) {
                    if (data != nullptr && region.blocks[block] == SparseRegion::Block::Empty) {
                        // Zeros over a block nobody wrote change nothing: it reads zero without
                        // memory (upstream 40902b09c7: a title clears about 1 GB of its sparse
                        // regions at boot, and every block the clear touched got 4 MiB).
                        const u64 block_begin = start + block * SparseBlockSize;
                        const u64 write_begin = (std::max)(gpu_address, block_begin);
                        const u64 write_end =
                            (std::min)({end, block_begin + SparseBlockSize, start + region.size});
                        if (IsAllZero(data + (write_begin - gpu_address), write_end - write_begin) &&
                            !Tegra::Nx2SparseBlockIsWritten(start, block)) {
                            zero_bytes += write_end - write_begin;
                            Tegra::t_nx2_sparse_write_unbacked = true; // dropped on purpose
                            continue;
                        }
                    }
                    if (const auto pending = region.BeginBacking(block)) {
                        todo.push_back({start, *pending});
                    } else if (region.blocks[block] == SparseRegion::Block::Pending) {
                        waits_for_other = true;
                    } else if (region.blocks[block] == SparseRegion::Block::Failed) {
                        Tegra::t_nx2_sparse_write_unbacked = true;
                    }
                }
            });
        }
        if (zero_bytes != 0) {
            std::scoped_lock lk{m_region_mutex};
            const u64 before = m_sparse_zero_bytes;
            m_sparse_zero_bytes += zero_bytes;
            if (before == 0 || (before >> 28) != (m_sparse_zero_bytes >> 28)) {
                LOG_INFO(Service, "nx2:gpu {} MiB of zeros over unwritten sparse blocks left out "
                                  "(they read zero without memory)",
                         m_sparse_zero_bytes >> 20);
            }
        }
        if (todo.empty() && !waits_for_other) {
            return;
        }
        const bool bounded = OnHostThread(system.Kernel());
        const auto deadline = bounded ? HostWriteDeadline() : std::chrono::steady_clock::time_point{};
        // Once the page table lock stayed taken past the bound, the remaining blocks of this
        // write are given up without allocating (they would only meet the same lock).
        bool lock_busy = false;
        // Allocating and mapping happens outside the lock (see AllocateGpuOnlyBacking).
        for (const auto& [start, block] : todo) {
            bool busy = lock_busy;
            auto backing = busy ? std::nullopt
                                : AllocateGpuOnlyBacking(block.size, false, true,
                                                         bounded ? &deadline : nullptr, &busy);
            lock_busy |= busy;
            bool stale = false;
            {
                std::scoped_lock lk{m_region_mutex};
                const auto it = m_sparse_regions.find(start);
                if (it == m_sparse_regions.end() || !it->second.IsPending(block)) {
                    stale = true; // the region was destroyed while its block was being backed
                } else if (busy) {
                    // The page table lock stayed taken past the bound: this write's part on the
                    // block is dropped, the block stays unbacked (not failed) for the next write.
                    it->second.AbandonBacking(block);
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SparseLockDrops);
                    Tegra::t_nx2_sparse_write_dropped = true;
                    Tegra::t_nx2_sparse_write_unbacked = true;
                    t_last_host_drop = std::chrono::steady_clock::now();
                    if (!m_sparse_busy_warned) {
                        m_sparse_busy_warned = true;
                        LOG_WARNING(Service, "nx2:gpu sparse block {:#x}: guest page table lock "
                                             "held past {} us, a GPU write to it was dropped "
                                             "(counted in sparse_lock_drops)",
                                    start + block.index * SparseBlockSize, HostLockBound.count());
                    }
                } else if (!backing) {
                    auto& region = it->second;
                    region.FinishBacking(block, false);
                    Tegra::t_nx2_sparse_write_unbacked = true;
                    if (!region.warned) {
                        region.warned = true;
                        LOG_WARNING(Service, "nx2:gpu sparse region at {:#x}: pool exhausted, GPU writes "
                                             "to its unbacked blocks are dropped",
                                    start);
                    }
                } else {
                    const u64 block_address = start + block.index * SparseBlockSize;
                    const u64 address = backing->address;
                    // Written before the block gets its memory: a texture cache refresh in
                    // between must upload it, not clear it as unwritten.
                    Tegra::Nx2SparseBlockWritten(start, block.index);
                    it->second.FinishBacking(block, true);
                    RegisterGpuOnlyBacking(block_address, std::move(*backing));
                    Nvidia::Devices::Nx2GpuMemoryRegistry::Get().BackSparse(block_address, address,
                                                                            block.size);
                    m_sparse_backed_bytes += block.size;
                    if (Tegra::t_nx2_sparse_zero_write) [[unlikely]] {
                        VideoCommon::Nx2Perf::Add(
                            VideoCommon::Nx2Perf::Counter::SparseZeroBackedKib, block.size >> 10);
                    }
                    if (++m_sparse_blocks == 1 || (m_sparse_blocks % 64) == 0) {
                        LOG_INFO(Service, "nx2:gpu {} sparse blocks backed ({} MiB); {} MiB of GPU-only "
                                          "memory in use, peak {} MiB",
                                 m_sparse_blocks, m_sparse_backed_bytes >> 20, m_gpu_only_bytes >> 20,
                                 m_gpu_only_peak >> 20);
                    }
                }
            }
            m_region_cv.notify_all();
            if (stale && backing && bounded) {
                // Never handed to the GPU, but unmapping waits for the page table lock: the
                // service thread frees it (FreeReleasedRegions), counted in like a region.
                std::scoped_lock lk{m_region_mutex};
                m_gpu_only_bytes += backing->size;
                m_released_regions.push_back(
                    {GpuOnlyRegion{backing->address, backing->size, std::move(backing->pages)},
                     std::make_shared<std::atomic<bool>>(true)});
            } else if (stale && backing) {
                // Never handed to the GPU: unmap and free right away.
                if (auto* const process = system.ApplicationProcess(); process != nullptr) {
                    const Common::Nx2Direct::RecorderInKernelScope in_kernel;
                    process->GetPageTable().UnmapPageGroup(Common::ProcessAddress{backing->address},
                                                           *backing->pages,
                                                           Kernel::KMemoryState::IoMemory);
                }
                backing->pages->Close(system.Kernel());
            }
        }
        if (waits_for_other && lock_busy) {
            // This write already gave blocks up on the same lock the other backer waits for.
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SparseWaitDrops);
            Tegra::t_nx2_sparse_write_dropped = true;
            Tegra::t_nx2_sparse_write_unbacked = true;
        } else if (waits_for_other) {
            // Another thread is backing a block this write needs: wait until it is done. Bounded
            // on a host thread, as the page table lock (the other thread may be waiting for it).
            std::unique_lock lk{m_region_mutex};
            const auto none_pending = [&] {
                bool pending = false;
                for_regions([&](u64, SparseRegion& region, u64 first, u64 last) {
                    for (u64 block = first; block <= last; ++block) {
                        pending |= region.blocks[block] == SparseRegion::Block::Pending;
                    }
                });
                return !pending;
            };
            bool dropped = false;
            if (!bounded) {
                m_region_cv.wait(lk, none_pending);
            } else {
                const auto wait_start = std::chrono::steady_clock::now();
                dropped = !m_region_cv.wait_until(lk, deadline, none_pending);
                CensusHostWait(wait_start, dropped);
            }
            if (!dropped) {
                // A backing given up past the bound left its block Empty again.
                bool empty = false;
                for_regions([&](u64, SparseRegion& region, u64 first, u64 last) {
                    for (u64 block = first; block <= last; ++block) {
                        empty |= region.blocks[block] == SparseRegion::Block::Empty;
                    }
                });
                if (empty && !bounded) {
                    // A guest thread backs it itself (it waits for the lock unbounded).
                    lk.unlock();
                    BackSparseWrite(gpu_address, size, data);
                    return;
                }
                dropped = empty;
            }
            if (dropped) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SparseWaitDrops);
                Tegra::t_nx2_sparse_write_dropped = true;
                Tegra::t_nx2_sparse_write_unbacked = true;
                t_last_host_drop = std::chrono::steady_clock::now();
            }
        }
    }

    static bool IsAllZero(const u8* data, size_t size) {
        size_t i = 0;
        for (; i + sizeof(u64) <= size; i += sizeof(u64)) {
            u64 word;
            std::memcpy(&word, data + i, sizeof(word));
            if (word != 0) {
                return false;
            }
        }
        for (; i < size; ++i) {
            if (data[i] != 0) {
                return false;
            }
        }
        return true;
    }

    static constexpr u32 SparseRegionFlag = 0x200; ///< Word 7 of 214 (0x60c arrays, 0xa0c pools)
    using SparseRegion = Nx2SparseRegion;
    static constexpr u64 SparseBlockSize = SparseRegion::BlockSize;
    std::map<u64, SparseRegion> m_sparse_regions; ///< By GPU address
    u64 m_sparse_generation{};
    bool m_sparse_busy_warned{}; ///< Logged the first write dropped on a busy page table lock
    u64 m_sparse_blocks{};       ///< Sparse blocks backed so far
    u64 m_sparse_backed_bytes{}; ///< Sparse region memory given out so far
    u64 m_sparse_zero_bytes{};   ///< Zeros written over unwritten sparse blocks, left out
    u64 m_gpu_only_bytes{};      ///< Backing of GPU-only regions and sparse blocks right now
    u64 m_gpu_only_peak{};
    std::atomic<u64> m_alias_hint{}; ///< 2 MiB slot after the last backing in the alias code region
    /// Regions are created and destroyed on the service thread and backed on the GPU thread.
    std::recursive_mutex m_region_mutex;
    std::condition_variable_any m_region_cv; ///< Signalled when a pending sparse block resolves

    struct GpuOnlyRegion {
        u64 cpu_address;
        u64 size;
        std::unique_ptr<Kernel::KPageGroup> pages;
    };
    struct ReleasedRegion {
        GpuOnlyRegion region;
        std::shared_ptr<std::atomic<bool>> done; ///< Set by the GPU thread past the region's last use
    };
    std::map<u64, GpuOnlyRegion> m_gpu_only_regions; ///< By GPU address
    std::vector<ReleasedRegion> m_released_regions;
    /// 214 regions without the sparse flag: GPU address -> size. 216 maps the game's memory there.
    std::map<u64, u64> m_gpu_only_ranges;
    struct GpuOnlyTile {
        u64 size;
        u64 region;
        u32 memory_handle;
        u64 offset;
    };
    std::map<u64, GpuOnlyTile> m_gpu_only_tiles; ///< The game's memory 216 put in GPU-only regions
    /// (memory handle, offset) of those tiles -> (end offset, region): finds regions sharing memory.
    std::map<std::pair<u32, u64>, std::pair<u64, u64>> m_gpu_only_memory;
    std::set<u64> m_shared_regions; ///< GPU-only regions that share memory: they keep their own
    std::map<std::pair<u32, u64>, u64> m_shared_memory; ///< Their requests, by memory
    u64 m_gpu_only_tile_max{};   ///< Largest such tile, bounds the search
    u64 m_gpu_only_tile_bytes{}; ///< GPU-only region memory the game maps right now
    u64 m_tile_calls{};
    u64 m_tile_requests{};
    std::chrono::steady_clock::time_point m_tile_log_time{};
    u64 m_tile_maps{};
    u64 m_tile_unmaps{};
    u64 m_tile_kept{};  ///< Maps into GPU-only regions that keep their own memory, left out
    u64 m_tile_bytes{}; ///< Sparse region pages a tile maps right now
    u64 m_sparse_released_bytes{}; ///< Sparse blocks given back when a region got tiles

    struct GpuMemory {
        u64 address;
        u64 size;
    };

    KernelHelpers::ServiceContext m_context;
    std::array<Kernel::KEvent*, NumIds> m_events{};
    std::map<u32, GpuMemory> m_memory;
    /// GPU ranges a 102 destroy found still mapped into its memory, besides the memory's own.
    std::atomic<u64> m_destroy_others{};
    u32 m_next_memory_handle{1};
    std::array<bool, 64> m_devices{}; // gpu 41 graphics device ids (0 unused)
};

// Native memory and images handed out by the Switch 2 graphics server (gsv 111/114/423/429/315),
// shared with the vi2 session so presents can find an image's memory. Command meanings follow
// the shared changes.patch (IGraphicsSupervisor), re-checked against title 4's SDK.
struct Nx2NativeObjects {
    struct Memory {
        u64 size{};
        u64 address{}; // CPU (== GPU) address once bound by 114/423
        u64 bound_size{};
    };
    struct Image {
        u32 memory{};
        std::array<u32, 16> preference{};
        u64 size{};
        u32 count{1}; // images in the pool; handle id + i is image i
        u64 offset{}; // into its memory (images of a decoder pool share one)
        bool window_pool{};
        bool decoder{}; // a video decoder output image (gsv 911)
        /// The game had been told the display is HDR when it made the image: an RGB10A2 image
        /// holds PQ. Its frames still in flight after an HDR -> SDR switch keep that.
        bool told_hdr{};
        /// Decoder images: held by the decode thread while it writes a frame into the image and
        /// by the destroy that unlists it, so no frame lands in memory the game got back.
        std::shared_ptr<std::mutex> decoder_mutex;
    };
    struct Mapping {
        u32 memory;
        u32 image;
        u32 address_space;
        u64 first;
        u64 last;
        u64 lease;
    };

    template <class Predicate>
    void ReleaseMappings(Predicate predicate) {
        std::erase_if(mappings, [&](const Mapping& mapping) {
            if (!predicate(mapping)) {
                return false;
            }
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().ReleaseNative(mapping.lease);
            return true;
        });
    }

    ~Nx2NativeObjects() {
        ReleaseMappings([](const Mapping&) { return true; });
    }

    std::mutex mutex;
    std::vector<Mapping> mappings;
    std::map<u32, Memory> memories;
    std::map<u32, Image> images;
    u32 next_memory{1};
    u32 next_image{1};
    bool told_hdr{}; // the last HDR status nx2:vi2 replied (QueryDisplayHdrStatus)

    std::shared_ptr<std::mutex> DecoderMutex(u32 id) {
        std::scoped_lock lk{mutex};
        const auto image = images.find(id);
        return image != images.end() ? image->second.decoder_mutex : nullptr;
    }
};

// GameChat's graphics side (nn::chat::gsv), handed out by gsv 1202. Read from the SDK's
// nn::chat::gsv::Initialize: TIPC 1() returns a u32 id at word 3 (it aborts with 2162-0001 if
// the id is over 0x3ff), then TIPC 11(u32 id) returns an event (copy handle at word 3, result at
// word 4) that it attaches as a system event. Everything else falls through to the nx2 auto stub.
class INx2ChatGsvSession final : public ServiceFramework<INx2ChatGsvSession> {
public:
    explicit INx2ChatGsvSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:chat:gsv"}, m_context{system_, "nx2:chat:gsv"} {
        RegisterHandlersTipc({
            {1, &INx2ChatGsvSession::GetEventId, "GetEventId (guessed)"},
            {11, &INx2ChatGsvSession::GetEvent, "GetEvent (guessed)"},
        });
    }

    ~INx2ChatGsvSession() override {
        for (auto& [id, event] : m_events) {
            m_context.CloseEvent(event);
        }
    }

private:
    void GetEventId(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:chat:gsv TIPC 1, returning id 0");
        TipcReplyWords(ctx, {0});
    }

    void GetEvent(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:chat:gsv TIPC 11 id={}, returning an event", id);
        auto*& event = m_events[id];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:chat:gsv:Event{}", id));
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    KernelHelpers::ServiceContext m_context;
    std::map<u32, Kernel::KEvent*> m_events;
};

// EDEN_NX2_PERF_TRIGGER=<file> (P0 measurement contract): once the harness creates the file, let
// EDEN_NX2_PERF_WARMUP presents (default 600) pass, then measure a window of EDEN_NX2_PERF_WINDOW
// presents (default 600). stderr gets `nx2perf window_begin`, one `nx2perf frame` per present in
// the window (raw delta to the previous present and the renderer counters since it, from
// video_core/nx2_perf_counters.h) and `nx2perf window_end`. Time is CLOCK_MONOTONIC_RAW ns, so
// the lines line up with Mesa's kkperf lines. One window per process; nothing is printed
// without the variable. EDEN_NX2_AB_PERIOD=<presents>: in-run A/B phases (Nx2Perf::ab_phase).
// EDEN_NX2_PERF_WARMUP_STABLE=1: after the warm-up, the window also waits until the draws per
// present stayed within 5 % of their running mean for 120 presents in a row, at most 3000 more
// presents (then `nx2perf WARNING`); `nx2perf stable` before window_begin gives the present and
// the mean draws per present. The draws are compared as means of 10 presents: single presents of
// a steady OoT scene spread +-10 %. A 10-present mean under EDEN_NX2_PERF_STABLE_MIN_DRAWS
// (default 100) breaks the run: the loading screen draws a steady 5.
inline u64 Nx2MonoRawNs() {
#ifdef _WIN32
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
#else
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ULL + static_cast<u64>(ts.tv_nsec);
#endif
}

inline void Nx2PerfOnPresent(u64 present) {
    namespace Perf = VideoCommon::Nx2Perf;
    if (present % 600 == 0) [[unlikely]] {
        // Always (not only under the perf trigger): large scratch maps fault their pages in
        // afresh, so their rate is checked in plain timing runs too.
        LOG_INFO(HW_GPU, "nx2scratch present={} maps={} maps_64m={}", present,
                 Common::ScratchDetail::maps.load(std::memory_order_relaxed),
                 Common::ScratchDetail::maps_over_64m.load(std::memory_order_relaxed));
    }
    if (!Perf::enabled) {
        return;
    }
    if (present % 600 == 0) {
        Perf::PrintCensus("boot", present); // D3.2: summed from boot
    }
    constexpr size_t NumCounters = static_cast<size_t>(Perf::Counter::Count);
    constexpr size_t NumReasons = static_cast<size_t>(Perf::BreakReason::Count);
    struct Snapshot {
        std::array<u64, NumCounters> values{};
        std::array<u64, NumReasons> requests{};
        std::array<u64, NumReasons> ends{};
    };
    enum class Phase { Waiting, Warmup, Stable, Window, Done };
    struct State {
        std::mutex mutex;
        Phase phase = Phase::Waiting;
        u64 last_present_ns = 0;
        u64 last_check_ns = 0;
        u64 begin_present = 0;
        u64 end_present = 0;
        Snapshot last{};
        // Phase::Stable: the draw counter at the last block's end, presents in the current
        // block, the current run of blocks within 5 % of its mean and their draws, the present
        // the wait gives up at.
        u64 stable_last_draws = 0;
        u64 stable_block = 0;
        u64 stable_run = 0;
        u64 stable_sum = 0;
        u64 stable_cap_present = 0;
    };
    static State state;
    static const char* const trigger = std::getenv("EDEN_NX2_PERF_TRIGGER");
    const auto env_count = [](const char* name) {
        const char* text = std::getenv(name);
        const long long value = text ? std::strtoll(text, nullptr, 10) : -1;
        return value >= 0 ? static_cast<u64>(value) : u64{600};
    };
    static const u64 warmup = env_count("EDEN_NX2_PERF_WARMUP");
    static const u64 window = (std::max<u64>)(env_count("EDEN_NX2_PERF_WINDOW"), 1);
    static const bool warmup_stable = [] {
        const char* text = std::getenv("EDEN_NX2_PERF_WARMUP_STABLE");
        return text != nullptr && std::strtoll(text, nullptr, 10) != 0;
    }();
    static const u64 stable_min_draws = [] {
        const char* text = std::getenv("EDEN_NX2_PERF_STABLE_MIN_DRAWS");
        const long long value = text ? std::strtoll(text, nullptr, 10) : -1;
        return value >= 0 ? static_cast<u64>(value) : u64{100};
    }();
    constexpr u64 StableBlock = 10;
    constexpr u64 StableRun = 120 / StableBlock;
    constexpr u64 StableCap = 3000;
    // 0: no A/B phases (env_count's 600 default is for the window, not for this).
    static const u64 ab_period =
        std::getenv("EDEN_NX2_AB_PERIOD") != nullptr ? env_count("EDEN_NX2_AB_PERIOD") : 0;
    const auto take = [] {
        Snapshot snap;
        for (size_t i = 0; i < NumCounters; ++i) {
            snap.values[i] = Perf::counters.values[i].load(std::memory_order_relaxed);
        }
        for (size_t i = 0; i < NumReasons; ++i) {
            snap.requests[i] = Perf::counters.break_requests[i].load(std::memory_order_relaxed);
            snap.ends[i] = Perf::counters.break_ends[i].load(std::memory_order_relaxed);
        }
        return snap;
    };
    // The process's CPU time and energy so far (proc_pid_rusage) into proc_cpu_us and
    // proc_energy_nj, before each snapshot of the window: the frame line prints their deltas.
    const auto read_rusage = [] {
#ifdef __APPLE__
        rusage_info_v6 info{};
        if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&info)) !=
            0) {
            return;
        }
        // ri_user_time and ri_system_time are mach_absolute_time units.
        static const mach_timebase_info_data_t timebase = [] {
            mach_timebase_info_data_t value{};
            mach_timebase_info(&value);
            return value;
        }();
        const auto cpu_ns = static_cast<unsigned __int128>(info.ri_user_time + info.ri_system_time) *
                            timebase.numer / timebase.denom;
        Perf::counters.values[static_cast<size_t>(Perf::Counter::ProcCpuUs)].store(
            static_cast<u64>(cpu_ns / 1000), std::memory_order_relaxed);
        Perf::counters.values[static_cast<size_t>(Perf::Counter::ProcEnergyNj)].store(
            info.ri_energy_nj, std::memory_order_relaxed);
#endif
    };

    std::scoped_lock lock{state.mutex};
    if (state.phase == Phase::Done) {
        return;
    }
    const u64 now = Nx2MonoRawNs();
    const u64 previous = std::exchange(state.last_present_ns, now);
    if (state.phase == Phase::Waiting) {
        // A file check per present is cheap but needless; four a second is plenty.
        if (now - state.last_check_ns < 250'000'000ULL) {
            return;
        }
        state.last_check_ns = now;
        std::error_code ec;
        if (!std::filesystem::exists(trigger, ec)) {
            return;
        }
        state.begin_present = present + warmup;
        state.phase = Phase::Warmup;
        std::fprintf(stderr, "nx2perf trigger present=%llu mono_ns=%llu warmup=%llu window=%llu\n",
                     static_cast<unsigned long long>(present), static_cast<unsigned long long>(now),
                     static_cast<unsigned long long>(warmup),
                     static_cast<unsigned long long>(window));
    }
    const auto draws_total = [] {
        return Perf::counters.values[static_cast<size_t>(Perf::Counter::Draws)].load(
            std::memory_order_relaxed);
    };
    if (state.phase == Phase::Warmup && warmup_stable && present >= state.begin_present) {
        state.stable_last_draws = draws_total();
        state.stable_block = 0;
        state.stable_run = 0;
        state.stable_sum = 0;
        state.stable_cap_present = present + StableCap;
        state.phase = Phase::Stable;
        return;
    }
    if (state.phase == Phase::Stable) {
        const bool capped = present >= state.stable_cap_present;
        if (++state.stable_block == StableBlock) {
            state.stable_block = 0;
            const u64 total = draws_total();
            const u64 draws = total - std::exchange(state.stable_last_draws, total);
            // |draws - mean| > 5 % of mean, mean = sum / run (all per block), in integers.
            const u64 scaled = draws * state.stable_run;
            const u64 off = scaled > state.stable_sum ? scaled - state.stable_sum
                                                      : state.stable_sum - scaled;
            const bool low = draws < stable_min_draws * StableBlock;
            if (low || (state.stable_run != 0 && off * 20 > state.stable_sum)) {
                state.stable_run = 0;
                state.stable_sum = 0;
            }
            if (!low) {
                ++state.stable_run;
                state.stable_sum += draws;
            }
        }
        if (state.stable_run < StableRun && !capped) {
            return;
        }
        const u64 extra = present + StableCap - state.stable_cap_present;
        const double mean =
            state.stable_run != 0
                ? static_cast<double>(state.stable_sum) /
                      static_cast<double>(state.stable_run * StableBlock)
                : 0.0;
        std::fprintf(stderr,
                     "nx2perf stable present=%llu draws=%.1f presents=%llu extra=%llu capped=%d\n",
                     static_cast<unsigned long long>(present), mean,
                     static_cast<unsigned long long>(state.stable_run * StableBlock),
                     static_cast<unsigned long long>(extra), capped ? 1 : 0);
        if (capped) {
            std::fprintf(stderr,
                         "nx2perf WARNING: draws not stable within %llu presents after the "
                         "warm-up, window starts anyway\n",
                         static_cast<unsigned long long>(StableCap));
        }
        state.phase = Phase::Warmup; // begins the window below
    }
    if (state.phase == Phase::Warmup) {
        if (present < state.begin_present) {
            return;
        }
        read_rusage();
        state.last = take();
        if (VideoCommon::GpuCensus::On()) {
            VideoCommon::GpuCensus::Frame(nullptr, present);
        }
        VideoCommon::LcMaps::Begin(); // EDEN_NX2_LC_MAPS
        // The frame maxima start with the window.
        for (const Perf::Counter counter :
             {Perf::Counter::SemAcquireParkMaxNs, Perf::Counter::HvReadBlockMaxUs,
              Perf::Counter::HvReadQeGapMaxUs,
              Perf::Counter::AcqFwdLeadWordsMax}) {
            Perf::counters.values[static_cast<size_t>(counter)].store(0,
                                                                      std::memory_order_relaxed);
        }
        if (Perf::wake_stamps) {
            Perf::WakeFrameLine(present, 0, false); // the nx2wake histograms start too
        }
        state.end_present = present + window;
        state.phase = Phase::Window;
        Perf::window_begin_ns.store(now, std::memory_order_release);
        std::fprintf(stderr, "nx2perf window_begin present=%llu mono_ns=%llu ab_period=%llu\n",
                     static_cast<unsigned long long>(present), static_cast<unsigned long long>(now),
                     static_cast<unsigned long long>(ab_period));
        return;
    }
    read_rusage();
    const Snapshot current = take();
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), "nx2perf frame present={} delta_us={}", present,
                   (now - previous) / 1000);
    u32 frame_phase = 0;
    if (ab_period != 0) {
        // The phase the frame ran in: it was set at the previous present.
        const u32 phase = Perf::ab_phase.load(std::memory_order_relaxed);
        frame_phase = phase;
        fmt::format_to(std::back_inserter(line), " ab={}", phase);
        // Flipped after every ab_period frames of the window, and back to 0 (switches under
        // test off) once it ends.
        const u64 frames = present - (state.end_present - window);
        const bool flip = frames % ab_period == 0;
        Perf::ab_phase.store(present >= state.end_present ? 0 : phase ^ (flip ? 1U : 0U),
                             std::memory_order_relaxed);
    }
    const auto value = [&](Perf::Counter counter) {
        const auto i = static_cast<size_t>(counter);
        // Levels, not counts: 1 in every frame after a draw prep failure latched; the size of
        // the clip-width blocked list.
        const bool level = counter == Perf::Counter::PrepVerifyFailed ||
                           counter == Perf::Counter::RtClipWidthBlocked ||
                           counter == Perf::Counter::TablePtrRunMaxMib ||
                           counter == Perf::Counter::SparseZeroBackedKib ||
                           counter == Perf::Counter::InvalSkipFailed;
        if (counter == Perf::Counter::SemAcquireParkMaxNs ||
            counter == Perf::Counter::HvReadBlockMaxUs ||
            counter == Perf::Counter::HvReadQeGapMaxUs ||
            counter == Perf::Counter::AcqFwdLeadWordsMax) {
            // A maximum: the frame's, started over for the next one.
            fmt::format_to(std::back_inserter(line), " {}={}", Perf::counter_names[i],
                           Perf::counters.values[i].exchange(0, std::memory_order_relaxed));
            return;
        }
        fmt::format_to(std::back_inserter(line), " {}={}", Perf::counter_names[i],
                       level ? current.values[i] : current.values[i] - state.last.values[i]);
    };
    const bool gpu_hot_wait_off =
        Perf::gpu_hot_wait.load(std::memory_order_relaxed) == Perf::AbMode::Off;
    const bool back_hot_wait_off =
        Perf::back_hot_wait.load(std::memory_order_relaxed) == Perf::AbMode::Off;
    value(Perf::Counter::RpBegin);
    value(Perf::Counter::RpEnd);
    for (size_t i = 0; i < NumReasons; ++i) {
        fmt::format_to(std::back_inserter(line), " break_req_{}={}", Perf::break_reason_names[i],
                       current.requests[i] - state.last.requests[i]);
    }
    for (size_t i = 0; i < NumReasons; ++i) {
        fmt::format_to(std::back_inserter(line), " break_end_{}={}", Perf::break_reason_names[i],
                       current.ends[i] - state.last.ends[i]);
    }
    for (size_t i = static_cast<size_t>(Perf::Counter::Uploads); i < NumCounters; ++i) {
        // The hw_* block only with EDEN_NX2_WAKE_STAMPS, gpu_hot_wait_* only with
        // EDEN_NX2_GPU_HOT_WAIT on, back_hot_wait_* only with EDEN_NX2_BACK_HOT_WAIT on (as
        // resolved for the title, also in an `ab` run's phase 0): keys off the line else.
        static_assert(static_cast<u32>(Perf::Counter::GpuHotWaitNs) ==
                      static_cast<u32>(Perf::Counter::GpuHotWaitHits) + 2);
        static_assert(static_cast<u32>(Perf::Counter::BackHotWaitNs) ==
                      static_cast<u32>(Perf::Counter::BackHotWaitHits) + 2);
        static_assert(static_cast<u32>(Perf::Counter::VkWorkerHotNs) ==
                      static_cast<u32>(Perf::Counter::VkWorkerHotHits) + 2);
        if (!Perf::wake_stamps && i == static_cast<size_t>(Perf::Counter::HwGpuPopWaits)) {
            i = static_cast<size_t>(Perf::Counter::HwFenceWaitNotifyNs);
            continue;
        }
        if (gpu_hot_wait_off && i == static_cast<size_t>(Perf::Counter::GpuHotWaitHits)) {
            i = static_cast<size_t>(Perf::Counter::GpuHotWaitNs);
            continue;
        }
        if (back_hot_wait_off && i == static_cast<size_t>(Perf::Counter::BackHotWaitHits)) {
            i = static_cast<size_t>(Perf::Counter::BackHotWaitNs);
            continue;
        }
        // The ssbo_bind_memo_* block always.
        static_assert(static_cast<u32>(Perf::Counter::SsboBindMemoBackoffLost) ==
                      static_cast<u32>(Perf::Counter::SsboBindMemoHits) + 6);
        // The ssbo_bind_*, sem_park*, back_wait_*, cs_*, ssbo_demoted_age_*, gw_*,
        // ssbo_demoted_*, cs_written_*, g_read_fault_mark_*, ssbo_resolve_* and cs_mark_repeat_*
        // block only with EDEN_NX2_DRAWPREP_STATS; prep_refresh_took_dirty, fb_layer_mismatch and
        // tex_header_offset_remaps after it always; the qcopy_dst_*, pop_*, table_ptr_*,
        // cond_read_*, shadow_try_*, shadow_clean_*, cs_demoted_bind_*, sparse_zero_backed_kib,
        // sync_fast_verify_*, store_fast_hits, inval_*, sync_fast_check_*, lock_spin_*,
        // sched_lock_*, lru_*, lru_walk_stop_* and gc_visit_kept block after those only with
        // EDEN_NX2_DRAWPREP_STATS; gpu_va_allocs and the sparse_lock_*, sparse_wait_drops,
        // gc_sparse_kept block after it always; the fork-fix fault counters (dirty_collect_split to
        // sw_blit_refused, also on the nx2census_fix line) always; the hv_read_qe_* / hv_read_bw_*
        // block always; the hs_* block only with EDEN_NX2_HANDOFF_STATS,
        // split_wake_syscalls_skipped always; the inval_skip_* block always; the cs_publish_skip*,
        // cs_written_memo_* and cs_range_memo_* block only with EDEN_NX2_CS_PUBLISH_SKIP; the cc_*
        // and lc_* blocks always; the acqfwd_* block always; the wk_* block (P1 wake) always; the
        // rpk_* block (EDEN_NX2_RP_KEEP_*) always; the ubs_* block (EDEN_NX2_UBO_TAGS) and the
        // cond_nis_* counters always, last.
        static_assert(static_cast<u32>(Perf::Counter::CsMarkRepeatBytes) + 1 ==
                      static_cast<u32>(Perf::Counter::PrepRefreshTookDirty));
        static_assert(static_cast<u32>(Perf::Counter::TexHeaderOffsetRemaps) + 1 ==
                      static_cast<u32>(Perf::Counter::QcopyDstOverlap));
        static_assert(static_cast<u32>(Perf::Counter::GcVisitKept) + 1 ==
                      static_cast<u32>(Perf::Counter::GpuVaAllocs));
        static_assert(static_cast<u32>(Perf::Counter::GcSparseKept) + 1 ==
                      static_cast<u32>(Perf::Counter::DirtyCollectSplit));
        static_assert(static_cast<u32>(Perf::Counter::SwBlitRefused) + 1 ==
                      static_cast<u32>(Perf::Counter::HvReadQeEarly));
        static_assert(static_cast<u32>(Perf::Counter::HvReadQeGapMaxUs) + 1 ==
                      static_cast<u32>(Perf::Counter::HsRedFenced));
        static_assert(static_cast<u32>(Perf::Counter::SplitWakeSyscallsSkipped) + 1 ==
                      static_cast<u32>(Perf::Counter::InvalSkipRanges));
        static_assert(static_cast<u32>(Perf::Counter::InvalSkipTrackerClearsOther) + 1 ==
                      static_cast<u32>(Perf::Counter::CsPublishSkips));
        static_assert(static_cast<u32>(Perf::Counter::CsRangeMemoMisses) + 1 ==
                      static_cast<u32>(Perf::Counter::CcTexRefresh));
        static_assert(static_cast<u32>(Perf::Counter::CcJoinBytes) + 1 ==
                      static_cast<u32>(Perf::Counter::LcRounds));
        static_assert(static_cast<u32>(Perf::Counter::LcGfxLegRoCleanSame) + 1 ==
                      static_cast<u32>(Perf::Counter::AcqFwdRedPredicted));
        static_assert(static_cast<u32>(Perf::Counter::SemAcquireResumeForward) + 1 ==
                      static_cast<u32>(Perf::Counter::WkGuestWaits));
        static_assert(static_cast<u32>(Perf::Counter::WkGpuWakes) + 1 ==
                      static_cast<u32>(Perf::Counter::RpkUpSlot));
        static_assert(static_cast<u32>(Perf::Counter::RpkClearImage) + 1 ==
                      static_cast<u32>(Perf::Counter::UbsSkip));
        static_assert(static_cast<u32>(Perf::Counter::UbsFrontAsync) + 1 ==
                      static_cast<u32>(Perf::Counter::CondNisGone));
        static_assert(static_cast<u32>(Perf::Counter::CondNisUnsynced) + 1 ==
                      static_cast<u32>(Perf::Counter::FeedbackVerify));
        static_assert(static_cast<u32>(Perf::Counter::FeedbackVerifyNeedless) + 1 ==
                      static_cast<u32>(Perf::Counter::PipeTransitionMiss));
        static_assert(static_cast<u32>(Perf::Counter::ScratchMaps64m) + 1 ==
                      static_cast<u32>(Perf::Counter::CohMints));
        static_assert(static_cast<u32>(Perf::Counter::CohFailed) + 1 ==
                      static_cast<u32>(Perf::Counter::CohLinks));
        static_assert(static_cast<u32>(Perf::Counter::CohUnprotects) + 1 ==
                      static_cast<u32>(Perf::Counter::CohInvalidates));
        static_assert(static_cast<u32>(Perf::Counter::CohRetires) + 1 ==
                      static_cast<u32>(Perf::Counter::CohPossibleBinds));
        static_assert(static_cast<u32>(Perf::Counter::CohSuspectBinds) + 1 ==
                      static_cast<u32>(Perf::Counter::CohOps));
        static_assert(static_cast<u32>(Perf::Counter::CohOps) + 1 ==
                      static_cast<u32>(Perf::Counter::CohDroppedBinds));
        static_assert(static_cast<u32>(Perf::Counter::CohSuspectOverflow) + 1 ==
                      static_cast<u32>(Perf::Counter::CohStoreMarked));
        static_assert(static_cast<u32>(Perf::Counter::CohStoreOverflow) + 1 ==
                      static_cast<u32>(Perf::Counter::CohEdgeOpens));
        static_assert(static_cast<u32>(Perf::Counter::CohHvForced) + 1 ==
                      static_cast<u32>(Perf::Counter::CohFaults));
        static_assert(static_cast<u32>(Perf::Counter::CohSelftestFail) + 1 ==
                      static_cast<u32>(Perf::Counter::CohBlockOverflow));
        static_assert(static_cast<u32>(Perf::Counter::CohCloseCross) + 1 ==
                      static_cast<u32>(Perf::Counter::CohExactFragments));
        // The perf-v031 lr_* (list restart proof) and quad_* (CPU quad expansion) blocks always,
        // last.
        static_assert(static_cast<u32>(Perf::Counter::CacheAliasUncache) + 1 ==
                      static_cast<u32>(Perf::Counter::LrDraws));
        static_assert(static_cast<u32>(Perf::Counter::LrSplitClean) + 1 ==
                      static_cast<u32>(Perf::Counter::Count));
        if (!Perf::DrawPrepStats() &&
            i == static_cast<size_t>(Perf::Counter::SsboBindGfxDirectResolved)) {
            i = static_cast<size_t>(Perf::Counter::CsMarkRepeatBytes);
            continue;
        }
        if (!Perf::DrawPrepStats() && i == static_cast<size_t>(Perf::Counter::QcopyDstOverlap)) {
            i = static_cast<size_t>(Perf::Counter::GcVisitKept);
            continue;
        }
        // The hs_* block only with EDEN_NX2_HANDOFF_STATS.
        if (!Perf::HandoffStats() && i == static_cast<size_t>(Perf::Counter::HsRedFenced)) {
            i = static_cast<size_t>(Perf::Counter::HsBackIdleNRing);
            continue;
        }
        // The cs_publish_skip*, cs_written_memo_* and cs_range_memo_* block only with
        // EDEN_NX2_CS_PUBLISH_SKIP set (the memo counters stay 0: their switches are removed); the
        // copycensus cc_* and legacycost lc_* blocks after it always.
        if (Perf::cs_publish_skip == Perf::CsPublishSkip::Off &&
            i == static_cast<size_t>(Perf::Counter::CsPublishSkips)) {
            i = static_cast<size_t>(Perf::Counter::CsRangeMemoMisses);
            continue;
        }
        value(static_cast<Perf::Counter>(i));
    }
    if (VideoCommon::GpuCensus::On()) {
        VideoCommon::GpuCensus::Frame(&line, present); // gc_* keys
    }
    line.push_back('\n');
    // One write per line, so other threads' output can't split it.
    std::fwrite(line.data(), 1, line.size(), stderr);
    if (VideoCommon::Nx2SGateLog::On()) [[unlikely]] {
        VideoCommon::Nx2SGateLog::Frame(present, frame_phase); // EDEN_NX2_SGATE_LOG
    }
    if (Perf::wake_stamps) [[unlikely]] {
        Perf::WakeFrameLine(present, frame_phase, true); // EDEN_NX2_WAKE_STAMPS
    }
    state.last = current;
    if (present >= state.end_present) {
        state.phase = Phase::Done;
        Perf::window_end_ns.store(now, std::memory_order_release);
        VideoCommon::LcMaps::End(window); // EDEN_NX2_LC_MAPS
        Common::FrameTimeline::Finish();
        std::fprintf(stderr, "nx2perf window_end present=%llu mono_ns=%llu\n",
                     static_cast<unsigned long long>(present), static_cast<unsigned long long>(now));
    }
}

// In the perf window: per guest present, when it entered PresentClientBuffer and when its
// composite was requested, in Common::DisplayClock ns, for the
// present-cadence report next to the host side's `nx2perf vsync_host` lines.
inline void Nx2PerfVsyncGuest(u64 present, u64 enter_ns, u64 composite_ns) {
    namespace Perf = VideoCommon::Nx2Perf;
    if (!Perf::enabled || Perf::window_begin_ns.load(std::memory_order_acquire) == 0 ||
        Perf::window_end_ns.load(std::memory_order_acquire) != 0) {
        return;
    }
    std::fprintf(stderr, "nx2perf vsync_guest present=%llu enter_ns=%llu composite_ns=%llu\n",
                 static_cast<unsigned long long>(present), static_cast<unsigned long long>(enter_ns),
                 static_cast<unsigned long long>(composite_ns));
}

// EDEN_NX2_BURN_GUEST_NS (census sensitivity diagnostic): busy-spins N ns per guest present at
// the start of PresentClientBuffer, before the present is counted and stamped (frame delta_us,
// enter_ns, PresentEnter). The presenting guest thread waits for this reply, so the burn lands
// in guest time like N ns more guest work per frame. `N`: always; `ab:N`: in A/B phase 1 only;
// unset or 0: off. Counted in burn_guest_n.
inline void Nx2BurnGuest() {
    namespace Perf = VideoCommon::Nx2Perf;
    struct Burn {
        u64 ns;
        bool ab;
    };
    static const Burn burn = [] {
        const char* const text = std::getenv("EDEN_NX2_BURN_GUEST_NS");
        if (text == nullptr) {
            return Burn{};
        }
        const bool ab = std::strncmp(text, "ab:", 3) == 0;
        return Burn{std::strtoull(ab ? text + 3 : text, nullptr, 10), ab};
    }();
    if (burn.ns == 0 || (burn.ab && Perf::ab_phase.load(std::memory_order_relaxed) == 0))
        [[likely]] {
        return;
    }
    const u64 end = Common::DisplayClock::NowNs() + burn.ns;
    while (Common::DisplayClock::NowNs() < end) {
    }
    Perf::Add(Perf::Counter::BurnGuestN);
}

// Placeholder for the Switch 2 display session (nn::vi2::sdk), handed out by gsv 305. Reply
// shapes read from the SDK: TIPC 1 -> u32 < 0x400, TIPC 3 -> u32 < 8, TIPC 11/31(u32) and
// 32(handle, u32) -> one handle at word 3 then the result. Handles returned here are events (a
// guess); everything else is auto-stubbed through the nx2: prefix.
// nn::camera::sdk camera context (gsv 602). GameChat builds its local camera video storage from it
// and polls it every frame. Nothing about the commands is known beyond the arguments seen (3 and
// 21 take the camera name "Default", 29 a u32 0x180 = 384, the width of the 384x216 camera images),
// and the game runs on an empty success, so they answer that, with one log line per command.
class INx2CameraSession final : public ServiceFramework<INx2CameraSession> {
public:
    explicit INx2CameraSession(Core::System& system_) : ServiceFramework{system_, "nx2:camera"} {
        RegisterHandlersTipc({
            {3, &INx2CameraSession::Stub, "Unknown3 (camera name \"Default\")"},
            {21, &INx2CameraSession::Stub, "Unknown21 (camera name \"Default\")"},
            {29, &INx2CameraSession::Stub, "Unknown29 (u32 0x180, polled every frame)"},
        });
    }

private:
    void Stub(HLERequestContext& ctx) {
        const u32 command = ctx.GetCommand();
        if (m_logged.insert(command).second) {
            LOG_WARNING(Service, "(STUBBED) nx2:camera TIPC {} [2]={:#x} [3]={:#x}, returning success",
                        command, ctx.CommandBuffer()[2], ctx.CommandBuffer()[3]);
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    std::set<u32> m_logged;
};

class INx2Vi2Session final : public ServiceFramework<INx2Vi2Session> {
public:
    explicit INx2Vi2Session(Core::System& system_, std::shared_ptr<Nx2NativeObjects> objects_)
        : ServiceFramework{system_, "nx2:vi2"}, m_context{system_, "nx2:vi2"},
          m_objects{std::move(objects_)} {
        RegisterHandlersTipc({
            {0, &INx2Vi2Session::Handshake, "Handshake"},
            {1, &INx2Vi2Session::ReturnOne, "Unknown1"},
            {3, &INx2Vi2Session::ReturnOne, "GetDisplayCount (guessed)"},
            {5, &INx2Vi2Session::GetTimestampRecorderCount, "GetTimestampRecorderCount (guessed)"},
            {53, &INx2Vi2Session::GetRecordedTimestamps, "GetRecordedTimestamps"},
            {11, &INx2Vi2Session::GetNotificationEvent, "GetNotificationEvent"},
            {13, &INx2Vi2Session::SucceedQuietly, "ReleaseNotificationEvent"},
            {21, &INx2Vi2Session::GetNotifications, "GetNotifications"},
            {31, &INx2Vi2Session::AcquireNativeEvent, "AcquireNativeEvent"},
            {32, &INx2Vi2Session::DuplicateNativeEvent, "DuplicateNativeEvent"},
            {261, &INx2Vi2Session::BindVsync, "BindDisplayVsyncEvent"},
            {262, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayVsyncEvent"},
            {263, &INx2Vi2Session::BindChange, "BindDisplayRefreshRateEvent"},
            {264, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayRefreshRateEvent"},
            {265, &INx2Vi2Session::BindChange, "BindDisplayHdrStatusEvent"},
            {266, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayHdrStatusEvent"},
            {267, &INx2Vi2Session::BindChange, "BindDisplayHdrPaperWhiteEvent"},
            {268, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayHdrPaperWhiteEvent"},
            {269, &INx2Vi2Session::BindChange, "BindDisplayBufferMaxResolutionEvent"},
            {270, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayBufferMaxResolutionEvent"},
            {271, &INx2Vi2Session::BindChange, "BindDisplayModeCapabilityEvent"},
            {272, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayModeCapabilityEvent"},
            // Title 1 calls these ~75 times a second with the display name "default"; the
            // auto stub's empty success reply works, but logged two lines per call (a 50 MB log
            // in an 18 minute session).
            {103, &INx2Vi2Session::QueryDisplayRefreshRate, "QueryDisplayRefreshRate"},
            {104, &INx2Vi2Session::QueryDisplayHdrStatus, "QueryDisplayHdrStatus"},
            {105, &INx2Vi2Session::QueryDisplayHdrPaperWhite, "QueryDisplayHdrPaperWhite"},
            {106, &INx2Vi2Session::GetBufferMaxResolution, "GetBufferMaxResolution"},
            // Display/client setup (title 2): nothing to track while presents composite directly.
            {51, &INx2Vi2Session::SucceedQuietly, "ConfigureRequestGroups"},
            {101, &INx2Vi2Session::OpenDisplay, "OpenDisplay"},
            {102, &INx2Vi2Session::CloseDisplay, "CloseDisplay"},
            {111, &INx2Vi2Session::SucceedQuietly, "OpenEndpoint"},
            {112, &INx2Vi2Session::SucceedQuietly, "CloseEndpoint"},
            {201, &INx2Vi2Session::RegisterClientState, "RegisterClientState"},
            {202, &INx2Vi2Session::UnregisterClientState, "UnregisterClientState"},
            {212, &INx2Vi2Session::GetClientAvailability, "GetClientAvailability"},
            {251, &INx2Vi2Session::SucceedQuietly, "BindClientDisplay"},
            {252, &INx2Vi2Session::SucceedQuietly, "UnbindClientDisplay"},
            {228, &INx2Vi2Session::CancelClientBuffer, "CancelClientBuffer"},
            {229, &INx2Vi2Session::PresentClientBuffer, "PresentClientBuffer"},
        });
    }

    ~INx2Vi2Session() override {
        if (m_releases) {
            // Wakes whoever waits for a release, then the syncpoint goes back to nvdrv.
            m_releases.reset();
            ReleaseSyncpoints().FreeSyncpoint(m_release_syncpoint);
        }
        // The vsync callback may be running on the HostTiming thread: empty its event list under
        // its lock first (it holds the state, not this session), then close the events.
        {
            std::scoped_lock lk{m_vsync->mutex};
            m_vsync->events.clear();
        }
        if (m_vsync_timer) {
            system.CoreTiming().UnscheduleEvent(m_vsync_timer);
        }
        for (auto* event : m_events) {
            m_context.CloseEvent(event);
        }
    }

private:
    // 229(u64 client token, u32 slot, u32 image, ...fences): result, u64 mask of buffer slots the
    // client may acquire next, and this buffer's release fence (four zero words: free at once).
    // Every slot is handed back at once (changes.patch's default mask is 0x7fff).
    void PresentClientBuffer(HLERequestContext& ctx) {
        Nx2BurnGuest(); // EDEN_NX2_BURN_GUEST_NS
        const auto* w = ctx.CommandBuffer();
        ++m_presents;
        const u64 present_id = Core::g_nx2_present_count.fetch_add(1, std::memory_order_relaxed) + 1;
        const u32 ran_phase = VideoCommon::Nx2Perf::ab_phase.load(std::memory_order_relaxed);
        Nx2PerfOnPresent(present_id);
        Common::SchedClass::OnPresent(
            present_id, ran_phase, VideoCommon::Nx2Perf::ab_phase.load(std::memory_order_relaxed));
        VideoCommon::PipelineLog::OnPresent(present_id);
        {
            // EDEN_NX2_SKIP_TRACE=1: log every present whose frame had skipped draws.
            static const bool trace = std::getenv("EDEN_NX2_SKIP_TRACE") != nullptr;
            static u64 last_skipped = 0;
            const u64 skipped = Core::g_nx2_skipped_draws.load(std::memory_order_relaxed);
            const u64 delta = skipped - last_skipped;
            last_skipped = skipped;
            m_skip_window_total += delta;
            m_skip_window_frames += delta ? 1 : 0;
            if (trace && delta) {
                LOG_INFO(Service, "nx2:skip present #{} skipped {} draws", m_presents, delta);
            }
            static u64 last_dropped = 0, last_evals = 0, last_false = 0;
            const u64 dropped = Core::g_nx2_cond_dropped_draws.load(std::memory_order_relaxed);
            const u64 evals = Core::g_nx2_cond_evals.load(std::memory_order_relaxed);
            const u64 falses = Core::g_nx2_cond_false.load(std::memory_order_relaxed);
            if (trace) {
                LOG_INFO(Service, "nx2:cond present #{} evals {} false {} dropped {}", m_presents,
                         evals - last_evals, falses - last_false, dropped - last_dropped);
            }
            last_dropped = dropped; last_evals = evals; last_false = falses;
        }
        if (m_presents <= 4 || (m_presents % 600) == 0) {
            LOG_INFO(Service, "nx2:vi2 229 present #{} token={:#x} slot={} image={}", m_presents,
                     u64{w[2]} | (u64{w[3]} << 32), w[4], w[5]);
        }
        // Wait for the previous frame's fence instead of this one, so the game prepares frame N+1
        // while the GPU thread runs frame N (the console keeps several frames in flight). Waiting
        // for this frame serialized the two: 8-56 ms of every 34-105 ms frame on title 1.
        const auto entered = std::chrono::steady_clock::now();
        const u64 enter_ns = Common::DisplayClock::NowNs();
        namespace Tl = Common::FrameTimeline;
        Tl::Record(Tl::Ev::PresentEnter, present_id, m_previous_fence_id, m_previous_fence_value);
        LOG_DEBUG(Service, "nx2:vi2 present #{} fence ({}, {:#x}), waiting for ({}, {:#x}); now {:#x}",
                  m_presents, ~w[22], w[24], m_previous_fence_id, m_previous_fence_value,
                  ~w[22] < 192 ? system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(~w[22]) : 0U);
        WaitForFrame(m_previous_fence_id, m_previous_fence_value);
        m_previous_fence_id = ~w[22];
        m_previous_fence_value = w[24];
        const auto waited = std::chrono::steady_clock::now();
        const u64 composite_ns = Common::DisplayClock::NowNs();
        Tl::Record(Tl::Ev::PresentWaited, present_id);
        Composite(w[5], ~w[22], w[24], w[6], w[7], w[8]);
        const auto composited = std::chrono::steady_clock::now();
        Tl::Record(Tl::Ev::PresentComposited, present_id);
        // Display pacing: the host present thread places each frame on its vblank; here the
        // game is only held to the display's frame rate. Waiting for the tick before the
        // composite as well cost a frame of latency on top of the present thread's.
        const u32 recorder = w[18] & 0xf;
        const std::optional<u32> release = PaceOrQueueRelease(w[12], w[5]);
        const auto paced = std::chrono::steady_clock::now();
        Tl::Record(Tl::Ev::PresentPaced, present_id);
        if (recorder != 0) {
            // Shown now, or (release fence) once the release thread reaches this present's value;
            // a release that got there first found no recorder to stamp.
            std::scoped_lock lk{m_recorded_mutex};
            auto& shown = m_recorded[recorder - 1];
            shown.release = release;
            shown.ticks = !release || m_releases->Reached(*release)
                              ? system.CoreTiming().GetClockTicks()
                              : 0;
        }
        Nx2PerfVsyncGuest(present_id, enter_ns, composite_ns);
        VideoCommon::Nx2Diag::Tick(paced, present_id);
        // Where each frame's time goes on the present thread, averaged per 600 presents: the
        // game is blocked here while Eden's GPU thread catches up (fence) and composites.
        {
            using us = std::chrono::microseconds;
            // long long like the stats: microseconds::rep is long on Linux (std::max needs one type).
            const auto to_us = [](auto d) -> long long {
                return std::chrono::duration_cast<us>(d).count();
            };
            m_stats.fence_us += to_us(waited - entered);
            m_stats.composite_us += to_us(composited - waited);
            m_stats.pace_us += to_us(paced - composited);
            m_stats.max_fence_us = (std::max<long long>)(m_stats.max_fence_us, static_cast<long long>(to_us(waited - entered)));
            if (m_stats.last_present != std::chrono::steady_clock::time_point{}) {
                const long long frame = to_us(entered - m_stats.last_present);
                m_stats.frame_us += frame;
                m_stats.max_frame_us = (std::max)(m_stats.max_frame_us, frame);
                m_stats.hitches += frame > 100'000 ? 1 : 0;
                m_stats.deltas.push_back(frame);
            }
            m_stats.last_present = entered;
            // EDEN_NX2_STATS_PRESENTS=N reports every N presents (default 600) for steady-state FPS.
            static const u32 stats_every = [] {
                const char* value = std::getenv("EDEN_NX2_STATS_PRESENTS");
                const long n = value ? std::strtol(value, nullptr, 10) : 0;
                return n >= 2 ? static_cast<u32>(n) : 600U;
            }();
            if (++m_stats.presents == stats_every) {
                static u64 last_draws = 0;
                const u64 draws = VideoCommon::Nx2Perf::counters
                                      .values[static_cast<size_t>(VideoCommon::Nx2Perf::Counter::Draws)]
                                      .load(std::memory_order_relaxed);
                if (m_skip_window_total != 0) {
                    LOG_WARNING(Service, "nx2:vi2 last {} presents: skipped draws {} in {} frames, {} draws per frame",
                                stats_every, m_skip_window_total, m_skip_window_frames,
                                (draws - last_draws) / stats_every);
                } else {
                    LOG_INFO(Service, "nx2:vi2 last {} presents: skipped draws {} in {} frames, {} draws per frame",
                             stats_every, m_skip_window_total, m_skip_window_frames,
                             (draws - last_draws) / stats_every);
                }
                last_draws = draws;
                m_skip_window_total = m_skip_window_frames = 0;
                // Frame times are present-to-present intervals: one fewer than presents in the
                // first block (no previous present), as many afterwards.
                auto& deltas = m_stats.deltas;
                const long long intervals = static_cast<long long>(deltas.size());
                long long median = 0, p95 = 0;
                if (!deltas.empty()) {
                    std::sort(deltas.begin(), deltas.end());
                    median = deltas.size() % 2 != 0
                                 ? deltas[deltas.size() / 2]
                                 : (deltas[deltas.size() / 2 - 1] + deltas[deltas.size() / 2]) / 2;
                    p95 = deltas[(std::min)(deltas.size() - 1, (deltas.size() * 95 + 99) / 100 - 1)];
                }
                LOG_INFO(Service,
                         "nx2:vi2 last {} presents: frame {} us (max {}, {} over 100 ms), "
                         "median {} us, p95 {} us over {} intervals, blocked on the GPU fence {} "
                         "us (max {}), composite {} us, vblank pacing {} us, {} vblanks asked, "
                         "{} release fences ({} us ahead of their tick, {} held for their buffer)",
                         stats_every, intervals ? m_stats.frame_us / intervals : 0,
                         m_stats.max_frame_us, m_stats.hitches, median, p95, intervals,
                         m_stats.fence_us / stats_every, m_stats.max_fence_us,
                         m_stats.composite_us / stats_every, m_stats.pace_us / stats_every,
                         m_stats.vblanks, m_stats.releases,
                         m_stats.releases ? m_stats.release_lead_us / m_stats.releases : 0,
                         m_stats.release_holds);
                Service::FileSystem::LogStorageReadStats(stats_every);
                m_stats = {.last_present = entered};
            }
        }
        constexpr u64 AvailableSlots = 0x7fff;
        // The release fence in the client's sync handle layout (as INx2VideoSession::HandOut).
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots), static_cast<u32>(AvailableSlots >> 32),
                             release ? ~m_release_syncpoint : 0U, 0, release.value_or(0), 0});
    }

    // The console's compositor frees a buffer only once its frame's GPU fence has passed, which
    // is what keeps a game from running ahead of the GPU. This reply always reports every buffer
    // free, so pace the game here instead: wait (bounded, in case the GPU waits on the CPU) until
    // Eden's GPU thread has processed the frame. Otherwise the game laps the GPU thread and
    // rewrites command memory it hasn't read yet.
    u32 m_wait_timeouts{};
    struct PresentStats {
        long long frame_us{}, fence_us{}, composite_us{}, pace_us{}, max_fence_us{};
        long long max_frame_us{}, hitches{};
        u32 presents{};
        u32 vblanks{}; ///< Vblanks the paced presents asked for
        u32 releases{}, release_holds{}; ///< Release fences returned; held for their buffer first
        long long release_lead_us{};     ///< How far before their tick those presents came
        std::chrono::steady_clock::time_point last_present{};
        std::vector<long long> deltas{}; ///< Raw present-to-present intervals, us
    } m_stats{};
    u32 m_previous_fence_id{~0U}; // none yet (WaitForFrame ignores ids >= 192)
    u32 m_previous_fence_value{};

    // The console flips one frame per 60 Hz vblank and keeps the rest queued, so a game can't
    // present faster than that. Every slot is reported free here: hold each present until the
    // next vblank instead (title 4 ran at up to 160 fps, its timing and audio with it).
    std::chrono::steady_clock::time_point m_next_vblank{};
    u32 m_swap_word{~0U}; ///< Present word 12 as last decoded (~0: none yet)
    u32 m_swap_interval{1}; ///< and its interval and rate, for this session's pacing
    u32 m_refresh_rate{60};
    u32 m_swap_logs{};

    /// EDEN_NX2_SWAP_INTERVAL=<1-4> forces the interval (tests); 0: the game's.
    static u32 ForcedSwapInterval() {
        static const u32 forced_interval = [] {
            const char* value = std::getenv("EDEN_NX2_SWAP_INTERVAL");
            return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
        }();
        return forced_interval;
    }

    // The guest frame interval its present asks for. timing: present word 12, (swap interval
    // << 16) | refresh rate; interval clamped to 1-4, rate 60 outside 30-240 Hz (0 is 1 at
    // 60 Hz). A title that sends interval 2 (0x2003c) wants 30 fps; paced at every 60 Hz vblank
    // it ran at double speed. This session paces by its own decode; the global copy only feeds
    // the host present's cadence (PresentManager::PaceToDisplay, reset to 1 at 60 Hz at each
    // title load). Called only with the speed limit on, so the uncapped path decodes nothing.
    u64 GuestFrameIntervalNs(u32 timing) {
        if (timing != m_swap_word) {
            const u32 forced_interval = ForcedSwapInterval();
            m_swap_word = timing;
            m_swap_interval = std::clamp<u32>(
                forced_interval != 0 ? forced_interval : timing >> 16, 1, 4);
            const u32 rate = timing & 0xffff;
            m_refresh_rate = rate >= 30 && rate <= 240 ? rate : 60;
            Common::DisplayClock::SetGuestSwap(m_swap_interval, m_refresh_rate);
            if (m_swap_logs++ < 16) {
                LOG_INFO(Service,
                         "nx2:vi2 present #{} word 12 = {:#x}: swap interval {}{} at {} Hz",
                         m_presents, timing, m_swap_interval,
                         forced_interval != 0 ? " (EDEN_NX2_SWAP_INTERVAL)" : "", m_refresh_rate);
            }
        }
        return 100'000'000'000ULL * m_swap_interval / m_refresh_rate / Settings::SpeedLimit();
    }

    /// GuestFrameIntervalNs for a paced present, counted for the present stats.
    u64 PacedFrameIntervalNs(u32 timing) {
        m_stats.vblanks += std::clamp<u32>(timing >> 16, 1, 4); // the game's, also when forced
        return GuestFrameIntervalNs(timing);
    }

    // EDEN_NX2_PACE_SLEEP=host|guest|ab: how pacing waits for its tick. host (unset): a host
    // sleep, as before; this service thread runs on guest core 3, so that holds the core for the
    // whole slack and game threads scheduled there run only between presents. guest: a guest
    // kernel sleep until PaceSpinNs before the tick, then a spin for precision (the guest timer
    // wakes later than a host sleep). ab: guest in A/B phase 1, host in phase 0.
    static VideoCommon::Nx2Perf::AbMode PaceSleepMode() {
        using VideoCommon::Nx2Perf::AbMode;
        static const AbMode mode = [] {
            const char* value = std::getenv("EDEN_NX2_PACE_SLEEP");
            const std::string_view text = value != nullptr ? value : "host";
            if (text == "guest") {
                return AbMode::On;
            }
            if (text == "ab") {
                return AbMode::Ab;
            }
            if (text != "host") {
                LOG_WARNING(Service, "EDEN_NX2_PACE_SLEEP={}: not host, guest or ab, taken as host",
                            text);
            }
            return AbMode::Off;
        }();
        return mode;
    }
    static constexpr u64 PaceSpinNs = 250'000;

    /// The guest sleep of EDEN_NX2_PACE_SLEEP=guest until deadline_ns (Common::DisplayClock
    /// time): a guest kernel sleep frees core 3 until PaceSpinNs before it, then WFE (about 1 us
    /// event stream ticks where the probe found it usable) or ISB steps until the deadline.
    void PaceSleepUntil(u64 deadline_ns) {
        namespace Clock = Common::DisplayClock;
        Kernel::KThread& thread = Kernel::GetCurrentThread(kernel);
        const u64 now = Clock::NowNs();
        if (deadline_ns > now + PaceSpinNs) {
            // The guest timer runs on GetGlobalTimeNs, host time that sync_core_speed does not
            // scale (it divides only the guest counter), so the host delta applies as is.
            const Result result = thread.Sleep(
                kernel, kernel.HardwareTimer().GetTick() +
                            static_cast<s64>(deadline_ns - now - PaceSpinNs));
            // Sleep reports success also when termination cut the wait short: check the flag.
            if (result.IsError() || thread.IsTerminationRequested()) {
                return; // terminating: no spin for the rest of the slack
            }
        }
        const bool wfe = VideoCommon::Nx2Perf::WfeEventStreamUsable();
        while (Clock::NowNs() < deadline_ns && !thread.IsTerminationRequested()) {
#if defined(__aarch64__)
            if (wfe) {
                __asm__ volatile("wfe" ::: "memory");
            } else {
                __asm__ volatile("isb" ::: "memory");
            }
#endif
        }
    }

    /// Moves the steady-clock grid on by one present; returns the tick this present is due at
    /// (a present later than one hold past its tick restarts the grid and is due at once) and
    /// the time it was compared with.
    std::pair<std::chrono::steady_clock::time_point, std::chrono::steady_clock::time_point>
    AdvanceVblank(u32 timing) {
        const auto interval = std::chrono::nanoseconds{PacedFrameIntervalNs(timing)};
        const auto now = std::chrono::steady_clock::now();
        if (now > m_next_vblank + interval) {
            // Running slower than the swap interval: show at once and don't bank the lost time.
            m_next_vblank = now;
        }
        const auto due = m_next_vblank;
        m_next_vblank += interval;
        return {due, now};
    }

    void PaceToVblank(u32 timing) {
        const auto [due, now] = AdvanceVblank(timing);
        if (now < due) {
            if (VideoCommon::Nx2Perf::AbOn(PaceSleepMode())) {
                PaceSleepUntil(Common::DisplayClock::NowNs() +
                               static_cast<u64>(
                                   std::chrono::duration_cast<std::chrono::nanoseconds>(due - now)
                                       .count()));
            } else {
                std::this_thread::sleep_until(due);
            }
        }
    }

    // Display pacing: the same frame grid (word 12's interval, x speed), but its ticks are display vblanks
    // (every 2nd on a 120 Hz display) from Common::DisplayClock, so the guest runs at the rate
    // the host present shows frames and never drifts against it. A frame late by less than a
    // tick doesn't wait (the next one gets less time); one later than that restarts the grid. Steady-clock grid when the
    // display isn't a whole multiple of the frame rate or reports no vblanks.
    u64 m_next_tick_ns{};

    /// Moves the display grid on by one present; returns the tick this present is due at.
    u64 AdvanceTick(u32 timing) {
        namespace Clock = Common::DisplayClock;
        const u64 interval = PacedFrameIntervalNs(timing);
        const Clock::Grid grid = Clock::Get();
        const Clock::Cadence cadence = Clock::CadenceFor(grid, interval);
        const u64 now = Clock::NowNs();
        if (m_next_tick_ns == 0 || now > m_next_tick_ns + cadence.tick_ns) {
            // Running slower than the cadence: show at once and don't bank the lost time.
            m_next_tick_ns = now;
        }
        const u64 due = m_next_tick_ns;
        m_next_tick_ns += cadence.tick_ns;
        if (cadence.locked) {
            m_next_tick_ns = Clock::NearestVblank(grid, m_next_tick_ns);
        }
        return due;
    }

    void PaceToDisplay(u32 timing) {
        const u64 due = AdvanceTick(timing);
        if (Common::DisplayClock::NowNs() < due) {
            if (VideoCommon::Nx2Perf::AbOn(PaceSleepMode())) {
                PaceSleepUntil(due);
            } else {
                Common::DisplayClock::SleepUntil(due);
            }
        }
    }

    // Release fences (default; EDEN_NX2_PRESENT_QUEUE=0: the present call waits for its tick as
    // it used to). A game times its frame across the present call and waits for its next buffer
    // afterwards (Mario Kart World: nvnSyncWait on two syncs, outside the cost its frame-rate
    // choice reads). Holding the present until its tick reads as a slow frame; on the console
    // the call returns at once and the buffer's release paces the game. So the present returns a
    // release fence that is reached at its tick. The game then runs as many frames ahead of
    // its ticks as it has buffers and writes its next frame while the GPU thread still works on
    // the last one, as it does without a speed limit.
    static bool PresentQueue() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_PRESENT_QUEUE");
            return value == nullptr || std::strtol(value, nullptr, 10) != 0;
        }();
        return enabled;
    }

    Nvidia::NvCore::SyncpointManager& ReleaseSyncpoints() {
        return system.ServiceManager()
            .GetService<Nvidia::NVDRV>("nvdrv", true)
            ->GetModule()
            ->GetContainer()
            .GetSyncpointManager();
    }

    /// Paces this present: waits for its tick and returns nothing, or with release fences returns
    /// the release syncpoint's value that is reached at the tick. Unpaced (no speed limit):
    /// nothing, no wait.
    std::optional<u32> PaceOrQueueRelease(u32 timing, u32 image) {
        namespace Clock = Common::DisplayClock;
        if (!Settings::values.use_speed_limit.GetValue() || Settings::SpeedLimit() == 0) {
            return std::nullopt;
        }
        // (The release thread stamps guest ticks, which only multicore keeps readable off the
        // CPU thread.)
        if (!PresentQueue() || !Settings::values.use_multi_core.GetValue()) {
            if (Clock::PacingEnabled()) {
                PaceToDisplay(timing);
            } else {
                PaceToVblank(timing);
            }
            return std::nullopt;
        }
        if (!m_releases) {
            m_release_syncpoint = ReleaseSyncpoints().AllocateSyncpoint(false);
            m_releases = std::make_unique<Nx2PresentReleases>(
                system.Host1x().GetSyncpointManager(), m_release_syncpoint, [this](u32 value) {
                    // The recorder of the present with this value, unless a later present took it.
                    std::scoped_lock lk{m_recorded_mutex};
                    for (auto& shown : m_recorded) {
                        if (shown.release == value) {
                            shown.ticks = system.CoreTiming().GetClockTicks();
                        }
                    }
                });
            LOG_INFO(Service, "nx2:vi2 buffer releases on syncpoint {}", m_release_syncpoint);
        }
        // A buffer can't be presented again before its last release: this holds a game that
        // doesn't wait for its fences to the frame rate, as many frames ahead as it has buffers.
        // (Pacing only: the frame was composited above.)
        auto last = std::ranges::find(m_image_releases, image, &ImageRelease::image);
        if (last == m_image_releases.end()) {
            last = std::ranges::min_element(m_image_releases, {}, &ImageRelease::due_ns);
            *last = {image, 0};
        }
        if (last->due_ns > Clock::NowNs()) {
            Clock::SleepUntil(last->due_ns);
            ++m_stats.release_holds;
        }
        u64 due, now;
        if (Clock::PacingEnabled()) {
            due = AdvanceTick(timing);
            now = Clock::NowNs();
        } else {
            const auto [steady_due, steady_now] = AdvanceVblank(timing);
            now = Clock::NowNs();
            due = steady_due > steady_now
                      ? now + static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   steady_due - steady_now)
                                                   .count())
                      : now;
        }
        last->due_ns = due;
        ++m_stats.releases;
        m_stats.release_lead_us += due > now ? static_cast<long long>((due - now) / 1000) : 0;
        return m_releases->Queue(due);
    }

    struct ImageRelease {
        u32 image{~0U};
        u64 due_ns{};
    };
    u32 m_release_syncpoint{};
    std::unique_ptr<Nx2PresentReleases> m_releases;
    std::array<ImageRelease, 16> m_image_releases{}; ///< The last release tick of the images shown

    void WaitForFrame(u32 fence_id, u32 fence_value) {
        if (fence_id >= 192) {
            return;
        }
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const auto start = std::chrono::steady_clock::now();
        // Long enough to cover shader/pipeline compile stalls: a game that gets more than a few
        // command buffers ahead misses the equal-value gates its other channels acquire.
        const auto deadline = start + std::chrono::milliseconds{4000};
        if (!syncpoints.IsReadyGuest(fence_id, fence_value)) {
            // Woken by the GPU thread as it reaches the fence. Polling with 200 us sleeps slept
            // about 1 ms per check on Windows, added to every frame. An action left registered
            // after a timeout fires later on a state nobody waits on.
            struct Wake {
                std::mutex mutex;
                std::condition_variable cv;
                bool done{};
            };
            auto wake = std::make_shared<Wake>();
            syncpoints.RegisterGuestAction(fence_id, fence_value, [wake] {
                {
                    std::scoped_lock lk{wake->mutex};
                    wake->done = true;
                }
                wake->cv.notify_all();
            });
            std::unique_lock lk{wake->mutex};
            while (!wake->done && system.IsPoweredOn() &&
                   std::chrono::steady_clock::now() < deadline) {
                wake->cv.wait_for(lk, std::chrono::milliseconds{50});
            }
        }
        if (!syncpoints.IsReadyGuest(fence_id, fence_value) && m_wait_timeouts++ < 64) {
            LOG_WARNING(Service, "nx2:vi2 present #{} fence ({}, {}) not reached in 4 s (now {})",
                        m_presents, fence_id, fence_value, syncpoints.GetGuestSyncpointValue(fence_id));
        }
        if (m_presents <= 8 || (m_presents % 600) == 0) {
            LOG_INFO(Service, "nx2:vi2 present #{} fence ({}, {}) now {}, waited {} us",
                     m_presents, fence_id, fence_value, syncpoints.GetGuestSyncpointValue(fence_id),
                     std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count());
        }
    }

    // Shows a presented native image: word 5 is the image id, ~word 22 / word 24 the GPU fence
    // (syncpoint, value) to wait for (layout from changes.patch). The image is a block-linear
    // RGBA8, RGB10A2 or RGBA16F surface in the console's native GOB layout at GPU address == CPU address.
    void Composite(u32 image_id, u32 fence_id, u32 fence_value, u32 crop_origin, u32 crop_end,
                   u32 flags) {
        NotifyHdrChange();
        u64 address{};
        Nx2ImageLayout layout{};
        Nx2NativeImageFormat image_format{};
        u32 image_word7{};
        bool told_hdr{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(image_id);
            if (image == m_objects->images.end()) {
                return;
            }
            const auto memory = m_objects->memories.find(image->second.memory);
            if (memory == m_objects->memories.end() || memory->second.address == 0) {
                return;
            }
            address = memory->second.address;
            layout = Nx2CalculateImageLayout(image->second.preference.data());
            image_format = static_cast<Nx2NativeImageFormat>(image->second.preference[6]);
            image_word7 = image->second.preference[7];
            told_hdr = image->second.told_hdr;
        }
        const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address);
        if (!device) {
            LOG_WARNING(Service, "nx2:vi2 present: image {} at {:#x} has no device mapping",
                        image_id, address);
            return;
        }
        auto crop = Nx2PresentCrop(crop_origin, crop_end, flags, layout.width, layout.height,
                                   !Settings::IsDockedMode());
        static const u32 env_crop_w = [] {
            const char* v = std::getenv("EDEN_NX2_CROP_WIDTH");
            return v ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : 0U;
        }();
        static const u32 env_crop_h = [] {
            const char* v = std::getenv("EDEN_NX2_CROP_HEIGHT");
            return v ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : 0U;
        }();
        if (env_crop_w != 0 && env_crop_h != 0) {
            crop = {0, 0, static_cast<int>(env_crop_w), static_cast<int>(env_crop_h)};
        }
        const u64 shown = (u64{layout.width} << 48) | (u64{layout.height} << 32) |
                          (static_cast<u64>(crop.GetWidth()) << 16) | crop.GetHeight();
        if (m_presents <= 4 || shown != m_shown_layout) {
            m_shown_layout = shown;
            LOG_INFO(Service, "nx2:vi2 composite image {} layout {}x{}, crop ({},{})-({},{}) "
                     "metadata {:08x} {:08x} {:08x}", image_id, layout.width, layout.height,
                     crop.left, crop.top, crop.right, crop.bottom, crop_origin, crop_end, flags);
        }
        std::vector<Tegra::FramebufferConfig> layers{Tegra::FramebufferConfig{
            .address = *device,
            .offset = 0,
            .width = layout.width,
            .height = layout.height,
            .stride = static_cast<u32>(
                layout.pitch / (image_format == Nx2NativeImageFormat::Rgba16Float ? 8 : 4)),
            .allocation_size = layout.size,
            .block_height_log2 = layout.block_height_log2 >= 3
                                     ? std::make_optional(layout.block_height_log2 - 3)
                                     : std::nullopt,
            // Image preference word 6: 1 = RGBA8, 4 = RGB10A2, 5 = RGBA16F (upstream: Fire Emblem:
            // Fortune's Weave presents RGB10A2, shown as RGBA8 it decoded wrongly).
            .pixel_format = image_format == Nx2NativeImageFormat::Rgba16Float
                                ? android::PixelFormat::RgbaFp16
                            : image_format == Nx2NativeImageFormat::Rgb10A2
                                ? android::PixelFormat::Rgba1010102
                                : android::PixelFormat::Rgba8888,
            // Present flag bit 18 (the lower-left origin SetNativeWindowNextOrigin sets) requests
            // a vertical flip (upstream 0b2fdacaa2: Kirby's Switch 2 Edition program).
            .transform_flags = (flags & (1U << 18)) != 0 ? android::BufferTransformFlags::FlipV
                                                         : android::BufferTransformFlags::Unset,
            .crop_rect = crop,
            .blending = Tegra::BlendMode::Opaque,
            .native_tiling = true,
            .color_space = Nx2NativeImageColorSpace(image_format, told_hdr),
            .linear_unit_luminance = image_format == Nx2NativeImageFormat::Rgba16Float
                                         ? static_cast<u16>((image_word7 >> 8) & 0xFFFF)
                                         : u16{},
        }};
        std::vector<Nvidia::NvFence> fences;
        if (fence_id < 192) {
            fences.push_back({static_cast<s32>(fence_id), fence_value});
        }
        // The capture rides on this present's composite job, so the file named for this present
        // holds this present's frame (a screenshot requested after the job went to whichever
        // composite came next, and one request at a time dropped about every other present).
        auto capture = CaptureFrame(image_id);
        const bool captured = capture != nullptr;
        system.GPU().RequestComposite(std::move(layers), std::move(fences), std::move(capture));
        if (captured) {
            DumpImage(address, layout, image_format, crop, told_hdr);
        }
        DumpRanges();
        system.SpeedLimiter().DoSpeedLimiting(system.CoreTiming().GetGlobalTimeUs());
        system.GetPerfStats().EndSystemFrame();
        system.GetPerfStats().BeginSystemFrame();
    }

    // EDEN_NX2_FRAME_CAPTURE=<dir>: every 120th present, save what the renderer shows as
    // nx2-frame-<n>.tga in <dir> (lets hidden test runs check the output; idea from changes.patch).
    /// The capture of this present, if any: taken by this present's own composite.
    std::shared_ptr<VideoCore::FrameCapture> CaptureFrame(u32 image_id) {
        static const char* const directory = std::getenv("EDEN_NX2_FRAME_CAPTURE");
        // EDEN_NX2_FRAME_CAPTURE_EVERY=<n>: capture interval in presents (default 120).
        // EDEN_NX2_FRAME_CAPTURE_TRIGGER=<file>: capture only while that file exists.
        static const u64 every = [] {
            const char* value = std::getenv("EDEN_NX2_FRAME_CAPTURE_EVERY");
            const u64 parsed = value ? std::strtoull(value, nullptr, 10) : 0;
            return parsed ? parsed : u64{120};
        }();
        static const char* const trigger = std::getenv("EDEN_NX2_FRAME_CAPTURE_TRIGGER");
        if (directory == nullptr || (m_presents % every) != (every == 1 ? 0 : 1)) {
            return {};
        }
        if (trigger != nullptr && !std::filesystem::exists(trigger)) {
            return {};
        }
        // EDEN_NX2_FRAME_CAPTURE_FROM / _TO=<present>: capture only inside that present range.
        static const u64 from = [] {
            const char* value = std::getenv("EDEN_NX2_FRAME_CAPTURE_FROM");
            return value ? std::strtoull(value, nullptr, 10) : u64{0};
        }();
        static const u64 to = [] {
            const char* value = std::getenv("EDEN_NX2_FRAME_CAPTURE_TO");
            return value ? std::strtoull(value, nullptr, 10) : ~u64{0};
        }();
        if (m_presents < from || m_presents > to) {
            return {};
        }
        // Each capture has its own pixel buffer and belongs to this present's composite.
        const auto layout = Layout::DefaultFrameLayout(1280, 720);
        auto pixels = std::make_shared<std::vector<u8>>(layout.width * layout.height * 4);
        const std::string path =
            fmt::format("{}/nx2-frame-{:05}.tga", directory, m_presents);
        LOG_INFO(Service, "nx2:capture present {} image {}", m_presents, image_id);
        return std::make_shared<VideoCore::FrameCapture>(VideoCore::FrameCapture{
            .bits = pixels->data(),
            .callback =
                [pixels, layout, path](bool invert_y) {
                    std::array<u8, 18> header{};
                    header[2] = 2; // uncompressed true colour
                    header[12] = static_cast<u8>(layout.width);
                    header[13] = static_cast<u8>(layout.width >> 8);
                    header[14] = static_cast<u8>(layout.height);
                    header[15] = static_cast<u8>(layout.height >> 8);
                    header[16] = 32;
                    // Descriptor bit 5: rows top to bottom. invert_y means the data is bottom-up.
                    header[17] = invert_y ? 0x08 : 0x28;
                    if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                        std::fwrite(header.data(), 1, header.size(), file);
                        std::fwrite(pixels->data(), 1, pixels->size(), file);
                        std::fclose(file);
                    }
                },
            .layout = layout,
        });
    }

    // EDEN_NX2_DUMP=<present>:<hex GPU address>:<hex size>[,<hex GPU address>:<hex size>...]: at
    // that present, save the HOST bytes behind those GPU addresses as nx2-dump-<address>.bin (and
    // what was read as nx2-dump-<address>.bin.txt) in the EDEN_NX2_FRAME_CAPTURE directory: the
    // host image starting at the address (level 0, linear rows), else the buffer cache copies of
    // the range (RasterizerInterface::Nx2HostDump; guest memory is not read back).
    void DumpRanges() {
        static const std::string spec = [] {
            const char* text = std::getenv("EDEN_NX2_DUMP");
            return text ? std::string{text} : std::string{};
        }();
        if (spec.empty() || m_presents != std::strtoull(spec.c_str(), nullptr, 10)) {
            return;
        }
        const char* const directory = std::getenv("EDEN_NX2_FRAME_CAPTURE");
        size_t position = spec.find(':');
        while (position != std::string::npos) {
            char* end{};
            const u64 address = std::strtoull(spec.c_str() + position + 1, &end, 16);
            const u64 size = *end == ':' ? std::strtoull(end + 1, &end, 16) : 0;
            position = spec.find(',', position + 1); // the next "address:size"
            // On the GPU thread, as DumpBytes.
            static_cast<void>(system.GPU().RunOnGpuThread(
                [&system = system, address, size,
                 path = fmt::format("{}/nx2-dump-{:x}.bin", directory ? directory : ".", address)] {
                    system.GPU().Renderer().ReadRasterizer()->Nx2HostDump(address, size, path);
                }));
        }
    }

    // EDEN_NX2_FRAME_CAPTURE_RAW=1: with each capture also save the presented image's own bytes
    // (block-linear, the game's format, before any conversion) as nx2-image-<n>.bin and its layout
    // as nx2-image-<n>.txt in the capture directory, e.g. to measure the PQ levels a title writes.
    void DumpImage(u64 address, const Nx2ImageLayout& layout, Nx2NativeImageFormat format,
                   const Common::Rectangle<int>& crop, bool told_hdr) {
        static const bool raw = std::getenv("EDEN_NX2_FRAME_CAPTURE_RAW") != nullptr;
        if (!raw) {
            return;
        }
        const std::string base =
            fmt::format("{}/nx2-image-{:05}", std::getenv("EDEN_NX2_FRAME_CAPTURE"), m_presents);
        if (std::FILE* file = std::fopen((base + ".txt").c_str(), "w")) {
            fmt::print(file,
                       "width {} height {} pitch {} block_height_log2 {} format {} told_hdr {} "
                       "crop {} {} {} {}\n",
                       layout.width, layout.height, layout.pitch, layout.block_height_log2,
                       static_cast<u32>(format), told_hdr ? 1 : 0, crop.left, crop.top,
                       crop.right, crop.bottom);
            std::fclose(file);
        }
        DumpBytes(address, layout.size, base + ".bin");
    }

    /// Flushes [address, address + size) back from the host GPU and saves its bytes to path.
    void DumpBytes(u64 address, u64 size, std::string path) {
        // On the GPU thread: waiting for it here can deadlock with a GPU wait on this present.
        static_cast<void>(system.GPU().RunOnGpuThread([&system = system, address, size,
                                                       path = std::move(path)] {
            std::vector<u8> bytes(size);
            for (u64 current = address; current < address + size;) {
                const u64 chunk = std::min((current | 0xfff) + 1, address + size) - current;
                if (const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(current)) {
                    system.GPU().Renderer().ReadRasterizer()->FlushRegion(*device, chunk);
                    system.Host1x().MemoryManager().ReadBlock(*device, bytes.data() + (current - address), chunk);
                }
                current += chunk;
            }
            if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                std::fwrite(bytes.data(), 1, bytes.size(), file);
                std::fclose(file);
            }
            LOG_INFO(Service, "nx2: dumped {:#x} bytes at {:#x} to {}", size, address, path);
        }));
    }

    // 212(u64 client token): u64 mask of the buffer slots the client may acquire. The auto stub's
    // zero mask left the client no buffer and it tore its display down.
    void GetClientAvailability(HLERequestContext& ctx) {
        constexpr u64 AvailableSlots = 0x7fff;
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots), static_cast<u32>(AvailableSlots >> 32)});
    }

    // 228(u64 token, u32 slot): return a buffer without presenting it.
    void CancelClientBuffer(HLERequestContext& ctx) {
        constexpr u64 AvailableSlots = 0x7fff;
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots),
                             static_cast<u32>(AvailableSlots >> 32), 0, 0, 0, 0});
    }

    // What an SDR answer carries: the values the Switch 2 HDR calibration starts from (300 nits,
    // two thirds of it). Every SDR answer is exactly this, whatever the screen reports, so SDR
    // play sees the replies it always got.
    static constexpr u16 SdrPeakLuminance = 300;
    static constexpr u16 SdrReferenceWhite = 200;

    // The HDR output the guest is told about: the HDR setting combined with the screen showing
    // the game (macOS: its EDR headroom), and HDR only while the host swapchain really presents
    // HDR, so an SDR screen or surface gets an SDR frame and an HDR one the game's own HDR.
    Common::HdrOutput ResolveHostHdrOutput(std::optional<Common::DisplayHdrInfo>& display) {
        const auto& monitor = Common::DisplayHdrMonitor::Instance();
        display = monitor.Current();
        auto output = Common::ResolveGuestHdrOutput(
            display, Settings::values.hdr_mode.GetValue(),
            Settings::values.hdr_peak_luminance.GetValue(),
            Settings::values.hdr_reference_white.GetValue(), monitor.PresentingHdr());
        if (!output.enabled) {
            output.peak_luminance = SdrPeakLuminance;
            output.reference_white = SdrReferenceWhite;
        }
        return output;
    }

    static u64 HdrOutputKey(const Common::HdrOutput& output) {
        return (u64{output.enabled} << 32) | (u64{output.peak_luminance} << 16) |
               output.reference_white;
    }

    Common::HdrOutput QueryHostHdrOutput() {
        std::optional<Common::DisplayHdrInfo> display;
        const auto output = ResolveHostHdrOutput(display);
        const u64 logged = HdrOutputKey(output);
        if (logged != m_logged_hdr_output) {
            m_logged_hdr_output = logged;
            LOG_INFO(Service,
                     "nx2:vi2 HDR status: {} peak {} nits, reference white {} nits (display: {}, "
                     "swapchain: {})",
                     output.enabled ? "HDR" : "SDR", output.peak_luminance, output.reference_white,
                     display ? fmt::format("hdr={} max {} nits, SDR white {} nits",
                                           display->hdr_enabled, display->max_luminance,
                                           display->sdr_white_level)
                             : std::string{"no host query"},
                     Common::DisplayHdrMonitor::Instance().PresentingHdr() ? "HDR" : "SDR");
        }
        return output;
    }

    // A screen or swapchain change wakes the slots bound to the HDR status and paper white events
    // (265/267) whose last reply is now stale, so the game queries again and switches between SDR
    // and HDR images. Runs at every present; costs an atomic load while nothing changes.
    void NotifyHdrChange() {
        const u64 generation = Common::DisplayHdrMonitor::Instance().Generation();
        if (generation == m_hdr_generation) {
            return;
        }
        m_hdr_generation = generation;
        if ((m_hdr_status_slots | m_hdr_paper_white_slots) == 0) {
            return;
        }
        std::optional<Common::DisplayHdrInfo> display;
        const u32 slots = m_hdr_notifications.ChangedSlots(
            ResolveHostHdrOutput(display), m_hdr_status_slots, m_hdr_paper_white_slots);
        if (slots == 0) {
            return;
        }
        LOG_INFO(Service, "nx2:vi2 display HDR state changed, signalling the game");
        for (u32 index = 0; index < m_native_events.size(); ++index) {
            if ((slots >> index) & 1 && m_native_events[index]) {
                m_native_events[index]->Signal(system.Kernel());
            }
        }
    }

    void Handshake(HLERequestContext& ctx) {
        TipcHandshake(ctx, "nx2:vi2");
    }

    void ReturnOne(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:vi2 TIPC {}, returning 1", ctx.GetCommand());
        TipcReplyWords(ctx, {1});
    }

    // nn::vi2::QueryDisplayRefreshRate(display name): u32 refresh rate in Hz, then a bool (a u64
    // in all). nn::vi::detail::DefaultDisplay::QueryRefreshRate takes only -1, 60 or 120 and fails
    // on anything else; a one-word reply left the bool to whatever the message buffer held.
    void QueryDisplayRefreshRate(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {60, 0});
    }

    // nn::vi2::QueryDisplayHdrStatus(display name): u64 output format (1 = SDR, 2 = HDR), u16
    // peak luminance in nits. The SDK converts the format to its public 0/1 before
    // DefaultDisplay tests for HDR. The empty reply this had left the request's words as the
    // format: a title that re-queries on its HDR status event could read HDR one call and SDR
    // the next and rebuild its window images.
    void QueryDisplayHdrStatus(HLERequestContext& ctx) {
        const auto status = m_hdr_notifications.RecordStatus(QueryHostHdrOutput());
        {
            std::scoped_lock lk{m_objects->mutex};
            m_objects->told_hdr = status.enabled;
        }
        TipcReplyWords(ctx, {status.enabled ? 2U : 1U, 0, status.peak_luminance});
    }

    // nn::vi2::QueryDisplayHdrPaperWhite(display name): u16 reference white in nits.
    void QueryDisplayHdrPaperWhite(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {m_hdr_notifications.RecordPaperWhite(QueryHostHdrOutput())});
    }

    // The highest buffer resolution mode of the "default" display. A title picks its output from
    // it: 1 -> 1280x720, 2 -> 1920x1080, 4 and 8 -> 2560x1440; 0 (the auto stub's reply), 3 and 5
    // fall back to 720p. Docked reports 4, handheld 2 (the screen is 1080p).
    void GetBufferMaxResolution(HLERequestContext& ctx) {
        const auto* packet = ctx.CommandBuffer();
        const u64 name = u64{packet[2]} | (u64{packet[3]} << 32);
        constexpr u64 DefaultDisplay = 0x00746c7561666564ULL; // "default"
        Result result = Kernel::ResultInvalidCombination;
        u64 mode{};
        if (packet[0] == 0x7a && packet[1] == 2) {
            result = Result{ErrorModule::VI, 7};
            if (name == DefaultDisplay) {
                mode = Settings::IsDockedMode() ? 4 : 2;
                result = ResultSuccess;
            }
        }
        IPC::ResponseBuilder rb{ctx, 4};
        rb.Push(result.raw);
        rb.Push(mode);
        LOG_DEBUG(Service_VI, "nx2:vi2 max resolution: name={:#x} docked={} result={:#x} mode={}",
                  name, Settings::IsDockedMode(), result.raw, mode);
    }

    // The same reply as the auto stub (success, no data), without its log lines.
    void SucceedQuietly(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Must be < 8; nn::vi::detail::LayerHistory creates 7 timestamp recorders per layer.
    void GetTimestampRecorderCount(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:vi2 TIPC 5, returning 7");
        TipcReplyWords(ctx, {7});
    }

    // 53(B buffer, u32 recorder, u64 checkpoint bits, u64 max count): one u64 tick per checkpoint
    // bit, in bit order, then the u64 byte count written and a u8 "still pending". A present names
    // its recorder in word 18 (bits 0-3, recorder + 1). nn::vi::ListFrameHistory reports a frame as
    // shown only once its recorder has a tick, and Unreal's frame flip tracking waits for that:
    // Orbitals aborted after its 70 s render fence timeout while this replied nothing.
    void GetRecordedTimestamps(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 recorder = w[5];
        const u64 checkpoints = (u64{w[6]} | (u64{w[7]} << 32)) & 0x1f;
        const u64 max_count = u64{w[8]} | (u64{w[9]} << 32);
        u64 shown{};
        if (recorder < m_recorded.size()) {
            std::scoped_lock lk{m_recorded_mutex};
            shown = m_recorded[recorder].ticks;
        }
        if (shown == 0) {
            TipcReplyWords(ctx, {0, 0, 1});
            return;
        }
        std::vector<u64> ticks(std::min<u64>(std::popcount(checkpoints), max_count), shown);
        const size_t size = std::min(ticks.size() * sizeof(u64), ctx.GetWriteBufferSize(0));
        if (size != 0) {
            ctx.WriteBufferB(ticks.data(), size, 0);
        }
        TipcReplyWords(ctx, {static_cast<u32>(size), 0, 0});
    }

    // 11: the notification event the SDK's render thread waits on while it tears a client down.
    // One event per session, signalled as bitmaps fill (201/202, 101/102); a fresh, never
    // signalled event per call left that thread blocked forever after 202.
    void GetNotificationEvent(HLERequestContext& ctx) {
        if (!m_notification_event) {
            m_notification_event = m_context.CreateEvent(fmt::format("nx2:vi2:Notify{}", m_events.size()));
            m_events.push_back(m_notification_event);
        }
        if (AnyNotification()) {
            m_notification_event->Signal(system.Kernel());
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, m_notification_event->GetReadableEvent());
    }

    // 21(W: 32 u32 notification counts): hand them over and clear.
    void GetNotifications(HLERequestContext& ctx) {
        const auto size = std::min<std::size_t>(ctx.GetWriteBufferSize(), sizeof(m_notifications));
        if (size != 0) {
            ctx.WriteBuffer(m_notifications.data(), size);
        }
        if (size >= sizeof(m_notifications)) {
            m_notifications.fill(0);
            if (m_notification_event) {
                m_notification_event->Clear(system.Kernel());
            }
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 101(u64 display "default", u32 flags): remember which notification index this display owns.
    void OpenDisplay(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        m_display_notification = w[4];
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 102(u64 display): the display retired, wake whoever waits for that notification.
    void CloseDisplay(HLERequestContext& ctx) {
        Notify(m_display_notification);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 201(u64 token, u32 retire notification, u32 available notification).
    void RegisterClientState(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 token = u64{w[2]} | (u64{w[3]} << 32);
        if (token != 0 && w[4] < m_notifications.size() * 32 && w[5] < m_notifications.size() * 32 &&
            w[4] != w[5]) {
            m_clients[token] = w[4];
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 202(u64 token): the client retired; the SDK's render thread blocks on this notification.
    void UnregisterClientState(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 token = u64{w[2]} | (u64{w[3]} << 32);
        const auto client = m_clients.find(token);
        if (client != m_clients.end()) {
            LOG_INFO(Service, "nx2:vi2 client {:#x} retired, notification {}", token, client->second);
            Notify(client->second);
            m_clients.erase(client);
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    bool AnyNotification() const {
        return std::ranges::any_of(m_notifications, [](u32 bits) { return bits != 0; });
    }

    void Notify(u32 index) {
        if (index >= m_notifications.size() * 32) {
            return;
        }
        m_notifications[index / 32] |= 1U << (index % 32);
        if (m_notification_event) {
            m_notification_event->Signal(system.Kernel());
        }
    }

    std::map<u64, u32> m_clients; // token -> retire notification index
    std::array<u32, 32> m_notifications{};
    u32 m_display_notification{};
    Kernel::KEvent* m_notification_event{};

    // 31(u32 index < 8): the session's event for that slot (the sdk picks a free index). The
    // 261..272 commands bind a slot to a display event source and unbind it again. Until a slot
    // is bound it fires on every vblank, as all of them used to.
    void AcquireNativeEvent(HLERequestContext& ctx) {
        const u32 index = ctx.CommandBuffer()[2];
        if (index >= m_native_events.size()) {
            LOG_ERROR(Service, "nx2:vi2 31 index {} out of range", index);
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(ResultUnknown);
            return;
        }
        LOG_INFO(Service, "nx2:vi2 31 native event {}", index);
        ReplyNativeEvent(ctx, index);
    }

    // 32(u32 index, copy handle): the client hands back its handle for an acquired slot and gets
    // the slot's event again; the handle descriptor and handle come before the index. Games call
    // it for slot 0 right after binding it to vsync. Title 1's main thread waits on this event
    // until it has fired twice before it submits any GPU work, and hung there while it never
    // fired.
    void DuplicateNativeEvent(HLERequestContext& ctx) {
        const u32* words = ctx.CommandBuffer();
        u32 data = 2;
        if (words[1] >> 31) {
            const u32 descriptor = words[2];
            data = 3 + ((descriptor >> 1) & 0xf) + ((descriptor >> 5) & 0xf) + (descriptor & 1 ? 2 : 0);
        }
        const u32 index = words[data];
        if (index >= m_native_events.size()) {
            LOG_ERROR(Service, "nx2:vi2 32 index {} out of range", index);
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(ResultUnknown);
            return;
        }
        LOG_INFO(Service, "nx2:vi2 32 native event {}", index);
        ReplyNativeEvent(ctx, index);
    }

    // 261(u64 display name, u32 index): fire the slot on every vblank.
    void BindVsync(HLERequestContext& ctx) {
        const u32 index = ctx.CommandBuffer()[4];
        LOG_INFO(Service, "nx2:vi2 261 native event {} -> vsync", index);
        if (index < m_native_events.size() && m_native_events[index]) {
            SetVsyncSlot(index, true);
            m_hdr_status_slots &= ~(1U << index);
            m_hdr_paper_white_slots &= ~(1U << index);
        }
        TipcReplyWords(ctx, {});
    }

    // 263/265/267/269/271(u64 display name, u32 index): fire the slot when the display's refresh
    // rate, HDR status, HDR paper white, buffer max resolution or mode capability changes, so the
    // game re-queries it. Fire once so the game reads the current state, then leave the slot
    // quiet; HDR status and paper white fire again when the host screen changes
    // (NotifyHdrChange). Kirby Air Riders re-queried its HDR status on every present while this
    // slot fired with vsync.
    void BindChange(HLERequestContext& ctx) {
        const u32 index = ctx.CommandBuffer()[4];
        LOG_INFO(Service, "nx2:vi2 {} native event {} -> change notification", ctx.GetCommand(), index);
        if (index < m_native_events.size() && m_native_events[index]) {
            SetVsyncSlot(index, false);
            const u32 command = ctx.GetCommand();
            const u32 bit = 1U << index;
            m_hdr_status_slots = (m_hdr_status_slots & ~bit) | (command == 265 ? bit : 0);
            m_hdr_paper_white_slots = (m_hdr_paper_white_slots & ~bit) | (command == 267 ? bit : 0);
            m_native_events[index]->Signal(system.Kernel());
        }
        TipcReplyWords(ctx, {});
    }

    // 262..272 even (u64 display name, u32 index): detach the slot from its source.
    void UnbindNativeEvent(HLERequestContext& ctx) {
        const u32 index = ctx.CommandBuffer()[4];
        LOG_INFO(Service, "nx2:vi2 {} native event {} unbound", ctx.GetCommand(), index);
        if (index < m_native_events.size() && m_native_events[index]) {
            SetVsyncSlot(index, false);
            m_hdr_status_slots &= ~(1U << index);
            m_hdr_paper_white_slots &= ~(1U << index);
        }
        TipcReplyWords(ctx, {});
    }

    void ReplyNativeEvent(HLERequestContext& ctx, u32 index) {
        auto*& event = m_native_events[index];
        if (!event) {
            event = m_context.CreateEvent(fmt::format("nx2:vi2:Native{}", index));
            m_events.push_back(event);
            SetVsyncSlot(index, true);
            StartVsyncTimer();
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    void SetVsyncSlot(u32 index, bool on) {
        auto* event = m_native_events[index];
        std::scoped_lock lk{m_vsync->mutex};
        auto& list = m_vsync->events;
        const auto it = std::find(list.begin(), list.end(), event);
        if (on && it == list.end()) {
            list.push_back(event);
        } else if (!on && it != list.end()) {
            list.erase(it);
        }
    }

    void StartVsyncTimer() {
        if (!m_vsync_timer) {
            m_vsync_timer = Core::Timing::CreateEvent(
                "nx2:vi2 vsync",
                [vsync_state = m_vsync, &kernel = system.Kernel()](
                    s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                    std::scoped_lock lk{vsync_state->mutex};
                    for (auto* vsync : vsync_state->events) {
                        vsync->Signal(kernel);
                    }
                    return std::nullopt;
                });
            // EDEN_NX2_VSYNC_HZ=<rate> (experiment): the game starts frames on this event, so a
            // frame that misses a 60 Hz tick idles until the next one.
            static const std::chrono::nanoseconds VblankInterval{[] {
                const char* text = std::getenv("EDEN_NX2_VSYNC_HZ");
                const long long hz = text ? (std::max)(std::strtoll(text, nullptr, 10), 1LL) : 60LL;
                return 1'000'000'000LL / hz;
            }()};
            system.CoreTiming().ScheduleLoopingEvent(VblankInterval, VblankInterval, m_vsync_timer);
        }
    }

    KernelHelpers::ServiceContext m_context;
    std::shared_ptr<Nx2NativeObjects> m_objects;
    std::vector<Kernel::KEvent*> m_events;
    std::array<Kernel::KEvent*, 8> m_native_events{}; ///< 31's slots, also listed in m_events
    // Shared with the vsync timer callback, which can outlive the session by one call.
    struct VsyncState {
        std::mutex mutex;
        std::vector<Kernel::KEvent*> events;
    };
    std::shared_ptr<VsyncState> m_vsync = std::make_shared<VsyncState>();
    std::shared_ptr<Core::Timing::EventType> m_vsync_timer;
    u64 m_presents{};
    /// 53's recorders, by present word 18: the tick their last present was shown at (0: not
    /// yet). With release fences the release thread writes it when it reaches the present's
    /// release value.
    struct Recorded {
        u64 ticks{};
        std::optional<u32> release; ///< The present's release value, when it got a fence
    };
    std::mutex m_recorded_mutex; ///< The release thread stamps too
    std::array<Recorded, 15> m_recorded{};
    u64 m_skip_window_total = 0;
    u64 m_skip_window_frames = 0;
    u64 m_shown_layout{}; // image and crop size last logged
    u64 m_logged_hdr_output{~u64{}}; // HDR status last logged
    u64 m_hdr_generation{}; // DisplayHdrMonitor generation NotifyHdrChange last saw
    u32 m_hdr_status_slots{};      // native event slots bound to the HDR status event (265)
    u32 m_hdr_paper_white_slots{}; // native event slots bound to the paper white event (267)
    Nx2HdrNotifications m_hdr_notifications;
};

// True the first time a Switch 2 video command is seen, so each one is logged once in full and new
// or unexpected commands stand out.
inline bool Nx2FirstVideoCommand(std::string_view service, u32 command) {
    static std::mutex mutex;
    static std::set<std::pair<std::string, u32>> seen;
    std::scoped_lock lk{mutex};
    return seen.emplace(std::string{service}, command).second;
}

// The Switch 2 video decoder (nn::codec::video::detail::ipc). gsv 902/906/1002 hand out a session
// whose TIPC 1 (CreateVideoDecoderService: handle at word 3, result at word 4) creates a decoder
// service, another session of this class. Layouts read from the SDK's nn::codec VP9 decoder:
// - 200(copy handle: work buffer transfer memory, u64 size, u32, u32, u32): initialize.
// - 101(A: codec name or H264 SPS/PPS; u32 width, u32 height, u32 rate, u32): configure.
// - 3(): the submission-ready event (copy handle at word 3, result at word 4).
// - 6 / 207 / 8: start / stop / flush; 115: finalize.
// - 311(u32 image id): register an output image (gsv 911 creates it); reply its NativeSyncHandle,
//   signalled once a frame has been decoded into the image. The client acquires output images in
//   registration/release order from a ring of its own (no IPC), so frames fill them in that order.
// - 314(u32 image id, u32, NativeSyncHandle): give an output image back; the image may be
//   rewritten once that handle (the client's reads) has passed. Reply the image's next handle.
// - 212(u32 image id): unregister it.
// - 109(A: one compressed frame, u64 pts in us, u8 end of stream): submit input; reply a u64.
// - 213(): the next finished frame (16 words): u32 image id, u32 width, u32 height, u32 width,
//   u32 height, u32 colour space, TimeSpan pts (ns), u8 end of stream.
// A NativeSyncHandle is {u32 SyncCounterId (~syncpoint), u32 mode, u64 value}; clients wait on it
// with nx2:syncpt 103/201. Each decoder service owns a syncpoint that counts its finished frames.
// FFmpeg decodes on a thread of the session's own (a 1440p VP9 frame takes milliseconds, and the
// service thread also serves presents and syncpoint waits) into the layout gsv 961 describes.
class INx2VideoSession final : public ServiceFramework<INx2VideoSession> {
public:
    explicit INx2VideoSession(Core::System& system_, std::shared_ptr<Nx2NativeObjects> objects_,
                              const char* name)
        : ServiceFramework{system_, name}, m_context{system_, name},
          m_objects{std::move(objects_)} {
        RegisterHandlersTipc({
            {1, &INx2VideoSession::CreateDecoderService, "CreateVideoDecoderService"},
            {3, &INx2VideoSession::GetEvent, "GetEvent"},
            {6, &INx2VideoSession::Start, "Start"},
            {8, &INx2VideoSession::Flush, "Flush"},
            {101, &INx2VideoSession::Configure, "Configure"},
            {109, &INx2VideoSession::SubmitInput, "SubmitInputBuffer"},
            {115, &INx2VideoSession::Finalize, "Finalize"},
            {200, &INx2VideoSession::Succeed, "Initialize"},
            {201, &INx2VideoSession::Succeed, "InitializeWithFlag"},
            {202, &INx2VideoSession::Succeed, "InitializeWithFlagAndValue"},
            {207, &INx2VideoSession::Flush, "Stop"},
            {210, &INx2VideoSession::Succeed, "Unknown210"},
            {212, &INx2VideoSession::UnregisterBuffer, "UnregisterBuffer"},
            {213, &INx2VideoSession::GetOutputInfo, "GetOutputInfo"},
            {311, &INx2VideoSession::RegisterBuffer, "RegisterBuffer"},
            {314, &INx2VideoSession::ReleaseBuffer, "ReleaseBuffer"},
            {400, &INx2VideoSession::SubmitInput, "SubmitInputBufferWithInfo"},
        });
    }

    ~INx2VideoSession() override {
        m_ready->SetRunning(system.Kernel(), false);
        if (m_worker.joinable()) {
            {
                std::scoped_lock lk{m_mutex};
                m_quit = true;
            }
            m_cv.notify_all();
            m_worker.join();
        }
        // The ready timer runs on the HostTiming thread: clear its event under its lock first.
        {
            std::scoped_lock lk{m_ready->mutex};
            m_ready->event = nullptr;
        }
        if (m_ready_timer) {
            system.CoreTiming().UnscheduleEvent(m_ready_timer);
        }
        if (m_event != nullptr) {
            m_context.CloseEvent(m_event);
        }
        if (m_syncpoint != NoSyncpoint) {
            NvdrvSyncpoints().FreeSyncpoint(m_syncpoint);
        }
    }

private:
    using Input = Nx2VideoInputQueue::Input;
    struct Decoded {
        std::optional<Tegra::Host1x::Nx2Picture> picture; // none: an empty end-of-stream frame
        u64 pts;
        bool end;
        u64 frame_interval{};
    };
    struct Output {
        u32 image;
        u32 width;
        u32 height;
        u64 pts;
        bool end;
        u64 frame_interval{};
    };
    struct Fence {
        u32 syncpoint;
        u32 value;
    };

    static constexpr u32 NoSyncpoint = ~0U;
    static constexpr size_t MaxDecodedAhead = 2; // decoded frames held while no image is free
    static constexpr u32 HostSyncpoints = 192;   // Tegra::Host1x::SyncpointManager
    static constexpr u32 MaxDroppedInARow = 30;  // see DropOvertakenFrames
    // A client holding more output images than this queues frames and shows each at its own
    // time: it keeps pace itself, so nothing is dropped.
    static constexpr size_t MaxHeldForPacing = 2;

    void Log(HLERequestContext& ctx, std::string_view what) {
        const auto* w = ctx.CommandBuffer();
        if (Nx2FirstVideoCommand(GetServiceName(), ctx.GetCommand())) {
            LOG_INFO(Service, "{} TIPC {} {} (first use): words {:08x}", GetServiceName(),
                     ctx.GetCommand(), what, fmt::join(std::span<const u32>{w, 12}, " "));
        } else {
            LOG_DEBUG(Service, "{} TIPC {} {}: [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x}",
                      GetServiceName(), ctx.GetCommand(), what, w[2], w[3], w[4], w[5]);
        }
    }

    Nvidia::NvCore::SyncpointManager& NvdrvSyncpoints() {
        return system.ServiceManager()
            .GetService<Nvidia::NVDRV>("nvdrv", true)
            ->GetModule()
            ->GetContainer()
            .GetSyncpointManager();
    }

    void CreateDecoderService(HLERequestContext& ctx) {
        Log(ctx, "create decoder service");
        ReturnRawSession(system, ctx,
                         std::make_shared<INx2VideoSession>(system, m_objects, "nx2:vdecsvc"));
    }

    void Succeed(HLERequestContext& ctx) {
        Log(ctx, "");
        TipcReplyWords(ctx, {});
    }

    void Start(HLERequestContext& ctx) {
        Log(ctx, "start");
        m_ready->SetRunning(system.Kernel(), true);
        m_ready->Signal(system.Kernel());
        TipcReplyWords(ctx, {});
    }

    void Configure(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        std::vector<u8> configuration;
        if (!ctx.BufferDescriptorA().empty()) {
            const auto data = ctx.ReadBufferA(0);
            configuration.assign(data.begin(), data.end());
        }
        // Later SDKs send the codec configuration in a pointer buffer.
        if (configuration.empty() && !ctx.BufferDescriptorX().empty()) {
            const auto data = ctx.ReadBufferX(0);
            configuration.assign(data.begin(), data.end());
        }
        Log(ctx, "configure");
        LOG_INFO(Service, "{} configure {} codec bytes {}x{} rate {}", GetServiceName(),
                 configuration.size(), w[5], w[6], w[7]);
        {
            std::scoped_lock lk{m_mutex};
            m_configuration = std::move(configuration);
            m_h264_detected = false;
            m_width = w[5];
            m_height = w[6];
            m_clock.Reset();
            m_stream_start.reset();
            m_last_decoded_pts = NoPts;
        }
        if (!m_worker.joinable()) {
            m_worker = std::thread{[this] { DecodeLoop(); }};
        }
        TipcReplyWords(ctx, {});
    }

    void GetEvent(HLERequestContext& ctx) {
        Log(ctx, "event");
        if (m_event == nullptr) {
            m_event = m_context.CreateEvent(fmt::format("{}:Ready", GetServiceName()));
            // The client attaches it auto-clearing, so one signal is consumed by the first wait:
            // while the input queue has room, re-signal every 4 ms; a spurious wake only makes it
            // check again.
            {
                std::scoped_lock lk{m_ready->mutex};
                m_ready->event = m_event;
            }
            m_ready_timer = Core::Timing::CreateEvent(
                "nx2:vdec ready",
                [ready = m_ready, &kernel = system.Kernel()](
                    s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                    ready->Signal(kernel);
                    return std::nullopt;
                });
            constexpr std::chrono::nanoseconds ReadyInterval{std::chrono::milliseconds{4}};
            system.CoreTiming().ScheduleLoopingEvent(ReadyInterval, ReadyInterval, m_ready_timer);
        }
        m_ready->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, m_event->GetReadableEvent());
    }

    // Queues an output image for the next decoded frame; returns the NativeSyncHandle words that
    // signal once that frame is in it.
    std::array<u32, 4> HandOut(u32 image, std::optional<Fence> release_fence) {
        if (m_syncpoint == NoSyncpoint) {
            m_syncpoint = NvdrvSyncpoints().AllocateSyncpoint(false);
            m_sync_base = system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(m_syncpoint);
            LOG_INFO(Service, "{} counts decoded frames on syncpoint {} from {}",
                     GetServiceName(), m_syncpoint, m_sync_base);
        }
        u32 value;
        {
            std::scoped_lock lk{m_mutex};
            m_free.push_back(image);
            m_registered.insert(image);
            if (release_fence) {
                m_release_fences[image] = *release_fence;
            }
            // This fence means a new frame is ready, including after EOF. An already-reached
            // value makes the client fetch another frame from an empty output queue.
            // After the end of a stream nothing fills an image again, so a released image becomes
            // another end-of-stream frame at once: its fence is a new value with an output queued.
            // Mario Kart World releases its images after a movie ends and waits for the returned
            // fences; a fence for a frame that never comes hit svcBreak (2111-3604).
            if (release_fence && m_stream_ended && m_inputs.Empty() && m_decoded.empty()) {
                value = DrainFreeAsEndOfStream();
                m_sync_base = value;
                m_handed = 0;
            } else {
                value = m_sync_base + ++m_handed;
            }
        }
        m_cv.notify_one();
        return {~m_syncpoint, 0, value, 0};
    }

    void RegisterBuffer(HLERequestContext& ctx) {
        Log(ctx, "register output");
        const auto handle = HandOut(ctx.CommandBuffer()[2], std::nullopt);
        TipcReplyWords(ctx, {handle[0], handle[1], handle[2], handle[3]});
    }

    void ReleaseBuffer(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        Log(ctx, "release output");
        {
            std::scoped_lock lk{m_mutex};
            // The image given back may be that frame's own: Xenoblade Chronicles 3's movie player
            // (nn::movie) has one image and holds each frame until its audio clock reaches it,
            // which started ~0.4 s after the first acquire (a 2 fps movie while not followed).
            if (const auto own_image = Nx2MovieClock::HeldRelease(
                    m_acquired_image, w[2], m_registered, m_free, m_outputs)) {
                m_clock.Released(HostTimeUs(),
                                 Core::g_nx2_present_count.load(std::memory_order_relaxed),
                                 *own_image);
            }
        }
        const auto handle = HandOut(w[2], Fence{~w[4], w[6]});
        TipcReplyWords(ctx, {handle[0], handle[1], handle[2], handle[3]});
    }

    void UnregisterBuffer(HLERequestContext& ctx) {
        Log(ctx, "unregister output");
        const u32 image = ctx.CommandBuffer()[2];
        {
            std::scoped_lock lk{m_mutex};
            std::erase(m_free, image);
            m_registered.erase(image);
            m_release_fences.erase(image);
        }
        TipcReplyWords(ctx, {});
    }

    void SubmitInput(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        // Words 2-4 are the A descriptor of the compressed frame (400: 5-7 that of its information
        // block), the data words follow.
        const size_t words = 2 + 3 * ctx.BufferDescriptorA().size();
        const u64 pts = u64{w[words]} | (u64{w[words + 1]} << 32);
        const bool end = (w[words + 2] & 0xFF) != 0;
        Log(ctx, "submit");
        Input input{{}, pts, end};
        if (!ctx.BufferDescriptorA().empty()) {
            const auto data = ctx.ReadBufferA(0);
            input.data.assign(data.begin(), data.end());
        }
        {
            std::scoped_lock lk{m_mutex};
            // The SDK answers busy when the decoder cannot take a packet, and the client retries
            // after the submission-ready event. Taking every packet let a player queue a whole
            // movie: Ocarina of Time's title movie went in at ~330 packets a second (2,600
            // queued), and until the last was in, its pictures came at 20-28 fps, so the video
            // started ~11 s behind its audio. End of stream is never refused.
            if (!m_inputs.Submit(std::move(input))) {
                m_ready->room.store(false, std::memory_order_relaxed);
                // nn::codec's module (111) is HwOpus in ErrorModule
                constexpr Result ResultDecoderBusy{ErrorModule::HwOpus, 3603};
                IPC::ResponseBuilder rb{ctx, 2};
                rb.PushRaw<u32>(ResultDecoderBusy.raw);
                return;
            }
            m_stream_ended = false;
            m_end_queued |= end;
            m_ready->room.store(!m_end_queued && m_inputs.HasRoom(), std::memory_order_relaxed);
        }
        m_cv.notify_one();
        const u64 id = ++m_submitted;
        TipcReplyWords(ctx, {static_cast<u32>(id), static_cast<u32>(id >> 32)});
    }

    // Flush (8) and Stop (207): drop queued input and frames not yet in an image. Images already
    // handed out keep their place, so the sync values stay in step with the client's ring.
    void Flush(HLERequestContext& ctx) {
        Log(ctx, ctx.GetCommand() == 8 ? "flush" : "stop");
        if (ctx.GetCommand() == 207) {
            m_ready->SetRunning(system.Kernel(), false);
        }
        {
            std::scoped_lock lk{m_mutex};
            LogDrift(ctx.GetCommand() == 8 ? "flush" : "stop");
            m_inputs.Clear();
            m_flush = true;
            m_stream_ended = false;
            m_end_queued = false;
            m_clock.Reset();
            m_stream_start.reset();
            m_last_decoded_pts = NoPts;
            m_ready->room.store(true, std::memory_order_relaxed);
            // Only Stop: a client may flush (8) after its movies end and treat every completed
            // fence as a frame to acquire.
            if (ctx.GetCommand() == 207) {
                CompleteHandedFences();
            }
        }
        m_cv.notify_one();
        TipcReplyWords(ctx, {});
    }

    void Finalize(HLERequestContext& ctx) {
        Log(ctx, "finalize");
        m_ready->SetRunning(system.Kernel(), false);
        {
            std::scoped_lock lk{m_mutex};
            LogDrift("finalize");
            CompleteHandedFences();
            m_clock.Reset();
            m_stream_start.reset();
            m_last_decoded_pts = NoPts;
        }
        TipcReplyWords(ctx, {});
    }

    // The A/V drift of the stream so far (m_mutex held): frames written and dropped, and how far
    // the pictures lagged their timestamps, last and at most. One line per stream part.
    void LogDrift(const char* at) {
        if (m_frames_out == m_drift_logged_frames) {
            return;
        }
        LOG_INFO(Service,
                 "{} drift at {}: {} frames out, {} late dropped, {} ms behind (max {} ms), {} "
                 "packets queued",
                 GetServiceName(), at, m_frames_out, m_frames_dropped, m_behind_ms,
                 m_max_behind_ms, m_inputs.Size());
        m_drift_logged_frames = m_frames_out;
        m_max_behind_ms = 0;
    }

    s64 HostTimeUs() const {
        return system.CoreTiming().GetGlobalTimeUs().count();
    }

    // When emulation last resumed from a pause: the movie's audio stopped meanwhile.
    s64 PauseEndUs() const {
        return system.CoreTiming().GetPauseEndTime().count() / 1000;
    }

    // Games such as Ocarina of Time show one decoded frame per frame they draw and never skip
    // one, while the movie's audio plays in real time: below the movie's frame rate the picture
    // falls further behind the sound. Drop decoded frames a later frame has already overtaken
    // (m_mutex held). Returns true when the only frame left is late and more input is queued:
    // decode on before filling an image.
    bool DropOvertakenFrames() {
        if (m_decoded.empty()) {
            return false;
        }
        const auto due = m_clock.Due(HostTimeUs(), PauseEndUs());
        // A frame before the last one the client took: the movie looped or jumped back. The
        // clock restarts when the client takes it; until then every frame would look late.
        if (!due || m_decoded.front().pts < m_clock.LastAcquiredPts() ||
            ClientHeldImages() > MaxHeldForPacing) {
            m_dropped_in_a_row = 0;
            return false;
        }
        while (m_decoded.size() >= 2 && m_dropped_in_a_row < MaxDroppedInARow) {
            const Decoded& front = m_decoded[0];
            const Decoded& next = m_decoded[1];
            if (front.end || !front.picture || next.pts <= front.pts || next.pts > *due) {
                break;
            }
            m_decoded.pop_front();
            ++m_frames_dropped;
            ++m_dropped_in_a_row;
        }
        const Decoded& front = m_decoded.front();
        return m_decoded.size() == 1 && !m_inputs.Empty() && !front.end &&
               m_dropped_in_a_row < MaxDroppedInARow && front.pts + m_frame_interval < *due;
    }

    // Output images the client has acquired and not given back yet (m_mutex held).
    size_t ClientHeldImages() const {
        const size_t ours = m_free.size() + m_outputs.size();
        return m_registered.size() > ours ? m_registered.size() - ours : 0;
    }

    // Advances the decoder's syncpoint to the last value handed out (m_mutex held).
    void CompleteHandedFences() {
        if (m_syncpoint == NoSyncpoint) {
            return;
        }
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const u32 target = m_sync_base + m_handed;
        u32 current = static_cast<u32>(syncpoints.GetGuestSyncpointValue(m_syncpoint));
        while (static_cast<s32>(target - current) > 0) {
            syncpoints.IncrementGuest(m_syncpoint);
            ++current;
        }
    }

    void GetOutputInfo(HLERequestContext& ctx) {
        Log(ctx, "output info");
        std::optional<Output> output;
        {
            std::scoped_lock lk{m_mutex};
            if (!m_outputs.empty()) {
                output = m_outputs.front();
                m_outputs.pop_front();
                m_clock.Acquired(HostTimeUs(), output->pts, PauseEndUs(),
                                 Core::g_nx2_present_count.load(std::memory_order_relaxed),
                                 static_cast<s64>(output->frame_interval));
                m_acquired_image = output->image;
                if (output->end) {
                    LOG_INFO(Service, "{} EOF delivered image={} frames={} handed={} queued outputs={}",
                             GetServiceName(), output->image, m_frames_out, m_handed, m_outputs.size());
                }
            } else {
                LOG_ERROR(Service, "{} empty output: frames={} handed={}",
                          GetServiceName(), m_frames_out, m_handed);
            }
        }
        if (!output) {
            // Nothing finished: the code the client's own Acquire uses for an empty ring.
            IPC::ResponseBuilder rb{ctx, 2};
            rb.PushRaw<u32>(0x1c286f);
            return;
        }
        const u64 pts_ns = output->pts * 1000;
        TipcReplyWords(ctx, {output->image, output->width, output->height, output->width,
                             output->height, 0, static_cast<u32>(pts_ns),
                             static_cast<u32>(pts_ns >> 32), output->end ? 1U : 0U, 0, 0, 0, 0,
                             0, 0, 0});
    }

    // Keep decode-ahead bookkeeping out of the profiled decode loop. The preceding
    // frame may still be queued, written, or already held by the client (m_mutex held).
    YUZU_NO_INLINE void RecordInterval(u64 interval) noexcept {
        m_frame_interval = interval;
        if (!m_decoded.empty() && m_decoded.back().pts == m_last_decoded_pts) {
            m_decoded.back().frame_interval = interval;
        } else if (!m_outputs.empty() && m_outputs.back().pts == m_last_decoded_pts) {
            m_outputs.back().frame_interval = interval;
        } else {
            m_clock.SetFrameInterval(m_last_decoded_pts, static_cast<s64>(interval));
        }
    }

    // The decode thread: turns queued input into decoded frames and decoded frames into output
    // images, in order.
    void DecodeLoop() {
        Common::SetCurrentThreadName("nx2:vdec");
        std::unique_ptr<Tegra::Host1x::Nx2VideoDecoder> decoder;
        std::vector<Tegra::Host1x::Nx2Picture> pictures;
        std::vector<u8> bytes;
        std::vector<u8> tiled_bytes;
        std::unique_lock lk{m_mutex};
        while (true) {
            m_cv.wait(lk, [&] {
                return m_quit || m_flush || (!m_decoded.empty() && !m_free.empty()) ||
                       (!m_inputs.Empty() && m_decoded.size() < MaxDecodedAhead);
            });
            if (m_quit) {
                return;
            }
            if (m_flush) {
                m_flush = false;
                m_decoded.clear();
                m_last_decoded_pts = NoPts;
                m_dropped_in_a_row = 0;
                if (decoder) {
                    lk.unlock();
                    decoder->Reset();
                    lk.lock();
                }
                continue;
            }
            if (!m_decoded.empty() && !m_free.empty() && !DropOvertakenFrames()) {
                m_dropped_in_a_row = 0;
                Decoded frame = std::move(m_decoded.front());
                m_decoded.pop_front();
                const u32 image = m_free.front();
                m_free.pop_front();
                std::optional<Fence> fence;
                if (const auto it = m_release_fences.find(image); it != m_release_fences.end()) {
                    fence = it->second;
                    m_release_fences.erase(it);
                }
                lk.unlock();
                if (fence) {
                    WaitForRelease(*fence);
                }
                const auto [width, height] =
                    WriteImage(decoder.get(), image, frame, bytes, tiled_bytes);
                lk.lock();
                // Even an image written during a flush counts: the client waits for its value.
                m_outputs.push_back(
                    {image, width, height, frame.pts, frame.end, frame.frame_interval});
                m_stream_ended = frame.end;
                if (frame.end) {
                    m_end_queued = false;
                    m_ready->room.store(false, std::memory_order_relaxed);
                }
                // Not past the last value handed out: Stop or Finalize completed this frame's
                // fence while it was written (CompleteHandedFences).
                auto& syncpoints = system.Host1x().GetSyncpointManager();
                if (static_cast<s32>(m_sync_base + m_handed -
                                     static_cast<u32>(
                                         syncpoints.GetGuestSyncpointValue(m_syncpoint))) > 0) {
                    syncpoints.IncrementGuest(m_syncpoint);
                }
                m_last_output = m_outputs.back();
                if (frame.end && m_inputs.Empty() && m_decoded.empty()) {
                    DrainFreeAsEndOfStream();
                }
                ++m_frames_out;
                const s64 written_us = HostTimeUs();
                if (!m_stream_start) {
                    m_stream_start = {written_us, frame.pts};
                }
                // How far the frames written lag their timestamps since the stream's first.
                const s64 behind_us =
                    (written_us - m_stream_start->first) -
                    (static_cast<s64>(frame.pts) - static_cast<s64>(m_stream_start->second));
                m_behind_ms = behind_us / 1000;
                m_max_behind_ms = (std::max)(m_max_behind_ms, m_behind_ms);
                if (m_frames_out == 1 || (m_frames_out % 600) == 0 || frame.end) {
                    LOG_INFO(Service,
                             "{} frame {} ({}x{}, pts {} us{}) in image {}, {} late dropped, "
                             "{} ms behind, client holds {} of {} images",
                             GetServiceName(), m_frames_out, width, height, frame.pts,
                             frame.end ? ", end of stream" : "", image, m_frames_dropped,
                             m_behind_ms, ClientHeldImages(), m_registered.size());
                }
                if (frame.end) {
                    m_stream_start.reset();
                }
                continue;
            }
            Input input = m_inputs.Pop();
            m_stream_ended = false;
            if (!m_end_queued) {
                m_ready->room.store(m_inputs.HasRoom(), std::memory_order_relaxed);
            }
            // A configure without a codec the decoder knows, and an H.264 stream: decode it as
            // H.264 (its parameter sets come in the stream).
            if (!m_h264_detected && !Tegra::Host1x::ParseNx2VideoConfiguration(m_configuration) &&
                Tegra::Host1x::IsH264Stream(input.data)) {
                static constexpr std::string_view Avc{"video/avc"};
                m_configuration.assign(Avc.begin(), Avc.end());
                m_h264_detected = true;
                LOG_INFO(Service, "{} no codec in the configuration, H.264 stream detected",
                         GetServiceName());
            }
            const auto configuration = m_configuration;
            lk.unlock();
            if (!decoder || !std::ranges::equal(decoder->Configuration(), configuration)) {
                decoder = std::make_unique<Tegra::Host1x::Nx2VideoDecoder>(configuration);
            }
            pictures.clear();
            decoder->Decode(input.data, input.pts, pictures);
            if (input.end) {
                decoder->Drain(pictures);
            }
            lk.lock();
            if (m_flush) {
                continue;
            }
            for (auto& picture : pictures) {
                const u64 pts = picture.pts;
                if (pts > m_last_decoded_pts && pts - m_last_decoded_pts <= 100'000) {
                    RecordInterval(pts - m_last_decoded_pts);
                }
                m_last_decoded_pts = pts;
                m_decoded.push_back({std::move(picture), pts, false, 0});
            }
            if (input.end) {
                // The client stops at the frame marked end of stream; give it one even when the
                // last input held no picture.
                if (m_decoded.empty()) {
                    m_decoded.push_back({std::nullopt, input.pts, true});
                } else {
                    m_decoded.back().end = true;
                }
            }
        }
    }

    // Turns every free image into another end-of-stream frame (m_mutex held): one output and one
    // syncpoint step each, so every fence still means a frame. Returns the reached value.
    u32 DrainFreeAsEndOfStream() {
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        while (!m_free.empty()) {
            const u32 image = m_free.front();
            m_free.pop_front();
            m_release_fences.erase(image);
            m_outputs.push_back(
                {image, m_last_output.width, m_last_output.height, m_last_output.pts, true});
            syncpoints.IncrementGuest(m_syncpoint);
        }
        return static_cast<u32>(syncpoints.GetGuestSyncpointValue(m_syncpoint));
    }

    // Waits (bounded) until the client's reads of an image it gave back have passed.
    void WaitForRelease(const Fence& fence) {
        if (fence.syncpoint >= HostSyncpoints) {
            return;
        }
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{100};
        while (!syncpoints.IsReadyGuest(fence.syncpoint, fence.value) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
    }

    // Writes a decoded frame into an output image; returns the size the frame reports.
    std::pair<u32, u32> WriteImage(Tegra::Host1x::Nx2VideoDecoder* decoder, u32 image_id,
                                   const Decoded& frame, std::vector<u8>& bytes,
                                   std::vector<u8>& tiled_bytes) {
        const auto image_mutex = m_objects->DecoderMutex(image_id);
        std::unique_lock<std::mutex> image_lock;
        if (image_mutex) {
            image_lock = std::unique_lock{*image_mutex};
        }
        u64 address{};
        Nx2DecoderImageLayout layout{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(image_id);
            // Destroyed (or destroyed and its id made again) since the frame was queued.
            if (image == m_objects->images.end() || image->second.decoder_mutex != image_mutex) {
                return {m_width, m_height};
            }
            layout = Nx2CalculateDecoderImageLayout(image->second.preference.data());
            const auto memory = m_objects->memories.find(image->second.memory);
            if (memory != m_objects->memories.end() && memory->second.address != 0) {
                address = memory->second.address + image->second.offset;
            }
        }
        if (!frame.picture || decoder == nullptr || address == 0 ||
            system.ApplicationProcess() == nullptr) {
            return {std::min(m_width, layout.width), std::min(m_height, layout.height)};
        }
        // A frame larger than the image is scaled down to it.
        const u32 width = std::min(frame.picture->width, layout.width);
        const u32 height = std::min(frame.picture->height, layout.height);
        bytes.resize(layout.size);
        decoder->Render(*frame.picture, layout.format, width, height, layout.pitch,
                        layout.chroma_offset, bytes);
        DumpFrame(bytes, layout, width, height);
        auto& memory = system.ApplicationMemory();
        // The game samples the image on the GPU: drop the texture cache's copy of the old frame.
        const auto invalidate = [&] {
            if (const auto device =
                    Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address)) {
                system.GPU().InvalidateRegion(*device, layout.size);
            }
        };
        if (layout.block_linear) {
            tiled_bytes.assign(layout.size, 0);
            Tegra::Texture::SwizzleSubrect(tiled_bytes, bytes, 4, layout.width, layout.height, 1,
                                           0, 0, width, height, layout.gob_height_log2, 0,
                                           static_cast<u32>(layout.pitch), true);
            if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
                // Native order: mark the backing (through the device mapping the GPU samples,
                // as the invalidation below), fenced, before the bytes (Coh::Ingress C4).
                if (const auto device =
                        Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address)) {
                    VideoCommon::Coh::Ingress::MarkDevice(*device, tiled_bytes.size());
                } else {
                    // No device mapping yet: mark the backing pages through the process view.
                    for (u64 at = address & ~u64{0xfff}; at < address + tiled_bytes.size();
                         at += 0x1000) {
                        if (const u8* host = memory.GetPointer(at)) {
                            VideoCommon::Coh::Ingress::MarkHost(host, 1);
                        }
                    }
                    VideoCommon::Coh::Ingress::Fence();
                }
            }
            memory.WriteBlock(address, tiled_bytes.data(), tiled_bytes.size());
            invalidate();
            return {width, height};
        }
        memory.WriteBlock(address, bytes.data(), layout.pitch * height);
        if (layout.format == Tegra::Host1x::Nx2PictureFormat::Nv12) {
            memory.WriteBlock(address + layout.chroma_offset, bytes.data() + layout.chroma_offset,
                              layout.pitch * ((height + 1) / 2));
        }
        invalidate();
        return {width, height};
    }

    // EDEN_NX2_VDEC_DUMP=<dir>: sample every 120th decoded frame at quarter size, saving
    // NV12 luma or the first RGB channel as PGM, and RGB output as PPM before storage conversion.
    void DumpFrame(const std::vector<u8>& bytes, const Nx2DecoderImageLayout& layout, u32 width,
                   u32 height) {
        static const char* const directory = std::getenv("EDEN_NX2_VDEC_DUMP");
        if (directory == nullptr || (m_frames_out % 120) != 0) {
            return;
        }
        const u32 bpp = layout.format == Tegra::Host1x::Nx2PictureFormat::Nv12 ? 1 : 4;
        const u32 w = width / 4;
        const u32 h = height / 4;
        const std::string path = fmt::format("{}/nx2-vdec-{:05}.pgm", directory, m_frames_out + 1);
        if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fprintf(file, "P5 %u %u 255\n", w, h);
            for (u32 y = 0; y < h; ++y) {
                for (u32 x = 0; x < w; ++x) {
                    std::fputc(bytes[y * 4 * layout.pitch + x * 4 * bpp], file);
                }
            }
            std::fclose(file);
        }
        if (layout.format != Tegra::Host1x::Nx2PictureFormat::Nv12) {
            const std::string color_path =
                fmt::format("{}/nx2-vdec-{:05}.ppm", directory, m_frames_out + 1);
            if (std::FILE* file = std::fopen(color_path.c_str(), "wb")) {
                std::fprintf(file, "P6 %u %u 255\n", w, h);
                const bool bgra = layout.format == Tegra::Host1x::Nx2PictureFormat::Bgra8;
                for (u32 y = 0; y < h; ++y) {
                    for (u32 x = 0; x < w; ++x) {
                        const u8* pixel = bytes.data() + y * 4 * layout.pitch + x * 16;
                        std::fputc(pixel[bgra ? 2 : 0], file);
                        std::fputc(pixel[1], file);
                        std::fputc(pixel[bgra ? 0 : 2], file);
                    }
                }
                std::fclose(file);
            }
        }
    }

    KernelHelpers::ServiceContext m_context;
    std::shared_ptr<Nx2NativeObjects> m_objects;
    Kernel::KEvent* m_event{};
    std::shared_ptr<Nx2VideoReadyState> m_ready = std::make_shared<Nx2VideoReadyState>();
    std::shared_ptr<Core::Timing::EventType> m_ready_timer;
    u64 m_submitted{};
    u32 m_syncpoint{NoSyncpoint}; ///< Counts finished frames (allocated at the first register)
    u32 m_sync_base{};            ///< Its value before the first frame

    // Shared with the decode thread.
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<u8> m_configuration;
    u32 m_width{};
    u32 m_height{};
    u32 m_handed{}; ///< Output images handed out (registered or released) so far
    u64 m_frames_out{};
    u64 m_frames_dropped{};
    s64 m_behind_ms{};     ///< The last frame written, against its timestamp
    s64 m_max_behind_ms{}; ///< Since the last LogDrift
    u64 m_drift_logged_frames{};
    Nx2MovieClock m_clock;
    u64 m_frame_interval{16667}; ///< us, from consecutive decoded frames
    // Zero is a valid first PTS. No following PTS can advance past this sentinel.
    static constexpr u64 NoPts = std::numeric_limits<u64>::max();
    u64 m_last_decoded_pts{NoPts};
    u32 m_dropped_in_a_row{};
    std::optional<std::pair<s64, u64>> m_stream_start; ///< Host time (us) and pts of its first frame
    Nx2VideoInputQueue m_inputs;
    std::deque<Decoded> m_decoded;     ///< Waiting for a free output image
    std::deque<u32> m_free;            ///< Output images, in the order the client acquires them
    std::map<u32, Fence> m_release_fences;
    std::deque<Output> m_outputs;      ///< Finished, for 213
    std::optional<u32> m_acquired_image; ///< The output image the client acquired last
    std::set<u32> m_registered;        ///< Output images the client has registered
    Output m_last_output{};
    bool m_stream_ended{};             ///< End-of-stream frame handed out, nothing submitted since
    bool m_end_queued{};               ///< An end-of-stream packet is queued or being decoded
    bool m_h264_detected{};            ///< The configuration was replaced after an H.264 stream came
    bool m_flush{};
    bool m_quit{};
    std::thread m_worker;
};

// Placeholder for the Switch 2 graphics-system server that nn::gsv::BootWithRemoteMemory talks
// to over TIPC. Nothing behind it is emulated: commands succeed and are logged, so boot can show
// what comes next. Commands 202 and 1402 hand out the syncpt and nvsrv sessions the SDK uses.
class INx2GraphicsSystemSession final : public ServiceFramework<INx2GraphicsSystemSession> {
public:
    explicit INx2GraphicsSystemSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:gsv"}, m_context{system_, "nx2:gsv"} {
        RegisterHandlersTipc({
            {4, &INx2GraphicsSystemSession::Stub, "Boot (Switch 2, guessed)"},
            {5, &INx2GraphicsSystemSession::Stub, "Unknown5"},
            {101, &INx2GraphicsSystemSession::Stub, "Unknown101"},
            {202, &INx2GraphicsSystemSession::OpenSyncptSession, "OpenSyncptSession (guessed)"},
            {204, &INx2GraphicsSystemSession::AttachSyncptMemory, "AttachSyncptMemory (guessed)"},
            {305, &INx2GraphicsSystemSession::OpenViSession, "OpenViSession (guessed)"},
            {497, &INx2GraphicsSystemSession::OpenGpuSession, "OpenGpuSession (guessed)"},
            {1121, &INx2GraphicsSystemSession::OpenGpuTimeSession, "OpenGpuTimeSession"},
            {111, &INx2GraphicsSystemSession::CreateNativeMemory, "CreateNativeMemory"},
            {112, &INx2GraphicsSystemSession::DestroyNativeMemory, "DestroyNativeMemory"},
            {114, &INx2GraphicsSystemSession::BindNativeMemory, "BindNativeMemory"},
            {115, &INx2GraphicsSystemSession::ConfigureNativeMemory, "ConfigureNativeMemory"},
            {314, &INx2GraphicsSystemSession::ConfigureWindowImagePool, "DestroyNativeWindowAliasImagePool"},
            {315, &INx2GraphicsSystemSession::ConfigureWindowImagePool, "CreateNativeWindowAliasImagePool"},
            {423, &INx2GraphicsSystemSession::BindNativeGpuMemory, "BindNativeGpuMemory"},
            {429, &INx2GraphicsSystemSession::CreateNativeImage, "CreateNativeImage"},
            {430, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyNativeImage"},
            {426, &INx2GraphicsSystemSession::QueryNativeImage, "MapNativeImage"},
            {427, &INx2GraphicsSystemSession::UnmapNativeImage, "UnmapNativeImage"},
            {428, &INx2GraphicsSystemSession::QueryNativeImage, "QueryNativeImage"},
            {435, &INx2GraphicsSystemSession::CalculateNativeImageSize, "CalculateNativeImageSize"},
            {1402, &INx2GraphicsSystemSession::OpenNvsrvSession, "OpenNvsrvSession (guessed)"},
            {1510, &INx2GraphicsSystemSession::CalculateRequirements, "CalculateRequirements"},
            {991, &INx2GraphicsSystemSession::CalculateDecoderImagePoolBuffer,
             "CalculateDecoderImagePoolBuffer"},
            {901, &INx2GraphicsSystemSession::Stub, "VideoInitialize (guessed)"},
            {902, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSession (guessed)"},
            // Sent after a movie's decoder session finalizes: the close of the 901 initialize.
            {903, &INx2GraphicsSystemSession::Stub, "VideoFinalize (guessed)"},
            {905, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSessionWithFlag"},
            {906, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSessionWithVersion"},
            {1001, &INx2GraphicsSystemSession::Stub, "VideoInitialize2 (guessed)"},
            {1002, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSession2 (guessed)"},
            {601, &INx2GraphicsSystemSession::Stub, "CameraInitialize (guessed)"},
            {602, &INx2GraphicsSystemSession::OpenCameraSession, "OpenCameraContext (guessed)"},
            {1201, &INx2GraphicsSystemSession::Stub, "ChatInitialize (guessed)"},
            {1202, &INx2GraphicsSystemSession::OpenChatSession, "OpenChatSession (guessed)"},
            // Same request as 429: nn::chat::gsv::CreateImagePool (GameChat camera images).
            {1211, &INx2GraphicsSystemSession::CreateNativeImage, "CreateChatImagePool (guessed)"},
            {1291, &INx2GraphicsSystemSession::CalculateChatImagePoolSize,
             "CalculateChatImagePoolSize (guessed)"},
            {911, &INx2GraphicsSystemSession::CreateDecoderImage, "CreateDecoderImage"},
            {912, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyDecoderImage"},
            {961, &INx2GraphicsSystemSession::GetCpuImageDescriptor, "GetCpuUserImageDescriptor"},
            // The commands every title sends while it sets up graphics. 115 stays
            // ConfigureNativeMemory above (upstream answers it as a feature query).
            {11, &INx2GraphicsSystemSession::RegisterClientHandle, "RegisterClientHandle"},
            {126, &INx2GraphicsSystemSession::GetSessionFlag, "GetSessionFlag"},
            {201, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission201"},
            {301, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission301"},
            {401, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission401"},
            {402, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission402"},
            {403, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission403"},
            {434, &INx2GraphicsSystemSession::AttachGpuAddressSpace, "AttachGpuAddressSpace"},
            {494, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission494"},
            {801, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission801"},
            {1101, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1101"},
            {1102, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1102"},
            {1111, &INx2GraphicsSystemSession::SetFeatureVersion, "SetFeatureVersion"},
            {1501, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1501"},
            {1502, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1502"},
            {1503, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1503"},
            {1601, &INx2GraphicsSystemSession::CheckPermission, "CheckPermission1601"},
            // The other feature groups share the server template of the chat group (1211, 1291):
            // x11/x21/x15 create an image pool, x12 destroys one, x61 describes an image for the
            // CPU, x91 sizes a pool.
            {311, &INx2GraphicsSystemSession::CreateNativeImage, "CreateFeatureImagePool311"},
            {312, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyFeatureImagePool312"},
            {321, &INx2GraphicsSystemSession::CreateNativeImage, "CreateFeatureImagePool321"},
            {361, &INx2GraphicsSystemSession::GetCpuImageDescriptor, "GetFeatureCpuImageDescriptor361"},
            {391, &INx2GraphicsSystemSession::CalculateChatImagePoolSize, "CalculateFeatureImagePoolSize391"},
            {612, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyFeatureImagePool612"},
            {615, &INx2GraphicsSystemSession::CreateNativeImage, "CreateFeatureImagePool615"},
            {691, &INx2GraphicsSystemSession::CalculateChatImagePoolSize, "CalculateFeatureImagePoolSize691"},
            {811, &INx2GraphicsSystemSession::CreateNativeImage, "CreateFeatureImagePool811"},
            {812, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyFeatureImagePool812"},
            {861, &INx2GraphicsSystemSession::GetCpuImageDescriptor, "GetFeatureCpuImageDescriptor861"},
            {891, &INx2GraphicsSystemSession::CalculateChatImagePoolSize, "CalculateFeatureImagePoolSize891"},
            {1212, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyFeatureImagePool1212"},
            {1611, &INx2GraphicsSystemSession::CreateNativeImage, "CreateFeatureImagePool1611"},
            {1612, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyFeatureImagePool1612"},
            {1691, &INx2GraphicsSystemSession::CalculateChatImagePoolSize, "CalculateFeatureImagePoolSize1691"},
        });
    }

    ~INx2GraphicsSystemSession() override {
        // Waits for a running poll; then nothing writes the pages before they are let go.
        if (m_syncpt_poll) {
            system.CoreTiming().UnscheduleEvent(m_syncpt_poll);
        }
        std::array<Kernel::KTransferMemory*, 2> released{};
        {
            std::scoped_lock lock{m_syncpt_mutex};
            released = ReleaseSyncptMemory();
        }
        CloseSyncptMemory(released);
        for (auto* event : m_syncpt_events) {
            if (event != nullptr) {
                m_context.CloseEvent(event);
            }
        }
    }

private:
    // Feature permission checks (201, 301, 401-403, 494, 801, 1101, 1102, 1501-1503, 1601): each
    // tests one bit of the permissions the session was opened with and fails when it is clear.
    // Games only ask for features they are granted.
    void CheckPermission(HLERequestContext& ctx) {
        LOG_DEBUG(Service, "nx2:gsv TIPC {} permission check", ctx.GetCommand());
        TipcReplyWords(ctx, {});
    }

    // 126: one bit of the session's state (meaning unknown); clear.
    void GetSessionFlag(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {0});
    }

    // 434(u32 id from nx2:gpu 33): the session takes a reference on that GPU address space.
    void AttachGpuAddressSpace(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_INFO(Service, "nx2:gsv TIPC 434 address space {:#x}", id);
        m_address_spaces.insert(id);
        TipcReplyWords(ctx, {});
    }

    // 11(copy handle): handed over once per session and kept; a second call fails.
    void RegisterClientHandle(HLERequestContext& ctx) {
        if (m_client_handle_registered) {
            LOG_WARNING(Service, "nx2:gsv TIPC 11 called twice");
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(ResultUnknown);
            return;
        }
        m_client_handle_registered = true;
        TipcReplyWords(ctx, {});
    }

    // 1111(u32): a version or mode number the server checks and records.
    void SetFeatureVersion(HLERequestContext& ctx) {
        LOG_INFO(Service, "nx2:gsv TIPC 1111 value {:#x}", ctx.CommandBuffer()[2]);
        TipcReplyWords(ctx, {});
    }

    std::set<u32> m_address_spaces;          ///< Ids attached with 434
    bool m_client_handle_registered = false; ///< Set by 11

    // Index of the first raw data word of a TIPC request: header (2 words), then an optional
    // special header with pid and copy/move handle words.
    static size_t TipcDataOffset(const u32* cmd_buf) {
        if ((cmd_buf[1] & 0x80000000) == 0) {
            return 2;
        }
        const u32 desc = cmd_buf[2];
        return 3 + ((desc & 1) ? 2 : 0) + ((desc >> 1) & 0xF) + ((desc >> 5) & 0xF);
    }

    void Stub(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC {} [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x}",
                    ctx.GetCommand(), cmd_buf[2], cmd_buf[3], cmd_buf[4], cmd_buf[5]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // nn::codec::video::detail::ipc::Initialize sends 901, 902, 1001, 1002. 902 and 1002 return
    // a session handle at word 3 and the result at word 4; left to the auto stub, the handle was 0
    // and InitializeVp9Decoder failed with 2001-0114 (title 1 aborts when a movie starts).
    // Newer SDKs (nn::codec::video::detail::InitializeServerContext) send 906(u8, u64 decoder
    // library version) instead of 902; title 4 sends version 0x3'00030000 and aborted with
    // InvalidHandle at its first movie while 906 was auto-stubbed.
    void OpenVideoSession(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const bool second = ctx.GetCommand() == 1002;
        LOG_INFO(Service, "nx2:gsv TIPC {} [2]={:#x} [3]={:#x} [4]={:#x}, returning a video decoder session",
                 ctx.GetCommand(), w[2], w[3], w[4]);
        ReturnRawSession(system, ctx,
                         std::make_shared<INx2VideoSession>(system, m_objects,
                                                            second ? "nx2:vdec2" : "nx2:vdec"));
    }

    // nn::camera::sdk::CreateCameraContext sends 601() then 602(u64 1), which returns the camera
    // context session (handle at word 3, result at word 4). Auto-stubbed, 602 had no handle, the
    // SDK sent 603 (destroy) and title 1 (1.8.0) aborted with 2034-0000. Its commands are
    // answered by INx2CameraSession.
    void OpenCameraSession(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 602, returning a nx2:camera session");
        ReturnRawSession(system, ctx, std::make_shared<INx2CameraSession>(system));
    }

    // nn::chat::gsv::Initialize sends 1201 then 1202, the same pair as 901/902 and 1001/1002.
    // Left to the auto stub it aborted with 2162-0001 (GameChat), so 1202 gets a session too.
    void OpenChatSession(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 1202, returning a nx2:chat session");
        ReturnRawSession(system, ctx, std::make_shared<INx2ChatGsvSession>(system));
    }

    void OpenSyncptSession(HLERequestContext& ctx) {
        // Used by nn::syncpt::sdk::InitializeEx; handle at word 3, result at word 4.
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 202, returning a nx2:syncpt session");
        ReturnRawSession(system, ctx, std::make_shared<INx2SyncptSession>(system));
    }

    void OpenGpuTimeSession(HLERequestContext& ctx) {
        ReturnRawSession(system, ctx, std::make_shared<INx2GpuTimeSession>(system));
    }

    // nn::syncpt::sdk::InitializeEx sends two transfer memories (0x1000 bytes RW, then 0x2000
    // bytes the client maps read-only) and expects the server to have written a header into the
    // second one: u32 version (must be 1) at +0, u32 base id at +4, u32 count at +8 (the client
    // requires ((count + 0x40) >> 6) - 1 < 0x40), then offsets of: the u64 syncpoint values (RO,
    // +0xc), the RW "armed" summary word (+0x10), the RO summary word (+0x14), the RW armed bits
    // (+0x18) and the RO acknowledge bits (+0x1c).
    // To wait, the client makes its RW bit differ from the RO bit, signals the first returned
    // event (it attaches that handle as writable), and waits on the second until the server makes
    // the bits equal again; it then rereads the value and rearms if the threshold isn't reached.
    // Reply: the two handles (words 3 and 4), then the result.
    static constexpr u32 SyncptValuesOffset = 0x40;   // RO, u64 per syncpoint
    static constexpr u32 SyncptRoSummaryOffset = 0x1040;
    static constexpr u32 SyncptRoBitsOffset = 0x1100; // RO, up to 0x40 u64 words
    static constexpr u32 SyncptRwSummaryOffset = 0x0;
    static constexpr u32 SyncptRwBitsOffset = 0x100;  // RW, up to 0x40 u64 words
    static constexpr u32 HostSyncpoints = 192;        // Tegra::Host1x::SyncpointManager

    void AttachSyncptMemory(HLERequestContext& ctx) {
        std::array<Kernel::KTransferMemory*, 2> released{};
        std::unique_lock lock{m_syncpt_mutex};
        // RequestParser doesn't skip TIPC handle words, so read the raw data words.
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        const u32 version_requested = cmd_buf[data];
        const u32 max_syncpoints = std::min<u32>(cmd_buf[data + 1], (0x1000 - 0x40) / 8);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 204, version={} max_syncpoints={:#x}",
                    version_requested, max_syncpoints);

        auto rw = ctx.GetObjectFromHandle<Kernel::KTransferMemory>(ctx.GetCopyHandle(0));
        auto ro = ctx.GetObjectFromHandle<Kernel::KTransferMemory>(ctx.GetCopyHandle(1));
        if (rw.IsNotNull() && ro.IsNotNull() && ro->GetSize() >= 0x2000) {
            // A new pair replaces the old one: detach that first, close its references below.
            released = ReleaseSyncptMemory();
            // Referenced until the session lets them go: the client may close its handles (and
            // the pages would be unlocked and recycled) while the mirror and the poll still
            // write them. The references also keep the owner process, and so its memory.
            rw->Open(system.Kernel());
            ro->Open(system.Kernel());
            m_syncpt_rw_memory = rw.GetPointerUnsafe();
            m_syncpt_ro_memory = ro.GetPointerUnsafe();
            m_syncpt_memory = &ro->GetOwner()->GetMemory();
            m_syncpt_rw = GetInteger(rw->GetSourceAddress());
            m_syncpt_ro = GetInteger(ro->GetSourceAddress());
            m_syncpt_count = max_syncpoints;
#ifdef HAS_HYPERVISOR
            Core::Hv::Gprof::NoteRegion("syncpt_rw", m_syncpt_rw, rw->GetSize());
            Core::Hv::Gprof::NoteRegion("syncpt_ro", m_syncpt_ro, ro->GetSize());
#endif
            auto& memory = *m_syncpt_memory;
            memory.Write32(m_syncpt_ro + 0x00, 1); // version
            memory.Write32(m_syncpt_ro + 0x04, 0); // base id (guess)
            memory.Write32(m_syncpt_ro + 0x08, max_syncpoints);
            memory.Write32(m_syncpt_ro + 0x0c, SyncptValuesOffset);
            memory.Write32(m_syncpt_ro + 0x10, SyncptRwSummaryOffset);
            memory.Write32(m_syncpt_ro + 0x14, SyncptRoSummaryOffset);
            memory.Write32(m_syncpt_ro + 0x18, SyncptRwBitsOffset);
            memory.Write32(m_syncpt_ro + 0x1c, SyncptRoBitsOffset);
            // The syncpoint manager stores each completed guest increment straight into the
            // values: the guest polls them (title 1's presenter sleep-polls syncpoint 4) and saw
            // them up to a poll interval late. They need one host-contiguous range (the page's
            // first 4 KiB).
            auto& manager = system.Host1x().GetSyncpointManager();
            const u64 values_address = m_syncpt_ro + SyncptValuesOffset;
            const u32 values_count = std::min(m_syncpt_count, HostSyncpoints);
            const u64 values_size = u64{values_count} * sizeof(u64);
            u8* const values = memory.GetPointer(values_address);
            const bool one_range =
                values_size != 0 && values != nullptr &&
                reinterpret_cast<uintptr_t>(values) % alignof(u64) == 0 &&
                memory.GetPointer(values_address + values_size - 1) == values + values_size - 1;
            if (!one_range) {
                LOG_ERROR(Service, "nx2:gsv TIPC 204: syncpoint values at {:#x} not one range, "
                          "copied by the poll", values_address);
            } else if (!manager.AttachGuestMirror(reinterpret_cast<u64*>(values), values_count)) {
                LOG_WARNING(Service, "nx2:gsv TIPC 204: no free syncpoint mirror, values at {:#x} "
                            "copied by the poll", values_address);
            } else {
                m_syncpt_values = reinterpret_cast<u64*>(values);
            }
            if (m_syncpt_values == nullptr) {
                CopySyncptValues(true);
            }
            if (!m_syncpt_poll) {
                m_syncpt_poll = Core::Timing::CreateEvent(
                    "nx2:gsv:SyncptPoll",
                    [this](s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                        PollSyncpts();
                        return std::nullopt;
                    });
                system.CoreTiming().ScheduleLoopingEvent(SyncptPollInterval, SyncptPollInterval,
                                                         m_syncpt_poll);
            }
        } else {
            LOG_ERROR(Service, "nx2:gsv TIPC 204: missing syncpt transfer memory");
        }

        if (m_syncpt_events[0] == nullptr) {
            m_syncpt_events[0] = m_context.CreateEvent("nx2:gsv:SyncptRequest");
            m_syncpt_events[1] = m_context.CreateEvent("nx2:gsv:SyncptNotify");
        }
        IPC::ResponseBuilder rb{ctx, 2, 2, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, *m_syncpt_events[0]); // signalled by the client
        rb.PushCopyObjects(ctx, m_syncpt_events[1]->GetReadableEvent());
        lock.unlock();
        CloseSyncptMemory(released);
    }

    // Under m_syncpt_mutex: detaches the values from the syncpoint manager (no completion stores
    // into them once this returns) and hands back the transfer memory references, which the
    // caller closes after unlocking (the last close unlocks the pages in the owner's page table).
    std::array<Kernel::KTransferMemory*, 2> ReleaseSyncptMemory() {
        if (m_syncpt_values != nullptr) {
            system.Host1x().GetSyncpointManager().DetachGuestMirror(m_syncpt_values);
            m_syncpt_values = nullptr;
        }
        m_syncpt_memory = nullptr;
        return {std::exchange(m_syncpt_rw_memory, nullptr),
                std::exchange(m_syncpt_ro_memory, nullptr)};
    }

    void CloseSyncptMemory(const std::array<Kernel::KTransferMemory*, 2>& released) {
        for (auto* const memory : released) {
            if (memory != nullptr) {
                memory->Close(system.Kernel());
            }
        }
    }

    // Brings the shared RO page's values up to Eden's completed guest syncpoint values
    // (completions store them already; this is the safety net). Returns true if any changed.
    bool UpdateSyncptValues() {
        if (m_syncpt_values == nullptr) {
            return CopySyncptValues(false);
        }
        return system.Host1x().GetSyncpointManager().RefreshGuestMirror(
            m_syncpt_values, std::min(m_syncpt_count, HostSyncpoints));
    }

    // Without a mirror (no host range, or every mirror slot taken) only this session writes the
    // values, under m_syncpt_mutex: the first copy overwrites what the page held, later ones only
    // raise a value (32-bit wrapping order), as the mirror does.
    bool CopySyncptValues(bool first) {
        auto& manager = system.Host1x().GetSyncpointManager();
        const u32 count = std::min(m_syncpt_count, HostSyncpoints);
        bool changed = false;
        for (u32 id = 0; id < count; ++id) {
            const u32 value = manager.GetCompletedGuestSyncpointValue(id);
            const u64 address = m_syncpt_ro + SyncptValuesOffset + id * 8;
            const u64 current = m_syncpt_memory->Read64(address);
            if (first ? current != value
                      : static_cast<s32>(value - static_cast<u32>(current)) > 0) {
                m_syncpt_memory->Write64(address, value);
                changed = true;
            }
        }
        return changed;
    }

    // Answers every armed wait: the value page is current, so the client rechecks its threshold
    // and rearms if it still has to wait. Acknowledging without a value change costs the client a
    // wakeup per poll, which keeps waits whose syncpoint we never see from hanging.
    void PollSyncpts() {
        std::scoped_lock lock{m_syncpt_mutex};
        if (m_syncpt_memory == nullptr) {
            return;
        }
        const bool changed = UpdateSyncptValues();
        bool acked = false;
        const u32 words = (m_syncpt_count + 63) / 64;
        for (u32 w = 0; w < words; ++w) {
            const u64 rw_bits = m_syncpt_memory->Read64(m_syncpt_rw + SyncptRwBitsOffset + w * 8);
            const u64 ro_address = m_syncpt_ro + SyncptRoBitsOffset + w * 8;
            if (m_syncpt_memory->Read64(ro_address) != rw_bits) {
                m_syncpt_memory->Write64(ro_address, rw_bits);
                acked = true;
            }
        }
        m_syncpt_memory->Write64(m_syncpt_ro + SyncptRoSummaryOffset,
                                 m_syncpt_memory->Read64(m_syncpt_rw + SyncptRwSummaryOffset));
        if (acked || changed) {
            Common::FrameTimeline::Record(Common::FrameTimeline::Ev::SyncptPoll, acked, changed);
        }
        if (acked) {
            m_syncpt_events[1]->Signal(system.Kernel());
        }
    }

    // nn::gsv::shim::CalculateRequirements(u64* size, u64* alignment, preference, u32): the 0x40-byte
    // InterModuleUserImagePreference (words 2..17) and a u32 (word 18). A block-linear preference
    // (MakeInterModuleBlockUserImagePreference) holds kind 2 at word 3, (width - 1) | (height - 1)
    // << 16 at word 4, two u32s at words 6-7 and the pixel format at word 8. Reply: result, u64
    // size, u64 alignment; the client raises the alignment to at least 4 KiB and rounds the size.
    void CalculateRequirements(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout =
            Nx2CalculateNativeImageRequirements(std::span<const u32, 16>{w + 2, 16}, w[18]);
        LOG_DEBUG(Service, "nx2:gsv 1510 kind={} {}x{} block={} pitch={:#x} format={} -> size={:#x} align={:#x}",
                  w[3], layout.width, layout.height, layout.block_height_log2, layout.pitch, w[8],
                  layout.size, layout.alignment);
        TipcReplyWords(ctx, {static_cast<u32>(layout.size), static_cast<u32>(layout.size >> 32),
                             static_cast<u32>(layout.alignment),
                             static_cast<u32>(layout.alignment >> 32)});
    }

    // nn::codec::CalculateDecoderImagePoolBuffer(size*, alignment*, VideoDecoderImagePreference,
    // u32 count) sends 991(preference[16], u32 count) and reads result, u64 size, u64 alignment;
    // the client raises the alignment to at least 4 KiB and rounds the size up to it. The
    // preference (MakeDecodeImagePreference) holds an output layout code at word 1 (1/4 for
    // format 3, which the movie player uses, read here as NV12) and (width - 1) | (height - 1) << 16
    // at word 2. Left to the auto stub, the reply words keep the request's, so the size became
    // 0x167027f'00000001 and title 1's movie player aborted (main+0x19e5b58) when its first movie
    // started. Sizes are block-linear NV12 (luma, then half-height chroma, 128-row blocks) or 4
    // bytes per pixel for the other codes; nothing is decoded into them yet.
    void CalculateDecoderImagePoolBuffer(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout = Nx2CalculateDecoderImageLayout(w + 2);
        const u32 count = std::max<u32>(w[18], 1);
        const u64 size = layout.size * count;
        const u64 alignment = 64 * 128;
        LOG_INFO(Service, "nx2:gsv 991 decoder image pool code={} {}x{} count={} -> size={:#x}",
                 layout.code, layout.width, layout.height, count, size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32),
                             static_cast<u32>(alignment), static_cast<u32>(alignment >> 32)});
    }

    // 435(preference[16], u32 count): result, u64 size of a GPU native image.
    void CalculateNativeImageSize(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 size = Nx2CalculateImageLayout(w + 2).size * std::max<u32>(w[18], 1);
        LOG_DEBUG(Service, "nx2:gsv 435 count={} -> size={:#x}", w[18], size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32)});
    }

    static u64 Pair(const u32* w, size_t i) {
        return u64{w[i]} | (u64{w[i + 1]} << 32);
    }

    // 111(u8 mode at word 2, u64 size): result, u32 native memory id.
    void CreateNativeMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 size = Pair(w, 3);
        std::scoped_lock lk{m_objects->mutex};
        const u32 id = m_objects->next_memory++;
        m_objects->memories[id] = {size, 0};
        LOG_INFO(Service, "nx2:gsv 111 CreateNativeMemory mode={} size={:#x} -> id {}", w[2] & 0xFF,
                 size, id);
        TipcReplyWords(ctx, {id});
    }

    void DestroyNativeMemory(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        std::scoped_lock lk{m_objects->mutex};
        m_objects->ReleaseMappings([id](const auto& mapping) { return mapping.memory == id; });
        m_objects->memories.erase(id);
        LOG_DEBUG(Service, "nx2:gsv 112 DestroyNativeMemory id {}", id);
        TipcReplyWords(ctx, {});
    }

    // 115(u32 mode, u32): replies a u64 optional memory mode; 0 keeps the nvdrv-compatible path
    // (an empty reply leaves the request's mode word where the SDK reads it).
    void ConfigureNativeMemory(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {0, 0});
    }

    // 114(u32 id, u64 address, u64 size, u64 flags, u64 offset): back native memory with process
    // memory.
    void BindNativeMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        BindMemory(w[2], Pair(w, 3), Pair(w, 5), "114");
        TipcReplyWords(ctx, {});
    }

    // 423(u32 id, u64 address, u64 size, u32 parent GpuMemoryHandle, u64 offset, ...): back
    // native memory with part of GPU-accessible memory.
    void BindNativeGpuMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_DEBUG(Service, "nx2:gsv 423 parent={} offset={:#x}", w[7], Pair(w, 8));
        BindMemory(w[2], Pair(w, 3), Pair(w, 5), "423");
        TipcReplyWords(ctx, {});
    }

    void BindMemory(u32 id, u64 address, u64 size, const char* command) {
        std::scoped_lock lk{m_objects->mutex};
        auto& memory = m_objects->memories[id];
        if (memory.address == address && memory.bound_size == size) {
            return;
        }
        m_objects->ReleaseMappings([id](const auto& mapping) { return mapping.memory == id; });
        memory.address = address;
        memory.bound_size = size;
        if (memory.size == 0) {
            memory.size = size;
        }
        LOG_INFO(Service, "nx2:gsv {} bind native memory {} at {:#x}+{:#x}", command, id, address,
                 size);
    }

    // 429(preference[16], u32 count, u32 memory id): result, u32 native image id.
    void CreateNativeImage(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        std::scoped_lock lk{m_objects->mutex};
        const u32 id = m_objects->next_image;
        auto& image = m_objects->images[id];
        image.count = std::max<u32>(w[18], 1);
        // nn::gs::sdk::CalculateNativeImageHandle(pool, i) is pool + i, so keep those free.
        m_objects->next_image += image.count;
        image.memory = w[19];
        image.told_hdr = m_objects->told_hdr;
        std::copy_n(w + 2, image.preference.size(), image.preference.begin());
        image.size = Nx2CalculateImageLayout(w + 2).size;
        LOG_INFO(Service,
                 "nx2:gsv {} CreateNativeImage memory={} count={} size={:#x} format={} "
                 "word7={:#x} -> id {}",
                 ctx.GetCommand(), w[19], w[18], image.size, image.preference[6],
                 image.preference[7], id);
        TipcReplyWords(ctx, {id});
    }

    // nn::chat::gsv::CalculateRequiredBufferMemory: 1291(preference[16], u32 count), the request
    // of 1510, replies result, u64 size, u64 alignment. Auto-stubbed, the size became 0x1000 and
    // the camera pool (1211) got memory for none of its images. 391, 691, 891 and 1691 are the
    // same request of the other feature groups.
    void CalculateChatImagePoolSize(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout = Nx2CalculateImageLayout(w + 2);
        const u64 size = layout.size * std::max<u32>(w[18], 1);
        LOG_DEBUG(Service, "nx2:gsv {} {}x{} count={} -> size={:#x}", ctx.GetCommand(),
                  layout.width, layout.height, w[18], size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32),
                             static_cast<u32>(layout.alignment),
                             static_cast<u32>(layout.alignment >> 32)});
    }

    // 428(u32 native image handle) nn::gpu::sdk::QueryNativeImage and 426(u32 handle, u32, u32
    // address space, u8 permission) nn::gpu::sdk::MapNativeImage, used by NVN for images another
    // server created (GameChat's camera pool from 1211). Reply words 3-4 the GPU address of the
    // image (426 only; GPU == CPU address, see Nx2NativeObjects::Memory), 5-6 its last-inclusive
    // mapping address, 7-38 a GpuOunceUserImageDescriptor and 39 the flags. The SDK
    // requires descriptor byte 0x00 == 1, byte 0x20 == 1 and a non-zero size at 0x2c (offset at
    // 0x28); NVN reads (width - 1) | (height - 1) << 16 at 0x08 and the layout kind at 0x24 (1
    // takes RGBA formats 0x25/0x37/0x38, 2 the 0x99-0x9c formats). Block height and pitch use
    // the 429 preference words (0x10, 0x14), a guess.
    void QueryNativeImage(HLERequestContext& ctx) {
        using Nvidia::Devices::Nx2GpuMappingTable;
        const u32 handle = ctx.CommandBuffer()[2];
        const bool map = ctx.GetCommand() == 426;
        std::scoped_lock lk{m_objects->mutex};
        std::array<u32, 16> preference{};
        u64 image_offset = 0;
        u64 memory_address = 0;
        bool decoder_image = false;
        auto it = m_objects->images.upper_bound(handle);
        if (it == m_objects->images.begin()) {
            InvalidNativeImage(ctx);
            return;
        }
        --it;
        const auto& image = it->second;
        const u64 index = handle - it->first;
        if (index >= image.count || image.size == 0 ||
            index > (std::numeric_limits<u64>::max() - image.offset) / image.size) {
            InvalidNativeImage(ctx);
            return;
        }
        preference = image.preference;
        decoder_image = image.decoder;
        image_offset = image.offset + index * image.size;
        auto layout = Nx2CalculateImageLayout(preference.data());
        if (decoder_image) {
            const auto decoder_layout = Nx2CalculateDecoderImageLayout(preference.data());
            if (decoder_layout.block_linear) {
                layout.pitch = decoder_layout.pitch;
                layout.block_height_log2 = decoder_layout.gob_height_log2 + 3;
                layout.size = decoder_layout.size;
            }
        }
        u64 gpu_address = 0;
        u64 last_address = image_offset;
        if (map) {
            const auto memory_it = m_objects->memories.find(image.memory);
            if (memory_it == m_objects->memories.end()) {
                InvalidNativeImage(ctx);
                return;
            }
            const auto& memory = memory_it->second;
            memory_address = memory.address;
            const u64 bound = std::min(memory.size, memory.bound_size);
            const auto range = Nx2GpuMappingTable::ImageRange(memory_address, bound, image_offset,
                                                            layout.size);
            if (!range || layout.size != image.size ||
                layout.size > std::numeric_limits<u32>::max()) {
                InvalidNativeImage(ctx);
                return;
            }
            gpu_address = memory_address + image_offset;
            last_address = gpu_address + layout.size - 1;
            const auto lease = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().AcquireNative(
                range->gpu, range->size);
            if (!lease) {
                InvalidNativeImage(ctx);
                return;
            }
            m_objects->mappings.push_back(
                {image.memory, handle, ctx.CommandBuffer()[4], gpu_address, last_address, *lease});
        }
        std::array<u32, 37> words{};
        words[0] = static_cast<u32>(gpu_address);
        words[1] = static_cast<u32>(gpu_address >> 32);
        words[2] = static_cast<u32>(last_address);
        words[3] = static_cast<u32>(last_address >> 32);
        u32* const desc = words.data() + 4;
        desc[0] = 1;
        desc[1] = preference[1];
        desc[2] = preference[2];
        desc[4] = layout.block_height_log2;
        desc[5] = static_cast<u32>(layout.pitch / 64);
        desc[8] = 1;
        desc[9] = 1;
        desc[11] = static_cast<u32>(layout.size);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv {} handle={} {}x{} size={:#x} gpu={:#x}",
                    ctx.GetCommand(), handle, layout.width, layout.height, layout.size,
                    gpu_address);
        IPC::ResponseBuilder rb{ctx, static_cast<u32>(2 + words.size())};
        rb.PushRaw<u32>(ResultSuccess.raw);
        for (const u32 w : words) {
            rb.Push<u32>(w);
        }
    }

    static void InvalidNativeImage(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.PushRaw<u32>(0x100f3);
    }

    void UnmapNativeImage(HLERequestContext& ctx) {
        const auto* words = ctx.CommandBuffer();
        const u64 first = Pair(words, 4);
        const u64 last = Pair(words, 6);
        std::scoped_lock lk{m_objects->mutex};
        const auto it = std::find_if(m_objects->mappings.begin(), m_objects->mappings.end(),
                                     [&](const auto& mapping) {
            return mapping.image == words[2] && mapping.address_space == words[3] &&
                   mapping.first == first && mapping.last == last;
        });
        if (it == m_objects->mappings.end()) {
            InvalidNativeImage(ctx);
            return;
        }
        Nvidia::Devices::Nx2GpuMemoryRegistry::Get().ReleaseNative(it->lease);
        m_objects->mappings.erase(it);
        TipcReplyWords(ctx, {});
    }

    // 911(preference[16], u32 count, u32 memory id) (nn::codec::InitializeDecoderImagePool):
    // result, the id of the first of `count` decoder output images; the client names image i of
    // the pool id + i. They share the pool's memory, one image size apart.
    void CreateDecoderImage(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 count = std::max<u32>(w[18], 1);
        const auto layout = Nx2CalculateDecoderImageLayout(w + 2);
        std::scoped_lock lk{m_objects->mutex};
        const u32 first = m_objects->next_image;
        m_objects->next_image += count;
        for (u32 i = 0; i < count; ++i) {
            auto& image = m_objects->images[first + i];
            image.memory = w[19];
            std::copy_n(w + 2, image.preference.size(), image.preference.begin());
            image.size = layout.size;
            image.offset = layout.size * i;
            image.decoder = true;
            image.decoder_mutex = std::make_shared<std::mutex>();
        }
        LOG_INFO(Service, "nx2:gsv 911 decoder images {}..{} code={} {}x{} in memory {}", first,
                 first + count - 1, layout.code, layout.width, layout.height, w[19]);
        TipcReplyWords(ctx, {first});
    }

    // 961(u32 image id): result, the 128-byte nn::gsv::CpuUserImageDescriptor that
    // nn::gs::sdk::ReadUserImage* (behind nn::codec::ReadDecoderOutputImage*) copy an image out
    // with: u8 kind at +0; for the pitch-linear kinds (8 RGBA, 9 BGRA, 10 NV12) the plane's
    // offset into the pool memory (u32 +0x8) and row pitch (u64 +0x10), NV12's chroma plane at
    // +0x18/+0x20. Kind 11 is native tiled RGBA, with block columns at +0x10 and block width
    // and height in pixels at +0x14/+0x16.
    void GetCpuImageDescriptor(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        std::array<u32, 32> words{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(id);
            if (image != m_objects->images.end() && image->second.decoder) {
                const auto layout = Nx2CalculateDecoderImageLayout(image->second.preference.data());
                words = Nx2DecoderCpuImageDescriptor(layout, image->second.offset);
            }
        }
        if (Nx2FirstVideoCommand("nx2:gsv", 961) || words[0] == 0) {
            LOG_INFO(Service, "nx2:gsv 961 image {} -> kind {:#x} offset {:#x} pitch {:#x}", id,
                     words[0], words[2], words[4]);
        }
        TipcReplyWords(ctx, words);
    }

    // Also 912(u32 image id), the video group's x12: frees one decoder output image (a title
    // frees its images when its movie ends). Unlisting it under its mutex stops the decode
    // thread writing frames into memory the game reuses.
    void DestroyNativeImage(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        const auto image_mutex = m_objects->DecoderMutex(id);
        std::unique_lock<std::mutex> image_lock;
        if (image_mutex) {
            image_lock = std::unique_lock{*image_mutex};
        }
        std::scoped_lock lk{m_objects->mutex};
        if (const auto it = m_objects->images.find(id); it != m_objects->images.end()) {
            const u32 count = it->second.count;
            m_objects->ReleaseMappings([id, count](const auto& mapping) {
                return mapping.image >= id && mapping.image - id < count;
            });
        }
        m_objects->images.erase(id);
        TipcReplyWords(ctx, {});
    }

    // 315(u32 image, u32 count) / 314(u32 image): add/remove a window alias image pool.
    void ConfigureWindowImagePool(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        const bool create = ctx.GetCommand() == 315;
        std::scoped_lock lk{m_objects->mutex};
        if (auto it = m_objects->images.find(id); it != m_objects->images.end()) {
            it->second.window_pool = create;
        }
        LOG_INFO(Service, "nx2:gsv {} window image pool image {}", ctx.GetCommand(), id);
        TipcReplyWords(ctx, {});
    }

    void OpenViSession(HLERequestContext& ctx) {
        // Used by nn::vi2::sdk::Initialize; takes one u64, returns a session (handle at word 3,
        // result at word 4).
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 305 arg={:#x}, returning a nx2:vi2 session",
                    u64{cmd_buf[data]} | (u64{cmd_buf[data + 1]} << 32));
        ReturnRawSession(system, ctx, std::make_shared<INx2Vi2Session>(system, m_objects));
    }

    void OpenGpuSession(HLERequestContext& ctx) {
        // Used by nn::gpu::sdk::BootWithRemoteMemory; takes one u64, returns a session (handle at
        // word 3, result at word 4) that the GPU SDK keeps.
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 497 arg={:#x}, returning a nx2:gpu session",
                    u64{cmd_buf[data]} | (u64{cmd_buf[data + 1]} << 32));
        ReturnRawSession(system, ctx, std::make_shared<INx2GpuSession>(system));
    }

    void OpenNvsrvSession(HLERequestContext& ctx) {
        // The SDK reads the handle at word 3 and the result at word 4.
        // nvsrv speaks the nvdrv INvDrvServices protocol (Open/Ioctl/Close/...,
        // 13 = SetGraphicsFirmwareMemoryMarginEnabled), so serve it with Eden's nvdrv on the shared
        // module. The nx2: name keeps unknown commands auto-stubbed and logged.
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 1402, returning an nvdrv-backed nx2:nvsrv session");
        auto module = system.ServiceManager().GetService<Nvidia::NVDRV>("nvdrv", true)->GetModule();
        auto nvsrv = std::make_shared<Nvidia::NVDRV>(system, module, "nx2:nvsrv");
        nvsrv->InitializeForProcess(ctx.GetThread().GetOwnerProcess());
        ReturnRawSession(system, ctx, std::move(nvsrv));
    }

    static constexpr std::chrono::nanoseconds SyncptPollInterval{std::chrono::microseconds{500}};

    std::shared_ptr<Nx2NativeObjects> m_objects{std::make_shared<Nx2NativeObjects>()};
    KernelHelpers::ServiceContext m_context;
    std::array<Kernel::KEvent*, 2> m_syncpt_events{};
    std::mutex m_syncpt_mutex;
    Core::Memory::Memory* m_syncpt_memory{};
    Kernel::KTransferMemory* m_syncpt_rw_memory{}; ///< Referenced while attached
    Kernel::KTransferMemory* m_syncpt_ro_memory{}; ///< Referenced while attached
    u64 m_syncpt_rw{};
    u64 m_syncpt_ro{};
    u64* m_syncpt_values{}; ///< Host pointer to the RO page's values (attached to the manager)
    u32 m_syncpt_count{};
    std::shared_ptr<Core::Timing::EventType> m_syncpt_poll;
};

} // namespace Service
