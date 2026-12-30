// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <string>

#include "common/common_types.h"

// EDEN_NX2_FRAME_TIMELINE=1 (diagnostic only): a timeline of the handoffs that make up a guest
// frame, for a critical-path analysis (tools/nx2_frame_timeline.py). Guest thread waits and wakes
// (with the SVC and the waker), scheduling, HLE requests, GPFIFO pushes, the GPU thread's command
// processing, Vulkan submits and completions, syncpoint increments and the present phases go into
// one bounded ring of 32-byte records stamped with mach_absolute_time. Recording stops at the end
// of the EDEN_NX2_PERF_TRIGGER window and the ring is written to EDEN_NX2_FRAME_TIMELINE_OUT
// (default ./frame_timeline.bin). EDEN_NX2_FRAME_TIMELINE_EVENTS sets the ring size (default 8M
// records, 256 MB, touched only as it fills). Without the variable every hook is a load of the
// switch's flag and a predictable branch.
namespace Common::FrameTimeline {

enum class Ev : u16 {
    None,
    // Kernel. tid = KThread id; svc = the SVC the current guest thread is in (0: none).
    ThreadRun,   ///< a=core, b=next tid (0: idle), c=previous tid
    WaitBegin,   ///< a=tid, b=svc x0 | x1 << 32 (low halves), c=svc | dummy << 8 | x2 << 16
    WaitEnd,     ///< a=tid, b=result | waker svc << 32 | waker dummy << 40, c=waker tid
    Signal,      ///< a=object, b=type name (const char*), c=signalling tid
    ThreadName,  ///< a=tid (names live in the dump header)
    HleBegin,    ///< a=service name (const char*, stable), b=command, c=client tid
    HleEnd,      ///< a=service name (const char*, stable), b=command, c=client tid
    HostBlockBegin, ///< a=HostBlock kind, b=argument
    HostBlockEnd,   ///< a=HostBlock kind, b=argument
    // GPU path.
    GpfifoSubmit,   ///< a=channel, b=entries, c=flags
    GpuQueuePush,   ///< a=GPU thread fence, b=command kind (CommandData index), c=block
    GpuCmdBegin,    ///< a=GPU thread fence, b=command kind
    GpuCmdEnd,      ///< a=GPU thread fence, b=command kind
    GpuPendingBegin, ///< GPU thread: channels suspended on semaphore acquires
    GpuPendingEnd,
    VkFlush,        ///< a=tick (submit recorded on the GPU thread)
    VkSubmit,       ///< a=tick, b=vkQueueSubmit ns (Vulkan worker)
    VkTickDone,     ///< a=tick (observer thread woken by the timeline semaphore)
    FenceQueued,    ///< a=tick the fence waits for
    FenceReleased,  ///< a=fences released together (fencing thread, after their operations)
    SyncptGuest,    ///< a=syncpoint, b=new guest value (record time)
    SyncptHost,     ///< a=syncpoint, b=new host value (host GPU completion)
    SyncptPoll,     ///< a=acked waits (notify event signalled), b=values changed
    // Present.
    PresentEnter,     ///< a=present id, b=fence id waited for, c=fence value
    PresentWaited,    ///< a=present id
    PresentComposited, ///< a=present id
    PresentPaced,     ///< a=present id
    HostPresent,      ///< a=present manager frame (Vulkan present thread, after vkQueuePresent)
    // MME DMA read of report values waiting for their fence (RasterizerVulkan::WaitQueryWrites).
    OcclReadWaitBegin, ///< a=fence seq, b=tick the fence waits for, c=current tick
    OcclReadWaitEnd,   ///< a=fence seq, b=tick the fence waits for, c=current tick
    // Semaphore acquire parks (GPU thread) and the split back thread's idle spans.
    AcquirePark,   ///< a=passed fence-path reduction's ring end, b=semaphore GPU address, c=channel
    AcquireResume, ///< a=park ns, b=wake source (0 latch, 1 gate, 2 poll, 3 forward), c=channel
    BackIdleBegin, ///< a=ring read position
    BackIdleEnd,   ///< a=ring position available
    // EDEN_NX2_WAKE_STAMPS: a blocking host wait ended (the waiter runs again).
    HostWake,      ///< a=Nx2Perf::HostWait site, b=blocked ns, c=notify-to-running ns (0: none)
    // TryTransferGpuOwnership (vCPU threads): the first try of both cache locks failed.
    XferRetryBegin, ///< a=device address, b=size, c=cpu read
    XferRetryEnd,   ///< a=outcome (0 transferred, 1 query refusal, 2 image refusal, 3 locks not
                    ///< got, 4 buffer cache refusal: xfer_retry_* order), b=ns spent retrying
                    ///< the locks (from the begin record), recorded at the outcome
    // Only with NX2_TIMELINE_WAITS, right after a record that begins or ends something.
    CpuStamp,       ///< a=CPU ns of this host thread so far
    Count,
};

enum class HostBlock : u64 {
    GpuThreadSync, ///< PushCommand blocking until the GPU thread ran the command
    VkWait,        ///< MasterSemaphore::Wait blocked on the host GPU
    FrameFence,    ///< vi2 present waiting for the frame fence
    ReadTick,      ///< RasterizerVulkan::WaitReadTick, b=tick (NX2_TIMELINE_WAITS)
    QueryFence,    ///< RasterizerVulkan::EarlyQueryRead, b=fence seq (NX2_TIMELINE_WAITS)
};

/// Set once from the environment before main (getenv at static init).
inline const bool enabled = [] {
    const char* value = std::getenv("EDEN_NX2_FRAME_TIMELINE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}();

void RecordSlow(Ev ev, u64 a, u64 b, u64 c);

inline void Record(Ev ev, u64 a = 0, u64 b = 0, u64 c = 0) {
    if (enabled) [[unlikely]] {
        RecordSlow(ev, a, b, c);
    }
}

/// The SVC the guest thread on this host thread is in, for the wait/wake records.
struct SvcContext {
    u32 svc;
    u64 x0, x1, x2;
};
inline thread_local SvcContext t_svc{};

/// Names a host thread (called from Common::SetCurrentThreadName).
void NameHostThread(const char* name);
/// Names a kernel object (e.g. an HLE event's readable side) or a guest thread id.
void NameObject(u64 key, std::string name);
void NameGuestThread(u64 tid, std::string name);
/// True the first time it is asked about this tid (so the caller reads its name once).
bool NeedGuestThreadName(u64 tid);

/// The perf window ended: stop recording and write the ring.
void Finish();

} // namespace Common::FrameTimeline
