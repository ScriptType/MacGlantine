// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

// Scheduler class of the hot host threads and their per-frame kernel counters (macOS; elsewhere
// Register returns nullptr and every hook is one branch). Background: all hot threads ask for
// user-interactive QoS, so XNU's clutch scheduler puts them in one bucket and shares the Super
// cores among them per bucket, not per priority (sched_clutch.c:345-390); a fixed-priority
// thread at 47 or above sits in the bucket above (TH_BUCKET_FIXPRI).
//
// EDEN_NX2_THREAD_CENSUS=1: the registered threads (GPU, GPUBack, VulkanWorker, CPUCore_*,
// HostTiming, VulkanPresent) read their own counters once per guest present, at their first
// Tick after it: thread_selfcounts(THSC_TIME_CPI_PER_PERF_LEVEL) gives instructions, cycles,
// user and system time per perf level (sys_recount.c:101-190; level 0 = Super), TPIDR_EL0 the
// CPU and cluster (machine_machdep.h:36-49), THREAD_EXTENDED_INFO the base and current priority
// and the policy. Each present appends one JSONL line to EDEN_NX2_THREAD_CENSUS_OUT (unset:
// stderr lines "nx2thr {...}"), written by a census thread every 250 ms: {"p":present,"ab":phase
// of frame p,"t":[{"n":name,"id":slot,"f":present the sample followed,"i":[instr per level],
// "c":[cycles],"u":[user ns],"k":[system ns],"cpu","cl","pri","cur","pol","cls","dem","mb",
// "mbx"},...]}. Values are cumulative; a thread samples at its first Tick after a present, so line
// p holds samples with f <= p - 1, and the usage between two samples of a thread (f = a, then b)
// belongs to frames a+1..b.
//
// EDEN_NX2_SCHED_CLASS=0|fixed|fixedvw|vcpuui|ab|fixedab (unset or empty: fixed; 0 = all hot
// threads keep user-interactive QoS; fixed modes need arm64 for the micro-block, else off):
//   fixed    GPU and GPUBack leave QoS for fixed priority 63 (THREAD_EXTENDED_POLICY timeshare
//            off, THREAD_PRECEDENCE_POLICY importance 63: saturates at the task's maximum, 63,
//            under any nice), the TH_BUCKET_FIXPRI bucket. XNU demotes a fixed thread that
//            computes 1 s without blocking to timeshare for 2 s (priority.c:157-195,
//            sched_prim.c:151-165): such a thread blocks for 10 us every 200 ms (MicroBlock).
//            One way: a thread that left QoS cannot get it back (pthread_workqueue.c:2414-2421,
//            thread_policy.c:280-287), so `fixed` is not available as `ab`.
//   fixedvw  fixed plus VulkanWorker.
//   vcpuui   the CPUCore_* threads ask for user-initiated QoS instead (priority 37).
//   ab       EDEN_NX2_SCHED_CLASS_AB (only vcpuui) in A/B phase 1, the default class otherwise.
//   fixedab  fixed throughout, vcpuui in A/B phase 1 on top (is vcpuui additive to fixed?).
// A fixed thread whose policy reads timeshare at a frame start counts a fail-safe demotion
// ("dem", a warning in the log); "mb" counts its micro-blocks, "mbx" the longest in us.
//
// EDEN_NX2_TASK_ROLE_FG=0|1|ab: the process sets its own task role to TASK_FOREGROUND_APPLICATION
// (task_policy.c:360-380) at the first Register, and again whenever the system changed it
// (checked every 60 presents): user-interactive threads at 47 as in a frontmost app
// (thread_policy.c:1102-1105) instead of 46. `ab`: in A/B phase 1 only; phase 0 gets back the
// role the system gave, unless the system changed it meanwhile.
// "Fail-safe" checks, the role and OnPresent assume one presenting thread (the guest's VI
// service loop).
namespace Common::SchedClass {

enum class Role : u8 { Gpu, GpuBack, VkWorker, Vcpu, HostTiming, Present };

// Host-local path counts. Sites that also report work share one TLS address.
// Only the owner writes or samples these, never the present or writer thread.
enum class CohSite : u32 {
    Transfer, Dirty, Changed, Accepted, Live, Gap, Planned, Scan, Nonempty, Bind, Commit, Gate,
};
struct SiteCounts {
    u64 calls, work, extent;
};
template <CohSite site>
inline constinit thread_local SiteCounts t_coh_site{};

/// A registered thread's state that Tick reads; only its own thread touches it.
struct Slot {
    u64 seen_frame{~0ULL};
    /// CNTVCT tick of the next micro-block while the thread runs fixed, 0 otherwise.
    u64 block_deadline{};
    u32 ticks{}; // the deadline is read every 64th Tick
};

/// The last guest present and the A/B phase of the frame after it, as present << 1 | phase (one
/// load gives both). Written only by OnPresent (the single guest present path).
alignas(64) inline std::atomic<u64> g_frame{};

/// The calling thread's slot, for code that runs on it without the handle (the vCPU loop).
inline thread_local Slot* t_slot{};

/// Registers the calling thread (after its name and QoS are set) and applies a fixed class at
/// once. nullptr when neither the census nor a class switch concerns the role. The slot lives as
/// long as the thread (class-only: thread-local; census: one of 64, retired at thread exit).
Slot* Register(Role role, const char* name);

void TickSlow(Slot& slot, u64 frame); ///< frame: a g_frame value
void MicroBlock(Slot& slot);

/// The guest present `present` (Core::g_nx2_present_count) ended a frame that ran in A/B phase
/// `ran`; the next one runs in `next`. Writes the census line.
void OnPresent(u64 present, u32 ran, u32 next);

inline u64 Ticks() {
#if defined(__aarch64__)
    return __builtin_arm_rsr64("CNTVCT_EL0");
#else
    return 0;
#endif
}

/// In the thread's loop, where it holds no lock: once per present it samples and applies its
/// class (TickSlow); a fixed thread also blocks briefly when its deadline passed.
inline void Tick(Slot* slot) {
    if (slot == nullptr) [[likely]] {
        return;
    }
    const u64 frame = g_frame.load(std::memory_order_relaxed);
    if (frame != slot->seen_frame) [[unlikely]] {
        TickSlow(*slot, frame);
    } else if (slot->block_deadline != 0 && (++slot->ticks & 63) == 0 &&
               Ticks() >= slot->block_deadline) [[unlikely]] {
        MicroBlock(*slot);
    }
}

} // namespace Common::SchedClass
