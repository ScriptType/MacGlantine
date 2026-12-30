// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <functional>
#include <string_view>

#ifdef __APPLE__
#include <pthread.h>
#endif

#include "common/common_types.h"
#include "common/logging.h"
#include "common/spin_recursive_mutex.h"

// Switches and per-thread facts that decide what the emulator does (not counters: those are in
// nx2_perf_counters.h, which includes this file).
namespace VideoCommon::Nx2Perf {

/// Why the renderer asked to leave (or switch) the current render pass.
enum class BreakReason : u32 {
    Upload,           ///< Buffer/image uploads and buffer-to-buffer transfers
    Clear,            ///< Clears (attachment clears to another target, buffer fills)
    Query,            ///< Query reset/resolve/copies, conditional rendering resolve
    IndexCompute,     ///< Uint8Pass / QuadIndexedPass index conversion
    GuestCompute,     ///< Guest compute dispatches
    Texture,          ///< Texture copies, blits, decodes, feedback-loop and layout barriers
    Readback,         ///< GPU-to-CPU downloads
    AttachmentChange, ///< Render pass switch to other attachments
    Wfi,              ///< Guest wait-for-idle
    Submit,           ///< Command buffer submit
    HelperBlit,       ///< BlitImageHelper passes and their direct render passes
    Other,            ///< Presentation, transform feedback, indirect-draw barriers, setup
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(BreakReason::Count)> break_reason_names{
    "upload",  "clear",    "query",             "index_compute", "guest_compute", "texture",
    "readback", "attachment_change", "wfi",     "submit",        "helper_blit",   "other",
};

/// Bumped at each change of what a storage binding's direct resolve depends on: pages marked
/// direct or demoted (Nx2Direct::Pages), CPU-hot granules and pages (DirectMemory::NoteCpuHot,
/// ExpireCpuHot), windows created or retired, GPU mappings (MemoryManager::BumpMappingGeneration).
/// EDEN_NX2_SSBO_BIND_MEMO reuses a direct decision only while it is unchanged
/// (BufferCache::TryDirectStorageMemo); EDEN_NX2_DRAWPREP_STATS counts with it
/// (ssbo_bind_*_valid). Always counted: the events are rare, and an `ab` run's phase 0 must keep
/// it current for phase 1. Bumped after the change (release): a resolve that read the new value
/// sees it.
inline std::atomic<u64> direct_state_gen{1};
inline void BumpDirectStateGen() {
    direct_state_gen.fetch_add(1, std::memory_order_release);
}

/// What a buffer upload is for, set by the binding code around its synchronization.
enum class UploadSite : u32 {
    UboGfx, UboCompute, SsboRo, SsboRw, TexBuf, Vertex, Index, Inline, Indirect, IndirectCopy,
    Dma, MultiRange, OverlapJoin, CachedWrite, Other, Count,
};

/// Innermost UploadSiteScope of this thread.
inline thread_local UploadSite upload_site = UploadSite::Other;

struct UploadSiteScope {
    explicit UploadSiteScope(UploadSite site) : previous{upload_site} {
        upload_site = site;
    }
    ~UploadSiteScope() {
        upload_site = previous;
    }
    UploadSiteScope(const UploadSiteScope&) = delete;
    UploadSiteScope& operator=(const UploadSiteScope&) = delete;
    UploadSite previous;
};

/// Why the caches refused this thread's last ownership transfer (TryTransferGpuOwnership).
enum class XferRefusal : u8 {
    None, Lock, TexQuery, Unregistered, Mark, Used, Pending, Exclusion, Compare,
};
inline thread_local XferRefusal t_xfer_refusal{};

inline thread_local bool t_xfer_query_only{};      ///< TexQuery: no GPU-modified image, only
                                                   ///< unsynced query results (qrw_ordered_*)
/// Early query read: this read fault's transfer goes on past query results still to be
/// written back (no final value among them, no GPU-modified image): ArmHypervisor sets it around
/// the transfer after RasterizerInterface::EarlyQueryRead said Pass.
inline thread_local bool t_xfer_pass_queries{};
/// Read buffer wait: in, this read fault's ordered read may be deferred
/// (CpuReadCommand::defer_wait); out (ThreadManager::ReadMemory), the tick it was deferred for, 0
/// when it was done.
inline thread_local bool t_read_defer_wait{};
inline thread_local u64 t_read_wait_tick{};

/// EDEN_NX2_AB_PERIOD=<presents> with the perf trigger: in-run A/B phases. Inside the window
/// Nx2PerfOnPresent flips this every that many presents and tags each `nx2perf frame` line with
/// `ab=0|1` (tools/ab_phases.py compares them). A switch under test set to `ab` is on in phase 1
/// only (AbOn): both phases then see the same scene and camera, which alternating runs at a
/// moving-camera spot can't give. 0 outside the window and without the variable.
inline std::atomic<u32> ab_phase{};

/// A switch under test: off (unset, or not starting with '1'), on ('1...') or `ab`.
enum class AbMode : u8 { Off, On, Ab };

inline AbMode ParseAbMode(const char* value) {
    if (value == nullptr) {
        return AbMode::Off;
    }
    if (std::string_view{value} == "ab") {
        return AbMode::Ab;
    }
    return value[0] == '1' ? AbMode::On : AbMode::Off;
}

/// The WFE event stream probe's result (ProbeWfeEventStream): unknown until it ran.
enum class WfeProbe : u8 { Unknown, Usable, Unusable };
inline std::atomic<WfeProbe> wfe_probe{WfeProbe::Unknown};

/// Whether a WFE wait step ends soon enough without an event: a bare WFE ends on the event
/// stream's tick (or an earlier event), about 1 us on Apple. Where its median sleep is above 20 us
/// a WFE poll step would overshoot that much, so its users (EDEN_NX2_IDLE_POLL_WAIT=wfe, the
/// lease acknowledge wait) yield instead, and also until the probe ran. One relaxed load: safe on hot
/// paths, which never run the probe.
inline bool WfeEventStreamUsable() {
    return wfe_probe.load(std::memory_order_relaxed) == WfeProbe::Usable;
}

/// Runs the WFE probe once (later calls return at once) and logs it with the CPU it ran on. Call
/// only at startup before the guest runs (PhysicalCore construction), never on a hot path. Up to
/// 16 bare WFEs; a bare WFE cannot be interrupted, so without an event stream each one may sleep
/// until the next interrupt (a timer period). Hence the early stop once more than 2 ms passed:
/// the median of the samples so far decides.
inline void ProbeWfeEventStream() {
    static std::atomic<bool> started{};
    if (started.exchange(true, std::memory_order_relaxed)) {
        return;
    }
#if defined(__aarch64__)
    const u64 frequency = __builtin_arm_rsr64("CNTFRQ_EL0");
    const u64 budget = frequency / 500; // 2 ms
    std::array<u64, 16> ticks{};
    size_t count = 0;
    asm volatile("isb" ::: "memory");
    const u64 probe_start = __builtin_arm_rsr64("CNTVCT_EL0");
    while (count < ticks.size()) {
        asm volatile("isb" ::: "memory");
        const u64 start = __builtin_arm_rsr64("CNTVCT_EL0");
        asm volatile("wfe" ::: "memory");
        asm volatile("isb" ::: "memory");
        const u64 end = __builtin_arm_rsr64("CNTVCT_EL0");
        ticks[count++] = end - start;
        if (end - probe_start > budget) {
            break;
        }
    }
    std::nth_element(ticks.begin(), ticks.begin() + count / 2, ticks.begin() + count);
    const double median_us = frequency != 0 ? static_cast<double>(ticks[count / 2]) * 1e6 /
                                                  static_cast<double>(frequency)
                                            : 0.0;
    int cpu = -1;
#ifdef __APPLE__
    size_t cpu_number = 0;
    if (pthread_cpu_number_np(&cpu_number) == 0) {
        cpu = static_cast<int>(cpu_number);
    }
#endif
    if (frequency == 0 || median_us > 20.0) {
        wfe_probe.store(WfeProbe::Unusable, std::memory_order_relaxed);
        LOG_WARNING(Config,
                    "WFE wait: a bare WFE sleeps {:.2f} us (median of {}, cpu {}), above 20 us, "
                    "WFE waits yield instead",
                    median_us, count, cpu);
        return;
    }
    wfe_probe.store(WfeProbe::Usable, std::memory_order_relaxed);
    LOG_INFO(Config, "WFE wait: a bare WFE sleeps {:.2f} us (median of {}, cpu {})", median_us,
             count, cpu);
#else
    wfe_probe.store(WfeProbe::Unusable, std::memory_order_relaxed);
#endif
}

/// Whether a switch in `mode` is on right now (read per use, so `ab` follows the phase).
inline bool AbOn(AbMode mode) {
    return mode == AbMode::On ||
           (mode == AbMode::Ab && ab_phase.load(std::memory_order_relaxed) != 0);
}

/// EDEN_NX2_RP_KEEP_<SITE>=0|1|ab: work that ended the active render pass, which then began again
/// on the same target, is done without ending it. UPLOAD: a sync
/// upload into a range no draw of the pass used goes to the pass's slot, recorded right before
/// the pass's begin (Scheduler::TryPassSlotCopy); CAPTURE: a native indirect capture whose sources
/// nothing wrote since the pass began, likewise. Unset: the default below (both on since
/// 2026-12-03). An empty value counts as unset.
inline AbMode RpKeepMode(const char* name, AbMode fallback) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? ParseAbMode(value) : fallback;
}
inline const AbMode rp_keep_upload = RpKeepMode("EDEN_NX2_RP_KEEP_UPLOAD", AbMode::On);
inline const AbMode rp_keep_capture = RpKeepMode("EDEN_NX2_RP_KEEP_CAPTURE", AbMode::On);
/// EDEN_NX2_UBO_DIRECT=0|1|ab (default 1): a graphics uniform buffer over a pending direct GPU
/// write is bound as its window slice, read by the GPU after that write
/// (BufferCache::BindWindowUniform). Off: the recording thread waits for the write and copies.
inline const AbMode ubo_direct = RpKeepMode("EDEN_NX2_UBO_DIRECT", AbMode::On);
/// EDEN_NX2_UBO_TAGS=0|1|ab (default 1): the store-driven uniform
/// stream. The front tags the uniform slots whose guest bytes a store, a bind or another queued
/// writer may have changed (UboFront, draw_prep.cpp); the back takes an untagged slot's ring slice
/// again without comparing guest memory (BufferCacheRuntime::BindCleanUniform). A guest CPU
/// write into a bound uniform buffer is then seen at the slot's first use of a command list, not
/// at every draw (EDEN_NX2_UBO_CPU_ONCE=0: at every draw, as before). The front tags whenever
/// the mode is not off, so `ab` flips only the back's skip.
inline const AbMode ubo_tags = RpKeepMode("EDEN_NX2_UBO_TAGS", AbMode::On);
/// EDEN_NX2_UBO_TAGS_VERIFY=1: each skipped compare is made anyway (a mismatch is logged and takes the compare path).
inline const bool ubo_tags_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_UBO_TAGS_VERIFY");
    return value != nullptr && value[0] == '1';
}();
/// EDEN_NX2_UBO_CPU_ONCE (default on; 0: off): the bytes of a bound uniform buffer that nothing
/// queued writes, which only a guest CPU write can change under the back, are compared at the
/// slot's first use of a command list, not at every draw: a guest must not change what a
/// submitted command list reads before the GPU ran it. Off: EDEN_NX2_UBO_TAGS tags every slot at
/// every draw (no compare is skipped).
inline const bool ubo_cpu_once = [] {
    const char* const value = std::getenv("EDEN_NX2_UBO_CPU_ONCE");
    return value == nullptr || value[0] != '0';
}();
/// EDEN_NX2_RP_KEEP_HOLD=<ops> (default 64): while the active pass's slot is open, FlushWork keeps
/// its periodic chunk dispatch back for this many draws, clears and dispatches since the begin
/// (a dispatched chunk closes the slot); 0: never.
inline const u64 rp_keep_hold = [] {
    const char* const value = std::getenv("EDEN_NX2_RP_KEEP_HOLD");
    return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{64};
}();

/// Acquire forwarding: draw prep's front keeps a value chain for the fenced reductions it queues
/// (the value each leaves in its word, checked by the back) and resumes a parked acquire gated
/// on such a reduction at once when the chain value meets it (Puller::CanResumeAcquire, resume
/// source 3). Counters: acqfwd_*. EDEN_NX2_ACQ_FORWARD=verify (diagnostic, with
/// EDEN_NX2_ACQ_FORWARD_HOLDOFF=0 the gate checker): keeps the chain and counts the decisions
/// without acting on them.
inline const bool acq_forward_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// EDEN_NX2_ACQ_FORWARD_HOLDOFF=N (default 2; 0 turns the rule off): no forward while the GPU
/// thread popped a guest read within the last N presents: a guest core waits on such a read,
/// which a forwarded front serves late.
inline const u64 acq_forward_holdoff = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD_HOLDOFF");
    if (value == nullptr) {
        return u64{2};
    }
    const std::string_view text{value};
    u64 presents = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), presents);
    // Decimal digits only and in range, else the default.
    return error == std::errc{} && end == text.data() + text.size() && !text.empty() ? presents
                                                                                      : u64{2};
}();
/// EDEN_NX2_ACQ_FORWARD_QUEUE_FIRST=0|1 (default 1): no forward while the GPU thread's command
/// queue holds commands; the acquire stays parked and is decided again after they are served.
inline const bool acq_forward_queue_first = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD_QUEUE_FIRST");
    return value == nullptr || std::string_view{value} != "0";
}();
/// GPU thread: the present count (Core::g_nx2_present_count) + 1 at its last pop of a guest read
/// (CpuReadCommand); 0 none yet.
inline std::atomic<u64> acq_forward_reader_stamp{};
/// GPU thread: whether its command queue holds commands (ThreadManager::StartThread sets it, the
/// thread clears it when it ends).
inline std::function<bool()> acq_forward_commands_queued;

/// The GPU back and front threads' waits for the buffer and texture cache locks spin with ISB for
/// EDEN_NX2_CACHELOCK_SPIN_US (default 75, 1 to 1000) before they sleep, and sleep in
/// os_sync_wait_on_address instead of the libc++ wait (Common::SpinRecursiveMutex::WaitCritical).
/// The wait stats are unchanged (gc_dl_fence_*). Sets the spin length (the caches'
/// constructors; before the GPU threads use them).
inline void InitCacheLockSpin() {
    // Once (each title load constructs the caches again while other threads may read them).
    static std::atomic<bool> done{};
    if (done.exchange(true, std::memory_order_relaxed)) {
        return;
    }
#if defined(__aarch64__)
    const char* text = std::getenv("EDEN_NX2_CACHELOCK_SPIN_US");
    const long long us = std::clamp(text != nullptr ? std::strtoll(text, nullptr, 10) : 75LL,
                                    1LL, 1000LL);
    const u64 frequency = __builtin_arm_rsr64("CNTFRQ_EL0");
    Common::SpinRecursiveMutex::critical_spin_ticks.store(
        frequency * static_cast<u64>(us) / 1'000'000, std::memory_order_relaxed);
#endif
}

/// EDEN_NX2_GPU_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, on): the GPU thread's hot
/// wait (gpu_thread.cpp). Set at each title load by ResolveHotWaits. Here for the frame line,
/// which carries the gpu_hot_wait_* counters only when it is on.
inline std::atomic<AbMode> gpu_hot_wait{AbMode::Off};

/// EDEN_NX2_BACK_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, on): the GPU back thread's
/// hot wait (gpu_split.cpp). Set at each title load by ResolveHotWaits. Here for the frame line,
/// which carries the back_hot_wait_* counters only when it is on.
inline std::atomic<AbMode> back_hot_wait{AbMode::Off};

/// Resolves gpu_hot_wait and back_hot_wait for the title being loaded (System::Load, before the
/// GPU threads start). Each switch starts at the default: on when `setting_on` (the gpu_hot_waits
/// setting, per-game config applied), else off. A set variable overrides it: 0 off, 1 on, ab A/B;
/// any other value warns and keeps the default.
inline void ResolveHotWaits(bool setting_on) {
    const AbMode default_mode = setting_on ? AbMode::On : AbMode::Off;
    const auto text = [](AbMode mode) {
        return mode == AbMode::Ab ? "ab" : mode == AbMode::On ? "1" : "0";
    };
    struct Resolved {
        AbMode mode;
        const char* source;
    };
    const auto resolve = [default_mode, &text](const char* name) -> Resolved {
        const char* const value = std::getenv(name);
        if (value == nullptr) {
            return {default_mode, "setting"};
        }
        const std::string_view env{value};
        if (env == "0") {
            return {AbMode::Off, "env"};
        }
        if (env == "1") {
            return {AbMode::On, "env"};
        }
        if (env == "ab") {
            return {AbMode::Ab, "env"};
        }
        LOG_WARNING(Config, "{}={}: not 0, 1 or ab, default {} kept", name, env,
                    text(default_mode));
        return {default_mode, "setting"};
    };
    const Resolved gpu = resolve("EDEN_NX2_GPU_HOT_WAIT");
    const Resolved back = resolve("EDEN_NX2_BACK_HOT_WAIT");
    gpu_hot_wait.store(gpu.mode, std::memory_order_relaxed);
    back_hot_wait.store(back.mode, std::memory_order_relaxed);
    LOG_INFO(HW_GPU,
             "Hot waits (gpu_hot_waits setting {}): EDEN_NX2_GPU_HOT_WAIT={} ({}) "
             "EDEN_NX2_BACK_HOT_WAIT={} ({})",
             setting_on ? "on" : "off", text(gpu.mode), gpu.source, text(back.mode),
             back.source);
}

/// The api path: guest stage-1 permission losses are made effective in place by
/// hv_vcpu_invalidate_tlb (macOS 27) from the changing thread, instead of a TLB generation bump,
/// vCPU kicks, a full flush at each vCPU's next entry and the lease acknowledgement wait
/// (Core::Hv::Vm). When a call fails, the kick path runs.
/// Set by Core::Hv::Vm's constructor (cleared if the API refuses for good or the self-test fails).
inline std::atomic<bool> hv_tlbi_usable{};

inline bool HvTlbiApiOn() {
    return hv_tlbi_usable.load(std::memory_order_relaxed);
}
/// Set once by Core::Hv::Vm's constructor (before any vCPU runs); never cleared (unlike
/// hv_tlbi_usable).
inline std::atomic<bool> hv_tlbi_api{};
/// The api path may run: break-before-make in Vm::Map, the self-test scratch page.
inline bool HvTlbiRequested() {
    return hv_tlbi_api.load(std::memory_order_relaxed);
}

/// EDEN_NX2_INDEX_WRITE_ENDS (default on, 0 = off): an indexed draw gives its programs' write
/// bounds the highest index of its index bytes, so a buffer they write ends there and not at the
/// end of its mapping (BufferCache::HighestDrawVertex).
inline bool IndexWriteEnds() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_INDEX_WRITE_ENDS");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

/// EDEN_NX2_FB_MIN_LAYERS (default on, 0 = off): a framebuffer gets the fewest layers of its
/// attachments, not the most (Vulkan requires every attachment to have at least the framebuffer's
/// layers; with more, a 1-layer target next to a layered one is written past its image's memory),
/// and clears are clipped to the framebuffer's layers (an empty range is skipped). Read once:
/// framebuffers are cached, so no `ab`.
inline bool FbMinLayers() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FB_MIN_LAYERS");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

} // namespace VideoCommon::Nx2Perf
