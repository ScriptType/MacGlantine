// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#include <fmt/format.h>

#include "common/common_types.h"

// EDEN_NX2_PIPELINE_LOG=1: why each pipeline build happened and what it cost, for attributing
// stutter (tools/pipestall.py). stderr gets one line per build:
//
//   pipebuild p=<guest present at the request> kind=gfx|compute|mesh hash=<key hash>
//     sh=<stage:hash,...> src=disk|new|async|reuse phase=boot|run wait_us= gpu_wait_us=
//     drv_wait_us= emit_us= queue_us= slot_us= create_us= depth= thread=worker|gpu tid= t0= t1=
//     req_ns= sw0= sw1= stored=0|1 fail=0|1 skippable=0|1|- rej=<hex> skips= skip_p=|- end_p=
//     queue=bg|demand|- promoted=0|1 stolen=0|1 dq_us= diff=<fields>|first
//
// src: disk = loaded from the disk cache at boot; new = translated on the GPU thread; async =
// translated on a translation worker while the GPU thread waits, or while its draws are dropped
// (PipelineCache::QueueLateTranslation; gpu_wait_us is then what the GPU thread spent on it); reuse = an earlier pipeline's
// shaders fit, only the driver compile is left. wait_us = gpu_wait_us (the GPU thread blocked:
// translation, SPIR-V, environments, or the wait for the translation worker) + drv_wait_us (the
// scheduler thread blocked at the first draw/dispatch for the driver compile). emit_us =
// translation + SPIR-V wherever it ran (0 with reused shaders). queue_us = queued to a pipeline
// worker until it started, slot_us = waiting for a compile slot (PipelineCompileSlot),
// create_us = vkCreate*Pipelines. depth = builds in flight at the request. tid/t0/t1 = the thread
// and CLOCK_MONOTONIC_RAW ns around vkCreate*Pipelines (Mesa's kkpipe lines carry the same
// clock; t1 is stamped also when the create throws). req_ns = the request, sw0/sw1 = the
// scheduler thread's wait (0 without one), same clock. stored = serialization into the disk
// cache was queued. skippable = every native draw that met the pipeline unbuilt could have been
// dropped by async shader building (CanSkipUnbuiltNativeDraw), "-" without such a draw. rej =
// why the draws that could not be dropped waited (NativeDrawRejects' reason bits of all, colour
// target reasons from bit 16, depth target reasons from bit 32; bit 15: a counted draw under a
// GPU predicate), 0 without one. skips =
// native draws of it dropped by async shader building, skip_p = the present of the first ("-":
// none); its draws were missing from skip_p until the build line's present.
// queue = the pipeline worker queue whose entry ran the driver compile (PipelineBuildJob): bg
// (background: boot loads, runtime builds no draw waited for yet) or demand; "-" when it was not
// queued (built inline, or stolen). promoted = a draw that met the pipeline unbuilt queued it at
// demand priority; stolen = the thread that waited for it (the scheduler thread) built it itself
// because no worker had started it; dq_us = from that promotion to the start of the build.
// diff = decoded fixed
// state fields that differ from the latest pipeline with the same shaders (compute: the same
// shader), "first" when no pipeline used those shaders before (disk loads included).
//
// end_p = the guest present when the line is printed (the build finished).
//
// And one line per guest present: pipeframe p= builds= blocked_us= gpu_wait_us= drv_wait_us=
// frame_us= mono_ns= inflight= skipped= unbuilt_waits= (skipped / unbuilt_waits: native draws
// that met an unbuilt pipeline since the previous present and were dropped / waited for it;
// builds printed since the previous present; gpu_wait_us /
// drv_wait_us = runtime-build waits that ended since then, blocked_us their sum, an upper bound
// of the stall as the two threads can wait at the same time; frame_us = present-to-present).
// Nothing is printed, and nothing measured, without the variable.
//
// EDEN_NX2_KEY_CENSUS=1 (measurement only; implies the lines above): also one JSON line per
// graphics or mesh pipeline build (boot loads included), for joining with KosmicKrisp's kkpipe
// lines (MESA_KK_PIPELINE_LOG=1) by tid with mono_ns in [t0, t1]:
//
//   kcensus {"p":,"kind":,"hash":,"shaders":,"phase":,"src":,"n_same":,"near":,"near_n":,
//            "last":,"wall_us":,"create_us":,"wait_us":,"gpu_wait_us":,"drv_wait_us":,
//            "emit_us":,"tid":,"t0":,"t1":,"fail":}
//
// shaders = hash of the stage hashes; n_same = keys of that shader set before this one; near =
// the decoded fixed state fields (DiffFixedState names, indexed ones with their index) in which it
// differs from the closest of them (fewest fields; "first" without one, "none" when no decoded
// field differs), near_n their count; last = the diff= field (against the latest of them);
// wall_us = request to the end of vkCreateGraphicsPipelines; wait_us = gpu_wait_us + drv_wait_us
// (the GPU thread and the scheduler thread blocked for it, as above).
namespace VideoCommon::PipelineLog {

/// Bit 15 of a build's rejects for the unbuilt-pipeline draw being decided: it is a counted draw
/// that waits for its GPU predicate (GPU thread; set by the predicate test, taken by
/// GraphicsPipeline::NoteUnbuiltDraw).
inline u64 predicate_wait_reject = 0;

inline bool KeyCensus() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_KEY_CENSUS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_PIPELINE_LOG");
        return (value != nullptr && value[0] == '1') || KeyCensus();
    }();
    return enabled;
}

inline u64 NowNs() {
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

inline u64 ThreadId() {
#if defined(__APPLE__)
    uint64_t id{};
    pthread_threadid_np(nullptr, &id);
    return id;
#else
    return static_cast<u64>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
}

/// Runtime builds printed since the last present and the waits for runtime builds that ended
/// since then, for its pipeframe line.
inline std::atomic<u64> frame_builds{};
inline std::atomic<u64> frame_gpu_wait_ns{};
inline std::atomic<u64> frame_drv_wait_ns{};
/// Builds requested and not finished.
inline std::atomic<u32> in_flight{};
/// Native draws that met an unbuilt pipeline since the last present: dropped, waited.
inline std::atomic<u64> frame_skipped{};
inline std::atomic<u64> frame_unbuilt_waits{};
/// The guest present count, set by OnPresent (end_p of the build lines).
inline std::atomic<u64> last_present{};

/// One pipeline build. The requester fills its fields and calls Done once it stops waiting; the
/// pipeline fills the build fields and calls Done when the driver compile finished (or the
/// requester does both when no pipeline was made). The second Done prints the line.
struct Build {
    // Requester.
    u64 present{};
    u64 hash{};
    std::string stages;
    std::string diff;
    /// EDEN_NX2_KEY_CENSUS (graphics): set by the requester; see above.
    bool census{};
    u64 census_shaders{};
    u32 census_same{};
    u32 census_near_n{};
    std::string census_near;
    const char* src = "new";
    const char* phase = "run";
    const char* thread = "gpu";
    bool stored{};
    bool failed{};
    u32 depth{};
    u64 request_ns{};
    u64 gpu_wait_ns{};
    u64 emit_ns{};
    // Pipeline (constructor, then the build on a pipeline worker or inline).
    const char* kind = "gfx";
    u64 queued_ns{};
    u64 start_ns{};
    u64 slot_ns{};
    u64 create_begin_ns{};
    u64 create_end_ns{};
    u64 tid{};
    /// Written under the pipeline's build mutex: when the scheduler thread began and stopped
    /// waiting for the build, and how long it waited.
    u64 sched_wait_begin_ns{};
    u64 sched_wait_end_ns{};
    u64 sched_wait_ns{};
    /// Native draws that met the pipeline unbuilt (GPU thread): 1 while each could be skipped,
    /// 0 once one could not, 2 without such a draw.
    std::atomic<u8> skippable{2};
    /// Why those of them that could not be skipped waited (NativeDrawRejects' bits of all of
    /// them; bit 15: a counted draw under a GPU predicate), 0 without one.
    std::atomic<u64> rejects{};
    /// Native draws dropped by async shader building (GPU thread); the present of the first
    /// (0: none yet).
    std::atomic<u32> skips{};
    std::atomic<u64> skip_present{};
    /// Pipeline worker queue (PipelineBuildJob), written by the thread that claimed the build.
    const char* queue = "-";
    bool stolen{};
    /// Written by the GPU thread, possibly while the build finishes.
    std::atomic_bool promoted{};
    std::atomic<u64> promote_ns{};

    std::atomic<int> pending{2};

    /// A build dropped before both Done calls (a pipeline destroyed with its build still queued)
    /// leaves in_flight.
    ~Build() {
        if (pending.load(std::memory_order_relaxed) > 0) {
            in_flight.fetch_sub(1, std::memory_order_relaxed);
        }
    }
};

/// A record for a build requested now, or null when the log is off.
inline std::shared_ptr<Build> Request(u64 present, const char* phase) {
    if (!Enabled()) {
        return nullptr;
    }
    auto build = std::make_shared<Build>();
    build->present = present;
    build->phase = phase;
    build->request_ns = NowNs();
    build->depth = in_flight.fetch_add(1, std::memory_order_relaxed);
    return build;
}

/// A native draw met the pipeline of build `b` unbuilt at guest present `present` (GPU thread):
/// dropped (`skipped`) or waited for it.
inline void NoteUnbuiltDraw(Build& b, bool skipped, u64 present) {
    if (!skipped) {
        frame_unbuilt_waits.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    frame_skipped.fetch_add(1, std::memory_order_relaxed);
    if (b.skips.fetch_add(1, std::memory_order_relaxed) == 0) {
        b.skip_present.store(present, std::memory_order_relaxed);
    }
}

/// A wait for build `b` that ended now: the GPU thread's (runtime builds), or the scheduler
/// thread's (it waits only at run time, also for a boot load still compiling).
inline void AddFrameWait(const Build& b, u64 ns, bool scheduler) {
    if (scheduler || std::string_view{b.phase} == "run") {
        auto& counter = scheduler ? frame_drv_wait_ns : frame_gpu_wait_ns;
        counter.fetch_add(ns, std::memory_order_relaxed);
    }
}

inline void Done(const std::shared_ptr<Build>& build) {
    if (!build || build->pending.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }
    in_flight.fetch_sub(1, std::memory_order_relaxed);
    const Build& b = *build;
    const auto us = [](u64 ns) { return ns / 1000; };
    const u64 wait_ns = b.gpu_wait_ns + b.sched_wait_ns;
    const u64 queue_ns = b.start_ns > b.queued_ns ? b.start_ns - b.queued_ns : 0;
    const u8 skippable = b.skippable.load(std::memory_order_relaxed);
    const u32 skips = b.skips.load(std::memory_order_relaxed);
    const u64 skip_present = b.skip_present.load(std::memory_order_relaxed);
    const bool promoted = b.promoted.load(std::memory_order_relaxed);
    const u64 promote_ns = b.promote_ns.load(std::memory_order_relaxed);
    const u64 demand_queue_ns =
        promoted && b.start_ns > promote_ns ? b.start_ns - promote_ns : 0;
    const std::string line = fmt::format(
        "pipebuild p={} kind={} hash={:016x} sh={} src={} phase={} wait_us={} gpu_wait_us={} "
        "drv_wait_us={} emit_us={} queue_us={} slot_us={} create_us={} depth={} thread={} tid={} "
        "t0={} t1={} req_ns={} sw0={} sw1={} stored={} fail={} skippable={} rej={:x} skips={} "
        "skip_p={} end_p={} queue={} promoted={} stolen={} dq_us={} diff={}\n",
        b.present, b.kind, b.hash, b.stages.empty() ? "-" : b.stages, b.src, b.phase, us(wait_ns),
        us(b.gpu_wait_ns), us(b.sched_wait_ns), us(b.emit_ns), us(queue_ns), us(b.slot_ns),
        us(b.create_end_ns > b.create_begin_ns ? b.create_end_ns - b.create_begin_ns : 0), b.depth, b.thread, b.tid, b.create_begin_ns,
        b.create_end_ns, b.request_ns, b.sched_wait_begin_ns, b.sched_wait_end_ns,
        b.stored ? 1 : 0, b.failed ? 1 : 0, skippable == 2 ? "-" : skippable == 1 ? "1" : "0",
        b.rejects.load(std::memory_order_relaxed), skips, skips != 0 ? fmt::format("{}", skip_present) : std::string{"-"},
        last_present.load(std::memory_order_relaxed), b.queue, promoted ? 1 : 0, b.stolen ? 1 : 0, us(demand_queue_ns),
        b.diff.empty() ? "-" : b.diff);
    std::fwrite(line.data(), 1, line.size(), stderr);
    if (b.census) {
        const u64 end_ns = b.create_end_ns != 0 ? b.create_end_ns : NowNs();
        const std::string census = fmt::format(
            "kcensus {{\"p\":{},\"kind\":\"{}\",\"hash\":\"{:016x}\",\"shaders\":\"{:016x}\","
            "\"phase\":\"{}\",\"src\":\"{}\",\"n_same\":{},\"near\":\"{}\",\"near_n\":{},"
            "\"last\":\"{}\",\"wall_us\":{},\"create_us\":{},\"wait_us\":{},"
            "\"gpu_wait_us\":{},\"drv_wait_us\":{},\"emit_us\":{},\"tid\":{},\"t0\":{},"
            "\"t1\":{},\"fail\":{}}}\n",
            b.present, b.kind, b.hash, b.census_shaders, b.phase, b.src, b.census_same,
            b.census_near, b.census_near_n, b.diff.empty() ? "-" : b.diff,
            us(end_ns > b.request_ns ? end_ns - b.request_ns : 0),
            us(b.create_end_ns > b.create_begin_ns ? b.create_end_ns - b.create_begin_ns : 0),
            us(wait_ns), us(b.gpu_wait_ns), us(b.sched_wait_ns), us(b.emit_ns), b.tid,
            b.create_begin_ns, b.create_end_ns, b.failed ? 1 : 0);
        std::fwrite(census.data(), 1, census.size(), stderr);
    }
    if (std::string_view{b.phase} == "run") {
        frame_builds.fetch_add(1, std::memory_order_relaxed);
    }
}

/// Guest present `present` (Core::g_nx2_present_count after it), on the present thread.
inline void OnPresent(u64 present) {
    if (!Enabled()) {
        return;
    }
    // Every present, also without builds: pipestall.py takes the median frame time from them.
    static u64 last_ns{};
    const u64 now = NowNs();
    const u64 frame_us = last_ns != 0 ? (now - last_ns) / 1000 : 0;
    last_ns = now;
    const u64 builds = frame_builds.exchange(0, std::memory_order_relaxed);
    const u64 gpu_ns = frame_gpu_wait_ns.exchange(0, std::memory_order_relaxed);
    const u64 drv_ns = frame_drv_wait_ns.exchange(0, std::memory_order_relaxed);
    const u64 skipped = frame_skipped.exchange(0, std::memory_order_relaxed);
    const u64 unbuilt_waits = frame_unbuilt_waits.exchange(0, std::memory_order_relaxed);
    last_present.store(present, std::memory_order_relaxed);
    const std::string line = fmt::format(
        "pipeframe p={} builds={} blocked_us={} gpu_wait_us={} drv_wait_us={} frame_us={} "
        "mono_ns={} inflight={} skipped={} unbuilt_waits={}\n",
        present, builds, (gpu_ns + drv_ns) / 1000, gpu_ns / 1000, drv_ns / 1000, frame_us, now,
        in_flight.load(std::memory_order_relaxed), skipped, unbuilt_waits);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

} // namespace VideoCommon::PipelineLog
