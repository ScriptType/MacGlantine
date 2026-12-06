// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdlib>

#include "common/assert.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_profile.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/puller.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra::Engines {

namespace {

constexpr u32 Gf100BindClassMask = 0xffff;
constexpr u32 Gf100BindValidMask =  0x1f0000 | Gf100BindClassMask;

/// EDEN_NX2_UPCENSUS: where a release or an acquire lies in the queues' two-page semaphore
/// regions (a call, so the trigger method keeps its PGO profile).
[[gnu::noinline]] void CensusSemaphore(bool release, GPUVAddr address) noexcept {
    namespace UpCensus = Tegra::UpCensus;
    if (!UpCensus::on) {
        return;
    }
    if (Nx2SemaphoreMirror(address) != 0) {
        UpCensus::Add(release ? UpCensus::C::SemReleaseSecond : UpCensus::C::SemAcquireSecond);
    } else if (Nx2InSemaphoreFirstPage(address)) {
        UpCensus::Add(release ? UpCensus::C::SemReleaseFirst : UpCensus::C::SemAcquireFirst);
    }
}

/// A front read of a semaphore word (draw prep: checked against the queued writers, drained
/// only to the ones over it; true: queued releases or stores over it, overlaid by ReadWord).
/// `parks`: the reader parks on a mismatch and the write wakes it, so fence-path reductions
/// over the word are not drained to (PrepChannel::FrontRead); readers that go on after one
/// read, or spin, pass false.
bool FrontReadSemaphore(DmaPusher& dma_pusher, GPUVAddr address, bool parks) {
    return dma_pusher.prep != nullptr &&
           dma_pusher.prep->FrontRead(VideoCommon::PrepRead::Sem, address, sizeof(u32), true,
                                      parks);
}

/// The semaphore word, with the queued releases over it when FrontReadSemaphore said so.
u32 ReadWord(DmaPusher& dma_pusher, GPUVAddr address, bool overlay) {
    u32 word = dma_pusher.memory_manager.Read<u32>(address);
    if (Nx2SemMirrorOn() && Nx2MirrorShadow::Get().Any()) {
        // A mirrored release the guest memory does not hold counts (EDEN_NX2_SEM_MIRROR); the
        // queued releases overlaid below are newer.
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address)) {
            word = Nx2MirrorShadow::Get().Read(*device, word).value_or(word);
        }
    }
    if (overlay) {
        dma_pusher.prep->Overlay(address, &word, sizeof(word));
    }
    return word;
}

// Reads a semaphore word, flushing a GPU-written copy out of the buffer cache first. Its
// readers park (the Ampere acquire and its resume).
u32 ReadSemaphoreWord(DmaPusher& dma_pusher, GPUVAddr address) {
    const bool overlay = FrontReadSemaphore(dma_pusher, address, true);
    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Sem};
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address);
        device && dma_pusher.rasterizer->MustFlushRegion(*device, sizeof(u32),
                                                          VideoCommon::CacheType::BufferCache)) {
        dma_pusher.rasterizer->FlushRegion(*device, sizeof(u32),
                                           VideoCommon::CacheType::BufferCache);
    }
    return ReadWord(dma_pusher, address, overlay);
}

/// An acquire's word (ReadSemaphoreWord). A read that passed a fence-path reduction is
/// provisional: a mismatch may park (the reduction's write wakes the waiter), but a match is
/// decided again on the word after the reduction (drained to), as before draw prep passed them,
/// unless the waiter `owner` latched (a write met the acquire).
template <typename Matches>
u32 ReadAcquireWord(DmaPusher& dma_pusher, GPUVAddr address, const void* owner,
                    Matches&& matches) {
    u32 word = ReadSemaphoreWord(dma_pusher, address);
    auto* const prep = dma_pusher.prep;
    if (prep != nullptr && prep->PassedEnd() != 0 && matches(word) &&
        !Nx2SemaphoreWaiters::Get().Latched(owner)) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepSemProvisionalDrains);
        VideoCommon::GpuSplit::Get().DrainTo(
            prep->PassedEnd(), static_cast<u32>(VideoCommon::Nx2Perf::Counter::PrepDrainSem));
        word = ReadSemaphoreWord(dma_pusher, address);
    }
    return word;
}

// With the GPU thread split (gpu_split.h) the rasterizer belongs to the back thread: work that
// only feeds it runs there in order; reads of what it wrote first wait for it (DrainBack). Draw
// prep: the rasterizer is the front's PrepChannel, which sends the call in order itself.
template <typename Func>
void OnBack(DmaPusher& dma_pusher, const Func& func) {
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active() && dma_pusher.prep == nullptr) {
        split.Defer(func);
    } else {
        func();
    }
}

/// The fences released for an acquire that checks its word again later or goes on (it parks
/// on the semaphore waiters, or continues): with draw prep's worker a packet, not a wait for the
/// back to release them (the loops that wait for the word keep the waiting release).
void ReleaseFencesForAcquire(DmaPusher& dma_pusher) {
    if (dma_pusher.prep != nullptr && VideoCommon::GpuSplit::Get().Active()) {
        dma_pusher.prep->ReleaseFencesAsync();
        return;
    }
    dma_pusher.rasterizer->ReleaseFences();
}

/// Without draw prep: waits for the back. Draw prep reads drain only to the writers over them.
void DrainBack(DmaPusher& dma_pusher) {
    if (dma_pusher.prep == nullptr) {
        VideoCommon::GpuSplit::Get().Drain();
    }
}

} // Anonymous namespace

bool Puller::PendingAcquire::Matches(u32 current) const {
    switch (static_cast<GpuSemaphoreOperation>(operation)) {
    case GpuSemaphoreOperation::AcquireEqual:
        return current == value;
    case GpuSemaphoreOperation::AcquireGequal:
        return current >= value;
    case GpuSemaphoreOperation::AcquireMask:
        return (current & value) != 0;
    default:
        return true;
    }
}

bool Puller::ForwardGated(DmaPusher& dma_pusher) {
    namespace Perf = VideoCommon::Nx2Perf;
    using Counter = Perf::Counter;
    if (dma_pusher.prep == nullptr || pending_acquire->forward != 0) {
        return false; // no draw prep, or decided not to forward for this gate
    }
    // A probe: every call decides from the current chain value and mapping (ResumePending asks,
    // then DispatchCalls' ResumeAcquire asks again, which commits a yes: CommitForward). Every
    // check decides afresh and only the committing check's word (forward_device) is used, so a
    // hold-off or a chain drop in between cannot resume the acquire on a stale prediction. A no is decided once per gate (again after a re-gate), so
    // each gated park counts once; a hold-off leaves the gate undecided.
    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address);
    const auto chain = device ? VideoCommon::PrepChainValue(*device) : std::optional<u32>{};
    const Counter outcome = VideoCommon::PrepForwardKilled() ? Counter::AcqFwdNotForwardedKilled
                            : !chain                     ? Counter::AcqFwdNotForwardedInvalid
                            : !pending_acquire->Matches(*chain)
                                ? Counter::AcqFwdNotForwardedNoMatch
                                : Counter::AcqFwdForwards;
    if (outcome == Counter::AcqFwdForwards) {
        // Hold-offs, each counted once per gate. EDEN_NX2_ACQ_FORWARD_HOLDOFF: a guest read the
        // GPU thread served in the last presents (its core waits on the next one, which a
        // forwarded front serves late). EDEN_NX2_ACQ_FORWARD_QUEUE_FIRST: queued GPU thread
        // commands go first. The sample in ResumeAcquire's check, the one that commits, is the
        // linearization point: a command pushed after it runs after the forwarded commands, as one
        // pushed after a latch or gate resume would (the probe's sample only decides to try).
        const u64 reader = Perf::acq_forward_reader_stamp.load(std::memory_order_relaxed);
        const bool readers =
            Perf::acq_forward_holdoff != 0 && reader != 0 &&
            Core::g_nx2_present_count.load(std::memory_order_relaxed) - (reader - 1) <
                Perf::acq_forward_holdoff;
        const bool queued = !readers && Perf::acq_forward_queue_first &&
                            Perf::acq_forward_commands_queued &&
                            Perf::acq_forward_commands_queued();
        if (readers || queued) {
            const u8 bit = readers ? 1 : 2;
            if ((pending_acquire->forward_held & bit) == 0) {
                pending_acquire->forward_held |= bit;
                Perf::Add(readers ? Counter::AcqFwdNotForwardedReaders
                                  : Counter::AcqFwdNotForwardedQueued);
            }
            return false;
        }
        if (!Perf::acq_forward_verify) {
            forward_device = *device; // for CommitForward, right after this call's yes
            return true;              // counted when it commits
        }
    }
    // A no, or EDEN_NX2_ACQ_FORWARD=verify (counted only).
    Perf::Add(outcome);
    pending_acquire->forward = 2;
    return false;
}

void Puller::CommitForward() {
    namespace Perf = VideoCommon::Nx2Perf;
    using Counter = Perf::Counter;
    Perf::Add(Counter::AcqFwdForwards);
    const u64 lead = VideoCommon::GpuSplit::Get().FrontLead();
    Perf::Add(Counter::AcqFwdLeadWords, lead);
    if (Perf::enabled) {
        Perf::RaiseMax(Counter::AcqFwdLeadWordsMax, lead);
    }
    VideoCommon::PrepForwardActed(forward_device, pending_acquire->passed_end);
    forwarded_resume = true;
}

bool Puller::CanResumeAcquire(DmaPusher& dma_pusher) {
    // EDEN_NX2_GPU_CENSUS (step 7a): the resume's own reads are not the next front drain.
    static const bool census = VideoCommon::GpuCensus::On();
    auto& census_split = VideoCommon::GpuSplit::Get();
    if (census) [[unlikely]] {
        census_split.CensusHoldDrain(true);
    }
    SCOPE_EXIT {
        if (census) [[unlikely]] {
            census_split.CensusHoldDrain(false);
        }
    };
    if (!pending_acquire) {
        return true;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    if (pending_acquire->passed_end > split.WritePosition()) {
        // The ring started over (a new session): nothing to wait for.
        pending_acquire->passed_end = 0;
    }
    if (pending_acquire->passed_end != 0) {
        // Draw prep: before the back ran the reduction the last read passed, only its write
        // (or another one) latching the waiter meets the acquire sooner; no read until then.
        // The back wakes this thread when it passes the gate.
        if (Nx2SemaphoreWaiters::Get().Latched(this)) {
            resume_source = 0;
            return true;
        }
        if (ForwardGated(dma_pusher)) {
            resume_source = 3;
            return true;
        }
        if (!split.GatePassed(pending_acquire->passed_end)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepSemParkGated);
            return false;
        }
        pending_acquire->gate_opened = true;
    }
    // Kept over the calls (ResumePending asks, then the channel's Step asks again).
    resume_source = pending_acquire->gate_opened ? 1 : 2;
    // The release may still be queued for the split GPU thread's back half (and the caches
    // ReadSemaphoreWord asks are its state).
    DrainBack(dma_pusher);
    const u32 current =
        ReadAcquireWord(dma_pusher, pending_acquire->address, this,
                        [this](u32 word) { return pending_acquire->Matches(word); });
    pending_acquire->passed_end = dma_pusher.prep != nullptr ? dma_pusher.prep->PassedEnd() : 0;
    if (pending_acquire->passed_end != 0) {
        // Gated again (the read passed another reduction): not the opened gate's resume.
        pending_acquire->gate_opened = false;
        pending_acquire->forward = 0;
        pending_acquire->forward_held = 0;
        resume_source = 2;
    }
    if (Nx2SemaphoreWaiters::Get().Latched(this)) {
        resume_source = 0;
        if (static std::atomic<u32> rescued{};
            !pending_acquire->Matches(current) && rescued.fetch_add(1) < 64) {
            LOG_INFO(HW_GPU, "Channel {} met semaphore {:#x} value {:#x} at its release (now {:#x})",
                     dma_pusher.channel_state.bind_id, pending_acquire->address,
                     pending_acquire->value, current);
        }
        return true;
    }
    if (pending_acquire->Matches(current)) {
        return true;
    }
    if (pending_acquire->passed_end != 0 && ForwardGated(dma_pusher)) {
        resume_source = 3;
        return true;
    }
    // A release the GPU already processed may only wait for the host GPU to write it (accurate
    // GPU mode): work after this acquire runs after the work before that release on the host.
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address)) {
        if (const auto pending = dma_pusher.rasterizer->PendingSemaphoreRelease(*device);
            pending && pending_acquire->Matches(*pending)) {
            return true;
        }
    }
    if (!pending_acquire->reported &&
        std::chrono::steady_clock::now() - pending_acquire->since > std::chrono::seconds{2}) {
        pending_acquire->reported = true;
        const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address);
        LOG_WARNING(HW_GPU, "Channel {} waits on semaphore {:#x} (op {}, {:#x}, now {:#x}) for 2 s; "
                    "device {:#x}, buffer cache holds GPU data: {}, words {:08x} {:08x} {:08x} {:08x}",
                    dma_pusher.channel_state.bind_id, pending_acquire->address,
                    pending_acquire->operation, pending_acquire->value, current, device.value_or(0),
                    device && dma_pusher.rasterizer->MustFlushRegion(*device, 16, VideoCommon::CacheType::All),
                    dma_pusher.memory_manager.Read<u32>(pending_acquire->address & ~GPUVAddr{0xf}),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 4),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 8),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 12));
    }
    return false;
}

bool Puller::ResumeAcquire(DmaPusher& dma_pusher) {
    if (!CanResumeAcquire(dma_pusher)) {
        return false;
    }
    if (pending_acquire && resume_source == 3) {
        // Acquire forwarding: the forward happens now; its window and counters only now.
        CommitForward();
    }
    if (pending_acquire && (pending_acquire->gate_opened || pending_acquire->passed_end != 0)) {
        // Its gate's wake is stale now (the other parked acquires ask again).
        VideoCommon::GpuSplit::Get().ClearGateWake();
    }
    if (pending_acquire && (VideoCommon::Nx2Perf::enabled || Common::FrameTimeline::enabled)) {
        using Counter = VideoCommon::Nx2Perf::Counter;
        namespace Perf = VideoCommon::Nx2Perf;
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() -
                                            pending_acquire->since)
                                            .count());
        Common::FrameTimeline::Record(Common::FrameTimeline::Ev::AcquireResume, ns,
                                      resume_source,
                                      static_cast<u64>(dma_pusher.channel_state.bind_id));
        constexpr std::array sources{Counter::SemAcquireResumeWake, Counter::SemAcquireResumeGate,
                                     Counter::SemAcquireResumePoll,
                                     Counter::SemAcquireResumeForward};
        Perf::Add(sources[resume_source]);
        Perf::Add(Counter::SemAcquireParkNs, ns);
        if (Perf::HandoffStats() && pending_acquire->hs_counted) [[unlikely]] {
            Perf::Add(Counter::HsParkNs, ns);
            if (pending_acquire->hs_gated) {
                Perf::Add(Counter::HsParkNsGated, ns);
            }
            if (pending_acquire->hs_pass) {
                Perf::Add(Counter::HsParkNsPass, ns);
                if (pending_acquire->hs_gated) {
                    Perf::Add(Counter::HsParkNsPassGated, ns);
                }
            }
        }
        if (ns > 1'000'000) {
            Perf::Add(Counter::SemAcquireParksOver1ms);
        }
        if (Perf::enabled) {
            auto& max = Perf::counters.values[static_cast<size_t>(Counter::SemAcquireParkMaxNs)];
            u64 seen = max.load(std::memory_order_relaxed);
            while (ns > seen && !max.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
            }
        }
    }
    if (pending_acquire && VideoCommon::Nx2Perf::DrawPrepStats()) [[unlikely]] {
        // What released it: the latching write's kind (before Remove), else the read's (a
        // forward, source 3, counts with Read: no write met it, the value chain did).
        namespace Perf = VideoCommon::Nx2Perf;
        const Perf::SemRelease kind =
            resume_source == 0
                ? Nx2SemaphoreWaiters::Get().LatchKind(this).value_or(Perf::SemRelease::Read)
            : resume_source == 1 ? Perf::SemRelease::ReadGate
                                 : Perf::SemRelease::Read;
        Perf::Add(static_cast<Perf::Counter>(
            static_cast<u32>(Perf::Counter::SemParkReleasePayload) + static_cast<u32>(kind)));
        VideoCommon::GpuSplit::Get().StatsResume();
    }
    if (pending_acquire && census_park_idle != ~0ULL) [[unlikely]] {
        // EDEN_NX2_GPU_CENSUS (step 7a): the back's idle time while this channel was parked.
        const u64 idle = VideoCommon::GpuSplit::Get().CensusBackIdleNs();
        VideoCommon::GpuCensus::Add(VideoCommon::GpuCensus::Key::ParkBackIdleNs,
                                    idle > census_park_idle ? idle - census_park_idle : 0);
        census_park_idle = ~0ULL;
    }
    pending_acquire.reset();
    Nx2SemaphoreWaiters::Get().Remove(this);
    return true;
}

void Puller::CensusPark(DmaPusher& dma_pusher, std::optional<DAddr> device) {
    using VideoCommon::GpuCensus::Key;
    namespace GpuCensus = VideoCommon::GpuCensus;
    GpuCensus::Add(Key::ParkCount, 1);
    if (pending_acquire->passed_end != 0) {
        GpuCensus::Add(Key::ParkGated, 1);
    }
    auto& split = VideoCommon::GpuSplit::Get();
    if (static_cast<GpuSemaphoreOperation>(pending_acquire->operation) ==
        GpuSemaphoreOperation::AcquireGequal) {
        GpuCensus::Add(Key::ParkGeq, 1);
        // A queued max reduction meeting the value: continuing past this acquire would be
        // safe (step 8b); its packet is the producer the next front drain is compared with.
        const u64 producer = dma_pusher.prep != nullptr && device
                                 ? VideoCommon::PrepCensusQueuedMaxRelease(
                                       *device, pending_acquire->value)
                                 : 0;
        if (producer != 0) {
            GpuCensus::Add(Key::ParkGeqProven, 1);
            split.CensusArmDrain(producer);
        }
    }
    census_park_idle = split.CensusBackIdleNs();
}

void Puller::ProcessBindMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_DEBUG(HW_GPU, "Binding subchannel {} to engine {:#x}", method_call.subchannel, method_call.argument);
    u32 engine = method_call.argument;
    if ((engine & ~Gf100BindClassMask) != 0 && (engine & ~Gf100BindValidMask) == 0) {
        engine &= Gf100BindClassMask;
    }
    // Switch 2 binds Ampere classes; run them on the Maxwell engines (same method layout for
    // most state). Class 0 unbinds the subchannel.
    switch (engine & 0xFFFF) {
    case 0xC797: // AMPERE_B
        engine = static_cast<u32>(EngineID::MAXWELL_B);
        break;
    case 0xC7C0: // AMPERE_COMPUTE_B
        engine = static_cast<u32>(EngineID::KEPLER_COMPUTE_B);
        break;
    case 0xC7B5: // AMPERE_DMA_COPY_B
        engine = static_cast<u32>(EngineID::MAXWELL_DMA_COPY_A);
        break;
    case 0x0:
        if (g_nx2_ampere) {
            LOG_DEBUG(HW_GPU, "Switch 2 unbinds subchannel {}", method_call.subchannel);
            return;
        }
        break;
    default:
        break;
    }

    const auto engine_id = static_cast<EngineID>(engine);
    bound_engines[method_call.subchannel] = engine_id;
    switch (engine_id) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->fermi_2d, method_call.subchannel, EngineTypes::Fermi2D);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_3d, method_call.subchannel, EngineTypes::Maxwell3D);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_compute, method_call.subchannel, EngineTypes::KeplerCompute);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_dma, method_call.subchannel, EngineTypes::MaxwellDMA);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_memory, method_call.subchannel, EngineTypes::KeplerMemory);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->nv01_timer, method_call.subchannel, EngineTypes::Nv01Timer);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine {:04X}", engine_id);
        break;
    }
}

void Puller::ProcessFenceActionMethod(DmaPusher& dma_pusher) {
    switch (regs.fence_action.op) {
    case Puller::FenceOperation::Acquire:
        // UNIMPLEMENTED_MSG("Channel Scheduling pending.");
        // WaitFence(regs.fence_action.syncpoint_id, regs.fence_value);
        if (dma_pusher.prep != nullptr) {
            ReleaseFencesForAcquire(dma_pusher);
        } else {
            OnBack(dma_pusher,
                   [rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
        }
        break;
    case Puller::FenceOperation::Increment:
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer, id = static_cast<u32>(regs.fence_action.syncpoint_id.Value())] {
            rasterizer->SignalSyncPoint(id);
        });
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented operation {}", regs.fence_action.op.Value());
        break;
    }
}

void Puller::ProcessSemaphoreTriggerMethod(DmaPusher& dma_pusher) {
    const auto semaphoreOperationMask = 0xF;
    const auto op = GpuSemaphoreOperation(regs.semaphore_trigger & semaphoreOperationMask);
    // EDEN_NX2_SEM_WATCH=<gpu address>: log every release/acquire on the 16 bytes there.
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (watch != 0 && (regs.semaphore_address.SemaphoreAddress() & ~GPUVAddr{0xf}) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} as {} device {:#x} op {} {:#x} value {:#x} (now {:#x})",
                 dma_pusher.channel_state.bind_id, dma_pusher.memory_manager.GetID(),
                 dma_pusher.memory_manager.GpuToCpuAddress(regs.semaphore_address.SemaphoreAddress()).value_or(0),
                 static_cast<u32>(op),
                 regs.semaphore_address.SemaphoreAddress(), regs.semaphore_sequence,
                 dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress()));
    }
    if (op == GpuSemaphoreOperation::WriteLong) {
        const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
        const u32 payload = regs.semaphore_sequence;
        CensusSemaphore(true, sequence_address);
        // RELEASE_SIZE (bit 24) set means a 4-byte release without the timestamp; writing 16
        // bytes there clobbers the words next to it (Switch 2 packs semaphores tightly).
        const auto properties = g_nx2_ampere && (regs.semaphore_trigger & (1U << 24)) != 0
                                    ? VideoCommon::QueryPropertiesFlags::IsAFence
                                    : VideoCommon::QueryPropertiesFlags::HasTimeout;
        // EDEN_NX2_SEM_MIRROR: a release into a queue region's second page also goes to the same
        // word of the first page, which GPU acquires read.
        const GPUVAddr mirror =
            g_nx2_ampere && Nx2SemMirrorOn() ? Nx2SemaphoreMirror(sequence_address) : 0;
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer, sequence_address, mirror, properties, payload] {
            rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload, properties, payload, 0);
            if (mirror != 0) {
                Tegra::UpCensus::Add(Tegra::UpCensus::C::SemMirrored);
                rasterizer->Query(mirror, VideoCommon::QueryType::Payload,
                                  properties | VideoCommon::QueryPropertiesFlags::Nx2Mirror, payload, 0);
            }
        });
    } else if (g_nx2_ampere) {
        // Switch 2 waits on semaphores the CPU (or another channel) releases, e.g. once it has
        // written the commands this channel runs next: suspend the channel until the value is
        // met instead of reading ahead (approach from changes.patch).
        CensusSemaphore(false, regs.semaphore_address.SemaphoreAddress());
        PendingAcquire acquire{
            .address = regs.semaphore_address.SemaphoreAddress(),
            .value = regs.semaphore_sequence,
            .operation = static_cast<u32>(op),
            .since = std::chrono::steady_clock::now(),
            .reported = false,
            .passed_end = 0,
            .gate_opened = false,
        };
        if (op != GpuSemaphoreOperation::AcquireEqual && op != GpuSemaphoreOperation::AcquireGequal &&
            op != GpuSemaphoreOperation::AcquireMask) {
            LOG_ERROR(HW_GPU, "Invalid semaphore operation {}", static_cast<u32>(op));
            return;
        }
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireChecks, 1);
        DrainBack(dma_pusher);
        // Registered before the fences run, so a release among them that meets the value counts
        // even if a later one overwrites it. Draw prep: before the first read too, which may pass
        // a fence-path reduction whose write could meet the value and be overwritten before the
        // second read (registering costs a lock, draining to the reduction a wait for the back).
        auto& waiters = Nx2SemaphoreWaiters::Get();
        const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
        const bool early = dma_pusher.prep != nullptr;
        if (device && early) {
            waiters.Add(this, *device, acquire.value, acquire.operation);
        }
        const auto matches = [&acquire](u32 word) { return acquire.Matches(word); };
        if (acquire.Matches(ReadAcquireWord(dma_pusher, acquire.address, this, matches)) ||
            (early && waiters.Latched(this))) {
            if (early) {
                waiters.Remove(this);
            }
            return;
        }
        if (device && !early) {
            waiters.Add(this, *device, acquire.value, acquire.operation);
        }
        ReleaseFencesForAcquire(dma_pusher);
        if (!waiters.Latched(this) &&
            !acquire.Matches(ReadAcquireWord(dma_pusher, acquire.address, this, matches))) {
            acquire.passed_end = dma_pusher.prep != nullptr ? dma_pusher.prep->PassedEnd() : 0;
            acquire.since = std::chrono::steady_clock::now();
            pending_acquire = acquire;
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SemAcquireParks);
            if (VideoCommon::Nx2Perf::DrawPrepStats()) [[unlikely]] {
                namespace Perf = VideoCommon::Nx2Perf;
                Perf::Add(Perf::Counter::SemParks);
                if (dma_pusher.prep != nullptr &&
                    dma_pusher.prep->StatsKnownMeets(acquire.address, acquire.value,
                                                     acquire.operation)) {
                    Perf::Add(Perf::Counter::SemParkAlreadyKnown);
                }
            }
            static const bool census = VideoCommon::GpuCensus::On();
            if (census) [[unlikely]] {
                CensusPark(dma_pusher, device);
            }
            if (VideoCommon::Nx2Perf::HandoffStats() && dma_pusher.prep != nullptr) [[unlikely]] {
                // EDEN_NX2_HANDOFF_STATS: whether the queued reductions' chain value meets it.
                namespace Perf = VideoCommon::Nx2Perf;
                pending_acquire->hs_counted = true;
                pending_acquire->hs_gated = pending_acquire->passed_end != 0;
                Perf::Add(Perf::Counter::HsParks);
                if (pending_acquire->hs_gated) {
                    Perf::Add(Perf::Counter::HsParksGated);
                }
                if (const auto chain = device ? VideoCommon::PrepChainValue(*device)
                                              : std::optional<u32>{}) {
                    Perf::Add(Perf::Counter::HsParksChain);
                    if (pending_acquire->Matches(*chain)) {
                        pending_acquire->hs_pass = true;
                        Perf::Add(Perf::Counter::HsParksPass);
                        if (pending_acquire->hs_gated) {
                            Perf::Add(Perf::Counter::HsParksPassGated);
                        }
                    }
                }
            }
            Common::FrameTimeline::Record(Common::FrameTimeline::Ev::AcquirePark,
                                          acquire.passed_end, acquire.address,
                                          static_cast<u64>(dma_pusher.channel_state.bind_id));
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireWaits, 1);
        } else {
            waiters.Remove(this);
        }
    } else {
        DrainBack(dma_pusher);
        // Read once, then on (no park): drains to fence-path reductions.
        const bool overlay =
            FrontReadSemaphore(dma_pusher, regs.semaphore_address.SemaphoreAddress(), false);
        do {
            u32 word = ReadWord(dma_pusher, regs.semaphore_address.SemaphoreAddress(), overlay);
            regs.acquire_source = true;
            regs.acquire_value = regs.semaphore_sequence;
            // A release the GPU already processed may only wait for the host GPU to write it
            // (accurate GPU mode). Work after this acquire runs after the work before that
            // release on the host anyway: no need to wait for the host GPU.
            if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(
                    regs.semaphore_address.SemaphoreAddress())) {
                if (const auto pending = dma_pusher.rasterizer->PendingSemaphoreRelease(*device)) {
                    const bool satisfies =
                        op == GpuSemaphoreOperation::AcquireEqual
                            ? *pending == regs.semaphore_sequence
                        : op == GpuSemaphoreOperation::AcquireGequal
                            ? *pending >= regs.semaphore_sequence
                            : false;
                    if (satisfies) {
                        word = *pending;
                    }
                }
            }
            if (op == GpuSemaphoreOperation::AcquireEqual) {
                regs.acquire_active = true;
                regs.acquire_mode = false;
                if (word != regs.acquire_value) {
                    ReleaseFencesForAcquire(dma_pusher);
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireGequal) {
                regs.acquire_active = true;
                regs.acquire_mode = true;
                if (word < regs.acquire_value) {
                    ReleaseFencesForAcquire(dma_pusher);
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireMask) {
                if (word && regs.semaphore_sequence == 0) {
                    ReleaseFencesForAcquire(dma_pusher);
                    continue;
                }
            } else {
                LOG_ERROR(HW_GPU, "Invalid semaphore operation");
            }
        } while (false);
    }
}

void Puller::ProcessSemaphoreRelease(DmaPusher& dma_pusher) {
    const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
    const u32 payload = regs.semaphore_release;
    OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer, sequence_address, payload] {
        rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload,
                          VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
    });
}

void Puller::ProcessSemaphoreAcquire(DmaPusher& dma_pusher) {
    DrainBack(dma_pusher);
    const GPUVAddr address = regs.semaphore_address.SemaphoreAddress();
    // Spins with forced fences (no park): drains to fence-path reductions.
    u32 word = ReadWord(dma_pusher, address, FrontReadSemaphore(dma_pusher, address, false));
    const auto value = regs.semaphore_acquire;
    while (word != value) {
        regs.acquire_active = true;
        regs.acquire_value = value;
        dma_pusher.rasterizer->ReleaseFences();
        word = ReadWord(dma_pusher, address, FrontReadSemaphore(dma_pusher, address, false));
        // TODO(kemathe73) figure out how to do the acquire_timeout
        regs.acquire_mode = false;
        regs.acquire_source = false;
    }
}

// Ampere SEM_EXECUTE (method 0x1B): operation in bits 2:0 on the semaphore at
// SEM_ADDR_HI:SEM_ADDR_LO (methods 0x18/0x17) with payload SEM_PAYLOAD_LO (0x19).
void Puller::ProcessSemaphoreExecute(DmaPusher& dma_pusher, u32 argument) {
    const GPUVAddr address = (GPUVAddr{regs.reg_array[0x18] & 0x1FFFFFF} << 32) |
                             (regs.reg_array[0x17] & ~3U);
    const u32 payload = regs.reg_array[0x19];
    const u32 operation = argument & 7;
    CensusSemaphore(operation == 1, address);
    if (operation == 1) { // RELEASE
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer, address, payload] {
            rasterizer->Query(address, VideoCommon::QueryType::Payload,
                              VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
        });
        return;
    }
    // Acquires: check once after flushing pending fences; never block the GPU thread on them.
    // Read once, then on (no park): drains to fence-path reductions.
    DrainBack(dma_pusher);
    const bool overlay = FrontReadSemaphore(dma_pusher, address, false);
    ReleaseFencesForAcquire(dma_pusher);
    const u32 word = ReadWord(dma_pusher, address, overlay);
    const bool ready = operation == 0   ? word == payload
                       : operation == 2 ? word >= payload
                       : operation == 3 ? static_cast<s32>(word - payload) >= 0
                       : operation == 4 ? (word & payload) != 0
                       : operation == 5 ? (word & payload) == 0
                                        : true;
    if (!ready) {
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::SemAcquireNotMet, address,
            [&] { return fmt::format("{:#x}", address); },
            [&] {
                return fmt::format("acquire op {}: {:#x} vs {:#x} not met, continued", operation,
                                   word, payload);
            });
        static std::atomic<u32> reported{};
        if (reported.fetch_add(1) < 8) {
            LOG_WARNING(HW_GPU, "SEM_EXECUTE op {} at {:#x}: {:#x} vs {:#x} not met, continuing",
                        operation, address, word, payload);
        }
    }
}

/// Calls a GPU puller method.
void Puller::CallPullerMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    static const bool nx2_trace = std::getenv("EDEN_NX2_PULLER_TRACE") != nullptr;
    if (nx2_trace) {
        LOG_INFO(HW_GPU, "nx2 puller sub={} method={:#x} arg={:#x}", method_call.subchannel,
                 method_call.method, method_call.argument);
    }
    regs.reg_array[method_call.method] = method_call.argument;
    const auto method = static_cast<BufferMethods>(method_call.method);

    switch (method) {
    case BufferMethods::BindObject: {
        ProcessBindMethod(dma_pusher, method_call);
        break;
    }
    case BufferMethods::Nop:
    case BufferMethods::SemaphoreAddressHigh:
    case BufferMethods::SemaphoreAddressLow:
    case BufferMethods::SemaphoreSequencePayload:
    case BufferMethods::SyncpointPayload:
    case BufferMethods::WrcacheFlush:
        break;
    case BufferMethods::RefCnt:
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer] { rasterizer->SignalReference(); });
        break;
    case BufferMethods::SyncpointOperation:
        ProcessFenceActionMethod(dma_pusher);
        break;
    case BufferMethods::WaitForIdle:
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer] { rasterizer->WaitForIdle(); });
        break;
    case BufferMethods::SemaphoreOperation: {
        ProcessSemaphoreTriggerMethod(dma_pusher);
        break;
    }
    case BufferMethods::NonStallInterrupt: {
        LOG_ERROR(HW_GPU, "Special puller engine method NonStallInterrupt not implemented");
        break;
    }
    case BufferMethods::MemOpA: {
        LOG_TRACE(HW_GPU, "Memory Operation A");
        break;
    }
    case BufferMethods::MemOpB: {
        // Implement this better.
        OnBack(dma_pusher, [rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
        break;
    }
    case BufferMethods::MemOpC:
    case BufferMethods::MemOpD: {
        LOG_TRACE(HW_GPU, "Memory Operation C,D");
        break;
    }
    case BufferMethods::SemaphoreAcquire: {
        // On Ampere host classes 0x17..0x1A are SEM_ADDR_LO/HI and SEM_PAYLOAD_LO/HI.
        if (!g_nx2_ampere) {
            ProcessSemaphoreAcquire(dma_pusher);
        }
        break;
    }
    case BufferMethods::SemaphoreRelease: {
        if (g_nx2_ampere) {
            ProcessSemaphoreExecute(dma_pusher, method_call.argument);
        } else {
            ProcessSemaphoreRelease(dma_pusher);
        }
        break;
    }
    case BufferMethods::Yield: {
        // TODO(Kmather73): Research and implement this method.
        LOG_ERROR(HW_GPU, "Special puller engine method Yield not implemented");
        break;
    }
    default:
        LOG_ERROR(HW_GPU, "Special puller engine method {:X} not implemented", method);
        if (static bool dumped = false; g_nx2_ampere && !dumped) {
            dumped = true;
            GpfifoCapture::Flush("unknown-host-method");
            dma_pusher.DumpCurrentEntry("unknown host method");
        }
        break;
    }
}

/// Calls a GPU engine method.
static bool Nx2MethodTrace() {
    static const bool trace = std::getenv("EDEN_NX2_METHOD_TRACE") != nullptr;
    return trace;
}

void Puller::CallEngineMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    const EngineID engine = bound_engines[method_call.subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 method sub={} engine={:04X} method={:#x} arg={:#x}",
                 method_call.subchannel, static_cast<u32>(engine), method_call.method,
                 method_call.argument);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU engine multivalue method.
void Puller::CallEngineMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    const EngineID engine = bound_engines[subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 multimethod sub={} engine={:04X} method={:#x} amount={} first={:#x}",
                 subchannel, static_cast<u32>(engine), method, amount, base_start[0]);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU method.
void Puller::CallMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method_call.method, method_call.subchannel);
    ASSERT(method_call.subchannel < bound_engines.size());

    if (ExecuteMethodOnEngine(dma_pusher, method_call.method)) {
        CallEngineMethod(dma_pusher, method_call);
    } else {
        CallPullerMethod(dma_pusher, method_call);
    }
}

/// Calls a GPU multivalue method.
void Puller::CallMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method, subchannel);
    ASSERT(subchannel < bound_engines.size());
    if (ExecuteMethodOnEngine(dma_pusher, method)) {
        CallEngineMultiMethod(dma_pusher, method, subchannel, base_start, amount, methods_pending);
    } else {
        for (u32 i = 0; i < amount; i++) {
            CallPullerMethod(dma_pusher, MethodCall{
                method,
                base_start[i],
                subchannel,
                methods_pending - i,
            });
        }
    }
}

/// Determines where the method should be executed.
[[nodiscard]] bool Puller::ExecuteMethodOnEngine(DmaPusher& dma_pusher, u32 method) {
    const auto buffer_method = BufferMethods(method);
    return buffer_method >= BufferMethods::NonPullerMethods;
}

} // namespace Tegra::Engines
