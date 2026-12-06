// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/debugger/debugger.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/kernel/svc.h"
#include "video_core/nx2_perf_counters.h"

namespace Kernel {

static_assert(VideoCommon::Nx2Perf::WakeOther == 3); // m_wake_phase's initial value

PhysicalCore::PhysicalCore(KernelCore& kernel, std::size_t core_index)
    : m_core_index{core_index}
{
    m_is_single_core = !kernel.IsMulticore();
    // Before the guest runs: the WFE waits (idle poll, lease acknowledgement) yield until then.
    VideoCommon::Nx2Perf::ProbeWfeEventStream();
}
PhysicalCore::~PhysicalCore() = default;

void PhysicalCore::RunThread(KernelCore& kernel, Kernel::KThread* thread) {
    auto* process = thread->GetOwnerProcess();
    auto& system = kernel.System();
    auto* interface = process->GetArmInterface(m_core_index);

    interface->Initialize();

    const auto EnterContext = [&]() {
        // Lock the core context.
        std::scoped_lock lk{m_guard};

        // Check if we are already interrupted. If we are, we can just stop immediately.
        if (m_is_interrupted) {
            return false;
        }

        // Mark that we are running.
        m_arm_interface = interface;
        m_current_thread = thread;

        // Acquire the lock on the thread parameters.
        // This allows us to force synchronization with Interrupt.
        interface->LockThread(thread);

        return true;
    };

    const auto ExitContext = [&]() {
        // Save the JIT context back to the thread so the debugger can
        // read the current register state. Debug halt paths (step,
        // breakpoint, watchpoint) return from RunThread without going
        // through the scheduler's Unload/SaveContext.
        if (system.DebuggerEnabled()) {
            interface->GetContext(thread->GetContext());
        }

        // Unlock the thread.
        interface->UnlockThread(thread);

        // Lock the core context.
        std::scoped_lock lk{m_guard};

        // On exit, we no longer are running.
        m_arm_interface = nullptr;
        m_current_thread = nullptr;
    };

    while (true) {
        // If the thread is scheduled for termination, exit.
        if (thread->HasDpc() && thread->IsTerminationRequested()) {
            thread->Exit(kernel);
        }

        // Notify the debugger and go to sleep if a step was performed
        // and this thread has been scheduled again.
        if (thread->GetStepState() == StepState::StepPerformed) {
            system.GetDebugger().NotifyThreadStopped(thread);
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Otherwise, run the thread.
        Core::HaltReason hr{};
        {
            // If we were interrupted, exit immediately.
            if (!EnterContext()) {
                return;
            }

            if (thread->GetStepState() == StepState::StepPending) {
                hr = interface->StepThread(thread);

                if (True(hr & Core::HaltReason::StepThread)) {
                    thread->SetStepState(StepState::StepPerformed);
                }
            } else {
                hr = interface->RunThread(thread);
            }

            ExitContext();
        }

        // Determine why we stopped.
        // If a step completed successfully, skip other halt reason handlers
        // the step takes priority (e.g. step may also set InstructionBreakpoint
        // if the next instruction happens to be a breakpoint).
        const bool step_completed = True(hr & Core::HaltReason::StepThread)
                                    && thread->GetStepState() == StepState::StepPerformed;
        const bool supervisor_call = !step_completed && True(hr & Core::HaltReason::SupervisorCall);
        const bool prefetch_abort = !step_completed && True(hr & Core::HaltReason::PrefetchAbort);
        const bool breakpoint = !step_completed && True(hr & Core::HaltReason::InstructionBreakpoint);
        const bool data_abort = !step_completed && True(hr & Core::HaltReason::DataAbort);
        const bool interrupt = !step_completed && True(hr & Core::HaltReason::BreakLoop);

        // Since scheduling may occur here, we cannot use any cached
        // state after returning from calls we make.

        // Notify the debugger and go to sleep if a breakpoint was hit,
        // or if the thread is unable to continue for any reason.
        if (breakpoint || prefetch_abort) {
            if (breakpoint) {
                interface->RewindBreakpointInstruction();
                // RewindBreakpointInstruction sets the JIT state to the
                // saved breakpoint context. Update the thread context to
                // match, since ExitContext already saved the post-execution
                // state.
                interface->GetContext(thread->GetContext());
            }
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadStopped(thread);
            } else {
                interface->LogBacktrace(process);
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Notify the debugger and go to sleep on data abort.
        if (data_abort) {
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadWatchpoint(thread, *interface->HaltedWatchpoint());
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Handle system calls.
        if (supervisor_call) {
            // Perform call.
            Svc::Call(system, interface->GetSvcNumber());
            return;
        }

        // Handle external interrupt sources.
        if (interrupt || m_is_single_core) {
            return;
        }
    }
}

void PhysicalCore::LoadContext(const KThread* thread) {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->SetContext(thread->GetContext());
        interface->SetTpidrroEl0(GetInteger(thread->GetTlsAddress()));
        interface->SetWatchpointArray(&process->GetWatchpoints());
    }
}

void PhysicalCore::LoadSvcArguments(const KProcess& process, std::span<const uint64_t, 8> args) {
    process.GetArmInterface(m_core_index)->SetSvcArguments(args);
}

void PhysicalCore::SaveContext(KThread* thread) const {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->GetContext(thread->GetContext());
    }
}

void PhysicalCore::SaveSvcArguments(KProcess& process, std::span<uint64_t, 8> args) const {
    process.GetArmInterface(m_core_index)->GetSvcArguments(args);
}

void PhysicalCore::CloneFpuStatus(KThread* dst) const {
    auto* process = dst->GetOwnerProcess();

    Svc::ThreadContext ctx{};
    process->GetArmInterface(m_core_index)->GetContext(ctx);

    dst->GetContext().fpcr = ctx.fpcr;
    dst->GetContext().fpsr = ctx.fpsr;
}

void PhysicalCore::LogBacktrace(KernelCore& kernel) {
    auto* process = GetCurrentProcessPointer(kernel);
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->LogBacktrace(process);
    }
}

namespace {

/// Idle polling (always on; EDEN_NX2_IDLE_POLL_* knobs): an idle core polls for its interrupt for
/// a window it adapts to its idle gaps, up to EDEN_NX2_IDLE_POLL_MAX_US (default 100; 0: no
/// polling), with at least 1 (one poller on every Mac) and at most `cap` cores polling
/// at once (IdlePollAllowed):
/// - fewer than LoadCoupledFastCores fast cores: fixed, fast - ReservedHostCores (6 fast cores
///   give 2, 4 give 1);
/// - LoadCoupledFastCores or more: load-coupled, fast - ReservedHostCores - running (running: the
///   guest cores not in Idle, from idle_cores). Each budget check in the poll re-reads it, and a
///   poller over the budget gives its slot back (PollEnd::BudgetExit).
/// fast: the cores of the top perf level (hw.perflevel0), or EDEN_NX2_IDLE_POLL_FAST_CORES=<n>
/// (also selects the mode; 0 still leaves one poller); cap: 4, or EDEN_NX2_IDLE_POLL_CORES=<n> (at
/// most 4; 0: no polling).
/// EDEN_NX2_IDLE_POLL_WAIT=yield|isb|wfe[-ab] (unset: wfe): the step between flag checks.
/// yield: the YIELD hint; isb: an ISB (RPCS3's pause on arm64); wfe: LDAXRB arms the exclusive
/// monitor on the flag, WFE sleeps until a store to its line, SEV or the event stream (about 1 us
/// on Apple) wakes it, so the clock is read every step. -ab: yield in phase 0, the kind in phase 1.
enum class IdleWait : u8 { Yield, Isb, Wfe };
/// Idle polling: the reservation target, the fast cores the budget leaves to the host
/// threads beside the guest cores (GPU, render, fencing and audio threads) so a poller does not
/// take their core. The owner's minimum-one rule overrides it: with 4 or fewer fast cores one
/// core still polls (IdlePollSlots).
constexpr s32 ReservedHostCores = 4;
/// Idle polling: from this many fast cores on the poll count is load-coupled.
constexpr s32 LoadCoupledFastCores = 8;
struct IdlePollConfig {
    u32 max_us;
    u32 cap;
    s32 fast;
    IdleWait wait = IdleWait::Yield;
    bool wait_ab = false;
    bool load_coupled = false; ///< fast >= LoadCoupledFastCores
};

/// Idle polling: one cache line per counter (128 bytes on Apple Silicon), so the Idle
/// entry/exit RMWs on idle_cores do not invalidate the line the pollers read idle_pollers from.
#if defined(__cpp_lib_hardware_interference_size)
constexpr std::size_t IdlePollLine = std::hardware_destructive_interference_size == 128
                                         ? std::hardware_destructive_interference_size
                                         : 128;
#else
constexpr std::size_t IdlePollLine = 128;
#endif
/// Idle polling: the cores polling right now, and (load-coupled mode only) the guest cores
/// inside Idle.
alignas(IdlePollLine) std::atomic<u32> idle_pollers{};
alignas(IdlePollLine) std::atomic<u32> idle_cores{};

/// Idle polling: the poll slots with `running` guest cores out of Idle: fast -
/// ReservedHostCores - running, at least one, at most `cap` (0 when polling is off).
s32 IdlePollSlots(const IdlePollConfig& config, s32 running) {
    const s32 cap = static_cast<s32>(config.cap);
    return std::clamp(config.fast - ReservedHostCores - running, (std::min)(1, cap), cap);
}

/// Idle polling: the poll slots right now: fixed (running 0) below LoadCoupledFastCores fast
/// cores, else load-coupled.
u32 IdlePollAllowed(const IdlePollConfig& config) {
    const s32 running = config.load_coupled
                            ? static_cast<s32>(Core::Hardware::NUM_CPU_CORES) -
                                  static_cast<s32>(idle_cores.load(std::memory_order_relaxed))
                            : 0;
    return static_cast<u32>(IdlePollSlots(config, running));
}

IdlePollConfig ReadIdlePollConfig() {
    IdlePollConfig config{100, 0, 0};
    config.wait = IdleWait::Wfe; // default: WFE
    if (const char* text = std::getenv("EDEN_NX2_IDLE_POLL_WAIT")) {
        std::string_view kind{text};
        if (kind.ends_with("-ab")) {
            config.wait_ab = true;
            kind.remove_suffix(3);
        }
        config.wait = kind == "wfe" ? IdleWait::Wfe : kind == "isb" ? IdleWait::Isb : IdleWait::Yield;
        if (kind != "wfe" && kind != "isb" && kind != "yield") {
            LOG_WARNING(
                Core, "EDEN_NX2_IDLE_POLL_WAIT={}: not yield, isb or wfe (-ab), using yield", text);
        }
    }
    if (const char* text = std::getenv("EDEN_NX2_IDLE_POLL_MAX_US")) {
        config.max_us = static_cast<u32>(std::strtoul(text, nullptr, 10));
    }
    u32 cores = 0;
#ifdef __APPLE__
    // Only the top perf level counts as fast: hw.perflevel0 is the top tier on every Apple
    // Silicon chip, whatever its name ("Performance" on M1-M4, "Super" on M5). On M5 Pro/Max
    // "Performance" is a new, slower middle tier; base M5 has Super + Efficiency.
    int physical = 0;
    size_t size = sizeof(physical);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &physical, &size, nullptr, 0) == 0 &&
        physical > 0) {
        cores = static_cast<u32>(physical);
    }
#endif
    if (const char* text = std::getenv("EDEN_NX2_IDLE_POLL_FAST_CORES")) {
        cores = static_cast<u32>(std::strtoul(text, nullptr, 10));
    }
    config.fast = static_cast<s32>((std::min)(cores, 64U));
    config.load_coupled = config.fast >= LoadCoupledFastCores;
    config.cap = 4;
    if (const char* text = std::getenv("EDEN_NX2_IDLE_POLL_CORES")) {
        config.cap = static_cast<u32>((std::min)(std::strtoul(text, nullptr, 10), 4UL));
    }
    if (config.max_us == 0) {
        config.cap = 0;
    }
    if (config.cap == 0) {
        LOG_INFO(Core,
                 "Idle polling: no core polls (EDEN_NX2_IDLE_POLL_MAX_US=0 or "
                 "EDEN_NX2_IDLE_POLL_CORES=0), {} fast cores",
                 config.fast);
    } else {
        const char* const wait = config.wait == IdleWait::Wfe   ? "wfe"
                                 : config.wait == IdleWait::Isb ? "isb"
                                                                : "yield";
        const char* const wait_ab = config.wait_ab ? " (ab: yield in phase 0)" : "";
        if (config.load_coupled) {
            const s32 min_slots =
                IdlePollSlots(config, static_cast<s32>(Core::Hardware::NUM_CPU_CORES));
            const s32 max_slots = IdlePollSlots(config, 0);
            const std::string slots = min_slots == max_slots
                                          ? fmt::format("{}", min_slots)
                                          : fmt::format("{} to {}", min_slots, max_slots);
            LOG_INFO(Core,
                     "Idle polling: {} fast cores (>= {}), load-coupled: {} polling at "
                     "once (fast - {} - running guest cores, at least 1, at most {}), window up "
                     "to {} us, wait {}{}",
                     config.fast, LoadCoupledFastCores, slots, ReservedHostCores, config.cap,
                     config.max_us, wait, wait_ab);
        } else {
            LOG_INFO(Core,
                     "Idle polling: {} fast cores (< {}), fixed: {} polling at once (fast - "
                     "{}, at least 1, at most {}), window up to {} us, wait {}{}",
                     config.fast, LoadCoupledFastCores, IdlePollSlots(config, 0),
                     ReservedHostCores, config.cap, config.max_us, wait, wait_ab);
        }
    }
    return config;
}

} // namespace

void PhysicalCore::Idle() {
    // Guest job systems hand work between cores many times per frame; blocking at once adds the
    // host's thread wake-up latency to every handoff, so an idle core polls first.
    static const IdlePollConfig idle_poll = ReadIdlePollConfig();
    namespace Perf = VideoCommon::Nx2Perf;
    using Clock = std::chrono::steady_clock;
    // A poll that keeps the core: a wait step (EDEN_NX2_IDLE_POLL_WAIT) between checks. In
    // load-coupled mode each clock read also re-checks the budget and gives the slot back when it
    // shrank below the pollers (one excess poller per release); in fixed mode it cannot shrink.
    enum class PollEnd { Hit, Timeout, BudgetExit };
    const auto poll = [this](Clock::time_point deadline) {
        if (Perf::wake_stamps) [[unlikely]] {
            m_wake_phase.store(Perf::WakeSpin, std::memory_order_relaxed);
        }
        // WFE yields where a WFE step would overshoot the poll window, or before the probe ran
        // (WfeEventStreamUsable; the probe logs why).
        const IdleWait wait = (idle_poll.wait_ab && !Perf::AbOn(Perf::AbMode::Ab)) ||
                                      (idle_poll.wait == IdleWait::Wfe &&
                                       !Perf::WfeEventStreamUsable())
                                  ? IdleWait::Yield
                                  : idle_poll.wait;
        // The clock and budget checks: every 256 YIELDs, every 64 ISBs, every WFE (each one ends
        // on the flag's store or the next event-stream tick).
        const u32 check_mask = wait == IdleWait::Wfe ? 0 : wait == IdleWait::Isb ? 63 : 255;
        u32 polls = 1;
        for (; !m_is_interrupted.load(std::memory_order_acquire); ++polls) {
#if defined(__aarch64__)
            if (wait == IdleWait::Wfe) {
                // LDAXRB reads the flag's byte: std::atomic<bool> must be that one byte, lock-free.
                static_assert(sizeof(std::atomic<bool>) == 1 &&
                              std::atomic<bool>::is_always_lock_free);
                u32 value;
                __asm__ volatile("ldaxrb %w0, %1"
                                 : "=r"(value)
                                 : "Q"(*reinterpret_cast<volatile u8*>(&m_is_interrupted))
                                 : "memory");
                if (value == 0) {
                    __asm__ volatile("wfe" ::: "memory");
                }
                __asm__ volatile("clrex" ::: "memory");
            } else if (wait == IdleWait::Isb) {
                __asm__ volatile("isb" ::: "memory");
            } else {
                __builtin_arm_yield();
            }
#endif
            if ((polls & check_mask) == 0) {
                if (Clock::now() >= deadline) {
                    Perf::Add(Perf::Counter::IdlePollWaits, polls);
                    return PollEnd::Timeout;
                }
                if (idle_poll.load_coupled) {
                    const u32 allowed = IdlePollAllowed(idle_poll);
                    u32 pollers = idle_pollers.load(std::memory_order_relaxed);
                    while (pollers > allowed) {
                        if (idle_pollers.compare_exchange_weak(pollers, pollers - 1,
                                                               std::memory_order_relaxed)) {
                            Perf::Add(Perf::Counter::IdlePollWaits, polls);
                            return PollEnd::BudgetExit;
                        }
                    }
                }
            }
        }
        Perf::Add(Perf::Counter::IdlePollWaits, polls - 1);
        return PollEnd::Hit;
    };
    const bool adaptive = idle_poll.cap != 0;
    // Load-coupled mode: this core counts as idle from here to the wake (balanced right after the
    // wait below; no early exit in between).
    const bool counted = adaptive && idle_poll.load_coupled;
    if (counted) {
        idle_cores.fetch_add(1, std::memory_order_relaxed);
    }
    const Clock::time_point entry = adaptive ? Clock::now() : Clock::time_point{};
    if (adaptive) {
        // Poll for this core's window when it has one and the budget allows.
        m_idle_poll_window_us = (std::min)(m_idle_poll_window_us, idle_poll.max_us);
        bool slot = false;
        if (m_idle_poll_window_us != 0) {
            const u32 allowed = IdlePollAllowed(idle_poll);
            u32 pollers = idle_pollers.load(std::memory_order_relaxed);
            while (pollers < allowed &&
                   !(slot = idle_pollers.compare_exchange_weak(pollers, pollers + 1,
                                                                std::memory_order_relaxed))) {
            }
            if (!slot && Perf::enabled) {
                Perf::Add(Perf::Counter::IdlePollDenied);
            }
        }
        if (slot) {
            const PollEnd end = poll(entry + std::chrono::microseconds{m_idle_poll_window_us});
            if (Perf::wake_stamps) [[unlikely]] {
                Perf::CountCpuTier(Perf::Counter::PollEndTier0);
            }
            if (end != PollEnd::BudgetExit) {
                idle_pollers.fetch_sub(1, std::memory_order_relaxed);
            }
            if (Perf::enabled) {
                Perf::Add(end == PollEnd::Hit       ? Perf::Counter::IdlePollHits
                          : end == PollEnd::Timeout ? Perf::Counter::IdlePollTimeouts
                                                    : Perf::Counter::IdlePollBudgetExit);
                Perf::Add(Perf::Counter::IdlePollNs,
                          static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               Clock::now() - entry)
                                               .count()));
            }
        }
    }
    {
        std::unique_lock lk{m_guard};
        if (Perf::wake_stamps) [[unlikely]] {
            m_wake_phase.store(Perf::WakeWait, std::memory_order_relaxed);
        }
        m_on_interrupt.wait(lk, [this] { return m_is_interrupted.load(); });
        if (Perf::wake_stamps) [[unlikely]] {
            m_wake_phase.store(Perf::WakeOther, std::memory_order_relaxed);
        }
    }
    if (counted) {
        // Out of Idle once the interrupt is seen: the window bookkeeping below no longer counts.
        idle_cores.fetch_sub(1, std::memory_order_relaxed);
    }
    if (adaptive) {
        // The window follows the idle gaps: kept for a gap within it, doubled (from 10 us, up to
        // the max) for a longer gap within the max, halved for a longer one (0 below 5 us: the
        // core blocks at once, and the next gap within the max re-arms it).
        const u64 gap_ns = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - entry).count());
        if (gap_ns > u64{m_idle_poll_window_us} * 1000) {
            if (gap_ns <= u64{idle_poll.max_us} * 1000) {
                m_idle_poll_window_us = static_cast<u32>((std::min)(
                    m_idle_poll_window_us == 0 ? u64{10} : u64{m_idle_poll_window_us} * 2,
                    u64{idle_poll.max_us}));
            } else {
                m_idle_poll_window_us /= 2;
                if (m_idle_poll_window_us < 5) {
                    m_idle_poll_window_us = 0;
                }
            }
        }
        if (Perf::enabled) {
            const u64 gap_us = gap_ns / 1000;
            const Perf::Counter bucket = gap_us < 5     ? Perf::Counter::IdleGapLt5
                                         : gap_us < 10  ? Perf::Counter::IdleGap5To10
                                         : gap_us < 20  ? Perf::Counter::IdleGap10To20
                                         : gap_us < 50  ? Perf::Counter::IdleGap20To50
                                         : gap_us < 100 ? Perf::Counter::IdleGap50To100
                                         : gap_us < 250 ? Perf::Counter::IdleGap100To250
                                                        : Perf::Counter::IdleGapGe250;
            Perf::Add(bucket);
        }
    }
    if (Perf::wake_stamps) [[unlikely]] {
        NoticeWake();
    }
}

void PhysicalCore::NoticeWake() {
    namespace Perf = VideoCommon::Nx2Perf;
    // The stamp and the state as one record: Interrupt writes both under m_guard.
    std::scoped_lock lk{m_guard};
    const u64 interrupt = m_wake_interrupt.exchange(0, std::memory_order_relaxed);
    if (interrupt == 0) {
        return; // none since the last notice (Idle's, before HandleInterrupt's)
    }
    Perf::CurrentWake() = {.ready = 0,
                           .interrupt = interrupt,
                           .noticed = Perf::WakeStamp(),
                           .pick = 0,
                           .state = m_wake_state.load(std::memory_order_relaxed)};
}

bool PhysicalCore::IsInterrupted() const {
    return m_is_interrupted;
}

void PhysicalCore::Interrupt() {
    namespace Perf = VideoCommon::Nx2Perf;
    const u64 wake_stamp = Perf::wake_stamps ? Perf::WakeStamp() : 0;

    // Lock core context.
    std::scoped_lock lk{m_guard};

    // Load members.
    auto* arm_interface = m_arm_interface;
    auto* thread = m_current_thread;

    // EDEN_NX2_WAKE_STAMPS: the first since the core noticed one, with the core's state; before
    // the flag, so Idle (under m_guard after it) sees it.
    if (Perf::wake_stamps && m_wake_interrupt.load(std::memory_order_relaxed) == 0) [[unlikely]] {
        const u32 phase = m_wake_phase.load(std::memory_order_relaxed);
        m_wake_state.store(phase != Perf::WakeOther ? phase
                           : arm_interface != nullptr ? u32{Perf::WakeKick}
                                                      : u32{Perf::WakeOther},
                           std::memory_order_relaxed);
        m_wake_interrupt.store(wake_stamp, std::memory_order_release);
    }

    // Add interrupt flag.
    m_is_interrupted = true;

    // Interrupt ourselves.
    m_on_interrupt.notify_one();

    // If there is no thread running, we are done.
    if (arm_interface == nullptr) {
        return;
    }

    // Interrupt the CPU.
    arm_interface->SignalInterrupt(thread);
}

void PhysicalCore::ClearInterrupt() {
    std::scoped_lock lk{m_guard};
    m_is_interrupted = false;
}

} // namespace Kernel
