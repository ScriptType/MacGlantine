// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <utility>

#include "core/arm/arm_interface.h"
#include "common/scratch_buffer.h"
#include "core/arm/hypervisor/hv_gprof.h"
#include "core/memory.h"

namespace Kernel {
class KProcess;
}

namespace Core {

class System;

/**
 * Runs AArch64 application code natively on Apple silicon inside a Hypervisor.framework VM.
 *
 * Guest code runs at EL0 with the stage-1 tables of Hv::Vm. Every exception it takes goes to a
 * small EL1 stub that issues HVC, which exits to the host here: SVCs return to the kernel as with
 * the other backends, counter reads are emulated at the guest's frequency, and faults on pages the
 * GPU caches protect are resolved like fastmem's. Each host thread owns one vCPU.
 */
class ArmHypervisor final : public ArmInterface {
public:
    ArmHypervisor(System& system, Kernel::KProcess* process, std::size_t core_index);
    ~ArmHypervisor() override;

    Architecture GetArchitecture() const override {
        return Architecture::AArch64;
    }

    HaltReason RunThread(Kernel::KThread* thread) override;
    HaltReason StepThread(Kernel::KThread* thread) override;

    void ClearInstructionCache() override;
    void InvalidateCacheRange(u64 addr, std::size_t size) override;

    void GetContext(Kernel::Svc::ThreadContext& ctx) const override;
    void SetContext(const Kernel::Svc::ThreadContext& ctx) override;
    void SetTpidrroEl0(u64 value) override;

    void GetSvcArguments(std::span<uint64_t, 8> args) const override;
    void SetSvcArguments(std::span<const uint64_t, 8> args) override;
    u32 GetSvcNumber() const override;

    void SignalInterrupt(Kernel::KThread* thread) override;

protected:
    const Kernel::DebugWatchpoint* HaltedWatchpoint() const override {
        return nullptr;
    }
    void RewindBreakpointInstruction() override {}

private:
    struct Context {
        std::array<u64, 31> x{};
        u64 sp{};
        u64 pc{};
        u32 pstate{};
        std::array<u128, 32> v{};
        u32 fpcr{};
        u32 fpsr{};
        u64 tpidr_el0{};
        u64 tpidrro_el0{};
    };

    struct Vcpu;
    static Vcpu& ThreadVcpu();
    Vcpu& CurrentVcpu();
    static void FlushPageAtEntry(Vcpu& vcpu, u64 page);
    void WriteState(Vcpu& vcpu);
    void ReadState(Vcpu& vcpu) const;
    static void ReadRegisters(u64 id, Context& ctx);

    // The guest's registers (X, SP, TPIDR_EL0, V, FPCR, FPSR) stay in the vCPU
    // from one run to the next; the kernel reads X0-X7 of an SVC from it and writes back the ones
    // it changed. PC, PSTATE and TPIDRRO_EL0 always live in m_ctx.
    /// m_ctx holds the registers (else only m_live_vcpu does, see m_vcpu_valid).
    mutable bool m_ctx_valid{true};
    /// m_live_vcpu holds them, provided this interface still owns it (VcpuHoldsRegs).
    bool m_vcpu_valid{};
    /// X0-X7 of m_ctx match the vCPU while m_ctx is not valid (GetSvcArguments read them).
    mutable bool m_args_read{};
    bool m_tpidrro_dirty{}; ///< TPIDRRO_EL0 changed while the registers stay in the vCPU.
    bool m_keep_now{};      ///< This run leaves the registers in the vCPU.
    bool m_keep_allowed{};  ///< Multicore: one interface per host thread runs at a time.
    Vcpu* m_live_vcpu{};
    bool VcpuHoldsRegs() const;
    /// Reads the registers from the vCPU into m_ctx if only the vCPU has them (a context
    /// switch, the debugger, a backtrace).
    void SyncContext() const;
    /// RunThread's return: keeps the registers in the vCPU or reads them (single core).
    HaltReason LeaveRun(Vcpu& vcpu, HaltReason reason);
    /// Counter stub: a cancel at EL1 `pc` inside the counter answer of a counter read
    /// completes the read on the host (X0/X1 back from their spills, Rt = GetClockTicks); returns
    /// the guest's PC past the MRS and its NZCV.
    std::optional<std::pair<u64, u32>> CounterRollback(Vcpu& vcpu, u64 pc);
    /// EDEN_NX2_HV_REGS_CHECK=<n>: every n-th return also takes the old path's copy (all
    /// registers, kept up to date by the kernel's accesses as m_ctx used to be) and compares it
    /// with what the kernel reads and, at the next entry, with the whole vCPU.
    struct RegsCheck {
        bool armed{};
        Context shadow{};
    };
    mutable RegsCheck m_check{};
    u64 m_check_returns{};
    void CheckMismatch(const char* where, u32 reg, u64 expected, u64 actual) const;
    void CheckEntry(Vcpu& vcpu);
    /// EDEN_NX2_HV_COUNTER=check: GetClockTicks before the run a stub answer came from.
    u64 m_counter_floor{};
    enum class Resolution { Continue, Return };
    Resolution HandleLowerSync(Vcpu& vcpu, u64 esr, u64 far, u64 elr, u64 spsr, HaltReason& out);
    Resolution HandleDataAbort(Vcpu& vcpu, u64 esr, u64 far, u64 elr);
    /// A forced opening of `page` for the store at `pc` did nothing, because a rescued copy still counts the page.
    /// Warns once per page and session when the same one has waited over 2 s.
    void NoteLandingWait(u64 page, u64 pc);
    /// A fault on a page the provenance read census armed (Hv::Vm::ArmReadTrace).
    void RecordTracedAccess(Vcpu& vcpu, u64 esr, u64 far, u64 elr, u64 paddr, bool is_write);
    /// Precise-store fault on a cache-protected page: gives the page to the CPU when the GPU
    /// caches can do so without waiting. True if they did.
    /// Known window, older than this and made more frequent by it (the next GPU mark protects the
    /// page again every frame): Vm::MarkCached only kicks the running vCPUs (hv_vcpus_exit) and
    /// does not wait for them, so a vCPU may store through a stale writable TLB entry for a short
    /// while after the protection, unseen by the caches. Waiting for the kicks could deadlock
    /// (a kicked vCPU may wait for a cache lock its protector holds), so it is left as is.
    /// The api path (macOS 27) closes it: MarkCached completes an hv_vcpu_invalidate_tlb before it
    /// returns.
    bool TransferOwnership(u64 page, u64 page_paddr);
    /// Why the last TransferOwnership returned false.
    enum class TransferRefusal : u8 { None, Busy, Alias, Cache };
    TransferRefusal m_transfer_refusal{};
    /// m_transfer_refusal with the caches' reason, as a StoreRefusal code (perf accounting).
    u8 LastRefusal() const;
    /// TransferOwnership is for a read fault (noted as a CPU read), not a store.
    bool m_transfer_for_read{};
    /// The device page the last TransferOwnership that reached the caches asked them about.
    u64 m_transfer_device_page{};
    /// Read buffer wait: the page whose last ordered read was deferred, and how many times
    /// in a row.
    u64 m_deferred_page{~u64{0}};
    u32 m_deferred_rounds{};
    void EmulateSystemRegister(Vcpu& vcpu, u64 esr);
    /// An MTE instruction at pc (undefined on Apple Silicon), emulated with every tag 0. False
    /// if the instruction is not one.
    bool EmulateMemoryTagging(Vcpu& vcpu, u64 pc);
    /// EDEN_NX2_GUEST_PROF: records the registers and frame chain of a cancelled run.
    void TakeGuestSample(Vcpu& vcpu, u64 pc, u64 cpsr);

    System& m_system;
    Kernel::KProcess* m_process;
    std::size_t m_core_index;
    Kernel::KThread* m_thread{}; ///< The thread RunThread runs.

    mutable Context m_ctx{};
    u32 m_svc{};

    std::atomic<bool> m_break{};
    std::atomic<bool> m_running{};
    std::atomic<u64> m_running_vcpu{~u64{0}};

    // Exit statistics, logged every 10 seconds per core (EDEN_NX2_HYPERVISOR_STATS=1).
    struct Stats {
        u64 runs{}, svc{}, counter{}, data_abort{}, interrupt{}, cancel{}, vtimer{}, other{};
        u64 precise_stores{}, store_fallbacks{}, store_batches{}, batch_steps{}, transfers{};
        u64 store_runs{}, run_steps{};
        u64 regs_kept{}, regs_writes{}, regs_reads{}; ///< Entries without a full write (EDEN_NX2_
                                                       ///< HV_REGS), full writes, full reads
        u64 svc_returns{}, svc_ns{}; ///< SVC exit to the next run, same interface (host ns)
        u64 counter_rollbacks{};     ///< Cancels inside the counter answer (CounterRollback)
        u64 native_ns{};
        s64 window_start_ns{};
    };
    void CountAndReport(u64 run_ns);
    mutable Stats m_stats{};
    s64 m_svc_return_ns{}; ///< When RunThread last returned for an SVC (stats on), else 0.
    bool m_svc_switched{}; ///< A context was loaded since (the SVC return time skips it).
    bool m_stats_enabled{};

    bool m_prof{}; ///< EDEN_NX2_GUEST_PROF.
    Hv::Gprof::Cost m_prof_cost{}; ///< What the last exit was, for its host time.

    Common::ScratchBuffer<u32> m_alias_scratch;
    /// The area this core's last read fault flushed (Memory::ReadInvalidateNCE).
    Core::Memory::Memory::ReadFaultArea m_read_area;

    /// The store that waits for a rescued copy: its page and instruction, and the first and last request of the wait.
    u64 m_rescue_page{~u64{0}};
    u64 m_rescue_pc{};
    s64 m_rescue_since{};
    s64 m_rescue_last{};
    u32 m_rescue_row{}; ///< Requests of the wait so far (GateDiag::Key::ForcedLongRow)
    /// The instruction and page whose stale-TLB fault was retried last, the VM's TLB generation
    /// then, when (NowNs), and how often in a row. Any other exit ends the run (ResetStaleRetry).
    u64 m_last_stale_pc{~u64{0}};
    u64 m_last_stale_page{~u64{0}};
    u64 m_last_stale_generation{};
    s64 m_last_stale_ns{};
    u32 m_stale_repeats{};
    void ResetStaleRetry() {
        m_last_stale_pc = ~u64{0};
        m_last_stale_page = ~u64{0};
        m_stale_repeats = 0;
    }
};

} // namespace Core
