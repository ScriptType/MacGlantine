// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "common/cpu_features.h"
#include "common/host_memory.h"
#include "common/nx2_direct_hook.h"
#include "core/hardware_properties.h"

namespace Common {
struct PageTable;
}

namespace Core::Hv {

/// Set by the provenance read census around its arming pass: Memory::RasterizerArmReadTraps then
/// only arms the census traces (Vm::ArmReadTrace), not the read traps, and leaves the commit to
/// the census.
inline thread_local bool t_read_census_pass = false;

/// The calling host thread's vCPU. hv_vcpu_create binds a vCPU to the thread that creates it, one
/// per thread: a CPU core thread runs guest code on it (ArmHypervisor), any other thread that
/// changes mappings only invalidates guest TLB entries through it (the api path:
/// hv_vcpu_invalidate_tlb must be called by the owning thread, on a vCPU that is not running).
/// Destroyed when the thread exits.
struct HostVcpu {
    u64 id{};
    void* exit{}; ///< hv_vcpu_exit_t*
    bool created{};
    bool failed{};     ///< Creation failed; only a guest thread retries.
    bool runs_guest{}; ///< Adopted by ArmHypervisor::CurrentVcpu.
    bool helper_slot{}; ///< Holds one of the capped helper vCPU slots.
    u64 probe_ttbr0{}; ///< EDEN_NX2_HV_TLBI_VERIFY: the address space its registers are set for.
    u64 probe_tcr{};
    ~HostVcpu();
};
/// Creates it on first use (`guest`: for running guest code, retried after a failure); nullptr if
/// there is none.
HostVcpu* CurrentHostVcpu(bool guest = false);

/**
 * The process-wide virtual machine that application code runs in.
 *
 * Guest physical memory (the IPA space) holds the emulated DRAM at its Switch physical addresses
 * (DramMemoryMap::Base and up), backed by the DeviceMemory buffer, and a pool of host pages for
 * the stage-1 page tables and the EL1 exception stub. The stage-1 tables use a 4 KiB granule, so
 * guest pages map one to one regardless of the host's 16 KiB pages: they mirror the emulated
 * process page table, which Core::Memory reports here as it changes.
 */
class Vm {
public:
    static Vm& Get();

    /// Attaches the application page table: (re)creates the VM if needed, maps the DRAM backing
    /// and starts an empty set of stage-1 tables. Returns false if the VM can't be used.
    bool Attach(Common::PageTable& table, size_t address_space_bits, u8* backing,
                size_t backing_size);
    bool IsAttached(const Common::PageTable& table) const {
        return attached_table.load(std::memory_order_acquire) == &table;
    }
    /// The process of `table` is going away (finalized, or its load refused): if it is the
    /// attached one, the VM is no longer ready nor attached, so a later page table at the same
    /// address can't pass IsAttached before its own Attach. The VM itself stays for reuse.
    void Detach(const Common::PageTable& table);
    /// The lease domain (Common::Nx2Direct::g_lease_domain) while `table` is the attached, ready
    /// page table, else 0: both read together under the VM lock, so a caller never pairs another
    /// process's table with the current incarnation (DeviceMemoryManager::RegisterProcess).
    u64 LeaseDomainFor(const Common::PageTable& table) const;
    bool IsReady() const {
        return ready.load(std::memory_order_acquire);
    }

    // Mirror of the process page table. Addresses and sizes are 4 KiB aligned.
    void Map(u64 vaddr, u64 size, u64 paddr, Common::MemoryPermission perms);
    void Unmap(u64 vaddr, u64 size);
    void Protect(u64 vaddr, u64 size, Common::MemoryPermission perms);
    /// Pages the GPU caches track: writes (and reads, with reactive flushing) fault so the
    /// caches see them, as fastmem's protections do.
    void MarkCached(u64 vaddr, u64 size, bool cached, bool block_reads);
    // A held page can become readable, not writable, after an ordered read flush. A cache
    // acquisition during the flush invalidates its token even if the PTE did not change.
    u64 BeginHeldRead(u64 page) noexcept;
    void FinishHeldRead(u64 page, u64 physical, u64 token) noexcept;
    // Always perform the slow read, even without a hold. A deferred command has not yet
    // supplied its bytes: only an ordered completion can grant access.
    template <typename Flush, typename Grant>
    static void ReadAfterRefusal(u64 token, Flush&& flush, Grant&& grant) {
        if (flush() && token) {
            grant(token);
        }
    }
    static void HeldReadSelfTest();

    /// Provenance read census (EDEN_NX2_PROV): the next EL0 access of an armed page faults once
    /// (Readable/Writable exclude it), independent of the kernel permissions and the cache
    /// protections, which keep working underneath. Arms the mapped, readable, non-executable pages
    /// of the range while the epoch's budget lasts; returns how many were newly armed.
    /// CommitReadTraces then makes the running vCPUs drop their TLB entries.
    u64 ArmReadTrace(u64 vaddr, u64 size);
    void CommitReadTraces();
    /// Disarms the page holding vaddr; true if it was armed (one caller wins a race).
    /// `rearm`: the access was a write, which a retry cannot follow by a trap of the same page:
    /// the next epoch re-arms it first (counted as write-first), so reads between the write
    /// and the next present's census pass are not seen.
    bool ClearReadTrace(u64 vaddr, bool rearm = false);
    void ClearAllReadTraces();
    /// Starts an arming epoch: at most `budget` more pages are armed until the next one, the
    /// write-first pages of the last epoch first.
    void StartReadTraceEpoch(u64 budget);
    struct ReadTraceStats {
        u64 armed;       ///< Pages armed now.
        u64 budget_left; ///< Of the current epoch.
        u64 refused;     ///< Arms refused in the current epoch for lack of budget.
        u64 wfirst;      ///< Pages disarmed by a write (not a read) in the last epoch.
        u64 rearmed;     ///< Of those, re-armed at the start of the current epoch.
    };
    ReadTraceStats ReadTraceCounters() const;
    /// Host pointer to `size` bytes of emulated DRAM at physical address paddr, or nullptr.
    const u8* BackingPointer(u64 paddr, u64 size) const;

    struct PageState {
        bool mapped;
        bool readable;
        bool writable;
        bool executable;
        bool cached;
        bool traced; ///< Armed by ArmReadTrace.
        bool leased;            ///< Leased to the GPU (MarkLeased).
        bool lease_blocks_read; ///< The lease blocks reads too (mode 2), not only writes.
        u64 paddr;
    };
    PageState Query(u64 vaddr) const;
    [[nodiscard]] bool WriteProtected(u64 vaddr) const;
    /// Query after any mapping change in progress (a break-before-make in Map) finished.
    PageState QuerySettled(u64 vaddr) const;

    /// Makes host writes to guest code visible to instruction fetches.
    void SyncInstructionCache(u64 vaddr, u64 size);
    /// vCPUs invalidate their instruction caches before running again.
    void InvalidateAllCode() {
        code_generation.fetch_add(1, std::memory_order_acq_rel);
    }

    // Register values for the vCPUs.
    u64 Ttbr0() const {
        return ttbr0_ipa;
    }
    u64 Ttbr1() const {
        return ttbr1_ipa;
    }
    u64 Tcr() const;
    static constexpr u64 StubVa = 0xFFFF'FFFF'FFFF'F000ULL; ///< Vector table, then entry code.
    static constexpr u64 EntryFlushVa = StubVa + 0x800;    ///< TLB and I-cache flush, then ERET.
    static constexpr u64 EntryPlainVa = StubVa + 0x820;    ///< ERET.
    static constexpr u64 EntryFlushTlbVa = StubVa + 0x840; ///< TLB flush, then ERET.
    /// Invalidates the page X0 holds (VA >> 12) only, restores X0 from TPIDR_EL1, then ERET.
    static constexpr u64 EntryFlushPageVa = StubVa + 0x860;
    static constexpr u64 EntryFlushPageEndVa = StubVa + 0x878;
    /// EDEN_NX2_HV_TLBI_VERIFY probes at EL1 with EL0's permissions: LDTR (and STTR the same
    /// value) at X0, then HVC #0x20 if the access went through; a fault reaches vector 4.
    static constexpr u64 ProbeReadVa = StubVa + 0x880;
    static constexpr u64 ProbeWriteVa = StubVa + 0x8A0;
    /// Counter stub: vector 8 answers EL0 reads of CNTPCT_EL0 / CNTVCT_EL0 itself with
    /// CoreTiming::GetClockTicks' value (the guest counter computed from CNTVCT_EL0, which is
    /// mach_absolute_time with a zero vtimer offset), through one entry per Rt here; anything else
    /// still exits by HVC #8. A cancel inside completes the read on the host (CounterRollbackAt).
    static constexpr u64 CounterTableVa = StubVa + 0x900;
    static constexpr u64 CounterTableEndVa = StubVa + 0xD00;
    /// Its literals: the on flag, the ESR of a CNTVCT_EL0 read without Rt, the factor's low half.
    static constexpr u64 CounterLiteralVa = StubVa + 0xD00;
    /// EDEN_NX2_HV_COUNTER=check: the table entries exit by this HVC after writing Rt, so the
    /// host compares the value with GetClockTicks.
    static constexpr u32 CounterCheckImm = 0x21;
    /// EDEN_NX2_HV_COUNTER=check (diagnostic, default off), read once.
    static bool CounterCheckMode();
    /// Turns the stub's answer on or off (a literal it reads per trap; off: the HVC as before).
    /// Without the table (a counter factor of 2 or more) it stays off. The literal is
    /// the only state: every run's entry re-applies its wish, so a racing writer is corrected at
    /// the next entry.
    void SetCounterStub(bool on) {
        // The stub's factor is the one at Attach: a later SetGuestCNTFRQ keeps the exit.
        on = on && Common::g_wall_clock.GetGuestCNTFRQFactor() == counter_factor;
        if (counter_enable != nullptr &&
            __atomic_load_n(counter_enable, __ATOMIC_RELAXED) != (on ? 1U : 0U)) {
            __atomic_store_n(counter_enable, on ? 1 : 0, __ATOMIC_RELEASE);
        }
    }
    /// A cancel stopped a vCPU at EL1 `pc` while vector 8 handled `esr`. If that is a counter
    /// read inside the counter answer (which would return to EL0 without an exit), returns what
    /// the host needs to complete it instead: whether X0/X1 are in TPIDR_EL1/SP_EL1, and whether
    /// the ELR is already past the MRS.
    struct CounterRollback {
        bool restore_x01;
        bool elr_advanced;
    };
    static std::optional<CounterRollback> CounterRollbackAt(u64 pc, u64 esr);

    /// Bumped when mappings lose permissions: vCPUs flush their TLBs before running again.
    u64 TlbGeneration() const {
        return tlb_generation.load(std::memory_order_seq_cst);
    }
    u64 CodeGeneration() const {
        return code_generation.load(std::memory_order_acquire);
    }
    /// Permission losses made effective by hv_vcpu_invalidate_tlb instead of a generation bump
    /// (the api path): counts what the stale-entry retry guard and the flush-avoided
    /// counter would otherwise see as a generation.
    u64 TlbiRevocations() const {
        return tlbi_revocations.load(std::memory_order_acquire);
    }

    // Running vCPUs, so permission losses can make them flush.
    void SetRunning(size_t core, u64 vcpu);
    void ClearRunning(size_t core);

    /// Direct guest memory leases: guest writes to the pages fault
    /// while leased (the GPU writes them). Revoking only bumps the TLB generation;
    /// AcknowledgeRevocation then kicks and waits until no vCPU can still use a writable TLB
    /// entry from before (a lease counts only after it).
    /// `mode`: 0 lifts it, 1 blocks guest writes, 2 blocks every guest access.
    /// `expected_offset`: the DRAM backing offset the caller resolved vaddr to (consecutive for
    /// the range): an entry mapping another page is left alone (Common::Nx2Direct::
    /// NO_EXPECTED_BACKING: any page). Returns, for mode 1 or 2, the pages it did not protect:
    /// not ready (unattached), no valid entry (unmapped), another backing page (pa), a backing
    /// page other VAs map too (aliased); none of those is installed.
    /// `mode` may carry Common::Nx2Direct::LEASE_ADMIT (the alias check for every page).
    Common::Nx2Direct::LeaseMiss MarkLeased(
        u64 vaddr, u64 size, u8 mode,
        u64 expected_offset = Common::Nx2Direct::NO_EXPECTED_BACKING);
    void AcknowledgeRevocation();

    /// The vCPU of `core` is about to run guest code (SetInGuest(true) first) with its TLB
    /// matching generation `tlb`.
    void EnterGuest(size_t core, u64 tlb);
    void SetInGuest(size_t core, bool value) {
        in_guest[core].store(value, value ? std::memory_order_seq_cst : std::memory_order_release);
    }

private:
    Vm();

    bool CreateVm();
    u64* TableFor(u64 vaddr, bool create);
    u64 AllocateTable();
    u64* HostPointer(u64 ipa) const;
    static void StoreEntry(u64* entry, u64 value);
    static void GrantHeldRead(u64* entry, u64 physical, u64 token, u64 current);
    static u64 Descriptor(u64 paddr, u64 software);
    void Rebuild(u64* entry);
    /// Why vCPUs are kicked (the hv_kicks_* counters, in this order).
    enum class KickSource : u8 { Map, Unmap, Protect, Cached, Trace };
    void KickRunning(KickSource source);

    // The api path. Invalidate: hv_vcpu_invalidate_tlb on the calling thread's vCPU for
    // [begin, end) (page aligned; one last-level VA or range op, or all of it past 2^21 pages),
    // after the page table stores; true once no vCPU can use an entry from before. False: not
    // done (API turned off after a failed self-test, no vCPU, an error), the caller takes the kick path.
    /// `raw` (the self-test): also when the API was turned off, not counted as a revocation.
    bool Invalidate(u64 begin, u64 end, bool raw = false);
    bool InvalidateAll() {
        return Invalidate(0, ~u64{0xFFF});
    }
    /// Under `mutex`, right after the stores of a permission loss on [begin, end) (so no other
    /// caller sees the new entries before the TLB matches them): Invalidate in api mode. True if
    /// done; if it failed, the generation is bumped here already; RevokeFinish kicks.
    bool RevokeLocked(u64 begin, u64 end, KickSource source);
    /// After the lock: `done` counts and verifies, else the generation bump and kick.
    void RevokeFinish(bool done, u64 begin, u64 end, KickSource source);
    /// MarkLeased's api-mode revocations since the last AcknowledgeRevocation, invalidated by it
    /// (one flusher at a time, so a published count covers every revocation up to it).
    void FlushLeaseRevocations();
    std::mutex lease_flush_mutex;
    /// EDEN_NX2_HV_TLBI_VERIFY: probes up to 8 pages of [begin, end) on this thread's vCPU (not a
    /// guest core's) for the access their entries deny now; `control`: before the invalidation.
    void VerifyRevoked(u64 begin, u64 end, bool control);
    void VerifyRevokedLocked(u64 begin, u64 end, bool control);
    /// Under `mutex`: 1 the access went through, 0 it faulted, -1 inconclusive.
    int ProbeLocked(HostVcpu& vcpu, u64 page, bool write);
    /// Under `mutex`, on a non-guest thread's vCPU: makes a stale entry on the scratch page
    /// (writable entry cached by a probe, then read-only without invalidation), probes it (must go
    /// through), invalidates it with the API and probes again (must fault). 1 passed, 0 the API
    /// call left the stale entry, -1 inconclusive.
    int SelfTestLocked(HostVcpu& vcpu);
    /// The attachment whose api-mode self-test ran to a result (the api path runs it once
    /// per attach on the first non-guest revoking thread; a failure turns the API off; 8
    /// inconclusive runs give up).
    u64 selftest_incarnation{};
    u32 selftest_tries{}; ///< Inconclusive runs this attach (given up after 8).
    std::atomic<u64> tlbi_revocations{};
    // Under `mutex`: pages MarkLeased revoked in api mode and not yet invalidated, and their count.
    u64 lease_lo{~u64{0}};
    u64 lease_hi{};
    u64 lease_revoked{};
    std::atomic<u64> lease_revoked_seq{}; ///< lease_revoked, readable without the lock
    std::atomic<u64> lease_flushed_seq{}; ///< revocations up to it are invalidated
    // Under `mutex`: pages armed by ArmReadTrace since the last commit.
    u64 trace_lo{~u64{0}};
    u64 trace_hi{};

    mutable std::mutex mutex;
    [[gnu::noinline]] void NoteReadArm(u64 begin, u64 end, bool cached, bool block) noexcept;
    std::array<u64, 4096> read_arms{}; // under mutex; collisions only retry an ordered read
    std::atomic<bool> ready{};
    bool vm_created{};
    std::atomic<Common::PageTable*> attached_table{};
    /// Attachments made (Common::Nx2Direct::g_lease_domain of the current one), under `mutex`.
    u64 attach_incarnation{};
    /// Publishes g_lease_domain as a seqlock write of the device mapping generation
    /// (Common::Nx2Direct::SetLeaseDomain). Under `mutex`.
    void SetLeaseDomain(u64 domain);
    size_t as_bits{};
    u32 ipa_bits{36};

    u8* mapped_backing{};
    size_t mapped_backing_size{};

    /// Counter stub: writes vector 8's counter path, the table and its literals into the
    /// stub (off until SetCounterStub). Attach, before the stub's I-cache maintenance.
    void WriteCounterStub(u32* stub);
    u64* counter_enable{}; ///< The on literal in the stub page, null without the table.
    Common::WallClock::FactorType counter_factor{}; ///< The factor the table computes with.

    // Page-table pool: host memory mapped at PoolIpa.
    u8* pool{};
    size_t pool_used{};
    bool pool_exhausted_logged{}; ///< AllocateTable reported the pool full (this attach)
    u64 ttbr0_ipa{};
    u64 ttbr1_ipa{};
    /// Self-test scratch (api, ab or verify configured): a pool page below the stub (TTBR1), its
    /// level 3 entry EL0 read/write only during a self-test, else invalid.
    u64* verify_scratch_entry{};
    u64 verify_scratch_desc{};
    static constexpr u64 VerifyScratchVa = StubVa - 0x1000;

    std::atomic<u64> tlb_generation{1};
    std::atomic<u64> code_generation{1};
    /// A per-core slot on its own 128-byte cache line (Apple's line size): AcknowledgeRevocation
    /// polls one core's slots while the other vCPUs store theirs (no false sharing).
    template <typename T>
    struct alignas(128) CoreSlot : T {
        using T::operator=;
    };
    static_assert(sizeof(CoreSlot<std::atomic<u64>>) == 128 &&
                  alignof(CoreSlot<std::atomic<u64>>) == 128);
    static_assert(sizeof(CoreSlot<std::atomic<bool>>) == 128 &&
                  alignof(CoreSlot<std::atomic<bool>>) == 128);
    std::array<CoreSlot<std::atomic<u64>>, Core::Hardware::NUM_CPU_CORES> running{};
    std::array<CoreSlot<std::atomic<bool>>, Core::Hardware::NUM_CPU_CORES> in_guest{};
    std::array<CoreSlot<std::atomic<u64>>, Core::Hardware::NUM_CPU_CORES> entered_tlb{};

    // Read census traces, under `mutex`.
    std::unordered_set<u64> traced_pages;
    std::vector<u64> rearm_pages; ///< Disarmed by a write since the epoch started.
    u64 trace_budget{};
    u64 trace_refused{};
    u64 trace_wfirst{};
    u64 trace_rearmed{};
    bool trace_uncommitted{};

    /// Under `mutex`: arms one page if it qualifies and the budget lasts.
    bool ArmPageLocked(u64 page);
};

} // namespace Core::Hv
