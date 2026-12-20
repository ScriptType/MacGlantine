// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

#include <Hypervisor/Hypervisor.h>
#include <libkern/OSCacheControl.h>
#include <sys/mman.h>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/cpu_features.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_env.h"
#include "core/arm/hypervisor/hv_vm.h"
#include "core/device_memory.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_perf_counters.h"

namespace Core::Hv {

namespace {

constexpr u64 PageSize = 0x1000;
constexpr u64 PageMask = PageSize - 1;
constexpr u64 HostPageSize = 0x4000;

// IPA layout: emulated DRAM at its physical addresses, the table pool above it.
constexpr u64 PoolIpa = 0x8'0000'0000ULL; // 32 GiB
constexpr size_t PoolSize = 512ULL << 20;

// Descriptor fields (4 KiB granule).
constexpr u64 DescValid = 0b11;          // table (levels 0-2) or page (level 3)
constexpr u64 DescAddressMask = 0x0000'FFFF'FFFF'F000ULL;
constexpr u64 DescApShift = 6;
constexpr u64 DescShInner = 0b11ULL << 8;
constexpr u64 DescAf = 1ULL << 10;
constexpr u64 DescPxn = 1ULL << 53;
constexpr u64 DescUxn = 1ULL << 54;
// Software bits (ignored by the MMU): the kernel's permissions and the GPU-cache protections, so
// the effective permissions can be recomputed when either changes.
constexpr u64 SwRead = 1ULL << 55;
constexpr u64 SwWrite = 1ULL << 56;
constexpr u64 SwExecute = 1ULL << 57;
constexpr u64 SwCachedNoWrite = 1ULL << 58;
constexpr u64 SwCachedNoRead = 1ULL << 59;
// The provenance read census (EDEN_NX2_PROV) traps the next EL0 access of the page, independent
// of the kernel's permissions and the cache protections (ArmReadTrace).
constexpr u64 SwTraceRead = 1ULL << 60;
// Direct guest memory (direct storage buffers): GPU work in flight reads the page (no guest
// writes) or writes it (no guest access); the fault waits for that work (MarkLeased).
constexpr u64 SwLeaseNoWrite = 1ULL << 61;
constexpr u64 SwLeaseNoRead = 1ULL << 62;
constexpr u64 SwMask = SwRead | SwWrite | SwExecute | SwCachedNoWrite | SwCachedNoRead |
                       SwTraceRead | SwLeaseNoWrite | SwLeaseNoRead;

// The access a descriptor grants EL0, from its software bits (Descriptor derives AP from them).
constexpr bool Readable(u64 desc) {
    return (desc & SwRead) && !(desc & SwCachedNoRead) && !(desc & SwTraceRead) &&
           !(desc & SwLeaseNoRead);
}
constexpr bool Writable(u64 desc) {
    return Readable(desc) && (desc & SwWrite) && !(desc & SwCachedNoWrite) &&
           !(desc & SwLeaseNoWrite);
}

u64 SoftwareFor(Common::MemoryPermission perms) {
    u64 sw = 0;
    if (True(perms & Common::MemoryPermission::Read)) sw |= SwRead;
    if (True(perms & Common::MemoryPermission::Write)) sw |= SwWrite;
    if (True(perms & Common::MemoryPermission::Execute)) sw |= SwExecute;
    return sw;
}

// Exception stub instructions.
constexpr u32 InsnHvc(u32 imm) {
    return 0xD4000002U | (imm << 5);
}
constexpr u32 InsnBranchSelf = 0x14000000U;
constexpr u32 InsnTlbiVmalle1is = 0xD508831FU;
constexpr u32 InsnDsbIsh = 0xD5033B9FU;
constexpr u32 InsnIcIalluis = 0xD508711FU;
constexpr u32 InsnIsb = 0xD5033FDFU;
constexpr u32 InsnEret = 0xD69F03E0U;
constexpr u32 InsnTlbiVaale1isX0 = 0xD50883E0U;
constexpr u32 InsnMrsX0Tpidr1 = 0xD538D080U;
constexpr u32 InsnLdtrX1X0 = 0xF8400801U;
constexpr u32 InsnSttrX1X0 = 0xF8000801U;
constexpr u32 ProbeHitImm = 0x20;

// Counter stub instructions (Vm::WriteCounterStub). `from` and `to` are stub offsets.
constexpr u32 InsnMsrTpidr1(u32 rt) {
    return 0xD518D080U | rt;
}
constexpr u32 InsnMrsTpidr1(u32 rt) {
    return 0xD538D080U | rt;
}
constexpr u32 InsnMovSpX1 = 0x9100003FU;   // mov sp, x1
constexpr u32 InsnMovX1Sp = 0x910003E1U;   // mov x1, sp
constexpr u32 InsnMrsX0Esr = 0xD5385200U;  // mrs x0, esr_el1
constexpr u32 InsnAndX0NoRt = 0x9276E800U; // and x0, x0, #~0x3E0 (the ESR without Rt)
constexpr u32 InsnEorX0X0X1 = 0xCA010000U;
constexpr u32 InsnCmpX0PctOp2 = 0xF141801FU; // cmp x0, #0x60, lsl #12: CNTPCT's op2 ^ CNTVCT's
constexpr u32 InsnMrsX1Elr = 0xD5384021U;
constexpr u32 InsnAddX1X1Four = 0x91001021U;
constexpr u32 InsnMsrElrX1 = 0xD5184021U;
constexpr u32 InsnUbfxX0Rt = 0xD3452400U;      // ubfx x0, x0, #5, #5
constexpr u32 InsnAddX1X1X0Lsl5 = 0x8B001421U; // add x1, x1, x0, lsl #5
constexpr u32 InsnBrX1 = 0xD61F0020U;
constexpr u32 InsnMrsCntvct(u32 rt) {
    return 0xD53BE040U | rt;
}
constexpr u32 InsnUmulh(u32 rd, u32 rn, u32 rm) {
    return 0x9BC07C00U | (rm << 16) | (rn << 5) | rd;
}
constexpr u32 InsnAdd(u32 rd, u32 rn, u32 rm) {
    return 0x8B000000U | (rm << 16) | (rn << 5) | rd;
}
constexpr u32 InsnMov(u32 rd, u32 rm) {
    return 0xAA0003E0U | (rm << 16) | rd;
}
constexpr u32 Imm19(u64 from, u64 to) {
    return static_cast<u32>(((static_cast<s64>(to) - static_cast<s64>(from)) >> 2) & 0x7FFFF) << 5;
}
constexpr u32 InsnLdrLiteral(u32 rt, u64 from, u64 to) {
    return 0x58000000U | Imm19(from, to) | rt;
}
constexpr u32 InsnCbz(u32 rt, u64 from, u64 to) {
    return 0xB4000000U | Imm19(from, to) | rt;
}
constexpr u32 InsnBne(u64 from, u64 to) {
    return 0x54000001U | Imm19(from, to);
}
constexpr u32 InsnAdr(u32 rd, u64 from, u64 to) {
    const u64 offset = to - from;
    return 0x10000000U | static_cast<u32>((offset & 3) << 29) | Imm19(from, to) | rd;
}
/// ESR_EL1 of an EL0 MRS of CNTVCT_EL0 trapped to EL1, Rt 0: EC 0x18, IL, op0 3, op2 2, op1 3,
/// CRn 14, CRm 0, read.
constexpr u64 EsrCntvctRead = 0x6234F801ULL;
// Vector 4 (current EL, SP_ELx, synchronous): the probe's access faulted.
constexpr u32 ProbeFaultImm = 4;

// hv_tlbi_op_t (macOS 27): last-level forms, all ASIDs; the full one.
constexpr u16 TlbiVaale1is = 0x1F;
constexpr u16 TlbiRvaale1is = 0x17;
constexpr u16 TlbiVmalle1is = 0x18;
constexpr u64 TlbiRangeMaxPages = 1ULL << 21;

// The TLBI range operand for a 4 KiB granule, as XNU's generate_rtlbi_param
// (osfmk/arm64/tlb.h): TG 01, SCALE and NUM such that (NUM + 1) * 2^(5 * SCALE + 1) pages from
// BaseADDR (VA >> 12) cover `pages` (2 to 2^21), no level hint.
u64 TlbiRangeOperand(u64 va, u64 pages) {
    ASSERT(pages >= 2 && pages <= TlbiRangeMaxPages);
    const u32 order = 63 - static_cast<u32>(std::countl_zero(pages - 1));
    const u32 scale = ((order != 0 ? order : 1) - 1) / 5;
    const u64 granule = 1ULL << (5 * scale + 1);
    const u64 num = (pages + granule - 1) / granule - 1;
    return (1ULL << 46) | (u64{scale} << 44) | (num << 39) | ((va >> 12) & ((1ULL << 37) - 1));
}

/// EDEN_NX2_HV_TLBI_VERIFY=1|control (default off): 1 probes revoked pages after each api-mode
/// invalidation (Vm::VerifyRevoked); control also probes every 16th MarkCached revocation before
/// its invalidation, which shows the probe sees stale entries at all.
enum class TlbiVerify : u8 { Off, On, Control };
const TlbiVerify tlbi_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_HV_TLBI_VERIFY");
    const std::string_view text{value != nullptr ? value : ""};
    if (text == "1") {
        return TlbiVerify::On;
    }
    if (text == "control") {
        return TlbiVerify::Control;
    }
    if (!text.empty() && !Common::Nx2EnvOff(value)) {
        LOG_WARNING(Config, "EDEN_NX2_HV_TLBI_VERIFY={}: not 0, 1 or control, taken as off", text);
    }
    return TlbiVerify::Off;
}();

// The api path inside KickDeferScopes: the pages this thread's MarkCached calls revoked since the
// scope opened (one covering invalidation at its end), and whether a kick-path re-protect owes the
// old kick.
thread_local u64 t_owed_lo = ~u64{0};
thread_local u64 t_owed_hi = 0;
thread_local bool t_owed_kick = false;

u32 IpsFor(u32 bits) {
    if (bits <= 32) return 0;
    if (bits <= 36) return 1;
    if (bits <= 40) return 2;
    if (bits <= 42) return 3;
    if (bits <= 44) return 4;
    return 5;
}

} // namespace

namespace {
/// vCPUs of threads that never run guest code: capped so the guest cores always get theirs.
std::atomic<u32> g_helper_vcpus{};
u32 HelperVcpuCap() {
    static const u32 cap = [] {
        u32 max = 0;
        hv_vm_get_max_vcpu_count(&max);
        const u32 reserved = Core::Hardware::NUM_CPU_CORES + 4;
        return max > reserved ? std::min<u32>(max - reserved, 16) : 0;
    }();
    return cap;
}
} // Anonymous namespace

HostVcpu::~HostVcpu() {
    if (created) {
        hv_vcpu_destroy(static_cast<hv_vcpu_t>(id));
        if (helper_slot) {
            g_helper_vcpus.fetch_sub(1, std::memory_order_relaxed);
        }
        created = false;
        failed = true;
    }
}

HostVcpu* CurrentHostVcpu(bool guest) {
    static thread_local HostVcpu tls_host_vcpu;
    HostVcpu& vcpu = *Common::FiberSafeTls([] { return &tls_host_vcpu; });
    if (!vcpu.created && (guest || !vcpu.failed)) {
        if (!guest && g_helper_vcpus.fetch_add(1, std::memory_order_relaxed) >= HelperVcpuCap()) {
            g_helper_vcpus.fetch_sub(1, std::memory_order_relaxed);
            vcpu.failed = true;
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_WARNING(Core_ARM, "Hypervisor: helper vCPU cap ({}) reached, this thread's "
                                      "revocations kick", HelperVcpuCap());
            }
            return nullptr;
        }
        hv_vcpu_t id{};
        hv_vcpu_exit_t* exit{};
        const hv_return_t result = hv_vcpu_create(&id, &exit, nullptr);
        if (result != HV_SUCCESS) {
            if (!guest) {
                g_helper_vcpus.fetch_sub(1, std::memory_order_relaxed);
            }
            vcpu.failed = true;
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_ERROR(Core_ARM, "Hypervisor: hv_vcpu_create for a host thread failed ({:#x})",
                          static_cast<u32>(result));
            }
            return nullptr;
        }
        vcpu.id = id;
        vcpu.exit = exit;
        vcpu.created = true;
        vcpu.helper_slot = !guest;
    }
    if (guest && vcpu.created && !vcpu.runs_guest) {
        // Adopted to run guest code: its helper slot (if it had one) goes back.
        vcpu.runs_guest = true;
        if (std::exchange(vcpu.helper_slot, false)) {
            g_helper_vcpus.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    return vcpu.created ? &vcpu : nullptr;
}

Vm::Vm() {
    for (auto& slot : running) {
        slot.store(~u64{0}, std::memory_order_relaxed);
    }
    // The api path (hv_vcpu_invalidate_tlb, macOS 27, the minimum).
    VideoCommon::Nx2Perf::hv_tlbi_api.store(true, std::memory_order_relaxed);
    VideoCommon::Nx2Perf::hv_tlbi_usable.store(true, std::memory_order_relaxed);
    // The api path, a KickDeferScope's end: one invalidation over the pages its api-mode
    // re-protects revoked, and the kick a kick-mode one (an A/B phase change) owes.
    Common::Nx2Direct::g_kick_owed = [] {
        auto& vm = Get();
        if (t_owed_lo < t_owed_hi) {
            // Api debt: its pages have no bump.
            const u64 lo = std::exchange(t_owed_lo, ~u64{0});
            const u64 hi = std::exchange(t_owed_hi, 0);
            if (tlbi_verify == TlbiVerify::Control) {
                static std::atomic<u32> control{};
                if ((control.fetch_add(1, std::memory_order_relaxed) & 15) == 0) {
                    vm.VerifyRevoked(lo, hi, true);
                }
            }
            vm.RevokeFinish(vm.Invalidate(lo, hi), lo, hi, KickSource::Cached);
        }
        if (std::exchange(t_owed_kick, false)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::LcKickBatched);
            vm.KickRunning(KickSource::Cached);
        }
        // EDEN_NX2_COH: the revocation is in effect, so the write epochs of the pages this
        // thread protected again meanwhile close
        VideoCommon::Coh::CloseDeferred();
        // EDEN_NX2_COH_HOLD: ... and the holds this thread set under its debt are certified
        VideoCommon::CohHold::CertifyOwed();
    };
    // Another thread owes one: its range is unknown here, so everything (api) or a kick.
    Common::Nx2Direct::g_kick_cross = [] {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::LcKickCross);
        auto& vm = Get();
        if (VideoCommon::Nx2Perf::hv_tlbi_usable.load(std::memory_order_relaxed) &&
            vm.InvalidateAll()) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvTlbiCross);
            return;
        }
        // An api-mode owed range has no bump yet.
        vm.tlb_generation.fetch_add(1, std::memory_order_acq_rel);
        vm.KickRunning(KickSource::Cached);
    };
}

Vm& Vm::Get() {
    static Vm vm;
    return vm;
}

bool Vm::CreateVm() {
    if (vm_created) {
        return true;
    }
    hv_vm_config_t config = hv_vm_config_create();
    uint32_t max_ipa = 0;
    if (hv_vm_config_get_max_ipa_size(&max_ipa) == HV_SUCCESS && max_ipa >= 36) {
        ipa_bits = std::min<uint32_t>(max_ipa, 40);
        hv_vm_config_set_ipa_size(config, ipa_bits);
    }
    const hv_return_t result = hv_vm_create(config);
    os_release(config);
    if (result != HV_SUCCESS) {
        // Only a warning: a build without the entitlement just runs Dynarmic.
        LOG_WARNING(Core_ARM,
                    "Hypervisor: hv_vm_create failed ({:#x}), no "
                    "com.apple.security.hypervisor entitlement?; running Dynarmic",
                    static_cast<u32>(result));
        return false;
    }

    // Only one VM can exist per process: a failed setup destroys it, so the next attempt can
    // create it again instead of finding it alive with vm_created false.
    const auto fail = [this] {
        hv_vm_destroy();
        if (pool != nullptr) {
            munmap(pool, PoolSize);
            pool = nullptr;
        }
        return false;
    };
    pool = static_cast<u8*>(
        mmap(nullptr, PoolSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (pool == MAP_FAILED) {
        pool = nullptr;
        LOG_CRITICAL(Core_ARM, "Hypervisor: page table pool allocation failed");
        return fail();
    }
    if (hv_vm_map(pool, PoolIpa, PoolSize, HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC) !=
        HV_SUCCESS) {
        LOG_CRITICAL(Core_ARM, "Hypervisor: mapping the page table pool failed");
        return fail();
    }
    vm_created = true;
    LOG_INFO(Core_ARM, "Hypervisor: VM created, {}-bit guest physical addresses", ipa_bits);
    return true;
}

void Vm::Detach(const Common::PageTable& table) {
    std::scoped_lock lk{mutex};
    if (attached_table.load(std::memory_order_relaxed) != &table) {
        return;
    }
    ready.store(false, std::memory_order_release);
    // No lease protects the process's pages any more: direct windows stop reaching them
    // (DeviceMemoryManager::HostSpan compares the registration's incarnation; the generation
    // bump makes the memos look again).
    SetLeaseDomain(0);
    attached_table.store(nullptr, std::memory_order_release);
    LOG_INFO(Core_ARM, "Hypervisor: detached the application address space");
}

void Vm::SetLeaseDomain(u64 domain) {
    Common::Nx2Direct::SetLeaseDomain(domain);
}

u64 Vm::LeaseDomainFor(const Common::PageTable& table) const {
    std::scoped_lock lk{mutex};
    if (attached_table.load(std::memory_order_relaxed) != &table ||
        !ready.load(std::memory_order_relaxed)) {
        return 0;
    }
    return attach_incarnation;
}

bool Vm::Attach(Common::PageTable& table, size_t address_space_bits, u8* backing,
                size_t backing_size) {
    std::scoped_lock lk{mutex};
    ready.store(false, std::memory_order_release);
    SetLeaseDomain(0);
    attached_table.store(nullptr, std::memory_order_release);

    if (address_space_bits > 48 || address_space_bits < 32) {
        LOG_ERROR(Core_ARM, "Hypervisor: unsupported {}-bit address space", address_space_bits);
        return false;
    }
    if (!CreateVm()) {
        return false;
    }

    // Guest DRAM. The VM outlives emulation sessions, but DeviceMemory can be recreated between
    // them, possibly at the same address (ReinitializeIfNecessary), so every attach maps the
    // current backing again instead of trusting an equal pointer and size.
    backing_size = Common::AlignDown(backing_size, HostPageSize);
    if (mapped_backing != nullptr) {
        if (const hv_return_t unmapped = hv_vm_unmap(DramMemoryMap::Base, mapped_backing_size);
            unmapped != HV_SUCCESS) {
            LOG_ERROR(Core_ARM, "Hypervisor: unmapping the previous guest DRAM failed ({:#x})",
                      static_cast<u32>(unmapped));
        }
        mapped_backing = nullptr;
        mapped_backing_size = 0;
    }
    const hv_return_t result = hv_vm_map(backing, DramMemoryMap::Base, backing_size,
                                         HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC);
    if (result != HV_SUCCESS) {
        LOG_CRITICAL(Core_ARM, "Hypervisor: mapping {:#x} bytes of guest DRAM failed ({:#x})",
                     backing_size, static_cast<u32>(result));
        return false;
    }
    mapped_backing = backing;
    mapped_backing_size = backing_size;

    // Fresh tables: page 0 is the stub, then the TTBR0 root and the TTBR1 tables.
    std::memset(pool, 0, pool_used);
    pool_used = 0;
    pool_exhausted_logged = false;
    traced_pages.clear();
    rearm_pages.clear();
    const u64 stub_ipa = AllocateTable();
    ttbr0_ipa = AllocateTable();
    ttbr1_ipa = AllocateTable();
    as_bits = address_space_bits;

    // TTBR1 (T1SZ = 25, starting at level 1) maps only the stub page, at the top of the address
    // space: EL1 read/execute, never EL0.
    {
        u64* l1 = HostPointer(ttbr1_ipa);
        const u64 l2_ipa = AllocateTable();
        const u64 l3_ipa = AllocateTable();
        l1[511] = l2_ipa | DescValid;
        HostPointer(l2_ipa)[511] = l3_ipa | DescValid;
        HostPointer(l3_ipa)[511] = (stub_ipa & DescAddressMask) | DescValid | (0b10ULL << DescApShift) |
                                   DescShInner | DescAf | DescUxn;
        verify_scratch_entry = nullptr;
        const bool self_test =
            tlbi_verify != TlbiVerify::Off || VideoCommon::Nx2Perf::HvTlbiRequested();
        if (const u64 scratch_ipa = self_test ? AllocateTable() : 0; scratch_ipa != 0) {
            verify_scratch_entry = &HostPointer(l3_ipa)[510];
            verify_scratch_desc = (scratch_ipa & DescAddressMask) | DescValid |
                                  (0b01ULL << DescApShift) | DescShInner | DescAf | DescUxn |
                                  DescPxn;
            *verify_scratch_entry = 0; // valid only during a self-test
        }
    }

    // The stub: vectors that hand every exception to the host, then the entry sequences.
    u32* stub = reinterpret_cast<u32*>(HostPointer(stub_ipa));
    for (u32 vector = 0; vector < 16; ++vector) {
        stub[vector * 0x20] = InsnHvc(vector);
        stub[vector * 0x20 + 1] = InsnBranchSelf;
    }
    // The leading DSB ISH completes this PE's earlier memory accesses before the invalidation.
    // It orders nothing on other threads: their table writes are made visible to this vCPU by
    // the release/acquire on tlb_generation that decided this entry flushes.
    const std::array<u32, 7> flush{InsnDsbIsh,    InsnTlbiVmalle1is, InsnDsbIsh, InsnIcIalluis,
                                   InsnDsbIsh,    InsnIsb,           InsnEret};
    static_assert(sizeof(flush) <= EntryPlainVa - EntryFlushVa);
    std::memcpy(&stub[(EntryFlushVa - StubVa) / 4], flush.data(), sizeof(flush));
    stub[(EntryPlainVa - StubVa) / 4] = InsnEret;
    const std::array<u32, 5> flush_tlb{InsnDsbIsh, InsnTlbiVmalle1is, InsnDsbIsh, InsnIsb,
                                       InsnEret};
    std::memcpy(&stub[(EntryFlushTlbVa - StubVa) / 4], flush_tlb.data(), sizeof(flush_tlb));
    // One page, for the vCPU's own stale entry (the api path): the host put the operand in
    // X0 and the guest's X0 in TPIDR_EL1. Broadcast, as the host thread may have moved cores.
    const std::array<u32, 6> flush_page{InsnDsbIsh, InsnTlbiVaale1isX0, InsnMrsX0Tpidr1,
                                        InsnDsbIsh, InsnIsb,            InsnEret};
    static_assert(sizeof(flush_page) == EntryFlushPageEndVa - EntryFlushPageVa);
    std::memcpy(&stub[(EntryFlushPageVa - StubVa) / 4], flush_page.data(), sizeof(flush_page));
    const std::array<u32, 2> probe_read{InsnLdtrX1X0, InsnHvc(ProbeHitImm)};
    const std::array<u32, 3> probe_write{InsnLdtrX1X0, InsnSttrX1X0, InsnHvc(ProbeHitImm)};
    std::memcpy(&stub[(ProbeReadVa - StubVa) / 4], probe_read.data(), sizeof(probe_read));
    std::memcpy(&stub[(ProbeWriteVa - StubVa) / 4], probe_write.data(), sizeof(probe_write));
    WriteCounterStub(stub);
    sys_icache_invalidate(stub, PageSize);
    // Nothing owed to the last tables (the generation bump below flushes every vCPU).
    lease_lo = ~u64{0};
    lease_hi = 0;
    lease_flushed_seq.store(lease_revoked, std::memory_order_release);
    trace_lo = ~u64{0};
    trace_hi = 0;
    selftest_tries = 0;

    // The new incarnation before the table: a reader that sees this table attached never pairs it
    // with the last one's incarnation.
    SetLeaseDomain(++attach_incarnation);
    attached_table.store(&table, std::memory_order_release);
    tlb_generation.fetch_add(1, std::memory_order_acq_rel);
    code_generation.fetch_add(1, std::memory_order_acq_rel);
    ready.store(true, std::memory_order_release);
    LOG_INFO(Core_ARM, "Hypervisor: attached a {}-bit address space, {:#x} bytes of DRAM",
             address_space_bits, backing_size);
    return true;
}

bool Vm::CounterCheckMode() {
    static const bool check = [] {
        const char* const value = std::getenv("EDEN_NX2_HV_COUNTER");
        return value != nullptr && std::string_view{value} == "check";
    }();
    return check;
}

namespace {
// Vector 8's counter path (Vm::WriteCounterStub): instruction indices.
constexpr u64 CounterVector = 8 * 0x80; // lower EL, AArch64, synchronous
constexpr u32 CounterSavedIndex = 2;    // X0 in TPIDR_EL1 and X1 in SP_EL1 from here
constexpr u32 CounterPathIndex = 11;    // a counter read
constexpr u32 CounterElrIndex = 14;     // ELR_EL1 is past the MRS from here (table included)
constexpr u32 CounterFallbackIndex = 19;
} // namespace

std::optional<Vm::CounterRollback> Vm::CounterRollbackAt(u64 pc, u64 esr) {
    const u64 offset = pc - StubVa;
    const bool in_table = pc >= CounterTableVa && pc < CounterTableEndVa;
    if (!in_table && (offset < CounterVector || offset >= CounterVector + 0x80)) {
        return std::nullopt;
    }
    const u64 op = (esr & ~u64{0x3E0}) ^ EsrCntvctRead;
    if (op != 0 && op != 0x60000) {
        return std::nullopt; // not a counter read: the vector exits by HVC #8 right away
    }
    const u64 index = in_table ? CounterElrIndex : (offset - CounterVector) / 4;
    return CounterRollback{
        .restore_x01 = index >= CounterSavedIndex,
        .elr_advanced = index >= CounterElrIndex && index < CounterFallbackIndex,
    };
}

void Vm::WriteCounterStub(u32* stub) {
    counter_enable = nullptr;
    const bool check = CounterCheckMode();
    // GetCNTPCT: (mach_absolute_time * factor) >> 64, factor = (guest frequency << 64) / host
    // frequency: count * hi + umulh(count, lo). hi is 1 at 31.25 MHz, 0 at 19.2 MHz (24 MHz host).
    const auto factor = Common::g_wall_clock.GetGuestCNTFRQFactor();
    const u64 hi = static_cast<u64>(factor >> 64);
    const u64 lo = static_cast<u64>(factor);
    if (hi > 1) {
        LOG_WARNING(Core_ARM, "Hypervisor: guest counter factor {}.x, counter reads keep exiting",
                    hi);
        return;
    }
    const u32 tail = check ? InsnHvc(CounterCheckImm) : InsnEret;
    constexpr u64 Vector = CounterVector;
    constexpr u64 Table = CounterTableVa - StubVa;
    constexpr u64 Literals = CounterLiteralVa - StubVa;
    constexpr u64 LitOn = Literals;
    constexpr u64 LitEsr = Literals + 8;
    constexpr u64 LitLo = Literals + 16;
    u64* const literals = reinterpret_cast<u64*>(reinterpret_cast<u8*>(stub) + Literals);
    literals[0] = 0;
    literals[1] = EsrCntvctRead;
    literals[2] = lo;
    counter_enable = &literals[0];
    counter_factor = factor;

    // The guest's X0 and X1 go to TPIDR_EL1 and SP_EL1 (nothing else uses SP_EL1; TPIDR_EL1 only
    // inside the one-page entry). Off, or not an MRS of CNTPCT/CNTVCT: restore them, HVC #8.
    constexpr u64 Counter = Vector + CounterPathIndex * 4;
    constexpr u64 Fallback = Vector + CounterFallbackIndex * 4;
    const auto at = [](u32 index) { return Vector + index * 4; };
    const std::array<u32, 23> vector{
        InsnMsrTpidr1(0),
        InsnMovSpX1,
        InsnLdrLiteral(0, at(2), LitOn),
        InsnCbz(0, at(3), Fallback),
        InsnMrsX0Esr,
        InsnAndX0NoRt,
        InsnLdrLiteral(1, at(6), LitEsr),
        InsnEorX0X0X1,
        InsnCbz(0, at(8), Counter),
        InsnCmpX0PctOp2,
        InsnBne(at(10), Fallback),
        // Counter: past the MRS, then to the entry for Rt (32 bytes each).
        InsnMrsX1Elr,
        InsnAddX1X1Four,
        InsnMsrElrX1,
        InsnMrsX0Esr,
        InsnUbfxX0Rt,
        InsnAdr(1, at(16), Table),
        InsnAddX1X1X0Lsl5,
        InsnBrX1,
        // Fallback.
        InsnMrsTpidr1(0),
        InsnMovX1Sp,
        InsnHvc(8),
        InsnBranchSelf,
    };
    static_assert(Vector + sizeof(vector) <= Vector + 0x80);
    std::memcpy(&stub[Vector / 4], vector.data(), sizeof(vector));

    // Entry n computes into Xn with X1 (X0 for n = 1) as scratch, restores the others, returns.
    for (u32 n = 0; n < 32; ++n) {
        const u64 base = Table + n * 32;
        std::array<u32, 8> entry;
        entry.fill(InsnBranchSelf);
        u32 i = 0;
        if (n != 31) {
            const u32 scratch = n == 1 ? 0 : 1;
            entry[i++] = InsnMrsCntvct(n);
            entry[i] = InsnLdrLiteral(scratch, base + i * 4, LitLo);
            ++i;
            entry[i++] = InsnUmulh(scratch, n, scratch);
            entry[i++] = hi != 0 ? InsnAdd(n, n, scratch) : InsnMov(n, scratch);
        }
        if (n != 0) {
            entry[i++] = InsnMrsTpidr1(0);
        }
        if (n != 1) {
            entry[i++] = InsnMovX1Sp;
        }
        entry[i++] = tail;
        std::memcpy(&stub[base / 4], entry.data(), sizeof(entry));
    }
    static_assert(Table + 32 * 32 == CounterTableEndVa - StubVa);
    static_assert(CounterLiteralVa - StubVa + 24 <= PageSize);
    LOG_INFO(Core_ARM, "Hypervisor: counter reads answered in the guest ({}, factor {}.{:016x})",
             check ? "check" : "on", hi, lo);
}

u64 Vm::Tcr() const {
    const u64 t0sz = 64 - as_bits;
    const u64 t1sz = 25;
    u64 tcr = 0;
    tcr |= t0sz;                 // T0SZ
    tcr |= 0b01ULL << 8;         // IRGN0: write-back, write-allocate
    tcr |= 0b01ULL << 10;        // ORGN0
    tcr |= 0b11ULL << 12;        // SH0: inner shareable
    tcr |= 0b00ULL << 14;        // TG0: 4 KiB
    tcr |= t1sz << 16;           // T1SZ
    tcr |= 0b01ULL << 24;        // IRGN1
    tcr |= 0b01ULL << 26;        // ORGN1
    tcr |= 0b11ULL << 28;        // SH1
    tcr |= 0b10ULL << 30;        // TG1: 4 KiB
    tcr |= u64{IpsFor(ipa_bits)} << 32; // IPS
    // The software bits 59-62 of the descriptors (SwCachedNoRead, SwTraceRead, SwLease*) are
    // ignored by the hardware only while hardware use (HWU059..HWU062 of TTBR0/1, bits 43-50)
    // stays off.
    ASSERT((tcr & (0xffULL << 43)) == 0);
    return tcr;
}

u64* Vm::HostPointer(u64 ipa) const {
    return reinterpret_cast<u64*>(pool + (ipa - PoolIpa));
}

u64 Vm::AllocateTable() {
    if (pool_used + PageSize > PoolSize) {
        // Once per attach: every later table request fails the same way.
        if (!std::exchange(pool_exhausted_logged, true)) {
            LOG_CRITICAL(Core_ARM, "Hypervisor: out of page table memory ({:#x} bytes); "
                                   "mappings past it stay unmapped", PoolSize);
        }
        return 0;
    }
    const u64 ipa = PoolIpa + pool_used;
    pool_used += PageSize;
    return ipa;
}

void Vm::StoreEntry(u64* entry, u64 value) {
    __atomic_store_n(entry, value, __ATOMIC_RELEASE);
}

u64* Vm::TableFor(u64 vaddr, bool create) {
    // Walk from the starting level down to the level 3 table holding vaddr's entry.
    const u32 start_level = as_bits > 39 ? 0 : (as_bits > 30 ? 1 : 2);
    u64* table = HostPointer(ttbr0_ipa);
    for (u32 level = start_level; level < 3; ++level) {
        const u32 shift = 39 - level * 9;
        u64* entry = &table[(vaddr >> shift) & 511];
        u64 value = __atomic_load_n(entry, __ATOMIC_ACQUIRE);
        if ((value & DescValid) != DescValid) {
            if (!create) {
                return nullptr;
            }
            const u64 next = AllocateTable();
            if (next == 0) {
                return nullptr;
            }
            value = next | DescValid;
            StoreEntry(entry, value);
        }
        table = HostPointer(value & DescAddressMask);
    }
    return &table[(vaddr >> 12) & 511];
}

u64 Vm::Descriptor(u64 paddr, u64 software) {
    const bool readable = Readable(software);
    const bool writable = Writable(software);
    // AP: 01 = EL0 read/write, 11 = EL0 read-only, 00 = no EL0 access.
    const u64 ap = readable ? (writable ? 0b01 : 0b11) : 0b00;
    u64 value = (paddr & DescAddressMask) | DescValid | (ap << DescApShift) | DescShInner | DescAf |
                DescPxn | (software & SwMask);
    if (!(software & SwExecute)) {
        value |= DescUxn;
    }
    return value;
}

namespace {
/// Backing ranges whose leases a mapping change dropped, reported after the table lock
/// (Common::Nx2Direct::g_lease_lost), coalesced.
struct LostLeases {
    std::vector<std::pair<u64, u64>> runs;
    void Add(u64 desc) {
        const u64 pa = desc & DescAddressMask;
        if (pa < DramMemoryMap::Base) {
            return;
        }
        const u64 offset = pa - DramMemoryMap::Base;
        if (!runs.empty() && runs.back().first + runs.back().second == offset) {
            runs.back().second += 0x1000;
        } else {
            runs.emplace_back(offset, 0x1000);
        }
    }
    void Report(Common::Nx2Direct::LeaseLoss source) const {
        if (auto* const hook = Common::Nx2Direct::g_lease_lost) {
            for (const auto& [begin, size] : runs) {
                hook(begin, size, source);
            }
        }
    }
};
} // Anonymous namespace

void Vm::KickRunning(KickSource source) {
    using VideoCommon::Nx2Perf::Counter;
    VideoCommon::Nx2Perf::Add(static_cast<Counter>(static_cast<u32>(Counter::HvKicksMap) +
                                                   static_cast<u32>(source)));
    const VideoCommon::Nx2Perf::ScopedNs kick_ns{Counter::HvKickNs, VideoCommon::Nx2Perf::enabled};
    // The running vCPUs (each slot read once), one call.
    std::array<hv_vcpu_t, Core::Hardware::NUM_CPU_CORES> ids;
    u32 count = 0;
    for (auto& slot : running) {
        const u64 vcpu = slot.load(std::memory_order_acquire);
        if (vcpu != ~u64{0}) {
            ids[count++] = static_cast<hv_vcpu_t>(vcpu);
        }
    }
    if (count != 0) {
        VideoCommon::Nx2Perf::Add(Counter::BackTrimKickBatches);
        if (hv_vcpus_exit(ids.data(), count) != HV_SUCCESS) {
            // One id no longer valid fails the call for all: each one alone.
            for (u32 i = 0; i < count; ++i) {
                hv_vcpus_exit(&ids[i], 1);
            }
        }
    }
}

bool Vm::Invalidate(u64 begin, u64 end, bool raw) {
    namespace Perf = VideoCommon::Nx2Perf;
    // Turned off (self-test failed, refused, failing): owed revocations kick too.
    HostVcpu* const vcpu =
        raw || Perf::hv_tlbi_usable.load(std::memory_order_relaxed) ? CurrentHostVcpu() : nullptr;
    if (vcpu == nullptr) {
        Perf::Add(Perf::Counter::HvTlbiFallbacks);
        return false;
    }
    const u64 pages = (end - begin) / PageSize;
    const u16 op = pages == 1                   ? TlbiVaale1is
                   : pages <= TlbiRangeMaxPages ? TlbiRvaale1is
                                                : TlbiVmalle1is;
    const u64 operand = op == TlbiVaale1is    ? (begin >> 12) & ((1ULL << 44) - 1)
                        : op == TlbiRvaale1is ? TlbiRangeOperand(begin, pages)
                                              : 0;
    // The table stores complete before the invalidation (XNU's DSB before a TLBI).
    __asm__ volatile("dsb ish" ::: "memory");
    hv_return_t result;
    {
        const Perf::ScopedNs tlbi_ns{Perf::Counter::HvTlbiNs, Perf::enabled};
        result = hv_vcpu_invalidate_tlb(static_cast<hv_vcpu_t>(vcpu->id),
                                        static_cast<hv_tlbi_op_t>(op), operand);
    }
    static std::atomic<u32> consecutive_failures{};
    if (result != HV_SUCCESS) {
        Perf::Add(Perf::Counter::HvTlbiFallbacks);
        // Refused for good, or failing every time: the kick path without the failing call.
        if (result == HV_UNSUPPORTED || result == HV_DENIED ||
            consecutive_failures.fetch_add(1, std::memory_order_relaxed) + 1 >= 64) {
            Perf::hv_tlbi_usable.store(false, std::memory_order_relaxed);
        }
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
            LOG_ERROR(Core_ARM,
                      "Hypervisor: hv_vcpu_invalidate_tlb(op {:#x}, {:#x}) failed ({:#x}), the "
                      "revocation kicks",
                      op, operand, static_cast<u32>(result));
        }
        return false;
    }
    consecutive_failures.store(0, std::memory_order_relaxed);
    if (raw) {
        return true;
    }
    Perf::Add(Perf::Counter::HvTlbiCalls);
    Perf::Add(Perf::Counter::HvTlbiPages, op == TlbiVmalle1is ? 0 : pages);
    tlbi_revocations.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

bool Vm::RevokeLocked(u64 begin, u64 end, KickSource source) {
    if (!VideoCommon::Nx2Perf::HvTlbiApiOn()) {
        return false;
    }
    if (selftest_incarnation != attach_incarnation) {
        // Once per attach, from the first thread with a vCPU of its own: the API must clear a
        // stale entry it is asked to, or api mode stays off (the probe sees the local core only).
        HostVcpu* const vcpu = CurrentHostVcpu();
        if (vcpu != nullptr && !vcpu->runs_guest) {
            const int result = SelfTestLocked(*vcpu);
            if (result >= 0 || ++selftest_tries >= 8) {
                selftest_incarnation = attach_incarnation;
                if (result < 0) {
                    LOG_ERROR(Core_ARM, "Hypervisor: hv_vcpu_invalidate_tlb self-test "
                                        "inconclusive 8 times; api mode stays on unverified");
                }
            }
            if (result == 0) {
                VideoCommon::Nx2Perf::hv_tlbi_usable.store(false, std::memory_order_relaxed);
                LOG_CRITICAL(Core_ARM, "Hypervisor: hv_vcpu_invalidate_tlb left a stale entry in "
                                       "its self-test; revocations kick");
                tlb_generation.fetch_add(1, std::memory_order_acq_rel); // before the lock drops
                return false;
            }
        }
    }
    if (tlbi_verify == TlbiVerify::Control && source == KickSource::Cached) {
        static std::atomic<u32> control{};
        if ((control.fetch_add(1, std::memory_order_relaxed) & 15) == 0) {
            VerifyRevokedLocked(begin, end, true);
        }
    }
    if (Invalidate(begin, end)) {
        return true;
    }
    // Before the lock drops: a caller that sees the new entries also sees the bump.
    tlb_generation.fetch_add(1, std::memory_order_acq_rel);
    return false;
}

void Vm::RevokeFinish(bool done, u64 begin, u64 end, KickSource source) {
    if (done) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvTlbiKicksAvoided);
        if (tlbi_verify != TlbiVerify::Off) {
            VerifyRevoked(begin, end, false);
        }
        return;
    }
    tlb_generation.fetch_add(1, std::memory_order_acq_rel);
    KickRunning(source);
}

void Vm::FlushLeaseRevocations() {
    const u64 target = lease_revoked_seq.load(std::memory_order_acquire);
    if (lease_flushed_seq.load(std::memory_order_acquire) >= target) {
        return;
    }
    std::scoped_lock flush_lock{lease_flush_mutex};
    if (lease_flushed_seq.load(std::memory_order_acquire) >= target) {
        return; // a flusher before covered it
    }
    u64 lo;
    u64 hi;
    u64 seq;
    {
        std::scoped_lock lk{mutex};
        lo = std::exchange(lease_lo, ~u64{0});
        hi = std::exchange(lease_hi, 0);
        seq = lease_revoked;
    }
    if (lo < hi) {
        if (Invalidate(lo, hi)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvTlbiKicksAvoided);
            if (tlbi_verify != TlbiVerify::Off) {
                VerifyRevoked(lo, hi, false);
            }
        } else {
            // The acknowledgement's wait (after this) kicks and waits for the bump.
            tlb_generation.fetch_add(1, std::memory_order_seq_cst);
        }
    }
    // Never lowered (Attach publishes its count too).
    u64 flushed = lease_flushed_seq.load(std::memory_order_relaxed);
    while (flushed < seq &&
           !lease_flushed_seq.compare_exchange_weak(flushed, seq, std::memory_order_acq_rel)) {
    }
}

int Vm::ProbeLocked(HostVcpu& vcpu, u64 page, bool write) {
    const auto id = static_cast<hv_vcpu_t>(vcpu.id);
    const u64 tcr = Tcr();
    if (vcpu.probe_ttbr0 != ttbr0_ipa || vcpu.probe_tcr != tcr) {
        // The translation of the guest vCPUs (ArmHypervisor::CurrentVcpu), MMU and caches on.
        constexpr u64 SctlrRes1 = (1ULL << 11) | (1ULL << 20) | (1ULL << 22) | (1ULL << 23) |
                                  (1ULL << 28) | (1ULL << 29);
        hv_vcpu_set_trap_debug_exceptions(id, false);
        hv_vcpu_set_vtimer_mask(id, true);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_MAIR_EL1, 0xFF);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_TCR_EL1, tcr);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_TTBR0_EL1, ttbr0_ipa);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_TTBR1_EL1, ttbr1_ipa);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_VBAR_EL1, StubVa);
        hv_vcpu_set_sys_reg(id, HV_SYS_REG_SCTLR_EL1, SctlrRes1 | 1 | (1ULL << 2) | (1ULL << 12));
        vcpu.probe_ttbr0 = ttbr0_ipa;
        vcpu.probe_tcr = tcr;
    }
    const auto* exit = static_cast<const hv_vcpu_exit_t*>(vcpu.exit);
    for (int tries = 0; tries < 4; ++tries) {
        hv_vcpu_set_reg(id, HV_REG_X0, page);
        hv_vcpu_set_reg(id, HV_REG_PC, write ? ProbeWriteVa : ProbeReadVa);
        hv_vcpu_set_reg(id, HV_REG_CPSR, 0x3C5); // EL1h, D, A, I and F masked
        if (hv_vcpu_run(id) != HV_SUCCESS) {
            return -1;
        }
        if (exit->reason == HV_EXIT_REASON_CANCELED ||
            exit->reason == HV_EXIT_REASON_VTIMER_ACTIVATED) {
            continue;
        }
        const u64 syndrome = exit->exception.syndrome;
        if (exit->reason != HV_EXIT_REASON_EXCEPTION || ((syndrome >> 26) & 0x3F) != 0x16) {
            return -1;
        }
        const u32 imm = static_cast<u32>(syndrome & 0xFFFF);
        if (imm == ProbeHitImm) {
            return 1;
        }
        if (imm != ProbeFaultImm) {
            return -1;
        }
        // A denial only if the probe's own access to the page faulted: a data abort at EL1 on
        // its LDTR (or, writing, its STTR) at that page.
        u64 far{};
        u64 elr{};
        u64 esr{};
        if (hv_vcpu_get_sys_reg(id, HV_SYS_REG_FAR_EL1, &far) != HV_SUCCESS ||
            hv_vcpu_get_sys_reg(id, HV_SYS_REG_ELR_EL1, &elr) != HV_SUCCESS ||
            hv_vcpu_get_sys_reg(id, HV_SYS_REG_ESR_EL1, &esr) != HV_SUCCESS) {
            return -1;
        }
        const bool data_abort = ((esr >> 26) & 0x3F) == 0x25;
        const bool probe_insn = write ? (elr == ProbeWriteVa || elr == ProbeWriteVa + 4)
                                      : elr == ProbeReadVa;
        return data_abort && probe_insn && (far & ~PageMask) == page ? 0 : -1;
    }
    return -1;
}

int Vm::SelfTestLocked(HostVcpu& vcpu) {
    namespace Perf = VideoCommon::Nx2Perf;
    if (verify_scratch_entry == nullptr) {
        return -1;
    }
    const u64 rw = verify_scratch_desc;
    const u64 ro = (rw & ~(0b11ULL << DescApShift)) | (0b11ULL << DescApShift);
    StoreEntry(verify_scratch_entry, rw);
    Invalidate(VerifyScratchVa, VerifyScratchVa + PageSize, true);
    const int fresh = ProbeLocked(vcpu, VerifyScratchVa, true); // caches the writable entry
    StoreEntry(verify_scratch_entry, ro);
    __asm__ volatile("dsb ish" ::: "memory");
    const int stale = ProbeLocked(vcpu, VerifyScratchVa, true);
    const bool invalidated = Invalidate(VerifyScratchVa, VerifyScratchVa + PageSize, true);
    const int cleared = ProbeLocked(vcpu, VerifyScratchVa, true);
    StoreEntry(verify_scratch_entry, 0);
    Invalidate(VerifyScratchVa, VerifyScratchVa + PageSize, true);
    if (fresh == 1 && stale == 1) {
        Perf::Add(Perf::Counter::HvTlbiVerifySelfStale);
    }
    if (stale == 1 && invalidated && cleared == 0) {
        Perf::Add(Perf::Counter::HvTlbiVerifySelfCleared);
    }
    LOG_INFO(Core_ARM,
             "hvtlbi self-test: writable probe {}, after read-only without invalidation {}, "
             "after the API call {} (1 went through, 0 faulted, -1 inconclusive)",
             fresh, stale, cleared);
    if (fresh == 1 && stale == 1 && invalidated && cleared == 0) {
        return 1;
    }
    return fresh == 1 && stale == 1 && invalidated && cleared == 1 ? 0 : -1;
}

void Vm::VerifyRevoked(u64 begin, u64 end, bool control) {
    std::scoped_lock lk{mutex};
    if (ready.load(std::memory_order_relaxed)) {
        VerifyRevokedLocked(begin, end, control);
    }
}

void Vm::VerifyRevokedLocked(u64 begin, u64 end, bool control) {
    namespace Perf = VideoCommon::Nx2Perf;
    using Counter = Perf::Counter;
    HostVcpu* const vcpu = CurrentHostVcpu();
    if (vcpu == nullptr || vcpu->runs_guest) {
        // A guest core's vCPU holds the guest's registers between its runs.
        Perf::Add(Counter::HvTlbiVerifySkipped);
        return;
    }
    const u64 pages = (end - begin) / PageSize;
    const u64 count = std::min<u64>(pages, 8);
    static thread_local u64 tested_incarnation{};
    if (tested_incarnation != attach_incarnation) {
        tested_incarnation = attach_incarnation;
        SelfTestLocked(*vcpu);
    }
    for (u64 i = 0; i < count; ++i) {
        const u64 index = count == pages ? i : i * (pages - 1) / (count - 1);
        const u64 page = begin + index * PageSize;
        const u64* entry = TableFor(page, false);
        const u64 desc = entry != nullptr ? __atomic_load_n(entry, __ATOMIC_ACQUIRE) : 0;
        const bool valid = (desc & DescValid) == DescValid;
        if (valid && Writable(desc)) {
            continue; // nothing denied (given back since)
        }
        // An unreadable (or unmapped) page must fault on a load, a read-only one on a store.
        const bool write = valid && Readable(desc);
        const int result = ProbeLocked(*vcpu, page, write);
        if (result < 0) {
            Perf::Add(Counter::HvTlbiVerifySkipped);
            continue;
        }
        Perf::Add(control ? Counter::HvTlbiVerifyControl : Counter::HvTlbiVerifyProbes);
        if (result == 0) {
            continue;
        }
        Perf::Add(control ? Counter::HvTlbiVerifyControlHits : Counter::HvTlbiVerifyHits);
        if (control) {
            continue;
        }
        // Another thread revoking the same page may not have invalidated yet: stale only if the
        // entry still works 200 us later, the page table unchanged.
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds{200};
        while (std::chrono::steady_clock::now() < until) {
        }
        const u64 now = entry != nullptr ? __atomic_load_n(entry, __ATOMIC_ACQUIRE) : 0;
        const bool stale = now == desc && ProbeLocked(*vcpu, page, write) == 1;
        if (stale) {
            Perf::Add(Counter::HvTlbiVerifyStale);
        }
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_CRITICAL(Core_ARM,
                         "hvtlbi verify: {} of {:#x} went through after the invalidation of "
                         "[{:#x}, {:#x}) (entry {:#x}){}",
                         write ? "store" : "load", page, begin, end, desc,
                         stale ? ", still 200 us later" : ", not 200 us later");
        }
    }
}

Common::Nx2Direct::LeaseMiss Vm::MarkLeased(u64 vaddr, u64 size, u8 mode_flags,
                                            u64 expected_offset) {
    const bool admit = (mode_flags & Common::Nx2Direct::LEASE_ADMIT) != 0;
    const u8 mode = mode_flags & Common::Nx2Direct::LEASE_MODE_MASK;
    const u64 begin = Common::AlignDown(vaddr, PageSize);
    const u64 end = Common::AlignUp(vaddr + size, PageSize);
    bool lost = false;
    u64 changed = 0;
    Common::Nx2Direct::LeaseMiss miss{};
    const bool api = VideoCommon::Nx2Perf::HvTlbiApiOn();
    {
        std::scoped_lock lk{mutex};
        if (!ready.load(std::memory_order_relaxed)) {
            if (mode != 0) {
                miss.unattached = (end - begin) / PageSize;
            }
            return miss;
        }
        for (u64 page = begin; page < end; page += PageSize) {
            u64* entry = TableFor(page, false);
            if (entry == nullptr || (*entry & DescValid) != DescValid) {
                if (mode != 0) {
                    ++miss.unmapped;
                }
                continue;
            }
            const u64 old = *entry;
            const u64 pa = old & DescAddressMask;
            if (expected_offset != Common::Nx2Direct::NO_EXPECTED_BACKING &&
                pa != DramMemoryMap::Base + expected_offset + (page - begin)) {
                // The VA maps another page than the one the GPU work uses (a remap since the
                // caller resolved it): this entry is not the backing's, leave it.
                if (mode != 0) {
                    ++miss.pa;
                }
                continue;
            }
            u64 software = (old & SwMask) & ~(SwLeaseNoWrite | SwLeaseNoRead);
            if (mode >= 1) {
                software |= SwLeaseNoWrite;
            }
            if (mode >= 2) {
                software |= SwLeaseNoRead;
            }
            // An aliased page is refused for a request that adds lease bits, and for every
            // admitting one (LEASE_ADMIT): a settled lease a new alias forgot can leave the bits
            // set, so adding nothing proves nothing. Lowering and restores (no LEASE_ADMIT, no
            // bits added: a release, G -> R, ArmLocked's restore) always relax the entry, or its
            // bookkeeping would say less than the entry blocks and the page would fault without
            // end.
            const u64 lease_bits = SwLeaseNoWrite | SwLeaseNoRead;
            if (mode != 0 && (admit || (software & lease_bits & ~(old & lease_bits)) != 0)) {
                // Guest mappings of the page over every process's page table (commit 4: an
                // applet's or another process's alias counts too). Without the count array
                // (DeviceMemory owns it; it exists whenever a VM runs) every page reads aliased.
                const u64 index = (pa - DramMemoryMap::Base) >> 12;
                const u8 refs = Common::Nx2Direct::g_map_refs != nullptr
                                    ? Common::Nx2Direct::MapRefs(index)
                                    : u8{0xff};
                if (pa >= DramMemoryMap::Base && refs > 1) {
                    // Another guest VA maps this page: a lease here would leave it unprotected.
                    // Not installed; the caller refuses the direct use.
                    ++miss.aliased;
                    static std::atomic<u32> aliased{};
                    if (aliased.fetch_add(1, std::memory_order_relaxed) < 8) {
                        LOG_CRITICAL(Core_ARM,
                                     "Hypervisor: direct memory lease (mode {}) on {:#x} (pa "
                                     "{:#x}) refused: the page has {} guest mappings",
                                     mode, page, pa, refs);
                    }
                    continue;
                }
            }
            const u64 value = Descriptor(old & DescAddressMask, software);
            if (value == old) {
                continue;
            }
            if ((Writable(old) && !Writable(value)) || (Readable(old) && !Readable(value))) {
                lost = true;
                if (api) {
                    // Invalidated by the next AcknowledgeRevocation, which a lease waits for.
                    lease_lo = std::min(lease_lo, page);
                    lease_hi = std::max(lease_hi, page + PageSize);
                }
            }
            StoreEntry(entry, value);
            ++changed;
        }
        if (lost && api) {
            lease_revoked_seq.store(++lease_revoked, std::memory_order_release);
        }
    }
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvLeasePtes, changed);
    if (lost && !api) {
        // No kick: a lease counts only once AcknowledgeRevocation ran (before the GPU work it
        // protects is submitted, or a fence the guest sees), which kicks every vCPU still in the
        // guest with an older generation. One kick round per acknowledgement, not per range.
        tlb_generation.fetch_add(1, std::memory_order_seq_cst);
    }
    return miss;
}

void Vm::AcknowledgeRevocation() {
    // Every vCPU in the guest flushes its TLB at its next entry once the generation moved: wait
    // until each one either runs host code (its next entry flushes) or entered with the current
    // generation (EnterGuest publishes it before hv_vcpu_run). Kicks again while waiting, since a
    // vCPU may have entered just before the bump.
    // The first 30 us of the wait for a vCPU step by WFE on its in_guest byte instead of a thread
    // yield. LDAXRB arms the exclusive monitor
    // on it (as the idle poll in physical_core.cpp does on its flag): the vCPU's store when the
    // kick makes it leave the guest wakes the WFE, else the event stream does (about 1 us on
    // Apple; also for an EnterGuest store, which is on another line). The clock is read after
    // every step and the kicks go by it, at the start and every 20 us, not by a wake count, which
    // other events inflate. Past 30 us the steps yield, so a vCPU that is runnable but descheduled
    // gets the core (more threads than cores). Where a bare WFE sleeps far longer than the event
    // stream's tick, or before the probe ran (WfeEventStreamUsable), the steps yield throughout.
    namespace Perf = VideoCommon::Nx2Perf;
    // The api path: the leases' revocations are invalidated here, in place; the wait
    // below then only has a generation bump to follow if that fell back (or another cause bumped).
    FlushLeaseRevocations();
    using Clock = std::chrono::steady_clock;
    const bool wfe = Perf::WfeEventStreamUsable();
    constexpr Clock::duration wfe_window = std::chrono::microseconds{30};
    constexpr Clock::duration kick_period = std::chrono::microseconds{20};
    const u64 target = tlb_generation.load(std::memory_order_seq_cst);
    for (size_t core = 0; core < in_guest.size(); ++core) {
        u32 spins = 0;
        const auto start = Clock::now();
        Clock::duration next_kick{};
        bool reported = false;
        while (in_guest[core].load(std::memory_order_seq_cst) &&
               entered_tlb[core].load(std::memory_order_seq_cst) < target) {
            // Yield steps: the clock only every 4096, for the report; their kicks go by count.
            Clock::duration waited{};
            if (wfe || (spins & 4095) == 4095) {
                waited = Clock::now() - start;
            }
            if (!reported && waited > std::chrono::milliseconds{50}) {
                // The kicks should end it within microseconds: a vCPU that never leaves stalls
                // every submit (the Vulkan worker acknowledges before each).
                reported = true;
                LOG_ERROR(Core_ARM,
                          "Hypervisor: lease revocation waits over 50 ms for core {} (entered "
                          "generation {}, wanted {}), still kicking",
                          core, entered_tlb[core].load(std::memory_order_relaxed), target);
            }
            if (wfe ? waited >= next_kick : (spins & 63) == 0) {
                next_kick = waited + kick_period;
                const u64 vcpu = running[core].load(std::memory_order_acquire);
                if (vcpu != ~u64{0}) {
                    hv_vcpu_t id = static_cast<hv_vcpu_t>(vcpu);
                    const Perf::ScopedNs kick_ns{Perf::Counter::HvKickNs, Perf::enabled};
                    hv_vcpus_exit(&id, 1);
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvKicksAck);
                }
            }
            ++spins;
#if defined(__aarch64__)
            if (wfe && waited < wfe_window) {
                // LDAXRB reads the byte the vCPU stores: std::atomic<bool> must be that one byte,
                // lock-free.
                static_assert(sizeof(std::atomic<bool>) == 1 &&
                              std::atomic<bool>::is_always_lock_free);
                u32 value;
                __asm__ volatile("ldaxrb %w0, %1"
                                 : "=r"(value)
                                 : "Q"(*reinterpret_cast<volatile u8*>(&in_guest[core]))
                                 : "memory");
                if (value != 0) {
                    __asm__ volatile("wfe" ::: "memory");
                }
                __asm__ volatile("clrex" ::: "memory");
                continue;
            }
#endif
            std::this_thread::yield();
        }
        if (spins != 0 && Perf::enabled) {
            // ack_waits, ack_wait_ns: the waits for one vCPU, and their time.
            Perf::Add(Perf::Counter::AckWaits);
            Perf::Add(Perf::Counter::AckWaitNs,
                      static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           Clock::now() - start)
                                           .count()));
        }
    }
}

void Vm::EnterGuest(size_t core, u64 tlb) {
    entered_tlb[core].store(tlb, std::memory_order_seq_cst);
}

void Vm::SetRunning(size_t core, u64 vcpu) {
    running[core].store(vcpu, std::memory_order_seq_cst);
}

void Vm::ClearRunning(size_t core) {
    running[core].store(~u64{0}, std::memory_order_release);
}

void Vm::Map(u64 vaddr, u64 size, u64 paddr, Common::MemoryPermission perms) {
    bool lost = false;
    LostLeases dropped_old; ///< Leased pages this map replaced
    LostLeases dropped_new; ///< Pages it mapped without lease bits (direct memory may own them)
    // The api path: the pages that lost access, invalidated in place; those remapped to
    // another page break before make (cleared, invalidated, then written).
    const bool api = VideoCommon::Nx2Perf::HvTlbiApiOn();
    bool api_done = false;
    u64 lost_lo = ~u64{0};
    u64 lost_hi = 0;
    std::vector<std::pair<u64*, u64>> remapped;
    {
        std::scoped_lock lk{mutex};
        if (!ready.load(std::memory_order_relaxed)) {
            return;
        }
        const u64 software = SoftwareFor(perms);
        for (u64 offset = 0; offset < size; offset += PageSize) {
            u64* entry = TableFor(vaddr + offset, true);
            if (entry == nullptr) {
                break; // out of table memory (logged): still invalidate what changed
            }
            const u64 old = *entry;
            // A remap of the same page keeps its direct memory lease (the GPU work holding it
            // still runs); another page's lease doesn't apply here.
            const bool same_page = (old & DescValid) == DescValid &&
                                   (old & DescAddressMask) == ((paddr + offset) & DescAddressMask);
            const u64 lease = same_page ? old & (SwLeaseNoWrite | SwLeaseNoRead) : 0;
            const u64 value = Descriptor(paddr + offset, software | lease);
            if ((old & DescValid) == DescValid &&
                ((old & DescAddressMask) != (value & DescAddressMask) || (old & ~value & SwMask))) {
                lost = true;
                lost_lo = std::min(lost_lo, vaddr + offset);
                lost_hi = std::max(lost_hi, vaddr + offset + PageSize);
            }
            if (!same_page) {
                // The old page's lease no longer applies here, and the new page's (if direct
                // memory holds one on it) was never installed here.
                if ((old & DescValid) == DescValid && (old & (SwLeaseNoWrite | SwLeaseNoRead))) {
                    dropped_old.Add(old);
                }
                dropped_new.Add(value);
            }
            if (api && !same_page && (old & DescValid) == DescValid) {
                StoreEntry(entry, 0);
                remapped.emplace_back(entry, value);
                continue;
            }
            StoreEntry(entry, value);
        }
        if (api && lost) {
            // Under the lock: a fault in the break sees the new entry once it can take the lock
            // (QuerySettled).
            api_done = Invalidate(lost_lo, lost_hi);
            if (!api_done) {
                tlb_generation.fetch_add(1, std::memory_order_acq_rel); // before the lock drops
            }
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvTlbiBbm, remapped.size());
        }
        for (const auto& [entry, value] : remapped) {
            StoreEntry(entry, value);
        }
    }
    dropped_old.Report(Common::Nx2Direct::LeaseLoss::GuestMap);
    dropped_new.Report(Common::Nx2Direct::LeaseLoss::GuestMap);
    if (True(perms & Common::MemoryPermission::Execute) &&
        paddr + size <= DramMemoryMap::Base + mapped_backing_size) {
        sys_icache_invalidate(mapped_backing + (paddr - DramMemoryMap::Base), size);
        code_generation.fetch_add(1, std::memory_order_acq_rel);
    }
    if (api_done) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvTlbiKicksAvoided);
        if (tlbi_verify != TlbiVerify::Off) {
            VerifyRevoked(lost_lo, lost_hi, false);
        }
    } else if (lost) {
        tlb_generation.fetch_add(1, std::memory_order_acq_rel);
        KickRunning(KickSource::Map);
    }
}

void Vm::Unmap(u64 vaddr, u64 size) {
    LostLeases dropped;
    u64 lost_lo = ~u64{0};
    u64 lost_hi = 0;
    bool api = false;
    bool done = false;
    {
        std::scoped_lock lk{mutex};
        if (!ready.load(std::memory_order_relaxed)) {
            return;
        }
        for (u64 offset = 0; offset < size; offset += PageSize) {
            if (u64* entry = TableFor(vaddr + offset, false)) {
                if ((*entry & DescValid) == DescValid) {
                    lost_lo = std::min(lost_lo, vaddr + offset);
                    lost_hi = vaddr + offset + PageSize;
                    if (*entry & (SwLeaseNoWrite | SwLeaseNoRead)) {
                        dropped.Add(*entry);
                    }
                }
                StoreEntry(entry, 0);
            }
        }
        api = VideoCommon::Nx2Perf::HvTlbiApiOn();
        done = api && lost_lo < lost_hi && RevokeLocked(lost_lo, lost_hi, KickSource::Unmap);
    }
    dropped.Report(Common::Nx2Direct::LeaseLoss::GuestUnmap);
    if (api) {
        if (lost_lo < lost_hi) {
            RevokeFinish(done, lost_lo, lost_hi, KickSource::Unmap);
        }
        return;
    }
    tlb_generation.fetch_add(1, std::memory_order_acq_rel);
    KickRunning(KickSource::Unmap);
}

void Vm::Protect(u64 vaddr, u64 size, Common::MemoryPermission perms) {
    bool lost = false;
    bool gained_execute = false;
    bool done = false;
    u64 lost_lo = ~u64{0};
    u64 lost_hi = 0;
    {
        std::scoped_lock lk{mutex};
        if (!ready.load(std::memory_order_relaxed)) {
            return;
        }
        const u64 software = SoftwareFor(perms);
        for (u64 offset = 0; offset < size; offset += PageSize) {
            u64* entry = TableFor(vaddr + offset, false);
            if (entry == nullptr || (*entry & DescValid) != DescValid) {
                continue;
            }
            const u64 old = *entry;
            const u64 old_sw = old & (SwRead | SwWrite | SwExecute);
            const u64 new_sw =
                (old & (SwCachedNoWrite | SwCachedNoRead | SwTraceRead | SwLeaseNoWrite |
                        SwLeaseNoRead)) |
                software;
            if (old_sw & ~software) {
                lost = true;
                lost_lo = std::min(lost_lo, vaddr + offset);
                lost_hi = vaddr + offset + PageSize;
            }
            if (old & (SwLeaseNoWrite | SwLeaseNoRead)) {
                // Kept (lease bits survive a protection change): counted only.
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::LeaseLostProtect);
            }
            if ((software & SwExecute) && !(old_sw & SwExecute)) {
                gained_execute = true;
            }
            StoreEntry(entry, Descriptor(old & DescAddressMask, new_sw));
        }
        done = lost && RevokeLocked(lost_lo, lost_hi, KickSource::Protect);
    }
    if (gained_execute) {
        SyncInstructionCache(vaddr, size);
    }
    if (lost) {
        RevokeFinish(done, lost_lo, lost_hi, KickSource::Protect);
    }
}

namespace {
constexpr u64 CachedPermission(bool block_reads) {
    return SwCachedNoWrite | (block_reads ? SwCachedNoRead : 0);
}
constexpr u64 AfterHeldRead(u64 software, u64 token, u64 current, bool completed) {
    return completed && token == current && (software & SwCachedNoWrite)
               ? software & ~SwCachedNoRead : software;
}
// Refused transfer: no access before the ordered flush, then read-only. Re-arming a
// read, deferring it or blocking a lease must never be undone by this completion.
constexpr u64 HeldFault = SwRead | SwWrite | SwCachedNoRead | SwCachedNoWrite;
static_assert(!Readable(AfterHeldRead(HeldFault, 1, 1, false)));
static_assert(!Readable(AfterHeldRead(HeldFault, 1, 2, true)));
static_assert(!Readable(AfterHeldRead(HeldFault | SwLeaseNoRead, 1, 1, true)));
static_assert(Readable(AfterHeldRead(HeldFault, 1, 1, true)) &&
              !Writable(AfterHeldRead(HeldFault, 1, 1, true)));
} // Anonymous namespace

void Vm::NoteReadArm(u64 begin, u64 end, bool cached, bool block) noexcept {
    if (cached && block && VideoCommon::CohHold::live.load(std::memory_order_acquire)) {
        for (u64 page = begin; page < end; page += PageSize) {
            ++read_arms[(page >> 12) % read_arms.size()];
        }
    }
}

u64 Vm::BeginHeldRead(u64 page) noexcept {
    if (!VideoCommon::CohHold::HeldGuest(page)) {
        return 0;
    }
    std::scoped_lock lk{mutex};
    return 1 + read_arms[(page >> 12) % read_arms.size()];
}

void Vm::FinishHeldRead(u64 page, u64 physical, u64 token) noexcept {
    if (!VideoCommon::CohHold::HeldGuest(page)) {
        return;
    }
    std::scoped_lock lk{mutex};
    GrantHeldRead(TableFor(page, false), physical, token, 1 + read_arms[(page >> 12) % read_arms.size()]);
}

void Vm::GrantHeldRead(u64* entry, u64 physical, u64 token, u64 current) {
    if (!entry || (*entry & (DescValid | DescAddressMask)) != (DescValid | physical)) {
        return;
    }
    const u64 old = *entry & SwMask;
    const u64 next = AfterHeldRead(old, token, current, true);
    if (old != next) {
        StoreEntry(entry, Descriptor(physical, next)); // gained access: fault return flushes this page
    }
}

// Option A: real hold lifecycle, permission encoding, slow-read ordering and PTE grant.
// Only the mapping and the GPU producer are synthetic: no guest mapping or vCPU is touched.
void Vm::HeldReadSelfTest() {
    constexpr u64 page = 0x4000;
    struct Probe {
        u64 pte = Descriptor(page, SwRead | SwWrite);
        u64 ram = 0x1111111111111111ULL;
        u64 gpu = 0x9ca54e670d2bb6f1ULL;
        u32 deferred = 0, grants = 0, reads = 0, mismatch = 0, trapped = 0;
    } probe;
    const bool passed = VideoCommon::CohHold::TestHeldRead({
        .count = [](void* context, u64, s32 delta) {
            auto& p = *static_cast<Probe*>(context);
            StoreEntry(&p.pte, Descriptor(page, SwRead | SwWrite |
                (delta > 0 ? CachedPermission(true) : 0)));
        },
        .guest_page = [](void*, u64 addr) { return addr; },
        .owes = [](void*) { return false; },
        .context = &probe,
    }, [](void* context) {
        auto& p = *static_cast<Probe*>(context);
        const auto grant = [&](u64 token) {
            GrantHeldRead(&p.pte, page, token, 1);
            ++p.grants;
            // Observe the bytes at the instant access is granted, not after a later copy.
            if (Readable(p.pte)) {
                ++p.reads;
                p.mismatch += p.ram != p.gpu;
            }
            p.trapped += !Writable(p.pte) && ((p.pte >> DescApShift) & 3) == 3;
        };
        ReadAfterRefusal(1, [] { return false; }, grant); // deferred: GPU still owns the bytes
        if (!Readable(p.pte) && !Writable(p.pte) && p.ram != p.gpu && !p.grants) {
            ++p.deferred;
        }
        ReadAfterRefusal(1, [&] {
            if (Readable(p.pte) || p.ram == p.gpu) {
                return false;
            }
            std::memcpy(&p.ram, &p.gpu, sizeof(p.ram)); // ordered GPU readback completes
            return true;
        }, grant);
        return p.deferred == 1 && p.grants == 1 && p.reads == 1 && !p.mismatch && p.trapped == 1;
    }, page) && Writable(probe.pte);
    VideoCommon::Coh::SelftestFailed(!passed);
    LOG_INFO(Core_ARM, "EDEN_NX2_COH_HOLD read_proof A: {} deferred={} grants={} reads={} "
             "mismatch={} write_trapped={}", passed ? "passed" : "FAILED", probe.deferred,
             probe.grants, probe.reads, probe.mismatch, probe.trapped);
}

void Vm::MarkCached(u64 vaddr, u64 size, bool cached, bool block_reads) {
    const u64 begin = Common::AlignDown(vaddr, PageSize);
    const u64 end = Common::AlignUp(vaddr + size, PageSize);
    bool lost = false;
    u64 lost_pages = 0; // legacycost: pages that lost access (lc_round_pages)
    u64 lost_lo = ~u64{0};
    u64 lost_hi = 0;
    bool done = false;
    // Inside a KickDeferScope (opened on the api path with EDEN_NX2_HV_TLBI_BATCH=1):
    // api mode defers; kick mode (an A/B phase change since it opened) defers its kick too.
    const bool api = VideoCommon::Nx2Perf::HvTlbiApiOn();
    const bool defer =
        Common::Nx2Direct::t_kick_defer != 0 && (!api || VideoCommon::Nx2Perf::hv_tlbi_batch);
    {
        std::scoped_lock lk{mutex};
        NoteReadArm(begin, end, cached, block_reads);
        if (!ready.load(std::memory_order_relaxed)) {
            return;
        }
        for (u64 page = begin; page < end; page += PageSize) {
            u64* entry = TableFor(page, false);
            if (entry == nullptr || (*entry & DescValid) != DescValid) {
                continue;
            }
            const u64 old = *entry;
            u64 software = old & SwMask;
            software &= ~(SwCachedNoWrite | SwCachedNoRead);
            if (cached) {
                software |= CachedPermission(block_reads);
            }
            const u64 value = Descriptor(old & DescAddressMask, software);
            if (value == old) {
                continue;
            }
            // Only lost access needs the vCPUs to flush: a gained one faults once on the stale
            // entry, and the fault handler flushes.
            if ((Readable(old) && !Readable(value)) || (Writable(old) && !Writable(value))) {
                lost = true;
                ++lost_pages;
                lost_lo = std::min(lost_lo, page);
                lost_hi = page + PageSize;
            }
            StoreEntry(entry, value);
        }
        if (lost && !defer) {
            done = RevokeLocked(lost_lo, lost_hi, KickSource::Cached);
        }
    }
    if (lost) {
        VideoCommon::Nx2Perf::LcRound(lost_pages);
        if (defer) {
            // The api path (one covering invalidation per sync): the scope's end
            // invalidates or kicks, before its caller reads the pages.
            if (api) {
                t_owed_lo = std::min(t_owed_lo, lost_lo);
                t_owed_hi = std::max(t_owed_hi, lost_hi);
            } else {
                tlb_generation.fetch_add(1, std::memory_order_acq_rel);
                t_owed_kick = true;
            }
            if (!Common::Nx2Direct::t_kick_owed) {
                Common::Nx2Direct::t_kick_owed = true;
                Common::Nx2Direct::g_kicks_owed.fetch_add(1, std::memory_order_seq_cst);
            }
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::LcKickDeferred);
        } else {
            RevokeFinish(done, lost_lo, lost_hi, KickSource::Cached);
        }
    }
}

bool Vm::ArmPageLocked(u64 page) {
    u64* entry = TableFor(page, false);
    if (entry == nullptr || (*entry & DescValid) != DescValid) {
        return false;
    }
    const u64 old = *entry;
    // Data pages only: code is never armed.
    if ((old & SwTraceRead) || !(old & SwRead) || (old & SwExecute)) {
        return false;
    }
    if (trace_budget == 0) {
        ++trace_refused;
        return false;
    }
    --trace_budget;
    StoreEntry(entry, Descriptor(old & DescAddressMask, (old & SwMask) | SwTraceRead));
    traced_pages.insert(page);
    trace_uncommitted = true;
    trace_lo = std::min(trace_lo, page);
    trace_hi = std::max(trace_hi, page + PageSize);
    return true;
}

u64 Vm::ArmReadTrace(u64 vaddr, u64 size) {
    const u64 begin = Common::AlignDown(vaddr, PageSize);
    const u64 end = Common::AlignUp(vaddr + size, PageSize);
    u64 armed = 0;
    std::scoped_lock lk{mutex};
    if (!ready.load(std::memory_order_relaxed)) {
        return 0;
    }
    for (u64 page = begin; page < end; page += PageSize) {
        armed += ArmPageLocked(page) ? 1 : 0;
    }
    return armed;
}

void Vm::CommitReadTraces() {
    u64 lo;
    u64 hi;
    bool done = false;
    {
        std::scoped_lock lk{mutex};
        if (!trace_uncommitted) {
            return;
        }
        trace_uncommitted = false;
        lo = std::exchange(trace_lo, ~u64{0});
        hi = std::exchange(trace_hi, 0);
        done = lo < hi && RevokeLocked(lo, hi, KickSource::Trace);
    }
    if (lo < hi) {
        RevokeFinish(done, lo, hi, KickSource::Trace);
    } else {
        tlb_generation.fetch_add(1, std::memory_order_acq_rel);
        KickRunning(KickSource::Trace);
    }
}

bool Vm::ClearReadTrace(u64 vaddr, bool rearm) {
    const u64 page = Common::AlignDown(vaddr, PageSize);
    std::scoped_lock lk{mutex};
    traced_pages.erase(page);
    if (!ready.load(std::memory_order_relaxed)) {
        return false;
    }
    u64* entry = TableFor(page, false);
    if (entry == nullptr || (*entry & DescValid) != DescValid || !(*entry & SwTraceRead)) {
        return false;
    }
    // Access is only gained: the faulting vCPU flushes its own TLB, any other one faults once on
    // its stale entry and flushes then.
    const u64 old = *entry;
    StoreEntry(entry, Descriptor(old & DescAddressMask, (old & SwMask) & ~SwTraceRead));
    if (rearm) {
        rearm_pages.push_back(page);
    }
    return true;
}

void Vm::ClearAllReadTraces() {
    std::scoped_lock lk{mutex};
    if (ready.load(std::memory_order_relaxed)) {
        for (const u64 page : traced_pages) {
            u64* entry = TableFor(page, false);
            if (entry == nullptr || (*entry & DescValid) != DescValid || !(*entry & SwTraceRead)) {
                continue;
            }
            const u64 old = *entry;
            StoreEntry(entry, Descriptor(old & DescAddressMask, (old & SwMask) & ~SwTraceRead));
        }
    }
    traced_pages.clear();
    rearm_pages.clear();
    trace_lo = ~u64{0};
    trace_hi = 0;
    trace_budget = 0;
    trace_wfirst = 0;
    trace_rearmed = 0;
    trace_uncommitted = false;
}

void Vm::StartReadTraceEpoch(u64 budget) {
    std::scoped_lock lk{mutex};
    trace_budget = budget;
    trace_refused = 0;
    trace_wfirst = rearm_pages.size();
    trace_rearmed = 0;
    if (ready.load(std::memory_order_relaxed)) {
        for (const u64 page : rearm_pages) {
            trace_rearmed += ArmPageLocked(page) ? 1 : 0;
        }
    }
    rearm_pages.clear();
}

Vm::ReadTraceStats Vm::ReadTraceCounters() const {
    std::scoped_lock lk{mutex};
    return ReadTraceStats{
        .armed = traced_pages.size(),
        .budget_left = trace_budget,
        .refused = trace_refused,
        .wfirst = trace_wfirst,
        .rearmed = trace_rearmed,
    };
}

const u8* Vm::BackingPointer(u64 paddr, u64 size) const {
    if (paddr < DramMemoryMap::Base || paddr - DramMemoryMap::Base > mapped_backing_size ||
        size > mapped_backing_size - (paddr - DramMemoryMap::Base)) {
        return nullptr;
    }
    return mapped_backing + (paddr - DramMemoryMap::Base);
}

// Without the lock: entries are read atomically, and a table, once linked, stays (Unmap clears
// only level 3 entries; the pool is reset only by Attach, which clears `ready` first).
bool Vm::WriteProtected(u64 vaddr) const {
    if (!ready.load(std::memory_order_acquire)) return false;
    auto* entry = const_cast<Vm*>(this)->TableFor(vaddr, false);
    if (!entry) return false;
    const u64 value = __atomic_load_n(entry, __ATOMIC_ACQUIRE);
    return (value & (DescValid | SwCachedNoWrite)) == (DescValid | SwCachedNoWrite);
}

Vm::PageState Vm::Query(u64 vaddr) const {
    PageState state{};
    if (!ready.load(std::memory_order_acquire)) {
        return state;
    }
    u64* entry = const_cast<Vm*>(this)->TableFor(vaddr, false);
    if (entry == nullptr) {
        return state;
    }
    const u64 value = __atomic_load_n(entry, __ATOMIC_ACQUIRE);
    if ((value & DescValid) != DescValid) {
        return state;
    }
    state.mapped = true;
    state.readable = Readable(value);
    state.writable = Writable(value);
    state.executable = (value & SwExecute) != 0;
    state.cached = (value & (SwCachedNoWrite | SwCachedNoRead)) != 0;
    state.traced = (value & SwTraceRead) != 0;
    state.leased = (value & (SwLeaseNoWrite | SwLeaseNoRead)) != 0;
    state.lease_blocks_read = (value & SwLeaseNoRead) != 0;
    state.paddr = (value & DescAddressMask) | (vaddr & PageMask);
    return state;
}

Vm::PageState Vm::QuerySettled(u64 vaddr) const {
    std::scoped_lock lk{mutex};
    return Query(vaddr);
}

void Vm::SyncInstructionCache(u64 vaddr, u64 size) {
    const u64 begin = Common::AlignDown(vaddr, PageSize);
    const u64 end = Common::AlignUp(vaddr + size, PageSize);
    for (u64 page = begin; page < end; page += PageSize) {
        const PageState state = Query(page);
        if (!state.mapped || state.paddr < DramMemoryMap::Base ||
            state.paddr - DramMemoryMap::Base + PageSize > mapped_backing_size) {
            continue;
        }
        sys_icache_invalidate(mapped_backing + (state.paddr - DramMemoryMap::Base), PageSize);
    }
    code_generation.fetch_add(1, std::memory_order_acq_rel);
}

} // namespace Core::Hv
