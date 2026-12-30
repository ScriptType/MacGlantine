// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include <Hypervisor/Hypervisor.h>

#include "common/cpu_features.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_early_done.h"
#include "common/nx2_page_gate.h"
#include "common/scope_exit.h"
#include "core/arm/debug.h"
#include "core/arm/hypervisor/arm_hypervisor.h"
#include "core/arm/hypervisor/hv_store_batch.h"
#include "core/arm/hypervisor/hv_vm.h"
#include "core/arm/nce/interpreter_visitor.h"
#include "core/core.h"
#include "common/nx2_sched_class.h"
#include "common/scratch_buffer.h"
#include "core/core_timing.h"
#include "core/device_memory.h"
#include "core/hardware_properties.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_conflicts.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_prov.h"
#include "video_core/nx2_save_reads.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"

namespace Core {

namespace {

constexpr u64 PageMask = 0xFFF;

// Exception classes (ESR_ELx.EC).
constexpr u32 EcUnknown = 0x00;
constexpr u32 EcWfx = 0x01;
constexpr u32 EcSvc64 = 0x15;
constexpr u32 EcHvc64 = 0x16;
constexpr u32 EcSysReg = 0x18;
constexpr u32 EcInstructionAbortLower = 0x20;
constexpr u32 EcDataAbortLower = 0x24;
constexpr u32 EcBrk64 = 0x3C;

// Vector table slots (VBAR_EL1 offset / 0x80).
constexpr u64 VectorLowerSync = 8;

constexpr u64 CpsrEl1hMasked = 0x3C5; // EL1h, D, A, I and F masked
constexpr u64 SpsrEl0Masked = 0x3C0;  // EL0t, D, A, I and F masked
constexpr u64 NzcvMask = 0xF000'0000;

u32 ExceptionClass(u64 esr) {
    return static_cast<u32>((esr >> 26) & 0x3F);
}

// System registers (SCTLR_EL1 bits).
constexpr u64 SctlrM = 1ULL << 0;
constexpr u64 SctlrC = 1ULL << 2;
constexpr u64 SctlrI = 1ULL << 12;
constexpr u64 SctlrDze = 1ULL << 14;   // DC ZVA at EL0
constexpr u64 SctlrUct = 1ULL << 15;   // CTR_EL0 at EL0
constexpr u64 SctlrNTwi = 1ULL << 16;  // WFI not trapped
constexpr u64 SctlrNTwe = 1ULL << 18;  // WFE not trapped
constexpr u64 SctlrUci = 1ULL << 26;   // cache maintenance at EL0
constexpr u64 SctlrRes1 = (1ULL << 11) | (1ULL << 20) | (1ULL << 22) | (1ULL << 23) |
                          (1ULL << 28) | (1ULL << 29);

int g_logged_faults{};

s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Provenance read census (EDEN_NX2_PROV, video_core/nx2_prov.h): while a trace window is open,
// the pages the GPU has written through the buffer cache are armed (Hv::Vm::ArmReadTrace) at every
// present (the first one included), and the first guest access of each armed page per epoch is recorded
// ("crd" for reads, "cwr" for writes) with the bytes guest memory held then. Observing never
// flushes: a stale read stays stale. EDEN_NX2_PROV_CRD=gpumod also asks the buffer cache whether
// the bytes are GPU-modified (waits for its lock); =flush (experiment, changes coherence) then
// flushes them as a coherent CPU read would and records the bytes after it ("new").
// EDEN_NX2_PROV_CRD_PAGES: pages armed per epoch at most (default 1024). A write first (cwr)
// disarms the page like a read; the next present's pass re-arms it before anything else
// (crdcov "wfirst"/"rearm"), so a read between the write and that pass is not seen.
namespace Prov = VideoCommon::Prov;

enum class CensusMode { Observe, GpuModified, Flush };

CensusMode GetCensusMode() {
    static const CensusMode mode = [] {
        const char* value = std::getenv("EDEN_NX2_PROV_CRD");
        const std::string_view name = value != nullptr ? value : "";
        if (name == "flush") {
            return CensusMode::Flush;
        }
        return name == "gpumod" ? CensusMode::GpuModified : CensusMode::Observe;
    }();
    return mode;
}

u64 CensusBudget() {
    static const u64 pages = [] {
        const char* value = std::getenv("EDEN_NX2_PROV_CRD_PAGES");
        return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{1024};
    }();
    return pages;
}

// The listeners run on the rasterizer thread, the fault handler on the vCPU threads: the traces
// themselves are under the Vm's lock, the pass state below only the listeners touch.
std::mutex g_census_mutex;
u64 g_census_cursor{}; ///< Next device page to look at, under g_census_mutex.
u64 g_census_epoch{};

// Arms GPU-written pages (the sticky Nx2 bitmap, by device page) from where the last epoch stopped
// until the budget is used, so a bitmap larger than the budget is covered over several presents.
void ArmReadCensus(System& system) {
    auto& vm = Hv::Vm::Get();
    if (!vm.IsReady()) {
        return;
    }
    std::scoped_lock lk{g_census_mutex};
    const u64 budget = CensusBudget();
    vm.StartReadTraceEpoch(budget);

    const auto& written = Tegra::g_nx2_gpu_written_pages;
    const u64 total = written.size() * 64;
    u64 written_pages = 0;
    for (const auto& word : written) {
        written_pages += std::popcount(word.load(std::memory_order_relaxed));
    }

    // Device pages go to guest addresses through the device memory manager, which hands them to
    // Memory::RasterizerArmReadTraps; t_read_census_pass makes that arm only the census traces.
    auto& device_memory = system.Host1x().MemoryManager();
    u64 page = g_census_cursor < total ? g_census_cursor : 0;
    u64 scanned = 0;
    u64 run_begin = 0;
    u64 run_pages = 0;
    bool budget_left = vm.ReadTraceCounters().budget_left > 0; // after the re-armed pages
    const auto arm_run = [&] {
        if (run_pages == 0) {
            return;
        }
        device_memory.ArmReadTraps(run_begin << Tegra::Nx2WrittenPageBits,
                                   run_pages << Tegra::Nx2WrittenPageBits);
        run_pages = 0;
        budget_left = vm.ReadTraceCounters().budget_left > 0;
    };
    Hv::t_read_census_pass = true;
    while (budget_left && scanned < total) {
        const u64 bits = written[page / 64].load(std::memory_order_relaxed) >> (page % 64);
        u64 step;
        if ((bits & 1) == 0) {
            arm_run();
            step = bits == 0 ? 64 - page % 64 : static_cast<u64>(std::countr_zero(bits));
        } else {
            step = static_cast<u64>(std::countr_one(bits));
            if (run_pages == 0) {
                run_begin = page;
            }
            run_pages += step;
            if (run_pages >= 64) {
                arm_run(); // Keeps the budget checks close.
            }
        }
        page += step;
        scanned += step;
        if (page >= total) {
            arm_run();
            page = 0;
        }
    }
    arm_run();
    Hv::t_read_census_pass = false;
    vm.CommitReadTraces();
    g_census_cursor = page;

    const auto counters = vm.ReadTraceCounters();
    Prov::Rec("crdcov",
              R"("ep":{},"budget":{},"new":{},"armed":{},"refused":{},"written":{},)"
              R"("scanned":{},"cur":"{:x}","ovf":{},"wfirst":{},"rearm":{})",
              g_census_epoch++, budget, budget - counters.budget_left,
              counters.armed, counters.refused, written_pages, scanned,
              page << Tegra::Nx2WrittenPageBits, counters.budget_left == 0 ? 1 : 0,
              counters.wfirst, counters.rearmed);
}

// Telling the caches and the permission change are distinct operations. A cache can count the page again in between:
// whether a reason is left is decided under the guard, in one step with the change (gate rule 2).
struct CachedFaultPage {
    System& system;
    Kernel::KProcess* process;
    u64 page;

    [[gnu::noinline]] bool Clear(bool forced) const noexcept {
        auto& device = system.Host1x().MemoryManager();
        auto& vm = Hv::Vm::Get();
        // Gate rule 7, the late opening: a store that finds no reason left opens the page.
        std::scoped_lock lock{device.HoldAliasGuard()};
        const auto state = vm.Query(page);
        if (!state.mapped || state.paddr < DramMemoryMap::Base) {
            return false;
        }
        const PAddr offset = (state.paddr - DramMemoryMap::Base) & ~PageMask;
        if (device.GateClosedLocked(offset)) {
            return false;
        }
        device.GateOpenLocked(offset);
        VideoCommon::Coh::NoteWritableTracked(forced);
        vm.MarkCached(page, PageMask + 1, false, false);
        return true;
    }

    // The forced opening: one request to the recorder (RasterizerInterface::ForceOpen). False: a download can still
    // bring bytes to the page, so nothing was done, and this core slept until all that was queued at the request had
    // landed or was refused, never for later work. The store faults again and asks again; its fault ends here, without
    // telling the caches of a store that did not run. This core holds nothing while it waits and counts as outside the
    // guest. A shutdown ends the waits early: the reasons are still there then, and the page stays closed.
    // `read`: a load asks, no store follows.
    [[nodiscard, gnu::noinline]] bool ForceOpen(bool read, u64 far) const {
        const auto state = Hv::Vm::Get().Query(page);
#ifdef NX2_COH_DIAG
        const u64 memory_page = (state.paddr - DramMemoryMap::Base) >> Core::DEVICE_PAGEBITS;
        const bool owed_before = Common::PageGate::Load(memory_page).Owed();
#endif
        if (state.mapped && state.paddr >= DramMemoryMap::Base) {
            const PAddr offset = (state.paddr - DramMemoryMap::Base) & ~PageMask;
            Common::ScratchBuffer<u32> scratch;
            std::vector<DAddr> devices;
            system.Host1x().MemoryManager().ApplyOpOnPAddr(offset, scratch, [&](DAddr address) {
                if ((address >> Core::DEVICE_PAGEBITS) != 0) {
                    devices.push_back(address & ~PageMask);
                }
            });
            auto& gpu = system.GPU();
            // (its own memory: after a wait a shutdown ended the request can still run)
            struct Answer {
                VideoCore::Landed landed; // (written before `waits`)
                std::atomic<bool> waits{false};
            };
            const auto answer = std::make_shared<Answer>();
            auto* const rasterizer = gpu.Renderer().ReadRasterizer();
            const s64 asked = VideoCommon::GateDiag::On ? NowNs() : 0;
            gpu.RunSynchronized([rasterizer, guest = page | (far & PageMask), read, answer,
                                 memory_page = offset >> Core::DEVICE_PAGEBITS, devices = std::move(devices)] {
                answer->waits.store(!rasterizer->ForceOpen(memory_page, devices, guest, read, answer->landed));
            });
            if constexpr (VideoCommon::GateDiag::On) {
                VideoCommon::GateDiag::Turn(static_cast<u64>(NowNs() - asked) / 1000);
            }
            if (answer->waits.load()) {
                VideoCommon::GateDiag::FreePlant(page); // a late opening can end it: its end may never come here
                const s64 begin = VideoCommon::GateDiag::On ? NowNs() : 0;
                rasterizer->WaitLanded(answer->landed);
                if constexpr (VideoCommon::GateDiag::On) {
                    VideoCommon::GateDiag::Slept(page, static_cast<u64>(NowNs() - begin) / 1000);
                }
                return false;
            }
        }
        const bool open = Clear(true);
        if (!open) { // in use again: the store faults and asks again
            VideoCommon::GateDiag::Add(VideoCommon::GateDiag::Key::ForcedStillClosed);
        }
#ifdef NX2_COH_DIAG
        VideoCommon::GateDiag::EndPlant(page, owed_before, Common::PageGate::Load(memory_page).Owed(), !open);
#endif
        return true;
    }
};

#ifdef NX2_COH_DIAG
/// EDEN_NX2_BOOK_SAVE_READS (video_core/nx2_save_reads.h). Not together with provenance.
void RegisterSaveReads(System& system) {
    if (!VideoCommon::SaveReads::on || Prov::Enabled()) {
        return;
    }
    VideoCommon::SaveReads::SetHook(
        [](void* context, std::span<const u64> pages) {
            auto& vm = Hv::Vm::Get();
            if (!vm.IsReady()) {
                return u64{0};
            }
            auto& device_memory = static_cast<System*>(context)->Host1x().MemoryManager();
            std::scoped_lock lk{g_census_mutex};
            vm.StartReadTraceEpoch(~u64{0});
            Hv::t_read_census_pass = true;
            for (size_t i = 0; i < pages.size();) {
                size_t j = i + 1;
                while (j < pages.size() && pages[j] == pages[j - 1] + 1) {
                    ++j;
                }
                device_memory.ArmReadTraps(pages[i] << Core::DEVICE_PAGEBITS, (j - i) << Core::DEVICE_PAGEBITS);
                i = j;
            }
            Hv::t_read_census_pass = false;
            vm.CommitReadTraces();
            return ~u64{0} - vm.ReadTraceCounters().budget_left;
        },
        [](void* context, u64 device) {
            const u64 guest = static_cast<System*>(context)->Host1x().MemoryManager().GuestPageOf(device);
            return guest != 0 && Hv::Vm::Get().ClearReadTrace(guest);
        },
        &system);
}
#endif

void RegisterReadCensus(System& system) {
    if (!Prov::Enabled()) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, [&system] {
        // Begin: a fresh census (the window's first present listener arms it). End (still On()):
        // disarm everything and leave no budget, so nothing is armed in the drain after it.
        Prov::AddWindowListener([](bool begin) {
            std::scoped_lock lk{g_census_mutex};
            Hv::Vm::Get().ClearAllReadTraces();
            if (begin) {
                g_census_cursor = 0;
                g_census_epoch = 0;
            }
        });
        // Present listeners also run in the drain after the window: nothing is armed there.
        Prov::AddPresentListener([&system](u64) {
            if (Prov::On()) {
                ArmReadCensus(system);
            }
        });
    });
}

/// EDEN_NX2_HV_REGS_CHECK=<n> (default 0, off): where registers stay in the vCPU, every n-th return also
/// runs the old full copy alongside and compares (ArmHypervisor::RegsCheck).
u64 RegsCheckPeriod() {
    static const u64 period = [] {
        const char* value = std::getenv("EDEN_NX2_HV_REGS_CHECK");
        return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{0};
    }();
    return period;
}

// Checker totals over all cores (logged every 2^20 / 2^16 checks and in the stats line).
std::atomic<u64> g_regs_checks{};
std::atomic<u64> g_regs_mismatches{};
std::atomic<u64> g_counter_checks{};
std::atomic<u64> g_counter_mismatches{};
std::atomic<u64> g_counter_check_max_lag{};

std::string HexBytes(const u8* data, u64 size) {
    std::string out;
    out.reserve(size * 2);
    for (u64 i = 0; i < size; ++i) {
        fmt::format_to(std::back_inserter(out), "{:02x}", data[i]);
    }
    return out;
}

} // namespace

struct ArmHypervisor::Vcpu {
    hv_vcpu_t id{}; ///< The host thread's Hv::HostVcpu, which destroys it.
    hv_vcpu_exit_t* exit{};
    bool created{};
    u64 ttbr0{~u64{0}};
    u64 seen_tlb{};  ///< 0: never acknowledged (generations start at 1).
    u64 seen_code{}; ///< 0: never acknowledged (generations start at 1).
    bool force_flush{true};
    /// A fault met this vCPU's own stale entry for this page (access only gained since): the next
    /// entry invalidates the page alone in api mode (FlushPageAtEntry). ~0: none.
    u64 flush_page{~u64{0}};
    /// The interface whose guest registers this vCPU holds (registers kept in the vCPU): another one
    /// running on this host thread (another process) writes its own whole.
    const ArmHypervisor* regs_owner{};
};

/// A fault on `page` met this vCPU's own stale TLB entry, or its access changed: invalidate it at
/// the next entry. The api path: that page alone (a second page: everything), as every
/// permission loss was invalidated in place; kick path (API turned off): everything.
void ArmHypervisor::FlushPageAtEntry(Vcpu& vcpu, u64 page) {
    if (vcpu.flush_page == ~u64{0} || vcpu.flush_page == page) {
        vcpu.flush_page = page;
    } else {
        vcpu.force_flush = true;
    }
}

ArmHypervisor::ArmHypervisor(System& system, Kernel::KProcess* process, std::size_t core_index)
    : ArmInterface{true}, m_system{system}, m_process{process}, m_core_index{core_index} {
    const char* stats = std::getenv("EDEN_NX2_HYPERVISOR_STATS");
    m_stats_enabled = stats != nullptr && stats[0] == '1';
    // Registers stay in the vCPU across returns to the kernel (an SVC reads X0-X7 from it and
    // writes back the ones it changed, a context switch reads them whole, another thread's
    // context is written whole). Not single-core: one host thread runs every core's interface
    // while each keeps a current thread.
    m_keep_allowed = system.Kernel().IsMulticore();
    LOG_INFO(Core_ARM, "Hypervisor: core {} runs natively{}", core_index,
             m_stats_enabled ? ", exit statistics on" : "");
    RegisterReadCensus(system);
#ifdef NX2_COH_DIAG
    RegisterSaveReads(system);
#endif
#ifdef NX2_COH_DIAG
    VideoCommon::GateDiag::write_protected = [](u64 guest) { return Hv::Vm::Get().WriteProtected(guest); };
#endif
    m_prof = Hv::Gprof::Enabled();
    if (m_prof) {
        Hv::Gprof::Start(system);
    }
}

ArmHypervisor::~ArmHypervisor() = default;

ArmHypervisor::Vcpu& ArmHypervisor::ThreadVcpu() {
    // A vCPU only runs on the host thread that created it: fetch it through FiberSafeTls, since
    // the guest thread calling here may have moved to this host thread since its last call.
    static thread_local Vcpu tls_vcpu;
    return *Common::FiberSafeTls([] { return &tls_vcpu; });
}

ArmHypervisor::Vcpu& ArmHypervisor::CurrentVcpu() {
    Vcpu& vcpu = ThreadVcpu();
    auto& vm = Hv::Vm::Get();
    if (!vcpu.created) {
        // This thread may own a vCPU already (it changed mappings before it ran guest code).
        Hv::HostVcpu* const host = Hv::CurrentHostVcpu(true);
        if (host == nullptr) {
            LOG_CRITICAL(Core_ARM, "Hypervisor: hv_vcpu_create failed");
            return vcpu;
        }
        vcpu.id = static_cast<hv_vcpu_t>(host->id);
        vcpu.exit = static_cast<hv_vcpu_exit_t*>(host->exit);
        vcpu.created = true;
        hv_vcpu_set_trap_debug_exceptions(vcpu.id, false);
        hv_vcpu_set_vtimer_mask(vcpu.id, true);
    }
    if (vcpu.ttbr0 != vm.Ttbr0()) {
        // New address space (first run, or another application): configure the translation.
        const u64 sctlr = SctlrRes1 | SctlrM | SctlrC | SctlrI | SctlrDze | SctlrUct | SctlrNTwi |
                          SctlrNTwe | SctlrUci;
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_MAIR_EL1, 0xFF);
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_TCR_EL1, vm.Tcr());
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_TTBR0_EL1, vm.Ttbr0());
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_TTBR1_EL1, vm.Ttbr1());
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_VBAR_EL1, Hv::Vm::StubVa);
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_CPACR_EL1, 0b11ULL << 20); // FP/SIMD at EL0
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_CNTKCTL_EL1, 0); // counter reads trap to EL1
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_MDSCR_EL1, 0);
        hv_vcpu_set_sys_reg(vcpu.id, HV_SYS_REG_SCTLR_EL1, sctlr);
        // The stub's counter: CNTVCT_EL0 is then mach_absolute_time, GetCNTPCT's input.
        hv_vcpu_set_vtimer_offset(vcpu.id, 0);
        vcpu.ttbr0 = vm.Ttbr0();
        vcpu.force_flush = true;
    }
    return vcpu;
}

void ArmHypervisor::WriteState(Vcpu& vcpu) {
    const hv_vcpu_t id = vcpu.id;
    for (u32 i = 0; i < 31; ++i) {
        hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), m_ctx.x[i]);
    }
    hv_vcpu_set_reg(id, HV_REG_FPCR, m_ctx.fpcr);
    hv_vcpu_set_reg(id, HV_REG_FPSR, m_ctx.fpsr);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_SP_EL0, m_ctx.sp);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_TPIDR_EL0, m_ctx.tpidr_el0);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_TPIDRRO_EL0, m_ctx.tpidrro_el0);
    for (u32 i = 0; i < 32; ++i) {
        hv_simd_fp_uchar16_t value;
        std::memcpy(&value, m_ctx.v[i].data(), sizeof(value));
        hv_vcpu_set_simd_fp_reg(id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), value);
    }
}

void ArmHypervisor::ReadState(Vcpu& vcpu) const {
    ReadRegisters(vcpu.id, m_ctx);
}

void ArmHypervisor::ReadRegisters(u64 vcpu_id, Context& ctx) {
    const auto id = static_cast<hv_vcpu_t>(vcpu_id);
    for (u32 i = 0; i < 31; ++i) {
        hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), &ctx.x[i]);
    }
    u64 value{};
    hv_vcpu_get_reg(id, HV_REG_FPCR, &value);
    ctx.fpcr = static_cast<u32>(value);
    hv_vcpu_get_reg(id, HV_REG_FPSR, &value);
    ctx.fpsr = static_cast<u32>(value);
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &ctx.sp);
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_TPIDR_EL0, &ctx.tpidr_el0);
    for (u32 i = 0; i < 32; ++i) {
        hv_simd_fp_uchar16_t q;
        hv_vcpu_get_simd_fp_reg(id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), &q);
        std::memcpy(ctx.v[i].data(), &q, sizeof(q));
    }
}

bool ArmHypervisor::VcpuHoldsRegs() const {
    return m_vcpu_valid && m_live_vcpu->regs_owner == this;
}

void ArmHypervisor::SyncContext() const {
    if (m_ctx_valid) {
        return;
    }
    // Only the host thread that owns a vCPU can read it: the kernel calls this on the core's own.
    const bool holds = VcpuHoldsRegs();
    if (holds && &ThreadVcpu() == m_live_vcpu) {
        ReadRegisters(m_live_vcpu->id, m_ctx);
        m_ctx_valid = true;
        if (m_stats_enabled) {
            m_stats.regs_reads++;
        }
        return;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_CRITICAL(Core_ARM, "Hypervisor: core {}'s guest registers {}", m_core_index,
                     holds ? "read from another host thread (stale copy)"
                           : "were lost from its vCPU");
    }
    if (!holds) {
        m_ctx_valid = true;
    }
}

std::optional<std::pair<u64, u32>> ArmHypervisor::CounterRollback(Vcpu& vcpu, u64 pc) {
    if (pc < Hv::Vm::StubVa + VectorLowerSync * 0x80 || pc >= Hv::Vm::CounterTableEndVa) {
        return std::nullopt;
    }
    const hv_vcpu_t id = vcpu.id;
    u64 esr{};
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_ESR_EL1, &esr);
    const auto rollback = Hv::Vm::CounterRollbackAt(pc, esr);
    if (!rollback) {
        return std::nullopt;
    }
    if (rollback->restore_x01) {
        u64 x0{}, x1{};
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_TPIDR_EL1, &x0);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL1, &x1);
        hv_vcpu_set_reg(id, HV_REG_X0, x0);
        hv_vcpu_set_reg(id, HV_REG_X1, x1);
    }
    // The read completes here, as the trap path answers it: Rt gets GetClockTicks.
    if (const u32 rt = (esr >> 5) & 31; rt != 31) {
        hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + rt),
                        m_system.CoreTiming().GetClockTicks());
    }
    u64 elr{}, spsr{};
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_ELR_EL1, &elr);
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_SPSR_EL1, &spsr);
    return std::pair{rollback->elr_advanced ? elr : elr + 4, static_cast<u32>(spsr & NzcvMask)};
}

HaltReason ArmHypervisor::LeaveRun(Vcpu& vcpu, HaltReason reason) {
    if (m_stats_enabled && True(reason & HaltReason::SupervisorCall)) {
        m_svc_return_ns = NowNs();
        m_svc_switched = false;
    }
    if (!m_keep_now) {
        ReadState(vcpu);
        if (m_stats_enabled) {
            m_stats.regs_reads++;
        }
        m_ctx_valid = true;
        m_vcpu_valid = false;
        return reason;
    }
    // The registers stay in the vCPU (m_ctx_valid false since the entry).
    if (const u64 period = RegsCheckPeriod(); period != 0 && ++m_check_returns % period == 0) {
        m_check.armed = true;
        ReadRegisters(vcpu.id, m_check.shadow);
        m_check.shadow.tpidrro_el0 = m_ctx.tpidrro_el0;
    }
    return reason;
}

void ArmHypervisor::CheckMismatch(const char* where, u32 reg, u64 expected, u64 actual) const {
    g_regs_mismatches.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        LOG_ERROR(Core_ARM, "hvsvc regs check: core {} {} reg {} expected {:#x} got {:#x}",
                  m_core_index, where, reg, expected, actual);
    }
}

void ArmHypervisor::CheckEntry(Vcpu& vcpu) {
    // What the old full write would have left in the vCPU against what it holds now. Register
    // numbers: 0-30 X, 31 SP, 32 TPIDR_EL0, 33 TPIDRRO_EL0, 34 FPCR, 35 FPSR, 40+n Vn (low half),
    // 80+n Vn (high half).
    m_check.armed = false;
    Context now{};
    ReadRegisters(vcpu.id, now);
    hv_vcpu_get_sys_reg(vcpu.id, HV_SYS_REG_TPIDRRO_EL0, &now.tpidrro_el0);
    const Context& old = m_check.shadow;
    for (u32 i = 0; i < 31; ++i) {
        if (now.x[i] != old.x[i]) {
            CheckMismatch("entry", i, old.x[i], now.x[i]);
        }
    }
    const std::array<std::pair<u64, u64>, 5> scalars{{{old.sp, now.sp},
                                                      {old.tpidr_el0, now.tpidr_el0},
                                                      {old.tpidrro_el0, now.tpidrro_el0},
                                                      {old.fpcr, now.fpcr},
                                                      {old.fpsr, now.fpsr}}};
    for (u32 i = 0; i < scalars.size(); ++i) {
        if (scalars[i].first != scalars[i].second) {
            CheckMismatch("entry", 31 + i, scalars[i].first, scalars[i].second);
        }
    }
    for (u32 i = 0; i < 32; ++i) {
        for (u32 half = 0; half < 2; ++half) {
            if (now.v[i][half] != old.v[i][half]) {
                CheckMismatch("entry", 40 * (half + 1) + i, old.v[i][half], now.v[i][half]);
            }
        }
    }
    const u64 checks = g_regs_checks.fetch_add(1, std::memory_order_relaxed) + 1;
    if (checks % 1048576 == 0) {
        LOG_INFO(Core_ARM, "hvsvc regs check: {} checks, {} mismatches", checks,
                 g_regs_mismatches.load(std::memory_order_relaxed));
    }
}

void ArmHypervisor::EmulateSystemRegister(Vcpu& vcpu, u64 esr) {
    const u32 iss = static_cast<u32>(esr & 0x1FF'FFFF);
    const bool is_read = (iss & 1) != 0;
    const u32 crm = (iss >> 1) & 0xF;
    const u32 rt = (iss >> 5) & 0x1F;
    const u32 crn = (iss >> 10) & 0xF;
    const u32 op1 = (iss >> 14) & 0x7;
    const u32 op2 = (iss >> 17) & 0x7;
    const u32 op0 = (iss >> 20) & 0x3;

    u64 value = 0;
    if (op0 == 3 && op1 == 3 && crn == 14 && crm == 0) {
        // CNTFRQ_EL0, CNTPCT_EL0, CNTVCT_EL0, CNTPCTSS_EL0, CNTVCTSS_EL0: the guest's counter,
        // which runs at its own frequency (19.2 MHz, 31.25 MHz for Switch 2 titles).
        value = op2 == 0 ? Common::g_wall_clock.GetGuestCNTFRQ()
                         : m_system.CoreTiming().GetClockTicks();
    } else {
        static int logged = 0;
        if (logged++ < 16) {
            LOG_WARNING(Core_ARM,
                        "Hypervisor: unhandled {} of S{}_{}_C{}_C{}_{} at {:#x}, reading zero",
                        is_read ? "read" : "write", op0, op1, crn, crm, op2, m_ctx.pc - 4);
        }
    }
    if (is_read && rt != 31) {
        hv_vcpu_set_reg(vcpu.id, static_cast<hv_reg_t>(HV_REG_X0 + rt), value);
    }
}

bool ArmHypervisor::EmulateMemoryTagging(Vcpu& vcpu, u64 pc) {
    // Apple Silicon has no MTE, so its instructions are undefined there. The emulated memory
    // keeps no tags either: tag stores only write back their base (STZG/STZ2G also zero the
    // granules, STGP stores its pair) and LDG reads tag 0, matching Dynarmic. The guest's
    // registers are in the vCPU here (SP is SP_EL0); NZCV is in m_ctx.pstate.
    const hv_vcpu_t id = vcpu.id;
    const auto get_reg_sp = [id](u32 index) {
        u64 value{};
        if (index == 31) {
            hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &value);
        } else {
            hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + index), &value);
        }
        return value;
    };
    const auto set_reg_sp = [id](u32 index, u64 value) {
        if (index == 31) {
            hv_vcpu_set_sys_reg(id, HV_SYS_REG_SP_EL0, value);
        } else {
            hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + index), value);
        }
    };
    const auto get_reg_zr = [&](u32 index) { return index == 31 ? u64{0} : get_reg_sp(index); };

    auto& memory = m_process->GetMemory();
    const u32 insn = memory.Read32(pc);
    const u32 rt = insn & 0x1F;
    const u32 rn = (insn >> 5) & 0x1F;
    const u64 base = get_reg_sp(rn);
    // Indexing mode, as both encodings number it: 1 post-index, 2 signed offset, 3 pre-index.
    const auto finish = [&](u32 mode, u64 offset) {
        if (mode != 2) {
            set_reg_sp(rn, base + offset);
        }
        return mode == 1 ? base : base + offset;
    };

    if ((insn & 0xFF200000) == 0xD9200000) {
        // STG, STZG, ST2G, STZ2G, LDG
        const u32 opc = (insn >> 22) & 3;
        const u32 mode = (insn >> 10) & 3;
        const u64 offset = static_cast<u64>(static_cast<s64>(static_cast<u64>(insn) << 43) >> 55)
                           << 4;
        if (mode == 0) {
            if (opc != 1) {
                return false; // STZGM, STGM, LDGM: EL1 only
            }
            if (rt != 31) {
                set_reg_sp(rt, get_reg_zr(rt) & ~(u64{0xF} << 56));
            }
            return true;
        }
        const u64 address = finish(mode, offset);
        if ((opc & 1) != 0) {
            static constexpr std::array<u8, 32> zeros{};
            memory.WriteBlock(address, zeros.data(), opc == 3 ? 32 : 16);
        }
        return true;
    }
    const u32 rd = rt;
    // With tag access disabled, IRG, ADDG and SUBG insert the tag 0 into bits 59:56.
    constexpr u64 TagMask = u64{0xF} << 56;
    const auto add_tagged = [&](bool subtract) {
        // ADDG, SUBG: the tag offset is ignored, the address offset is imm6 granules.
        const u64 offset = static_cast<u64>((insn >> 16) & 0x3F) << 4;
        set_reg_sp(rd, (subtract ? base - offset : base + offset) & ~TagMask);
        return true;
    };
    if ((insn & 0xFFE0FC00) == 0x9AC01000) {
        // IRG: the random tag is always 0.
        set_reg_sp(rd, base & ~TagMask);
        return true;
    }
    if ((insn & 0xFFE0FC00) == 0x9AC01400) {
        // GMI: Xn's tag is 0, so the exclusion mask gains bit 0. Xd and Xm are XZR when 31.
        if (rd != 31) {
            set_reg_sp(rd, get_reg_zr((insn >> 16) & 0x1F) | 1);
        }
        return true;
    }
    if ((insn & 0xFFC0C000) == 0x91800000) {
        return add_tagged(false);
    }
    if ((insn & 0xFFC0C000) == 0xD1800000) {
        return add_tagged(true);
    }
    if ((insn & 0xFE400000) == 0x68000000 && ((insn >> 23) & 3) != 0) {
        // STGP
        const u32 rt2 = (insn >> 10) & 0x1F;
        const u64 offset = static_cast<u64>(static_cast<s64>(static_cast<u64>(insn) << 42) >> 57)
                           << 4;
        const u64 address = finish((insn >> 23) & 3, offset);
        memory.Write64(address, get_reg_zr(rt));
        memory.Write64(address + 8, get_reg_zr(rt2));
        return true;
    }
    if ((insn & 0xDFE0FC00) == 0x9AC00000) {
        // SUBP, SUBPS: subtract the 56-bit addresses; Xn and Xm are SP when 31, Xd is XZR.
        const auto untag = [](u64 value) {
            return static_cast<u64>(static_cast<s64>(value << 8) >> 8);
        };
        const u64 lhs = untag(base);
        const u64 rhs = untag(get_reg_sp((insn >> 16) & 0x1F));
        const u64 result = lhs - rhs;
        if (rd != 31) {
            set_reg_sp(rd, result);
        }
        if ((insn & (1U << 29)) != 0) {
            const u64 n = result >> 63;
            const u64 z = result == 0 ? 1 : 0;
            const u64 c = lhs >= rhs ? 1 : 0;
            const u64 v = ((lhs ^ rhs) & (lhs ^ result)) >> 63;
            m_ctx.pstate = static_cast<u32>((n << 31) | (z << 30) | (c << 29) | (v << 28));
        }
        return true;
    }
    return false;
}

void ArmHypervisor::TakeGuestSample(Vcpu& vcpu, u64 pc, u64 cpsr) {
    const hv_vcpu_t id = vcpu.id;
    Hv::Gprof::Sample sample{};
    sample.t_ns = NowNs();
    sample.tid = m_thread != nullptr ? m_thread->GetThreadId() : 0;
    sample.core = static_cast<u32>(m_core_index);
    sample.el = (cpsr & 0xF) == 0 ? 0 : 1;
    sample.pc = pc;
    sample.pstate = cpsr;
    sample.tpidrro = m_ctx.tpidrro_el0;
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_ELR_EL1, &sample.elr);
    hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &sample.sp);
    for (u32 i = 0; i < 31; ++i) {
        hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), &sample.x[i]);
    }
    // Frame records {previous fp, lr}, read from the backing directly; a bad FP ends the walk.
    auto& vm = Hv::Vm::Get();
    u64 fp = sample.x[29];
    while (sample.frames < sample.stack.size() && fp != 0 && (fp & 0xF) == 0) {
        const auto state = vm.Query(fp);
        const u8* record =
            state.mapped && state.readable ? vm.BackingPointer(state.paddr, 16) : nullptr;
        if (record == nullptr) {
            break;
        }
        u64 next_fp = 0;
        u64 return_address = 0;
        std::memcpy(&next_fp, record, sizeof(next_fp));
        std::memcpy(&return_address, record + 8, sizeof(return_address));
        if (return_address == 0) {
            break;
        }
        sample.stack[sample.frames++] = return_address;
        if (next_fp <= fp) {
            break;
        }
        fp = next_fp;
    }
    if (m_thread != nullptr && Hv::Gprof::NeedThreadName(sample.tid)) {
        Hv::Gprof::NoteThread(sample.tid, GetThreadName(m_thread).value_or(""));
    }
    Hv::Gprof::AddSample(sample);
}

void ArmHypervisor::RecordTracedAccess(Vcpu& vcpu, u64 esr, u64 far, u64 elr, u64 paddr,
                                       bool is_write) {
    auto& vm = Hv::Vm::Get();
    // Only the vCPU that disarms the page records it; the access is retried either way. A store
    // leaves the page for the next census pass to re-arm (the first read may still come).
    const bool cleared = vm.ClearReadTrace(far, is_write && Prov::On());
#ifdef NX2_COH_DIAG
    if (cleared && VideoCommon::SaveReads::on && paddr >= DramMemoryMap::Base) {
        VideoCommon::SaveReads::Touched(paddr - DramMemoryMap::Base, is_write);
    }
#endif
    if (!cleared || !Prov::On()) {
        return;
    }
    const u64 tid = m_thread != nullptr ? m_thread->GetThreadId() : 0;

    // The device address of the page (the first alias, if several map it).
    std::optional<u64> device_address;
    u32 aliases = 0;
    if (paddr >= DramMemoryMap::Base) {
        Common::ScratchBuffer<u32> scratch;
        m_system.Host1x().MemoryManager().ApplyOpOnPAddr(
            paddr - DramMemoryMap::Base, scratch, [&](DAddr address) {
                if ((address >> Core::DEVICE_PAGEBITS) == 0) {
                    return; // No device mapping.
                }
                if (!device_address) {
                    device_address = address;
                }
                ++aliases;
            });
    }

    if (!Prov::On()) {
        return;
    }
    if (is_write) {
        Prov::Rec("cwr", R"("c":{},"tid":{},"pc":"{:x}","va":"{:x}","da":"{:x}","al":{})",
                  m_core_index, tid, elr, far, device_address.value_or(0), aliases);
        return;
    }

    // ISV: the syndrome holds the access size; without it (pairs, SIMD&FP), 16 bytes are shown.
    const bool size_valid = ((esr >> 24) & 1) != 0;
    const u64 size = size_valid ? u64{1} << ((esr >> 22) & 3) : 0;
    const u64 shown = std::min<u64>(size != 0 ? size : 16, (PageMask + 1) - (far & PageMask));
    // The bytes straight from the DRAM backing: what the guest reads after the retry.
    const u8* backing = vm.BackingPointer(paddr, shown);
    const std::string raw = backing != nullptr ? HexBytes(backing, shown) : std::string{};

    u64 fp = 0;
    u64 lr = 0;
    hv_vcpu_get_reg(vcpu.id, static_cast<hv_reg_t>(HV_REG_X0 + 29), &fp);
    hv_vcpu_get_reg(vcpu.id, static_cast<hv_reg_t>(HV_REG_X0 + 30), &lr);
    // Frame records {previous fp, lr}, read from the backing directly (no guest memory path).
    std::string bt;
    for (u32 frame = 0; frame < 8 && fp != 0 && (fp & 0xF) == 0; ++frame) {
        const auto state = vm.Query(fp);
        const u8* record = state.mapped ? vm.BackingPointer(state.paddr, 16) : nullptr;
        if (record == nullptr) {
            break;
        }
        u64 next_fp = 0;
        u64 return_address = 0;
        std::memcpy(&next_fp, record, sizeof(next_fp));
        std::memcpy(&return_address, record + 8, sizeof(return_address));
        if (return_address == 0) {
            break;
        }
        fmt::format_to(std::back_inserter(bt), "{}\"{:x}\"", bt.empty() ? "" : ",",
                       return_address);
        if (next_fp <= fp) {
            break;
        }
        fp = next_fp;
    }

    std::string extra;
    if (device_address) {
        const u64 da = *device_address;
        const u64 span = std::max<u64>(shown, 1);
        fmt::format_to(std::back_inserter(extra), R"(,"gw":{})",
                       Tegra::Nx2IsGpuWritten(da) ? 1 : 0);
        if (const auto writer = Prov::LastWriter(da, span)) {
            fmt::format_to(std::back_inserter(extra),
                           R"(,"wr":{{"s":{},"k":{},"b":"{:x}","e":"{:x}"}})", writer->seq,
                           writer->kind, writer->begin, writer->end);
        } else {
            extra += R"(,"wr":null)";
        }
        const CensusMode mode = GetCensusMode();
        if (mode != CensusMode::Observe) {
            auto* const rasterizer = m_system.GPU().Renderer().ReadRasterizer();
            const bool modified = rasterizer != nullptr &&
                                  rasterizer->MustFlushRegion(da, span,
                                                              VideoCommon::CacheType::BufferCache);
            fmt::format_to(std::back_inserter(extra), R"(,"gpumod":{})", modified ? 1 : 0);
            if (mode == CensusMode::Flush && backing != nullptr) {
                static_cast<void>(m_system.GPU().OnCPURead(da, span));
                const std::string after = HexBytes(backing, shown);
                fmt::format_to(std::back_inserter(extra), R"(,"new":"{}","chg":{})", after,
                               after != raw ? 1 : 0);
            }
        }
    }

    Prov::Rec("crd",
              R"("c":{},"tid":{},"pc":"{:x}","lr":"{:x}","bt":[{}],"va":"{:x}","pa":"{:x}",)"
              R"("da":"{:x}","al":{},"size":{},"raw":"{}"{})",
              m_core_index, tid, elr, lr, bt, far, paddr, device_address.value_or(0), aliases,
              size, raw, extra);
}

namespace {
// EDEN_NX2_PERF_TRIGGER: why a precise store's page stayed protected. Low bits: the code; bit 6:
// a used range of a 16 MiB+ buffer; bit 7: that range's own uses had completed. TexQuery: bit 6
// set when no image was GPU-modified, only query results were unsynced.
namespace StoreRefusal {
enum : u8 { Other, Busy, Alias, StillCached, Cache = 8 }; // Cache + Nx2Perf::XferRefusal
constexpr u8 UsedBig = 1 << 6;
constexpr u8 UsedRangeFree = 1 << 7;
constexpr u8 QueryOnly = 1 << 6;
} // namespace StoreRefusal

/// Pages whose transfer failed lately (any core), and until when not to try again: a failure
/// mostly means the GPU still uses the page, for a while.
struct FailedTransfer {
    std::atomic<u64> page{~u64{0}};
    std::atomic<s64> until{};
    std::atomic<u8> reason{}; ///< StoreRefusal code (EDEN_NX2_PERF_TRIGGER accounting)
    std::atomic<u8> lock_streak{}; ///< Lock refusals of the page in a row, less one
};
std::array<FailedTransfer, 4096> g_failed_transfers;

FailedTransfer& FailedTransferSlot(u64 page) {
    return g_failed_transfers[((page >> 12) * 0x9E3779B97F4A7C15ULL) >> 52];
}

bool TransferFailedLately(u64 page, u8* reason = nullptr) {
    const FailedTransfer& failed = FailedTransferSlot(page);
    if (failed.page.load(std::memory_order_relaxed) != page ||
        NowNs() >= failed.until.load(std::memory_order_relaxed)) {
        return false;
    }
    if (reason != nullptr) {
        *reason = failed.reason.load(std::memory_order_relaxed);
    }
    return true;
}

/// lock_timed_out: TryTransferGpuOwnership's cache-lock retry ran out of time (Lock refusals);
/// lock_spin_ns: how long it retried them (t_xfer_lock_spin_ns).
void NoteTransferFailed(u64 page, u8 reason, bool lock_timed_out = false, u64 lock_spin_ns = 0) {
    // Busy cache locks are let go soon (the worker's back thread holds them per recorded draw, a
    // few us): TryTransferGpuOwnership retried them already (~20 us, a read 100 us:
    // EDEN_NX2_HV_READ_LOCK_RETRY_US), so try the page again after as long as that spin, at
    // least 20 us, and twice as long after each further Lock refusal in a row whose retry ran
    // out (up to 500 us or the spin, until a transfer of the page succeeds): a page whose locks
    // stayed held for a whole read retry is not retried by the other cores at once. A refusal
    // without such a spin (a download waits for the page, or a retry ran out lately) keeps the
    // page's streak. A use, mark or pending transfer of the page's range lasts longer.
    constexpr u8 lock_busy =
        StoreRefusal::Cache + static_cast<u8>(VideoCommon::Nx2Perf::XferRefusal::Lock);
    constexpr u8 max_lock_streak = 5; // 20 us << 5 > 500 us
    const s64 lock_base = (std::max)(s64{20'000}, static_cast<s64>(lock_spin_ns));
    FailedTransfer& failed = FailedTransferSlot(page);
    const bool short_backoff = reason == lock_busy;
    u8 streak = 0;
    if (short_backoff && failed.page.load(std::memory_order_relaxed) == page &&
        failed.reason.load(std::memory_order_relaxed) == lock_busy) {
        const u8 last = failed.lock_streak.load(std::memory_order_relaxed);
        streak = (std::min)(static_cast<u8>(last + (lock_timed_out ? 1 : 0)), max_lock_streak);
    }
    const s64 backoff = short_backoff ? (std::min)(lock_base << streak,
                                                   (std::max)(lock_base, s64{500'000}))
                                      : s64{500'000};
    failed.page.store(page, std::memory_order_relaxed);
    failed.until.store(NowNs() + backoff, std::memory_order_relaxed);
    failed.reason.store(reason, std::memory_order_relaxed);
    failed.lock_streak.store(streak, std::memory_order_relaxed);
}

/// A transfer of the page succeeded: its next Lock refusal backs off for the shortest time again.
/// Called under the page's CachedWriteLock, as a transfer's refusal of the page is noted (an
/// emulated store's StillCached comes after its own transfer): a newer failure of the page is not
/// erased. The exchange leaves another page's newer entry in the slot alone.
void NoteTransferDone(u64 page) {
    u64 expected = page;
    FailedTransferSlot(page).page.compare_exchange_strong(expected, ~u64{0},
                                                          std::memory_order_relaxed);
}

void CountStoreRefusal(u8 reason) {
    using VideoCommon::Nx2Perf::Add;
    using VideoCommon::Nx2Perf::Counter;
    using VideoCommon::Nx2Perf::XferRefusal;
    const u8 code = reason & 0x3F;
    switch (code) {
    case StoreRefusal::Busy:
        return;
    case StoreRefusal::Alias:
        Add(Counter::HvStoreRefAlias);
        return;
    case StoreRefusal::StillCached:
        Add(Counter::HvStoreXferStillCached);
        return;
    default:
        break;
    }
    if (code < StoreRefusal::Cache) {
        return;
    }
    switch (static_cast<XferRefusal>(code - StoreRefusal::Cache)) {
    case XferRefusal::Lock:
        break;
    case XferRefusal::TexQuery:
        Add(Counter::HvStoreRefTexQuery);
        break;
    case XferRefusal::Unregistered:
        Add(Counter::HvStoreRefUnregistered);
        break;
    case XferRefusal::Mark:
        Add(Counter::HvStoreRefMark);
        break;
    case XferRefusal::Used:
        break;
    case XferRefusal::Pending:
        Add(Counter::HvStoreRefPending);
        break;
    case XferRefusal::Exclusion:
        break;
    case XferRefusal::Compare:
        break;
    default:
        break;
    }
}

/// The caches' reason for a refused read transfer (a StoreRefusal code), as CountStoreRefusal
/// counts the stores'. Busy, Alias and StillCached have read counters of their own.
void CountReadRefusal(u8 reason) {
    using VideoCommon::Nx2Perf::Add;
    using VideoCommon::Nx2Perf::Counter;
    using VideoCommon::Nx2Perf::XferRefusal;
    const u8 code = reason & 0x3F;
    if (code < StoreRefusal::Cache) {
        return;
    }
    switch (static_cast<XferRefusal>(code - StoreRefusal::Cache)) {
    case XferRefusal::Lock:
        break;
    case XferRefusal::TexQuery:
        break;
    case XferRefusal::Mark:
        Add(Counter::HvReadRefMark);
        break;
    case XferRefusal::Used:
        break;
    case XferRefusal::Pending:
        break;
    case XferRefusal::Exclusion:
        break;
    case XferRefusal::Compare:
        break;
    case XferRefusal::Unregistered:
        break;
    default:
        break;
    }
}

/// The page each vCPU is flushing for a read fault (EDEN_NX2_PERF_TRIGGER): a read of a page
/// another vCPU is flushing at the same time is hv_read_slow_dup_page.
struct SlowReadPage {
    std::atomic<u64> page{~u64{0}};
};
std::array<SlowReadPage, Core::Hardware::NUM_CPU_CORES> g_slow_read_pages;

int OwnershipMode() {
    // 1: on, 2: on, and each transfer is checked against a waiting download.
    static const int mode = [] {
        const char* check = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
        return check != nullptr && check[0] == '1' ? 2 : 1;
    }();
    return mode;
}

/// Waits until `lock` is free, without keeping it (the transfer takes it itself): spins for
/// 20 us, then sleeps in short slices for up to 200 us more. A std::mutex has no timed lock, and
/// an unbounded wait could stall the core behind a holder that waits for a cache lock. Whether
/// it was free in time. A slice never sleeps past the end, but macOS may oversleep it: the time
/// is checked after every slice, so an oversleep ends the wait at its next attempt.
bool WaitPageLock(std::mutex& lock) {
    constexpr s64 SpinNs = 20'000;
    constexpr s64 GiveUpNs = SpinNs + 200'000;
    const s64 start = NowNs();
    while (true) {
        if (lock.try_lock()) {
            lock.unlock();
            return true;
        }
        const s64 waited = NowNs() - start;
        if (waited >= GiveUpNs) {
            return false;
        }
        if (waited < SpinNs) {
            // As the cache-lock retry (TryTransferGpuOwnership): isb between attempts keeps the
            // holder's cache line from being taken from it all the time.
            for (u32 spin = 0; spin < 16; ++spin) {
                asm volatile("isb" ::: "memory");
            }
        } else {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds{(std::min)(s64{10'000}, GiveUpNs - waited)});
        }
    }
}
} // namespace

u8 ArmHypervisor::LastRefusal() const {
    switch (m_transfer_refusal) {
    case TransferRefusal::Busy:
        return StoreRefusal::Busy;
    case TransferRefusal::Alias:
        return StoreRefusal::Alias;
    case TransferRefusal::Cache: {
        namespace Perf = VideoCommon::Nx2Perf;
        const auto refusal = Perf::t_xfer_refusal;
        u8 code = static_cast<u8>(StoreRefusal::Cache + static_cast<u8>(refusal));
        if (refusal == Perf::XferRefusal::Used) {
            code |= Perf::t_xfer_used_big ? StoreRefusal::UsedBig : 0;
            code |= Perf::t_xfer_used_range_free ? StoreRefusal::UsedRangeFree : 0;
        } else if (refusal == Perf::XferRefusal::TexQuery && Perf::t_xfer_query_only) {
            code |= StoreRefusal::QueryOnly;
        }
        return code;
    }
    default:
        return StoreRefusal::Other;
    }
}

bool ArmHypervisor::TransferOwnership(u64 page, u64 page_paddr) {
    m_transfer_refusal = TransferRefusal::Cache;
    VideoCommon::Nx2Perf::t_xfer_refusal = VideoCommon::Nx2Perf::XferRefusal::None;
    VideoCommon::Nx2Perf::t_xfer_lock_retried = false;
    VideoCommon::Nx2Perf::t_xfer_lock_spin_ns = 0;
    VideoCommon::Nx2Perf::t_xfer_lock_timed_out = false;
    VideoCommon::Nx2Perf::t_xfer_query_only = false;
    const auto fail = [&] {
        NoteTransferFailed(page, LastRefusal(), VideoCommon::Nx2Perf::t_xfer_lock_timed_out,
                           VideoCommon::Nx2Perf::t_xfer_lock_spin_ns);
        return false;
    };
    // Only a page with one device alias.
    if (page_paddr < DramMemoryMap::Base) {
        m_transfer_refusal = TransferRefusal::Alias;
        return fail();
    }
    // A download still owes the page bytes: it stays closed whatever the caches give up, so the store is
    // emulated (gate rule 1; its bytes are cut out of the download, rule 5).
    if (Common::PageGate::Load((page_paddr - DramMemoryMap::Base) >> Memory::YUZU_PAGEBITS).Owed()) {
        VideoCommon::Nx2Perf::t_xfer_refusal = VideoCommon::Nx2Perf::XferRefusal::Pending;
        return fail();
    }
    const u8* const guest = m_process->GetMemory().GetPointerSilent(page);
    if (guest == nullptr) {
        m_transfer_refusal = TransferRefusal::Alias;
        return fail();
    }
    // No CPU write to the page (its collect and its store, Memory::HandleRasterizerWrite) may
    // run while the pending writes are read and GPU bytes are copied back. Busy: skip, don't wait.
    std::unique_lock page_lock{Core::Memory::CachedWriteLock(guest), std::try_to_lock};
    if (!page_lock.owns_lock()) {
        m_transfer_refusal = TransferRefusal::Busy;
        return false;
    }
    u64 device_page = 0;
    u32 aliases = 0;
    m_system.Host1x().MemoryManager().ApplyOpOnPAddr(
        page_paddr - DramMemoryMap::Base, m_alias_scratch, [&](DAddr address) {
            if ((address >> Core::DEVICE_PAGEBITS) != 0) {
                device_page = address & ~PageMask;
                ++aliases;
            }
        });
    if (aliases != 1) {
        m_transfer_refusal = TransferRefusal::Alias;
        return fail();
    }
    m_transfer_refusal = TransferRefusal::Cache;
    m_transfer_device_page = device_page;
    // Only asked for when GPU bytes are to be copied back.
    u64 cpu_chunks = 0;
    const std::function<bool(u64&)> pending_chunks = [&](u64& mask) {
        for (auto& manager : m_system.GetGPUDirtyMemoryManager()) {
            if (!manager.PendingChunks(device_page, mask)) {
                return false;
            }
        }
        cpu_chunks = mask;
        return true;
    };
    auto& gpu = m_system.GPU();
    if (OwnershipMode() != 2) {
        if (!gpu.TryTransferGpuOwnership(device_page, PageMask + 1, pending_chunks, nullptr,
                                         m_transfer_for_read)) {
            return fail();
        }
        NoteTransferDone(page); // under page_lock
        return true;
    }

    // EDEN_NX2_HV_OWNERSHIP_CHECK: on the GPU thread, so no GPU work comes in between, predict
    // the transfer, then do what the precise stores replace (a download that waits for the GPU,
    // then the CPU owns the page) and compare.
    std::array<u8, PageMask + 1> predicted;
    std::array<u8, PageMask + 1> downloaded;
    std::array<u8, PageMask + 1> before;
    bool transferable = false;
    std::string described;
    // The refusal diagnostics are the GPU thread's TLS: carried over to this one (LastRefusal).
    namespace Perf = VideoCommon::Nx2Perf;
    Perf::XferRefusal xfer_refusal{};
    bool used_big = false;
    bool used_range_free = false;
    bool lock_retried = false;
    bool lock_timed_out = false;
    u64 lock_spin_ns = 0;
    gpu.RunSynchronized([&] {
        // The page stays protected until OnCacheInvalidation, and the GPU thread runs this: the
        // guest bytes change only by the download in between.
        auto* const rasterizer = gpu.Renderer().ReadRasterizer();
        transferable = rasterizer->TryTransferGpuOwnership(device_page, predicted.size(),
                                                           pending_chunks, predicted.data(),
                                                           false);
        xfer_refusal = Perf::t_xfer_refusal;
        used_big = Perf::t_xfer_used_big;
        used_range_free = Perf::t_xfer_used_range_free;
        lock_retried = Perf::t_xfer_lock_retried;
        lock_spin_ns = Perf::t_xfer_lock_spin_ns;
        lock_timed_out = Perf::t_xfer_lock_timed_out;
        if (!transferable) {
            return;
        }
        described = rasterizer->DescribeGpuOwnership(device_page, predicted.size());
        std::memcpy(before.data(), guest, before.size());
        rasterizer->FlushRegion(device_page, predicted.size(), VideoCommon::CacheType::BufferCache);
        std::memcpy(downloaded.data(), guest, downloaded.size());
        for (u64 at = 0; at < predicted.size(); ++at) {
            if (((cpu_chunks >> (at >> 6)) & 1) != 0) {
                Common::GuestBytes::Test(guest)[at] = predicted[at]; // the download overwrote CPU writes not applied yet
            }
        }
        rasterizer->OnCacheInvalidation(device_page, predicted.size());
    });
    Perf::t_xfer_refusal = xfer_refusal;
    Perf::t_xfer_used_big = used_big;
    Perf::t_xfer_used_range_free = used_range_free;
    Perf::t_xfer_lock_retried = lock_retried;
    Perf::t_xfer_lock_spin_ns = lock_spin_ns;
    Perf::t_xfer_lock_timed_out = lock_timed_out;
    if (!transferable) {
        return fail();
    }
    NoteTransferDone(page); // under page_lock
    if (described.empty()) {
        // Not GPU-written: nothing is copied, and the download has nothing to write either.
        return true;
    }
    static std::atomic<u64> checked{};
    static std::atomic<u64> mismatches{};
    // Copied wrong: bytes the transfer changed. Missed: bytes only the download changed.
    u64 differing = 0;
    u64 copied_wrong = 0;
    u64 first = 0;
    for (u64 at = 0; at < predicted.size(); ++at) {
        if (((cpu_chunks >> (at >> 6)) & 1) == 0 && downloaded[at] != predicted[at]) {
            first = differing++ == 0 ? at : first;
            copied_wrong += predicted[at] != before[at] ? 1 : 0;
        }
    }
    const u64 count = checked.fetch_add(1) + 1;
    if (differing != 0) {
        if (mismatches.fetch_add(1) < 32) {
            LOG_ERROR(Core_ARM,
                      "Hypervisor core {}: ownership transfer MISMATCH page {:#x} da {:#x}: {} "
                      "bytes differ ({} copied wrong), first at +{:#x} ({:#04x} downloaded, "
                      "{:#04x} predicted, {:#04x} before), cpu chunks {:#018x}; {}",
                      m_core_index, page, device_page, differing, copied_wrong, first,
                      downloaded[first], predicted[first], before[first], cpu_chunks, described);
        }
    }
    if ((count & 0x3FF) == 0) {
        LOG_INFO(Core_ARM, "Hypervisor: ownership transfer check: {} GPU-written pages checked, {} mismatches",
                 count, mismatches.load());
    }
    return true;
}

#ifdef NX2_COH_DIAG
/// The bytes a load or store of A64 touches; 0: another instruction (diagnosis: VideoCommon::Conflicts).
static constexpr u32 AccessBytes(u32 i) {
    const u32 top = i >> 30;
    const bool simd = (i >> 26 & 1) != 0;
    if ((i & 0x3A000000) == 0x28000000) { // pairs
        return 2 * (simd ? 4U << top : top == 2 ? 8U : 4U);
    }
    if ((i & 0x3A000000) == 0x38000000) { // one register, atomics
        return simd && top == 0 && (i >> 23 & 1) != 0 ? 16U : 1U << top;
    }
    if ((i & 0x3F000000) == 0x08000000) { // exclusives, ordered, compare-and-swap
        const bool pair = (i >> 21 & 1) != 0 && ((i >> 23 & 1) == 0); // (LDXP, STXP; CASP by its own size bit)
        return pair ? 2 * (top >= 2 ? 1U << top : 4U << top) : 1U << top;
    }
    if ((i & 0xBFBF0000) == 0x0C000000 || (i & 0xBFA00000) == 0x0C800000) { // whole vectors
        const u32 op = i >> 12 & 15;
        const u32 count = op == 7 ? 1 : op == 10 || op == 8 ? 2 : op == 6 || op == 4 ? 3 : op == 2 || op == 0 ? 4 : 0;
        return count * ((i >> 30 & 1) != 0 ? 16 : 8);
    }
    return 0;
}
#endif

void ArmHypervisor::NoteLandingWait(u64 page, u64 pc) {
    constexpr s64 Gap = 500'000'000;     // longer without a request: another wait
    constexpr s64 Limit = 2'000'000'000; // a copy lands within milliseconds
    const s64 now = NowNs();
    if (page != m_rescue_page || pc != m_rescue_pc || now - m_rescue_last > Gap) {
        m_rescue_page = page;
        m_rescue_pc = pc;
        m_rescue_since = now;
        m_rescue_row = 0;
    }
    m_rescue_last = now;
    if (++m_rescue_row == 4) {
        VideoCommon::GateDiag::Add(VideoCommon::GateDiag::Key::ForcedLongRow);
    }
    if (now - m_rescue_since <= Limit) [[likely]] {
        return;
    }
    m_rescue_since = now;
    static std::mutex mutex;
    static const Kernel::KProcess* session{};
    static std::vector<u64> pages; // warned of in this session
    std::scoped_lock lock{mutex};
    if (session != m_process) {
        session = m_process;
        pages.clear();
    }
    if (std::ranges::find(pages, page) == pages.end()) {
        pages.push_back(page);
        LOG_WARNING(Core_ARM, "Hypervisor: the access at {:#x} has waited over 2 s for page {:#x}: GPU downloads "
                              "to it keep coming, or one has not landed", pc, page);
    }
}

/// Whether an instruction that faulted as a store can read the place too: exclusives and compare-and-swap (not STLR and STLLR, plain
/// stores of that class), or an atomic of LSE.
static constexpr bool AlsoReads(u32 instruction) {
    const u32 plain = instruction & 0x3FFFFC00;
    return ((instruction & 0x3F000000) == 0x08000000 && plain != 0x089FFC00 && plain != 0x089F7C00) ||
           (instruction & 0x3F200C00) == 0x38200000;
}

ArmHypervisor::Resolution ArmHypervisor::HandleDataAbort(Vcpu& vcpu, u64 esr, u64 far, u64 elr) {
    const bool is_write = ((esr >> 6) & 1) != 0;
    const u64 page = far & ~PageMask;
    // Every outcome but a stale-TLB retry ends a run of them (the guard counts consecutive ones).
    bool stale_retry = false;
    SCOPE_EXIT {
        if (!stale_retry) {
            ResetStaleRetry();
        }
    };

    auto& vm = Hv::Vm::Get();
    auto state = vm.Query(far);
    if (!state.mapped && VideoCommon::Nx2Perf::HvTlbiRequested()) {
        // A break-before-make in Vm::Map (the api path) clears the entry for a moment.
        state = vm.QuerySettled(far);
    }
    if (state.mapped && state.traced) {
        // A read census trace (only armed in a provenance window): record the access, disarm the
        // page and retry it, which then meets the page's other protections as usual.
        RecordTracedAccess(vcpu, esr, far, elr, state.paddr, is_write);
        FlushPageAtEntry(vcpu, page);
        return Resolution::Continue;
    }
    if (state.mapped && state.leased && (is_write || state.lease_blocks_read)) {
        // Direct guest memory the GPU reads or writes in flight: wait for that GPU work, then
        // retry natively. A lease bit nobody holds any more is cleared. A read of a page leased
        // for writes only faulted for another reason (a cache's read protection): handled below,
        // the lease stays.
        const auto clear = [](u64 lease_page, u64 offset) {
            Hv::Vm::Get().LiftStaleLease(lease_page, offset);
        };
        if (Common::Nx2Direct::g_lease_wait == nullptr || state.paddr < DramMemoryMap::Base) {
            clear(page, state.paddr - DramMemoryMap::Base);
        } else {
#ifdef NX2_COH_DIAG
            VideoCommon::Conflicts::t_access = {elr, AccessBytes(m_process->GetMemory().Read32(elr))};
#endif
            Common::Nx2Direct::g_lease_wait(state.paddr - DramMemoryMap::Base, is_write, clear,
                                            page);
        }
        FlushPageAtEntry(vcpu, page);
        return Resolution::Continue;
    }
    if (state.mapped) {
        const bool allowed = is_write ? state.writable : state.readable;
        // A translation, access flag or permission fault (DFSC 0x04-0x0F), or a TLB conflict
        // (0x30): the kinds a TLB flush can clear. Others (an alignment fault, say) are
        // violations at once.
        const u32 dfsc = static_cast<u32>(esr & 0x3F);
        const bool tlb_fault = (dfsc >= 0x04 && dfsc <= 0x0F) || dfsc == 0x30;
        if (allowed && tlb_fault) {
            // The tables already allow it: a stale TLB entry. Flush and retry, unless 8 retries
            // in a row of this instruction on this page (no other exit between them, each within
            // 100 us of the last, the VM's TLB generation unchanged; a repeat at the same site
            // already flushes everything) did not clear it: then it
            // is handled as a violation below instead of hanging the core. The page is part of
            // the key so a loop meeting stale entries on successive pages is never skipped; the
            // generation, so a hot site that meets one stale entry per protect/unprotect cycle
            // (each protect bumps it) is never counted as stuck: only a fault the forced flush
            // did not clear with no mapping change since repeats with the same generation.
            if (m_prof) {
                Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::StaleTlb, elr, far);
            }
            const s64 now = NowNs();
            // Api-mode revocations count as generations: they bump none.
            const u64 generation = vm.TlbGeneration() + vm.TlbiRevocations();
            // The same instruction and page again soon: the page-only flush did not clear it.
            const bool same_site = elr == m_last_stale_pc && page == m_last_stale_page &&
                                   now - m_last_stale_ns <= 100'000;
            if (same_site && generation == m_last_stale_generation) {
                ++m_stale_repeats;
            } else {
                m_last_stale_pc = elr;
                m_last_stale_page = page;
                m_last_stale_generation = generation;
                m_stale_repeats = 0;
            }
            m_last_stale_ns = now;
            // The page alone first; a repeat flushes everything.
            if (!same_site) {
                FlushPageAtEntry(vcpu, page);
            } else {
                vcpu.force_flush = true;
            }
            if (m_stale_repeats < 8) {
                stale_retry = true;
                return Resolution::Continue;
            }
        } else if (allowed) {
            // Not a fault a flush clears: a violation (below).
        } else if (const u64 memory_page = (state.paddr - DramMemoryMap::Base) >> Core::DEVICE_PAGEBITS;
                   Common::EarlyDone::on && state.cached && state.paddr >= DramMemoryMap::Base &&
                   (is_write ? Common::PageGate::Load(memory_page).IsShut() && AlsoReads(m_process->GetMemory().Read32(elr))
                             : Common::PageGate::Load(memory_page).IsShut() || !Settings::values.use_reactive_flushing.GetValue())) {
            // A "done" was told before a save owed to the page has landed, or a window write there is through: who looks waits. (Only a store
            // goes on below: it takes its own bytes out of the save, and the page stays closed to reads. A read that finds the page shut no
            // longer has met an address that was left closed when it was opened: OpenToReads puts that right.)
#ifdef NX2_COH_DIAG
            Common::EarlyDone::t_read = {state.paddr - DramMemoryMap::Base, AccessBytes(m_process->GetMemory().Read32(elr)), elr};
#endif
            if (!m_system.GPU().Renderer().ReadRasterizer()->OpenShutPage(memory_page)) {
                std::this_thread::sleep_for(std::chrono::milliseconds{1}); // (the stop check, as WaitOwnership)
            }
            FlushPageAtEntry(vcpu, page);
            return Resolution::Continue;
        } else if (state.cached) {
            // Gate rule 7, the late opening: nothing opened the page when its last reason went. Asked before a
            // transfer or a flush: with nothing to give up they would leave the page closed for good. A read asks
            // too (reactive flushing blocks it): without a count and a debt guest memory has every byte.
            if (state.paddr >= DramMemoryMap::Base &&
                !m_system.Host1x().MemoryManager().GateClosedHint((state.paddr - DramMemoryMap::Base) & ~PageMask) &&
                CachedFaultPage{m_system, m_process, page}.Clear(false)) {
                VideoCommon::GateDiag::Add(VideoCommon::GateDiag::Key::LateOpened);
                FlushPageAtEntry(vcpu, page);
                return Resolution::Continue;
            }
            if (is_write) {
                // EDEN_NX2_PERF_TRIGGER: why the page stays protected (StoreRefusal).
                u8 refusal = StoreRefusal::Other;
                const auto transfer = [&] {
                    const bool done = TransferOwnership(page, state.paddr & ~PageMask);
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvStoreLockSpinNs,
                                              VideoCommon::Nx2Perf::t_xfer_lock_spin_ns);
                    return done;
                };
                using VideoCommon::GateDiag::Plant;
                const Plant plant =
                    VideoCommon::GateDiag::TakePlant(page, (state.paddr - DramMemoryMap::Base) >> Core::DEVICE_PAGEBITS);
                if (plant != Plant::None) {
                    // (EDEN_NX2_GATE_TEST: neither a transfer nor the emulation helps this store)
                } else if (TransferFailedLately(page, &refusal)) {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvStoreBackoff);
                } else if (transfer()) {
                    ++m_stats.transfers;
                    if (m_prof) {
                        m_prof_cost = Hv::Gprof::Cost::Transfer;
                        Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Transfer, elr, far);
                    }
                    if (vm.Query(far).writable) {
                        // The page is the CPU's now: retry the store natively.
                        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvStoreXfer);
                        FlushPageAtEntry(vcpu, page);
                        return Resolution::Continue;
                    }
                    // Another cache still protects it: emulate the store as before, and
                    // don't try again for a while.
                    refusal = StoreRefusal::StillCached;
                    NoteTransferFailed(page, refusal);
                    if (VideoCommon::CohCensus::on &&
                        Common::Nx2Direct::MapRefs((state.paddr - DramMemoryMap::Base) >> 12) == 1) {
                        // (at another guest address the page can be open all the while)
                        VideoCommon::CohCensus::NoteStillClosed(m_transfer_device_page);
                    }
                } else {
                    refusal = LastRefusal();
                }
                CountStoreRefusal(refusal);
                auto& memory = m_process->GetMemory();
                const u32 instruction = plant == Plant::None ? memory.Read32(elr) : 0;
                // Only the registers a store can use go back and forth (every exit that hands
                // the context on reads it whole first): the general ones and SP, and the SIMD&FP
                // ones only for their loads and stores (bit 26 of the load/store group). A store
                // changes at most general registers (base writeback, atomics' results) and SP.
                const hv_vcpu_t id = vcpu.id;
                const auto read_all = [&] {
                    for (u32 i = 0; i < 31; ++i) {
                        hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), &m_ctx.x[i]);
                    }
                };
                std::optional<Common::EarlyDone::EmulationScope> emulates;
                if (Common::EarlyDone::on) {
                    // From here on no "done" is told early. One told before has its leases in the page table.
                    emulates.emplace();
                    if (vm.Query(far).leased) {
                        FlushPageAtEntry(vcpu, page);
                        return Resolution::Continue; // (the store faults again and waits)
                    }
                }
                bool have_all = false;
                if (const auto code = Hv::StoreBatch::Recognise(memory, elr, instruction)) {
                    // A recognised memset/memcpy: run its stores into this page in one exit.
                    read_all();
                    have_all = true;
                    Hv::StoreBatch::State batch{m_ctx.x, elr,
                                                static_cast<u32>(m_ctx.pstate & NzcvMask)};
                    const u64 steps =
                        Hv::StoreBatch::Run(memory, *code, batch, page, m_core_index);
                    if (steps != 0) {
                        for (u32 i = 0; i < 31; ++i) {
                            if (batch.x[i] != m_ctx.x[i]) {
                                m_ctx.x[i] = batch.x[i];
                                hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i),
                                                batch.x[i]);
                            }
                        }
                        m_ctx.pc = batch.pc;
                        m_ctx.pstate =
                            static_cast<u32>((m_ctx.pstate & ~NzcvMask) | batch.nzcv);
                        ++m_stats.precise_stores;
                        ++m_stats.store_batches;
                        m_stats.batch_steps += steps;
                        if (m_prof) {
                            m_prof_cost = Hv::Gprof::Cost::PreciseBatch;
                            Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::PreciseBatch,
                                               elr, far);
                        }
                        return Resolution::Continue;
                    }
                } else if (const auto plan =
                               Hv::StoreBatch::PlanRun(memory, elr, instruction)) {
                    // A straight-line run of stores: run it in one exit, reading only the
                    // registers it names.
                    Hv::StoreBatch::RunState run;
                    for (u32 i = 0; i < 31; ++i) {
                        if (((plan->gpr_mask >> i) & 1) != 0) {
                            hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i),
                                            &m_ctx.x[i]);
                        }
                    }
                    run.x = m_ctx.x;
                    if (plan->sp) {
                        hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &m_ctx.sp);
                    }
                    run.sp = m_ctx.sp;
                    for (u32 i = 0; i < 32; ++i) {
                        if (((plan->simd_mask >> i) & 1) != 0) {
                            hv_simd_fp_uchar16_t q;
                            hv_vcpu_get_simd_fp_reg(
                                id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), &q);
                            std::memcpy(m_ctx.v[i].data(), &q, sizeof(q));
                        }
                    }
                    run.v = m_ctx.v;
                    run.pc = elr;
                    run.nzcv = static_cast<u32>(m_ctx.pstate & NzcvMask);
                    const u64 steps =
                        Hv::StoreBatch::RunStraight(memory, *plan, run, page, m_core_index);
                    if (steps != 0) {
                        for (u32 i = 0; i < 31; ++i) {
                            if (((plan->gpr_mask >> i) & 1) != 0 && run.x[i] != m_ctx.x[i]) {
                                m_ctx.x[i] = run.x[i];
                                hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i),
                                                run.x[i]);
                            }
                        }
                        m_ctx.pc = run.pc;
                        m_ctx.pstate =
                            static_cast<u32>((m_ctx.pstate & ~NzcvMask) | run.nzcv);
                        ++m_stats.precise_stores;
                        ++m_stats.store_runs;
                        m_stats.run_steps += steps;
                        if (m_prof) {
                            m_prof_cost = Hv::Gprof::Cost::PreciseBatch;
                            Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::PreciseRun,
                                               elr, far);
                        }
                        return Resolution::Continue;
                    }
                }
                if (!have_all) {
                    if ((instruction & 0x3F000000) == 0x08000000) {
                        read_all(); // exclusives and CAS(P): register pairs
                    } else {
                        // Rt, Rn, Rt2 and Rm: the only general registers other stores name. The
                        // rest of m_ctx.x is stale, but only changed registers are written back.
                        for (const u32 shift : {0U, 5U, 10U, 16U}) {
                            const u32 r = (instruction >> shift) & 31;
                            if (r != 31) {
                                hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + r),
                                                &m_ctx.x[r]);
                            }
                        }
                    }
                }
                hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &m_ctx.sp);
                const bool load_store = (instruction & 0x0A000000) == 0x08000000;
                const bool uses_simd = !load_store || ((instruction >> 26) & 1) != 0;
                if (uses_simd) {
                    // A SIMD&FP load/store names Rt, up to three registers after it (LD/ST2-4
                    // and multiple-structure forms) and Rt2 (pairs); anything else gets all.
                    u32 simd_regs = ~0U;
                    if (load_store) {
                        const u32 rt = instruction & 31;
                        simd_regs = 1U << ((instruction >> 10) & 31);
                        for (u32 i = 0; i < 4; ++i) {
                            simd_regs |= 1U << ((rt + i) & 31);
                        }
                    }
                    for (u32 i = 0; i < 32; ++i) {
                        if (((simd_regs >> i) & 1) == 0) {
                            continue;
                        }
                        hv_simd_fp_uchar16_t q;
                        hv_vcpu_get_simd_fp_reg(id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), &q);
                        std::memcpy(m_ctx.v[i].data(), &q, sizeof(q));
                    }
                }
                const auto x_before = m_ctx.x;
                const u64 sp_before = m_ctx.sp;
                const auto v_before = m_ctx.v;
                const auto next_pc = ExecuteMemoryInstruction(
                    memory, instruction, m_ctx.x, m_ctx.v, m_ctx.sp, elr,
                    [](u64 address) { return Hv::Vm::Get().GuestWritable(address); });
                if (next_pc) {
                    // Keep the GPU-owned page protected and record only the CPU's actual write.
                    m_ctx.pc = *next_pc;
                    for (u32 i = 0; i < 31; ++i) {
                        if (m_ctx.x[i] != x_before[i]) {
                            hv_vcpu_set_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), m_ctx.x[i]);
                        }
                    }
                    if (m_ctx.sp != sp_before) {
                        hv_vcpu_set_sys_reg(id, HV_SYS_REG_SP_EL0, m_ctx.sp);
                    }
                    if (uses_simd) {
                        for (u32 i = 0; i < 32; ++i) {
                            if (m_ctx.v[i] != v_before[i]) {
                                hv_simd_fp_uchar16_t value;
                                std::memcpy(&value, m_ctx.v[i].data(), sizeof(value));
                                hv_vcpu_set_simd_fp_reg(id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), value);
                            }
                        }
                    }
                    VideoCommon::GateDiag::StoredAlone(instruction);
                    ++m_stats.precise_stores;
                    if (m_prof) {
                        m_prof_cost = Hv::Gprof::Cost::PreciseStore;
                        Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::PreciseStore, elr, far);
                    }
                    return Resolution::Continue;
                }
                emulates.reset(); // (the opening below can wait for landings)
                // The store cannot be emulated, so the page cannot stay protected
                const bool opened = CachedFaultPage{m_system, m_process, page}.ForceOpen(false, far);
                if (plant == Plant::None) {
                    VideoCommon::GateDiag::ForcedBy(instruction, elr, page, !opened);
                }
                if (!opened) {
                    NoteLandingWait(page, elr);
                    return Resolution::Continue;
                }
                if (m_stats.store_fallbacks++ == 0 && m_stats_enabled) {
                    LOG_INFO(Core_ARM, "Hypervisor core {}: cached store fallback {:#010x}",
                             m_core_index, instruction);
                }
                if (m_prof) {
                    m_prof_cost = Hv::Gprof::Cost::CachedFault;
                    Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::CachedWrite, elr, far);
                }
                FlushPageAtEntry(vcpu, page); // (the caches were told once, at the opening)
                return Resolution::Continue;
            }
            // The read's last transfer was refused for unsynced query results only
            // (qrw_ordered_*).
            bool query_refused = false;
            // Read buffer wait: a read fault's ordered read is deferrable
            // (CpuReadCommand::defer_wait): at its place in the stream, a buffer download that
            // would wait for the host GPU on the GPU back thread (which paces the frame) is not
            // done and its tick comes back. This core waits for it
            // (RasterizerInterface::WaitReadTick: a submit request if not submitted,
            // EDEN_NX2_READ_BUFFER_WAIT_US bound), and the access faults again: the transfer, or
            // the ordered read once more (not after MaxDeferRounds deferrals of the page in a row).
            constexpr u32 MaxDeferRounds = 3;
            const bool defer_read =
                !is_write && (page != m_deferred_page || m_deferred_rounds < MaxDeferRounds);
            if (!is_write) {
                // A read of a page the GPU caches protect (reactive flushing blocks reads of every
                // cached page): the conservative transfer a precise store gets, with all its
                // checks, for GPU work that has finished, so it never waits: GPU bytes copied back
                // except chunks with CPU writes not applied yet, the caches' WriteMemory, and the
                // read noted (NoteCpuRead) as the flush below notes it. A page with GPU-modified
                // images or unsynced query results is refused, and anything refused takes the
                // flush below.
                // Only work the GPU thread has processed has marks: a writer the guest submitted
                // but the GPU thread has not reached is not seen. A guest read ordered after that
                // writer waits for its fence first, which the GPU thread signals only after
                // processing (and the host GPU after running) it, so its marks are there. An
                // unordered read races the guest's own GPU work and gets the bytes from before
                // that writer, a value the hardware could return too. The flush's fast path
                // (TryCacheInvalidation of a page not GPU-modified) and the store transfer have
                // always decided on the same state.
                using VideoCommon::Nx2Perf::Add;
                using VideoCommon::Nx2Perf::Counter;
                m_transfer_for_read = true;
                SCOPE_EXIT {
                    m_transfer_for_read = false;
                };
                // Early query read: a read fault whose transfer the caches refused only for
                // query results not written back (no GPU-modified image) waits for the page's
                // report fences due soon and transfers the page past the others
                // (RasterizerInterface::EarlyQueryRead), instead of the ordered flush through the
                // GPU thread, which queues behind its command lists (~250 us in OoT). A page
                // backed off for unsynced query results only is tried again (pages with
                // GPU-modified images keep their backoff).
                constexpr u8 query_only_refusal =
                    StoreRefusal::Cache +
                    static_cast<u8>(VideoCommon::Nx2Perf::XferRefusal::TexQuery) +
                    StoreRefusal::QueryOnly;
                const s64 fault_start = NowNs();
                // Read buffer wait: the retry after a deferral takes the transfer, not the
                // backoff its refusal set.
                if (u8 refusal{}; TransferFailedLately(page, &refusal) &&
                                  refusal != query_only_refusal &&
                                  page != m_deferred_page) {
                    Add(Counter::HvReadXferBackoff);
                    CountReadRefusal(refusal);
                } else if (TransferOwnership(page, state.paddr & ~PageMask)) {
                    if (vm.Query(far).readable) {
                        Add(Counter::HvReadXfer);
                        if (page == m_deferred_page) {
                            m_deferred_page = ~u64{0}; // the deferred read is done
                        }
                        ++m_stats.transfers;
                        if (m_prof) {
                            m_prof_cost = Hv::Gprof::Cost::Transfer;
                            Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Transfer, elr, far);
                        }
                        FlushPageAtEntry(vcpu, page);
                        return Resolution::Continue;
                    }
                    // Another cache still protects it: the flush below handles the rest.
                    Add(Counter::HvReadXferStillCached);
                    NoteTransferFailed(page, StoreRefusal::StillCached);
                } else {
                    switch (m_transfer_refusal) {
                    case TransferRefusal::Busy: {
                        Add(Counter::HvReadXferBusy);
                        const u8* const guest = m_process->GetMemory().GetPointerSilent(page);
                        if (guest == nullptr) {
                            break;
                        }
                        Add(Counter::HvReadBusyWait);
                        const s64 wait_start = NowNs();
                        const bool freed = WaitPageLock(Core::Memory::CachedWriteLock(guest));
                        Add(Counter::HvReadBusyWaitUs,
                            static_cast<u64>(NowNs() - wait_start) / 1000);
                        if (!freed) {
                            Add(Counter::HvReadBusyTimeout);
                            break;
                        }
                        if (vm.Query(far).readable) {
                            // The holder was another core's transfer of the page. Not noted as
                            // a CPU read (NoteCpuRead): the page is CPU-owned now, and like every
                            // read of a page a transfer handed over, this one is not seen by the
                            // caches. A read transfer noted the page itself; after a store
                            // transfer, the read fault after the GPU's next write to it does.
                            Add(Counter::HvReadBusyReadable);
                            if (page == m_deferred_page) {
                                m_deferred_page = ~u64{0}; // the deferred read is done
                            }
                            if (m_prof) {
                                m_prof_cost = Hv::Gprof::Cost::Transfer;
                                Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Transfer, elr,
                                                   far);
                            }
                            FlushPageAtEntry(vcpu, page);
                            return Resolution::Continue;
                        }
                        // Once only: a page busy again goes to the flush below. A refusal
                        // here is noted for the page's backoff as any transfer's is; a page
                        // the holder's refusal put in backoff is not tried again.
                        if (TransferFailedLately(page)) {
                            Add(Counter::HvReadBusyBackoff);
                            break;
                        }
                        if (TransferOwnership(page, state.paddr & ~PageMask)) {
                            if (vm.Query(far).readable) {
                                Add(Counter::HvReadBusyRetryXfer);
                                if (page == m_deferred_page) {
                                    m_deferred_page = ~u64{0};
                                }
                                ++m_stats.transfers;
                                if (m_prof) {
                                    m_prof_cost = Hv::Gprof::Cost::Transfer;
                                    Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Transfer,
                                                       elr, far);
                                }
                                FlushPageAtEntry(vcpu, page);
                                return Resolution::Continue;
                            }
                            Add(Counter::HvReadXferStillCached);
                            NoteTransferFailed(page, StoreRefusal::StillCached);
                        } else {
                            Add(Counter::HvReadBusyRetryRefused);
                        }
                        break;
                    }
                    case TransferRefusal::Alias:
                        Add(Counter::HvReadXferAlias);
                        break;
                    default: {
                        Add(Counter::HvReadXferCache);
                        CountReadRefusal(LastRefusal());
                        using VideoCommon::Nx2Perf::XferRefusal;
                        const XferRefusal xfer = VideoCommon::Nx2Perf::t_xfer_refusal;
                        query_refused = xfer == XferRefusal::TexQuery &&
                                        VideoCommon::Nx2Perf::t_xfer_query_only;
                        // No lock is held here: the waits below block only this core.
                        if (query_refused) {
                            // Early query read.
                            if (m_system.GPU().EarlyQueryRead(m_transfer_device_page,
                                                              PageMask + 1) !=
                                VideoCore::QueryReadEarly::Pass) {
                                break;
                            }
                            VideoCommon::Nx2Perf::t_xfer_pass_queries = true;
                            const bool passed = TransferOwnership(page, state.paddr & ~PageMask);
                            VideoCommon::Nx2Perf::t_xfer_pass_queries = false;
                            if (!passed) {
                                Add(Counter::HvReadQeRefused);
                                break;
                            }
                        } else {
                            break;
                        }
                        if (!vm.Query(far).readable) {
                            // As a transfer's: another cache still protects it.
                            Add(Counter::HvReadXferStillCached);
                            Add(Counter::HvReadQeStillCached);
                            NoteTransferFailed(page, StoreRefusal::StillCached);
                            break;
                        }
                        Add(Counter::HvReadQeEarly);
                        if (page == m_deferred_page) {
                            m_deferred_page = ~u64{0};
                        }
                        VideoCommon::Nx2Perf::RaiseMax(
                            Counter::HvReadQeGapMaxUs,
                            static_cast<u64>(NowNs() - fault_start) / 1000);
                        ++m_stats.transfers;
                        if (m_prof) {
                            m_prof_cost = Hv::Gprof::Cost::Transfer;
                            Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Transfer, elr, far);
                        }
                        FlushPageAtEntry(vcpu, page);
                        return Resolution::Continue;
                    }
                    }
                }
            }
            // A page the GPU caches protect: let them see the access, as fastmem's fault handler
            // does. They unprotect the page; then the access is retried.
            if (m_prof) {
                m_prof_cost = Hv::Gprof::Cost::CachedFault;
                Hv::Gprof::AddExit(m_core_index,
                                   is_write ? Hv::Gprof::Exit::CachedWrite
                                            : Hv::Gprof::Exit::CachedRead,
                                   elr, far);
            }
            bool flushed = false; // a load's bytes are in guest memory now
            {
                if (is_write) {
                    m_process->GetMemory().InvalidateNCE(page, PageMask + 1);
                } else {
                    // A read sees the GPU's data first, as fastmem's reactive reads do (OoT: the
                    // white frames came from reads that only invalidated the page).
                    using VideoCommon::Nx2Perf::Add;
                    using VideoCommon::Nx2Perf::Counter;
                    const bool timed = VideoCommon::Nx2Perf::enabled &&
                                       m_core_index < g_slow_read_pages.size();
                    s64 start = 0;
                    if (timed) {
                        // Why reads miss the transfer: their count, their cost, and how many
                        // wait on a page another vCPU is already flushing.
                        Add(Counter::HvReadSlow);
                        for (size_t core = 0; core < g_slow_read_pages.size(); ++core) {
                            if (core != m_core_index &&
                                g_slow_read_pages[core].page.load(std::memory_order_relaxed) ==
                                    page) {
                                Add(Counter::HvReadSlowDupPage);
                                break;
                            }
                        }
                        g_slow_read_pages[m_core_index].page.store(page,
                                                                   std::memory_order_relaxed);
                        start = NowNs();
                    }
                    VideoCommon::Nx2Perf::t_query_refused_read = query_refused;
                    VideoCommon::Nx2Perf::t_read_defer_wait = defer_read;
                    VideoCommon::Nx2Perf::t_read_wait_tick = 0;
                    flushed = m_process->GetMemory().ReadInvalidateNCE(page, PageMask + 1, m_read_area);
                    VideoCommon::Nx2Perf::t_query_refused_read = false;
                    VideoCommon::Nx2Perf::t_read_defer_wait = false;
                    if (const u64 tick = VideoCommon::Nx2Perf::t_read_wait_tick; tick != 0) {
                        // Deferred at its place in the stream: nothing was flushed or
                        // invalidated, the page stays protected. Wait for the work here, then
                        // the access faults again and takes the transfer, or, refused again,
                        // this ordered read (deferred again up to MaxDeferRounds times).
                        Add(Counter::HvReadBwDeferred);
                        m_deferred_rounds = page == m_deferred_page ? m_deferred_rounds + 1 : 1;
                        m_deferred_page = page;
                        const s64 wait_start = NowNs();
                        if (!m_system.GPU().WaitReadTick(tick)) {
                            Add(Counter::HvReadBwTimeout);
                        }
                        Add(Counter::HvReadBwUs, static_cast<u64>(NowNs() - wait_start) / 1000);
                    } else {
                        m_deferred_page = ~u64{0};
                    }
                    if (timed) {
                        Add(Counter::HvReadSlowUs, static_cast<u64>(NowNs() - start) / 1000);
                        g_slow_read_pages[m_core_index].page.store(~u64{0},
                                                                   std::memory_order_relaxed);
                    }
                }
            }
            // The flush is done, and still the page can't be read: a cache keeps its count of it, or a download owes it
            // bytes. The next look would find the same, so the page is opened as for a store that can't be emulated:
            // nothing is cut, and this core sleeps while something is on its way.
            if (const auto now = vm.Query(far);
                flushed && now.cached && !now.readable && !now.traced && !now.lease_blocks_read) {
                const CachedFaultPage closed{m_system, m_process, page};
                if (!closed.Clear(false) && !closed.ForceOpen(true, far)) {
                    NoteLandingWait(page, elr);
                }
            }
            FlushPageAtEntry(vcpu, page);
            return Resolution::Continue;
        }
    }

    // A genuine access violation: skip the instruction, as native code execution does.
    if (m_prof) {
        Hv::Gprof::AddExit(m_core_index, Hv::Gprof::Exit::Violation, elr, far);
    }
    if (g_logged_faults < 64) {
        ++g_logged_faults;
        LOG_ERROR(Core_ARM, "Hypervisor: {} {} fault at {:#x}, pc {:#x} (esr {:#x})",
                  state.mapped ? "permission" : "unmapped", is_write ? "write" : "read", far, elr,
                  esr);
    }
    m_ctx.pc = elr + 4;
    return Resolution::Continue;
}

ArmHypervisor::Resolution ArmHypervisor::HandleLowerSync(Vcpu& vcpu, u64 esr, u64 far, u64 elr,
                                                         u64 spsr, HaltReason& out) {
    m_ctx.pc = elr;
    m_ctx.pstate = static_cast<u32>(spsr & NzcvMask);
    switch (ExceptionClass(esr)) {
    case EcSvc64:
        // ELR already points past the SVC.
        m_svc = static_cast<u32>(esr & 0xFFFF);
        out = HaltReason::SupervisorCall;
        return Resolution::Return;
    case EcSysReg:
        m_ctx.pc = elr + 4;
        EmulateSystemRegister(vcpu, esr);
        return Resolution::Continue;
    case EcWfx:
        m_ctx.pc = elr + 4;
        return Resolution::Continue;
    case EcDataAbortLower:
        return HandleDataAbort(vcpu, esr, far, elr);
    case EcInstructionAbortLower: {
        auto state = Hv::Vm::Get().Query(far);
        if (!state.mapped && VideoCommon::Nx2Perf::HvTlbiRequested()) {
            state = Hv::Vm::Get().QuerySettled(far); // a break-before-make in Vm::Map
        }
        if (state.mapped && state.traced) {
            // Census traces are only armed on data pages, but the page may have become code.
            Hv::Vm::Get().ClearReadTrace(far);
            vcpu.force_flush = true;
            return Resolution::Continue;
        }
        if (state.mapped && state.executable) {
            vcpu.force_flush = true;
            return Resolution::Continue;
        }
        LOG_CRITICAL(Core_ARM, "Hypervisor: instruction fetch fault at {:#x} (esr {:#x})", far,
                     esr);
        out = HaltReason::PrefetchAbort;
        return Resolution::Return;
    }
    case EcBrk64:
        out = HaltReason::InstructionBreakpoint;
        return Resolution::Return;
    case EcUnknown:
        if (EmulateMemoryTagging(vcpu, elr)) {
            m_ctx.pc = elr + 4;
            return Resolution::Continue;
        }
        LOG_CRITICAL(Core_ARM, "Hypervisor: undefined instruction {:#010x} at {:#x}",
                     m_process->GetMemory().Read32(elr), elr);
        out = HaltReason::PrefetchAbort;
        return Resolution::Return;
    default:
        LOG_CRITICAL(Core_ARM, "Hypervisor: unhandled exception class {:#x} at {:#x} (esr {:#x}, "
                     "far {:#x})", ExceptionClass(esr), elr, esr, far);
        out = HaltReason::PrefetchAbort;
        return Resolution::Return;
    }
}

void ArmHypervisor::CountAndReport(u64 run_ns) {
    m_stats.native_ns += run_ns;
    const s64 now = NowNs();
    if (m_stats.window_start_ns == 0) {
        m_stats.window_start_ns = now;
        return;
    }
    const s64 window = now - m_stats.window_start_ns;
    if (window < 10'000'000'000LL) {
        return;
    }
    const double seconds = static_cast<double>(window) / 1e9;
    const auto per_s = [seconds](u64 n) { return static_cast<u64>(static_cast<double>(n) / seconds); };
    const u64 exits = m_stats.svc + m_stats.counter + m_stats.data_abort + m_stats.interrupt +
                      m_stats.cancel + m_stats.vtimer + m_stats.other;
    LOG_INFO(Core_ARM,
             "Hypervisor core {}: native {:.0f}% of the time, {} exits/s (SVC {}, counter {}, "
             "data abort {}, interrupt {}, kick {}, vtimer {}, other {}), {} runs/s, "
             "precise stores {}/s, store fallbacks {}/s, store batches {}/s of {:.1f} instructions, "
             "store runs {}/s of {:.1f} instructions, ownership transfers {}/s, "
             "registers kept {}/s written {}/s read {}/s, SVC return {:.0f} ns, "
             "checks regs {}/{} counter {}/{}, counter rollbacks {}",
             m_core_index, 100.0 * static_cast<double>(m_stats.native_ns) / static_cast<double>(window),
             per_s(exits), per_s(m_stats.svc), per_s(m_stats.counter), per_s(m_stats.data_abort),
             per_s(m_stats.interrupt), per_s(m_stats.cancel), per_s(m_stats.vtimer),
             per_s(m_stats.other), per_s(m_stats.runs), per_s(m_stats.precise_stores),
             per_s(m_stats.store_fallbacks), per_s(m_stats.store_batches),
             m_stats.store_batches != 0 ? static_cast<double>(m_stats.batch_steps) /
                                              static_cast<double>(m_stats.store_batches)
                                        : 0.0,
             per_s(m_stats.store_runs),
             m_stats.store_runs != 0 ? static_cast<double>(m_stats.run_steps) /
                                           static_cast<double>(m_stats.store_runs)
                                     : 0.0,
             per_s(m_stats.transfers), per_s(m_stats.regs_kept), per_s(m_stats.regs_writes),
             per_s(m_stats.regs_reads),
             m_stats.svc_returns != 0 ? static_cast<double>(m_stats.svc_ns) /
                                            static_cast<double>(m_stats.svc_returns)
                                      : 0.0,
             g_regs_mismatches.load(std::memory_order_relaxed),
             g_regs_checks.load(std::memory_order_relaxed),
             g_counter_mismatches.load(std::memory_order_relaxed),
             g_counter_checks.load(std::memory_order_relaxed), m_stats.counter_rollbacks);
    m_stats = Stats{};
    m_stats.window_start_ns = now;
}

HaltReason ArmHypervisor::RunThread(Kernel::KThread* thread) {
    if (m_break.exchange(false)) {
        return HaltReason::BreakLoop;
    }
    if (m_stats_enabled) {
        m_stats.runs++;
    }
    m_thread = thread;

    auto& vm = Hv::Vm::Get();
    Vcpu& vcpu = CurrentVcpu();
    if (!vcpu.created) {
        return HaltReason::PrefetchAbort;
    }
    const hv_vcpu_t id = vcpu.id;
    m_keep_now = m_keep_allowed;
    if (m_keep_now && VcpuHoldsRegs() && m_live_vcpu == &vcpu) {
        // The registers are still there: only a changed TLS pointer goes in.
        if (m_tpidrro_dirty) {
            hv_vcpu_set_sys_reg(id, HV_SYS_REG_TPIDRRO_EL0, m_ctx.tpidrro_el0);
        }
        if (m_stats_enabled) {
            m_stats.regs_kept++;
        }
    } else {
        SyncContext(); // an A/B phase change, or the first run
        WriteState(vcpu);
        if (m_stats_enabled) {
            m_stats.regs_writes++;
        }
    }
    if (m_check.armed) [[unlikely]] {
        CheckEntry(vcpu);
    }
    m_tpidrro_dirty = false;
    vcpu.regs_owner = this;
    m_live_vcpu = &vcpu;
    m_vcpu_valid = true;
    m_ctx_valid = false; // the run loop uses m_ctx as scratch
    m_args_read = false;
    if (m_svc_return_ns != 0 && !m_svc_switched) {
        // An SVC that came back to its thread without a context switch.
        m_stats.svc_returns++;
        m_stats.svc_ns += static_cast<u64>(NowNs() - m_svc_return_ns);
    }
    m_svc_return_ns = 0;
    ResetStaleRetry();

    m_running_vcpu.store(id, std::memory_order_relaxed);
    m_running.store(true, std::memory_order_seq_cst);
    vm.SetRunning(m_core_index, id);
    if (m_prof) {
        Hv::Gprof::SetInLoop(m_core_index, true);
    }
    SCOPE_EXIT {
        if (m_prof) {
            Hv::Gprof::SetInLoop(m_core_index, false);
        }
        vm.ClearRunning(m_core_index);
        m_running.store(false, std::memory_order_release);
    };
    if (m_break.exchange(false)) {
        return LeaveRun(vcpu, HaltReason::BreakLoop);
    }
    // Host logic (clock scaling, sync_core_speed, single core) keeps counter reads exiting.
    vm.SetCounterStub(m_system.CoreTiming().ClockTicksAreWallClock());

    bool resume_as_is = false;
    s64 prof_exit_ns = 0; // EDEN_NX2_GUEST_PROF: when the last exit came back.
    s64 stats_exit_ns = 0; // EDEN_NX2_HYPERVISOR_STATS: when the last run returned.
    auto* const sched_slot = Common::SchedClass::t_slot; // EDEN_NX2_THREAD_CENSUS / SCHED_CLASS
    while (true) {
        Common::SchedClass::Tick(sched_slot);
        if (!resume_as_is) {
            if (m_break.exchange(false)) {
                return LeaveRun(vcpu, HaltReason::BreakLoop);
            }
            // In the guest from here (before the generation is read): a lease revocation then
            // either sees this vCPU outside or waits for the generation it enters with
            // (Vm::AcknowledgeRevocation).
            vm.SetInGuest(m_core_index, true);
            // Enter through the EL1 stub, flushing the TLB if mappings lost permissions (or a
            // fault met a stale entry), and the I-cache too if code changed, since this vCPU
            // last did.
            const u64 tlb = vm.TlbGeneration();
            const u64 code = vm.CodeGeneration();
            const bool flush_code = vcpu.seen_code != code;
            // The api path: a fault's own stale entry is one page (FlushPageAtEntry); the kick
            // path flushes everything for it.
            const bool page_api =
                vcpu.flush_page != ~u64{0} && VideoCommon::Nx2Perf::HvTlbiApiOn();
            const bool flush_tlb = vcpu.force_flush || vcpu.seen_tlb != tlb ||
                                   (vcpu.flush_page != ~u64{0} && !page_api);
            const bool flush_page = page_api && !flush_tlb && !flush_code;
            if (flush_page) {
                // The stub's operand in X0, the guest's X0 in TPIDR_EL1 (restored by the stub).
                u64 x0{};
                hv_vcpu_get_reg(id, HV_REG_X0, &x0);
                hv_vcpu_set_sys_reg(id, HV_SYS_REG_TPIDR_EL1, x0);
                hv_vcpu_set_reg(id, HV_REG_X0, vcpu.flush_page >> 12);
            }
            vcpu.seen_tlb = tlb;
            vcpu.seen_code = code;
            vcpu.force_flush = false;
            vcpu.flush_page = ~u64{0};
            vm.EnterGuest(m_core_index, tlb);
            hv_vcpu_set_sys_reg(id, HV_SYS_REG_ELR_EL1, m_ctx.pc);
            hv_vcpu_set_sys_reg(id, HV_SYS_REG_SPSR_EL1, (m_ctx.pstate & NzcvMask) | SpsrEl0Masked);
            hv_vcpu_set_reg(id, HV_REG_CPSR, CpsrEl1hMasked);
            hv_vcpu_set_reg(id, HV_REG_PC,
                            flush_code   ? Hv::Vm::EntryFlushVa
                            : flush_tlb  ? Hv::Vm::EntryFlushTlbVa
                            : flush_page ? Hv::Vm::EntryFlushPageVa
                                         : Hv::Vm::EntryPlainVa);
        }
        const bool resumed = std::exchange(resume_as_is, false);
        if (resumed) {
            // Back into the guest without the entry stub (no TLB flush). In the guest first, then
            // the generation (as a normal entry): a revocation either sees it in the guest with
            // the generation its TLB really matches, and waits and kicks until it re-enters
            // through the stub, or it bumped the generation before this read.
            vm.SetInGuest(m_core_index, true);
            vm.EnterGuest(m_core_index, vcpu.seen_tlb);
            if (vcpu.force_flush || vcpu.flush_page != ~u64{0} ||
                vm.TlbGeneration() != vcpu.seen_tlb) {
                u64 cpsr{}, pc{};
                hv_vcpu_get_reg(id, HV_REG_CPSR, &cpsr);
                hv_vcpu_get_reg(id, HV_REG_PC, &pc);
                if ((cpsr & 0xF) == 0) {
                    // Stopped in guest code: enter again through the stub, which flushes. A
                    // vector before its HVC (EL1) reads no guest memory and exits right away.
                    m_ctx.pc = pc;
                    m_ctx.pstate = static_cast<u32>(cpsr & NzcvMask);
                    vm.SetInGuest(m_core_index, false);
                    continue;
                }
            }
        }

        s64 prof_run_ns = 0;
        if (m_prof) {
            prof_run_ns = NowNs();
            if (prof_exit_ns != 0) {
                Hv::Gprof::AddCost(m_core_index, m_prof_cost,
                                   static_cast<u64>(prof_run_ns - prof_exit_ns));
            }
            m_prof_cost = Hv::Gprof::Cost::None;
            Hv::Gprof::SetInGuest(m_core_index, id, true);
        }
        if (VideoCommon::Nx2Perf::wake_stamps) [[unlikely]] {
            VideoCommon::Nx2Perf::WakeGuestEntry();
        }
        if (Hv::Vm::CounterCheckMode() && !resumed) {
            m_counter_floor = m_system.CoreTiming().GetClockTicks();
        }
        const s64 run_start = m_stats_enabled ? NowNs() : 0;
        const hv_return_t run_result = hv_vcpu_run(id);
        vm.SetInGuest(m_core_index, false);
        if (m_stats_enabled) {
            const s64 run_end = NowNs();
            CountAndReport(static_cast<u64>(run_end - run_start));
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvGuestNs,
                                      static_cast<u64>(run_end - run_start));
            if (stats_exit_ns != 0) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::HvExitNs,
                                          static_cast<u64>(run_start - stats_exit_ns));
            }
            stats_exit_ns = run_end;
        }
        if (m_prof) {
            prof_exit_ns = NowNs();
            Hv::Gprof::SetInGuest(m_core_index, id, false);
            Hv::Gprof::AddRun(m_core_index, static_cast<u64>(prof_exit_ns - prof_run_ns));
        }
        if (run_result != HV_SUCCESS) {
            LOG_CRITICAL(Core_ARM, "Hypervisor: hv_vcpu_run failed");
            return LeaveRun(vcpu, HaltReason::PrefetchAbort);
        }

        const hv_vcpu_exit_t& exit = *vcpu.exit;
        switch (exit.reason) {
        case HV_EXIT_REASON_CANCELED: {
            m_stats.cancel++;
            u64 cpsr{}, pc{};
            hv_vcpu_get_reg(id, HV_REG_CPSR, &cpsr);
            hv_vcpu_get_reg(id, HV_REG_PC, &pc);
            if (m_prof) {
                m_prof_cost = Hv::Gprof::Cost::Cancel;
                if (Hv::Gprof::TakeRequest(m_core_index)) {
                    TakeGuestSample(vcpu, pc, cpsr);
                }
            }
            if ((cpsr & 0xF) == 0) {
                // Stopped in guest code: anywhere but the stale-retried instruction is progress.
                if (pc != m_last_stale_pc) {
                    ResetStaleRetry();
                }
                m_ctx.pc = pc;
                m_ctx.pstate = static_cast<u32>(cpsr & NzcvMask);
            } else if (const auto rollback = CounterRollback(vcpu, pc)) {
                // Stopped in vector 8's counter answer, which returns to EL0 without an exit:
                // the read completes on the host, and this exit is the boundary (break, TLB
                // flush) the answer would have skipped.
                m_stats.counter_rollbacks++;
                m_ctx.pc = rollback->first;
                m_ctx.pstate = rollback->second;
            } else if (pc < Hv::Vm::EntryFlushVa) {
                // Stopped in a vector before its HVC: let it deliver the exception.
                resume_as_is = true;
            } else {
                // Stopped in the entry sequence: m_ctx still holds the target, but the flush may
                // not have run. Forget the acknowledged generations (they start at 1) so the next
                // entry, in this run or after a break, flushes the TLB and I-cache.
                if (pc >= Hv::Vm::EntryFlushPageVa && pc < Hv::Vm::EntryFlushPageEndVa) {
                    // The one-page stub may not have put the guest's X0 back yet.
                    u64 x0{};
                    hv_vcpu_get_sys_reg(id, HV_SYS_REG_TPIDR_EL1, &x0);
                    hv_vcpu_set_reg(id, HV_REG_X0, x0);
                }
                vcpu.seen_tlb = 0;
                vcpu.seen_code = 0;
                vcpu.force_flush = true;
            }
            continue;
        }
        case HV_EXIT_REASON_VTIMER_ACTIVATED:
            ResetStaleRetry();
            m_stats.vtimer++;
            m_prof_cost = Hv::Gprof::Cost::Vtimer;
            hv_vcpu_set_vtimer_mask(id, true);
            resume_as_is = true;
            continue;
        case HV_EXIT_REASON_EXCEPTION:
            break;
        default:
            LOG_CRITICAL(Core_ARM, "Hypervisor: unexpected exit reason {}",
                         static_cast<u32>(exit.reason));
            return LeaveRun(vcpu, HaltReason::PrefetchAbort);
        }

        const u64 syndrome = exit.exception.syndrome;
        if (ExceptionClass(syndrome) != EcHvc64) {
            LOG_CRITICAL(Core_ARM,
                         "Hypervisor: exception to the host, syndrome {:#x}, va {:#x}, ipa {:#x}",
                         syndrome, exit.exception.virtual_address, exit.exception.physical_address);
            return LeaveRun(vcpu, HaltReason::PrefetchAbort);
        }

        u64 esr{}, far{}, elr{}, spsr{};
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_ESR_EL1, &esr);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_FAR_EL1, &far);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_ELR_EL1, &elr);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_SPSR_EL1, &spsr);

        const u64 vector = syndrome & 0xFFFF;
        if (vector != VectorLowerSync || ExceptionClass(esr) != EcDataAbortLower) {
            ResetStaleRetry(); // HandleDataAbort keeps or ends a stale-retry run itself
        }
        if (vector == Hv::Vm::CounterCheckImm) {
            // EDEN_NX2_HV_COUNTER=check: the stub wrote its answer to Rt and stepped past the MRS.
            m_stats.counter++;
            m_prof_cost = Hv::Gprof::Cost::SysReg;
            m_ctx.pc = elr;
            m_ctx.pstate = static_cast<u32>(spsr & NzcvMask);
            if (const u32 rt = (esr >> 5) & 31; rt != 31) {
                u64 value{};
                hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + rt), &value);
                const u64 now = m_system.CoreTiming().GetClockTicks();
                const u64 checks = g_counter_checks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (value < m_counter_floor || value > now) {
                    g_counter_mismatches.fetch_add(1, std::memory_order_relaxed);
                    static std::atomic<u32> logged{};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                        LOG_ERROR(Core_ARM,
                                  "hvsvc counter check: core {} stub {:#x} outside [{:#x}, {:#x}] "
                                  "(GetClockTicks before the run and now)",
                                  m_core_index, value, m_counter_floor, now);
                    }
                } else {
                    u64 lag = g_counter_check_max_lag.load(std::memory_order_relaxed);
                    while (now - value > lag && !g_counter_check_max_lag.compare_exchange_weak(
                                                    lag, now - value, std::memory_order_relaxed)) {
                    }
                }
                if (checks % 65536 == 0) {
                    LOG_INFO(Core_ARM,
                             "hvsvc counter check: {} checks, {} mismatches, max lag {} ticks",
                             checks, g_counter_mismatches.load(std::memory_order_relaxed),
                             g_counter_check_max_lag.load(std::memory_order_relaxed));
                }
            }
            continue;
        }
        if (vector == VectorLowerSync) {
            switch (ExceptionClass(esr)) {
            case EcSvc64:
                m_stats.svc++;
                break;
            case EcSysReg:
                m_stats.counter++;
                m_prof_cost = Hv::Gprof::Cost::SysReg;
                break;
            case EcDataAbortLower:
                m_stats.data_abort++;
                m_prof_cost = Hv::Gprof::Cost::DataOther; // HandleDataAbort refines it.
                break;
            case EcWfx:
                m_stats.other++;
                m_prof_cost = Hv::Gprof::Cost::Wfx;
                break;
            case EcInstructionAbortLower:
                m_stats.other++;
                m_prof_cost = Hv::Gprof::Cost::InstructionAbort;
                break;
            default:
                m_stats.other++;
                break;
            }
            HaltReason reason{};
            if (HandleLowerSync(vcpu, esr, far, elr, spsr, reason) == Resolution::Return) {
                return LeaveRun(vcpu, reason);
            }
            continue;
        }
        if (vector > VectorLowerSync) {
            // An interrupt or SError from guest code: nothing to deliver, resume it.
            m_stats.interrupt++;
            m_prof_cost = Hv::Gprof::Cost::Interrupt;
            m_ctx.pc = elr;
            m_ctx.pstate = static_cast<u32>(spsr & NzcvMask);
            continue;
        }

        // An exception in the stub itself.
        LOG_CRITICAL(Core_ARM, "Hypervisor: EL1 exception (vector {}), esr {:#x}, elr {:#x}, far {:#x}",
                     vector, esr, elr, far);
        return LeaveRun(vcpu, HaltReason::PrefetchAbort);
    }
}

HaltReason ArmHypervisor::StepThread(Kernel::KThread* thread) {
    return HaltReason::StepThread;
}

void ArmHypervisor::ClearInstructionCache() {
    Hv::Vm::Get().InvalidateAllCode();
}

void ArmHypervisor::InvalidateCacheRange(u64 addr, std::size_t size) {
    Hv::Vm::Get().SyncInstructionCache(addr, size);
}

void ArmHypervisor::GetContext(Kernel::Svc::ThreadContext& ctx) const {
    SyncContext();
    for (size_t i = 0; i < 29; ++i) {
        ctx.r[i] = m_ctx.x[i];
    }
    ctx.fp = m_ctx.x[29];
    ctx.lr = m_ctx.x[30];
    ctx.sp = m_ctx.sp;
    ctx.pc = m_ctx.pc;
    ctx.pstate = m_ctx.pstate;
    ctx.v = m_ctx.v;
    ctx.fpcr = m_ctx.fpcr;
    ctx.fpsr = m_ctx.fpsr;
    ctx.tpidr = m_ctx.tpidr_el0;
    if (m_check.armed) [[unlikely]] {
        const Context& old = m_check.shadow;
        for (u32 i = 0; i < 31; ++i) {
            if (old.x[i] != m_ctx.x[i]) {
                CheckMismatch("context", i, old.x[i], m_ctx.x[i]);
            }
        }
        if (old.sp != m_ctx.sp || old.tpidr_el0 != m_ctx.tpidr_el0 || old.fpcr != m_ctx.fpcr ||
            old.fpsr != m_ctx.fpsr || old.v != m_ctx.v) {
            CheckMismatch("context", 31, old.sp, m_ctx.sp);
        }
    }
}

void ArmHypervisor::SetContext(const Kernel::Svc::ThreadContext& ctx) {
    // The same registers as the vCPU holds (the thread that left them comes back after an idle
    // stretch): the vCPU stays valid. Anything else is written whole at the next run.
    bool same = m_ctx_valid && m_ctx.x[29] == ctx.fp && m_ctx.x[30] == ctx.lr &&
                m_ctx.sp == ctx.sp && m_ctx.tpidr_el0 == ctx.tpidr && m_ctx.fpcr == ctx.fpcr &&
                m_ctx.fpsr == ctx.fpsr && m_ctx.v == ctx.v;
    for (size_t i = 0; i < 29; ++i) {
        same = same && m_ctx.x[i] == ctx.r[i];
        m_ctx.x[i] = ctx.r[i];
    }
    m_ctx.x[29] = ctx.fp;
    m_ctx.x[30] = ctx.lr;
    m_ctx.sp = ctx.sp;
    m_ctx.pc = ctx.pc;
    m_ctx.pstate = ctx.pstate;
    m_ctx.v = ctx.v;
    m_ctx.fpcr = ctx.fpcr;
    m_ctx.fpsr = ctx.fpsr;
    m_ctx.tpidr_el0 = ctx.tpidr;
    m_ctx_valid = true;
    m_svc_switched = true;
    if (!same) {
        m_vcpu_valid = false;
    }
    if (m_check.armed) [[unlikely]] {
        const u64 tpidrro = m_check.shadow.tpidrro_el0;
        m_check.shadow = m_ctx;
        m_check.shadow.tpidrro_el0 = tpidrro;
    }
}

void ArmHypervisor::SetTpidrroEl0(u64 value) {
    if (m_ctx.tpidrro_el0 != value) {
        m_ctx.tpidrro_el0 = value;
        m_tpidrro_dirty = true;
    }
    if (m_check.armed) [[unlikely]] {
        m_check.shadow.tpidrro_el0 = value;
    }
}

void ArmHypervisor::GetSvcArguments(std::span<uint64_t, 8> args) const {
    if (!m_ctx_valid && !m_args_read) {
        // Right after the run that made the SVC, on this core's thread: X0-X7 from the vCPU.
        if (VcpuHoldsRegs()) {
            const auto id = static_cast<hv_vcpu_t>(m_live_vcpu->id);
            for (u32 i = 0; i < 8; ++i) {
                hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + i), &m_ctx.x[i]);
            }
            m_args_read = true;
        } else {
            SyncContext();
        }
    }
    for (size_t i = 0; i < 8; ++i) {
        args[i] = m_ctx.x[i];
        if (m_check.armed && m_check.shadow.x[i] != args[i]) [[unlikely]] {
            CheckMismatch("args", static_cast<u32>(i), m_check.shadow.x[i], args[i]);
        }
    }
}

void ArmHypervisor::SetSvcArguments(std::span<const uint64_t, 8> args) {
    // The vCPU gets the arguments the call changed (all of them if X0-X7 were not read).
    const bool to_vcpu = VcpuHoldsRegs();
    const bool known = m_ctx_valid || m_args_read;
    for (size_t i = 0; i < 8; ++i) {
        if (to_vcpu && (!known || m_ctx.x[i] != args[i])) {
            hv_vcpu_set_reg(static_cast<hv_vcpu_t>(m_live_vcpu->id),
                            static_cast<hv_reg_t>(HV_REG_X0 + i), args[i]);
        }
        m_ctx.x[i] = args[i];
        if (m_check.armed) [[unlikely]] {
            m_check.shadow.x[i] = args[i];
        }
    }
    if (!to_vcpu) {
        m_vcpu_valid = false;
    }
    if (!m_ctx_valid) {
        m_args_read = true;
    }
}

u32 ArmHypervisor::GetSvcNumber() const {
    return m_svc;
}

void ArmHypervisor::SignalInterrupt(Kernel::KThread* thread) {
    m_break.store(true, std::memory_order_seq_cst);
    if (m_running.load(std::memory_order_seq_cst)) {
        hv_vcpu_t id = static_cast<hv_vcpu_t>(m_running_vcpu.load(std::memory_order_relaxed));
        hv_vcpus_exit(&id, 1);
    }
}

} // namespace Core
