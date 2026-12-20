// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"

// Direct guest memory (direct storage buffers, on with the hypervisor CPU backend): the GPU
// reads and writes guest memory itself (direct windows), so guest memory is the only copy of
// those bytes. A CPU read of guest memory on the GPU thread must not see it before the GPU writes
// recorded ahead of it have run: the device memory reads check the pending GPU writes first and
// wait for their command buffer (VideoCommon::Nx2Direct).
namespace Common::Nx2Direct {

/// Some GPU write into guest memory may not have run yet.
inline std::atomic<bool> g_pending_writes{false};

/// The CPU backend of the application, set by KProcess::InitializeInterfaces before the GPU is
/// created (System::Load makes the process first). Direct guest memory needs the hypervisor: its
/// VM is attached to the application's page table, so the GPU's page leases fault guest accesses
/// (Hv::Vm::MarkLeased). Dynarmic and NCE reach guest memory past them (fastmem, page table).
enum class CpuBackend : u8 { Unknown, Unprotected, Hypervisor };
inline std::atomic<CpuBackend> g_cpu_backend{CpuBackend::Unknown};

/// VideoCommon::Nx2Direct latched direct guest memory on for this process (its first read): a
/// later application must run on the hypervisor too (KProcess::LoadFromMetadata refuses it before
/// its CPU interfaces exist: ErrorDirectMemoryNeedsRestart, the emulator needs a restart).
inline std::atomic<bool> g_direct_latched{false};

enum class ReaderMode : u8 {
    None,     ///< Not checked (guest CPU, HLE services: the guest's own fences order them)
    Recorder, ///< The thread that records GPU work: waits, submitting the work if needed
    Front,    ///< The split GPU front thread: can't submit; counts and logs a hit
};

inline thread_local ReaderMode t_reader_mode = ReaderMode::None;

/// Who reads, for the counters: 0 other, 1 DMA pusher command reads, 2 storage buffer pointer
/// words, 3 a read that must not wait (a deferred storage buffer pointer, a uniform buffer
/// snapshot whose pending bytes the GPU copies in): it sets t_read_deferred instead.
inline thread_local u8 t_reader_site = 0;

/// A site 3 read found pending GPU writes in its range and did not wait for them.
inline thread_local bool t_read_deferred = false;

/// A site 2 read (storage buffer pointer words) waited for pending GPU writes.
inline thread_local bool t_pointer_waited = false;

struct ReaderSiteScope {
    explicit ReaderSiteScope(u8 site) : previous{t_reader_site} {
        t_reader_site = site;
    }
    ~ReaderSiteScope() {
        t_reader_site = previous;
    }
    ReaderSiteScope(const ReaderSiteScope&) = delete;
    ReaderSiteScope& operator=(const ReaderSiteScope&) = delete;
    u8 previous;
};

/// Handles a read of [device_addr, device_addr + size) by this thread's mode: waits until no
/// recorded GPU write into it is unfinished (Recorder), or notes it (Front). Any thread: the
/// pending writes are looked up first (lock-free), the mode (thread-local) only for a hit.
inline void (*g_wait_gpu_writes)(u64 device_addr, u64 size) = nullptr;

/// Whether a recorded GPU write into [device_addr, device_addr + size) may not have run yet
/// (DirectMemory::WritePending). Any thread; null without direct guest memory.
inline bool (*g_write_pending)(u64 device_addr, u64 size) = nullptr;

/// Direct guest memory leases: a guest store into a page leased to the GPU (DRAM backing offset
/// `backing_offset`) waits here until the GPU work holding the lease completed, and the lease is
/// lifted. False when no lease covers the page. Set by the renderer.
/// When none does, `clear(clear_arg)` lifts the stale lease bits under the same lock that decided
/// it (a lease installed meanwhile must not be lifted).
inline bool (*g_lease_wait)(u64 backing_offset, bool is_write, void (*clear)(u64),
                            u64 clear_arg) = nullptr;

/// A kernel or HLE access of the DRAM backing [backing_offset, backing_offset + size), which
/// doesn't fault as a vCPU's does: waits for the GPU work owning it, then reserves it (no new GPU
/// ownership of it) until g_host_access_end on this thread. Returns 0 when nothing was reserved
/// (no end call), 1 reserved, 2 (only without `wait`) GPU work owns it now: nothing reserved, wait
/// with `wait` outside any lock the GPU thread takes, then retry. A blocking call can instead
/// return HostCancelled (no access or retry) or HostStopped (normal shutdown abandoned
/// an unsubmitted tick: access once without a reservation). Set by the renderer.
inline constexpr int HostCancelled = -1;
inline constexpr int HostStopped = 3;
inline int (*g_host_access_begin)(u64 backing_offset, u64 size, bool is_write, bool wait) = nullptr;
inline void (*g_host_access_end)() = nullptr;

/// Some direct range is owned by GPU work (demand ownership): writes check it.
inline std::atomic<bool> g_owned_any{false};

/// Where a lease recorded as installed may be gone (g_lease_lost).
enum class LeaseLoss : u8 {
    GuestMap,   ///< A guest page mapped without its old lease bits: DRAM backing offsets
    GuestUnmap, ///< A guest page with lease bits unmapped: DRAM backing offsets
    Device,     ///< A device (SMMU) range mapped or unmapped: device addresses
};
/// Reports a range whose direct memory leases may be gone; the renderer revalidates only the
/// ownership overlapping it before the next acknowledgement. Set by the renderer.
/// Never called under DeviceMemoryManager's mapping_guard or the VM's lock (Map and Unmap of
/// both report after releasing them), and its callee must stay a leaf (it takes only
/// DirectMemory's lost_mutex and queue_mutex): a lock taken in it under mapping_guard would
/// order against everything the GPU thread holds while it walks mappings.
inline void (*g_lease_lost)(u64 begin, u64 size, LeaseLoss source) = nullptr;

/// Guest CPU mappings of each 4 KiB page of the DRAM backing, over every process's page table
/// (Core::Memory's MapMemoryRegion / UnmapRegion keep it, saturating at 255): a lease protects
/// only the one VA it is installed on, so a page with more than one is refused (Hv::Vm::
/// MarkLeased). Owned by Core::DeviceMemory (null before it exists).
inline std::atomic<u8>* g_map_refs = nullptr;
inline u64 g_map_refs_pages = 0;
/// The counts' session: bumped by ResetMapRefs at kernel initialisation. A Core::Memory built in
/// an earlier one (a leaked process finalized late) neither counts nor reports.
inline std::atomic<u64> g_map_refs_epoch{1};
/// A saturating increment of g_map_refs[page] (seq_cst: ordered with the readers of an alias);
/// the old count (0 when untracked).
inline u8 MapRefAdd(u64 page) noexcept {
    if (g_map_refs == nullptr || page >= g_map_refs_pages) {
        return 0;
    }
    std::atomic<u8>& ref = g_map_refs[page];
    u8 old = ref.load(std::memory_order_seq_cst);
    while (old != 0xff && !ref.compare_exchange_weak(old, static_cast<u8>(old + 1),
                                                     std::memory_order_seq_cst)) {
    }
    return old;
}
/// A decrement; true when the count was already 0 (an underflow: the page is set to 255 for
/// good, never leasable again, failing closed).
inline bool MapRefRemove(u64 page) noexcept {
    if (g_map_refs == nullptr || page >= g_map_refs_pages) {
        return false;
    }
    std::atomic<u8>& ref = g_map_refs[page];
    u8 old = ref.load(std::memory_order_seq_cst);
    while (true) {
        if (old == 0xff) {
            return false;
        }
        const u8 value = old == 0 ? u8{0xff} : static_cast<u8>(old - 1);
        if (ref.compare_exchange_weak(old, value, std::memory_order_seq_cst)) {
            return old == 0;
        }
    }
}
[[nodiscard]] inline u8 MapRefs(u64 page) noexcept {
    return g_map_refs != nullptr && page < g_map_refs_pages
               ? g_map_refs[page].load(std::memory_order_seq_cst)
               : 0;
}
/// Counted guest mapping operations in progress (Memory's map, unmap and teardown of a table
/// whose epoch is current): ResetMapRefs reports one that overlaps it.
inline std::atomic<u32> g_map_refs_active{0};
/// One counted operation of a Memory of `epoch`: `counted` is whether that epoch is current
/// (raised first, then the epoch read: either ResetMapRefs sees it active, or it sees the bump).
struct MapRefsScope {
    explicit MapRefsScope(u64 epoch) noexcept {
        // An already-stale scope does not raise the count (no false report at a reset); the
        // check after the raise is the one that orders it against ResetMapRefs.
        if (epoch != g_map_refs_epoch.load(std::memory_order_relaxed)) {
            counted = false;
            return;
        }
        g_map_refs_active.fetch_add(1, std::memory_order_seq_cst);
        counted = epoch == g_map_refs_epoch.load(std::memory_order_seq_cst);
        if (!counted) {
            g_map_refs_active.fetch_sub(1, std::memory_order_seq_cst);
        }
    }
    ~MapRefsScope() {
        if (counted) {
            g_map_refs_active.fetch_sub(1, std::memory_order_seq_cst);
        }
    }
    MapRefsScope(const MapRefsScope&) = delete;
    MapRefsScope& operator=(const MapRefsScope&) = delete;
    bool counted;
};
/// A new kernel (emulation session): the epoch bumped, then every count zeroed (the backing
/// outlives sessions, an unfinalized process never gave its mappings up). The bump first: a
/// late finalize of the old session that sees it stops counting before the zeroing. Returns how
/// many pages were still counted; `*active`: counted operations of the old epoch still in
/// progress (0 expected: the old session's threads were joined at its shutdown).
inline u64 ResetMapRefs(u32* active = nullptr) noexcept {
    g_map_refs_epoch.fetch_add(1, std::memory_order_seq_cst);
    if (active != nullptr) {
        *active = g_map_refs_active.load(std::memory_order_seq_cst);
    }
    u64 counted = 0;
    if (g_map_refs != nullptr) {
        for (u64 page = 0; page < g_map_refs_pages; ++page) {
            counted += g_map_refs[page].exchange(0, std::memory_order_relaxed) != 0 ? 1 : 0;
        }
    }
    return counted;
}

/// Backing lifetime: every change of who maps a DRAM
/// backing range calls g_backing_changed (set by the renderer). It voids the GPU admissions on
/// the range at once: settled leases are forgotten, pages with GPU work in flight become orphans,
/// the lease and access memos are voided, so the next admission installs and verifies.
/// - Unmapped: a guest mapping went away (published already, or a page table torn down). Never
///   waits: the in-flight runs and their newest tick are reported through `in_flight(ctx, ...)`
///   (it only records); the kernel holds those pages with one more reference until the tick is
///   done (KMemoryManager::DeferClose), so they are not reused under the GPU.
/// - Mapping / MappingAlias: a new guest mapping, not published yet (MappingAlias: the page is
///   mapped already). A MappingAlias first takes the direct device pages over it out of direct.
///   With GPU work in flight over the range it waits for that tick (under the page-table lock),
///   bounded: 10 s, or on the recording thread, is a fatal lifetime fault (nothing is
///   published). A cancelled wait refuses the mapping; normal shutdown may proceed.
/// g_backing_tick_done(tick): whether GPU work up to `tick` completed (null: done).
/// Callers raise g_backing_users (seq_cst) before loading a hook and lower it after the call; the
/// renderer clears the hooks and waits for 0 before it goes.
enum class BackingChange : u8 { Unmapped, Mapping, MappingAlias };
using BackingInFlightFn = void (*)(void* ctx, u64 offset, u64 size, u64 tick);
using BackingChangedFn = bool (*)(u64 offset, u64 size, BackingChange change,
                                  BackingInFlightFn in_flight, void* ctx);
inline std::atomic<BackingChangedFn> g_backing_changed{nullptr};
inline std::atomic<bool (*)(u64 tick)> g_backing_tick_done{nullptr};
inline std::atomic<u32> g_backing_users{0};
/// The GPU thread stops (set before it is joined, cleared when it starts).
inline std::atomic<bool> g_gpu_stopping{false};
/// The recording thread is inside a kernel memory operation (BackSparseWrite): the lifetime
/// fault's log names it (diagnostic only).
inline std::atomic<u32> g_recorder_in_kernel{0};
/// Around a kernel memory operation the recording thread makes (nx2:gpu's GPU-only backing):
/// counted in g_recorder_in_kernel for the lifetime fault's log.
struct RecorderInKernelScope {
    RecorderInKernelScope() : counted{t_reader_mode == ReaderMode::Recorder} {
        if (counted) {
            g_recorder_in_kernel.fetch_add(1, std::memory_order_relaxed);
        }
    }
    ~RecorderInKernelScope() {
        if (counted) {
            g_recorder_in_kernel.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    RecorderInKernelScope(const RecorderInKernelScope&) = delete;
    RecorderInKernelScope& operator=(const RecorderInKernelScope&) = delete;
    bool counted;
};

/// In-flight backing runs an unmap reported (Unmapped), for the kernel's holds.
struct InFlightRun {
    u64 offset;
    u64 size;
    u64 tick;
};
using InFlightList = std::vector<InFlightRun>;
/// One g_backing_changed call (none when no renderer listens).
[[nodiscard]] inline bool NotifyBackingChanged(u64 offset, u64 size, BackingChange change,
                                 InFlightList* in_flight) {
    bool allowed = true;
    g_backing_users.fetch_add(1, std::memory_order_seq_cst);
    if (const BackingChangedFn hook = g_backing_changed.load(std::memory_order_seq_cst)) {
        allowed = hook(offset, size, change,
             [](void* ctx, u64 run_offset, u64 run_size, u64 tick) {
                 if (ctx != nullptr) {
                     static_cast<InFlightList*>(ctx)->push_back({run_offset, run_size, tick});
                 }
             },
             in_flight);
    }
    g_backing_users.fetch_sub(1, std::memory_order_seq_cst);
    return allowed;
}
/// Whether GPU work up to `tick` completed (true when no renderer listens).
[[nodiscard]] inline bool BackingTickDone(u64 tick) {
    g_backing_users.fetch_add(1, std::memory_order_seq_cst);
    const auto done = g_backing_tick_done.load(std::memory_order_seq_cst);
    const bool result = done == nullptr || done(tick);
    g_backing_users.fetch_sub(1, std::memory_order_seq_cst);
    return result;
}

/// The lease protection domain: 0 while no page table is attached to the hypervisor, else the
/// incarnation of the current attachment (Hv::Vm::Attach sets a new one, never reused; Detach
/// clears it). Leases protect only the process the device memory manager registered under it
/// (DeviceMemoryManager::RegisterProcess): its device pages are the only ones direct windows may
/// reach (HostSpan).
inline std::atomic<u64> g_lease_domain{0};

/// Changes g_lease_domain (Hv::Vm::Attach, Detach). With a device memory manager registered
/// (g_lease_domain_writer), the store is a seqlock write of its mapping generation, under its
/// mapping lock: odd bump, store, even bump. Every lookup remembered by generation (DirectMemory's
/// Resolve memo and HostRange cache, the storage binding memo) is then taken again under the new
/// domain, and a conversion whose walk saw the old domain sees the generation move
/// (BufferCache::EnsureDirect); the memo hits pay nothing. Registration and the write under
/// g_lease_domain_mutex (the manager may be destroyed meanwhile). Lock order: the VM's lock,
/// g_lease_domain_mutex, the manager's mapping lock.
inline std::mutex g_lease_domain_mutex;
inline void (*g_lease_domain_writer)(void* target, u64 domain) = nullptr;
inline void* g_lease_domain_target = nullptr;
inline void SetLeaseDomain(u64 domain) {
    std::scoped_lock lock{g_lease_domain_mutex};
    if (g_lease_domain.load(std::memory_order_relaxed) == domain) {
        return;
    }
    if (g_lease_domain_writer != nullptr) {
        g_lease_domain_writer(g_lease_domain_target, domain);
    } else {
        g_lease_domain.store(domain, std::memory_order_release);
    }
}

/// Pages of a lease request (DeviceMemoryManager::MarkLeased with mode 1 or 2) whose guest mapping
/// it could not protect, by reason (the lease_miss_*_kib counters). Every one is a guest CPU
/// access the GPU work it was requested for does not keep out.
struct LeaseMiss {
    u64 unattached{}; ///< No owner process, or its page table is not the hypervisor's
    u64 unmapped{};   ///< No CPU backing for the device page, or no valid guest PTE at its VA
    u64 pa{};         ///< The device page or the guest PTE maps another backing page than the
                      ///< one the caller resolved (a remap since): nothing installed there
    u64 aliased{};    ///< Other guest VAs map the backing page and the request admits GPU work
                      ///< (LEASE_ADMIT) or adds lease bits: not installed (the other VAs would
                      ///< stay unprotected); lowering and restores are never refused

    [[nodiscard]] bool Any() const noexcept {
        return (unattached | unmapped | pa | aliased) != 0;
    }
    [[nodiscard]] u64 Pages() const noexcept {
        return unattached + unmapped + pa + aliased;
    }
    LeaseMiss& operator+=(const LeaseMiss& other) noexcept {
        unattached += other.unattached;
        unmapped += other.unmapped;
        pa += other.pa;
        aliased += other.aliased;
        return *this;
    }
};

/// A MarkLeased mode: its protection level (0 none, 1 writes, 2 every access) in the low bits,
/// and LEASE_ADMIT for a request that admits GPU work (ArmLocked's runs, revalidation's re-arm):
/// its aliased pages are refused even when the entry has the bits already (a settled lease a new
/// alias forgot leaves them set). A restore or lowering run never has it.
inline constexpr u8 LEASE_MODE_MASK = 3;
inline constexpr u8 LEASE_ADMIT = 0x80;

/// MarkLeased without an expected backing (Hv::Vm's fault path clearing a stale bit): any page.
inline constexpr u64 NO_EXPECTED_BACKING = ~u64{0};

/// EDEN_NX2_DIRECT_TEST (fault injection for the provenance checks, test runs only): comma
/// separated tokens.
/// - foreign:<daddr>+<size> (numbers in C notation, 0x...): the device pages of that range count
///   as owned by a process no lease can protect (DeviceMemoryManager's owner check).
/// - nolease:<n>: every n-th lease installation a caller can fall back from (DirectMemory::
///   ArmLocked) is refused as if it missed (direct_refused_lease), without installing it.
/// - noleaseall:<n>: every n-th lease request a caller can fall back from is refused, also one
///   the memos or the installed protection would admit (the already-armed and commit-time
///   paths).
/// - noleasebind:<n>: every n-th compute storage admission lease (BufferCache::
///   AdmitComputeStorage, after the uniform buffers are bound) is refused: the dispatch's update
///   runs again with that slot legacy (direct_bind_rerouted, direct_reroute_passes).
/// - remapcheck:<n>: every n-th device mapping generation comparison of a shadow writer (its
///   bind's, its write-back's) reads as changed: the bind's retry and, after two, its legacy
///   path run (writer_route_remap_retries, writer_route_remap_raced), the write-back's host range
///   walk (writer_writeback_walks).
/// - wbsubmit:<n>: every n-th shadow writer write-back submits and waits (runtime.Finish) inside
///   its record window before its copy is recorded.
/// - retirehold:<n>: every n-th guest unmap event reports its first 64 pages as in flight at the
///   current tick: the kernel holds them (retire_held_kib, then retire_released_kib).
/// - aliaswait:<n>: every n-th new guest mapping waits for the oldest incomplete GPU tick when it
///   is submitted already (retire_waits).
/// - retirestuck:<n>: the n-th new guest mapping waits for a tick that never completes: the
///   lifetime fault after 10 s.
/// - stale: device Maps keep the direct bits of pages they give an unleasable owner (the retire
///   is skipped), and a foreign range turns foreign only at frame 600 (once it may be direct),
///   as a remap whose retire was lost: HostRange must find and heal the stale bits.
struct DirectTest {
    u64 foreign_begin{};
    u64 foreign_end{};
    bool stale{};
    u64 nolease_every{};     ///< 0: off
    u64 nolease_all_every{};  ///< 0: off
    u64 nolease_bind_every{}; ///< 0: off
    u64 remapcheck_every{};   ///< 0: off
    u64 wbsubmit_every{};     ///< 0: off
    u64 retirehold_every{};   ///< 0: off
    u64 aliaswait_every{};    ///< 0: off
    u64 retirestuck_every{};  ///< 0: off (the n-th, once)
    std::string rejected; ///< Tokens not understood (DeviceMemoryManager logs them)
};
[[nodiscard]] inline const DirectTest& Test() {
    static const DirectTest test = [] {
        DirectTest t{};
        const char* const value = std::getenv("EDEN_NX2_DIRECT_TEST");
        if (value == nullptr) {
            return t;
        }
        const std::string_view all{value};
        size_t at = 0;
        while (at <= all.size()) {
            const size_t comma = std::min(all.find(',', at), all.size());
            const std::string_view token = all.substr(at, comma - at);
            at = comma + 1;
            bool understood = false;
            if (token == "stale") {
                t.stale = true;
                understood = true;
            } else if (token.starts_with("nolease:") || token.starts_with("noleaseall:") ||
                       token.starts_with("noleasebind:") || token.starts_with("remapcheck:") ||
                       token.starts_with("wbsubmit:") || token.starts_with("retirehold:") ||
                       token.starts_with("aliaswait:") || token.starts_with("retirestuck:")) {
                const size_t colon = token.find(':');
                const std::string text{token.substr(colon + 1)};
                const std::string_view name = token.substr(0, colon);
                char* end = nullptr;
                const u64 every = std::strtoull(text.c_str(), &end, 0);
                if (end != text.c_str() && *end == '\0' && every != 0) {
                    (name == "noleaseall"    ? t.nolease_all_every
                     : name == "noleasebind" ? t.nolease_bind_every
                     : name == "remapcheck"  ? t.remapcheck_every
                     : name == "wbsubmit"    ? t.wbsubmit_every
                     : name == "retirehold"  ? t.retirehold_every
                     : name == "aliaswait"   ? t.aliaswait_every
                     : name == "retirestuck" ? t.retirestuck_every
                                             : t.nolease_every) = every;
                    understood = true;
                }
            } else if (token.starts_with("foreign:")) {
                const std::string text{token.substr(8)};
                char* end = nullptr;
                const u64 begin = std::strtoull(text.c_str(), &end, 0);
                if (end != text.c_str() && *end == '+') {
                    char* size_end = nullptr;
                    const u64 size = std::strtoull(end + 1, &size_end, 0);
                    if (size_end != end + 1 && *size_end == '\0' && size != 0) {
                        t.foreign_begin = begin;
                        t.foreign_end = begin + size;
                        understood = true;
                    }
                }
            }
            if (!understood && !token.empty()) {
                t.rejected += t.rejected.empty() ? "" : ",";
                t.rejected += token;
            }
        }
        return t;
    }();
    return test;
}

/// A CPU write by the recording thread into [device_addr, device_addr + size): waits for the GPU
/// work that reads or writes it in direct memory.
inline bool (*g_wait_owned_write)(u64 device_addr, u64 size) = nullptr;

/// Recorder only. A successful probe retains exclusion of non-recorder stamps
/// in `owner` through the copy. A refusal has not attempted a wait.
inline bool (*g_try_inline_write)(const u8* host, std::unique_lock<std::mutex>& owner) = nullptr;

/// Before a CPU write of device memory [device_addr, device_addr + size).
/// False cancels the store; it does not mean the bytes are unowned.
[[nodiscard]] inline bool BeforeGuestWrite(u64 device_addr, u64 size) {
    if (g_owned_any.load(std::memory_order_relaxed) &&
        t_reader_mode == ReaderMode::Recorder) [[unlikely]] {
        return g_wait_owned_write(device_addr, size);
    }
    return true;
}

/// A report or semaphore write into device memory [device_addr, device_addr + size) by a thread
/// that doesn't record GPU work (the fencing thread): reserves the bytes as a kernel/HLE access
/// (no new GPU ownership of them until g_host_access_end) when no GPU work owns them; true when
/// reserved. It never waits for the GPU (the recorder may be waiting for this thread). Set by
/// the renderer.
inline bool (*g_device_write_begin)(u64 device_addr, u64 size) = nullptr;

/// Around a report or semaphore value the CPU writes into device memory: the recorder waits for
/// the GPU work that reads or writes the bytes (BeforeGuestWrite), another thread reserves them
/// (g_device_write_begin) for the scope. Keep the scope to the write.
class DeviceWriteScope {
public:
    DeviceWriteScope(u64 device_addr, u64 size) {
        if (!g_owned_any.load(std::memory_order_relaxed)) [[likely]] {
            return;
        }
        if (t_reader_mode == ReaderMode::Recorder) {
            allowed = g_wait_owned_write(device_addr, size);
        } else if (t_reader_mode == ReaderMode::None && g_device_write_begin != nullptr) {
            reserved = g_device_write_begin(device_addr, size);
        }
    }
    [[nodiscard]] explicit operator bool() const noexcept {
        return allowed;
    }
    ~DeviceWriteScope() {
        if (reserved) [[unlikely]] {
            g_host_access_end();
        }
    }
    DeviceWriteScope(const DeviceWriteScope&) = delete;
    DeviceWriteScope& operator=(const DeviceWriteScope&) = delete;

private:
    bool allowed{true}; // Independent of the fencing thread's optional reservation.
    bool reserved{};
};

/// Before a CPU read of device memory [device_addr, device_addr + size). The hook reads this
/// thread's mode only when a write is pending in the range: most reads skip the thread-local.
inline void BeforeGuestRead(u64 device_addr, u64 size) {
    if (g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
        if (const auto hook = g_wait_gpu_writes) {
            hook(device_addr, size);
        }
    }
}

/// legacycost census (EDEN_NX2_LC_MAPS): device memory mapped (`mapped`) or about to be unmapped,
/// from DeviceMemoryManager::Map / Unmap. Set once before the guest maps GPU memory.
inline std::atomic<void (*)(u64 address, u64 size, bool mapped)> g_device_map_note{nullptr};

/// While KickDeferScopes are open on this thread (with
/// EDEN_NX2_HV_TLBI_BATCH=1), Hv::Vm::MarkCached takes guest access away without invalidating or
/// kicking the vCPUs at once and notes what it owes here; each scope's end makes it
/// (g_kick_owed), one for the rounds since. The caller reads the guest
/// bytes it took as clean only after that end. `g_kicks_owed`: threads owing one now (raised
/// under the page counter lock the re-protect holds): another thread that takes such a page as
/// clean meanwhile (its count goes up without a protection change) kicks before it reads
/// (Core::NoteTrackedAgain, g_kick_cross).
inline thread_local u32 t_kick_defer = 0;
inline thread_local bool t_kick_owed = false;
inline std::atomic<u32> g_kicks_owed{0};
inline void (*g_kick_owed)() = nullptr;
inline void (*g_kick_cross)() = nullptr;

struct KickDeferScope {
    explicit KickDeferScope(bool on_) : on{on_} {
        if (on) {
            ++t_kick_defer;
        }
    }
    ~KickDeferScope() {
        if (!on) {
            return;
        }
        --t_kick_defer;
        // At every scope's end, nested or not: its caller reads guest bytes after it.
        if (t_kick_owed) {
            t_kick_owed = false;
            if (const auto kick = g_kick_owed) {
                kick();
            }
            g_kicks_owed.fetch_sub(1, std::memory_order_release);
        }
    }
    KickDeferScope(const KickDeferScope&) = delete;
    KickDeferScope& operator=(const KickDeferScope&) = delete;
    bool on;
};

} // namespace Common::Nx2Direct
