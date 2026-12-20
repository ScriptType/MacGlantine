// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-FileCopyrightText: 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/fiber_tls.h"
#include "common/common_types.h"
#include "common/heap_tracker.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/swap.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_page_table.h"
#ifdef HAS_HYPERVISOR
#include "core/arm/hypervisor/hv_vm.h"
#endif
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "core/memory/read_traps.h"
#include "core/memory/readback_cache.h"
#include "core/memory/readback_diagnostics.h"
#include "core/memory/core_readback_shadow.h"
#include "core/memory/core_readback_cache.h"
#include "core/memory/core_readback_capacity_shadow.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_page_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_prov.h"
#include "video_core/rasterizer_download_area.h"

namespace Core::Memory {

u32& UnmappedReadFlag() {
    thread_local u32 flag{};
    return *Common::FiberSafeTls([] { return &flag; });
}

static inline bool AddressSpaceContains(const Common::PageTable& table, const Common::ProcessAddress addr, const std::size_t size) {
    const Common::ProcessAddress max_addr = 1ULL << table.GetAddressSpaceBits();
    return addr + size >= addr && addr + size <= max_addr;
}

#ifdef HAS_HYPERVISOR
static inline Core::Hv::Vm* HypervisorFor(const Common::PageTable& table) {
    auto& vm = Core::Hv::Vm::Get();
    return vm.IsAttached(table) ? &vm : nullptr;
}
#endif

/// Page-table cache marking that lost its compare-exchange to a concurrent entry change (out of
/// line, called only on a lost exchange).
[[gnu::noinline]] static void Nx2NotePtCasLost(bool cached, u64 unmapped, u64 repointed,
                                               u64 other) noexcept {
    using VideoCommon::Nx2Perf::Counter;
    VideoCommon::Nx2Perf::Add(cached ? Counter::PtCasLostCacheUnmapped
                                     : Counter::PtCasLostUncacheUnmapped,
                              unmapped);
    VideoCommon::Nx2Perf::Add(cached ? Counter::PtCasLostCacheRepointed
                                     : Counter::PtCasLostUncacheRepointed,
                              repointed);
    VideoCommon::Nx2Perf::Add(cached ? Counter::PtCasLostCacheOther
                                     : Counter::PtCasLostUncacheOther,
                              other);
}

// Implementation class used to keep the specifics of the memory subsystem hidden
// from outside classes. This also allows modification to the internals of the memory
// subsystem without needing to rebuild all files that make use of the memory interface.
struct Memory::Impl {
    explicit Impl(Core::System& system_) : system{system_} {}

    /// The guest mapping counts' session this Memory belongs to (Common::Nx2Direct::
    /// g_map_refs_epoch): a process of an earlier session (leaked, finalized late) neither
    /// counts nor reports its mappings (Common::Nx2Direct::MapRefsScope).
    const u64 map_refs_epoch{Common::Nx2Direct::g_map_refs_epoch.load(std::memory_order_seq_cst)};
    /// The current page table is the application process's (the memcensus page-table gauge).
    bool application_table{};

    void SetCurrentPageTable(Kernel::KProcess& process) {
        current_page_table = &process.GetPageTable().GetImpl();
        application_table = process.IsApplication();

        if (process.IsApplication() && Settings::IsFastmemEnabled()) {
            current_page_table->fastmem_arena = system.DeviceMemory().buffer.VirtualBasePointer();
        } else {
            current_page_table->fastmem_arena = nullptr;
        }

#ifdef __ANDROID__
        heap_tracker.emplace(system.DeviceMemory().buffer);
        host_buffer = std::addressof(*heap_tracker);
#else
        host_buffer = std::addressof(system.DeviceMemory().buffer);
#endif

#ifdef HAS_HYPERVISOR
        // Application code runs natively through Hypervisor.framework. A VM that can't be created
        // or attached (no entitlement, single core, a 32-bit or small address space, an applet)
        // leaves it on Dynarmic, and direct guest memory stays off.
        if (process.IsApplication() && current_page_table->GetAddressSpaceBits() >= 36 &&
            system.IsMulticore()) {
            auto& buffer = system.DeviceMemory().buffer;
            Core::Hv::Vm::Get().Attach(*current_page_table,
                                     current_page_table->GetAddressSpaceBits(),
                                     buffer.BackingBasePointer(), buffer.BackingSize());
        }
#endif

        std::scoped_lock lk{read_trap_mutex};
        read_traps.Clear();
    }

    /// Backing runs (offset, size) a page table maps over [base, base + size) now, coalesced:
    /// what an unmap or a remap of the range gives up.
    using BackingRuns = boost::container::small_vector<std::pair<u64, u64>, 4>;
    BackingRuns MappedBacking(const Common::PageTable& page_table, u64 base, u64 size) const {
        BackingRuns runs;
        const u64 backing_base =
            reinterpret_cast<u64>(system.DeviceMemory().buffer.BackingBasePointer());
        const u64 backing_size = system.DeviceMemory().buffer.BackingSize();
        const u64 end_page = (std::min<u64>)((base + size) >> YUZU_PAGEBITS,
                                             page_table.entries.size());
        for (u64 page = base >> YUZU_PAGEBITS; page < end_page; ++page) {
            const auto raw = page_table.entries[page].Raw();
            if (static_cast<Common::PageType>(raw.type) == Common::PageType::Unmapped) {
                continue;
            }
            const uintptr_t pointer = Common::PageTable::PageEntryData::ExtractPointer(raw, true);
            const u64 host = static_cast<u64>(pointer) + (page << YUZU_PAGEBITS);
            if (pointer == 0 || host < backing_base || host - backing_base >= backing_size) {
                continue;
            }
            const u64 offset = host - backing_base;
            if (!runs.empty() && runs.back().first + runs.back().second == offset) {
                runs.back().second += YUZU_PAGESIZE;
            } else {
                runs.emplace_back(offset, YUZU_PAGESIZE);
            }
        }
        return runs;
    }

    /// `runs` without the backing [begin, end) (a VA mapped again onto the same pages: neither
    /// counted again nor given up).
    static BackingRuns Without(const BackingRuns& runs, u64 begin, u64 end) {
        BackingRuns out;
        for (const auto& [offset, bytes] : runs) {
            const u64 run_end = offset + bytes;
            if (offset < begin) {
                out.emplace_back(offset, (std::min)(run_end, begin) - offset);
            }
            if (run_end > end) {
                const u64 from = (std::max)(offset, end);
                out.emplace_back(from, run_end - from);
            }
        }
        return out;
    }

    /// Guest mappings given up (published already, or a page table torn down): their counts
    /// drop (an underflow pins the page at 255 for good: map_ref_underflows, CRITICAL once),
    /// then one Unmapped event per run voids the GPU admissions on it; the in-flight runs it
    /// reports go to `in_flight` for the kernel's holds (null: not held, nobody closes the
    /// pages here: a VA mapped again over other backing).
    static void RetireBacking(const BackingRuns& runs, Common::Nx2Direct::InFlightList* in_flight) {
        for (const auto& [offset, bytes] : runs) {
            for (u64 page = offset >> YUZU_PAGEBITS; page < (offset + bytes) >> YUZU_PAGEBITS;
                 ++page) {
                if (Common::Nx2Direct::MapRefRemove(page)) [[unlikely]] {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MapRefUnderflows);
                    static std::atomic<bool> logged{};
                    if (!logged.exchange(true, std::memory_order_relaxed)) {
                        LOG_CRITICAL(HW_Memory,
                                     "nx2direct: guest mapping count of backing page {:#x} "
                                     "underflowed: never leasable again",
                                     page << YUZU_PAGEBITS);
                    }
                }
            }
        }
        for (const auto& [offset, bytes] : runs) {
            // Unmapping never waits or publishes an alias; it only reports outstanding holds.
            (void)Common::Nx2Direct::NotifyBackingChanged(
                offset, bytes, Common::Nx2Direct::BackingChange::Unmapped, in_flight);
        }
    }

    /// The unmap event of [base, base + size) without unpublishing it (a page table torn down:
    /// KPageTableBase::Finalize): the counts of what it maps drop, its admissions are voided and
    /// its in-flight runs reported.
    void RetireRegion(const Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                      Common::Nx2Direct::InFlightList* in_flight) {
        const Common::Nx2Direct::MapRefsScope scope{map_refs_epoch};
        if (!scope.counted) {
            return;
        }
        const BackingRuns runs = MappedBacking(page_table, GetInteger(base), size);
        if (!runs.empty()) {
            RetireBacking(runs, in_flight);
        }
    }

    bool MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         Common::PhysicalAddress target, Common::MemoryPermission perms,
                         bool separate_heap) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        ASSERT_MSG(target >= DramMemoryMap::Base, "Out of bounds target: {:016X}",
                   GetInteger(target));
        // Direct guest memory, backing lifetime. Before the
        // mapping is published: the counts of the target pages rise, then one Mapping (or
        // MappingAlias: a page was mapped already) event per run voids the GPU admissions on it
        // and waits for its in-flight GPU work, if any. After it: a VA mapped again gives its
        // old backing up (Unmapped, not held). Same-page remaps (the VA mapped this backing
        // already) are neither counted again nor given up.
        const Common::Nx2Direct::MapRefsScope scope{map_refs_epoch};
        const bool counted = scope.counted;
        const u64 target_offset = GetInteger(target) - DramMemoryMap::Base;
        const BackingRuns same =
            counted ? MappedBacking(page_table, GetInteger(base), size) : BackingRuns{};
        const BackingRuns old_backing = Without(same, target_offset, target_offset + size);
        if (counted) {
            struct Run {
                u64 offset;
                u64 size;
                bool alias;
            };
            boost::container::small_vector<Run, 4> runs;
            const u64 first = target_offset >> YUZU_PAGEBITS;
            const auto replaced = [&](u64 offset) {
                return std::ranges::any_of(same, [&](const auto& run) {
                    return run.first <= offset && offset < run.first + run.second;
                });
            };
            for (u64 i = 0; i < (size >> YUZU_PAGEBITS); ++i) {
                const u64 offset = (first + i) << YUZU_PAGEBITS;
                if (replaced(offset)) {
                    continue;
                }
                const bool alias = Common::Nx2Direct::MapRefAdd(first + i) != 0;
                if (!runs.empty() && runs.back().offset + runs.back().size == offset &&
                    runs.back().alias == alias) {
                    runs.back().size += YUZU_PAGESIZE;
                } else {
                    runs.push_back({offset, YUZU_PAGESIZE, alias});
                }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst); // the counts before the void
            for (const Run& run : runs) {
                const auto change = run.alias ? Common::Nx2Direct::BackingChange::MappingAlias
                                              : Common::Nx2Direct::BackingChange::Mapping;
                if (!Common::Nx2Direct::NotifyBackingChanged(run.offset, run.size, change, nullptr))
                    [[unlikely]] {
                    // No page of this mapping is visible yet. Undo only the reservations
                    // taken above; the old mapping and its backing references remain intact.
                    for (const Run& added : runs) {
                        for (u64 at = 0; at < added.size; at += YUZU_PAGESIZE) {
                            Common::Nx2Direct::MapRefRemove((added.offset + at) >> YUZU_PAGEBITS);
                        }
                    }
                    return false;
                }
            }
        }
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            read_traps.Drop(GetInteger(base) >> YUZU_PAGEBITS,
                            (GetInteger(base) + size) >> YUZU_PAGEBITS);
        }

        MapPages(page_table, base / YUZU_PAGESIZE, size / YUZU_PAGESIZE, target,
                 Common::PageType::Memory);

#ifdef HAS_HYPERVISOR
        if (auto* vm = HypervisorFor(page_table)) {
            vm->Map(GetInteger(base), size, GetInteger(target), perms);
        }
#endif

        if (current_page_table->fastmem_arena) {
            host_buffer->Map(GetInteger(base), GetInteger(target) - DramMemoryMap::Base, size, perms, separate_heap);
        }
        if (!old_backing.empty()) [[unlikely]] {
            if (trap_lock.owns_lock()) {
                trap_lock.unlock();
            }
            // The backing lifetime plan assumes this never happens: the old backing is voided
            // but not held (the kernel closes those pages elsewhere, if at all).
            static std::atomic<bool> logged{};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_CRITICAL(HW_Memory,
                             "nx2direct: guest VA {:#x}+{:#x} mapped again over other backing "
                             "(first old run {:#x}+{:#x}): voided, not held for GPU work",
                             GetInteger(base), size, old_backing.front().first,
                             old_backing.front().second);
            }
            RetireBacking(old_backing, nullptr);
        }
        return true;
    }

    void UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                     bool separate_heap, Common::Nx2Direct::InFlightList* in_flight) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        // Publish, then void: the backing this range maps, given up below (its in-flight runs
        // reported in `in_flight` for the caller's holds; it never waits).
        const Common::Nx2Direct::MapRefsScope scope{map_refs_epoch};
        const BackingRuns old_backing =
            scope.counted ? MappedBacking(page_table, GetInteger(base), size) : BackingRuns{};
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            read_traps.Drop(GetInteger(base) >> YUZU_PAGEBITS,
                            (GetInteger(base) + size) >> YUZU_PAGEBITS);
        }

        MapPages(page_table, base / YUZU_PAGESIZE, size / YUZU_PAGESIZE, 0,
                 Common::PageType::Unmapped);

#ifdef HAS_HYPERVISOR
        if (auto* vm = HypervisorFor(page_table)) {
            vm->Unmap(GetInteger(base), size);
        }
#endif

        if (current_page_table->fastmem_arena) {
            host_buffer->Unmap(GetInteger(base), size, separate_heap);
        }
        if (!old_backing.empty()) {
            if (trap_lock.owns_lock()) {
                trap_lock.unlock();
            }
            RetireBacking(old_backing, in_flight);
        }
    }

    void ProtectRegion(Common::PageTable& page_table, VAddr vaddr, u64 size,
                       Common::MemoryPermission perms) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((vaddr & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", vaddr);

#ifdef HAS_HYPERVISOR
        if (auto* vm = HypervisorFor(page_table)) {
            vm->Protect(vaddr, size, perms);
        }
#endif

        if (!current_page_table->fastmem_arena) {
            return;
        }

        u64 protect_bytes = 0, protect_begin = 0;

        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr + size) >> YUZU_PAGEBITS);
        for (u64 addr = vaddr; addr < vaddr + size; addr += YUZU_PAGESIZE) {
            const Common::PageType page_type = current_page_table->entries.GetUnchecked(addr >> YUZU_PAGEBITS).Type();
            switch (page_type) {
            case Common::PageType::RasterizerCachedMemory:
                if (protect_bytes > 0) {
                    host_buffer->Protect(protect_begin, protect_bytes, perms);
                    protect_bytes = 0;
                }
                break;
            default:
                if (protect_bytes == 0)
                    protect_begin = addr;
                protect_bytes += YUZU_PAGESIZE;
            }
        }

        if (protect_bytes > 0) {
            host_buffer->Protect(protect_begin, protect_bytes, perms);
        }
    }

    [[nodiscard]] u8* GetPointerFromRasterizerCachedMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    [[nodiscard]] u8* GetPointerFromDebugMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    u8 Read8(const Common::ProcessAddress addr) {
        return Read<u8>(addr);
    }

    u16 Read16(const Common::ProcessAddress addr) {
        if ((addr & 1) == 0) {
            return Read<u16_le>(addr);
        } else {
            const u32 a{Read<u8>(addr)};
            const u32 b{Read<u8>(addr + sizeof(u8))};
            return static_cast<u16>((b << 8) | a);
        }
    }

    u32 Read32(const Common::ProcessAddress addr) {
        if ((addr & 3) == 0) {
            return Read<u32_le>(addr);
        } else {
            const u32 a{Read16(addr)};
            const u32 b{Read16(addr + sizeof(u16))};
            return (b << 16) | a;
        }
    }

    bool Read32Acquire(const Common::ProcessAddress addr, u32& value) {
        value = 0;
        if (!current_page_table || (addr & 3) != 0) {
            return false;
        }
        const u8* const pointer = GetPointerImpl(GetInteger(addr), [] {}, [&] {
            HandleRasterizerDownload(GetInteger(addr), sizeof(u32),
                                     ReadbackDiagnostics::Caller::ScalarRead);
        });
        if (pointer == nullptr) {
            return false;
        }
        value = __atomic_load_n(reinterpret_cast<const u32*>(pointer), __ATOMIC_ACQUIRE);
        return true;
    }

    u64 Read64(const Common::ProcessAddress addr) {
        if ((addr & 7) == 0) {
            return Read<u64_le>(addr);
        } else {
            const u32 a{Read32(addr)};
            const u32 b{Read32(addr + sizeof(u32))};
            return (static_cast<u64>(b) << 32) | a;
        }
    }

    void Write8(const Common::ProcessAddress addr, const u8 data) {
        Write<u8>(addr, data);
    }

    void Write16(const Common::ProcessAddress addr, const u16 data) {
        if ((addr & 1) == 0) {
            Write<u16_le>(addr, data);
        } else {
            Write<u8>(addr, static_cast<u8>(data));
            Write<u8>(addr + sizeof(u8), static_cast<u8>(data >> 8));
        }
    }

    void Write32(const Common::ProcessAddress addr, const u32 data) {
        if ((addr & 3) == 0) {
            Write<u32_le>(addr, data);
        } else {
            Write16(addr, static_cast<u16>(data));
            Write16(addr + sizeof(u16), static_cast<u16>(data >> 16));
        }
    }

    void Write64(const Common::ProcessAddress addr, const u64 data) {
        if ((addr & 7) == 0) {
            Write<u64_le>(addr, data);
        } else {
            Write32(addr, static_cast<u32>(data));
            Write32(addr + sizeof(u32), static_cast<u32>(data >> 32));
        }
    }

    bool WriteExclusive8(const Common::ProcessAddress addr, const u8 data, const u8 expected) {
        return WriteExclusive<u8>(addr, data, expected);
    }

    bool WriteExclusive16(const Common::ProcessAddress addr, const u16 data, const u16 expected) {
        return WriteExclusive<u16_le>(addr, data, expected);
    }

    bool WriteExclusive32(const Common::ProcessAddress addr, const u32 data, const u32 expected) {
        return WriteExclusive<u32_le>(addr, data, expected);
    }

    bool WriteExclusive64(const Common::ProcessAddress addr, const u64 data, const u64 expected) {
        return WriteExclusive<u64_le>(addr, data, expected);
    }

    std::string ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
        std::string string;
        string.reserve(max_length);
        for (std::size_t i = 0; i < max_length; ++i) {
            const char c = Read<s8>(vaddr);
            if (c == '\0') {
                break;
            }
            string.push_back(c);
            ++vaddr;
        }
        string.shrink_to_fit();
        return string;
    }

    /// Direct storage buffers' demand ownership: a kernel or HLE access of guest memory doesn't
    /// fault as a vCPU's does, so it waits, as the fault would, for the GPU work that owns the bytes
    /// (writes: any in-flight access; reads: in-flight writes), and holds them reserved until
    /// EndHostAccess so the GPU thread can't hand them to new GPU work meanwhile. Block accesses
    /// only: the scalar ones are the kernel's synchronization words, read under the scheduler
    /// lock, where waiting for the GPU thread could deadlock. The GPU threads check their own
    /// accesses (Common::Nx2Direct::BeforeGuestRead/Write). Never nest two on one thread.
    /// 0: nothing to reserve, 1: reserved (EndHostAccess), 2: only without `wait`, GPU work owns
    /// the bytes now, HostStopped: access once unreserved, HostCancelled: stop without access.
    [[nodiscard]] int TryHostAccess(const u8* ptr, std::size_t size, bool is_write,
                                    bool wait) const {
        if (!Common::Nx2Direct::g_owned_any.load(std::memory_order_relaxed) ||
            Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::None ||
            Common::Nx2Direct::g_host_access_begin == nullptr || ptr == nullptr || size == 0)
            [[likely]] {
            return 0;
        }
        const u8* const base = host_buffer->BackingBasePointer();
        if (ptr < base || ptr >= base + host_buffer->BackingSize()) {
            return 0;
        }
        return Common::Nx2Direct::g_host_access_begin(static_cast<u64>(ptr - base), size, is_write,
                                                      wait);
    }

    /// Waits, then reserves. No lock the GPU thread takes may be held.
    [[nodiscard]] int BeginHostAccess(const u8* ptr, std::size_t size, bool is_write) const {
        return TryHostAccess(ptr, size, is_write, true);
    }

    static void EndHostAccess(int state) {
        if (state == 1) [[unlikely]] {
            Common::Nx2Direct::g_host_access_end();
        }
    }

    /// A store into a rasterizer-cached page: HandleRasterizerWrite runs it after taking the
    /// caches' locks, where waiting for GPU work could deadlock, so it only reserves there and
    /// waits (outside) and retries when GPU work owns the bytes.
    template <typename F>
    bool RasterizerHostWrite(VAddr v_address, u8* ptr, std::size_t size, F&& store) {
        while (true) {
            bool stored = false;
            HandleRasterizerWrite(v_address, size, [&] {
                const int state = TryHostAccess(ptr, size, true, false);
                // EDEN_NX2_COH: a refused reservation (2) stores nothing, so the page-lock
                // section publishes nothing (a plain store: a returned outcome moves a branch)
                VideoCommon::Coh::t_host_access = state;
                if (state == 2) {
                    return;
                }
                store();
                stored = true;
                EndHostAccess(state);
            });
            if (stored) {
                return true;
            }
            const int state = BeginHostAccess(ptr, size, true);
            if (state == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            if (state == Common::Nx2Direct::HostStopped) [[unlikely]] {
                // No GPU thread left to submit this tick. Store under the usual page lock,
                // without another nonblocking request that would refuse the same bytes.
                HandleRasterizerWrite(v_address, size, [&] {
                    VideoCommon::Coh::t_host_access = 0;
                    store();
                });
                return true;
            }
            EndHostAccess(state);
        }
    }

    template<typename F1, typename F2, typename F3>
    inline bool WalkBlock(const Common::ProcessAddress addr, const std::size_t size, F1&& on_unmapped, F2&& on_memory, F3&& on_rasterizer) {
        std::size_t offset = 0;
        if (!AddressSpaceContains(*current_page_table, addr, size)) {
            on_unmapped(offset, size, addr);
            return false;
        }
        std::size_t remaining_size = size;
        std::size_t page_index = addr >> YUZU_PAGEBITS;
        std::size_t page_offset = addr & YUZU_PAGEMASK;
        bool user_accessible = true;
        // Block operations can refuse a fragment after a cancelled host wait. Other
        // walkers have void callbacks and retain their original control flow.
        const auto visit = [](auto& callback, auto... args) {
            if constexpr (std::is_void_v<decltype(callback(args...))>) {
                callback(args...);
                return true;
            } else {
                return callback(args...);
            }
        };

        current_page_table->entries.CommitRegion(page_index, page_index + (size >> YUZU_PAGEBITS) + 1);
        while (remaining_size != 0) {
            const std::size_t copy_amount = (std::min)(std::size_t(YUZU_PAGESIZE) - page_offset, remaining_size);
            const auto current_vaddr = u64((page_index << YUZU_PAGEBITS) + page_offset);
            const auto [pointer, type] = current_page_table->entries.GetUnchecked(page_index).PointerType();
            switch (type) {
            case Common::PageType::Unmapped: {
                user_accessible = false;
                on_unmapped(offset, copy_amount, current_vaddr);
                break;
            }
            case Common::PageType::Memory: {
                u8* mem_ptr = reinterpret_cast<u8*>(pointer + page_offset + (page_index << YUZU_PAGEBITS));
                if (!visit(on_memory, offset, copy_amount, mem_ptr)) [[unlikely]] {
                    return false;
                }
                break;
            }
            case Common::PageType::DebugMemory: {
                u8* const mem_ptr = GetPointerFromDebugMemory(current_vaddr);
                if (!visit(on_memory, offset, copy_amount, mem_ptr)) [[unlikely]] {
                    return false;
                }
                break;
            }
            case Common::PageType::RasterizerCachedMemory: {
                u8* const host_ptr = GetPointerFromRasterizerCachedMemory(current_vaddr);
                if (!visit(on_rasterizer, current_vaddr, offset, copy_amount, host_ptr)) [[unlikely]] {
                    return false;
                }
                break;
            }
            default:
                UNREACHABLE();
            }
            page_index++;
            page_offset = 0;
            offset += copy_amount;
            remaining_size -= copy_amount;
        }
        return user_accessible;
    }

    bool ReadBlockImpl(const Common::ProcessAddress addr, void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size, &buffer](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
            std::memset(reinterpret_cast<u8*>(buffer) + offset, 0, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            const int host = BeginHostAccess(ptr, copy_amount, false);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
            EndHostAccess(host);
            return true;
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount,
                                         ReadbackDiagnostics::Caller::ReadBlock);
            }
            const int host = BeginHostAccess(ptr, copy_amount, false);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
            EndHostAccess(host);
            return true;
        });
    }

    /// A direct pointer to [addr, addr + size) when every page of it is mapped and the pages are
    /// contiguous on the host. A page entry stores its host pointer minus its guest address, so
    /// contiguous pages store the same value; a page remapped or unmapped inside the range (or
    /// one from an unrelated mapping at the end) breaks the run, and the caller copies instead.
    [[nodiscard]] u8* GetSpan(const VAddr addr, const std::size_t size) const noexcept {
        if (!AddressSpaceContains(*current_page_table, addr, size == 0 ? 1 : size)) {
            return nullptr;
        }
        const u64 first = addr >> YUZU_PAGEBITS;
        const u64 last = (addr + (size == 0 ? 0 : size - 1)) >> YUZU_PAGEBITS;
        const auto& entries = current_page_table->entries;
        const auto [base, first_type] = entries[first].PointerType(true);
        if (first_type == Common::PageType::Unmapped) {
            return nullptr;
        }
        for (u64 page = first + 1; page <= last; ++page) {
            const auto [pointer, type] = entries[page].PointerType(true);
            if (pointer != base || type == Common::PageType::Unmapped) {
                return nullptr;
            }
        }
        return GetPointerSilent(addr);
    }

    bool WriteBlockImpl(const Common::ProcessAddress addr, const void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            const int host = BeginHostAccess(ptr, copy_amount, true);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            EndHostAccess(host);
            return true;
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            const auto copy = [&] {
                std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            };
            if (unsafe) {
                const int host = BeginHostAccess(ptr, copy_amount, true);
                if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                    return false;
                }
                {
                    BackingWriteScope scope;
                    copy();
                }
                EndHostAccess(host);
                return true;
            }
            return RasterizerHostWrite(GetInteger(current_vaddr), ptr, copy_amount, copy);
        });
    }

    bool ZeroBlock(const Common::ProcessAddress addr, const std::size_t size) {
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [=, this](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            const int host = BeginHostAccess(ptr, copy_amount, true);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memset(ptr, 0, copy_amount);
            EndHostAccess(host);
            return true;
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            return RasterizerHostWrite(GetInteger(current_vaddr), ptr, copy_amount,
                                       [&] { std::memset(ptr, 0, copy_amount); });
        });
    }

    bool CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr, const std::size_t size) {
        return WalkBlock(dest_addr, size,
        [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(src_addr), size);
            ZeroBlock(dest_addr + offset, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            // Through a copy: the destination's reservation may wait for GPU work, which must not
            // happen while the source is reserved (the GPU thread may wait for that).
            std::array<u8, YUZU_PAGESIZE> bounce;
            const int host = BeginHostAccess(ptr, copy_amount, false);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memcpy(bounce.data(), ptr, copy_amount);
            EndHostAccess(host);
            return WriteBlockImpl(dest_addr + offset, bounce.data(), copy_amount, false);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount,
                                     ReadbackDiagnostics::Caller::CopyBlock);
            std::array<u8, YUZU_PAGESIZE> bounce;
            const int host = BeginHostAccess(ptr, copy_amount, false);
            if (host == Common::Nx2Direct::HostCancelled) [[unlikely]] {
                return false;
            }
            std::memcpy(bounce.data(), ptr, copy_amount);
            EndHostAccess(host);
            return WriteBlockImpl(dest_addr + offset, bounce.data(), copy_amount, false);
        });
    }

    template <typename Callback>
    Result PerformCacheOperation(Common::ProcessAddress dest_addr, std::size_t size, Callback&& cb) {
        bool had_unmapped = false;
        WalkBlock(dest_addr, size,
            [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
                LOG_ERROR(HW_Memory, "Unmapped @ {:#018X}", GetInteger(current_vaddr));
                had_unmapped = true;
            },
            [](const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) {},
            [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) { cb(current_vaddr, offset, copy_amount); }
        );
        return had_unmapped ? Kernel::ResultInvalidCurrentMemory : ResultSuccess;
    }

    Result InvalidateDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc ivac: Invalidate to point of coherency
            // GPU flush -> CPU invalidate
            HandleRasterizerDownload(GetInteger(current_vaddr), block_size,
                                     ReadbackDiagnostics::Caller::InvalidateDataCache);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result StoreDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc cvac: Store to point of coherency
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result FlushDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc civac: Store to point of coherency, and invalidate from cache
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    void MarkRegionDebug(u64 vaddr, u64 size, bool debug) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        if (current_page_table->fastmem_arena) {
            const auto perm{debug ? Common::MemoryPermission{}
                                  : Common::MemoryPermission::ReadWrite};
            host_buffer->Protect(vaddr, size, perm);
        }

        // Iterate over a contiguous CPU address space, marking/unmarking the region.
        // The region is at a granularity of CPU pages.

        const u64 num_pages = ((vaddr + size - 1) >> YUZU_PAGEBITS) - (vaddr >> YUZU_PAGEBITS) + 1;

        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr >> YUZU_PAGEBITS) + num_pages);
        using Entry = Common::PageTable::PageEntryData;
        for (u64 i = 0; i < num_pages; ++i, vaddr += YUZU_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> YUZU_PAGEBITS);
            // Debugger only. Each change is a compare-exchange against the entry it was made
            // from: a kernel map or unmap stored in between wins (no stale pointer stored back).
            // Lost to an attribute change on the same backing (the GPU's cache marking): retried.
            u64 raw = entry.RawBits();
            while (true) {
                const uintptr_t pointer = Entry::PointerOf(raw);
                const Common::PageType type = Entry::TypeOf(raw);
                u64 desired = raw;
                if (debug) {
                    // Switch page type to debug if now debug
                    switch (type) {
                    case Common::PageType::Unmapped:
                        ASSERT(false && "Attempted to mark unmapped pages as debug");
                        break;
                    case Common::PageType::RasterizerCachedMemory:
                    case Common::PageType::DebugMemory:
                        // Page is already marked.
                        break;
                    case Common::PageType::Memory:
                        desired = Entry::Pack(true, Common::PageType::DebugMemory, pointer);
                        break;
                    default:
                        UNREACHABLE();
                    }
                } else {
                    // Switch page type to non-debug if now non-debug
                    switch (type) {
                    case Common::PageType::Unmapped:
                        ASSERT(false && "Attempted to mark unmapped pages as non-debug");
                        break;
                    case Common::PageType::RasterizerCachedMemory:
                    case Common::PageType::Memory:
                        // Don't mess with already non-debug or rasterizer memory.
                        break;
                    case Common::PageType::DebugMemory:
                        desired = Entry::Pack(false, Common::PageType::Memory, pointer);
                        break;
                    default:
                        UNREACHABLE();
                    }
                }
                const u64 seen = raw;
                if (desired == seen || entry.ReplaceIf(raw, desired) ||
                    Entry::TypeOf(raw) == Common::PageType::Unmapped ||
                    Entry::PointerOf(raw) != Entry::PointerOf(seen)) {
                    break; // done, or the mapping changed under it (the kernel's entry stays)
                }
            }
        }
    }

    void RasterizerMarkRegionCached(u64 vaddr, u64 size, bool cached) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

#ifdef HAS_HYPERVISOR
        if (auto* vm = HypervisorFor(*current_page_table)) {
            vm->MarkCached(vaddr, size, cached,
                           cached && Settings::values.use_reactive_flushing.GetValue());
        }
#endif

        // Page types change under the read trap lock, so arming and disarming never act on a page
        // whose cached state changed after they looked at it.
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            Common::MemoryPermission perm{};
            if (!Settings::values.use_reactive_flushing.GetValue() || !cached) {
                perm |= Common::MemoryPermission::Read;
            }
            if (!cached) {
                perm |= Common::MemoryPermission::Write;
            }
            host_buffer->Protect(vaddr, size, perm);
            const u64 page_begin = vaddr >> YUZU_PAGEBITS;
            const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
            if (!cached) {
                // Nothing is left to flush on pages the GPU no longer caches.
                read_traps.Drop(page_begin, page_end);
            } else if (perm != Common::MemoryPermission{}) {
                // Armed pages that were just cached again lose read permission again.
                read_traps.ForEach(page_begin, page_end, [&](u64 page) {
                    host_buffer->Protect(page << YUZU_PAGEBITS, YUZU_PAGESIZE,
                                         Common::MemoryPermission{});
                });
            }
        }

        // Iterate over a contiguous CPU address space, which corresponds to the specified GPU
        // address space, marking the region as un/cached. The region is marked un/cached at a
        // granularity of CPU pages, hence why we iterate on a CPU page basis (note: GPU page size
        // is different). This assumes the specified GPU address region is contiguous as well.

        const u64 num_pages = ((vaddr + size - 1) >> YUZU_PAGEBITS) - (vaddr >> YUZU_PAGEBITS) + 1;
        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr >> YUZU_PAGEBITS) + num_pages);
        // Each change is a compare-exchange against the one read it was made from: a kernel map
        // or unmap stored in between wins and is never overwritten with the old pointer (without
        // fastmem nothing else orders this against Core::Memory's MapPages; a stale pointer
        // stored back would resurrect an unmapped entry behind the guest mapping counts). A lost
        // exchange is not retried and not rolled back; the losses are counted by what the entry
        // holds now (pt_cas_lost_*). A debugger's attribute change winning the exchange
        // (DebugMemory over a cached mark) is accepted: debugger only.
        using Entry = Common::PageTable::PageEntryData;
        for (u64 i = 0; i < num_pages; ++i, vaddr += YUZU_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> YUZU_PAGEBITS);
            u64 raw = entry.RawBits();
            const Common::PageType page_type = Entry::TypeOf(raw);
            const uintptr_t pointer = Entry::PointerOf(raw);
            u64 desired = raw;
            if (cached) {
                // Switch page type to cached if now cached
                switch (page_type) {
                case Common::PageType::Unmapped:
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    desired = Entry::Pack(true, Common::PageType::RasterizerCachedMemory, pointer);
                    break;
                case Common::PageType::RasterizerCachedMemory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already marked as cached.
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to uncached if now uncached
                switch (page_type) {
                case Common::PageType::Unmapped: // NOLINT(bugprone-branch-clone)
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already unmarked as cached.
                    break;
                case Common::PageType::RasterizerCachedMemory: {
                    if (pointer == 0) {
                        // It's possible that this function has been called while updating the
                        // pagetable after unmapping a VMA. In that case the underlying VMA will no
                        // longer exist, and we should just leave the pagetable entry blank.
                        desired = Entry::Pack(false, Common::PageType::Unmapped, 0);
                    } else {
                        desired = Entry::Pack(false, Common::PageType::Memory, pointer);
                    }
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
            if (desired != raw) {
                if (!entry.ReplaceIf(raw, desired)) [[unlikely]] {
                    // (`raw`: what the entry holds now)
                    const bool now_unmapped = Entry::TypeOf(raw) == Common::PageType::Unmapped;
                    const bool now_repointed = Entry::PointerOf(raw) != pointer;
                    Nx2NotePtCasLost(cached, now_unmapped ? 1 : 0,
                                     !now_unmapped && now_repointed ? 1 : 0,
                                     !now_unmapped && !now_repointed ? 1 : 0);
                }
            }
        }
    }

    /// Read traps replace reactive flushing's blanket read protection of every cached page: only
    /// pages the GPU writes are protected, and each one only until its first read
    /// (reactive flushing turns them off). Under NCE every fault is taken as a write, so they are
    /// not used there.
    bool ReadTrapsEnabled() const {
        return ReadTrapsConfigured() && current_page_table->fastmem_arena;
    }

    Common::Nx2Direct::LeaseMiss RasterizerMarkRegionLeased(u64 vaddr, u64 size, u8 mode,
                                                            u64 expected_offset) {
        Common::Nx2Direct::LeaseMiss miss{};
        const u64 pages = (mode & Common::Nx2Direct::LEASE_MODE_MASK) != 0
                              ? ((vaddr + size + YUZU_PAGEMASK) >> YUZU_PAGEBITS) -
                                    (vaddr >> YUZU_PAGEBITS)
                              : 0;
#ifdef HAS_HYPERVISOR
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            miss.unmapped = size != 0 ? pages : 0;
            return miss;
        }
        if (auto* vm = HypervisorFor(*current_page_table)) {
            return vm->MarkLeased(vaddr, size, mode, expected_offset);
        }
#endif
        miss.unattached = size != 0 ? pages : 0;
        return miss;
    }

    u64 RasterizerLeaseDomain() const {
#ifdef HAS_HYPERVISOR
        return current_page_table != nullptr
                   ? Core::Hv::Vm::Get().LeaseDomainFor(*current_page_table)
                   : 0;
#else
        return 0;
#endif
    }

    void RasterizerAcknowledgeLeases() {
#ifdef HAS_HYPERVISOR
        if (auto* vm = HypervisorFor(*current_page_table)) {
            vm->AcknowledgeRevocation();
        }
#endif
    }

    void RasterizerArmReadTraps(u64 vaddr, u64 size) {
#ifdef HAS_HYPERVISOR
        // The provenance read census traps these GPU-written pages too, without flushing anything
        // (Core::ArmHypervisor's read census).
        if ((Core::Hv::t_read_census_pass || VideoCommon::Prov::On()) && vaddr != 0 &&
            size != 0 && AddressSpaceContains(*current_page_table, vaddr, size)) {
            if (auto* vm = HypervisorFor(*current_page_table)) {
                vm->ArmReadTrace(vaddr, size);
                if (!Core::Hv::t_read_census_pass) {
                    vm->CommitReadTraces();
                }
            }
        }
        if (Core::Hv::t_read_census_pass) {
            return;
        }
#endif
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size) ||
            !ReadTrapsEnabled()) {
            return;
        }
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        std::scoped_lock lk{read_trap_mutex};
        // A new generation makes reads that hit a cached read area flush again, and keeps a read
        // that is already flushing from disarming what is armed after it started.
        u64 generation = 0;
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto protect_run = [&] {
            if (run_pages > 0) {
                host_buffer->Protect(run_begin << YUZU_PAGEBITS, run_pages << YUZU_PAGEBITS,
                                     Common::MemoryPermission{});
                run_pages = 0;
            }
        };
        for (u64 page = vaddr >> YUZU_PAGEBITS; page != page_end; ++page) {
            if (std::as_const(current_page_table->entries)[page].Type() !=
                Common::PageType::RasterizerCachedMemory) {
                protect_run();
                continue;
            }
            if (generation == 0) {
                generation = read_traps.NewGeneration();
            }
            read_traps.Arm(page, generation);
            if (run_pages == 0) {
                run_begin = page;
            }
            ++run_pages;
        }
        protect_run();
    }

    /// A slow-path read of a cached page has been flushed: traps armed up to flushed_generation
    /// have done their job. Later ones belong to GPU writes the flush may have missed.
    void DisarmReadTraps(u64 vaddr, size_t size, u64 flushed_generation) {
        if (read_traps.Empty()) {
            return;
        }
        std::scoped_lock lk{read_trap_mutex};
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        read_traps.Disarm(vaddr >> YUZU_PAGEBITS, page_end, flushed_generation, [&](u64 page) {
            // Still cached (this read came through the rasterizer path): writes stay trapped.
            if (std::as_const(current_page_table->entries)[page].Type() ==
                Common::PageType::RasterizerCachedMemory) {
                host_buffer->Protect(page << YUZU_PAGEBITS, YUZU_PAGESIZE,
                                     Common::MemoryPermission::Read);
            }
        });
    }

    /**
     * Maps a region of pages as a specific type.
     *
     * @param page_table The page table to use to perform the mapping.
     * @param base       The base address to begin mapping at.
     * @param size       The total size of the range in bytes.
     * @param target     The target address to begin mapping from.
     * @param type       The page type to map the memory as.
     */
    void MapPages(Common::PageTable& page_table, Common::ProcessAddress base_address, u64 size,
                  Common::PhysicalAddress target, Common::PageType type) {
        auto base = GetInteger(base_address);

        LOG_DEBUG(HW_Memory, "Mapping {:016X} onto {:016X}-{:016X}", GetInteger(target),
                  base * YUZU_PAGESIZE, (base + size) * YUZU_PAGESIZE);

        const auto end = base + size;
        ASSERT_MSG(end <= page_table.entries.size(), "out of range mapping at {:016X}", base + page_table.entries.size());

        if (!target) {
            ASSERT_MSG(type != Common::PageType::Memory,
                       "Mapping memory page without a pointer @ {:016x}", base * YUZU_PAGESIZE);

            // Per-entry atomic stores, committed storage only (no memset, no decommit): the GPU's
            // cache marking compare-exchanges these entries concurrently (RasterizerMarkRegionCached).
            page_table.entries.ForEachCommitted(base, end, [&](u64 page) {
                page_table.entries.GetUnchecked(page).Store(false, Common::PageType::Unmapped, 0);
            });
        } else {
            page_table.entries.CommitRegion(base, end);
            while (base != end) {
                auto host_ptr = reinterpret_cast<u64>(system.DeviceMemory().GetPointer<u8>(target)) - (base << YUZU_PAGEBITS);;
                auto& entry = page_table.entries.GetUnchecked(base);

                entry.Store(false, type, host_ptr);
                ASSERT_MSG(page_table.entries[base].Pointer(),
                           "memory mapping base yield a nullptr within the table");

                base += 1;
                target += YUZU_PAGESIZE;
            }
        }
        if (&page_table == current_page_table && application_table) {
            Common::MemCensus::Set(Common::MemCensus::Gauge::PageTableCommittedBytes,
                                   page_table.entries.CommittedBytes());
        }
    }

    template<typename F, typename G>
    [[nodiscard]] u8* GetPointerImpl(u64 vaddr, F&& on_unmapped, G&& on_rasterizer) const {
        // AARCH64 masks the upper 16 bit of all memory accesses
        vaddr &= 0xffffffffffffULL;
        if (AddressSpaceContains(*current_page_table, vaddr, 1)) [[likely]] {
            // Avoid adding any extra logic to this fast-path block
            const auto raw = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Raw();
            if (auto pointer = Common::PageTable::PageEntryData::ExtractPointer(raw); pointer) [[likely]] {
                return reinterpret_cast<u8*>(pointer + vaddr);
            } else {
                switch (static_cast<Common::PageType>(raw.type)) {
                case Common::PageType::Memory:
                    ASSERT_MSG(false, "Mapped memory page without a pointer @ {:#016x}", vaddr);
                    return nullptr;
                case Common::PageType::DebugMemory:
                    return GetPointerFromDebugMemory(vaddr);
                case Common::PageType::RasterizerCachedMemory: {
                    u8* const host_ptr{GetPointerFromRasterizerCachedMemory(vaddr)};
                    on_rasterizer();
                    return host_ptr;
                }
                case Common::PageType::Unmapped: [[unlikely]] {
                    on_unmapped();
                    return nullptr;
                }
                default:
                    UNREACHABLE();
                }
                return nullptr;
            }
        } else {
            on_unmapped();
            return nullptr;
        }
    }

    [[nodiscard]] u8* GetPointer(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr),
            [vaddr]() {
                LOG_ERROR(HW_Memory, "Unmapped GetPointer @ {:#016x}", GetInteger(vaddr));
            },
            []() {});
    }

    [[nodiscard]] u8* GetPointerSilent(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr), []() {}, []() {});
    }

    /// @brief Reads a particular data type out of memory at the given virtual address.
    /// @param vaddr The virtual address to read the data type from.
    /// @tparam T The data type to read out of memory.
    /// @returns The instance of T read from the specified virtual address.
    template <typename T>
    inline T Read(Common::ProcessAddress vaddr) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        if (auto const ptr = GetPointerImpl(addr, [addr]() {
            // A guest spinning on a bad pointer reads unmapped memory tens of thousands of times
            // a second: keep the first ones and then a sample.
            static std::atomic<u64> unmapped_reads{};
            if (const u64 count = unmapped_reads.fetch_add(1); count < 1000 || count % 100000 == 0) {
                LOG_ERROR(HW_Memory, "Unmapped Read{} @ {:#016x} (#{})", sizeof(T) * 8, addr, count);
            }
            ++UnmappedReadFlag();
        }, [&]() {
            HandleRasterizerDownload(addr, sizeof(T), ReadbackDiagnostics::Caller::ScalarRead);
        }); ptr) [[likely]] {
            // It may be tempting to rewrite this particular section to use "reinterpret_cast";
            // afterall, it's trivially copyable so surely it can be copied ov- Alignment.
            // Remember, alignment. memcpy() will deal with all the alignment extremely fast.
            T result{};
            std::memcpy(&result, ptr, sizeof(T));
            return result;
        }
        return T{};
    }

    /// @brief Writes a particular data type to memory at the given virtual address.
    /// @param vaddr The virtual address to write the data type to.
    /// @tparam T The data type to write to memory.
    template <typename T>
    inline void Write(Common::ProcessAddress vaddr, const T data) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        bool rasterizer = false;
        if (auto const ptr = GetPointerImpl(addr, [addr, data]() {
            LOG_ERROR(HW_Memory, "Unmapped Write{} @ {:#016x} = {:#016x}", sizeof(T) * 8, addr, u64(data));
        }, [&]() { rasterizer = true; }); ptr) [[likely]] {
            if (rasterizer) [[unlikely]] {
                HandleRasterizerWrite(addr, sizeof(T), [&] { std::memcpy(ptr, &data, sizeof(T)); });
                return;
            }
            std::memcpy(ptr, &data, sizeof(T));
        }
    }

    template <typename T>
    bool WriteExclusive(Common::ProcessAddress vaddr, const T data, const T expected) {
        bool rasterizer = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive{} @ {:#016x} = {:#016x}",
                          sizeof(T) * 8, GetInteger(vaddr), static_cast<u64>(data));
            },
            [&]() { rasterizer = true; });
        if (ptr) {
            bool stored = false;
            const auto store = [&] {
                stored = Common::AtomicCompareAndSwap(reinterpret_cast<T*>(ptr), data, expected);
                return stored; // (to the page-lock section: a failed store publishes nothing)
            };
            if (rasterizer) {
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(T), store);
            } else {
                store();
            }
            return stored;
        }
        return true;
    }

    bool WriteExclusive128(Common::ProcessAddress vaddr, const u128 data, const u128 expected) {
        bool rasterizer = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive128 @ {:#016x} = {:#016x}{:016X}",
                          GetInteger(vaddr), static_cast<u64>(data[1]), static_cast<u64>(data[0]));
            },
            [&]() { rasterizer = true; });
        if (ptr) {
            bool stored = false;
            const auto store = [&] {
                stored = Common::AtomicCompareAndSwap(reinterpret_cast<u64*>(ptr), data, expected);
                return stored;
            };
            if (rasterizer) {
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(u128), store);
            } else {
                store();
            }
            return stored;
        }
        return true;
    }

    void HandleRasterizerDownload(VAddr v_address, size_t size, ReadbackDiagnostics::Caller caller) {
        ReadbackDiagnostics::Scope diagnostics{caller, size};
        using ReadbackDiagnostics::Event;
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        auto& gpu_device_memory = system.Host1x().MemoryManager();
        const size_t core = system.GetCurrentHostThreadID();
        diagnostics.BindCore(core);
        const u64 generation = read_traps.Generation();
        if (core >= Core::Hardware::NUM_CPU_CORES) {
            thread_local Common::ScratchBuffer<u32> host_thread_scratch;
            thread_local HostReadbackCache host_read_cache;
            auto& gpu = system.GPU();
            const u64 offset = v_address & YUZU_PAGEMASK;
            if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed) &&
                current_page_table->fastmem_arena && p != nullptr &&
                HostReadbackCache::FitsInPage(offset, size)) {
                diagnostics.Add(Event::HostGate);
                const auto resolve_page = [&](const u8* pointer, u64 trap_generation) {
                    HostReadbackCache::Page page{};
                    size_t aliases = 0;
                    if (pointer != nullptr) {
                        gpu_device_memory.ApplyOpOnPointer(
                            pointer, host_thread_scratch, [&](DAddr address) {
                                ++aliases;
                                if (address != 0 && (address & YUZU_PAGEMASK) == offset &&
                                    gpu_device_memory.GetPointer<u8>(address) == pointer) {
                                    page = {this, pointer - offset, address - offset,
                                            trap_generation, readback_owner};
                                }
                            });
                    }
                    if (aliases != 1 || page.owner == nullptr) {
                        page = {};
                    }
                    return std::pair{page, aliases};
                };
                const auto [page, aliases] = resolve_page(p, generation);
                if (page.owner != nullptr) {
                    diagnostics.Add(Event::HostEligible);
                    diagnostics.SetAliases(aliases);
                    const u64 work_generation = gpu.ReadbackGeneration();
                    if (host_read_cache.CanReuse(page, aliases, work_generation, offset, size) &&
                        read_traps.Generation() == generation &&
                        gpu.ReadbackGeneration() == work_generation &&
                        GetPointerImpl(v_address, []() {}, []() {}) == p) {
                        diagnostics.Add(Event::HostHit);
                        DisarmReadTraps(v_address, size, generation);
                        return;
                    }
                    host_read_cache.Invalidate();
                    diagnostics.Add(Event::HostMiss);
                    diagnostics.Add(Event::GpuPage);
                    const auto area = gpu.OnCPURead(page.device_page, YUZU_PAGESIZE);
                    const auto [current_page, current_aliases] = resolve_page(
                        GetPointerImpl(v_address, []() {}, []() {}), read_traps.Generation());
                    const u64 completed_generation = gpu.ReadbackGeneration();
                    host_read_cache.Remember(page, area, current_page, current_aliases,
                                             completed_generation);
                    if (ReadbackDiagnostics::Enabled() &&
                        (page != current_page || current_aliases != 1 || page.owner == nullptr ||
                         page.owner_instance == 0 || page.host_page == nullptr ||
                         page.device_page == 0 || (page.device_page & YUZU_PAGEMASK) != 0 ||
                         page.device_page > ~u64{0} - YUZU_PAGESIZE ||
                         area.completed_generation == 0 ||
                         area.completed_generation != completed_generation ||
                         area.start_address > page.device_page ||
                         area.end_address < page.device_page + YUZU_PAGESIZE)) {
                        diagnostics.Add(Event::RememberRejected);
                    }
                    DisarmReadTraps(v_address, size, generation);
                    return;
                }
                diagnostics.Add(aliases > 1 ? Event::MultiAliasFallback : Event::OtherFallback);
            } else if (ReadbackDiagnostics::Enabled()) {
                diagnostics.Add(!current_page_table->fastmem_arena ? Event::FastmemFallback
                                                                  : Event::OtherFallback);
            }
            host_read_cache.Invalidate();
            gpu_device_memory.ApplyOpOnPointer(p, host_thread_scratch, [&](DAddr address) {
                diagnostics.AddAlias();
                diagnostics.Add(Event::GpuFallback);
                static_cast<void>(gpu.OnCPURead(address, size));
            });
            DisarmReadTraps(v_address, size, generation);
            return;
        }
        auto& current_area = rasterizer_read_areas[core];
        if (read_area_generations[core] != generation) {
            current_area = {};
            read_area_generations[core] = generation;
        }
        gpu_device_memory.ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            diagnostics.AddAlias();
            const DAddr end_address = address + size;
            if (current_area.start_address <= address && end_address <= current_area.end_address)
                [[likely]] {
                diagnostics.Add(Event::AreaHit);
                return;
            }
            diagnostics.Add(Event::AreaMiss);
            const auto capture_shadow = [&] {
                CoreReadbackShadow::Snapshot snapshot;
                const u64 offset = v_address & YUZU_PAGEMASK;
                if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
                    !current_page_table->fastmem_arena || p == nullptr ||
                    !HostReadbackCache::FitsInPage(offset, size)) {
                    return snapshot;
                }
                const u64 trap_before = read_traps.Generation();
                const u64 work_before = system.GPU().ReadbackGeneration();
                // This runs on guest fibers: see Common::FiberSafeTls.
                thread_local Common::ScratchBuffer<u32> tls_shadow_scratch;
                auto& shadow_scratch = *Common::FiberSafeTls([] { return &tls_shadow_scratch; });
                gpu_device_memory.ApplyOpOnPointer(p, shadow_scratch, [&](DAddr alias) {
                    ++snapshot.aliases;
                    if (alias == address && alias != 0 && (alias & YUZU_PAGEMASK) == offset &&
                        gpu_device_memory.GetPointer<u8>(alias) == p) {
                        snapshot.page = {this, p - offset, alias - offset,
                                         trap_before, readback_owner};
                    }
                });
                if (snapshot.aliases != 1 || read_traps.Generation() != trap_before ||
                    GetPointerImpl(v_address, []() {}, []() {}) != p ||
                    system.GPU().ReadbackGeneration() != work_before) {
                    snapshot.page = {};
                    return snapshot;
                }
                snapshot.generation = work_before;
                return snapshot;
            };
            CoreReadbackCapacityShadow::State* capacity = nullptr;
            if (CoreReadbackCapacityShadow::Enabled()) {
                auto& state = core_readback_capacity_shadows[core];
                if (!state) {
                    state = std::make_unique<CoreReadbackCapacityShadow::State>();
                }
                capacity = state.get();
            }
            const CoreReadbackShadow::Snapshot shadow_before = capture_shadow();
            if (core_readback_caches[core].CanReuse(shadow_before.page, shadow_before.aliases,
                                                   shadow_before.generation,
                                                   v_address & YUZU_PAGEMASK, size)) {
                const auto confirmed = capture_shadow();
                if (confirmed.page == shadow_before.page && confirmed.aliases == 1 &&
                    confirmed.generation == shadow_before.generation) {
                    if (capacity) {
                        capacity->Before(shadow_before, capture_shadow, v_address & YUZU_PAGEMASK,
                                         size, true, core);
                    }
                    diagnostics.Add(Event::CoreCacheHit);
                    return;
                }
            }
            if (capacity) {
                capacity->Before(shadow_before, capture_shadow, v_address & YUZU_PAGEMASK,
                                 size, false, core);
            }
            if (CoreReadbackShadow::Enabled()) {
                if (core_readback_shadows[core].Before(shadow_before, v_address & YUZU_PAGEMASK, size)) {
                    core_readback_shadows[core].Confirm(
                        read_traps.Generation() == shadow_before.page.trap_generation &&
                        system.GPU().ReadbackGeneration() == shadow_before.generation &&
                        GetPointerImpl(v_address, []() {}, []() {}) == p);
                }
            }
            diagnostics.Add(Event::GpuCore);
            current_area = system.GPU().OnCPURead(address, size);
            const auto current = capture_shadow();
            if (capacity) {
                capacity->After(shadow_before, current_area, current);
            }
            core_readback_caches[core].Remember(shadow_before.page, current_area, current.page,
                                               current.aliases, current.generation);
            if (CoreReadbackShadow::Enabled()) {
                core_readback_shadows[core].After(shadow_before, current_area, current, core);
            }
        });
        // Only once every device alias is flushed (or inside an area flushed after this
        // generation's traps were armed): a disarmed page is read through fastmem without trapping.
        DisarmReadTraps(v_address, size, generation);
    }

    /// A CPU write to rasterizer-cached memory: tells the GPU caches (OnCPUWrite, which may wait
    /// for their locks), then runs `write` (the store itself) and collects the written range under
    /// the page's CachedWriteLock, so an ownership transfer of the page sees either both or
    /// neither. A cache that tracked a page again between its mark and the store took the old
    /// bytes as clean: the write then marks its pages again (MarkAgainIfTracked).
    /// `write` returns nothing, or whether it stored (an exclusive store that failed, a refused
    /// reservation): the coherence fabric publishes only a store that happened (EDEN_NX2_COH,
    /// VideoCommon::Coh::StoreSection).
    template <typename F>
    void HandleRasterizerWrite(VAddr v_address, size_t size, F&& write) {
        // Read before the caches are told: a page tracked again after it shows as a change.
        const u64 generation = Core::g_pages_tracked_generation.load(std::memory_order_relaxed);
        if (MarkAndStore(v_address, size, std::forward<F>(write))) {
            MarkAgainIfTracked(v_address, size, generation);
        }
    }

    // The ninth alias spills the inline set once. The vector outlives the store section;
    // the collector is per host thread and the section never yields or re-enters it.
    [[gnu::noinline]] static DAddr* SpillAlias(const DAddr* aliases, size_t count, DAddr addr) {
        thread_local std::vector<DAddr> spill;
        if (count == 8) {
            spill.assign(aliases, aliases + count);
        }
        spill.push_back(addr);
        return spill.data();
    }

    /// HandleRasterizerWrite without the check after the store. True when a cache was told at
    /// once (OnCPUWrite marked the range CPU-modified) rather than through a collected write,
    /// which is gathered after the store and can't miss it.
    template <typename F>
    bool MarkAndStore(VAddr v_address, size_t size, F&& write) {
        u8* const p = GetPointerImpl(
            v_address, []() {}, []() {});
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        std::array<DAddr, 8> collect;
        DAddr* aliases = collect.data();
        size_t num_collect = 0;
        bool marked = false;
        system.Host1x().MemoryManager().ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            if (VideoCommon::PageCensus::On() && VideoCommon::PageCensus::InCpuStore()) [[unlikely]] {
                VideoCommon::PageCensus::CpuStore(address, size);
            }
            auto& current_area = rasterizer_write_areas[core];
            PAddr subaddress = address >> YUZU_PAGEBITS;
            // Performance note:
            // It may not be a good idea to assume accesses are within the same subaddress (i.e same page)
            // It is often the case the games like to access wildly different addresses. Hence why I propose
            // we should let the compiler just do it's thing...
            if (current_area.last_address != subaddress) {
                // Short circuit the need to check for address/size
                const bool tells = address != 0 && size != 0;
                auto const do_collection = tells && system.GPU().OnCPUWrite(address, size);
                if (do_collection) {
                    current_area.last_address = subaddress;
                } else {
                    marked |= tells;
                    return;
                }
            }
            if (num_collect < collect.size()) {
                collect[num_collect++] = address;
            } else {
                aliases = SpillAlias(aliases, num_collect++, address);
            }
        });
        // EDEN_NX2_EXACT_STORES: what this store is collected at, for its section's end
        VideoCommon::Coh::t_collect = {aliases, num_collect, size, core};
        // (the lock, and with EDEN_NX2_COH the store's publish when it is released)
        VideoCommon::Coh::StoreSection lk{CachedWriteLock(p)};
        // The store first: a gather between the two then can't inline the old bytes.
        if constexpr (std::is_void_v<std::invoke_result_t<F&>>) {
            write();
        } else {
            lk.stored = write();
        }
        for (size_t i = 0; i < num_collect; ++i) {
            CollectDirty(core, aliases[i], size);
        }
        return marked;
    }

    /// After a store that marked its pages at once (MarkAndStore): pages tracked again since
    /// `generation` (read before the mark), over a page of the write that is cached now, may hold
    /// a cache's copy of the old bytes taken as clean; the write marks them again, so the next
    /// upload takes the stored ones (else they stay lost until the page is written again).
    void MarkAgainIfTracked(VAddr v_address, size_t size, u64 generation) {
        // Pairs with NoteTrackedAgain's: the store is in the cache's read, or the bump is seen
        // here. Acquire: a bump seen comes with the page types set before it.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (Core::g_pages_tracked_generation.load(std::memory_order_acquire) == generation) {
            return;
        }
        const u64 first_page = v_address >> YUZU_PAGEBITS;
        const u64 last_page = (v_address + (std::max<size_t>)(size, 1) - 1) >> YUZU_PAGEBITS;
        bool tracked = false;
        for (u64 page = first_page; page <= last_page && !tracked; ++page) {
            tracked = std::as_const(current_page_table->entries)[page].Type() ==
                      Common::PageType::RasterizerCachedMemory;
        }
        if (!tracked) {
            return; // untracked pages are CPU-modified to every cache: the next upload reads them
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CpuWriteRemarked);
        VideoCommon::Coh::t_collect_repair = true; // EDEN_NX2_EXACT_STORES: stored bytes, re-marked
        MarkAndStore(v_address, size, [] { return false; });
        VideoCommon::Coh::t_collect_repair = false; // (never left for another section)
    }

    void CollectDirty(size_t core, DAddr address, size_t size) {
        if (gpu_dirty_managers[core].Collect(address, size)) [[unlikely]] {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirtyCollectSplit);
        }
    }

    void HandleRasterizerWrite(VAddr v_address, size_t size) {
        VideoCommon::Coh::t_collect_repair = true; // EDEN_NX2_EXACT_STORES: bytes guest memory holds
        MarkAndStore(v_address, size, [] { return false; }); // no store to check after
        VideoCommon::Coh::t_collect_repair = false; // (never left for another section)
    }

    struct GPUDirtyState {
        PAddr last_address;
    };

    void InvalidateGPUMemory(u8* p, size_t size) {
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        auto& gpu = system.GPU();
        system.Host1x().MemoryManager().ApplyOpOnPointer(
            p, scratch_buffers[core], [&](DAddr address) { gpu.InvalidateRegion(address, size, true); });
    }

    Core::System& system;
    Common::PageTable* current_page_table = nullptr;

    std::array<VideoCore::RasterizerDownloadArea, Core::Hardware::NUM_CPU_CORES> rasterizer_read_areas{};
    std::array<u64, Core::Hardware::NUM_CPU_CORES> read_area_generations{};
    std::array<CoreReadbackShadow::State, Core::Hardware::NUM_CPU_CORES> core_readback_shadows{};
    std::array<CoreReadbackCache, Core::Hardware::NUM_CPU_CORES> core_readback_caches{};
    std::array<std::unique_ptr<CoreReadbackCapacityShadow::State>, Core::Hardware::NUM_CPU_CORES>
        core_readback_capacity_shadows{};
    ReadTraps read_traps;
    static inline std::atomic<u64> next_readback_owner{1};
    const u64 readback_owner{next_readback_owner.fetch_add(1, std::memory_order_relaxed)};
    std::mutex read_trap_mutex;
    std::array<GPUDirtyState, Core::Hardware::NUM_CPU_CORES> rasterizer_write_areas{};
    std::array<Common::ScratchBuffer<u32>, Core::Hardware::NUM_CPU_CORES> scratch_buffers{};
    std::span<Core::GPUDirtyMemoryManager> gpu_dirty_managers;
    std::mutex sys_core_guard;
#ifdef __ANDROID__
    std::optional<Common::HeapTracker> heap_tracker;
    Common::HeapTracker* host_buffer{};
#else
    Common::HostMemory* host_buffer{};
#endif
};

Memory::Memory(Core::System& system_) : system{system_} {
    Reset();
}

Memory::~Memory() = default;

void Memory::Reset() {
    impl = std::make_unique<Impl>(system);
}

void Memory::SetCurrentPageTable(Kernel::KProcess& process) {
    impl->SetCurrentPageTable(process);
}

bool Memory::MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                             Common::PhysicalAddress target, Common::MemoryPermission perms,
                             bool separate_heap) {
    return impl->MapMemoryRegion(page_table, base, size, target, perms, separate_heap);
}

void Memory::UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         bool separate_heap, Common::Nx2Direct::InFlightList* in_flight) {
    impl->UnmapRegion(page_table, base, size, separate_heap, in_flight);
}

void Memory::RetireRegion(const Common::PageTable& page_table, Common::ProcessAddress base,
                          u64 size, Common::Nx2Direct::InFlightList* in_flight) {
    impl->RetireRegion(page_table, base, size, in_flight);
}

void Memory::ProtectRegion(Common::PageTable& page_table, Common::ProcessAddress vaddr, u64 size,
                           Common::MemoryPermission perms) {
    impl->ProtectRegion(page_table, GetInteger(vaddr), size, perms);
}

bool Memory::IsValidVirtualAddress(const Common::ProcessAddress vaddr) const {
    const auto& page_table = *impl->current_page_table;
    const size_t page = vaddr >> YUZU_PAGEBITS;
    if (page >= page_table.entries.size()) {
        return false;
    }
    const auto [pointer, type] = page_table.entries[page].PointerType();
    return pointer != 0 || type == Common::PageType::RasterizerCachedMemory ||
           type == Common::PageType::DebugMemory;
}

bool Memory::IsValidVirtualAddressRange(Common::ProcessAddress base, u64 size) const {
    Common::ProcessAddress end = base + size;
    if (end < base) {
        return false;
    }
    Common::ProcessAddress page = Common::AlignDown(GetInteger(base), YUZU_PAGESIZE);

    for (; page < end; page += YUZU_PAGESIZE) {
        if (!IsValidVirtualAddress(page)) {
            return false;
        }
    }

    return true;
}

u8* Memory::GetPointer(Common::ProcessAddress vaddr) {
    return impl->GetPointer(vaddr);
}

u8* Memory::GetPointerSilent(Common::ProcessAddress vaddr) {
    return impl->GetPointerSilent(vaddr);
}

const u8* Memory::GetPointer(Common::ProcessAddress vaddr) const {
    return impl->GetPointer(vaddr);
}

u8 Memory::Read8(const Common::ProcessAddress addr) {
    return impl->Read8(addr);
}

u16 Memory::Read16(const Common::ProcessAddress addr) {
    return impl->Read16(addr);
}

u32 Memory::Read32(const Common::ProcessAddress addr) {
    return impl->Read32(addr);
}

bool Memory::Read32Acquire(const Common::ProcessAddress addr, u32& value) {
    return impl->Read32Acquire(addr, value);
}

u64 Memory::Read64(const Common::ProcessAddress addr) {
    return impl->Read64(addr);
}

void Memory::Write8(Common::ProcessAddress addr, u8 data) {
    impl->Write8(addr, data);
}

void Memory::Write16(Common::ProcessAddress addr, u16 data) {
    impl->Write16(addr, data);
}

void Memory::Write32(Common::ProcessAddress addr, u32 data) {
    impl->Write32(addr, data);
}

void Memory::Write64(Common::ProcessAddress addr, u64 data) {
    impl->Write64(addr, data);
}

bool Memory::WriteExclusive8(Common::ProcessAddress addr, u8 data, u8 expected) {
    return impl->WriteExclusive8(addr, data, expected);
}

bool Memory::WriteExclusive16(Common::ProcessAddress addr, u16 data, u16 expected) {
    return impl->WriteExclusive16(addr, data, expected);
}

bool Memory::WriteExclusive32(Common::ProcessAddress addr, u32 data, u32 expected) {
    return impl->WriteExclusive32(addr, data, expected);
}

bool Memory::WriteExclusive64(Common::ProcessAddress addr, u64 data, u64 expected) {
    return impl->WriteExclusive64(addr, data, expected);
}

bool Memory::WriteExclusive128(Common::ProcessAddress addr, u128 data, u128 expected) {
    return impl->WriteExclusive128(addr, data, expected);
}

std::string Memory::ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
    return impl->ReadCString(vaddr, max_length);
}

bool Memory::ReadBlock(const Common::ProcessAddress src_addr, void* dest_buffer,
                       const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, false);
}

bool Memory::ReadBlockUnsafe(const Common::ProcessAddress src_addr, void* dest_buffer,
                             const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, true);
}

const u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) const {
    return impl->GetSpan(src_addr, size);
}

u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) {
    return impl->GetSpan(src_addr, size);
}

bool Memory::WriteBlock(const Common::ProcessAddress dest_addr, const void* src_buffer,
                        const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, false);
}

bool Memory::WriteBlockUnsafe(const Common::ProcessAddress dest_addr, const void* src_buffer,
                              const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, true);
}

bool Memory::CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr,
                       const std::size_t size) {
    return impl->CopyBlock(dest_addr, src_addr, size);
}

bool Memory::ZeroBlock(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->ZeroBlock(dest_addr, size);
}

void Memory::SetGPUDirtyManagers(std::span<Core::GPUDirtyMemoryManager> managers) {
    impl->gpu_dirty_managers = managers;
}

Result Memory::InvalidateDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->InvalidateDataCache(dest_addr, size);
}

Result Memory::StoreDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->StoreDataCache(dest_addr, size);
}

Result Memory::FlushDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->FlushDataCache(dest_addr, size);
}

void Memory::RasterizerMarkRegionCached(Common::ProcessAddress vaddr, u64 size, bool cached) {
    impl->RasterizerMarkRegionCached(GetInteger(vaddr), size, cached);
}

Common::Nx2Direct::LeaseMiss Memory::RasterizerMarkRegionLeased(Common::ProcessAddress vaddr,
                                                                u64 size, u8 mode,
                                                                u64 expected_offset) {
    return impl->RasterizerMarkRegionLeased(GetInteger(vaddr), size, mode, expected_offset);
}

u64 Memory::RasterizerLeaseDomain() const {
    return impl->RasterizerLeaseDomain();
}

void Memory::RasterizerAcknowledgeLeases() {
    impl->RasterizerAcknowledgeLeases();
}

void Memory::RasterizerArmReadTraps(Common::ProcessAddress vaddr, u64 size) {
    impl->RasterizerArmReadTraps(GetInteger(vaddr), size);
}

void Memory::MarkRegionDebug(Common::ProcessAddress vaddr, u64 size, bool debug) {
    impl->MarkRegionDebug(GetInteger(vaddr), size, debug);
}

bool ReadTrapsConfigured() {
    return !Settings::values.use_reactive_flushing.GetValue() &&
           Settings::values.cpu_backend.GetValue() != Settings::CpuBackend::Nce;
}

std::atomic<u32>& DeferredBackingWrites() {
    static std::atomic<u32> count{};
    return count;
}

namespace {
// Dekker-style: a writer counts itself in, then looks for a transfer; a transfer raises its flag,
// then looks for writers. Both sides sequentially consistent, so at least one sees the other.
std::atomic<u32> backing_writers{};
std::atomic<bool> backing_transfer{};
} // namespace

bool TryExcludeBackingWrites() {
    if (backing_transfer.exchange(true, std::memory_order_seq_cst)) {
        return false;
    }
    if (backing_writers.load(std::memory_order_seq_cst) != 0) {
        backing_transfer.store(false, std::memory_order_seq_cst);
        return false;
    }
    return true;
}

void EndBackingWriteExclusion() {
    backing_transfer.store(false, std::memory_order_seq_cst);
}

BackingWriteScope::BackingWriteScope() {
    while (true) {
        backing_writers.fetch_add(1, std::memory_order_seq_cst);
        if (!backing_transfer.load(std::memory_order_seq_cst)) {
#ifdef NX2_COH_DIAG
            if (Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder)
                ++recorder_depth;
#endif
            return;
        }
        // A copy-back is running (it never waits): step out until it is done.
        backing_writers.fetch_sub(1, std::memory_order_seq_cst);
        while (backing_transfer.load(std::memory_order_seq_cst)) {
            std::this_thread::yield();
        }
    }
}

BackingWriteScope::~BackingWriteScope() {
#ifdef NX2_COH_DIAG
    if (Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder) {
        if (!recorder_depth) std::abort();
        --recorder_depth;
    }
#endif
    backing_writers.fetch_sub(1, std::memory_order_seq_cst);
}

std::mutex& CachedWriteLock(const void* host_pointer) {
    static std::array<std::mutex, 1024> locks;
    const u64 page = reinterpret_cast<uintptr_t>(host_pointer) >> YUZU_PAGEBITS;
    return locks[(page * 0x9E3779B97F4A7C15ULL) >> 54];
}

std::atomic<u32>& CachedWriteLockWaiters() {
    static std::atomic<u32> waiters{};
    return waiters;
}

bool Memory::InvalidateNCE(Common::ProcessAddress vaddr, size_t size) {
    [[maybe_unused]] bool mapped = true;
    [[maybe_unused]] bool rasterizer = false;

    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr),
        [&] {
            LOG_ERROR(HW_Memory, "Unmapped InvalidateNCE for {} bytes @ {:#x}", size,
                      GetInteger(vaddr));
            mapped = false;
        },
        [&] { rasterizer = true; });
    if (rasterizer) {
        impl->InvalidateGPUMemory(ptr, size);
    }

#ifdef __ANDROID__
    if (!rasterizer && mapped) {
        impl->host_buffer->DeferredMapSeparateHeap(GetInteger(vaddr));
    }
#endif

    return mapped && ptr != nullptr;
}

bool Memory::ReadInvalidateNCE(Common::ProcessAddress vaddr, size_t size, ReadFaultArea& area) {
    bool rasterizer = false;
    u8* const ptr = impl->GetPointerImpl(GetInteger(vaddr), [] {}, [&] { rasterizer = true; });
    if (!rasterizer || ptr == nullptr) {
        return false;
    }
    bool visited = false;
    auto& gpu = system.GPU();
    thread_local Common::ScratchBuffer<u32> scratch;
    // Read buffer wait: one command per device alias below, but one protection for the
    // CPU page. A deferred alias would stay unread once another alias's read unprotected it: a
    // page with several aliases is not deferred (as the transfer takes only one alias).
    if (VideoCommon::Nx2Perf::t_read_defer_wait) {
        u32 aliases = 0;
        system.Host1x().MemoryManager().ApplyOpOnPointer(ptr, scratch,
                                                          [&aliases](DAddr) { ++aliases; });
        if (aliases > 1) {
            VideoCommon::Nx2Perf::t_read_defer_wait = false;
        }
    }
    system.Host1x().MemoryManager().ApplyOpOnPointer(ptr, scratch, [&](DAddr address) {
        visited = true;
        if (area.start <= address && address + size <= area.end &&
            gpu.TryReadInvalidation(address, size, area.generation)) {
            // Flushed with no GPU work published since: only the caches' bookkeeping was left.
            return;
        }
        const auto flushed = gpu.ReadAndInvalidate(address, size);
        area = {.start = flushed.start_address,
                .end = flushed.end_address,
                .generation = flushed.completed_generation};
    });
    return visited && VideoCommon::Nx2Perf::t_read_wait_tick == 0;
}

bool Memory::InvalidateSeparateHeap(void* fault_address) {
#ifdef __ANDROID__
    return impl->host_buffer->DeferredMapSeparateHeap(static_cast<u8*>(fault_address));
#else
    return false;
#endif
}

} // namespace Core::Memory
