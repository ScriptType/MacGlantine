// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
#include <span>

#include "common/common_types.h"
#include "common/fiber_tls.h"
#include "common/nx2_direct_hook.h"
#include "common/range_mutex.h"
#include "common/scratch_buffer.h"
#include "common/sparse_large_vector.h"
#include "video_core/texture_cache/nx2_preserve.h"

namespace Kernel { class KProcess; }

namespace Core {

constexpr size_t DEVICE_PAGEBITS = 12ULL;
constexpr size_t DEVICE_PAGESIZE = 1ULL << DEVICE_PAGEBITS;
constexpr size_t DEVICE_PAGEMASK = DEVICE_PAGESIZE - 1ULL;

class DeviceMemory;
class System;

namespace Memory {
class Memory;
}

/// Bumped (NoteTrackedAgain) each time a cache takes pages' CPU writes and treats them as clean
/// from then on, before it reads their guest memory: pages tracked again (UpdatePagesCachedCount
/// with a positive delta) and texture refreshes of pages that stayed tracked. A CPU store into a
/// cached page marks it (Memory's HandleRasterizerWrite, OnCPUWrite) before it stores; a cache
/// taking the page in between reads the old bytes. A store that sees this changed after it stored
/// marks its pages again (MarkAgainIfTracked in memory.cpp). Own cache line (128 bytes on Apple
/// Silicon): bumped by the GPU thread, read by every core's cached stores.
alignas(128) inline std::atomic<u64> g_pages_tracked_generation{};

/// Before the caller reads guest memory it takes as clean: a CPU store whose check after it
/// stored doesn't see this stored before that read.
inline void NoteTrackedAgain() {
    g_pages_tracked_generation.fetch_add(1, std::memory_order_seq_cst);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // KickDeferScope: another thread re-protected pages and has not kicked the vCPUs yet:
    // pages this caller takes as clean may be among them (tracked again here without a protection
    // change), so the kick comes now, before the caller reads them. This thread's own owed kick
    // comes at its scope's end, before it reads.
    if (Common::Nx2Direct::g_kicks_owed.load(std::memory_order_acquire) >
        (Common::Nx2Direct::t_kick_owed ? 1U : 0U)) [[unlikely]] {
        if (const auto kick = Common::Nx2Direct::g_kick_cross) {
            kick();
        }
    }
}

template <typename DTraits>
struct DeviceMemoryManagerAllocator;

struct Asid {
    size_t id;
};

template <typename Traits>
class DeviceMemoryManager {
    using DeviceInterface = typename Traits::DeviceInterface;
    using DeviceMethods = typename Traits::DeviceMethods;

public:
    DeviceMemoryManager(const DeviceMemory& device_memory);
    ~DeviceMemoryManager();

    static constexpr bool HAS_FLUSH_INVALIDATION = true;
    static constexpr size_t AS_BITS = Traits::device_virtual_bits;

    void BindInterface(DeviceInterface* device_inter);

    DAddr Allocate(size_t size);
    void AllocateFixed(DAddr start, size_t size);
    void Free(DAddr start, size_t size);

    void Map(DAddr address, VAddr virtual_address, size_t size, Asid asid, bool track = false);

    void Unmap(DAddr address, size_t size);

    VideoCommon::Preserve::Backings preserves;
    void PreserveDevice(DAddr address, size_t size, bool release);
    void ObservePreserve(const VideoCommon::Preserve::Run& run, bool add);
    struct PreserveOrigin {
        std::shared_ptr<Kernel::KProcess> process;
        u64 epoch;
    };
    [[nodiscard]] PreserveOrigin SamplePreserve(Core::System& system);
    [[nodiscard]] VideoCommon::Preserve::Admission AdmitPreserve(
        const std::shared_ptr<VideoCommon::Preserve::Batch>& batch, u64 generation,
        Core::System& system, const PreserveOrigin& origin);

    // Unmap has to drop mapping_guard for invalidation callbacks. Reject a pin
    // through that interval too, starting before BeginRetire.
    [[nodiscard]] std::unique_lock<std::mutex> TryPinInline() noexcept {
        std::unique_lock lock{mapping_guard, std::try_to_lock};
        if (!lock || retiring_mappings != 0) return {};
        return lock;
    }

    void TrackContinuityImpl(DAddr address, VAddr virtual_address, size_t size, Asid asid);
    void TrackContinuity(DAddr address, VAddr virtual_address, size_t size, Asid asid) {
        std::scoped_lock lk(mapping_guard);
        TrackContinuityImpl(address, virtual_address, size, asid);
    }

    // Write / Read
    template <typename T>
    T* GetPointer(DAddr address);

    template <typename T>
    const T* GetPointer(DAddr address) const;

    template <typename Func>
    void ApplyOpOnPAddr(PAddr address, Common::ScratchBuffer<u32>& buffer, Func&& operation) {
        DAddr subbits = DAddr(address & page_mask);
        const u32 base = LoadDeviceOf(address >> page_bits);
        if ((base >> MULTI_FLAG_BITS) == 0) [[likely]] {
            const DAddr d_address = (DAddr(base) << page_bits) + subbits;
            operation(d_address);
            return;
        }
        InnerGatherDeviceAddresses(buffer, address);
        for (u32 value : buffer) {
            operation((DAddr(value) << page_bits) + subbits);
        }
    }

    template <typename Func>
    void ApplyOpOnPointer(const u8* p, Common::ScratchBuffer<u32>& buffer, Func&& operation) {
        PAddr address = GetRawPhysicalAddr<u8>(p);
        ApplyOpOnPAddr(address, buffer, operation);
    }

    PAddr GetPhysicalRawAddressFromDAddr(DAddr address) const {
        PAddr subbits = PAddr(address & page_mask);
        auto paddr = LoadPhysical(address >> page_bits);
        if (paddr == 0) {
            return 0;
        }
        return (PAddr(paddr - 1) << page_bits) + subbits;
    }

    template <typename T>
    void Write(DAddr address, T value);

    template <typename T>
    T Read(DAddr address) const;

    /// The guest DRAM backing every device page maps into (host_memory.cpp): its host base and
    /// size. Direct windows import parts of it (direct storage buffers).
    [[nodiscard]] u8* PhysicalBase() const noexcept {
        return reinterpret_cast<u8*>(physical_base);
    }
    [[nodiscard]] size_t PhysicalSize() const noexcept {
        return physical_size;
    }

    /// The host range of [src_addr, src_addr + size) if its pages are consecutive in the DRAM
    /// backing (walks them: the continuity runs are only kept for preallocated regions) and all
    /// belong to the process leases protect (the one registered under the current lease domain,
    /// Common::Nx2Direct::g_lease_domain), else nullptr. `unleasable` is set when a mapped page
    /// fails the owner check (the walk stops there, contiguous or not); a range that is only not
    /// contiguous (or has unmapped pages) leaves it false. Does not read the memory.
    u8* HostSpan(const DAddr src_addr, const std::size_t size, bool& unleasable);

    /// Some backing page of [addr, addr + size) has more than one device mapping (or a page is
    /// unmapped): such a range is not shadow-writer eligible (a draw could write one backing
    /// through two device ranges).
    [[nodiscard]] bool AnyBackingMultiMapped(DAddr addr, size_t size) const noexcept {
        if (size == 0) {
            return false;
        }
        const size_t last = (addr + size - 1) >> page_bits;
        for (size_t page = addr >> page_bits; page <= last; ++page) {
            const u32 physical = LoadPhysical(page);
            if (physical == 0 || (LoadDeviceOf(physical - 1U) >> MULTI_FLAG_BITS) != 0) {
                return true;
            }
        }
        return false;
    }

    /// `func(begin, size)` for each run of mapped device pages in [addr, addr + size) whose owner
    /// fails HostSpan's lease check (the pages to take out of direct, not the whole range).
    template <typename Func>
    void ForEachUnleasable(DAddr addr, size_t size, Func&& func) const {
        if (size == 0) {
            return;
        }
        const u64 asid = CurrentLeaseAsid();
        size_t run_first = 0;
        size_t run_count = 0;
        const size_t last = (addr + size - 1) >> page_bits;
        for (size_t page = addr >> page_bits; page <= last; ++page) {
            if (LoadPhysical(page) != 0 && !OwnerLeasable(page, asid)) {
                run_first = run_count == 0 ? page : run_first;
                ++run_count;
            } else if (run_count != 0) {
                func(DAddr{run_first} << page_bits, run_count << page_bits);
                run_count = 0;
            }
        }
        if (run_count != 0) {
            func(DAddr{run_first} << page_bits, run_count << page_bits);
        }
    }

    /// How many bytes from src_addr (at most size) lie on pages consecutive in the backing.
    size_t HostContiguousPrefix(const DAddr src_addr, const std::size_t size);

    /// The first MappingGeneration; it only grows (a 64-bit count of a few bumps per mapping
    /// change never wraps).
    static constexpr u64 FIRST_MAPPING_GENERATION = 2;
    /// A generation no MappingGeneration ever equals: a caller with no walk to vouch for passes
    /// it (BufferCache::EnsureDirect then always walks again).
    static constexpr u64 FORCE_REWALK_GENERATION = 0;
    static_assert(FORCE_REWALK_GENERATION < FIRST_MAPPING_GENERATION);

    /// Changes whenever device pages are mapped or unmapped (caches of HostSpan results), and
    /// with the lease domain (Common::Nx2Direct::SetLeaseDomain): odd while Map/Unmap rewrite the
    /// entries or the domain changes, even while they are stable (a seqlock).
    [[nodiscard]] u64 MappingGeneration() const noexcept {
        return mapping_generation.load(std::memory_order_acquire);
    }

    u8* GetSpan(const DAddr src_addr, const std::size_t size);
    const u8* GetSpan(const DAddr src_addr, const std::size_t size) const;

    void ReadBlock(DAddr address, void* dest_pointer, size_t size);
    void ReadBlockUnsafe(DAddr address, void* dest_pointer, size_t size);
    void WriteBlock(DAddr address, const void* src_pointer, size_t size);
    bool WriteBlockUnsafe(DAddr address, const void* src_pointer, size_t size);

    /// A process whose page table the hypervisor runs becomes the one leases protect, under the
    /// lease domain of its attachment, with a fresh ASID (never one given out before: device
    /// pages another process left behind keep theirs) that is never given out again.
    Asid RegisterProcess(Memory::Memory* memory);
    void UnregisterProcess(Asid id);
    /// Whether `id` is still registered for `memory` (not unregistered, not given to another).
    [[nodiscard]] bool IsProcess(Asid id, const Memory::Memory* memory) const noexcept {
        return Process(id.id) == memory;
    }

    void UpdatePagesCachedCount(DAddr addr, size_t size, s32 delta);
    // Cover a borrowed PTE from shadow sampling through membership publication.
    // Every ordinary zero edge and direct fault clear takes this same lock.
    std::mutex& HoldAliasGuard() noexcept { return alias_guard; }
    [[nodiscard]] bool GuestCachedLocked(PAddr offset, VAddr guest, Memory::Memory* owner,
                                         size_t skip_page = 0);

    // New batch API to update multiple ranges with a single lock acquisition.
    void UpdatePagesCachedBatch(std::span<const std::pair<DAddr, size_t>> ranges, s32 delta);

    /// Direct guest memory: guest accesses to these pages fault while the GPU uses them (`mode`
    /// 1: writes, 2: every access, 0: none). Revocations take effect once acknowledged.
    /// `expected_offset`: the DRAM backing offset (PhysicalBase-relative) the caller resolved
    /// `addr` to, consecutive for the range: a page now mapping another backing page is a miss
    /// (pa) and its guest entry is left alone; runs break where the backing does. Returns, for
    /// mode 1 or 2, the pages whose guest mapping it could not protect.
    Common::Nx2Direct::LeaseMiss MarkLeased(DAddr addr, size_t size, u8 mode, u64 expected_offset);
    /// Waits until no vCPU can use a TLB entry from before the last revocation.
    void AcknowledgeLeases();

    /// Traps the next guest CPU read of these pages, to learn which GPU writes the CPU reads.
    void ArmReadTraps(DAddr addr, size_t size);

    /// EDEN_NX2_COH_HOLD: the guest virtual page that backs the device page of `addr` (0:
    /// unmapped)
    [[nodiscard]] VAddr GuestPageOf(DAddr addr);

    /// EDEN_NX2_DIRECT_AUDIT: of the device pages set in `word(0 .. num_words - 1)` (64 pages a
    /// word), the mapped ones whose owner no lease protects; `first_bad` gets the first one's
    /// address. Under the mapping lock (a Map is seen whole). Slow: a page walk. With an
    /// EDEN_NX2_DIRECT_TEST=foreign range it also retires them (test runs only).
    u64 AuditDirectOwners(u64 (*word)(u64), u64 num_words, DAddr& first_bad);

    /// EDEN_NX2_DIRECT_TEST=foreign:...,stale: the foreign range turns foreign now, as a remap
    /// would (the generation moves) but without the Map-time retire.
    void ActivateTestForeign();

private:
    struct TranslationEntry {
        DAddr guest_page{};
        u8* host_ptr{};
    };

    /// A thread's last four page translations of one manager. Several threads read through
    /// them (the GPU thread, the fencing thread, service threads): one cache shared by all was
    /// cleared by Map on a service thread between the GPU thread's null check of an entry and
    /// its use, and the GPU thread copied from address 0 (title 1 crashed every few minutes).
    struct TranslationCache {
        const void* owner{};
        u64 generation{};
        std::array<TranslationEntry, 4> slots{};
        u32 cursor{};
    };
    static inline thread_local TranslationCache t_cache{};

    /// This thread's translations, emptied when Map or Unmap ran since they were made.
    TranslationCache& Translations() {
        const u64 current = translation_generation.load(std::memory_order_acquire);
        TranslationCache& cache = *Common::FiberSafeTls([] { return &t_cache; });
        if (cache.owner != this || cache.generation != current) {
            cache = TranslationCache{.owner = this, .generation = current};
        }
        return cache;
    }

    // Internal helper that performs the update assuming the caller already holds the necessary lock.
    void UpdatePagesCachedCountNoLock(DAddr addr, size_t size, s32 delta);

private:
    static constexpr size_t device_virtual_bits = Traits::device_virtual_bits;
    static constexpr size_t device_as_size = 1ULL << device_virtual_bits;
    static constexpr size_t physical_min_bits = 32;
    static constexpr size_t physical_max_bits = 35; // covers the 12 GiB layout plus nx2 graphics server memory
    static constexpr size_t page_bits = 12;
    static constexpr size_t page_size = 1ULL << page_bits;
    static constexpr size_t page_mask = page_size - 1ULL;
    static constexpr u32 physical_address_base = 1U << page_bits;
    static constexpr u32 MULTI_FLAG_BITS = 31;
    static constexpr u32 MULTI_FLAG = 1U << MULTI_FLAG_BITS;
    static constexpr u32 MULTI_MASK = ~MULTI_FLAG;

    template <typename T>
    T* GetPointerFromRaw(PAddr addr) {
        return reinterpret_cast<T*>(physical_base + addr);
    }

    template <typename T>
    const T* GetPointerFromRaw(PAddr addr) const {
        return reinterpret_cast<T*>(physical_base + addr);
    }

    template <typename T>
    PAddr GetRawPhysicalAddr(const T* ptr) const {
        return static_cast<PAddr>(reinterpret_cast<uintptr_t>(ptr) - physical_base);
    }

    void WalkBlock(const DAddr addr, const std::size_t size, auto on_unmapped, auto on_memory,
                   auto increment);

    void CutContinuityAt(size_t page);

    void InnerGatherDeviceAddresses(Common::ScratchBuffer<u32>& buffer, PAddr address);

    /// EDEN_NX2_DIRECT_TEST=foreign: [addr, addr + size) overlaps the range taken as foreign.
    [[nodiscard]] bool TestForeign(DAddr addr, size_t size) const noexcept {
        return test_foreign_end != 0 && addr < test_foreign_end &&
               test_foreign_begin < addr + size &&
               test_foreign_active.load(std::memory_order_relaxed);
    }
    const u64 test_foreign_begin{Common::Nx2Direct::Test().foreign_begin};
    const u64 test_foreign_end{Common::Nx2Direct::Test().foreign_end};
    /// With EDEN_NX2_DIRECT_TEST=stale off from the start, ActivateTestForeign turns it on.
    std::atomic<bool> test_foreign_active{!Common::Nx2Direct::Test().stale};

    std::unique_ptr<DeviceMemoryManagerAllocator<Traits>> impl;

    const uintptr_t physical_base;
    const size_t physical_size;
    /// Even while the mappings are stable, odd while Map/Unmap rewrite them (a seqlock for
    /// lookups remembered by generation).
    std::atomic<u64> mapping_generation{FIRST_MAPPING_GENERATION};
    /// The process leases protect (RegisterProcess of the hypervisor's page table, cleared by its
    /// UnregisterProcess), its ASID and the lease domain it was registered under; written under
    /// mapping_guard, with the generation bumped by 2 (cached HostSpan answers go).
    static constexpr u64 NO_LEASE_ASID = ~u64{0};
    std::atomic<u64> lease_asid{NO_LEASE_ASID};
    std::atomic<u64> lease_incarnation{};
    std::atomic<Memory::Memory*> lease_process{};
    DeviceInterface* device_inter;

    struct TrackedEntry {
        VAddr cpu_backing_address;
        u32 continuity_tracker;
        u32 compressed_physical_ptr;
    };
    Common::SparseLargeVector<u32> compressed_device_addr;
    Common::SparseLargeVector<TrackedEntry> tracked_entries;

    // Memory protection management

    static constexpr size_t guest_max_as_bits = 39;
    static constexpr size_t guest_as_size = 1ULL << guest_max_as_bits;
    static constexpr size_t guest_mask = guest_as_size - 1ULL;
    static constexpr size_t asid_start_bit = guest_max_as_bits;

    // Process memory interfaces

    /// ASIDs a TrackedEntry can hold (the bits above the guest VA).
    static constexpr size_t MAX_ASIDS = size_t{1} << (64 - asid_start_bit);
    /// The registered processes by ASID, in chunks that never move once allocated: Map,
    /// MarkLeased and the cache counters read them without a lock while RegisterProcess adds
    /// (a deque's block map was reallocated under them). Written by Register/UnregisterProcess
    /// only, which their caller serializes (nvdrv's session lock).
    static constexpr size_t PROCESS_CHUNK_BITS = 12;
    static constexpr size_t PROCESS_CHUNK = size_t{1} << PROCESS_CHUNK_BITS;
    std::array<std::atomic<std::atomic<Memory::Memory*>*>, MAX_ASIDS / PROCESS_CHUNK>
        process_chunks{};
    size_t process_count{}; ///< ASIDs given out so far (the next fresh one)
    std::deque<size_t> id_pool;
    [[nodiscard]] Memory::Memory* Process(size_t asid) const noexcept {
        if (asid >= MAX_ASIDS) [[unlikely]] {
            return nullptr;
        }
        const std::atomic<Memory::Memory*>* const chunk =
            process_chunks[asid >> PROCESS_CHUNK_BITS].load(std::memory_order_acquire);
        return chunk != nullptr ? chunk[asid & (PROCESS_CHUNK - 1)].load(std::memory_order_acquire)
                                : nullptr;
    }
    void SetProcess(size_t asid, Memory::Memory* memory);

    /// lease_asid while its registration's lease domain is the current one, else NO_LEASE_ASID.
    [[nodiscard]] u64 CurrentLeaseAsid() const noexcept {
        const u64 incarnation = lease_incarnation.load(std::memory_order_acquire);
        if (incarnation == 0 ||
            incarnation != Common::Nx2Direct::g_lease_domain.load(std::memory_order_acquire)) {
            return NO_LEASE_ASID;
        }
        return lease_asid.load(std::memory_order_relaxed);
    }
    /// A device page entry's CPU backing belongs to `asid` (CurrentLeaseAsid) at a guest VA.
    [[nodiscard]] static bool LeaseOwner(VAddr cpu_backing_address, u64 asid) noexcept {
        return (cpu_backing_address >> asid_start_bit) == asid &&
               (cpu_backing_address & guest_mask) != 0;
    }
    /// The lease check of one device page (HostSpan, ForEachUnleasable, the audit): its owner is
    /// `asid` (CurrentLeaseAsid) and it is not in an EDEN_NX2_DIRECT_TEST=foreign range.
    [[nodiscard]] bool OwnerLeasable(size_t page, u64 asid) const noexcept {
        return asid != NO_LEASE_ASID && LeaseOwner(LoadBacking(page), asid) &&
               !TestForeign(DAddr{page} << page_bits, page_size);
    }

    /// The fields Map/Unmap/InsertCPUBacking store atomically (release), read without the lock
    /// (HostSpan, GetPointer, MarkLeased and the other walks: seqlock readers, validated by the
    /// mapping generation where it matters) with matching atomic loads, so the walks are free of
    /// data races. Relaxed: a plain load on arm64 (LDR, no barrier).
    [[nodiscard]] u32 LoadPhysical(size_t page) const noexcept {
        return std::atomic_ref<u32>(const_cast<u32&>(tracked_entries[page].compressed_physical_ptr))
            .load(std::memory_order_relaxed);
    }
    [[nodiscard]] VAddr LoadBacking(size_t page) const noexcept {
        return std::atomic_ref<VAddr>(const_cast<VAddr&>(tracked_entries[page].cpu_backing_address))
            .load(std::memory_order_relaxed);
    }
    /// The physical-to-device reverse map's word of a backing page (a device page, or
    /// MULTI_FLAG and a list), read without the lock (ApplyOpOnPAddr); stored atomically under
    /// mapping_guard.
    [[nodiscard]] u32 LoadDeviceOf(size_t backing_page) const noexcept {
        return std::atomic_ref<u32>(const_cast<u32&>(compressed_device_addr[backing_page]))
            .load(std::memory_order_acquire);
    }
    void StoreDeviceOf(size_t backing_page, u32 value) noexcept {
        std::atomic_ref<u32>(compressed_device_addr.GetAndFault(backing_page))
            .store(value, std::memory_order_release);
    }
    [[nodiscard]] u32 LoadContinuity(size_t page) const noexcept {
        return std::atomic_ref<u32>(const_cast<u32&>(tracked_entries[page].continuity_tracker))
            .load(std::memory_order_relaxed);
    }
    /// The run counts' stores (under mapping_guard), atomic for GetSpan's and WalkBlock's
    /// readers without the lock.
    void StoreContinuity(size_t page, u32 value) noexcept {
        std::atomic_ref<u32>(tracked_entries.GetUnchecked(page).continuity_tracker)
            .store(value, std::memory_order_relaxed);
    }

    std::pair<Asid, VAddr> ExtractCPUBacking(size_t page_index) {
        auto content = LoadBacking(page_index);
        const VAddr address = content & guest_mask;
        const Asid asid{static_cast<size_t>(content >> asid_start_bit)};
        return std::make_pair(asid, address);
    }

    /// An atomic store (MarkLeased reads the field without the lock, a seqlock read).
    void InsertCPUBacking(size_t page_index, VAddr address, Asid asid) {
        std::atomic_ref<VAddr>(tracked_entries.GetUnchecked(page_index).cpu_backing_address)
            .store(address | (asid.id << asid_start_bit), std::memory_order_release);
    }

    /// Starts past every earlier manager's: one built where a destroyed one was must not match
    /// the translations a thread kept for that one (Translations compares owner and generation).
    static inline std::atomic<u64> next_generation_base{1};
    /// Bumped by Map and Unmap
    std::atomic<u64> translation_generation{next_generation_base.fetch_add(1ULL << 32)};
    using CounterType = u8;
    using CounterAtomicType = std::atomic_uint8_t;
    static constexpr size_t subentries = 8 / sizeof(CounterType);
    static constexpr size_t subentries_mask = subentries - 1;
    static constexpr size_t subentries_shift =
        std::countr_zero(sizeof(u64)) - std::countr_zero(sizeof(CounterType));
    class CounterEntry final {
    public:
        CounterEntry() = default;

        CounterAtomicType& Count(std::size_t page) {
            return values[page & subentries_mask];
        }

        const CounterAtomicType& Count(std::size_t page) const {
            return values[page & subentries_mask];
        }

    private:
        std::array<CounterAtomicType, subentries> values{};
    };
    static_assert(sizeof(CounterEntry) == subentries * sizeof(CounterType),
                  "CounterEntry should be 8 bytes!");

    static constexpr size_t num_counter_entries =
        (1ULL << (device_virtual_bits - page_bits)) / subentries;
    using CachedPages = std::array<CounterEntry, num_counter_entries>;
    std::unique_ptr<CachedPages> cached_pages;
    /// Diagnostic (cache_alias_uncache): device pages counted cached per backing physical page
    /// (their 0 <-> 1 transitions; saturating): an uncache while another device page backed by
    /// the same physical page still counts it cached is counted.
    /// Zeroed pages from calloc (untouched pages cost nothing; no initialisation loop at boot),
    /// accessed through std::atomic_ref. Allocated and freed out of line (AllocPhysCached,
    /// FreePhysCached: the constructor and destructor keep their shape).
    u8* phys_cached = nullptr;
    size_t phys_cached_pages = 0;
    [[gnu::noinline]] void AllocPhysCached() noexcept;
    [[gnu::noinline]] void FreePhysCached() noexcept;
    [[gnu::noinline]] void NoteCachedTransition(size_t page, bool cached) noexcept;
    std::mutex alias_guard;
    /// Locked over whole device pages (the counters are per page; UpdatePagesCachedCount/Batch)
    Common::RangeMutex counter_guard;
    std::mutex mapping_guard;
    size_t retiring_mappings{}; // under mapping_guard


};

} // namespace Core
