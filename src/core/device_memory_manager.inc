// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <cstdlib>
#include <limits>
#include <thread>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <algorithm>
#include <vector>

#include <boost/container/deque.hpp>
#include <boost/container/small_vector.hpp>

#include "common/address_space.h"
#include "common/address_space.inc"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/div_ceil.h"
#include "common/paged_scalar.h"
#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/device_memory_manager.h"
#include "core/memory.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/cache_types.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_coh_measure.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_perf_counters.h"

namespace Core {

namespace {

class MultiAddressContainer {
public:
    MultiAddressContainer() = default;
    ~MultiAddressContainer() = default;

    void GatherValues(u32 start_entry, Common::ScratchBuffer<u32>& buffer) {
        buffer.resize(8);
        const auto add_value = [&buffer](u32 value, size_t index) {
            if (buffer.size() < index + 1)
                buffer.resize(index + 8);
            buffer[index++] = value;
            return index;
        };

        size_t index = 0;
        u32 iter_entry = start_entry;
        Entry* current = &storage[iter_entry - 1];
        index = add_value(current->value, index);
        while (current->next_entry != 0) {
            iter_entry = current->next_entry;
            current = &storage[iter_entry - 1];
            index = add_value(current->value, index);
        }
        buffer.resize(index);
    }

    u32 Register(u32 value) {
        return RegisterImplementation(value);
    }

    void Register(u32 value, u32 start_entry) {
        auto entry_id = RegisterImplementation(value);
        u32 iter_entry = start_entry;
        Entry* current = &storage[iter_entry - 1];
        while (current->next_entry != 0) {
            iter_entry = current->next_entry;
            current = &storage[iter_entry - 1];
        }
        current->next_entry = entry_id;
    }

    std::pair<bool, u32> Unregister(u32 value, u32 start_entry) {
        u32 iter_entry = start_entry;
        Entry* previous{};
        Entry* current = &storage[iter_entry - 1];
        Entry* next{};
        bool more_than_one_remaining = false;
        u32 result_start{start_entry};
        size_t count = 0;
        while (current->value != value) {
            count++;
            previous = current;
            iter_entry = current->next_entry;
            current = &storage[iter_entry - 1];
        }
        // Find next
        u32 next_entry = current->next_entry;
        if (next_entry != 0) {
            next = &storage[next_entry - 1];
            more_than_one_remaining = next->next_entry != 0 || previous != nullptr;
        }
        if (previous) {
            previous->next_entry = next_entry;
        } else {
            result_start = next_entry;
        }
        free_entries.emplace_back(iter_entry);
        return std::make_pair(more_than_one_remaining || count > 1, result_start);
    }

    u32 ReleaseEntry(u32 start_entry) {
        Entry* current = &storage[start_entry - 1];
        free_entries.emplace_back(start_entry);
        return current->value;
    }

private:
    u32 RegisterImplementation(u32 value) {
        auto entry_id = GetNewEntry();
        auto& entry = storage[entry_id - 1];
        entry.next_entry = 0;
        entry.value = value;
        return entry_id;
    }
    u32 GetNewEntry() {
        if (!free_entries.empty()) {
            u32 result = free_entries.front();
            free_entries.pop_front();
            return result;
        }
        storage.emplace_back();
        u32 new_entry = static_cast<u32>(storage.size());
        return new_entry;
    }

    struct Entry {
        u32 next_entry{};
        u32 value{};
    };

    std::vector<Entry> storage;
    boost::container::deque<u32> free_entries;
};

struct EmptyAllocator {
    EmptyAllocator([[maybe_unused]] DAddr address) {}
};

} // namespace

template <typename DTraits>
struct DeviceMemoryManagerAllocator {
    static constexpr size_t device_virtual_bits = DTraits::device_virtual_bits;
    static constexpr DAddr first_address = 1ULL << Memory::YUZU_PAGEBITS;
    static constexpr DAddr max_device_area = 1ULL << device_virtual_bits;

    DeviceMemoryManagerAllocator() : main_allocator(first_address) {}

    Common::FlatAllocator<DAddr, 0, device_virtual_bits> main_allocator;
    MultiAddressContainer multi_dev_address;

    /// Returns true when vaddr -> vaddr+size is fully contained in the buffer
    template <bool pin_area>
    [[nodiscard]] bool IsInBounds(VAddr addr, u64 size) const noexcept {
        return addr >= 0 && addr + size <= max_device_area;
    }

    // The main allocator goes on from its last allocation, so a range freed and mapped again every
    // frame would climb through the address space, and caches keyed by device address would see
    // new memory each time (the buffer cache joined each frame's binding into the last frame's
    // buffer without bound). Freed blocks are kept for the next allocation of the same size
    // instead, up to this many bytes; the oldest past that go back to the allocator.
    static constexpr size_t max_recycled_bytes = 1ULL << 30;

    std::mutex recycle_mutex;
    std::vector<std::pair<DAddr, size_t>> recycled;
    size_t recycled_bytes = 0;

    DAddr Allocate(size_t size) {
        std::scoped_lock lock(recycle_mutex);
        const auto it = std::find_if(recycled.rbegin(), recycled.rend(),
                                     [size](const auto& block) { return block.second == size; });
        if (it != recycled.rend()) {
            const DAddr address = it->first;
            recycled.erase(std::next(it).base());
            recycled_bytes -= size;
            return address;
        }
        if (const DAddr address = main_allocator.Allocate(size); address != 0) {
            return address;
        }
        // Out of space: give the kept blocks back so the allocator can merge them.
        for (const auto& [address, block_size] : recycled) {
            main_allocator.Free(address, block_size);
        }
        recycled.clear();
        recycled_bytes = 0;
        return main_allocator.Allocate(size);
    }

    void AllocateFixed(DAddr b_address, size_t b_size) {
        main_allocator.AllocateFixed(b_address, b_size);
    }

    void Free(DAddr b_address, size_t b_size) {
        std::scoped_lock lock(recycle_mutex);
        recycled.emplace_back(b_address, b_size);
        recycled_bytes += b_size;
        while (recycled_bytes > max_recycled_bytes) {
            const auto [address, size] = recycled.front();
            recycled.erase(recycled.begin());
            recycled_bytes -= size;
            main_allocator.Free(address, size);
        }
    }
};

template <typename Traits>
DeviceMemoryManager<Traits>::DeviceMemoryManager(const DeviceMemory& device_memory_)
    : physical_base{uintptr_t(device_memory_.buffer.BackingBasePointer())}
    , physical_size{device_memory_.buffer.BackingSize()}
    , device_inter{nullptr}
    , compressed_device_addr(1ULL << ((Settings::values.memory_layout_mode.GetValue() == Settings::MemoryLayout::Memory_4Gb ? physical_min_bits : physical_max_bits) - Memory::YUZU_PAGEBITS))
    , tracked_entries(device_as_size >> Memory::YUZU_PAGEBITS)
{
    impl = std::make_unique<DeviceMemoryManagerAllocator<Traits>>();
    cached_pages = std::make_unique<CachedPages>();
    if (!Common::Nx2Direct::Test().rejected.empty()) {
        LOG_WARNING(HW_GPU, "nx2direct: EDEN_NX2_DIRECT_TEST: tokens not understood, ignored: {}",
                    Common::Nx2Direct::Test().rejected);
    }
    {
        // Lease domain changes (Hv::Vm::Attach, Detach) are seqlock writes of this manager's
        // mapping generation (Common::Nx2Direct::SetLeaseDomain). One manager at a time: the
        // System's Host1x, destroyed before the next one is made.
        std::scoped_lock lock{Common::Nx2Direct::g_lease_domain_mutex};
        ASSERT_MSG(Common::Nx2Direct::g_lease_domain_target == nullptr,
                   "nx2direct: a second device memory manager registered for lease domain "
                   "changes; the newest one takes them");
        Common::Nx2Direct::g_lease_domain_target = this;
        Common::Nx2Direct::g_lease_domain_writer = [](void* target, u64 domain) {
            auto* const self = static_cast<DeviceMemoryManager*>(target);
            std::scoped_lock lk(self->mapping_guard);
            self->mapping_generation.fetch_add(1, std::memory_order_acq_rel); // odd: changing
            Common::Nx2Direct::g_lease_domain.store(domain, std::memory_order_release);
            self->mapping_generation.fetch_add(1, std::memory_order_acq_rel); // even: done
        };
    }
    if (test_foreign_end != 0 || Common::Nx2Direct::Test().stale) {
        LOG_WARNING(HW_GPU,
                    "nx2direct: EDEN_NX2_DIRECT_TEST: device {:#x}..{:#x} taken as foreign, stale "
                    "{}",
                    test_foreign_begin, test_foreign_end, Common::Nx2Direct::Test().stale);
    }
    AllocPhysCached(); // (last: nothing after it can throw and leave it unfreed)
}

template <typename Traits>
DeviceMemoryManager<Traits>::~DeviceMemoryManager() {
    {
        std::scoped_lock lock{Common::Nx2Direct::g_lease_domain_mutex};
        if (Common::Nx2Direct::g_lease_domain_target == this) {
            Common::Nx2Direct::g_lease_domain_target = nullptr;
            Common::Nx2Direct::g_lease_domain_writer = nullptr;
        }
    }
    for (auto& slot : process_chunks) {
        delete[] slot.load(std::memory_order_relaxed);
    }
    FreePhysCached();
}

template <typename Traits>
void DeviceMemoryManager<Traits>::BindInterface(DeviceInterface* device_inter_) {
    device_inter = device_inter_;
}

template <typename Traits>
DAddr DeviceMemoryManager<Traits>::Allocate(size_t size) {
    return impl->Allocate(size);
}

template <typename Traits>
void DeviceMemoryManager<Traits>::AllocateFixed(DAddr start, size_t size) {
    return impl->AllocateFixed(start, size);
}

// Keep the sampled process and its page table alive through the device-side
// recheck. The clock must precede the first old-run walk, including holes.
template <typename Traits>
auto DeviceMemoryManager<Traits>::SamplePreserve(Core::System& system) -> PreserveOrigin {
    auto* process = system.ApplicationProcess();
    if (!process || !process->Open(system.Kernel())) return {};
    std::shared_ptr<Kernel::KProcess> owner{process, [&kernel = system.Kernel()](auto* p) {
        p->Close(kernel);
    }};
    return {std::move(owner), process->GetPageTable().GetBasePageTable().PreserveEpoch()};
}

template <typename Traits>
VideoCommon::Preserve::Admission DeviceMemoryManager<Traits>::AdmitPreserve(
    const std::shared_ptr<VideoCommon::Preserve::Batch>& batch, u64 generation,
    Core::System& system, const PreserveOrigin& origin) {
    using VideoCommon::Preserve::Admission;
    using Table = Kernel::KPageTableBase;
    auto* process = origin.process.get();
    if (!process || process != system.ApplicationProcess() || (generation & 1) ||
        MappingGeneration() != generation) return Admission::Drift;
    auto& table = process->GetPageTable().GetBasePageTable();
    std::vector<Table::PreservePages> pages;
    for (const auto& image : batch->images) {
        for (const auto& run : image.runs) {
            const auto [addr, size] = run.device;
            const u64 first = addr & ~u64{DEVICE_PAGEMASK};
            for (DAddr d = first; d < addr + size; d += DEVICE_PAGESIZE) {
                const auto [asid, va] = ExtractCPUBacking(d >> DEVICE_PAGEBITS);
                const auto* host = GetPointer<u8>(d);
                if (!host || !va || !IsProcess(asid, &process->GetMemory()) ||
                    host + (addr - first) != run.host + (d - first)) return Admission::Drift;
                const auto pa = system.DeviceMemory().GetPhysicalAddr(host);
                if (!pages.empty() && pages.back().guest + pages.back().pages * DEVICE_PAGESIZE == va &&
                    pages.back().physical + pages.back().pages * DEVICE_PAGESIZE == pa) {
                    ++pages.back().pages;
                } else {
                    pages.push_back({Common::ProcessAddress{va}, pa, 1});
                }
            }
        }
    }
    // Allocate the release closure before acquiring the first reference.
    auto& pool = system.Kernel().MemoryManager();
    batch->close = [&pool, pages] {
        for (const auto& page : pages) pool.Close(page.physical, page.pages);
    };
    switch (table.TryOpenPreserve(pages, origin.epoch)) {
    case Table::PreserveResult::Contention: return Admission::Contention;
    case Table::PreserveResult::Drift: return Admission::Drift;
    case Table::PreserveResult::Unsupported: return Admission::Refused;
    case Table::PreserveResult::Opened: break;
    }
    // No PT lock here. Recheck after the handoff, before arming any copy.
    Admission result = Admission::Drift;
    {
        std::scoped_lock lk{mapping_guard};
        if (!retiring_mappings && generation == MappingGeneration() &&
            process == system.ApplicationProcess()) {
            if (preserves.Admit(batch)) return Admission::Ready;
            result = Admission::Refused;
        }
    }
    std::exchange(batch->close, {})(); // unpublished references only
    return result;
}

template <typename Traits>
void DeviceMemoryManager<Traits>::PreserveDevice(DAddr address, size_t size, bool release) {
    using namespace VideoCommon::Preserve;
    // A sparse allocation can be entirely unbacked. There is then no
    // incarnation to hold and no reason to walk the texture caches.
    if (!release && !preserves.Conflicts({address, size}, true)) {
        const u64 last = (address + size + DEVICE_PAGEMASK) >> DEVICE_PAGEBITS;
        u64 page = address >> DEVICE_PAGEBITS;
        while (page < last && !LoadPhysical(page)) ++page;
        if (page == last) return;
    }
    const Range range{address, size};
    const auto kind = release ? Change::Kind::Release : Change::Kind::Device;
    device_inter->PreserveImages({kind, 0, {&range, 1}});
}

template <typename Traits>
void DeviceMemoryManager<Traits>::ObservePreserve(const VideoCommon::Preserve::Run& run, bool add) {
    const auto [addr, size] = run.device;
    const DAddr first = Common::AlignDown(addr, Memory::YUZU_PAGESIZE);
    const DAddr end = Common::AlignUp(addr + size, Memory::YUZU_PAGESIZE);
    Common::ScopedRangeLock lk(counter_guard, first, static_cast<size_t>(end - first));
    if (run.observed == add || (add && run.Revoked())) return;
    UpdatePagesCachedCountNoLock(addr, size, add ? 1 : -1);
    run.observed = add;
    if (add) {
        VideoCommon::Coh::Reprotect(addr, size);
        NoteTrackedAgain();
    }
}

template <typename Traits>
void DeviceMemoryManager<Traits>::Free(DAddr start, size_t size) {
    // Free may cover a wider aligned interval than its preceding Unmap.
    std::unique_lock lk{mapping_guard};
    if (preserves.Conflicts({start, size})) {
        ++retiring_mappings;
        lk.unlock();
        preserves.OffRecorder({start, size}, false, [this](const auto& run) { ObservePreserve(run, false); });
        lk.lock();
        --retiring_mappings;
    }
    impl->Free(start, size);
    mapping_generation.fetch_add(2, std::memory_order_release);
}

template <typename Traits>
void DeviceMemoryManager<Traits>::Map(DAddr address, VAddr virtual_address, size_t size, Asid asid,
                                      bool track) {
    Core::Memory::Memory* process_memory = Process(asid.id);
    ASSERT(process_memory != nullptr);
    size_t start_page_d = address >> Memory::YUZU_PAGEBITS;
    size_t num_pages = Common::AlignUp(size, Memory::YUZU_PAGESIZE) >> Memory::YUZU_PAGEBITS;
    std::unique_lock lk(mapping_guard);
    if (preserves.Conflicts({address, size}, true)) {
        ++retiring_mappings;
        lk.unlock();
        preserves.OffRecorder({address, size}, true, [this](const auto& run) { ObservePreserve(run, false); });
        lk.lock();
        --retiring_mappings;
    }
    // A replaced mapping's raw GPU evidence moves to its old backing pages (Coh::Ingress).
    if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
        VideoCommon::Coh::Ingress::Release(address, size);
    }
    mapping_generation.fetch_add(1, std::memory_order_acq_rel);

    tracked_entries.CommitRegion(start_page_d, start_page_d + num_pages);
    CutContinuityAt(start_page_d);
    // Direct bits of pages given an owner no lease protects go before the rewrite is published
    // (the final generation bump): a direct window must never reach them through an old bit.
    // The leased process's own remaps keep
    // theirs. EDEN_NX2_DIRECT_TEST=stale skips it (HostRange heals instead).
    const bool keep_test = Common::Nx2Direct::Test().stale;
    const bool retire_all = asid.id != CurrentLeaseAsid();
    size_t retire_first = 0;
    size_t retire_count = 0;
    const auto retire_run = [&] {
        if (retire_count != 0) {
            DeviceMethods::RetireDirect(retire_first << Memory::YUZU_PAGEBITS,
                                        retire_count << Memory::YUZU_PAGEBITS);
            retire_count = 0;
        }
    };
    for (size_t i = 0; i < num_pages; i++) {
        const VAddr new_vaddress = virtual_address + i * Memory::YUZU_PAGESIZE;
        auto* ptr = process_memory->GetPointerSilent(Common::ProcessAddress(new_vaddress));
        // One page per run unless tracked below: a run left from an earlier mapping of these
        // device pages would make WalkBlock copy the host memory that followed that mapping.
        StoreContinuity(start_page_d + i, 0);
        if (!keep_test && (retire_all || ptr == nullptr ||
                           TestForeign((start_page_d + i) << Memory::YUZU_PAGEBITS,
                                       Memory::YUZU_PAGESIZE))) [[unlikely]] {
            if (retire_count == 0) {
                retire_first = start_page_d + i;
            }
            ++retire_count;
        } else {
            retire_run();
        }
        // Atomic release stores of what MarkLeased reads without the lock (a seqlock read).
        if (ptr == nullptr) [[unlikely]] {
            std::atomic_ref<u32>(tracked_entries.GetUnchecked(start_page_d + i).compressed_physical_ptr)
                .store(0, std::memory_order_release);
            continue;
        }
        auto phys_addr = static_cast<u32>(GetRawPhysicalAddr(ptr) >> Memory::YUZU_PAGEBITS) + 1U;
        std::atomic_ref<u32>(tracked_entries.GetUnchecked(start_page_d + i).compressed_physical_ptr)
            .store(phys_addr, std::memory_order_release);
        InsertCPUBacking(start_page_d + i, new_vaddress, asid);
        const u32 base_dev = compressed_device_addr[phys_addr - 1U];
        const u32 new_dev = static_cast<u32>(start_page_d + i);
        if (base_dev == 0) [[likely]] {
            StoreDeviceOf(phys_addr - 1U, new_dev);
            continue;
        }
        u32 start_id = base_dev & MULTI_MASK;
        if ((base_dev >> MULTI_FLAG_BITS) == 0) {
            start_id = impl->multi_dev_address.Register(base_dev);
            StoreDeviceOf(phys_addr - 1U, MULTI_FLAG | start_id);
        }
        impl->multi_dev_address.Register(new_dev, start_id);
    }
    retire_run();
    translation_generation.fetch_add(1, std::memory_order_release);
    if (track) {
        TrackContinuityImpl(address, virtual_address, size, asid);
    }
    // Even again: the rewrite is done (odd from the bump at the start, see MappingGeneration).
    mapping_generation.fetch_add(1, std::memory_order_acq_rel);
    lk.unlock(); // the lease-loss report never runs under mapping_guard (g_lease_lost)
    if (auto* const hook = Common::Nx2Direct::g_lease_lost) {
        hook(address, size, Common::Nx2Direct::LeaseLoss::Device);
    }
    if (const auto note = Common::Nx2Direct::g_device_map_note.load(std::memory_order_acquire))
        [[unlikely]] {
        note(address, size, true); // legacycost census (EDEN_NX2_LC_MAPS)
    }
}

template <typename Traits>
void DeviceMemoryManager<Traits>::Unmap(DAddr address, size_t size) {
    if (const auto note = Common::Nx2Direct::g_device_map_note.load(std::memory_order_acquire))
        [[unlikely]] {
        note(address, size, false); // legacycost census (EDEN_NX2_LC_MAPS)
    }
    size_t start_page_d = address >> Memory::YUZU_PAGEBITS;
    size_t num_pages = Common::AlignUp(size, Memory::YUZU_PAGESIZE) >> Memory::YUZU_PAGEBITS;
    // EDEN_NX2_COH: an unmap retires the range, it writes nothing. Said to the invalidation,
    // wherever it runs, and after it here: the write epochs the invalidation opened on the
    // pages (the caches give them up) go with the range.
    {
        std::scoped_lock lock{mapping_guard};
        ++retiring_mappings;
    }
    preserves.OffRecorder({address, size}, false, [this](const auto& run) { ObservePreserve(run, false); });
    VideoCommon::Coh::BeginRetire(address, size);
    device_inter->InvalidateRegion(address, size,
                                   VideoCommon::CacheType::All | VideoCommon::CacheType::Retire);
    VideoCommon::Coh::Retire(address, size);
    std::unique_lock lk(mapping_guard);
    --retiring_mappings; // the lock itself covers the rest of the rewrite
    // Raw GPU evidence of the leaving mapping moves to its backing pages (Coh::Ingress).
    if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
        VideoCommon::Coh::Ingress::Release(address, size);
    }
    mapping_generation.fetch_add(1, std::memory_order_acq_rel); // odd: rewriting

    tracked_entries.CommitRegion(start_page_d, start_page_d + num_pages); // should already be committed, but just in case
    CutContinuityAt(start_page_d);
    for (size_t i = 0; i < num_pages; i++) {
        auto& entry = tracked_entries.GetUnchecked(start_page_d + i);
        auto phys_addr = entry.compressed_physical_ptr;
        std::atomic_ref<u32>(entry.compressed_physical_ptr).store(0, std::memory_order_release);
        std::atomic_ref<VAddr>(entry.cpu_backing_address).store(0, std::memory_order_release);
        std::atomic_ref<u32>(entry.continuity_tracker).store(0, std::memory_order_relaxed);
        if (phys_addr != 0) [[likely]] {
            const u32 base_dev = compressed_device_addr.GetAndFault(phys_addr - 1U);
            if ((base_dev >> MULTI_FLAG_BITS) == 0) [[likely]] {
                StoreDeviceOf(phys_addr - 1U, 0);
                continue;
            }
            const auto [more_entries, new_start] = impl->multi_dev_address.Unregister(
                static_cast<u32>(start_page_d + i), base_dev & MULTI_MASK);
            if (!more_entries) {
                StoreDeviceOf(phys_addr - 1U, impl->multi_dev_address.ReleaseEntry(new_start));
                continue;
            }
            StoreDeviceOf(phys_addr - 1U, new_start | MULTI_FLAG);
        }
    }
    translation_generation.fetch_add(1, std::memory_order_release);
    mapping_generation.fetch_add(1, std::memory_order_acq_rel); // even: done
    lk.unlock(); // the lease-loss report never runs under mapping_guard (g_lease_lost)
    VideoCommon::CohHold::EndRetire(address, size);
    if (auto* const hook = Common::Nx2Direct::g_lease_lost) {
        hook(address, size, Common::Nx2Direct::LeaseLoss::Device);
    }

}

template <typename Traits>
void DeviceMemoryManager<Traits>::CutContinuityAt(size_t page) {
    // Runs counted from the pages before `page` end there: the pages from `page` on are being
    // mapped again or unmapped. A run is counted down page by page (TrackContinuityImpl), so the
    // first page whose run already ends before `page` ends the walk.
    for (size_t index = page; index-- > 0;) {
        const size_t last_count = page - 1 - index;
        if (LoadContinuity(index) <= last_count) {
            break;
        }
        StoreContinuity(index, static_cast<u32>(last_count));
    }
}

template <typename Traits>
void DeviceMemoryManager<Traits>::TrackContinuityImpl(DAddr address, VAddr virtual_address,
                                                      size_t size, Asid asid) {
    Core::Memory::Memory* process_memory = Process(asid.id);
    ASSERT(process_memory != nullptr);
    size_t start_page_d = address >> Memory::YUZU_PAGEBITS;
    size_t num_pages = Common::AlignUp(size, Memory::YUZU_PAGESIZE) >> Memory::YUZU_PAGEBITS;
    uintptr_t last_ptr = 0;
    size_t page_count = 1;

    tracked_entries.CommitRegion(start_page_d, start_page_d + num_pages);
    for (size_t i = num_pages; i > 0; i--) {
        size_t index = i - 1;
        const VAddr new_vaddress = virtual_address + index * Memory::YUZU_PAGESIZE;
        const uintptr_t new_ptr = reinterpret_cast<uintptr_t>(
            process_memory->GetPointerSilent(Common::ProcessAddress(new_vaddress)));
        if (new_ptr + page_size == last_ptr) {
            page_count++;
        } else {
            page_count = 1;
        }
        last_ptr = new_ptr;
        StoreContinuity(start_page_d + index, static_cast<u32>(page_count) - 1);
    }
}
template <typename Traits>
u8* DeviceMemoryManager<Traits>::HostSpan(const DAddr src_addr, const std::size_t size,
                                          bool& unleasable) {
    unleasable = false;
    if (size == 0) {
        return nullptr;
    }
    const size_t first = src_addr >> page_bits;
    const size_t last = (src_addr + size - 1) >> page_bits;
    const u32 base = LoadPhysical(first);
    // Direct windows reach only pages a lease can protect: the CPU backing of every mapped page
    // must be the leased process's. A page
    // another process owns (a foreign nvmap handle, an applet after the application) stays
    // legacy. Checked over the whole range, also when it is not contiguous: an unleasable range
    // is reported as such (HostRange heals its direct bits).
    const u64 asid = CurrentLeaseAsid();
    bool contiguous = base != 0;
    for (size_t page = first; page <= last; ++page) {
        const u32 physical = LoadPhysical(page);
        if (physical == 0) {
            contiguous = false;
            continue;
        }
        if (!OwnerLeasable(page, asid)) {
            unleasable = true;
            return nullptr;
        }
        contiguous &= physical == base + (page - first);
    }
    return contiguous ? GetPointer<u8>(src_addr) : nullptr;
}

template <typename Traits>
size_t DeviceMemoryManager<Traits>::HostContiguousPrefix(const DAddr src_addr,
                                                          const std::size_t size) {
    if (size == 0) {
        return 0;
    }
    const size_t first = src_addr >> page_bits;
    const size_t last = (src_addr + size - 1) >> page_bits;
    const u32 base = LoadPhysical(first);
    if (base == 0) {
        return 0;
    }
    size_t page = first + 1;
    while (page <= last && LoadPhysical(page) == base + (page - first)) {
        ++page;
    }
    return std::min<size_t>(size, (page << page_bits) - src_addr);
}

template <typename Traits>
u8* DeviceMemoryManager<Traits>::GetSpan(const DAddr src_addr, const std::size_t size) {
    Common::Nx2Direct::BeforeGuestRead(src_addr, size);
    size_t page_index = src_addr >> page_bits;
    size_t subbits = src_addr & page_mask;
    if ((static_cast<size_t>(LoadContinuity(page_index) + 1) << page_bits) >= size + subbits) {
        return GetPointer<u8>(src_addr);
    }
    return nullptr;
}

template <typename Traits>
const u8* DeviceMemoryManager<Traits>::GetSpan(const DAddr src_addr, const std::size_t size) const {
    Common::Nx2Direct::BeforeGuestRead(src_addr, size);
    size_t page_index = src_addr >> page_bits;
    size_t subbits = src_addr & page_mask;
    if ((static_cast<size_t>(LoadContinuity(page_index) + 1) << page_bits) >= size + subbits) {
        return GetPointer<u8>(src_addr);
    }
    return nullptr;
}

template <typename Traits>
void DeviceMemoryManager<Traits>::InnerGatherDeviceAddresses(Common::ScratchBuffer<u32>& buffer,
                                                             PAddr address) {
    size_t phys_addr = address >> page_bits;
    std::scoped_lock lk(mapping_guard);
    u32 backing = compressed_device_addr[phys_addr];
    if ((backing >> MULTI_FLAG_BITS) != 0) {
        impl->multi_dev_address.GatherValues(backing & MULTI_MASK, buffer);
        return;
    }
    buffer.resize(1);
    buffer[0] = backing;
}

template <typename Traits>
template <typename T>
T* DeviceMemoryManager<Traits>::GetPointer(DAddr address) {
    const size_t index = address >> Memory::YUZU_PAGEBITS;
    const size_t offset = address & Memory::YUZU_PAGEMASK;
    auto phys_addr = LoadPhysical(index);
    if (phys_addr == 0) [[unlikely]]
        return nullptr;
    return GetPointerFromRaw<T>((PAddr(phys_addr - 1) << Memory::YUZU_PAGEBITS) + offset);
}

template <typename Traits>
template <typename T>
const T* DeviceMemoryManager<Traits>::GetPointer(DAddr address) const {
    const size_t index = address >> Memory::YUZU_PAGEBITS;
    const size_t offset = address & Memory::YUZU_PAGEMASK;
    auto phys_addr = LoadPhysical(index);
    if (phys_addr == 0)
        return nullptr;
    return GetPointerFromRaw<T>((PAddr(phys_addr - 1) << Memory::YUZU_PAGEBITS) + offset);
}

template <typename Traits>
template <typename T>
void DeviceMemoryManager<Traits>::Write(DAddr address, T value) {
    if (!Common::Nx2Direct::BeforeGuestWrite(address, sizeof(T))) [[unlikely]] {
        return;
    }
    Memory::BackingWriteScope backing_write;
    if ((address & Memory::YUZU_PAGEMASK) + sizeof(T) > Memory::YUZU_PAGESIZE) [[unlikely]] {
        // A pointer is only good inside its 4 KiB page, and the next page may be elsewhere or
        // unmapped: each part is written on its own, an unmapped one dropped.
        Common::WritePagedScalar(address, value, [this](DAddr part) {
            return part < device_as_size ? GetPointer<u8>(part) : nullptr;
        });
        return;
    }
    T* ptr = GetPointer<T>(address);
    if (!ptr) [[unlikely]] {
        return;
    }
    std::memcpy(ptr, &value, sizeof(T));
}

template <typename Traits>
template <typename T>
T DeviceMemoryManager<Traits>::Read(DAddr address) const {
    Common::Nx2Direct::BeforeGuestRead(address, sizeof(T));
    T result{};
    if ((address & Memory::YUZU_PAGEMASK) + sizeof(T) > Memory::YUZU_PAGESIZE) [[unlikely]] {
        // As in Write: each part from its own page, an unmapped one reads zero.
        return Common::ReadPagedScalar<T>(address, [this](DAddr part) {
            return part < device_as_size ? GetPointer<u8>(part) : nullptr;
        });
    }
    const T* ptr = GetPointer<T>(address);
    if (!ptr) [[unlikely]] {
        return result;
    }
    std::memcpy(&result, ptr, sizeof(T));
    return result;
}

template <typename Traits>
void DeviceMemoryManager<Traits>::WalkBlock(DAddr addr, std::size_t size, auto on_unmapped, auto on_memory, auto increment) {
    std::size_t remaining_size = size;
    std::size_t page_index = addr >> Memory::YUZU_PAGEBITS;
    std::size_t page_offset = addr & Memory::YUZU_PAGEMASK;
    while (remaining_size) {
        const auto phys_addr = LoadPhysical(page_index);
        // An unmapped page says nothing about the pages after it: its run cannot be trusted, so
        // only this page is handed to on_unmapped before the walk moves on.
        const size_t next_pages =
            phys_addr == 0 ? 1 : std::size_t(LoadContinuity(page_index) + 1);
        const std::size_t copy_amount = (std::min)((next_pages << Memory::YUZU_PAGEBITS) - page_offset, remaining_size);
        const auto current_vaddr = u64((page_index << Memory::YUZU_PAGEBITS) + page_offset);
        SCOPE_EXIT{
            page_index += next_pages;
            page_offset = 0;
            increment(copy_amount);
            remaining_size -= copy_amount;
        };

        if (phys_addr == 0) {
            on_unmapped(copy_amount, current_vaddr);
            continue;
        }
        auto* mem_ptr = GetPointerFromRaw<u8>((PAddr(phys_addr - 1) << Memory::YUZU_PAGEBITS) + page_offset);
        on_memory(copy_amount, mem_ptr);
    }
}

namespace {
/// Nx2Diag: one unmapped page of a device read or write. The call counts once (`counted`), its
/// unmapped bytes count per 1 MiB region, and a region's first address is logged once.
inline void NoteUnmappedDevice(bool write, bool& counted, DAddr current, DAddr start, size_t size,
                               size_t bytes) {
    namespace Diag = VideoCommon::Nx2Diag;
    if (!std::exchange(counted, true)) {
        Diag::Add(write ? Diag::Counter::UnmappedDevWrite : Diag::Counter::UnmappedDevRead, 1);
    }
    Diag::NoteKeyAmount(
        write ? Diag::Counter::UnmappedDevWriteBytes : Diag::Counter::UnmappedDevReadBytes,
        current >> 20, bytes, [&] { return fmt::format("{:#x}", current & ~DAddr{0xfffff}); },
        [&] {
            return fmt::format("first {:#x} (access {:#x}, size {:#x})", current, start, size);
        });
}
} // namespace

template <typename Traits>
void DeviceMemoryManager<Traits>::ReadBlock(DAddr address, void* dest_pointer, size_t size) {
    Common::Nx2Direct::BeforeGuestRead(address, size);
    device_inter->FlushRegion(address, size);
    const std::size_t page_offset = address & Memory::YUZU_PAGEMASK;
    if (size <= Memory::YUZU_PAGESIZE - page_offset) {
        const DAddr guest_page = address & ~static_cast<DAddr>(Memory::YUZU_PAGEMASK);
        TranslationCache& cache = Translations();
        for (const TranslationEntry& entry : cache.slots) {
            if (entry.guest_page == guest_page && entry.host_ptr != nullptr) {
                std::memcpy(dest_pointer, entry.host_ptr + page_offset, size);
                return;
            }
        }

        const std::size_t page_index = address >> Memory::YUZU_PAGEBITS;
        const auto phys_addr = LoadPhysical(page_index);
        if (phys_addr != 0) {
            auto* const mem_ptr = GetPointerFromRaw<u8>((PAddr(phys_addr - 1) << Memory::YUZU_PAGEBITS));
            cache.slots[cache.cursor] = TranslationEntry{.guest_page = guest_page, .host_ptr = mem_ptr};
            cache.cursor = (cache.cursor + 1) & 3U;
            std::memcpy(dest_pointer, mem_ptr + page_offset, size);
            return;
        }
    }
    bool counted{};
    WalkBlock(
        address, size,
        [&](size_t copy_amount, DAddr current_vaddr) {
            NoteUnmappedDevice(false, counted, current_vaddr, address, size, copy_amount);
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(
                    HW_Memory,
                    "Unmapped Device ReadBlock @ {:#016x} (start address = {:#016x}, size = {})",
                    current_vaddr, address, size);
            }
            std::memset(dest_pointer, 0, copy_amount);
        },
        [&](size_t copy_amount, const u8* const src_ptr) {
            std::memcpy(dest_pointer, src_ptr, copy_amount);
        },
        [&](const std::size_t copy_amount) {
            dest_pointer = static_cast<u8*>(dest_pointer) + copy_amount;
        });
}

template <typename Traits>
void DeviceMemoryManager<Traits>::WriteBlock(DAddr address, const void* src_pointer, size_t size) {
    if (!Common::Nx2Direct::BeforeGuestWrite(address, size)) [[unlikely]] {
        return;
    }
    Memory::BackingWriteScope backing_write;
    bool counted{};
    WalkBlock(
        address, size,
        [&](size_t copy_amount, DAddr current_vaddr) {
            NoteUnmappedDevice(true, counted, current_vaddr, address, size, copy_amount);
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(
                    HW_Memory,
                    "Unmapped Device WriteBlock @ {:#016x} (start address = {:#016x}, size = {})",
                    current_vaddr, address, size);
            }
        },
        [&](size_t copy_amount, u8* const dst_ptr) {
            std::memcpy(dst_ptr, src_pointer, copy_amount);
        },
        [&](const std::size_t copy_amount) {
            src_pointer = static_cast<const u8*>(src_pointer) + copy_amount;
        });
    device_inter->InvalidateRegion(address, size);
}

template <typename Traits>
void DeviceMemoryManager<Traits>::ReadBlockUnsafe(DAddr address, void* dest_pointer, size_t size) {
    Common::Nx2Direct::BeforeGuestRead(address, size);
    const std::size_t page_offset = address & Memory::YUZU_PAGEMASK;
    if (size <= Memory::YUZU_PAGESIZE - page_offset) {
        const DAddr guest_page = address & ~static_cast<DAddr>(Memory::YUZU_PAGEMASK);
        TranslationCache& cache = Translations();
        for (const TranslationEntry& entry : cache.slots) {
            if (entry.guest_page == guest_page && entry.host_ptr != nullptr) {
                std::memcpy(dest_pointer, entry.host_ptr + page_offset, size);
                return;
            }
        }

        const std::size_t page_index = address >> Memory::YUZU_PAGEBITS;
        const auto phys_addr = LoadPhysical(page_index);
        if (phys_addr != 0) {
            auto* const mem_ptr = GetPointerFromRaw<u8>((PAddr(phys_addr - 1) << Memory::YUZU_PAGEBITS));
            cache.slots[cache.cursor] = TranslationEntry{.guest_page = guest_page, .host_ptr = mem_ptr};
            cache.cursor = (cache.cursor + 1) & 3U;
            std::memcpy(dest_pointer, mem_ptr + page_offset, size);
            return;
        }
    }
    bool counted{};
    WalkBlock(
        address, size,
        [&](size_t copy_amount, DAddr current_vaddr) {
            NoteUnmappedDevice(false, counted, current_vaddr, address, size, copy_amount);
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(
                    HW_Memory,
                    "Unmapped Device ReadBlock @ {:#016x} (start address = {:#016x}, size = {})",
                    current_vaddr, address, size);
            }
            std::memset(dest_pointer, 0, copy_amount);
        },
        [&](size_t copy_amount, const u8* const src_ptr) {
            std::memcpy(dest_pointer, src_ptr, copy_amount);
        },
        [&](const std::size_t copy_amount) {
            dest_pointer = static_cast<u8*>(dest_pointer) + copy_amount;
        });
}

template <typename Traits>
bool DeviceMemoryManager<Traits>::WriteBlockUnsafe(DAddr address, const void* src_pointer,
                                                   size_t size) {
    if (!Common::Nx2Direct::BeforeGuestWrite(address, size)) [[unlikely]] {
        return false;
    }
    Memory::BackingWriteScope backing_write;
    bool counted{};
    WalkBlock(
        address, size,
        [&](size_t copy_amount, DAddr current_vaddr) {
            NoteUnmappedDevice(true, counted, current_vaddr, address, size, copy_amount);
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(
                    HW_Memory,
                    "Unmapped Device WriteBlock @ {:#016x} (start address = {:#016x}, size = {})",
                    current_vaddr, address, size);
            }
        },
        [&](size_t copy_amount, u8* const dst_ptr) {
            std::memcpy(dst_ptr, src_pointer, copy_amount);
        },
        [&](const std::size_t copy_amount) {
            src_pointer = static_cast<const u8*>(src_pointer) + copy_amount;
        });
    return true;
}

template <typename Traits>
Asid DeviceMemoryManager<Traits>::RegisterProcess(Memory::Memory* memory_device_inter) {
    // Attachment and incarnation read together (under the VM lock): 0 unless the hypervisor runs
    // this process's page table now.
    u64 incarnation = DeviceMethods::LeaseDomain(memory_device_inter);
    // The leased process always takes a never-used ASID: a pooled one may still own device pages
    // (nvmap handles that outlived their session), which would pass its lease check. A
    // TrackedEntry holds no more than MAX_ASIDS (asid_start_bit): none past it is handed out.
    if ((incarnation != 0 || id_pool.empty()) && process_count >= MAX_ASIDS) [[unlikely]] {
        if (id_pool.empty()) {
            LOG_CRITICAL(HW_GPU, "nx2direct: all {} device ASIDs given out, none free",
                         MAX_ASIDS);
            std::abort();
        }
        LOG_CRITICAL(HW_GPU, "nx2direct: no never-used device ASID left (of {}): the "
                             "hypervisor's process takes a freed one, without leases (legacy "
                             "storage buffers)",
                     MAX_ASIDS);
        incarnation = 0;
    }
    size_t new_id{};
    if (incarnation == 0 && !id_pool.empty()) {
        new_id = id_pool.front();
        id_pool.pop_front();
    } else {
        new_id = process_count++;
    }
    SetProcess(new_id, memory_device_inter);
    if (incarnation != 0) {
        // The hypervisor runs its page table: its device pages are the ones leases protect, for
        // as long as this attachment (lease domain) lasts.
        std::scoped_lock lk(mapping_guard);
        lease_asid.store(new_id, std::memory_order_relaxed);
        lease_process.store(memory_device_inter, std::memory_order_relaxed);
        lease_incarnation.store(incarnation, std::memory_order_release);
        mapping_generation.fetch_add(2, std::memory_order_acq_rel);
        LOG_INFO(HW_GPU, "nx2direct: device ASID {} is the leased process (lease domain {})",
                 new_id, incarnation);
    }
    return Asid{new_id};
}

template <typename Traits>
void DeviceMemoryManager<Traits>::SetProcess(size_t asid, Memory::Memory* memory) {
    std::atomic<std::atomic<Memory::Memory*>*>& slot = process_chunks[asid >> PROCESS_CHUNK_BITS];
    std::atomic<Memory::Memory*>* chunk = slot.load(std::memory_order_relaxed);
    if (chunk == nullptr) {
        chunk = new std::atomic<Memory::Memory*>[PROCESS_CHUNK]{};
        slot.store(chunk, std::memory_order_release);
    }
    chunk[asid & (PROCESS_CHUNK - 1)].store(memory, std::memory_order_release);
}

template <typename Traits>
void DeviceMemoryManager<Traits>::UnregisterProcess(Asid asid) {
    SetProcess(asid.id, nullptr);
    if (lease_asid.load(std::memory_order_relaxed) == asid.id) {
        // Device pages left with this ASID must never match a later process given the same id:
        // the id is not recycled.
        std::scoped_lock lk(mapping_guard);
        lease_incarnation.store(0, std::memory_order_release);
        lease_asid.store(NO_LEASE_ASID, std::memory_order_relaxed);
        lease_process.store(nullptr, std::memory_order_relaxed);
        mapping_generation.fetch_add(2, std::memory_order_acq_rel);
        return;
    }
    id_pool.push_front(asid.id);
}

template <typename Traits>
bool DeviceMemoryManager<Traits>::GuestCachedLocked(PAddr offset, VAddr guest, Memory::Memory* owner,
                                                     size_t skip_page) {
    const u32 first = LoadDeviceOf(offset >> page_bits);
    if (!first || first == skip_page) return false;
    const auto backing = [&](u32 page) {
        const auto [asid, va] = ExtractCPUBacking(page);
        return std::pair{Process(asid.id), va};
    };
    const auto cached = [&](u32 page) {
        return cached_pages->at(page >> subentries_shift).Count(page).load(std::memory_order_relaxed) != 0;
    };
    if (!(first & MULTI_FLAG))
        return VideoCommon::CohHold::CachedAlias(std::array{first}, skip_page, owner, guest, backing, cached);
    thread_local Common::ScratchBuffer<u32> aliases;
    InnerGatherDeviceAddresses(aliases, offset);
    return VideoCommon::CohHold::CachedAlias(aliases, skip_page, owner, guest, backing, cached);
}

template <typename Traits>
void DeviceMemoryManager<Traits>::UpdatePagesCachedCountNoLock(DAddr addr, size_t size, s32 delta) {
    // The device range guard alone cannot order conflicting permission changes through
    // two aliases. Serialize their final guest-page transitions while holds are enabled.
    std::unique_lock alias_lock{alias_guard, std::defer_lock};
    if (VideoCommon::CohHold::GetMode() != VideoCommon::CohHold::Mode::Off) {
        COH_SCOPE(AliasLock);
        alias_lock.lock();
    }
    u64 uncache_begin = 0;
    u64 cache_begin = 0;
    u64 uncache_bytes = 0;
    u64 cache_bytes = 0;
    const auto MarkRegionCaching = &DeviceMemoryManager<Traits>::DeviceMethods::MarkRegionCaching;

    std::atomic_thread_fence(std::memory_order_acquire);
    const size_t page_end = Common::DivCeil(addr + size, Memory::YUZU_PAGESIZE);
    size_t page = addr >> Memory::YUZU_PAGEBITS;
    auto [asid, base_vaddress] = ExtractCPUBacking(page);
    auto* memory_device_inter = Process(asid.id);
    size_t old_vpage = (base_vaddress >> Memory::YUZU_PAGEBITS) - 1;
#ifndef NX2_COH_LEGACY_HOLD_WORDS
    // Only already-positive counts: under alias_guard nobody can observe a
    // new zero edge or a permission callback between these joins. Membership
    // can still change; take a fresh snapshot at the end of the actual run.
    size_t joined = 0;
    const auto flush_joins = [&] {
        const size_t end = old_vpage + 1;
        const size_t first = end - joined;
        joined = 0;
        if (VideoCommon::CohHold::NoHeldGuests(first, end - first)) return;
        for (size_t p = first; p < end; ++p) {
            if (VideoCommon::CohHold::HeldGuest(p << Memory::YUZU_PAGEBITS)) {
                if (!cache_bytes) cache_begin = p;
                cache_bytes += Memory::YUZU_PAGESIZE;
            } else if (cache_bytes) {
                MarkRegionCaching(memory_device_inter, cache_begin << Memory::YUZU_PAGEBITS,
                                  cache_bytes, true);
                cache_bytes = 0;
            }
        }
    };
#endif
    const auto release_pending = [&] {
#ifndef NX2_COH_LEGACY_HOLD_WORDS
        if (joined) flush_joins();
#endif
        if (uncache_bytes > 0) {
            if (memory_device_inter != nullptr) {
                MarkRegionCaching(memory_device_inter, uncache_begin << Memory::YUZU_PAGEBITS,
                                  uncache_bytes, false);
            }
            uncache_bytes = 0;
        }
        if (cache_bytes > 0) {
            if (memory_device_inter != nullptr) {
                MarkRegionCaching(memory_device_inter, cache_begin << Memory::YUZU_PAGEBITS,
                                  cache_bytes, true);
            }
            cache_bytes = 0;
        }
    };
    for (; page != page_end; ++page) {
        CounterAtomicType& count = cached_pages->at(page >> subentries_shift).Count(page);
        auto [asid_2, vpage] = ExtractCPUBacking(page);
        vpage >>= Memory::YUZU_PAGEBITS;

        if (vpage == 0) [[unlikely]] {
            release_pending();
            continue;
        }

        if (asid.id != asid_2.id) [[unlikely]] {
            release_pending();
            asid = asid_2;
            memory_device_inter = Process(asid_2.id);
        }

        if (vpage != old_vpage + 1) [[unlikely]] {
            release_pending();
        }

        // Zero returns a borrowed protection: the last ordinary untrack may have
        // been suppressed while held. Never debit a count that the hold did not take.
        if (delta != 0) count.fetch_add(static_cast<CounterType>(delta), std::memory_order_release);

        // Assume delta is either -1 or 1
        const auto after = count.load(std::memory_order_relaxed);
        const u64 guest = vpage << Memory::YUZU_PAGEBITS;
        COH_COUNT(AliasPages);
#ifndef NX2_COH_LEGACY_HOLD_WORDS
        if (delta == 1 && alias_lock.owns_lock()) {
            if (after > 1 && !cache_bytes && memory_device_inter) {
                ++joined;
                old_vpage = vpage;
                continue;
            }
            if (joined) flush_joins();
        }
#endif
        old_vpage = vpage;
        const bool held = alias_lock.owns_lock() && (after == 0 || (delta > 0 && after > 1)) &&
                          VideoCommon::CohHold::HeldGuest(guest);
        // A final borrowed recheck, a paid release or an ordinary last debit can
        // all leave a different device alias owning this very same guest PTE.
        bool other_cached = false;
        if (after == 0 && !held && alias_lock.owns_lock()) {
            COH_SCOPE(AliasCheck);
            COH_COUNT(AliasEdges);
            const u32 phys = LoadPhysical(page);
            other_cached = phys && GuestCachedLocked(PAddr(phys - 1U) << page_bits, guest,
                                                        memory_device_inter, page);
        }
        COH_COUNT(AliasOther, other_cached);
        COH_COUNT(AliasHeld, held);
        if (after == 0 && (held || other_cached)) {
            release_pending(); // do not extend either adjacent run through a held alias
            if (delta != 0) NoteCachedTransition(page, false);
            continue;
        }
        if (after == 0) {
            // EDEN_NX2_COH: the one place a page becomes writable to the guest. Its write
            // epoch opens before it loses its protection.
            VideoCommon::Coh::EdgeOpen(page);
            if (delta != 0) NoteCachedTransition(page, false);
            if (uncache_bytes == 0) {
                uncache_begin = vpage;
            }
            uncache_bytes += Memory::YUZU_PAGESIZE;
        } else if (uncache_bytes > 0) {
            MarkRegionCaching(memory_device_inter, uncache_begin << Memory::YUZU_PAGEBITS,
                              uncache_bytes, false);
            uncache_bytes = 0;
        }
        // An ordinary reference joining the hold rearms a read released by a completed
        // ordered flush. A hold joining an alias reasserts the guest write protection.
        if ((after == 1 || held) && delta > 0) {
            if (after == 1) {
                NoteCachedTransition(page, true);
            }
            if (cache_bytes == 0) {
                cache_begin = vpage;
            }
            cache_bytes += Memory::YUZU_PAGESIZE;
        } else if (cache_bytes > 0) {
            MarkRegionCaching(memory_device_inter, cache_begin << Memory::YUZU_PAGEBITS,
                              cache_bytes, true);
            cache_bytes = 0;
        }
    }
    release_pending();
}

template <typename Traits>
void DeviceMemoryManager<Traits>::AllocPhysCached() noexcept {
    const size_t pages = physical_size >> Memory::YUZU_PAGEBITS;
    phys_cached = static_cast<u8*>(std::calloc(pages, 1));
    phys_cached_pages = phys_cached != nullptr ? pages : 0; // (0: no alias diagnostic)
}

template <typename Traits>
void DeviceMemoryManager<Traits>::FreePhysCached() noexcept {
    std::free(phys_cached);
    phys_cached = nullptr;
    phys_cached_pages = 0;
}

template <typename Traits>
void DeviceMemoryManager<Traits>::NoteCachedTransition(size_t page, bool cached) noexcept {
    const u32 phys = LoadPhysical(page);
    if (phys == 0 || phys - 1U >= phys_cached_pages) {
        return;
    }
    std::atomic_ref<u8> count{phys_cached[phys - 1U]};
    u8 old = count.load(std::memory_order_relaxed);
    if (cached) {
        while (old != 0xff &&
               !count.compare_exchange_weak(old, static_cast<u8>(old + 1),
                                            std::memory_order_relaxed)) {
        }
        return;
    }
    while (old != 0 && old != 0xff &&
           !count.compare_exchange_weak(old, static_cast<u8>(old - 1),
                                        std::memory_order_relaxed)) {
    }
    if (old > 1) {
        // Another device page backed by this physical page still counts it cached
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CacheAliasUncache);
    }
}

template <typename Traits>
void DeviceMemoryManager<Traits>::UpdatePagesCachedCount(DAddr addr, size_t size, s32 delta) {
    // Whole device pages: the counters are per page (two sub-page ranges of one page must not
    // update its count concurrently)
    const DAddr lock_begin = Common::AlignDown(addr, Memory::YUZU_PAGESIZE);
    const DAddr lock_end = Common::AlignUp(addr + size, Memory::YUZU_PAGESIZE);
    Common::ScopedRangeLock lk(counter_guard, lock_begin, static_cast<size_t>(lock_end - lock_begin));
    UpdatePagesCachedCountNoLock(addr, size, delta);
    if (delta > 0) {
        // EDEN_NX2_COH: protected again, so what was stored meanwhile is published (once the
        // revocation is in effect: Coh::CloseDeferred)
        VideoCommon::Coh::Reprotect(addr, size);
        NoteTrackedAgain(); // before the caller reads the pages
    }
}

template <typename Traits>
void DeviceMemoryManager<Traits>::UpdatePagesCachedBatch(std::span<const std::pair<DAddr, size_t>> ranges, s32 delta) {
    if (ranges.empty()) {
        return;
    }
    // Make a local copy and sort by address
    std::vector<std::pair<DAddr, size_t>> tmp(ranges.begin(), ranges.end());
    std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // Coalesce adjacent/overlapping ranges
    std::vector<std::pair<DAddr, size_t>> coalesced;
    DAddr cur_addr = tmp[0].first;
    size_t cur_size = tmp[0].second;
    for (size_t i = 1; i < tmp.size(); ++i) {
        DAddr next_addr = tmp[i].first;
        size_t next_size = tmp[i].second;
        if (cur_addr + cur_size >= next_addr) {
            // overlapping or contiguous
            const DAddr end = std::max(cur_addr + cur_size, next_addr + next_size);
            cur_size = end - cur_addr;
        } else {
            coalesced.emplace_back(cur_addr, cur_size);
            cur_addr = next_addr;
            cur_size = next_size;
        }
    }
    coalesced.emplace_back(cur_addr, cur_size);

    // (whole device pages, as UpdatePagesCachedCount)
    const DAddr lock_begin = Common::AlignDown(coalesced.front().first, Memory::YUZU_PAGESIZE);
    const DAddr lock_end = Common::AlignUp(coalesced.back().first + coalesced.back().second,
                                           Memory::YUZU_PAGESIZE);
    Common::ScopedRangeLock lk(counter_guard, lock_begin, static_cast<size_t>(lock_end - lock_begin));

    for (const auto& [addr, size] : coalesced) {
        UpdatePagesCachedCountNoLock(addr, size, delta);
    }
    if (delta > 0) {
        VideoCommon::Coh::ReprotectRanges(coalesced); // EDEN_NX2_COH
        NoteTrackedAgain(); // before the caller reads the pages
    }
}

template <typename Traits>
Common::Nx2Direct::LeaseMiss DeviceMemoryManager<Traits>::MarkLeased(DAddr addr, size_t size,
                                                                     u8 mode,
                                                                     u64 expected_offset) {
    const auto MarkRegionLeased = &DeviceMemoryManager<Traits>::DeviceMethods::MarkRegionLeased;
    Common::Nx2Direct::LeaseMiss miss{};
    struct Run {
        Memory::Memory* inter;
        u64 vpage;   ///< Guest page of the run's first page
        u64 pages;
        u64 backing; ///< Backing page of the run's first page
    };
    boost::container::small_vector<Run, 8> runs;
    const bool counts_miss = (mode & Common::Nx2Direct::LEASE_MODE_MASK) != 0;
    // The owners and backing pages as one Map/Unmap left them: a snapshot validated by the
    // mapping generation (a seqlock read: atomic loads of the entries, retried while a rewrite
    // ran, yielding between tries). No lock: a Map storm on a service thread never stalls the
    // GPU's ownership lock this runs under. A snapshot still torn after the retries is safe too:
    // the VM checks every entry against the expected backing page and refuses aliased ones, and
    // a refusal it causes is a raced one for a caller that sampled the generation before its
    // resolve (DirectMemory::NoteGpuAccess: nothing demoted, resolved again).
    for (int attempt = 0;; ++attempt) {
        if (attempt != 0) {
            std::this_thread::yield(); // a Map/Unmap is rewriting entries: let it finish
        }
        const u64 generation = mapping_generation.load(std::memory_order_acquire);
        runs.clear();
        miss = {};
        size_t inter_asid = ~size_t{0}; // Process() of the last ASID seen
        Memory::Memory* inter = nullptr;
        const u64 first_page = addr >> Memory::YUZU_PAGEBITS;
        const u64 expected_first = expected_offset >> Memory::YUZU_PAGEBITS;
        bool open = false; ///< runs.back() can grow
        const size_t page_end = Common::DivCeil(addr + size, Memory::YUZU_PAGESIZE);
        for (size_t page = first_page; page != page_end; ++page) {
            const VAddr content = LoadBacking(page);
            const Asid asid{static_cast<size_t>(content >> asid_start_bit)};
            const VAddr vaddr = content & guest_mask;
            const u64 vpage = vaddr >> Memory::YUZU_PAGEBITS;
            if (vpage == 0) {
                open = false;
                miss.unmapped += counts_miss ? 1 : 0;
                continue;
            }
            if (TestForeign(page << Memory::YUZU_PAGEBITS, Memory::YUZU_PAGESIZE)) [[unlikely]] {
                // As a foreign process's page: its Memory installs nothing (not the
                // hypervisor's).
                open = false;
                miss.unattached += counts_miss ? 1 : 0;
                continue;
            }
            // The device page must still map the backing page the caller resolved (the one its
            // GPU work uses): after a remap its CPU owner protects another page.
            const u32 physical = LoadPhysical(page);
            const u64 backing = u64{physical} - 1;
            if (physical == 0 || backing != expected_first + (page - first_page)) [[unlikely]] {
                open = false;
                miss.pa += counts_miss ? 1 : 0;
                continue;
            }
            if (asid.id != inter_asid) {
                inter_asid = asid.id;
                inter = Process(asid.id);
            }
            if (inter == nullptr) {
                open = false;
                miss.unattached += counts_miss ? 1 : 0; // no registered owner process
                continue;
            }
            if (open) {
                Run& run = runs.back();
                if (run.inter == inter && vpage == run.vpage + run.pages &&
                    backing == run.backing + run.pages) {
                    ++run.pages;
                    continue;
                }
            }
            runs.push_back({.inter = inter, .vpage = vpage, .pages = 1, .backing = backing});
            open = true;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (((generation & 1) == 0 &&
             mapping_generation.load(std::memory_order_relaxed) == generation) ||
            attempt == 2) {
            break;
        }
    }
    for (const Run& run : runs) {
        miss += MarkRegionLeased(run.inter, run.vpage << Memory::YUZU_PAGEBITS,
                                 run.pages << Memory::YUZU_PAGEBITS, mode,
                                 run.backing << Memory::YUZU_PAGEBITS);
    }
    return miss;
}

template <typename Traits>
void DeviceMemoryManager<Traits>::AcknowledgeLeases() {
    // The leased process's, whichever process the last lease request reached: a request into a
    // foreign process's pages (it installs nothing) must not take the acknowledgement away from
    // the application's revocations.
    if (Memory::Memory* const process = lease_process.load(std::memory_order_relaxed)) {
        DeviceMethods::AcknowledgeLeases(process);
    }
}

template <typename Traits>
VAddr DeviceMemoryManager<Traits>::GuestPageOf(DAddr addr) {
    return ExtractCPUBacking(addr >> Memory::YUZU_PAGEBITS).second &
           ~VAddr{Memory::YUZU_PAGESIZE - 1};
}

template <typename Traits>
void DeviceMemoryManager<Traits>::ArmReadTraps(DAddr addr, size_t size) {
    const auto MarkRegionReadTrap = &DeviceMemoryManager<Traits>::DeviceMethods::MarkRegionReadTrap;
    size_t inter_asid = ~size_t{0}; // Process() of the last ASID seen
    Memory::Memory* inter = nullptr;
    Memory::Memory* run_inter = nullptr;
    u64 run_begin = 0;
    u64 run_pages = 0;
    const auto release_run = [&] {
        if (run_pages > 0 && run_inter != nullptr) {
            MarkRegionReadTrap(run_inter, run_begin << Memory::YUZU_PAGEBITS,
                               run_pages << Memory::YUZU_PAGEBITS);
        }
        run_pages = 0;
    };
    const size_t page_end = Common::DivCeil(addr + size, Memory::YUZU_PAGESIZE);
    for (size_t page = addr >> Memory::YUZU_PAGEBITS; page != page_end; ++page) {
        auto [asid, vaddr] = ExtractCPUBacking(page);
        const u64 vpage = vaddr >> Memory::YUZU_PAGEBITS;
        if (vpage == 0) {
            release_run();
            continue;
        }
        if (asid.id != inter_asid) {
            inter_asid = asid.id;
            inter = Process(asid.id);
        }
        if (inter != run_inter || vpage != run_begin + run_pages) {
            release_run();
            run_inter = inter;
            run_begin = vpage;
        }
        ++run_pages;
    }
    release_run();
}

template <typename Traits>
void DeviceMemoryManager<Traits>::ActivateTestForeign() {
    std::scoped_lock lk(mapping_guard);
    if (test_foreign_end == 0 || test_foreign_active.exchange(true)) {
        return;
    }
    mapping_generation.fetch_add(2, std::memory_order_acq_rel);
    LOG_WARNING(HW_GPU, "nx2direct: EDEN_NX2_DIRECT_TEST: device {:#x}..{:#x} foreign from now on",
                test_foreign_begin, test_foreign_end);
}

template <typename Traits>
u64 DeviceMemoryManager<Traits>::AuditDirectOwners(u64 (*word)(u64), u64 num_words,
                                                   DAddr& first_bad) {
    std::scoped_lock lk(mapping_guard);
    // The owner check of HostSpan, page by page.
    const u64 asid = CurrentLeaseAsid();
    // EDEN_NX2_DIRECT_TEST=foreign test runs: what the audit finds is retired after it is
    // counted (bits no direct use reaches again, so HostRange's heal never sees them). A real
    // run only counts: a violation there is a bug to see, not to hide.
    // Not with stale: that test is for HostRange's heal on use.
    const bool heal = test_foreign_end != 0 && !Common::Nx2Direct::Test().stale;
    u64 bad = 0;
    const u64 words = std::min<u64>(num_words, (device_as_size >> page_bits) / 64);
    for (u64 index = 0; index < words; ++index) {
        for (u64 bits = word(index); bits != 0; bits &= bits - 1) {
            const size_t page = index * 64 + static_cast<size_t>(std::countr_zero(bits));
            if (LoadPhysical(page) == 0) {
                continue; // unmapped: nothing reaches the bytes through it
            }
            if (!OwnerLeasable(page, asid)) {
                if (bad++ == 0) {
                    first_bad = page << page_bits;
                }
                if (heal) {
                    DeviceMethods::RetireDirect(DAddr{page} << page_bits, page_size);
                }
            }
        }
    }
    return bad;
}

} // namespace Core
