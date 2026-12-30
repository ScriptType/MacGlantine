// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <memory>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "core/memory.h"
#include "common/scope_exit.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_held_words.h"
#include "core/core.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "memory_manager.h"
#include "video_core/draw_prep.h"
#include "video_core/gpu_split.h"
#include "video_core/guest_memory.h"
#include "video_core/nx2.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/host1x/host1x.h"
#include "video_core/sort_and_merge_ranges.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/nx2_store_short.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/texture_cache/util.h"
#ifdef NX2_COH_DIAG
#include "video_core/texture_cache/nx2_sparse_tile_diag.h"
#endif

namespace {
/// The rasterizer a cache flush, query or invalidation goes to: draw prep's worker front asks
/// its PrepChannel (VideoCommon::t_prep_front), which runs it on the back.
VideoCore::RasterizerInterface* FrontOr(VideoCore::RasterizerInterface* rasterizer) {
    if (VideoCommon::PrepChannel* const prep = VideoCommon::t_prep_front) [[unlikely]] {
        return prep;
    }
    return rasterizer;
}
} // Anonymous namespace

namespace Tegra {
bool MemoryManager::IsShuttingDown() const {
    return system.IsShuttingDown();
}

using Tegra::Memory::GuestMemoryFlags;

std::atomic<size_t> MemoryManager::unique_identifier_generator{};

MemoryManager::MemoryManager(Core::System& system_, MaxwellDeviceMemoryManager& memory_, u64 address_space_bits_, GPUVAddr split_address_, u64 big_page_bits_, u64 page_bits_)
    : system{system_}, memory{memory_}, address_space_bits{address_space_bits_}
    , split_address{split_address_}, page_bits{page_bits_}, big_page_bits{big_page_bits_}
    , entries{}, big_entries{}
    , page_table{address_space_bits, address_space_bits + page_bits - 38, page_bits != big_page_bits ? page_bits : 0}
    , kind_map{PTEKind::INVALID}, unique_identifier{unique_identifier_generator.fetch_add(1, std::memory_order_acq_rel)}
{
    address_space_size = 1ULL << address_space_bits;
    page_size = 1ULL << page_bits;
    page_mask = page_size - 1ULL;
    big_page_size = 1ULL << big_page_bits;
    big_page_mask = big_page_size - 1ULL;
    const u64 page_table_bits = address_space_bits - page_bits;
    const u64 big_page_table_bits = address_space_bits - big_page_bits;
    const u64 page_table_size = 1ULL << page_table_bits;
    const u64 big_page_table_size = 1ULL << big_page_table_bits;
    page_table_mask = page_table_size - 1;
    big_page_table_mask = big_page_table_size - 1;

    big_page_table_dev.ResizeAndClear(big_page_table_size);
    big_entries.resize(big_page_table_size / 32, 0);
    big_page_continuous.resize(big_page_table_size / continuous_bits, 0);
    entries.reset(static_cast<u64*>(std::calloc(page_table_size / 32, sizeof(u64))));
    if (!entries) {
        throw std::bad_alloc();
    }
}

MemoryManager::MemoryManager(Core::System& system_, u64 address_space_bits_, GPUVAddr split_address_, u64 big_page_bits_, u64 page_bits_)
    : MemoryManager(system_, system_.Host1x().MemoryManager(), address_space_bits_, split_address_, big_page_bits_, page_bits_)
{}

// A GuestPtrMemo's page lies in one device page: its device address and host pointer hold for
// all of it.
static_assert(MemoryManager::MemoPageSize <= Core::Memory::YUZU_PAGESIZE);

void MemoryManager::SetNativeSyncpointShim(GPUVAddr address) {
    // Reads of its page change (MemoRead memos): the memos go before the shim appears, and
    // (again after it) those a MemoRead filled in between without seeing it.
    BumpMappingGeneration(address, NumShimSyncpoints * sizeof(u32));
    native_syncpoint_shim.store(address, std::memory_order_release);
    BumpMappingGeneration(address, NumShimSyncpoints * sizeof(u32));
}

MemoryManager::~MemoryManager() = default;

MemoryManager::EntryType MemoryManager::GetEntry(size_t position, bool is_big_page) const {
    // Acquire: a reader that sees Mapped sees the device address written before it (SetEntry).
    if (is_big_page) {
        position = position >> big_page_bits;
        const u64 entry_mask = std::atomic_ref<u64>(const_cast<u64&>(big_entries[position / 32]))
                                   .load(std::memory_order_acquire);
        const size_t sub_index = position % 32;
        return static_cast<EntryType>((entry_mask >> (2 * sub_index)) & 0x03ULL);
    } else {
        position = position >> page_bits;
        const u64 entry_mask = std::atomic_ref<u64>(const_cast<u64&>(entries[position / 32]))
                                   .load(std::memory_order_acquire);
        const size_t sub_index = position % 32;
        return static_cast<EntryType>((entry_mask >> (2 * sub_index)) & 0x03ULL);
    }
}

void MemoryManager::SetEntry(size_t position, MemoryManager::EntryType entry, bool is_big_page) {
    // One writer (the GPU thread under draw prep); readers on the back: release, after the
    // device address (a word holds 32 pages' entries).
    auto& word = is_big_page ? big_entries[(position >> big_page_bits) / 32]
                             : entries[(position >> page_bits) / 32];
    const size_t sub_index = (position >> (is_big_page ? big_page_bits : page_bits)) % 32;
    std::atomic_ref<u64> ref(word);
    const u64 entry_mask = ref.load(std::memory_order_relaxed);
    ref.store((~(3ULL << sub_index * 2) & entry_mask) | (static_cast<u64>(entry) << sub_index * 2),
              std::memory_order_release);
}

PTEKind MemoryManager::GetPageKind(GPUVAddr gpu_addr) const {
    std::unique_lock<std::mutex> lock(guard);
    return kind_map.GetValueAt(gpu_addr);
}

inline bool MemoryManager::IsBigPageContinuous(size_t big_page_index) const {
    const u64 entry_mask = big_page_continuous[big_page_index / continuous_bits];
    const size_t sub_index = big_page_index % continuous_bits;
    return ((entry_mask >> sub_index) & 0x1ULL) != 0;
}

inline void MemoryManager::SetBigPageContinuous(size_t big_page_index, bool value) {
    const u64 continuous_mask = big_page_continuous[big_page_index / continuous_bits];
    const size_t sub_index = big_page_index % continuous_bits;
    big_page_continuous[big_page_index / continuous_bits] =
        (~(1ULL << sub_index) & continuous_mask) | (value ? 1ULL << sub_index : 0);
}

// The split front already proves the common all-free case before dispatch.
// A replacement checks both the old and prospective entries before the first
// write: otherwise earlier holes in the request would appear to be backed.
namespace {
thread_local const MemoryManager* t_fresh_owner{};
thread_local VideoCommon::Preserve::Range t_fresh_range{};
} // Anonymous namespace
void MemoryManager::PreserveChanged(GPUVAddr gpu, DAddr device, size_t size,
                                    EntryType entry, bool big) {
    if (!size || !IsWithinGPUAddressRange(gpu) || size > address_space_size - gpu) return;
    using namespace VideoCommon::Preserve;
    std::vector<Range> changed;
    const auto step = big ? big_page_size : page_size;
    for (u64 offset = 0; offset < size; offset += step) {
        const auto at = gpu + offset;
        if (GetEntry(at, big) != EntryType::Mapped) continue;
        const auto index = PageEntryIndex(at, big);
        if (entry == EntryType::Mapped &&
            (big ? big_page_table_dev[index] : page_table[index]) ==
                static_cast<u32>((device + offset) >> cpu_page_bits)) continue;
        if (!changed.empty() && changed.back().address + changed.back().size == at) {
            changed.back().size += step;
        } else {
            changed.push_back({at, step});
        }
    }
    if (!changed.empty()) PreserveOld({Change::Kind::Pages, unique_identifier, changed});
}

/// Maps, reserves or frees small pages in [gpu_addr, +size). A range not entirely in the address
/// space is left unchanged (it indexed past the end of entries[]).
GPUVAddr MemoryManager::PageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, MemoryManager::EntryType entry_type) {
    if (size != 0 && (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr)) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_ERROR(HW_GPU, "GPU mapping {:#x}+{:#x} is outside the {:#x}-byte address space",
                      gpu_addr, size, address_space_size);
        }
        return gpu_addr;
    }
    [[maybe_unused]] u64 remaining_size{size};
    if (entry_type == EntryType::Mapped) {
        page_table.ReserveRange(gpu_addr, size);
    }
    // The caches hear about each run of pages whose entry changed in one call, not page by page
    // (a 1.45 GB Switch 2 region made ~370,000 texture cache scans).
    GPUVAddr modified_start{};
    u64 modified_size{};
    const auto flush_modified = [&] {
        if (modified_size != 0) {
            // Callbacks may query mappings; invalidate proofs before they run.
            BumpMappingGeneration(gpu_addr, size);
            NotifyModified(modified_start, modified_size);
            modified_size = 0;
        }
    };
    for (u64 offset{}; offset < size; offset += page_size) {
        const GPUVAddr current_gpu_addr = gpu_addr + offset;
        [[maybe_unused]] const auto current_entry_type = GetEntry(current_gpu_addr, false);
        const auto index = PageEntryIndex(current_gpu_addr, false);
        const u32 sub_value = static_cast<u32>((dev_addr + offset) >> cpu_page_bits);
        const bool remapped = entry_type == EntryType::Mapped &&
                              current_entry_type == EntryType::Mapped &&
                              page_table[index] != sub_value;
        if (current_entry_type != entry_type || remapped) {
#ifdef NX2_COH_DIAG
            VideoCommon::RemapDiag::Page(false, entry_type == EntryType::Mapped, remapped);
#endif
            if (modified_size == 0) {
                modified_start = current_gpu_addr;
            }
            modified_size += page_size;
        } else {
            flush_modified();
        }
        if (entry_type == EntryType::Mapped) {
            page_table[index] = sub_value;
        }
        // After the address: a reader that sees Mapped finds it (GetEntry).
        SetEntry(current_gpu_addr, entry_type, false);
        remaining_size -= page_size;
    }
    flush_modified();
    {
        std::unique_lock<std::mutex> lock(guard);
        kind_map.Map(gpu_addr, gpu_addr + size, kind);
    }
    BumpMappingGeneration(gpu_addr, size);
    return gpu_addr;
}

/// Maps, reserves or frees big pages in [gpu_addr, +size). A range not entirely in the address
/// space is left unchanged.
GPUVAddr MemoryManager::BigPageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, MemoryManager::EntryType entry_type) {
    if (size != 0 && (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr)) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_ERROR(HW_GPU, "GPU mapping {:#x}+{:#x} is outside the {:#x}-byte address space",
                      gpu_addr, size, address_space_size);
        }
        return gpu_addr;
    }
    [[maybe_unused]] u64 remaining_size{size};
    GPUVAddr modified_start{};
    u64 modified_size{};
    const auto flush_modified = [&] {
        if (modified_size != 0) {
            // Callbacks may query mappings; invalidate proofs before they run.
            BumpMappingGeneration(gpu_addr, size);
            NotifyModified(modified_start, modified_size);
            modified_size = 0;
        }
    };
    for (u64 offset{}; offset < size; offset += big_page_size) {
        const GPUVAddr current_gpu_addr = gpu_addr + offset;
        [[maybe_unused]] const auto current_entry_type = GetEntry(current_gpu_addr, true);
        const DAddr current_dev_addr = dev_addr + offset;
        const auto index = PageEntryIndex(current_gpu_addr, true);
        const u32 sub_value = static_cast<u32>(current_dev_addr >> cpu_page_bits);
        const bool remapped = entry_type == EntryType::Mapped &&
                              current_entry_type == EntryType::Mapped &&
                              big_page_table_dev[index] != sub_value;
        if (current_entry_type != entry_type || remapped) {
#ifdef NX2_COH_DIAG
            VideoCommon::RemapDiag::Page(true, entry_type == EntryType::Mapped, remapped);
#endif
            if (modified_size == 0) {
                modified_start = current_gpu_addr;
            }
            modified_size += big_page_size;
        } else {
            flush_modified();
        }
        if (entry_type == EntryType::Mapped) {
            big_page_table_dev.Set(index, sub_value);
            const bool is_continuous = ([&] {
                uintptr_t base_ptr{
                    reinterpret_cast<uintptr_t>(memory.GetPointer<u8>(current_dev_addr))};
                if (base_ptr == 0) {
                    return false;
                }
                for (DAddr start_cpu = current_dev_addr + page_size;
                     start_cpu < current_dev_addr + big_page_size; start_cpu += page_size) {
                    base_ptr += page_size;
                    auto next_ptr = reinterpret_cast<uintptr_t>(memory.GetPointer<u8>(start_cpu));
                    if (next_ptr == 0 || base_ptr != next_ptr) {
                        return false;
                    }
                }
                return true;
            })();
            SetBigPageContinuous(index, is_continuous);
        }
        // After the address: a reader that sees Mapped finds it (GetEntry).
        SetEntry(current_gpu_addr, entry_type, true);
        remaining_size -= big_page_size;
    }
    flush_modified();
    {
        std::unique_lock<std::mutex> lock(guard);
        kind_map.Map(gpu_addr, gpu_addr + size, kind);
    }
    BumpMappingGeneration(gpu_addr, size);
    return gpu_addr;
}

void MemoryManager::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

namespace {
thread_local bool t_defer_cache_notices{};
} // Anonymous namespace

MemoryManager::DeferCacheNotices::DeferCacheNotices() {
    t_defer_cache_notices = true;
}

MemoryManager::DeferCacheNotices::~DeferCacheNotices() {
    t_fresh_owner = nullptr;
    t_defer_cache_notices = false;
}

void MemoryManager::PreserveOld(const VideoCommon::Preserve::Change& change) {
    if (!rasterizer) return;
    const u64 generation = MappingGeneration();
    const auto record = [&] { rasterizer->PreserveImages(change); };
    auto& split = VideoCommon::GpuSplit::Get();
    if (t_defer_cache_notices && !VideoCommon::GpuSplit::IsBackThread() && split.Active()) {
        split.Defer(record);
        split.Drain(); // only the record, never a delayed GPU completion
    } else {
        record();
    }
    if (generation != MappingGeneration()) {
        VideoCommon::Preserve::LegacyFallback(VideoCommon::Preserve::Admission::Drift);
    }
}

void MemoryManager::NotifyModified(GPUVAddr gpu_addr, u64 size) {
    if (t_defer_cache_notices) {
        VideoCommon::GpuSplit::Get().Defer(
#ifdef NX2_COH_DIAG
            [target = rasterizer, id = unique_identifier, gpu_addr, size,
             mask = std::exchange(VideoCommon::RemapDiag::changes, 0U)] {
                const auto save = std::exchange(VideoCommon::RemapDiag::changes, mask);
                target->ModifyGPUMemory(id, gpu_addr, size);
                VideoCommon::RemapDiag::changes = save;
#else
            [target = rasterizer, id = unique_identifier, gpu_addr, size] {
                target->ModifyGPUMemory(id, gpu_addr, size);
#endif
            });
        return;
    }
    rasterizer->ModifyGPUMemory(unique_identifier, gpu_addr, size);
#ifdef NX2_COH_DIAG
    VideoCommon::RemapDiag::changes = 0;
#endif
}

void MemoryManager::NotifyUnmapped(DAddr dev_addr, u64 size) {
    if (t_defer_cache_notices) {
        VideoCommon::GpuSplit::Get().Defer(
            [target = rasterizer, dev_addr, size] { target->UnmapMemory(dev_addr, size); });
        return;
    }
    rasterizer->UnmapMemory(dev_addr, size);
}

bool MemoryManager::IsRangeFree(GPUVAddr gpu_addr, std::size_t size) const {
    t_fresh_owner = nullptr;
    if (size == 0) {
        return true;
    }
    const GPUVAddr end = (std::min<GPUVAddr>)(gpu_addr + size, address_space_size);
    for (GPUVAddr page = Common::AlignDown(gpu_addr, big_page_size); page < end;
         page += big_page_size) {
        if (GetEntry(page, true) != EntryType::Free) {
            return false;
        }
    }
    for (GPUVAddr page = Common::AlignDown(gpu_addr, page_size); page < end; page += page_size) {
        if (GetEntry(page, false) != EntryType::Free) {
            return false;
        }
    }
    // Consumed once by this exact front command, never shared across owners.
    t_fresh_owner = this;
    t_fresh_range = {gpu_addr, size};
    return true;
}

GPUVAddr MemoryManager::MapChecked(GPUVAddr gpu, DAddr device, size_t size, PTEKind kind,
                                   EntryType entry, bool big) {
    const bool fresh = t_defer_cache_notices && std::exchange(t_fresh_owner, nullptr) == this &&
                       t_fresh_range == VideoCommon::Preserve::Range{gpu, size};
    if (!fresh) PreserveChanged(gpu, device, size, entry, big);
    return big ? BigPageTableOp(gpu, device, size, kind, entry)
               : PageTableOp(gpu, device, size, kind, entry);
}

GPUVAddr MemoryManager::Map(GPUVAddr gpu_addr, DAddr dev_addr, std::size_t size, PTEKind kind, bool is_big_pages) {
    if (is_big_pages)
        return MapChecked(gpu_addr, dev_addr, size, kind, EntryType::Mapped, true);
    return MapChecked(gpu_addr, dev_addr, size, kind, EntryType::Mapped, false);
}

GPUVAddr MemoryManager::MapSparse(GPUVAddr gpu_addr, std::size_t size, bool is_big_pages) {
    if (is_big_pages)
        return MapChecked(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Reserved, true);
    return MapChecked(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Reserved, false);
}

void MemoryManager::Unmap(GPUVAddr gpu_addr, std::size_t size) {
    if (size == 0) {
        return;
    }
    GetSubmappedRangeImpl<false>(gpu_addr, size, page_stash);
    if (!page_stash.empty()) {
        using namespace VideoCommon::Preserve;
        const Range range{gpu_addr, size};
        PreserveOld({Change::Kind::Unmap, unique_identifier, {&range, 1}, page_stash});
    }

    for (const auto& [map_addr, map_size] : page_stash) {
        NotifyUnmapped(map_addr, map_size);
    }
    page_stash.clear();

    BigPageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Free);
    PageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Free);
}

namespace {
// The last ranges this thread's page walks proved (the GPU thread and the shader workers ask at
// once): the same buffers, images and lists are checked page by page over and over between
// mapping changes (~6-8% of the GPU thread).
struct ProvenRange {
    size_t owner; // MemoryManager::GetID() + 1, 0 when empty
    u64 generation;
    GPUVAddr start;
    GPUVAddr end;
    DAddr device_addr; // of start, when contiguous
    bool contiguous;
};
constexpr size_t ProvenRangeCount = 4;
struct ProvenRanges {
    std::array<ProvenRange, ProvenRangeCount> ranges{};
    size_t next{};
};
thread_local ProvenRanges tls_proven_ranges;
/// This host thread's ranges (callers may run on guest fibers: see Common::FiberSafeTls).
ProvenRanges& ThreadProvenRanges() {
    return *Common::FiberSafeTls([] { return &tls_proven_ranges; });
}
} // namespace

bool MemoryManager::FindProvenRange(GPUVAddr gpu_addr, std::size_t size, u64 generation,
                                    bool contiguous, DAddr& device_addr) const {
    for (const ProvenRange& range : ThreadProvenRanges().ranges) {
        if (range.owner == unique_identifier + 1 && range.generation == generation &&
            range.start <= gpu_addr && gpu_addr + size <= range.end &&
            (!contiguous || range.contiguous)) {
            device_addr = range.device_addr + (gpu_addr - range.start);
            return true;
        }
    }
    return false;
}

void MemoryManager::RememberProvenRange(GPUVAddr gpu_addr, std::size_t size, u64 generation,
                                        std::optional<DAddr> device_addr) const {
    // A page is mapped as a whole and translates linearly, so the proof holds up to the bounds
    // of the first and last page (big pages take precedence when mapped).
    const auto page_mask_at = [this](GPUVAddr address) {
        return GetEntry(address, true) == EntryType::Mapped ? big_page_mask : page_mask;
    };
    const GPUVAddr start = gpu_addr & ~page_mask_at(gpu_addr);
    const GPUVAddr last = gpu_addr + size - 1;
    const GPUVAddr end = (last | page_mask_at(last)) + 1;
    ProvenRanges& proven = ThreadProvenRanges();
    proven.ranges[proven.next] = ProvenRange{
        .owner = unique_identifier + 1,
        .generation = generation,
        .start = start,
        .end = end,
        .device_addr = device_addr ? *device_addr - (gpu_addr - start) : 0,
        .contiguous = device_addr.has_value(),
    };
    proven.next = (proven.next + 1) % ProvenRangeCount;
}

std::optional<DAddr> MemoryManager::GpuToCpuAddress(GPUVAddr gpu_addr) const {
    if (!IsWithinGPUAddressRange(gpu_addr)) [[unlikely]] {
        return std::nullopt;
    }
    if (GetEntry(gpu_addr, true) != EntryType::Mapped) [[unlikely]] {
        if (GetEntry(gpu_addr, false) != EntryType::Mapped)
            return std::nullopt;
        const DAddr dev_addr_base = DAddr(page_table[PageEntryIndex(gpu_addr, false)]) << cpu_page_bits;
        return dev_addr_base + (gpu_addr & page_mask);
    }
    const DAddr dev_addr_base = DAddr(big_page_table_dev[PageEntryIndex(gpu_addr, true)]) << cpu_page_bits;
    return dev_addr_base + (gpu_addr & big_page_mask);
}

std::optional<DAddr> MemoryManager::GpuToCpuAddressWalked(GPUVAddr gpu_addr) const {
    if (!IsWithinGPUAddressRange(gpu_addr)) [[unlikely]] {
        return std::nullopt;
    }
    const EntryType big_entry = GetEntry(gpu_addr, true);
    if (big_entry == EntryType::Mapped) {
        const DAddr dev_addr_base =
            DAddr(big_page_table_dev[PageEntryIndex(gpu_addr, true)]) << cpu_page_bits;
        return dev_addr_base + (gpu_addr & big_page_mask);
    }
    if (big_entry != EntryType::Free || GetEntry(gpu_addr, false) != EntryType::Mapped) {
        return std::nullopt;
    }
    const DAddr dev_addr_base = DAddr(page_table[PageEntryIndex(gpu_addr, false)]) << cpu_page_bits;
    return dev_addr_base + (gpu_addr & page_mask);
}

std::optional<DAddr> MemoryManager::GpuToCpuAddress(GPUVAddr addr, std::size_t size) const {
    size_t page_index{addr >> page_bits};
    const size_t page_last{(addr + size + page_size - 1) >> page_bits};
    while (page_index < page_last) {
        const auto page_addr{GpuToCpuAddress(page_index << page_bits)};
        if (page_addr) {
            return page_addr;
        }
        ++page_index;
    }
    return std::nullopt;
}

namespace {
/// Host pointers into guest memory are valid per device page of this size.
constexpr GPUVAddr DevicePageSize = Core::Memory::YUZU_PAGESIZE;
} // Anonymous namespace

template <typename T>
T MemoryManager::Read(GPUVAddr addr) const {
    if constexpr (sizeof(T) == sizeof(u32)) {
        const auto shim = native_syncpoint_shim.load(std::memory_order_acquire);
        if (shim && addr >= shim && addr - shim < NumShimSyncpoints * sizeof(u32) &&
            Common::IsAligned(addr - shim, sizeof(u32))) {
            return static_cast<T>(system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(
                static_cast<u32>((addr - shim) / sizeof(u32))));
        }
    }

    if ((addr & (DevicePageSize - 1)) + sizeof(T) > DevicePageSize) [[unlikely]] {
        // A host pointer is only good inside its 4 KiB device page, even in a big GPU page, and
        // the next page may be elsewhere or unmapped (upstream c3bae23c33): read page by page.
        T value{};
        ReadBlockUnsafe(addr, &value, sizeof(T));
        return value;
    }
    if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
        if (const auto device_addr = GpuToCpuAddress(addr)) {
            Common::Nx2Direct::BeforeGuestRead(*device_addr, sizeof(T));
        }
    }
    if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
        ProbeGapRead(static_cast<u8>(VideoCommon::GpuCensus::GapRead::Pointer), addr, sizeof(T),
                     __builtin_return_address(0));
    }
    if (auto page_pointer{GetPointerUnprobed(addr)}; page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        T value;
        std::memcpy(&value, page_pointer, sizeof(T));
        return value;
    }

    VideoCommon::Nx2Diag::NoteKey(
        VideoCommon::Nx2Diag::Counter::GpuUnmappedRead, addr >> 20,
        [&] { return fmt::format("{:#x}", addr & ~GPUVAddr{0xfffff}); },
        [&] { return fmt::format("first read{} at {:#x}: zero", sizeof(T) * 8, addr); });
    static std::atomic<u32> reported{};
    if (reported.fetch_add(1) < 16) {
        LOG_ERROR(HW_GPU, "Read{} of unmapped GPU address {:#x}", sizeof(T) * 8, addr);
    }

    return {};
}

template <typename T>
void MemoryManager::Write(GPUVAddr addr, T data) {
    if (WritesByPage()) return WriteBlock(addr, &data, sizeof(T));
    if ((addr & (DevicePageSize - 1)) + sizeof(T) > DevicePageSize) [[unlikely]] {
        // As in Read: written page by page (sparse blocks get their memory there too).
        WriteBlockUnsafe(addr, &data, sizeof(T));
        return;
    }
    Core::Memory::BackingWriteScope backing_write;
    if (Common::Nx2Direct::g_owned_any.load(std::memory_order_relaxed)) [[unlikely]] {
        if (const auto device_addr = GpuToCpuAddress(addr)) {
            if (!Common::Nx2Direct::BeforeGuestWrite(*device_addr, sizeof(T))) [[unlikely]] {
                return;
            }
        }
    }
    if (auto page_pointer{GetPointerUnprobed(addr)}; page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        std::memcpy(Common::GuestBytes::Store(page_pointer), &data, sizeof(T));
        return;
    }
    // A Switch 2 sparse block nobody wrote yet gets its memory now.
    const bool unbacked_before = std::exchange(Tegra::t_nx2_sparse_write_unbacked, false);
    Tegra::Nx2BackSparseWrite(addr, sizeof(T), &data);
    const bool unbacked = Tegra::t_nx2_sparse_write_unbacked;
    Tegra::t_nx2_sparse_write_unbacked = unbacked_before || unbacked;
    if (auto page_pointer{GetPointerUnprobed(addr)}; page_pointer) {
        std::memcpy(Common::GuestBytes::Store(page_pointer), &data, sizeof(T));
        return;
    }
    if (unbacked) {
        return; // the block stays unbacked (dropped after the bounded wait, or pool exhausted)
    }

    ASSERT(false);
}

std::optional<std::pair<u32, u32>> MemoryManager::ReduceWord(
    GPUVAddr addr, const std::function<u32(u32)>& reduce) {
    ASSERT(Common::IsAligned(addr, sizeof(u32)));
    const VideoCommon::HeldWords::Landing* const landing = VideoCommon::HeldWords::t_landing;
    // A held one goes where it was accepted: its address can lead to other memory by now.
    const u8* const place = landing != nullptr ? landing->host : nullptr;
    if (place == nullptr && GetPointerUnprobed(addr) == nullptr) [[unlikely]] {
        Write<u32>(addr, 0); // a sparse block nobody wrote yet gets its memory
    }
    const auto device = place != nullptr ? std::optional{landing->addr} : GpuToCpuAddress(addr);
    u8* const host = Common::GuestBytes::Store(place != nullptr ? place : GetPointerUnprobed(addr));
    if (!device || host == nullptr) [[unlikely]] {
        return std::nullopt;
    }
    if (!Common::Nx2Direct::BeforeGuestWrite(*device, sizeof(u32))) [[unlikely]] {
        return std::nullopt; // the recorder's wait for GPU work, before the caches' locks
    }
    if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
        Common::Nx2Direct::BeforeGuestRead(*device, sizeof(u32));
    }
    std::pair<u32, u32> word{};
    bool stored = false;
    namespace Held = VideoCommon::HeldWords;
    // A vCPU can still store into a page no cache counts: exchanged, not overwritten. `accept`: is this value it?
    const auto exchange = [&](auto&& accept) {
        std::atomic_ref<u32> value{*reinterpret_cast<u32*>(host)};
        word.first = value.load(std::memory_order_acquire);
        do {
            word.second = reduce(word.first);
            if (!accept(word.second)) {
                return false;
            }
        } while (!value.compare_exchange_weak(word.first, word.second, std::memory_order_acq_rel,
                                              std::memory_order_acquire));
        return true;
    };
    const bool held = landing != nullptr && landing->addr == *device;
    if (held) {
        // The views were told its value at its packet: nobody is told again, unless a store of the game's came between
        // and no newer held word tells them of the result (then below, as a store of its own).
        std::scoped_lock page{Core::Memory::CachedWriteLock(host)};
        const Common::Nx2Direct::DeviceWriteScope guard{*device, sizeof(u32), place};
        if (!guard) [[unlikely]] {
            return std::nullopt;
        }
        const Core::Memory::BackingWriteScope backing_write;
        const auto permit = VideoCommon::CohBook::Feed::PermitReport(host, sizeof(u32));
        if (place != nullptr && permit.gone) [[unlikely]] {
            return std::nullopt; // the page is not the game's any more (3.9m); SignalReduction ends it and wakes
        }
        // With no ticket, Reduced takes Q's W1 branch at this physical word.
        (void)Held::Land(landing->id, [&](bool) { return exchange([](u32) { return true; }); });
        permit.Reduced(landing->told, word.second);
        landing->stored = true;
        return word;
    }
    system.ApplicationMemory().StoreBacking(host, sizeof(u32), [&] {
        // Reserved only here, after the caches' locks were free again: the recorder waits for
        // reservations while it holds the buffer cache's (NoteGpuAccess).
        Common::Nx2Direct::DeviceWriteScope guard{*device, sizeof(u32)};
        if (!guard) [[unlikely]] {
            return;
        }
        const auto store = [&](bool) { return exchange([](u32) { return true; }); };
        if (held) { // (the entry goes with the store: laid over the new word it would hide it)
            (void)Held::Land(landing->id, store);
        } else {
            store(false);
        }
        stored = true;
    });
    return stored ? std::optional{word} : std::nullopt;
}

template u8 MemoryManager::Read<u8>(GPUVAddr addr) const;
template u16 MemoryManager::Read<u16>(GPUVAddr addr) const;
template u32 MemoryManager::Read<u32>(GPUVAddr addr) const;
template u64 MemoryManager::Read<u64>(GPUVAddr addr) const;
template void MemoryManager::Write<u8>(GPUVAddr addr, u8 data);
template void MemoryManager::Write<u16>(GPUVAddr addr, u16 data);
template void MemoryManager::Write<u32>(GPUVAddr addr, u32 data);
template void MemoryManager::Write<u64>(GPUVAddr addr, u64 data);

const u8* MemoryManager::GetPointerUnprobed(GPUVAddr gpu_addr) const {
    const auto address{GpuToCpuAddress(gpu_addr)};
    if (!address) {
        return {};
    }
    // Callers read a few bytes from it (descriptors, words).
    Common::Nx2Direct::BeforeGuestRead(*address, 1);

    return memory.GetPointer<u8>(*address);
}

const u8* MemoryManager::GetPointer(GPUVAddr gpu_addr) {
    if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
        // The dlpages tripwire (gc_dlp_unsafe_read_gap_pages_ptr): callers read a few bytes, the
        // first page is probed.
        ProbeGapRead(static_cast<u8>(VideoCommon::GpuCensus::GapRead::Pointer), gpu_addr, 1,
                     __builtin_return_address(0));
    }
    return GetPointerUnprobed(gpu_addr);
}

const u8* MemoryManager::GetPointer(GPUVAddr gpu_addr) const {
    if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
        ProbeGapRead(static_cast<u8>(VideoCommon::GpuCensus::GapRead::Pointer), gpu_addr, 1,
                     __builtin_return_address(0));
    }
    return GetPointerUnprobed(gpu_addr);
}

#if defined(_MSC_VER) && !defined(__clang__) // no need for gcc / clang but msvc's compiler is more conservative with inlining.
#pragma inline_recursion(on)
#endif

template <typename FuncMapped, typename FuncReserved, typename FuncUnmapped>
inline void MemoryManager::MemoryOperation(GPUVAddr gpu_src_addr, std::size_t size, bool is_big_page, FuncMapped&& func_mapped, FuncReserved&& func_reserved, FuncUnmapped&& func_unmapped) const {
    // A range past the address space would index past the page tables: nothing is visited.
    if (!IsWithinGPUAddressRange(gpu_src_addr) || size > address_space_size - gpu_src_addr)
        [[unlikely]] {
        return;
    }
    using FuncMappedReturn =
        typename std::invoke_result<FuncMapped, std::size_t, std::size_t, std::size_t>::type;
    using FuncReservedReturn =
        typename std::invoke_result<FuncReserved, std::size_t, std::size_t, std::size_t>::type;
    using FuncUnmappedReturn =
        typename std::invoke_result<FuncUnmapped, std::size_t, std::size_t, std::size_t>::type;
    static constexpr bool BOOL_BREAK_MAPPED = std::is_same_v<FuncMappedReturn, bool>;
    static constexpr bool BOOL_BREAK_RESERVED = std::is_same_v<FuncReservedReturn, bool>;
    static constexpr bool BOOL_BREAK_UNMAPPED = std::is_same_v<FuncUnmappedReturn, bool>;
    u64 used_page_size;
    u64 used_page_mask;
    u64 used_page_bits;
    if (is_big_page) {
        used_page_size = big_page_size;
        used_page_mask = big_page_mask;
        used_page_bits = big_page_bits;
    } else {
        used_page_size = page_size;
        used_page_mask = page_mask;
        used_page_bits = page_bits;
    }
    std::size_t remaining_size{size};
    std::size_t page_index{gpu_src_addr >> used_page_bits};
    std::size_t page_offset{gpu_src_addr & used_page_mask};
    GPUVAddr current_address = gpu_src_addr;

    while (remaining_size > 0) {
        const std::size_t copy_amount{
            (std::min)(static_cast<std::size_t>(used_page_size) - page_offset, remaining_size)};
        auto entry = GetEntry(current_address, is_big_page);
        if (entry == EntryType::Mapped) [[likely]] {
            if constexpr (BOOL_BREAK_MAPPED) {
                if (func_mapped(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_mapped(page_index, page_offset, copy_amount);
            }

        } else if (entry == EntryType::Reserved) {
            if constexpr (BOOL_BREAK_RESERVED) {
                if (func_reserved(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_reserved(page_index, page_offset, copy_amount);
            }

        } else [[unlikely]] {
            if constexpr (BOOL_BREAK_UNMAPPED) {
                if (func_unmapped(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_unmapped(page_index, page_offset, copy_amount);
            }
        }
        page_index++;
        page_offset = 0;
        remaining_size -= copy_amount;
        current_address += copy_amount;
    }
}

void MemoryManager::ReadBlockImpl(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, [[maybe_unused]] VideoCommon::CacheType which, bool unsafe) const {
    if (!IsWithinGPUAddressRange(gpu_src_addr) || size > address_space_size - gpu_src_addr)
        [[unlikely]] {
        // The part inside the address space as usual, the rest reads zero (as unmapped).
        const std::size_t inside =
            IsWithinGPUAddressRange(gpu_src_addr) ? address_space_size - gpu_src_addr : 0;
        std::memset(static_cast<u8*>(dest_buffer) + inside, 0, size - inside);
        if (inside == 0) {
            return;
        }
        size = inside;
    }
    auto set_to_zero = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset, std::size_t copy_amount) {
        std::memset(dest_buffer, 0, copy_amount);
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        if (!unsafe) {
            FrontOr(rasterizer)->FlushRegion(dev_addr_base, copy_amount, which);
        }
        Common::Nx2Direct::BeforeGuestRead(dev_addr_base, copy_amount);
        // A device page without memory (a sparse block nobody wrote yet) reads zero.
        if (const u8* physical = memory.GetPointer<u8>(dev_addr_base)) [[likely]] {
            const VideoCommon::HeldWords::Laid held{dev_addr_base, copy_amount};
            std::memcpy(dest_buffer, physical, copy_amount);
            held.Over(dest_buffer);
        } else {
            std::memset(dest_buffer, 0, copy_amount);
        }
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (!unsafe) {
            FrontOr(rasterizer)->FlushRegion(dev_addr_base, copy_amount, which);
        }
        // A continuous big page may still have no host memory (a Switch 2 region backed as it is
        // written, while its backing is pending): the per-page copy reads such pages as zero.
        const u8* const physical =
            IsBigPageContinuous(page_index) ? memory.GetPointer<u8>(dev_addr_base) : nullptr;
        if (physical != nullptr) {
            Common::Nx2Direct::BeforeGuestRead(dev_addr_base, copy_amount);
            const VideoCommon::HeldWords::Laid held{dev_addr_base, copy_amount};
            std::memcpy(dest_buffer, physical, copy_amount);
            held.Over(dest_buffer);
        } else {
            memory.ReadBlockUnsafe(dev_addr_base, dest_buffer, copy_amount);
        }
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto read_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, set_to_zero, set_to_zero);
    };
    MemoryOperation(gpu_src_addr, size, true, mapped_big, set_to_zero, read_short_pages);
}

void MemoryManager::ReadBlock(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which) const {
    ReadBlockImpl(gpu_src_addr, dest_buffer, size, which, false);
}

void MemoryManager::ProbeGapRead(u8 site, GPUVAddr gpu_addr, std::size_t size,
                                 const void* caller) const {
    constexpr GPUVAddr SmallPage = 0x1000;
    const GPUVAddr end = gpu_addr + size;
    for (GPUVAddr at = gpu_addr; at < end;) {
        const GPUVAddr stop = (std::min)(end, (at & ~(SmallPage - 1)) + SmallPage);
        if (IsWithinGPUAddressRange(at)) {
            if (const auto device_addr = GpuToCpuAddress(at)) {
                VideoCommon::GpuCensus::NoteUnsafeRead(
                    static_cast<VideoCommon::GpuCensus::GapRead>(site), *device_addr, stop - at,
                    caller);
            }
        }
        at = stop;
    }
}

void MemoryManager::NoteUnsafeSpanRead(GPUVAddr src_addr, std::size_t size) const {
    ProbeGapRead(static_cast<u8>(VideoCommon::GpuCensus::GapRead::Span), src_addr, size,
                 __builtin_return_address(0));
}

void MemoryManager::ProbeMemoRead(DAddr device_addr, std::size_t size) const {
    VideoCommon::GpuCensus::NoteUnsafeRead(VideoCommon::GpuCensus::GapRead::Memo, device_addr,
                                           size, __builtin_return_address(0));
}

void MemoryManager::ReadBlockUnsafe(GPUVAddr gpu_src_addr, void* dest_buffer, const std::size_t size) const {
    ReadBlockUnsafeFrom(gpu_src_addr, dest_buffer, size, __builtin_return_address(0));
}

void MemoryManager::ReadBlockUnsafeFrom(GPUVAddr gpu_src_addr, void* dest_buffer,
                                        const std::size_t size, const void* caller) const {
    if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
        // The dlpages tripwire: no flush first (gc_dlp_unsafe_read_gap_pages_block).
        ProbeGapRead(static_cast<u8>(VideoCommon::GpuCensus::GapRead::Block), gpu_src_addr, size,
                     caller);
    }
    // Small reads within one 4 KiB page (texture and sampler descriptors, several per draw): one
    // translation and a copy, as Read<T> does, instead of the page walk (~3% of the GPU thread
    // in title 1). Anything else, unmapped or sparse pages included, takes the full path.
    constexpr std::size_t SmallPage = 0x1000;
    if (size <= SmallPage && (gpu_src_addr & (SmallPage - 1)) + size <= SmallPage) {
        if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
            if (const auto device_addr = GpuToCpuAddress(gpu_src_addr)) {
                Common::Nx2Direct::BeforeGuestRead(*device_addr, size);
            }
        }
        std::optional<VideoCommon::HeldWords::Laid> held;
        if (VideoCommon::HeldWords::count.load(std::memory_order_acquire) != 0) [[unlikely]] {
            held.emplace(GpuToCpuAddress(gpu_src_addr).value_or(0), size);
        }
        if (const u8* const pointer = GetPointerUnprobed(gpu_src_addr)) {
            std::memcpy(dest_buffer, pointer, size);
            if (held) [[unlikely]] {
                held->Over(dest_buffer);
            }
            return;
        }
    }
    ReadBlockImpl(gpu_src_addr, dest_buffer, size, VideoCommon::CacheType::None, true);
}

void MemoryManager::ReadWordsUnsafe(GPUVAddr gpu_src_addr, u32* dest, u32 count) const {
    if (count == 0) {
        return;
    }
    const u64 size = u64{count} * sizeof(u32);
    const auto shim = native_syncpoint_shim.load(std::memory_order_acquire);
    const bool overlaps_shim = shim &&
        (gpu_src_addr < shim ? shim - gpu_src_addr < size
                            : gpu_src_addr - shim < NumShimSyncpoints * sizeof(u32));
    if (!Common::IsAligned(gpu_src_addr, sizeof(u32)) ||
        !IsWithinGPUAddressRange(gpu_src_addr) ||
        !IsWithinGPUAddressRange(gpu_src_addr + size - 1) || overlaps_shim) {
        for (u32 i = 0; i < count; ++i) {
            dest[i] = Read<u32>(gpu_src_addr + u64{i} * sizeof(u32));
        }
        return;
    }
    ReadBlockUnsafeFrom(gpu_src_addr, dest, size, __builtin_return_address(0));
}

bool MemoryManager::WriteBlockImpl(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, bool scoped) {
    bool cancelled = false;
    std::optional<Core::Memory::BackingWriteScope> backing_write;
    if (scoped) {
        backing_write.emplace();
    }
    if (scoped) {
        // Give Switch 2 sparse pages the write lands on their memory first (otherwise it is
        // dropped). Other callers did, before they took the ranges they tell.
        Tegra::Nx2BackSparseWrite(gpu_dest_addr, size, src_buffer);
    }
    auto just_advance = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset, std::size_t copy_amount) {
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        if (cancelled) [[unlikely]] {
            return;
        }
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        if (!Common::Nx2Direct::BeforeGuestWrite(dev_addr_base, copy_amount)) [[unlikely]] {
            cancelled = true;
            return;
        }
        if (u8* physical = Common::GuestBytes::Store(memory.GetPointer<u8>(dev_addr_base))) [[likely]] {
            std::memcpy(physical, src_buffer, copy_amount);
        }
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        if (cancelled) [[unlikely]] {
            return;
        }
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        // As in ReadBlockImpl: without host memory the per-page copy drops the missing pages.
        u8* const physical = IsBigPageContinuous(page_index)
                                 ? Common::GuestBytes::Store(memory.GetPointer<u8>(dev_addr_base))
                                 : nullptr;
        if (physical != nullptr) {
            if (!Common::Nx2Direct::BeforeGuestWrite(dev_addr_base, copy_amount)) [[unlikely]] {
                cancelled = true;
                return;
            }
            std::memcpy(physical, src_buffer, copy_amount);
        } else {
            cancelled = !memory.WriteBlockUnsafe(dev_addr_base, src_buffer, copy_amount);
        }
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    auto write_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, just_advance, just_advance);
    };
    MemoryOperation(gpu_dest_addr, size, true, mapped_big, just_advance, write_short_pages);
    return !cancelled;
}

MemoryManager::StoreScope::StoreScope(const MemoryManager& manager_, GPUVAddr gpu_addr,
                                      std::size_t size, VideoCommon::CacheType which_, u32 rows,
                                      std::size_t pitch)
    : manager{manager_}, which{which_} {
    // The front's stores reach the caches in order only through its packets; it makes none.
    DEBUG_ASSERT(VideoCommon::t_prep_front == nullptr);
    for (u32 row = 0; row < rows; ++row) {
        manager.GetSubmappedRangeImpl<false>(gpu_addr + row * pitch, size, ranges);
    }
    for (const auto& [addr, bytes] : ranges) {
        if (!Common::Nx2Direct::BeforeGuestWrite(addr, bytes)) [[unlikely]] {
            return;
        }
    }
    Open();
}

MemoryManager::StoreScope::StoreScope(const MemoryManager& manager_, GPUVAddr gpu_addr,
                                      std::size_t size, InPlace)
    : manager{manager_}, which{VideoCommon::CacheType::All} {
    DEBUG_ASSERT(VideoCommon::t_prep_front == nullptr);
    manager.GetSubmappedRangeImpl<false>(gpu_addr, size, ranges);
    if constexpr (VideoCommon::GateDiag::On) {
        VideoCommon::GateDiag::Add(VideoCommon::GateDiag::Key::StoreInPlace);
        if (const auto read = Common::Nx2Direct::g_gpu_reads) {
            const bool any = std::ranges::any_of(
                ranges, [read](const auto& range) { return read(range.first, range.second); });
            VideoCommon::GateDiag::Add(VideoCommon::GateDiag::Key::StoreInPlaceRead, any ? 1 : 0);
        }
    }
    Open();
}

void MemoryManager::StoreScope::Open() {
    // The same memory at other device addresses: a view there is told too, of everything (a
    // buffer's copy there has no part in what the buffer cache did at this address).
    const std::size_t own = ranges.size();
    for (std::size_t i = 0; i < own; ++i) {
        const auto [addr, bytes] = ranges[i];
        if (manager.memory.AnyBackingMultiMapped(addr, bytes)) [[unlikely]] {
            manager.memory.GatherOtherAddresses(addr, bytes, ranges);
        }
    }
    if (ranges.size() != own) {
        which = VideoCommon::CacheType::All;
    }
    VideoCommon::SortAndMergeRanges(ranges);
    open = true;
    if (ranges.empty()) [[unlikely]] {
        return; // nothing mapped there
    }
#ifdef NX2_COH_DIAG
    for (const auto& [addr, bytes] : ranges) Common::Nx2Direct::g_watched.Device(addr, bytes, Common::Nx2Direct::Watched::Recorder);
#endif
    // A report of the GPU that waits for its fence has no ticket to cut: the query cache forgets it
    // now, before the first byte, or it would write its older count over the store. That is a cut
    // too, no telling: it takes no number, and the telling at the end is the store's only one.
    for (const auto& [addr, bytes] : ranges) {
        if (VideoCommon::InvalSkip::FlagsIn(addr, bytes) & VideoCommon::InvalSkip::QueryBit) {
            manager.rasterizer->InvalidateRegion(addr, bytes, VideoCommon::CacheType::QueryCache);
        }
    }
    if constexpr (VideoCommon::GateDiag::On) {
        opened = std::chrono::steady_clock::now();
    }
}

bool MemoryManager::WritesByPage() noexcept {
    return VideoCommon::BookDoor::Active();
}

void MemoryManager::StoreScope::CopyPages(GPUVAddr dest, const void* src, size_t size) {
    // Sparse backing and the permission to store were obtained before this
    // call. Keep each physical stripe continuously from the copy through W1.
    for (size_t i = 0, bytes; i < size; i += bytes) {
        const GPUVAddr address = dest + i;
        bytes = (std::min<size_t>)(size - i, DevicePageSize - (address & (DevicePageSize - 1)));
        const auto device = manager.GpuToCpuAddressWalked(address);
        if (!device) continue;
        u8* const host = Common::GuestBytes::Store(manager.memory.GetPointer<u8>(*device));
        if (!host) continue;
        const std::scoped_lock stripe{Core::Memory::CachedWriteLock(host)};
        std::memcpy(host, static_cast<const u8*>(src) + i, bytes);
        VideoCommon::Coh::PublishBlock(host, bytes, *device, published);
    }
}

MemoryManager::StoreScope::~StoreScope() {
    if (!open || ranges.empty()) {
        return;
    }
    {
        std::optional<VideoCommon::Coh::StoreNumber> number;
        if (True(which & VideoCommon::CacheType::BufferCache)) [[likely]] {
            number.emplace(published);
        }
        for (const auto& [addr, bytes] : ranges) {
            manager.rasterizer->InvalidateRegion(addr, bytes, which);
        }
    }
    if constexpr (VideoCommon::GateDiag::On) {
        using VideoCommon::GateDiag::Key;
        const auto time = std::chrono::steady_clock::now() - opened;
        VideoCommon::GateDiag::Add(Key::StoreScopes);
        VideoCommon::GateDiag::Max(Key::StoreScopeMaxRanges, ranges.size());
        VideoCommon::GateDiag::Max(
            Key::StoreScopeMaxNs,
            static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()));
    }
}

namespace {
constexpr GPUVAddr PageOf(GPUVAddr address) noexcept {
    return address & ~(DevicePageSize - 1);
}
/// Whether [dest, dest + size) is a piece of the page
constexpr bool LiesIn(GPUVAddr page, GPUVAddr dest, std::size_t size) noexcept {
    return PageOf(dest) == page && size - 1 < DevicePageSize - (dest - page); // (size 0: no)
}
/// Whether the page's memory is there for sure (Nx2BackSparseWrite backs the others first).
bool NeverSparse(GPUVAddr page) noexcept {
    return page + DevicePageSize <= Tegra::g_nx2_sparse_low.load(std::memory_order_relaxed) || page >= Tegra::g_nx2_sparse_high.load(std::memory_order_relaxed);
}
} // Anonymous namespace

GuestPtrMemo MemoryManager::FindStorePage(GPUVAddr dest) const {
    GuestPtrMemo at{.page = PageOf(dest), .generation = StoreTables()}; // (the number before the walk: a change meanwhile makes it old)
    if (const auto device = GpuToCpuAddressWalked(at.page)) {
        at.device_page = *device;
        at.pointer = memory.GetPointer<u8>(*device);
    }
    return at;
}

GuestPtrMemo MemoryManager::FindStorePage(GPUVAddr dest, StorePages& pages) const {
    GuestPtrMemo& kept = pages[(dest / DevicePageSize) % pages.size()];
    if (kept.page == PageOf(dest) && kept.generation == StoreTables()) [[likely]] return kept;
    const u64 device_generation = memory.MappingGeneration();
    const GuestPtrMemo at = FindStorePage(dest);
    if ((device_generation & 1) == 0 && at.generation == StoreTables()) kept = at; // (odd: the device's table is being rewritten)
    return at;
}

DAddr MemoryManager::StoreDevicePage(GPUVAddr dest, StorePages& pages) const {
    return FindStorePage(dest, pages).device_page;
}

void MemoryManager::TellLate(std::span<const VideoCommon::StoreShort::Block> stores, DAddr page, u64 first) {
    for (const auto& store : stores) {
        const DAddr device = page + (store.dest & (DevicePageSize - 1));
        std::remove_reference_t<decltype(memory)>::DeviceRanges ranges{{device, store.size}};
        if (memory.AnyBackingMultiMapped(device, store.size)) memory.GatherOtherAddresses(device, store.size, ranges);
        const VideoCommon::Coh::StoreNumber number{first++}; // (told already: the caches hear it, the book not a second time)
        for (const auto& [addr, bytes] : ranges) rasterizer->InvalidateRegion(addr, bytes, VideoCommon::CacheType::All);
    }
}

std::size_t MemoryManager::StoreOnePage(std::span<const VideoCommon::StoreShort::Block> stores, StorePages* pages) {
    using VideoCommon::StoreShort::Way;
    const auto full = [](Way why) {
#ifdef NX2_COH_DIAG
        VideoCommon::CohBook::Feed::CountStoreWay(why);
#endif
        return std::size_t{0};
    };
    const GPUVAddr dest = stores[0].dest;
    if (!LiesIn(PageOf(dest), dest, stores[0].size)) return full(Way::Pages);
    if (!NeverSparse(PageOf(dest))) return full(Way::Sparse);
    const GuestPtrMemo at = pages ? FindStorePage(dest, *pages) : FindStorePage(dest);
    if (!at.pointer) return full(Way::Memory);
    u8* const host = Common::GuestBytes::Store(at.pointer);
    std::size_t count = 1;
    while (count < stores.size() && LiesIn(at.page, stores[count].dest, stores[count].size)) ++count;
    const auto in = [&](std::size_t i) { return stores[i].dest - at.page; };
    Way way = Way::Memory;
    u64 first = 0; // the number of the first; each has its own
#ifdef NX2_COH_DIAG
    const bool recorder = Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder;
    if (recorder) Common::Nx2Direct::g_row_page.store(reinterpret_cast<u64>(host)); // (before the wait: a stamp is seen by the wait, or its thread sees this)
#endif
    const std::size_t done = VideoCommon::StoreShort::OnePage(
        at.device_page, count, Core::Memory::CachedWriteLock(host), way, [&] { return Common::Nx2Direct::BeforeGuestWrite(at.device_page + in(0), stores[0].size); },
        [&] { return VideoCommon::StoreShort::WhoActs(VideoCommon::InvalSkip::FlagsIn(at.device_page, 1)); }, [&] { return StoreTables() == at.generation; },
        [&](std::size_t i) {
#ifdef NX2_COH_DIAG
            Common::Nx2Direct::g_watched.Host(host + in(i), stores[i].size, Common::Nx2Direct::Watched::Recorder);
#endif
            if (stores[i].size == sizeof(u32)) { // (most of them: Mario Kart, the driver's tables, 23,000 a picture)
                std::memcpy(host + in(i), stores[i].src, sizeof(u32));
            } else {
                std::memcpy(host + in(i), stores[i].src, stores[i].size);
            }
        },
        [&](std::size_t n) { first = VideoCommon::Coh::PublishRow(host, at.device_page, stores.first(n)); },
        [&](std::size_t n) { TellLate(stores.first(n), at.device_page, first); });
#ifdef NX2_COH_DIAG
    if (recorder) Common::Nx2Direct::g_row_page.store(0);
#endif
    if (done == 0) return full(way);
#ifdef NX2_COH_DIAG
    for (std::size_t i = 0; i < done; ++i) VideoCommon::CohBook::Feed::CountStoreWay(way);
    {
        const GuestPtrMemo now = FindStorePage(at.page);
        VideoCommon::CohBook::Feed::CountStoreRow(count, done, now.generation == at.generation && StoreTables() == at.generation && now.pointer != at.pointer);
    }
#endif
    return done;
}

void MemoryManager::WriteBlocks(std::span<const VideoCommon::StoreShort::Block> stores, StorePages& pages) {
    // Said by this thread's state and by switches: the same for all of them. (Without a mode a thread waits by the bytes, not by the page: BeforeGuestWrite)
    const bool rows = WritesByPage() && rasterizer->StoreNeeds() == VideoCommon::StoreShort::Way::Short &&
                      (Common::Nx2Direct::g_store_device == nullptr || Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder);
    while (!stores.empty()) {
        const auto& next = stores.front();
        std::size_t done = rows ? StoreOnePage(stores, &pages) : 0;
        if (done == 0) {
            if (rows) {
                WriteBlockScoped(next.dest, next.src, next.size);
            } else {
                WriteBlock(next.dest, next.src, next.size);
            }
            done = 1;
        }
        stores = stores.subspan(done);
    }
}

void MemoryManager::WriteBlock(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    if (WritesByPage()) {
        const VideoCommon::StoreShort::Block one{gpu_dest_addr, static_cast<const u8*>(src_buffer), size};
        if (const auto way = rasterizer->StoreNeeds(); way == VideoCommon::StoreShort::Way::Short) {
            if (StoreOnePage({&one, 1}, nullptr) != 0) return;
        }
#ifdef NX2_COH_DIAG
        else VideoCommon::CohBook::Feed::CountStoreWay(way);
#endif
    }
    WriteBlockScoped(gpu_dest_addr, src_buffer, size);
}

void MemoryManager::WriteBlockScoped(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    Tegra::Nx2BackSparseWrite(gpu_dest_addr, size, src_buffer); // (a map: before the cut)
    if (StoreScope store{*this, gpu_dest_addr, size}) {
        if (WritesByPage()) return store.CopyPages(gpu_dest_addr, src_buffer, size);
        WriteBlockImpl(gpu_dest_addr, src_buffer, size, false);
    }
}

void MemoryManager::CopyRows(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size, u32 rows,
                             s64 dest_pitch, s64 src_pitch) {
    namespace Ingress = VideoCommon::Coh::Ingress;
    const u32 most = static_cast<u32>(
        std::clamp<std::size_t>(BytesTogether / (std::max<std::size_t>)(size, 1), 1, RowsTogether));
    for (u64 first = 0; first < rows; first += most) {
        const u32 count = static_cast<u32>((std::min<u64>)(rows - first, most));
        const auto dest = [&](u32 row) { return gpu_dest_addr + (first + row) * dest_pitch; };
        const auto src = [&](u32 row) { return gpu_src_addr + (first + row) * src_pitch; };
        RowSpans to;
        const bool together = count > 1 && size != 0 &&
                              RowsApart(dest(0), src(0), size, count, dest_pitch, src_pitch, to);
        VideoCommon::GateDiag::Add(together ? VideoCommon::GateDiag::Key::CopyRowsTogether
                                            : VideoCommon::GateDiag::Key::CopyRowsAlone, count);
        if (!together) [[unlikely]] {
            for (u32 row = 0; row < count; ++row) {
                CopyBlock(dest(row), src(row), size);
            }
            continue;
        }
        // Row by row as CopyBlock: the source's bytes, the walk over its evidence, the read-back of
        // the target. Only the bytes come later, for all rows at once: every wait lies before the cut.
        ingress_copy.resize_destructive(count * size);
        u32 late = 0;
        for (u32 row = 0; row < count; ++row) {
            ReadBlock(src(row), ingress_copy.data() + row * size, size);
            if (Ingress::active && Ingress::CopyGpu(*this, dest(row), src(row), size)) [[unlikely]] {
                late |= 1U << row;
            }
            FlushRegion(dest(row), size);
        }
        if (StoreScope store{*this, dest(0), size, VideoCommon::CacheType::All, count,
                                   static_cast<std::size_t>(dest_pitch)}) {
            for (u32 row = 0; row < count; ++row) {
                if (WritesByPage()) {
                    store.CopyPages(dest(row), ingress_copy.data() + row * size, size);
                    continue;
                }
                std::memcpy(to[row], ingress_copy.data() + row * size, size);
            }
        }
        for (; late != 0; late &= late - 1) {
            const u32 row = static_cast<u32>(std::countr_zero(late));
            (void)Ingress::CopyGpu(*this, dest(row), src(row), size);
        }
    }
}

bool MemoryManager::RowsApart(GPUVAddr dest, GPUVAddr src, std::size_t size, u32 rows, s64 dest_pitch,
                              s64 src_pitch, RowSpans& to) {
    // Where the rows lie in host memory: two addresses can mean the same bytes.
    const auto locate = [&](GPUVAddr first, s64 pitch, RowSpans& at) {
        const s64 reach = pitch * (rows - 1);
        const s64 low = (std::min<s64>)(reach, 0);
        const std::size_t whole = static_cast<std::size_t>(reach < 0 ? -reach : reach) + size;
        // All of them in one look, unless they lie far apart or a look at the bytes between could
        // wait for the GPU.
        if (whole <= 4 * BytesTogether &&
            Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) == 0) [[likely]] {
            if (u8* const base = Common::GuestBytes::Store(GetSpan(first + low, whole))) [[likely]] {
                for (u32 row = 0; row < rows; ++row) {
                    at[row] = base + (row * pitch - low);
                }
                return true;
            }
        }
        for (u32 row = 0; row < rows; ++row) {
            at[row] = Common::GuestBytes::Store(GetSpan(first + row * pitch, size));
            if (at[row] == nullptr) {
                return false;
            }
        }
        return true;
    };
    for (u32 row = 0; row < rows; ++row) {
        const GPUVAddr target = dest + row * dest_pitch;
        if (target + size > Tegra::g_nx2_sparse_low.load(std::memory_order_relaxed) &&
            target < Tegra::g_nx2_sparse_high.load(std::memory_order_relaxed)) {
            return false;
        }
    }
    RowSpans from;
    if (!locate(dest, dest_pitch, to) || !locate(src, src_pitch, from)) {
        return false;
    }
    const auto [to_low, to_high] = std::minmax_element(to.begin(), to.begin() + rows);
    const auto [from_low, from_high] = std::minmax_element(from.begin(), from.begin() + rows);
    if (*to_high + size <= *from_low || *from_high + size <= *to_low) [[likely]] {
        return true;
    }
    for (u32 row = 0; row < rows; ++row) {
        for (u32 before = 0; before <= row; ++before) { // (itself too: copied in place, piece by piece)
            if (from[row] < to[before] + size && to[before] < from[row] + size) {
                return false;
            }
        }
    }
    return true;
}

void MemoryManager::MirrorFill(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    Tegra::Nx2BackSparseWrite(gpu_dest_addr, size, src_buffer);
    if (const StoreScope store{*this, gpu_dest_addr, size, VideoCommon::CacheType::NoBufferCache}) {
        WriteBlockImpl(gpu_dest_addr, src_buffer, size, false);
    }
}

void MemoryManager::WriteBlockUnsafe(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    WriteBlockImpl(gpu_dest_addr, src_buffer, size);
}

void MemoryManager::FlushRegion(GPUVAddr gpu_addr, size_t size,
                                VideoCommon::CacheType which) const {
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) {};

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        FrontOr(rasterizer)->FlushRegion(dev_addr_base, copy_amount, which);
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        FrontOr(rasterizer)->FlushRegion(dev_addr_base, copy_amount, which);
    };
    auto flush_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, flush_short_pages);
}

void MemoryManager::FlushRuns(GPUVAddr gpu_addr, size_t size, VideoCommon::CacheType which) const {
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> runs;
    GetSubmappedRangeImpl<false>(gpu_addr, size, runs);
    for (const auto& [device_addr, bytes] : runs) {
        FrontOr(rasterizer)->FlushRegion(device_addr, bytes, which);
    }
}

bool MemoryManager::IsMemoryDirty(GPUVAddr gpu_addr, size_t size,
                                  VideoCommon::CacheType which) const {
    bool result = false;
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) { return false; };

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        result |= FrontOr(rasterizer)->MustFlushRegion(dev_addr_base, copy_amount, which);
        return result;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        result |= FrontOr(rasterizer)->MustFlushRegion(dev_addr_base, copy_amount, which);
        return result;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
        return result;
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, check_short_pages);
    return result;
}

void MemoryManager::BumpMappingGeneration(GPUVAddr gpu_addr, std::size_t size) {
    const u64 generation = mapping_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
    // A reader that sees the new generation before its range is written finds the slot's old
    // generation and keeps nothing.
    MappingChange& change = mapping_changes[generation % mapping_changes.size()];
    change.generation.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    change.start.store(gpu_addr, std::memory_order_relaxed);
    change.end.store(gpu_addr + size, std::memory_order_relaxed);
    change.generation.store(generation, std::memory_order_release);
    VideoCommon::Nx2Perf::BumpDirectStateGen();
}

bool MemoryManager::UnchangedSince(u64 generation, u64 current, GPUVAddr start,
                                   GPUVAddr end) const {
    if (current - generation > mapping_changes.size()) {
        return false;
    }
    for (u64 changed = generation + 1; changed <= current; ++changed) {
        const MappingChange& change = mapping_changes[changed % mapping_changes.size()];
        const u64 before = change.generation.load(std::memory_order_acquire);
        const GPUVAddr change_start = change.start.load(std::memory_order_relaxed);
        const GPUVAddr change_end = change.end.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (before != changed || change.generation.load(std::memory_order_relaxed) != changed) {
            return false;
        }
        if (change_start < end && start < change_end) {
            return false;
        }
    }
    return true;
}

bool MemoryManager::MappingUnchangedSince(u64 generation, u64 current, GPUVAddr gpu_addr,
                                          std::size_t size) const {
    if (generation == current) {
        return true;
    }
    // As for MaxContinuousRange's answers: the big pages around the range too.
    const GPUVAddr first = Common::AlignDown(gpu_addr, big_page_size);
    const GPUVAddr last = Common::AlignUp(gpu_addr + size, big_page_size) + big_page_size;
    return UnchangedSince(generation, current, first, last);
}

namespace {
// Runs of GPU addresses this thread's MaxContinuousRange walks proved mapped onto one device
// range: [start, end), and when `exact_end` the run stops at `end`. Every address of a run leads to its end, so it answers for all addresses and
// sizes in it. In order of (owner, start), none over another: a walk that reaches the next run takes it in. A few long runs then stand for the pools
// of a game, whatever pointers it makes into them.
struct ContinuousRun {
    size_t owner; // MemoryManager::GetID() + 1, 0 when empty
    u64 generation;
    GPUVAddr start;
    GPUVAddr end;
    bool exact_end;
};
constexpr size_t MostContinuousRuns = 1024; ///< Then all are forgotten and walked again (mcr_runs_forgotten)
// MaxContinuousRange answers by (address, size) for one generation: the page tables were the
// same for every answer kept with it (a binding asks again for each draw).
struct ContinuousAnswer {
    size_t owner; // MemoryManager::GetID() + 1, 0 when empty
    u64 generation;
    GPUVAddr gpu_addr;
    size_t size;
    size_t result;
};
thread_local std::vector<ContinuousRun> tls_continuous_runs;
std::vector<ContinuousRun>& ThreadContinuousRuns() {
    return *Common::FiberSafeTls([] { return &tls_continuous_runs; });
}

/// The answers: AnswerSetCount sets of AnswerWays, indexed by a multiplicative hash of the whole
/// address and size (MixedAnswerHash). EDEN_NX2_MCR_VERIFY checks these answers too.
constexpr size_t AnswerSetBits = 11;
constexpr size_t AnswerSetCount = size_t{1} << AnswerSetBits;
constexpr size_t AnswerWays = 2;
struct AnswerSet {
    std::array<ContinuousAnswer, AnswerWays> ways{};
    u8 next{};
};
struct ContinuousAnswerSets {
    std::array<AnswerSet, AnswerSetCount> sets{};
};
/// Allocated on a thread's first use (180 KiB: not in every thread's TLS block).
thread_local std::unique_ptr<ContinuousAnswerSets> tls_answer_sets;
ContinuousAnswerSets& ThreadAnswerSets() {
    std::unique_ptr<ContinuousAnswerSets>& sets =
        *Common::FiberSafeTls([] { return &tls_answer_sets; });
    if (!sets) [[unlikely]] {
        sets = std::make_unique<ContinuousAnswerSets>();
    }
    return *sets;
}
/// The index of the earlier 128-entry table (EDEN_NX2_GPU_CENSUS shadow tables only).
size_t OldAnswerIndex(GPUVAddr gpu_addr, size_t size, size_t count) {
    return ((gpu_addr >> 6) ^ (size * 0x9E3779B1ULL)) % count;
}
/// Every bit of the address and the size reaches the top bits (8 KiB-aligned addresses with
/// sizes that are multiples of 128 all fall into one slot of the old index).
u64 MixedAnswerHash(GPUVAddr gpu_addr, size_t size) {
    return (gpu_addr ^ std::rotl(u64{size}, 37)) * 0x9E3779B97F4A7C15ULL;
}

/// EDEN_NX2_GPU_CENSUS: answer tables of other shapes run beside the real one (keys and
/// generations only) to count the walks each would have answered (mcr_sh_*_walk_hits).
struct ShadowAnswer {
    size_t owner;
    u64 generation;
    GPUVAddr gpu_addr;
    size_t size;
};
struct ShadowTable {
    size_t set_bits;
    size_t ways;
    bool mixed;
    std::vector<ShadowAnswer> answers;
    std::vector<u8> next;
};
struct ShadowTables {
    std::array<ShadowTable, 4> tables{
        ShadowTable{7, 1, true, {}, {}},   // mix
        ShadowTable{11, 2, false, {}, {}}, // big
        ShadowTable{11, 2, true, {}, {}},  // 1
        ShadowTable{14, 4, true, {}, {}},  // a near bound: what was asked before at all
    };
    ShadowTables() {
        for (ShadowTable& table : tables) {
            table.answers.resize((size_t{1} << table.set_bits) * table.ways);
            table.next.resize(size_t{1} << table.set_bits);
        }
    }
};
thread_local std::unique_ptr<ShadowTables> tls_shadow_tables;
} // namespace

size_t MemoryManager::MaxContinuousRange(GPUVAddr gpu_addr, size_t size) const {
    // Native storage buffers ask this for up to 64 MiB on each bind (12.8 % of the GPU thread
    // walking pages idle in OoT's Link's house), for windows into a few large pools. The walk from
    // an address in a proven run goes the same way to the run's end, so keep the runs and only
    // walk past their ends; a run stays while the page table changes elsewhere (the game maps and
    // unmaps memory every frame). EDEN_NX2_MCR_VERIFY=<n> walks every n-th answer again.
    static const u64 verify_every = [] {
        const char* value = std::getenv("EDEN_NX2_MCR_VERIFY");
#ifdef NX2_COH_DIAG
        return value ? std::strtoull(value, nullptr, 10) : u64{127};
#else
        return value ? std::strtoull(value, nullptr, 10) : u64{0};
#endif
    }();
    static std::atomic<u64> calls{};
    static std::atomic<u64> walks{};
    static std::atomic<u64> extensions{};
    static std::atomic<u64> checks{};
    static std::atomic<u64> mismatches{};
    static std::atomic<u64> joined{};
    static std::atomic<u64> forgotten{};
    namespace Census = VideoCommon::GpuCensus;
    static const bool census = Census::On();
    if (census) [[unlikely]] {
        Census::Add(Census::Key::McrCalls, 1);
    }
    // Read before any walk: a run kept for this generation was proven after the last mapping
    // change finished.
    const u64 generation = MappingGeneration();
    // A kept answer still holds when no change since touched the entries its walk read.
    const auto answer_holds = [&](u64 kept_generation) {
        return kept_generation == generation ||
               UnchangedSince(kept_generation, generation,
                              Common::AlignDown(gpu_addr, big_page_size),
                              Common::AlignUp(gpu_addr + size, big_page_size) + big_page_size);
    };
    // Census: the shadow tables' verdicts for this query (bit per table), kept up to date.
    u32 shadow_hits = 0;
    if (census) [[unlikely]] {
        if (!tls_shadow_tables) {
            tls_shadow_tables = std::make_unique<ShadowTables>();
        }
        for (size_t t = 0; t < tls_shadow_tables->tables.size(); ++t) {
            ShadowTable& table = tls_shadow_tables->tables[t];
            const size_t set =
                table.mixed ? MixedAnswerHash(gpu_addr, size) >> (64 - table.set_bits)
                            : OldAnswerIndex(gpu_addr, size, size_t{1} << table.set_bits);
            ShadowAnswer* const ways = &table.answers[set * table.ways];
            ShadowAnswer* slot = nullptr;
            for (size_t way = 0; way < table.ways; ++way) {
                if (ways[way].owner == unique_identifier + 1 && ways[way].gpu_addr == gpu_addr &&
                    ways[way].size == size) {
                    slot = &ways[way];
                    if (answer_holds(slot->generation)) {
                        shadow_hits |= 1U << t;
                    }
                    break;
                }
            }
            if (slot == nullptr) {
                slot = &ways[table.next[set]];
                table.next[set] = static_cast<u8>((table.next[set] + 1) % table.ways);
            }
            *slot = ShadowAnswer{unique_identifier + 1, generation, gpu_addr, size};
        }
    }
    // The answer to keep this query's in (and its old one, if kept).
    ContinuousAnswer* answer_slot = nullptr;
    // The same walk: its answer while the page tables are the same (EDEN_NX2_MCR_VERIFY checks
    // the runs). A walk from gpu_addr reads only the entries of [gpu_addr, gpu_addr + size), so
    // an answer of an older generation stays if no change since touched them (as for a run).
    // Census: why a walk was needed (this query's answer went stale, or a run over the address
    // was dropped; else none was kept).
    bool answer_stale = false;
    bool run_dropped = false;
    std::optional<size_t> answered;
    {
        AnswerSet& set =
            ThreadAnswerSets().sets[MixedAnswerHash(gpu_addr, size) >> (64 - AnswerSetBits)];
        for (ContinuousAnswer& kept : set.ways) {
            if (kept.owner == unique_identifier + 1 && kept.gpu_addr == gpu_addr &&
                kept.size == size) {
                answer_slot = &kept;
                answer_stale = true;
                if (answer_holds(kept.generation)) {
                    if (kept.generation != generation) {
                        kept.generation = generation;
                    }
                    answered = kept.result;
                }
                break;
            }
        }
        if (answer_slot == nullptr) {
            answer_slot = &set.ways[set.next % AnswerWays];
            set.next = static_cast<u8>((set.next + 1) % AnswerWays);
        }
        if (answered) {
            if (census) [[unlikely]] {
                Census::Add(Census::Key::McrAnswerHits, 1);
            }
            if (verify_every == 0) [[likely]] {
                return *answered;
            }
        }
    }
    bool found = false; // (a kept run lies over the address)
    size_t result = answered.value_or(0);
    // EDEN_NX2_MCR_VERIFY: an answer kept goes to the check below.
    if (!answered) {
        std::vector<ContinuousRun>& runs = ThreadContinuousRuns();
        const size_t owner = unique_identifier + 1;
        const GPUVAddr end = gpu_addr + size;
        // Whether the run still holds. Its walk read the page entries from the run's start through the page at its end.
        const auto holds = [&](ContinuousRun& run) {
            if (run.generation != generation) {
                const GPUVAddr first = Common::AlignDown(run.start, big_page_size);
                const GPUVAddr last = Common::AlignUp(run.end, big_page_size) + big_page_size;
                if (!UnchangedSince(run.generation, generation, first, last)) {
                    return false;
                }
                run.generation = generation;
            }
            return true;
        };
        // Past the address space the walk visits nothing, whatever run lies before it.
        const bool inside = size != 0 && IsWithinGPUAddressRange(gpu_addr) && size <= address_space_size - gpu_addr;
        // The first run behind the address: the one before it may lie over the address.
        size_t at = static_cast<size_t>(std::ranges::upper_bound(runs, std::pair{owner, gpu_addr}, {}, [](const ContinuousRun& run) { return std::pair{run.owner, run.start}; }) - runs.begin());
        if (inside && at != 0 && runs[at - 1].owner == owner && gpu_addr < runs[at - 1].end) {
            --at;
            found = holds(runs[at]);
            if (!found) {
                runs.erase(runs.begin() + static_cast<ptrdiff_t>(at));
                run_dropped = true;
            }
        }
        const bool extends = found && runs[at].end < end && !runs[at].exact_end;
        if (census) [[unlikely]] {
            Census::Add(found ? Census::Key::McrRunHits : Census::Key::McrWalks, 1);
            if (!found) {
                Census::Add(run_dropped    ? Census::Key::McrWalkRunStale
                            : answer_stale ? Census::Key::McrWalkAnswerStale
                                           : Census::Key::McrWalkNew,
                            1);
                for (u32 t = 0; t < 4; ++t) {
                    if (((shadow_hits >> t) & 1) != 0) {
                        Census::Add(static_cast<Census::Key>(
                                        static_cast<u32>(Census::Key::McrShMixWalkHits) + t),
                                    1);
                    }
                }
            } else if (extends) {
                Census::Add(Census::Key::McrRunExtends, 1);
            }
        }
        if (verify_every != 0 && (!found || extends)) {
            (found ? extensions : walks).fetch_add(1, std::memory_order_relaxed);
        }
        const bool mapped = found || (inside && MaxContinuousRangeUncached(gpu_addr, 1) != 0);
        if (mapped && !found) {
            if (runs.size() >= MostContinuousRuns) {
                runs.clear();
                at = 0;
                forgotten.fetch_add(1, std::memory_order_relaxed);
                if (census) [[unlikely]] {
                    Census::Add(Census::Key::McrRunsForgotten, 1);
                }
            }
            runs.insert(runs.begin() + static_cast<ptrdiff_t>(at), ContinuousRun{.owner = owner, .generation = generation, .start = gpu_addr, .end = gpu_addr + 1, .exact_end = false});
        }
        // Walk on from the run's last byte, so the walk checks that the next page continues it: from an address in the run, the run goes on as far as
        // from that byte. No further than the first byte of the next run: if that continues it too, the next run is a part of this one.
        while (mapped && runs[at].end < end && !runs[at].exact_end) {
            const bool next = at + 1 < runs.size() && runs[at + 1].owner == owner && runs[at + 1].start < end;
            if (next && !holds(runs[at + 1])) {
                runs.erase(runs.begin() + static_cast<ptrdiff_t>(at + 1));
                continue;
            }
            ContinuousRun& run = runs[at];
            const GPUVAddr last = run.end - 1;
            const GPUVAddr stop = next ? runs[at + 1].start + 1 : end;
            const GPUVAddr reached = last + MaxContinuousRangeUncached(last, stop - last);
            if (reached < stop) {
                run.end = reached;
                run.exact_end = true;
            } else if (next) {
                run.end = runs[at + 1].end;
                run.exact_end = runs[at + 1].exact_end;
                runs.erase(runs.begin() + static_cast<ptrdiff_t>(at + 1));
                joined.fetch_add(1, std::memory_order_relaxed);
            } else {
                run.end = end;
            }
        }
        result = mapped ? (std::min)(size, static_cast<size_t>(runs[at].end - gpu_addr)) : 0;
    }
    if (!answered) {
        *answer_slot = ContinuousAnswer{
            .owner = unique_identifier + 1,
            .generation = generation,
            .gpu_addr = gpu_addr,
            .size = size,
            .result = result,
        };
    }
    if (verify_every != 0) [[unlikely]] {
        if (calls.fetch_add(1, std::memory_order_relaxed) % verify_every == 0) {
            const size_t walked = MaxContinuousRangeUncached(gpu_addr, size);
            const u64 n = checks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (walked != result && MappingGeneration() == generation &&
                mismatches.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(HW_GPU,
                          "MaxContinuousRange verify mismatch: WRONG address={:#x} size={:#x} kept={:#x} "
                          "walked={:#x} kept run={} kept answer={}",
                          gpu_addr, size, result, walked, found, answered.has_value());
            }
            if ((n & ((u64{1} << 12) - 1)) == 0) {
                const u64 wrong = mismatches.load(std::memory_order_relaxed);
                LOG_INFO(HW_GPU,
                         "coh_op continuous ranges {}: looked={} wrong={}; calls={} walks={} runs walked on={} joined={} all forgotten={}",
                         wrong != 0 ? "WRONG" : "RIGHT", n, wrong, calls.load(std::memory_order_relaxed),
                         walks.load(std::memory_order_relaxed), extensions.load(std::memory_order_relaxed),
                         joined.load(std::memory_order_relaxed), forgotten.load(std::memory_order_relaxed));
            }
        }
    }
    return result;
}

size_t MemoryManager::MaxContinuousRangeUncached(GPUVAddr gpu_addr, size_t size) const {
    std::optional<DAddr> old_page_addr{};
    size_t range_so_far = 0;
    bool result{false};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    std::size_t copy_amount) {
        result = true;
        return true;
    };
    auto short_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = true;
            return true;
        }
        range_so_far += copy_amount;
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto big_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            return true;
        }
        range_so_far += copy_amount;
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, short_check, fail, fail);
        return result;
    };
    MemoryOperation(gpu_addr, size, true, big_check, fail, check_short_pages);
    return range_so_far;
}

namespace {
// The last kind-map runs this thread looked up (every storage buffer binding asks for the
// layout size of its address; ~1.5 % of the GPU thread with the lock and the map walk).
struct LayoutRun {
    size_t owner; // MemoryManager::GetID() + 1, 0 when empty
    u64 generation;
    GPUVAddr start;
    GPUVAddr end;
    bool mapped;
};
constexpr size_t LayoutRunCount = 8;
struct LayoutRuns {
    std::array<LayoutRun, LayoutRunCount> runs{};
    size_t next{};
};
thread_local LayoutRuns tls_layout_runs;
LayoutRuns& ThreadLayoutRuns() {
    return *Common::FiberSafeTls([] { return &tls_layout_runs; });
}
} // namespace

size_t MemoryManager::GetMemoryLayoutSize(GPUVAddr gpu_addr, size_t max_size) const {
    // EDEN_NX2_LAYOUT_VERIFY=1 compares every kept answer with the locked query.
    static const bool verify = [] {
        const char* value = std::getenv("EDEN_NX2_LAYOUT_VERIFY");
        return value && value[0] == '1';
    }();
    static std::atomic<u64> checks{};
    static std::atomic<u64> mismatches{};
    static std::atomic<u64> misses{};
    // Read before the lookup: a run kept for this generation was the kind map's at some point
    // after the last mapping change finished.
    const u64 generation = MappingGeneration();
    LayoutRuns& cache = ThreadLayoutRuns();
    for (LayoutRun& run : cache.runs) {
        if (run.owner == unique_identifier + 1 && run.start <= gpu_addr && gpu_addr < run.end) {
            if (run.generation != generation) {
                // Every kind map change is logged with its range (BumpMappingGeneration after
                // it): the run stays while none touched it or began at its end (a join).
                const GPUVAddr last = run.end == ~GPUVAddr{} ? run.end : run.end + 1;
                if (!UnchangedSince(run.generation, generation, run.start, last)) {
                    run.owner = 0;
                    continue;
                }
                run.generation = generation;
            }
            const size_t size = run.mapped ? run.end - gpu_addr : 0;
            if (verify) [[unlikely]] {
                size_t locked_size;
                {
                    std::unique_lock<std::mutex> lock(guard);
                    locked_size = kind_map.GetContinuousSizeFrom(gpu_addr);
                }
                const u64 n = checks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (locked_size != size && MappingGeneration() == generation &&
                    mismatches.fetch_add(1, std::memory_order_relaxed) < 16) {
                    LOG_ERROR(HW_GPU, "Layout size verify mismatch: address={:#x} kept={:#x} locked={:#x}",
                              gpu_addr, size, locked_size);
                }
                if ((n & ((u64{1} << 20) - 1)) == 0) {
                    LOG_INFO(HW_GPU, "Layout size verify: {} checks {} mismatches {} misses", n,
                             mismatches.load(std::memory_order_relaxed),
                             misses.load(std::memory_order_relaxed));
                }
            }
            return size;
        }
    }
    std::optional<Common::RangeMap<GPUVAddr, PTEKind>::Run> run;
    {
        std::unique_lock<std::mutex> lock(guard);
        run = kind_map.GetRunAt(gpu_addr);
    }
    if (verify) {
        misses.fetch_add(1, std::memory_order_relaxed);
    }
    if (!run) {
        return 0;
    }
    cache.runs[cache.next] = LayoutRun{
        .owner = unique_identifier + 1,
        .generation = generation,
        .start = run->start,
        .end = run->end,
        .mapped = run->mapped,
    };
    cache.next = (cache.next + 1) % LayoutRunCount;
    return run->mapped ? run->end - gpu_addr : 0;
}

void MemoryManager::InvalidateRegion(GPUVAddr gpu_addr, size_t size,
                                     VideoCommon::CacheType which) const {
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) {};

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        FrontOr(rasterizer)->InvalidateRegion(dev_addr_base, copy_amount, which);
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        FrontOr(rasterizer)->InvalidateRegion(dev_addr_base, copy_amount, which);
    };
    auto invalidate_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, invalidate_short_pages);
}

void MemoryManager::CopyBlock(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size,
                              VideoCommon::CacheType which) {
    if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
        // A raw copy (Coh::Ingress): capture the source (a flushed private copy: a span is live
        // memory), then the fenced inheritance walk, then the destination write of the captured
        // bytes, in the scoped copy's order; again after the write for pages it gave memory.
        ingress_copy.resize_destructive(size);
        ReadBlock(gpu_src_addr, ingress_copy.data(), size);
        const bool late = VideoCommon::Coh::Ingress::CopyGpu(*this, gpu_dest_addr, gpu_src_addr, size);
        FlushRegion(gpu_dest_addr, size, which);
        WriteBlock(gpu_dest_addr, ingress_copy.data(), size);
        if (late) [[unlikely]] {
            (void)VideoCommon::Coh::Ingress::CopyGpu(*this, gpu_dest_addr, gpu_src_addr, size);
        }
        return;
    }
    const Tegra::Memory::GpuGuestMemory<u8, GuestMemoryFlags::SafeRead> data(*this, gpu_src_addr, size);
    FlushRegion(gpu_dest_addr, size, which);
    WriteBlock(gpu_dest_addr, data.data(), size);
}

bool MemoryManager::IsGranularRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) [[unlikely]] {
        return false;
    }
    if (GetEntry(gpu_addr, true) == EntryType::Mapped) [[likely]] {
        size_t page_index = gpu_addr >> big_page_bits;
        if (IsBigPageContinuous(page_index)) [[likely]] {
            const std::size_t page{(page_index & big_page_mask) + size};
            return page <= big_page_size;
        }
        const std::size_t page{(gpu_addr & Core::DEVICE_PAGEMASK) + size};
        return page <= Core::DEVICE_PAGESIZE;
    }
    if (GetEntry(gpu_addr, false) != EntryType::Mapped) {
        return false;
    }
    const std::size_t page{(gpu_addr & Core::DEVICE_PAGEMASK) + size};
    return page <= Core::DEVICE_PAGESIZE;
}

bool MemoryManager::IsContinuousRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) [[unlikely]] {
        return false; // MemoryOperation visits nothing there
    }
    const bool use_proofs = SpansSmallPages(gpu_addr, size);
    const u64 generation = use_proofs ? MappingGeneration() : 0;
    DAddr proven_device_addr{};
    if (use_proofs && FindProvenRange(gpu_addr, size, generation, true, proven_device_addr)) {
        return true;
    }
    std::optional<DAddr> old_page_addr{};
    bool result{true};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    std::size_t copy_amount) {
        result = false;
        return true;
    };
    auto short_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = false;
            return true;
        }
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto big_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = false;
            return true;
        }
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, short_check, fail, fail);
        return !result;
    };
    MemoryOperation(gpu_addr, size, true, big_check, fail, check_short_pages);
    if (use_proofs && result) {
        if (const auto device_addr = GpuToCpuAddress(gpu_addr)) {
            RememberProvenRange(gpu_addr, size, generation, device_addr);
        }
    }
    return result;
}

bool MemoryManager::IsFullyMappedRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) [[unlikely]] {
        return false; // MemoryOperation visits nothing there
    }
    const bool use_proofs = SpansSmallPages(gpu_addr, size);
    const u64 generation = use_proofs ? MappingGeneration() : 0;
    DAddr proven_device_addr{};
    if (use_proofs && FindProvenRange(gpu_addr, size, generation, false, proven_device_addr)) {
        return true;
    }
    bool result{true};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    [[maybe_unused]] std::size_t copy_amount) {
        result = false;
        return true;
    };
    auto pass = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    [[maybe_unused]] std::size_t copy_amount) { return false; };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, pass, pass, fail);
        return !result;
    };
    MemoryOperation(gpu_addr, size, true, pass, fail, check_short_pages);
    if (use_proofs && result) {
        RememberProvenRange(gpu_addr, size, generation, std::nullopt);
    }
    return result;
}

boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32>
MemoryManager::GetSubmappedRange(GPUVAddr gpu_addr, std::size_t size) const {
    boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32> result{};
    GetSubmappedRangeImpl<true>(gpu_addr, size, result);
    return result;
}

template <bool is_gpu_address>
void MemoryManager::GetSubmappedRangeImpl(GPUVAddr gpu_addr, std::size_t size, boost::container::small_vector<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>, 32>& result)
    const {
    const bool use_proofs = SpansSmallPages(gpu_addr, size);
    const u64 generation = use_proofs ? MappingGeneration() : 0;
    if (use_proofs) {
        DAddr device_addr{};
        if (FindProvenRange(gpu_addr, size, generation, true, device_addr)) {
            if constexpr (is_gpu_address) {
                result.emplace_back(gpu_addr, size);
            } else {
                result.emplace_back(device_addr, size);
            }
            return;
        }
    }
    const size_t first_segment = result.size();
    std::optional<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>> last_segment{};
    std::optional<DAddr> old_page_addr{};
    const auto split = [&last_segment, &result]([[maybe_unused]] std::size_t page_index,
                                                [[maybe_unused]] std::size_t offset,
                                                [[maybe_unused]] std::size_t copy_amount) {
        if (last_segment) {
            result.push_back(*last_segment);
            last_segment = std::nullopt;
        }
    };
    const auto extend_size_big = [this, &split, &old_page_addr,
                                  &last_segment](std::size_t page_index, std::size_t offset,
                                                 std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr) {
            if (*old_page_addr != dev_addr_base) {
                split(0, 0, 0);
            }
        }
        old_page_addr = {dev_addr_base + copy_amount};
        if (!last_segment) {
            if constexpr (is_gpu_address) {
                const GPUVAddr new_base_addr = (page_index << big_page_bits) + offset;
                last_segment = {new_base_addr, copy_amount};
            } else {
                last_segment = {dev_addr_base, copy_amount};
            }
        } else {
            last_segment->second += copy_amount;
        }
    };
    const auto extend_size_short = [this, &split, &old_page_addr,
                                    &last_segment](std::size_t page_index, std::size_t offset,
                                                   std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr) {
            if (*old_page_addr != dev_addr_base) {
                split(0, 0, 0);
            }
        }
        old_page_addr = {dev_addr_base + copy_amount};
        if (!last_segment) {
            if constexpr (is_gpu_address) {
                const GPUVAddr new_base_addr = (page_index << page_bits) + offset;
                last_segment = {new_base_addr, copy_amount};
            } else {
                last_segment = {dev_addr_base, copy_amount};
            }
        } else {
            last_segment->second += copy_amount;
        }
    };
    auto do_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, extend_size_short, split, split);
    };
    MemoryOperation(gpu_addr, size, true, extend_size_big, split, do_short_pages);
    split(0, 0, 0);
    // One segment over the whole range: it is mapped onto one run of device addresses.
    if (use_proofs && result.size() == first_segment + 1 && result.back().second == size) {
        if constexpr (is_gpu_address) {
            if (const auto device_addr = GpuToCpuAddress(gpu_addr)) {
                RememberProvenRange(gpu_addr, size, generation, device_addr);
            }
        } else {
            RememberProvenRange(gpu_addr, size, generation, result.back().first);
        }
    }
}

const u8* MemoryManager::GetSpan(const GPUVAddr src_addr, const std::size_t size) const {
    if (!IsContinuousRange(src_addr, size)) {
        return nullptr;
    }
    auto dev_addr = GpuToCpuAddress(src_addr);
    if (dev_addr) {
        return memory.GetSpan(*dev_addr, size);
    }
    return nullptr;
}

const u8* MemoryManager::GetSpan(const GPUVAddr src_addr, const std::size_t size) {
    if (!IsContinuousRange(src_addr, size)) {
        return nullptr;
    }
    auto dev_addr = GpuToCpuAddress(src_addr);
    if (dev_addr) {
        return memory.GetSpan(*dev_addr, size);
    }
    return nullptr;
}

} // namespace Tegra
