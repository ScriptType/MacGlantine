// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <functional>
#include <optional>
#include <utility>
#include <span>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/multi_level_page_table.h"
#include "common/nx2_direct_hook.h"
#include "common/range_map.h"
#include "common/scratch_buffer.h"
#include "common/sparse_large_vector.h"
#include "core/guest_memory.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/nx2_store_short.h"
#include "video_core/cache_types.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/pte_kind.h"
#include "video_core/nx2_tile_order.h"

namespace VideoCore {
class RasterizerInterface;
}

namespace Core {
class System;
} // namespace Core

namespace VideoCommon::GpuCensus {
/// The dlpages tripwire probes are on (GpuCensus::On(), read once): nx2_gpu_census.cpp.
extern const bool gap_probe_on;
} // namespace VideoCommon::GpuCensus

namespace Tegra {

/// Guest pointer memo: the host pointer of a 4 KiB GPU page, for one MemoRead generation.
struct GuestPtrMemo {
    GPUVAddr page = ~GPUVAddr{};
    u64 generation = 0;
    const u8* pointer = nullptr;
    DAddr device_page = 0; ///< The page's device address (the direct-write wait's range)
};

/// How MemoRead served a read: up to MissGen the
/// bytes were copied, from the Fallback* on the caller reads as before (FallbackPending: the page
/// tables changed during each of MemoRead's two waits for pending direct GPU writes).
enum class MemoResult : u8 {
    Hit, MissPage, MissGen, FallbackPending, FallbackShim, FallbackStraddle, FallbackUnbacked,
};

class MemoryManager final : public std::enable_shared_from_this<MemoryManager> {
public:
    explicit MemoryManager(Core::System& system_, u64 address_space_bits_ = 40,
                           GPUVAddr split_address = 1ULL << 34, u64 big_page_bits_ = 16,
                           u64 page_bits_ = 12);
    explicit MemoryManager(Core::System& system_, MaxwellDeviceMemoryManager& memory_,
                           u64 address_space_bits_ = 40, GPUVAddr split_address = 1ULL << 34,
                           u64 big_page_bits_ = 16, u64 page_bits_ = 12);
    ~MemoryManager();

    // Switch 2: GPU address of the read-only syncpoint shim (u32 per syncpoint); 0 = none.
    void SetNativeSyncpointShim(GPUVAddr address);
    static constexpr u32 NumShimSyncpoints = 192; // Tegra::Host1x::SyncpointManager

    /// Switch 2 lays out block-linear surfaces with the console's GOB swizzle.
    void EnableNativeTiling() {
        native_tiling = true;
    }
    /// The GPU is a Switch 2's: its headers, handles and budgets.
    bool UsesNativeTiling() const {
        return native_tiling;
    }
    /// ... and the game's tiled pictures are in its own order (Tegra::TileOrder). One operation asks once; a picture keeps the
    /// answer it was made with (ImageInfo::native_tiling).
    bool NativeOrder() const {
        return native_tiling && !TileOrder::IsSwitch1();
    }

    /// Direct guest memory (VideoCommon::Nx2Direct) prefilter: the address space is the
    /// application's that the hypervisor runs, so its bindings may be direct. Other processes'
    /// (LLE applets on Dynarmic) and address spaces without a process stay on the legacy buffers
    /// without a page walk. It proves nothing about a page: a GMMU can map another process's
    /// memory (a foreign nvmap handle), and only the device page's owner decides
    /// (DeviceMemoryManager::HostSpan's lease check). Set once by nvhost_as_gpu before any channel
    /// uses it.
    void AllowDirect() {
        direct_allowed = true;
    }
    [[nodiscard]] bool DirectAllowed() const noexcept {
        return direct_allowed;
    }
    bool IsShuttingDown() const;

    static constexpr bool HAS_FLUSH_INVALIDATION = true;
    static bool WritesByPage() noexcept;
    /// Where the pages of many stores lie, kept by whoever sends them. Found as the page walks see a page (GpuToCpuAddressWalked): no `pointer`, nothing is
    /// stored there without the full way.
    using StorePages = std::array<GuestPtrMemo, 64>;
    /// WriteBlock for each of these stores of the command stream, in their order. The caller holds a Core::Memory::BackingWriteScope.
    void WriteBlocks(std::span<const VideoCommon::StoreShort::Block> stores, StorePages& pages);
    /// The device address of the 4 KiB page around `dest`, 0: it has none.
    [[nodiscard]] DAddr StoreDevicePage(GPUVAddr dest, StorePages& pages) const;

    inline size_t GetID() const noexcept {
        return unique_identifier;
    }

    /// Binds a renderer to the memory manager.
    void BindRasterizer(VideoCore::RasterizerInterface* rasterizer);

    [[nodiscard]] std::optional<DAddr> GpuToCpuAddress(GPUVAddr addr) const;

    [[nodiscard]] std::optional<DAddr> GpuToCpuAddress(GPUVAddr addr, std::size_t size) const;

    /// GpuToCpuAddress as the page walks (IsFullyMappedRange, GetSubmappedRange) see the page:
    /// nullopt for a small mapping under a reserved big page, which they don't count as mapped.
    [[nodiscard]] std::optional<DAddr> GpuToCpuAddressWalked(GPUVAddr addr) const;

    template <typename T>
    [[nodiscard]] T Read(GPUVAddr addr) const;

    template <typename T>
    void Write(GPUVAddr addr, T data);

    /// A semaphore reduction at its fence: the word becomes reduce(old value). The read, the store
    /// and its publication are one step under the page's store lock (Memory::StoreBacking), so
    /// tell waiters only after it returns. The value before and after it, or nullopt: nothing was
    /// written (cancelled GPU wait, or no memory there).
    std::optional<std::pair<u32, u32>> ReduceWord(GPUVAddr addr,
                                                  const std::function<u32(u32)>& reduce);

    [[nodiscard]] const u8* GetPointer(GPUVAddr addr);
    [[nodiscard]] const u8* GetPointer(GPUVAddr addr) const;

    template <typename T>
    [[nodiscard]] inline const T* GetPointer(GPUVAddr addr) noexcept {
        const auto address = GpuToCpuAddress(addr);
        if (!address)
            return {};
        return memory.GetPointer<T>(*address);
    }

    template <typename T>
    [[nodiscard]] inline const T* GetPointer(GPUVAddr addr) const noexcept {
        return GetPointer<T*>(addr);
    }

    /**
     * ReadBlock and WriteBlock are full read and write operations over virtual
     * GPU Memory. It's important to use these when GPU memory may not be continuous
     * in the Host Memory counterpart. Note: This functions cause Host GPU Memory
     * Flushes and Invalidations, respectively to each operation.
     */
    void ReadBlock(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which = VideoCommon::CacheType::All) const;
    void WriteBlock(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);
    /// Guest memory's half of a fill the GPU has already done in the buffer cache's copy: the fill
    /// took the number, so this takes none, and only the other caches are told. Never refused: the
    /// buffer keeps no mark of the fill, nothing would bring the bytes later.
    void MirrorFill(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);

    /// One store of the emulator over a range of GPU addresses, whoever runs it (the recording
    /// thread, the video unit's). From its making to its end nothing lands on the bytes; at its end
    /// the store takes one number and the caches are told, at every device address of the memory
    /// (the order: cut, store, number, tell, release). Everything that waits comes
    /// first: memory for sparse pages and a read-back of the target before it is made, the wait for
    /// direct pages in its constructor (a block write's). Keep it to the copy, with no cache lock held. (An image with
    /// a queued download holds the telling back: the limit named at Coh::StoreCut is here too.)
    class StoreScope {
    public:
        /// `which`: without the buffer cache the store takes no number (MirrorFill). `rows`: pieces of
        /// `size` bytes, `pitch` apart, that are one store (CopyRows).
        StoreScope(const MemoryManager& manager, GPUVAddr gpu_addr, std::size_t size,
                   VideoCommon::CacheType which = VideoCommon::CacheType::All, u32 rows = 1,
                   std::size_t pitch = 0);
        /// For a span in place (GuestMemoryScoped): it waits for nothing. GetSpan waited for GPU work
        /// that writes the memory; work that still reads it is not waited for (counted).
        struct InPlace {};
        StoreScope(const MemoryManager& manager, GPUVAddr gpu_addr, std::size_t size, InPlace);
        ~StoreScope();
        void CopyPages(GPUVAddr dest, const void* src, size_t size);
        StoreScope(const StoreScope&) = delete;
        StoreScope& operator=(const StoreScope&) = delete;

        /// False: the wait for GPU work was cancelled, nothing may be stored.
        [[nodiscard]] explicit operator bool() const noexcept {
            return open;
        }

    private:
        /// `ranges` hold the target: from here on nothing older lands on it.
        void Open();

        const MemoryManager& manager;
        VideoCommon::CacheType which;
        bool open = false;
        u64 published{}; // shared by all pages and rows of this store
        boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> ranges;
        std::chrono::steady_clock::time_point opened; ///< Diagnosis builds only
    };
    void CopyBlock(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size, VideoCommon::CacheType which = VideoCommon::CacheType::All);
    /// CopyBlock for `rows` rows of `size` bytes, in their order, each a pitch (it may be negative)
    /// after the one before. Up to RowsTogether of them, BytesTogether at most, are one store: one
    /// cut, one number, one release.
    static constexpr u32 RowsTogether = 16;
    static constexpr std::size_t BytesTogether = 0x10000;
    void CopyRows(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size, u32 rows,
                  s64 dest_pitch, s64 src_pitch);

    /**
     * ReadBlockUnsafe and WriteBlockUnsafe are special versions of ReadBlock and
     * WriteBlock respectively. In this versions, no flushing or invalidation is actually
     * done and their performance is similar to a memcpy. This functions can be used
     * on either of this 2 scenarios instead of their safe counterpart:
     * - Memory which is sure to never be represented in the Host GPU.
     * - Memory Managed by a Cache Manager. Example: Texture Flushing should use
     * WriteBlockUnsafe instead of WriteBlock since it shouldn't invalidate the texture
     * being flushed.
     */
    void ReadBlockUnsafe(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size) const;
    void ReadWordsUnsafe(GPUVAddr gpu_src_addr, u32* dest, u32 count) const;
    void WriteBlockUnsafe(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);
    /**
     * Checks if a gpu region can be simply read with a pointer.
     */
    [[nodiscard]] bool IsGranularRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Checks if a gpu region is mapped by a single range of device addresses.
     */
    [[nodiscard]] bool IsContinuousRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Checks if a gpu region is mapped entirely.
     */
    [[nodiscard]] bool IsFullyMappedRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Returns a vector with all the subranges of device addresses mapped beneath.
     * if the region is continuous, a single pair will be returned. If it's unmapped, an empty
     * vector will be returned;
     */
    boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32> GetSubmappedRange(
        GPUVAddr gpu_addr, std::size_t size) const;

    GPUVAddr Map(GPUVAddr gpu_addr, DAddr dev_addr, std::size_t size,
                 PTEKind kind = PTEKind::INVALID, bool is_big_pages = true);
    /// Whether no page of the range is mapped or reserved (a map there changes nothing in use).
    [[nodiscard]] bool IsRangeFree(GPUVAddr gpu_addr, std::size_t size) const;
    /// While alive: this thread's page table changes (draw prep's front, the back reading the
    /// tables meanwhile) tell the caches in order on the back (GpuSplit::Defer), not at once.
    class DeferCacheNotices {
    public:
        DeferCacheNotices();
        ~DeferCacheNotices();
        DeferCacheNotices(const DeferCacheNotices&) = delete;
        DeferCacheNotices& operator=(const DeferCacheNotices&) = delete;
    };
    GPUVAddr MapSparse(GPUVAddr gpu_addr, std::size_t size, bool is_big_pages = true);
    void Unmap(GPUVAddr gpu_addr, std::size_t size);

    void FlushRegion(GPUVAddr gpu_addr, size_t size,
                     VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    /// FlushRegion with one request per run of device addresses, not one per page: inside a
    /// record window each request with work of the current tick to land submits and waits.
    void FlushRuns(GPUVAddr gpu_addr, size_t size, VideoCommon::CacheType which) const;

    void InvalidateRegion(GPUVAddr gpu_addr, size_t size,
                          VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    bool IsMemoryDirty(GPUVAddr gpu_addr, size_t size,
                       VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    size_t MaxContinuousRange(GPUVAddr gpu_addr, size_t size) const;

    /// A native decode clipped [pointer, pointer + length) with MaxContinuousRange.
    /// Alignment may extend it within those same mapped pages, not beyond the last one.
    [[nodiscard]] bool CoversContinuousRange(size_t owner, u64 generation, GPUVAddr pointer,
                                             u32 length, GPUVAddr addr, u32 size) const noexcept {
        return owner == GetID() && generation == MappingGeneration() && length && size &&
               pointer < address_space_size && length <= address_space_size - pointer &&
               (addr >> page_bits) == (pointer >> page_bits) &&
               ((addr + size - 1) >> page_bits) <= ((pointer + length - 1) >> page_bits);
    }

    bool IsWithinGPUAddressRange(GPUVAddr gpu_addr) const {
        return gpu_addr < address_space_size;
    }

    PTEKind GetPageKind(GPUVAddr gpu_addr) const;

    size_t GetMemoryLayoutSize(GPUVAddr gpu_addr,
                               size_t max_size = (std::numeric_limits<size_t>::max)()) const;

    /// The dlpages tripwire (GpuCensus::NoteUnsafeRead, only with the census: GapProbeOn): an
    /// unsafe GpuGuestMemory read in place of [src_addr, src_addr + size) (GetSpan, no flush
    /// first).
    static bool GapProbeOn() {
        return VideoCommon::GpuCensus::gap_probe_on;
    }
    void NoteUnsafeSpanRead(GPUVAddr src_addr, std::size_t size) const;

    const u8* GetSpan(const GPUVAddr src_addr, const std::size_t size) const;
    const u8* GetSpan(const GPUVAddr src_addr, const std::size_t size);

    /// Changes after every change to the page tables (Map, MapSparse, Unmap): results that only
    /// depend on the mapping can be kept while it stays the same.
    [[nodiscard]] u64 MappingGeneration() const noexcept {
        return mapping_generation.load(std::memory_order_acquire);
    }

    /// Device memory's mapping generation (it changes with every device mapping change), and
    /// whether a backing page of device [addr, addr + size) is unmapped or has more than one
    /// device mapping (the same bytes then also answer to another device address).
    [[nodiscard]] u64 DeviceMappingGeneration() const noexcept {
        return memory.MappingGeneration();
    }
    [[nodiscard]] bool DeviceMultiMapped(DAddr addr, std::size_t size) const noexcept {
        return memory.AnyBackingMultiMapped(addr, size);
    }

    /// Guest pointer memo: the GPU page size of a GuestPtrMemo (within one device page:
    /// memory_manager.cpp).
    static constexpr GPUVAddr MemoPageSize = 0x1000;

    /// Guest pointer memo: copies `size` bytes at `gpu_addr` as GetPointer and a copy would,
    /// finding the host pointer through `memo` (looked up again for another page, or after this
    /// address space's or the device memory's page tables changed: the sum of both generations).
    /// With direct GPU writes pending it first waits for those into the read's range
    /// (BeforeGuestRead on the memo's device address, then the generation is checked again: a
    /// pointer checked before the wait may be stale). Copies nothing when the caller must read
    /// as before: the syncpoint shim's page (SetNativeSyncpointShim bumps the generation), a read
    /// across a 4 KiB page, no host pointer (a null pointer is never kept), or device page
    /// tables being rewritten.
    MemoResult MemoRead(GuestPtrMemo& memo, GPUVAddr gpu_addr, void* out,
                        std::size_t size) const {
        constexpr GPUVAddr SmallPage = MemoPageSize;
        const GPUVAddr offset = gpu_addr & (SmallPage - 1);
        if (offset + size > SmallPage) [[unlikely]] {
            return MemoResult::FallbackStraddle;
        }
        const GPUVAddr page = gpu_addr - offset;
        const bool pending = Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed);
        u64 device_generation = memory.MappingGeneration();
        u64 generation = MappingGeneration() + device_generation;
        if (memo.page == page && memo.generation == generation) [[likely]] {
            if (!pending) [[likely]] {
                if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
                    ProbeMemoRead(memo.device_page + offset, size);
                }
                std::memcpy(out, memo.pointer + offset, size);
                return MemoResult::Hit;
            }
            Common::Nx2Direct::BeforeGuestRead(memo.device_page + offset, size);
            device_generation = memory.MappingGeneration();
            generation = MappingGeneration() + device_generation;
            if (memo.generation == generation) {
                if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
                    ProbeMemoRead(memo.device_page + offset, size);
                }
                std::memcpy(out, memo.pointer + offset, size);
                return MemoResult::Hit;
            }
        }
        const MemoResult result = memo.page == page ? MemoResult::MissGen : MemoResult::MissPage;
        memo = {};
        // A page table change during the wait for pending writes makes the translation from
        // before it stale: translated again, twice at most, then read as before.
        for (int attempt = 0; attempt < 2; ++attempt) {
            if ((device_generation & 1) != 0) {
                return MemoResult::FallbackUnbacked;
            }
            const GPUVAddr shim = native_syncpoint_shim.load(std::memory_order_acquire);
            if (shim != 0 && shim < page + SmallPage &&
                page < shim + NumShimSyncpoints * sizeof(u32)) {
                return MemoResult::FallbackShim;
            }
            // As GetPointer, with the wait for the read's range rather than the page's first
            // byte.
            const auto device_page = GpuToCpuAddress(page);
            if (!device_page) {
                return MemoResult::FallbackUnbacked;
            }
            if (pending) {
                const u64 mapping_generation_before = generation - device_generation;
                Common::Nx2Direct::BeforeGuestRead(*device_page + offset, size);
                const u64 device_generation_after = memory.MappingGeneration();
                const u64 mapping_generation_after = MappingGeneration();
                if (device_generation_after != device_generation ||
                    mapping_generation_after != mapping_generation_before) {
                    device_generation = device_generation_after;
                    generation = mapping_generation_after + device_generation_after;
                    continue;
                }
            }
            const u8* const pointer = memory.GetPointer<u8>(*device_page);
            if (pointer == nullptr) {
                return MemoResult::FallbackUnbacked;
            }
            memo = {.page = page, .generation = generation, .pointer = pointer,
                    .device_page = *device_page};
            if (VideoCommon::GpuCensus::gap_probe_on) [[unlikely]] {
                ProbeMemoRead(*device_page + offset, size);
            }
            std::memcpy(out, pointer + offset, size);
            return result;
        }
        return MemoResult::FallbackPending;
    }

    /// Whether no page table change after `generation` up to `current` (MappingGeneration, read
    /// before) touched the entries [gpu_addr, gpu_addr + size) reads: an answer made from them
    /// at `generation` still holds at `current`.
    [[nodiscard]] bool MappingUnchangedSince(u64 generation, u64 current, GPUVAddr gpu_addr,
                                             std::size_t size) const;

private:
    /// Whether a range is covered by one the page walks of this thread proved for `generation`:
    /// fully mapped, or (`contiguous`) mapped onto one run of device addresses starting at
    /// `device_addr`.
    bool FindProvenRange(GPUVAddr gpu_addr, std::size_t size, u64 generation, bool contiguous,
                         DAddr& device_addr) const;
    void RememberProvenRange(GPUVAddr gpu_addr, std::size_t size, u64 generation,
                             std::optional<DAddr> device_addr) const;
    /// Ranges inside one small page are walked in one or two steps: no point looking them up.
    [[nodiscard]] bool SpansSmallPages(GPUVAddr gpu_addr, std::size_t size) const noexcept {
        return (gpu_addr & page_mask) + size > page_size;
    }

    size_t MaxContinuousRangeUncached(GPUVAddr gpu_addr, size_t size) const;

    /// Moves to the next mapping generation for a change to the page tables in [gpu_addr, +size)
    /// and logs the range.
    void BumpMappingGeneration(GPUVAddr gpu_addr, std::size_t size);
    /// The caches: the mapping of [gpu_addr, +size) changed / device memory left the tables
    /// (deferred to the back under DeferCacheNotices).
    void NotifyModified(GPUVAddr gpu_addr, u64 size);
    void NotifyUnmapped(DAddr dev_addr, u64 size);
    void PreserveOld(const VideoCommon::Preserve::Change& change);
    /// Whether the logged changes after `generation` up to `current` all missed [start, end).
    bool UnchangedSince(u64 generation, u64 current, GPUVAddr start, GPUVAddr end) const;

    template <typename FuncMapped, typename FuncReserved, typename FuncUnmapped>
    inline void MemoryOperation(GPUVAddr gpu_src_addr, std::size_t size, bool is_big_page, FuncMapped&& func_mapped, FuncReserved&& func_reserved, FuncUnmapped&& func_unmapped) const;

    void ReadBlockImpl(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which, bool unsafe) const;

    /// ReadBlockUnsafe for `caller` (the dlpages tripwire's site).
    void ReadBlockUnsafeFrom(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size,
                             const void* caller) const;

    /// GetPointer without the tripwire's probe (writes, and reads that probe themselves).
    const u8* GetPointerUnprobed(GPUVAddr gpu_addr) const;

    /// The dlpages tripwire for a MemoRead copy of device [device_addr, device_addr + size).
    void ProbeMemoRead(DAddr device_addr, std::size_t size) const;

    /// The dlpages tripwire: the device pages of [gpu_addr, gpu_addr + size), translated per
    /// 4 KiB GPU page, to GpuCensus::NoteUnsafeRead.
    void ProbeGapRead(u8 site, GPUVAddr gpu_addr, std::size_t size, const void* caller) const;
    /// WriteBlock without its scope (nx2_store_short.h), for the first of `stores` and those behind it that go on in the same page. Asked before:
    /// WritesByPage and RasterizerInterface::StoreNeeds. Returns how many are over. 0: nothing was done, the first has to go the full way.
    std::size_t StoreOnePage(std::span<const VideoCommon::StoreShort::Block> stores, StorePages* pages);
    /// Stores of one page that the book has heard of (numbers from `first` on): the caches hear of them too, at every device address.
    [[gnu::cold, gnu::noinline]] void TellLate(std::span<const VideoCommon::StoreShort::Block> stores, DAddr page, u64 first);
    /// The full way.
    void WriteBlockScoped(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);
    /// Both page tables' numbers in one: each only rises, so the same sum is the same two.
    [[nodiscard]] u64 StoreTables() const noexcept {
        return MappingGeneration() + memory.MappingGeneration();
    }
    [[nodiscard]] GuestPtrMemo FindStorePage(GPUVAddr dest) const;
    [[nodiscard]] GuestPtrMemo FindStorePage(GPUVAddr dest, StorePages& pages) const;
    /// `scoped`: false when the caller holds a StoreScope or a Core::Memory::BackingWriteScope.
    bool WriteBlockImpl(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, bool scoped = true);

    [[nodiscard]] std::size_t PageEntryIndex(GPUVAddr gpu_addr, bool is_big_page) const {
        if (is_big_page) {
            return (gpu_addr >> big_page_bits) & big_page_table_mask;
        } else {
            return (gpu_addr >> page_bits) & page_table_mask;
        }
    }

    inline bool IsBigPageContinuous(size_t big_page_index) const;
    inline void SetBigPageContinuous(size_t big_page_index, bool value);

    template <bool is_gpu_address>
    void GetSubmappedRangeImpl(
        GPUVAddr gpu_addr, std::size_t size,
        boost::container::small_vector<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>, 32>& result) const;

    std::atomic<GPUVAddr> native_syncpoint_shim{};
    std::atomic<u64> mapping_generation{1};
    /// The ranges of the last page table changes, by generation (a sequence lock each).
    struct MappingChange {
        std::atomic<u64> generation{};
        std::atomic<GPUVAddr> start{};
        std::atomic<GPUVAddr> end{};
    };
    std::array<MappingChange, 256> mapping_changes{};
    Core::System& system;
    MaxwellDeviceMemoryManager& memory;

    const u64 address_space_bits;
    GPUVAddr split_address;
    const u64 page_bits;
    u64 address_space_size;
    u64 page_size;
    u64 page_mask;
    u64 page_table_mask;
    static constexpr u64 cpu_page_bits{12};

    const u64 big_page_bits;
    u64 big_page_size;
    u64 big_page_mask;
    u64 big_page_table_mask;

    VideoCore::RasterizerInterface* rasterizer = nullptr;

    enum class EntryType : u64 {
        Free = 0,
        Reserved = 1,
        Mapped = 2,
    };

    [[gnu::noinline]] GPUVAddr MapChecked(GPUVAddr gpu, DAddr device, size_t size,
                                          PTEKind kind, EntryType entry, bool big);
    [[gnu::noinline]] void PreserveChanged(GPUVAddr gpu, DAddr device, size_t size, EntryType entry, bool big);

    struct FreeDeleter {
        void operator()(u64* pointer) const noexcept {
            std::free(pointer);
        }
    };
    /// Small-page entries, 2 bits a page: 64 MiB for a 40-bit Switch 2 GMMU. calloc'd, so the
    /// pages nothing maps stay untouched zero pages (a zeroing resize committed all of it).
    std::unique_ptr<u64[], FreeDeleter> entries;
    /// CopyRows: every row in one piece of memory, none sparse, and none reads what one before it stores.
    /// `to`: where the target rows are.
    using RowSpans = std::array<u8*, RowsTogether>;
    [[nodiscard]] bool RowsApart(GPUVAddr dest, GPUVAddr src, std::size_t size, u32 rows,
                                 s64 dest_pitch, s64 src_pitch, RowSpans& to);

    Common::ScratchBuffer<u8> row_copy; ///< The source of CopyBlock and CopyRows, read before the first byte is written
    std::vector<u64> big_entries;

    GPUVAddr PageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, EntryType entry_type);
    GPUVAddr BigPageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, EntryType entry_type);

    inline EntryType GetEntry(size_t position, bool is_big_page) const;
    inline void SetEntry(size_t position, EntryType entry, bool is_big_page);

    Common::MultiLevelPageTable<u32> page_table;
    Common::RangeMap<GPUVAddr, PTEKind> kind_map;
    Common::SparseLargeVector<u32> big_page_table_dev;

    std::vector<u64> big_page_continuous;
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> page_stash{};

    bool native_tiling{};
    bool direct_allowed{};
    mutable std::mutex guard;

    static constexpr size_t continuous_bits = 64;

    const size_t unique_identifier;
    static std::atomic<size_t> unique_identifier_generator;

    Common::ScratchBuffer<u8> tmp_buffer;
};

} // namespace Tegra
