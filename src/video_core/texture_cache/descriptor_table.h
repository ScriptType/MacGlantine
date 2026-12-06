// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "common/nx2_direct_hook.h"
#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/slot_vector.h"
#include "common/assert.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

template <typename T>
class DescriptorTable {
public:
    [[nodiscard]] bool Synchronize(GPUVAddr gpu_addr, u32 limit) noexcept {
        bool ret = !(current_gpu_addr == gpu_addr && guest_limit == limit);
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        return ret;
    }

    void Invalidate() noexcept {
        std::ranges::fill(read_descriptors, 0);
    }

    /// Reads descriptor `index` from guest memory into descriptors[index]; every call reads it,
    /// as guest CPU writes to the table are not tracked. True when it differs from the previous
    /// read of the index (or there was none).
    [[nodiscard]] bool Read(Tegra::MemoryManager const& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        T fresh;
        bool memo_read = false;
        if (!page_memos.empty()) [[unlikely]] {
            // Guest pointer memo: the host pointer of the descriptor's page, kept per page
            // of the table (Refresh) for one mapping generation.
            const size_t page = (gpu_addr >> 12) - (current_gpu_addr >> 12);
            if (page < page_memos.size()) [[likely]] {
                const auto result = gpu_memory.MemoRead(page_memos[page], gpu_addr,
                                                        std::addressof(fresh), sizeof(T));
                ++memo_counts.values[static_cast<size_t>(result)];
                memo_read = result <= Tegra::MemoResult::MissGen;
                if (++memo_reads == 256) {
                    memo_reads = 0;
                    memo_counts.Flush();
                }
            }
        }
        if (!memo_read || Nx2Perf::guest_ptr_memo_verify) {
            T old_value;
            T& target = memo_read ? old_value : fresh;
            // Within one 4 KiB page, as ReadBlockUnsafe's small path: one translation and a
            // fixed-size copy, without that call and its variable-size memmove.
            constexpr GPUVAddr SmallPage = 0x1000;
            if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
                // GetPointer waits for pending direct GPU writes into its first byte only: the
                // whole descriptor must be current.
                if (const auto device_addr = gpu_memory.GpuToCpuAddress(gpu_addr)) {
                    Common::Nx2Direct::BeforeGuestRead(*device_addr, sizeof(T));
                }
            }
            const u8* const pointer = (gpu_addr & (SmallPage - 1)) + sizeof(T) <= SmallPage
                                          ? gpu_memory.GetPointer(gpu_addr)
                                          : nullptr;
            if (pointer != nullptr) {
                std::memcpy(std::addressof(target), pointer, sizeof(T));
            } else {
                gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(target), sizeof(T));
            }
            if (memo_read) {
                // EDEN_NX2_GUEST_PTR_MEMO=verify: the plain read is used.
                ++memo_counts.values[Nx2Perf::GuestPtrMemoCounts::Checks];
                if (std::memcmp(std::addressof(old_value), std::addressof(fresh), sizeof(T)) != 0) {
                    ++memo_counts.values[Nx2Perf::GuestPtrMemoCounts::Mismatch];
                    u64 memo_bytes;
                    u64 old_bytes;
                    std::memcpy(&memo_bytes, std::addressof(fresh), sizeof(u64));
                    std::memcpy(&old_bytes, std::addressof(old_value), sizeof(u64));
                    Nx2Perf::GuestPtrMemoMismatchLog(gpu_addr, "descriptor table entry", index,
                                                     memo_bytes, old_bytes);
                }
                fresh = old_value;
            }
        }
        u64& read_word = read_descriptors[index / 64];
        const u64 read_bit = 1ULL << (index % 64);
        T& cached = descriptors[index];
        const bool is_new = (read_word & read_bit) == 0 || fresh != cached;
        if (is_new) {
            read_word |= read_bit;
            cached = fresh;
        }
        return is_new;
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        guest_limit = limit;
        if (limit > MaxLimit) [[unlikely]] {
            // Past any real pool (2^20 entries, 32 MiB of descriptors): entries past it read as
            // out of the table (null view / sampler) instead of a table that size.
            static bool logged{};
            if (!std::exchange(logged, true)) {
                LOG_WARNING(HW_GPU, "Descriptor table limit {:#x} clamped to {:#x}", limit,
                            MaxLimit);
            }
            limit = MaxLimit;
        }
        current_limit = limit;
        // Sized to the limit and never shrunk. Mario Brothership moves its tables a lot of times,
        // so a larger limit at least doubles the size: no reallocation for most of them. (A fixed
        // 512k-entry minimum zero-filled 18 MiB a table, 73 MiB for OoT's four.)
        const size_t needed = Common::AlignUp(size_t{limit} + 1, MinEntries);
        if (needed > descriptors.size()) {
            const size_t num_descriptors = (std::max)(needed, descriptors.size() * 2);
            read_descriptors.resize(Common::DivCeil(num_descriptors, size_t{64}));
            descriptors.resize(num_descriptors);
        }
        std::ranges::fill(read_descriptors, 0);
        // Entries are valid where read_descriptors has the bit (cleared above and by
        // Invalidate; every Read that returns true stores the entry's ID).
        ids.resize(descriptors.size());
        // One memo per 4 KiB page of descriptors [0, limit].
        const GPUVAddr end = gpu_addr + (GPUVAddr{limit} + 1) * sizeof(T);
        page_memos.assign(((end - 1) >> 12) - (gpu_addr >> 12) + 1, {});
    }

    /// The least table size, also before the first Refresh: every index up to current_limit
    /// (0 then) is inside the table.
    static constexpr size_t MinEntries = 0x400;
    /// The largest current_limit: 2^20 entries.
    static constexpr u32 MaxLimit = (1U << 20) - 1;

    std::vector<u64> read_descriptors = std::vector<u64>(MinEntries / 64);
    std::vector<T> descriptors = std::vector<T>(MinEntries);
    /// The sampler / image view ID of each descriptor, set by the texture cache whenever Read
    /// returns true for it, read when it returns false.
    std::vector<Common::SlotId> ids = std::vector<Common::SlotId>(MinEntries);
    Nx2Perf::DescIdCacheCounts id_counts;
    GPUVAddr current_gpu_addr{};
    /// The guest's limit, at most MaxLimit (`guest_limit` as set, for Synchronize).
    u32 current_limit{};
    u32 guest_limit{};
    /// Guest pointer memo: per 4 KiB page from current_gpu_addr's; counts added every 256
    /// reads.
    std::vector<Tegra::GuestPtrMemo> page_memos;
    Nx2Perf::GuestPtrMemoCounts memo_counts;
    u32 memo_reads{};
};

} // namespace VideoCommon
